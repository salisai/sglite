"""
Qwen2.5 written from scratch in plain PyTorch.
Shapes used in comments:
    B = batch size            T = sequence length (tokens)
    D = hidden size (896)     H = query heads (14)     KV = key/value heads (2)
    Hd = head dim (64)        V = vocab size (151936)

Qwen2.5-0.5B in one picture:

    token ids [B, T]
        -> embed_tokens                      [B, T, D]
        -> 24 x DecoderLayer:
               h = h + Attention(RMSNorm(h))  (with RoPE, GQA, causal mask)
               h = h + MLP(RMSNorm(h))        (SwiGLU)
        -> final RMSNorm                     [B, T, D]
        -> lm_head (shares embed weights)    [B, T, V]   = logits
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


# config: read straight from the model's config.json(hf)
@dataclass
class Qwen2Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: Path) -> "Qwen2Config":
        raw = json.loads(Path(path).read_text())
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})


# building blocks 
class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight. No mean subtraction, no bias.

    The math is done in float32 even when the model runs in bfloat16:
    squaring small/large numbers in bf16 loses too much precision.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Each pair of dimensions (i, i + Hd/2) is rotated by angle pos * freq_i,
    where freq_i = theta^(-2i/Hd). Low i -> fast rotation (local order),
    high i -> slow rotation (long range). Returns cos, sin of shape [T, Hd].
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    angles = positions.float()[:, None] * inv_freq[None, :]  # [T, Hd/2]
    angles = torch.cat([angles, angles], dim=-1)  # [T, Hd]
    return angles.cos().to(dtype), angles.sin().to(dtype)



def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [B, heads, T, Hd] by the angles in cos/sin [T, Hd].

    Qwen uses the "rotate half" layout: the first half of the head dims is
    paired with the second half (not neighbouring dims).
    """
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class KVCache:
    """
    Keys/values of all past tokens, in memory reserved once up front.
    Shape of k and v: [layers, B, KV, max_len, Hd]. Slots 0..seq_len-1 are filled.
    """
    def __init__(self, cfg: Qwen2Config, max_len: int, device, dtype, batch_size: int = 1):
        shape = (cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, max_len, cfg.head_dim)
        
        self.k = torch.empty(shape, device=device, dtype=dtype)
        self.v = torch.empty(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.seq_len = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        start = self.seq_len
        end = start + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"KV cache is full: need {end} slots, have {self.max_len}")

        # write only the new tokens
        self.k[layer_idx, :, :, start:end] = k
        self.v[layer_idx, :, :, start:end] = v

        #only one token is written, no copying of previous tokens. no new allocation for the cache update. 

        # return views of the filled part (no copy)
        return self.k[layer_idx, :, :, :end], self.v[layer_idx, :, :, :end]

    def advance(self, n: int) -> None:
        """Call once per forward pass, after all layers have written."""
        self.seq_len += n



class Attention(nn.Module):
    """Causal self-attention with Grouped-Query Attention (GQA).

    Qwen2.5-0.5B has 14 query heads but only 2 key/value heads: every 7 query
    heads share one K/V head. This makes the K/V tensors 7x smaller, which
    will matter a lot once we start caching them (KV cache, a later version).
    """

    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads  # query heads per kv head
        D, Hd = cfg.hidden_size, cfg.head_dim
        # Qwen2 has a bias on q/k/v but not on the output projection.
        self.q_proj = nn.Linear(D, self.n_heads * Hd, bias=True)
        self.k_proj = nn.Linear(D, self.n_kv_heads * Hd, bias=True)
        self.v_proj = nn.Linear(D, self.n_kv_heads * Hd, bias=True)
        self.o_proj = nn.Linear(self.n_heads * Hd, D, bias=False)

    def forward(
        self, 
        x: torch.Tensor, 
        cos: torch.Tensor, 
        sin: torch.Tensor, 
        cache: KVCache | None = None, #keep no cache behviour
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        # 1. project and split into heads: [B, T, heads*Hd] -> [B, heads, T, Hd]
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 2. inject position information into q and k (not v).
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None: 
            k, v = cache.update(layer_idx, k, v)

        # 3. GQA: copy each kv head so there is one per query head.
        k = k.repeat_interleave(self.n_rep, dim=1)  
        v = v.repeat_interleave(self.n_rep, dim=1)

        # 4. fused scaled dot-product attention
        S = k.shape[2]
        P = S - T #already cached 

        mask = None 
        if T > 1 and P > 0: 
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=P)

        out = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=mask, 
            is_causal= (T > 1 and P == 0), #true for normal prefill
        )
        

        # 5. Merge heads back and mix them with the output projection.
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """SwiGLU feed-forward: down( silu(gate(x)) * up(x) )."""

    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        D, I = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# repeated 24 times 
class DecoderLayer(nn.Module):
    """Pre-norm transformer block with two residual connections."""

    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(
        self, 
        h: torch.Tensor, 
        cos: torch.Tensor, 
        sin: torch.Tensor,
        cache: KVCache | None = None, 
        layer_idx: int = 0 
    ) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h), cos, sin, cache, layer_idx)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


# full model 
class Qwen2Model(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen2Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None, last_only: bool = False) -> torch.Tensor:
        """input_ids [B, T] -> logits [B, T, V] for *every* position.

        v0 note: the engine only needs the logits of the last position, but we
        compute all T of them. That is wasted work (and memory: T x 151936
        floats). Kept on purpose -- it is one of the things to fix later.
        """
        B, T = input_ids.shape
        past = cache.seq_len if cache is not None else 0 

        positions = torch.arange(past, past + T, device=input_ids.device)
        cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, self.lm_head.weight.dtype)

        h = self.model.embed_tokens(input_ids)  # [B, T, D]
        for i, layer in enumerate(self.model.layers):
            h = layer(h, cos, sin, cache, i)

        if cache is not None: 
            cache.advance(T)

        if last_only: 
            h = h[:, -1:] # [B, T, D] -> [B. 1, D]


        h = self.model.norm(h)
        return self.lm_head(h)  # [B, T, V] or [B, 1, V]



# load weights - takes weigths and place into the model 
def load_model(model_dir: Path, device: torch.device | str, dtype: torch.dtype) -> Qwen2ForCausalLM:
    model_dir = Path(model_dir)
    cfg = Qwen2Config.from_json(model_dir / "config.json")

    # build the module tree on the "meta" device: shapes only, no memory.
    # the real tensors are plugged in by load_state_dict(assign=True) below,
    # so we never hold two copies of the weights at once.
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)

    state: dict[str, torch.Tensor] = {}
    # merge the shards
    for file in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(file, device=str(device)))
    state = {name: t.to(dtype) for name, t in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if cfg.tie_word_embeddings:
        # tie embeddings here 
        model.lm_head.weight = model.model.embed_tokens.weight
        missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")

    return model.eval()
