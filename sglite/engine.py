"""
version engine: the simplest thing that can generate text.

generation loop (batch size 1):

    ids = prompt
    repeat:
        logits = model(ids)          # run the WHOLE sequence through the model
        next   = sample(logits[-1])  # only the last position matters
        ids    = ids + [next]

there is no KV cache: at step n the model re-reads all prompt_len + n tokens
and recomputes keys/values it already computed at step n-1. So every new
token costs more than the one before it. That is exactly what the benchmark
should show, and what v1 (KV cache) will fix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

# for our case
from .model import Qwen2ForCausalLM, load_model, KVCache

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


@dataclass
class SamplingParams:
    temperature: float = 0.0  
    top_k: int = -1  # -1 => disabled
    top_p: float = 1.0  
    max_tokens: int = 256
    ignore_eos: bool = False  # benchmarks set this so every run has the same length
    seed: int | None = None


# sampling strategies 
def sample(logits: torch.Tensor, p: SamplingParams, generator: torch.Generator | None = None) -> int:
    """pick the next token id from the last position's logits [V]."""
    
    if p.temperature <= 0.0:
        return int(logits.argmax())

    logits = logits.float() / p.temperature

    if p.top_k > 0:
        kth_value = torch.topk(logits, p.top_k).values[-1]
        logits[logits < kth_value] = float("-inf") #remove everything below kth_value
    probs = torch.softmax(logits, dim=-1)

    if p.top_p < 1.0:
        # Keep the smallest set of tokens whose probabilities add up to top_p.
        sorted_probs, sorted_idx = probs.sort(descending=True)
        outside = (sorted_probs.cumsum(-1) - sorted_probs) > p.top_p
        sorted_probs[outside] = 0.0
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    
    return int(torch.multinomial(probs, 1, generator=generator))




class Engine:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, dtype: torch.dtype | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # bf16 on GPU (fast, half the memory); fp32 on CPU (bf16 matmuls are slow there).
        # GPUs older than Ampere (e.g. T4, V100) have no bf16 hardware: use fp16 there.
        if dtype is None:
            if self.device.type != "cuda":
                dtype = torch.float32
            elif torch.cuda.get_device_capability(self.device)[0] >= 8:
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        self.dtype = dtype
        self.model_id = model_id

        # Download only what we need: config, tokenizer and weights.
        self.model_dir = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
        self.model: Qwen2ForCausalLM = load_model(self.model_dir, self.device, self.dtype)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        # find stop tokens
        gen_cfg = json.loads((self.model_dir / "generation_config.json").read_text())
        eos = gen_cfg.get("eos_token_id", [])
        self.eos_ids: set[int] = set(eos if isinstance(eos, list) else [eos])

    # text <-> tokens 
    def chat_prompt(self, user_message: str, system: str = DEFAULT_SYSTEM) -> str:
        """Qwen's ChatML format, written out instead of using a Jinja template."""
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


    # generation loop
    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], params: SamplingParams) -> Iterator[int]:
        """Yield generated token ids one at a time.

        Each yield happens after `.item()`-style conversion to a Python int,
        which forces the GPU to finish its work. That makes wall-clock timing
        around each yield honest (no async kernels still running).
        """
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(params.seed)

        # prompt -> tensor
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)  # [1, T]
        cache = KVCache(self.model.cfg, max_len=len(prompt_ids) + params.max_tokens, device=self.device, dtype=self.dtype)

        for _ in range(params.max_tokens):
            logits = self.model(ids, cache, last_only=True)  # [1, 1, V]: full recompute, every step, which is expensive for longer context

            next_id = sample(logits[0, -1], params, generator)
            yield next_id
            
            if next_id in self.eos_ids and not params.ignore_eos:
                return
            ids = torch.tensor([[next_id]], device=self.device)


    def generate_text(self, prompt: str, params: SamplingParams) -> str:
        out = [t for t in self.generate(self.encode(prompt), params)]
        return self.decode(out)
