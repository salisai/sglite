"""
Is our hand-written model actually Qwen2.5? Compare it with the official
Hugging Face `transformers` implementation on the same weights.

    uv run --group check python -m bench.check_correctness

Checks:
  1. logits for a prompt: max absolute difference over all positions
  2. greedy generation: both produce the same tokens

Run this after every change that touches the math (attention, caching,
kernels...). Speed means nothing if the answers are wrong.
"""

from __future__ import annotations

import argparse

import torch

from sglite import Engine, SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--tokens", type=int, default=32)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    engine = Engine(device=args.device)
    ref = AutoModelForCausalLM.from_pretrained(
        engine.model_dir, dtype=engine.dtype, attn_implementation="eager"
    ).to(engine.device).eval()

    prompt = engine.chat_prompt("What is the capital of France? Answer in one word, then explain why.")
    ids = engine.encode(prompt)
    x = torch.tensor([ids], device=engine.device)

    with torch.inference_mode():
        ours = engine.model(x).float()
        theirs = ref(x).logits.float()
    diff = (ours - theirs).abs().max().item()
    same_argmax = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    tol = 1e-3 if engine.dtype == torch.float32 else 0.5
    print(f"logits   max |diff| = {diff:.2e}  (tolerance {tol:g} for {engine.dtype})")
    print(f"         top-1 agreement over {len(ids)} positions = {same_argmax:.1%}")

    ours_ids = list(engine.generate(ids, SamplingParams(temperature=0.0, max_tokens=args.tokens, ignore_eos=True)))
    with torch.inference_mode():
        theirs_ids = ref.generate(
            x, max_new_tokens=args.tokens, min_new_tokens=args.tokens, do_sample=False,
            # Qwen's generation_config sets repetition_penalty=1.05; plain greedy has none.
            repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
        )[0, len(ids):].tolist()
    match = ours_ids == theirs_ids
    print(f"greedy   {args.tokens} tokens identical: {match}")
    print(f"         ours  : {engine.decode(ours_ids)!r}")
    if not match:
        print(f"         theirs: {engine.decode(theirs_ids)!r}")

    ok = diff < tol and match
    print("\nPASS" if ok else "\nFAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
