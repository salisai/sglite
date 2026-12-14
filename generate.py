"""
Talk to the engine from the command line.

    uv run python generate.py "Explain what a KV cache is in two sentences."
    uv run python generate.py "Write a haiku about GPUs" --temperature 0.7 --top-p 0.8
"""

import argparse
import time

from sglite import VERSION, Engine, SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="Introduce yourself in one sentence.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--raw", action="store_true", help="send the prompt as-is, without the chat template")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    engine = Engine(device=args.device)
    print(f"[sglite {VERSION}] loaded {engine.model_id} on {engine.device} ({engine.dtype}) "
          f"in {time.perf_counter() - t0:.1f}s\n")

    text = args.prompt if args.raw else engine.chat_prompt(args.prompt)
    prompt_ids = engine.encode(text)
    params = SamplingParams(args.temperature, args.top_k, args.top_p, args.max_tokens, seed=args.seed)

    # Stream: decode everything generated so far and print only the new part.
    # (Decoding token by token can split multi-byte characters.)
    out_ids: list[int] = []
    printed = ""
    start = time.perf_counter()
    first = None
    for tok in engine.generate(prompt_ids, params):
        if first is None:
            first = time.perf_counter() - start
        out_ids.append(tok)
        text_so_far = engine.decode(out_ids)
        if not text_so_far.endswith("�"):  # wait for an incomplete character
            print(text_so_far[len(printed):], end="", flush=True)
            printed = text_so_far
    total = time.perf_counter() - start

    n = len(out_ids)
    decode_rate = (n - 1) / (total - first) if n > 1 else float("nan")
    print(f"\n\n[prompt {len(prompt_ids)} tok | generated {n} tok | "
          f"TTFT {first * 1000:.0f} ms | decode {decode_rate:.1f} tok/s | total {total:.2f}s]")


if __name__ == "__main__":
    main()
