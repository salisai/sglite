"""
The fixed benchmark. Run it after every new engine version, on the same
hardware, and never change the workload, or old and new numbers stop being
comparable.

    uv run python -m bench.benchmark            # full suite (use a GPU)
    uv run python -m bench.benchmark --quick    # tiny smoke run (fine on a laptop CPU)

Warmup: one tiny untimed run after loading the model (CUDA context, allocator),
then, before each scenario, --warmup untimed runs of that exact scenario, so
kernel selection and memory growth for its shapes happen outside the timing.

What is measured, per scenario (median over --repeats timed runs):

    TTFT   time to first token: prompt processing ("prefill") + 1 token
    TPOT   time per output token after the first (the "decode" speed)
    ITL    inter-token latency: the gap before every single token, saved as
           a curve so you can *see* how it changes over the generation
    decode tok/s   = 1000 / TPOT
    prefill tok/s  = prompt_len / TTFT
    e2e            total wall time for the request
    peak mem       max GPU memory allocated (CUDA only)

Every run is greedy with ignore_eos=True, so it always produces exactly
output_len tokens and the work done is identical between versions.
A separate greedy chat generation is stored as an output fingerprint, so
compare.py can tell you if an optimization changed the model's answers.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from sglite import VERSION, Engine, SamplingParams

RESULTS_DIR = Path(__file__).parent / "results"

# name: (prompt_len, output_len). Do not edit these: add new ones instead.
SUITE = {
    "short": (64, 128),  # a typical chat turn
    "long_prompt": (1024, 128),  # prefill-heavy: summarising a document
    "long_output": (64, 512),  # decode-heavy: writing an essay
}
QUICK_SUITE = {"quick": (32, 32)}

FINGERPRINT_PROMPT = "Explain what a large language model is in three sentences."
FINGERPRINT_TOKENS = 64

# Fixed filler text; tiled and cut to the exact prompt length we want.
FILLER = (
    "The history of computing is a story of abstraction. Early machines were "
    "programmed by rewiring circuits, then by punching cards, then by writing "
    "assembly, and finally by expressing ideas in high level languages that "
    "compilers translate into instructions. Each layer hides the one below it, "
    "letting people think about problems instead of transistors. "
)


def make_prompt(engine: Engine, n_tokens: int) -> list[int]:
    base = engine.encode(FILLER)
    reps = n_tokens // len(base) + 1
    return (base * reps)[:n_tokens]


def sync(engine: Engine) -> None:
    if engine.device.type == "cuda":
        torch.cuda.synchronize()


def run_once(engine: Engine, prompt_ids: list[int], output_len: int) -> dict:
    params = SamplingParams(temperature=0.0, max_tokens=output_len, ignore_eos=True)
    sync(engine)
    stamps = []
    start = time.perf_counter()
    for _ in engine.generate(prompt_ids, params):
        stamps.append(time.perf_counter())  # generate() yields Python ints, so the GPU is done
    assert len(stamps) == output_len, f"expected {output_len} tokens, got {len(stamps)}"

    ttft = stamps[0] - start
    e2e = stamps[-1] - start
    itl = [b - a for a, b in zip(stamps, stamps[1:])]
    tpot = (e2e - ttft) / (output_len - 1)
    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": tpot * 1000,
        "decode_tok_s": 1 / tpot,
        "prefill_tok_s": len(prompt_ids) / ttft,
        "e2e_s": e2e,
        "output_tok_s": output_len / e2e,
        "itl_ms": [round(x * 1000, 3) for x in itl],
    }


def run_scenario(engine: Engine, prompt_len: int, output_len: int, repeats: int, warmup: int) -> dict:
    prompt_ids = make_prompt(engine, prompt_len)
    for _ in range(warmup):  # same shapes as the timed runs; results discarded
        run_once(engine, prompt_ids, output_len)
    if engine.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    runs = [run_once(engine, prompt_ids, output_len) for _ in range(repeats)]

    summary = {"prompt_len": prompt_len, "output_len": output_len, "repeats": repeats, "warmup": warmup}
    for key in ["ttft_ms", "tpot_ms", "decode_tok_s", "prefill_tok_s", "e2e_s", "output_tok_s"]:
        values = [r[key] for r in runs]
        summary[key] = statistics.median(values)
        summary[key + "_min"] = min(values)
        summary[key + "_max"] = max(values)
    # Keep the ITL curve of the median run (by e2e).
    median_run = sorted(runs, key=lambda r: r["e2e_s"])[len(runs) // 2]
    summary["itl_ms"] = median_run["itl_ms"]
    summary["peak_mem_mb"] = (
        torch.cuda.max_memory_allocated() / 2**20 if engine.device.type == "cuda" else None
    )
    return summary


def environment(engine: Engine) -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    gpu = torch.cuda.get_device_name(0) if engine.device.type == "cuda" else None
    return {
        "device": str(engine.device),
        "gpu": gpu,
        "cpu": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": str(engine.dtype).replace("torch.", ""),
        # Remote runs (e.g. scripts/modal_bench.py) have no .git: the caller passes these in.
        "git_commit": os.environ.get("SGLITE_GIT_COMMIT") or git("rev-parse", "--short", "HEAD"),
        "git_dirty": (os.environ["SGLITE_GIT_DIRTY"] == "1") if "SGLITE_GIT_DIRTY" in os.environ
        else bool(git("status", "--porcelain", "--", "sglite")),
    }


def device_slug(env: dict) -> str:
    if env["gpu"] is None:
        return "cpu"
    name = env["gpu"].lower().replace("nvidia", "").replace("geforce", "")
    return "-".join(name.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny workload for a smoke test")
    ap.add_argument("--scenarios", nargs="*", help=f"subset of {list(SUITE)}")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1, help="untimed runs of each scenario before timing")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default=VERSION, help="label for this run (defaults to sglite.VERSION)")
    args = ap.parse_args()

    suite = QUICK_SUITE if args.quick else SUITE
    if args.scenarios:
        suite = {name: SUITE[name] for name in args.scenarios}

    t0 = time.perf_counter()
    engine = Engine(device=args.device)
    load_s = time.perf_counter() - t0
    env = environment(engine)
    print(f"[bench] sglite {args.tag} | {engine.model_id} | {env['gpu'] or env['cpu']} | {env['dtype']}")
    n_params = sum(p.numel() for p in engine.model.parameters())
    weight_mb = sum(p.numel() * p.element_size() for p in engine.model.parameters()) / 2**20

    print("[bench] warmup ...")
    run_once(engine, make_prompt(engine, 16), 8)

    results = {}
    for name, (prompt_len, output_len) in suite.items():
        print(f"[bench] {name}: prompt={prompt_len} output={output_len} "
              f"warmup {args.warmup} + timed x{args.repeats} ...", flush=True)
        r = run_scenario(engine, prompt_len, output_len, args.repeats, args.warmup)
        results[name] = r
        itl = r["itl_ms"]
        print(f"        TTFT {r['ttft_ms']:.1f} ms | TPOT {r['tpot_ms']:.2f} ms | "
              f"decode {r['decode_tok_s']:.1f} tok/s | e2e {r['e2e_s']:.2f} s | "
              f"ITL first {itl[0]:.2f} ms -> last {itl[-1]:.2f} ms")

    # Output fingerprint: does this version still produce the same text?
    fp_ids = list(engine.generate(
        engine.encode(engine.chat_prompt(FINGERPRINT_PROMPT)),
        SamplingParams(temperature=0.0, max_tokens=FINGERPRINT_TOKENS),
    ))

    report = {
        "version": args.tag,
        "model": engine.model_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "env": env,
        "model_load_s": load_s,
        "n_params": n_params,
        "weight_mb": weight_mb,
        "scenarios": results,
        "fingerprint": {"prompt": FINGERPRINT_PROMPT, "ids": fp_ids, "text": engine.decode(fp_ids)},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    out = RESULTS_DIR / f"{args.tag}_{device_slug(env)}{suffix}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[bench] saved {out}")


if __name__ == "__main__":
    main()
