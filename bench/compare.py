"""
Compare benchmark results across engine versions.

    uv run python -m bench.compare                 # markdown tables for every device
    uv run python -m bench.compare --plot          # also save ITL curves (needs matplotlib)

Only results from the same device (and same suite) are compared with each
other: a v3 number from an H100 says nothing about a v2 number from a laptop.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


def version_key(v: str):
    # natural sort: v2 < v10
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", v)]


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def load_groups() -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for f in RESULTS_DIR.glob("*.json"):
        r = json.loads(f.read_text())
        device = f.stem[len(r["version"]) + 1:]  # "<version>_<device>[_quick]"
        groups[device].append(r)
    for runs in groups.values():
        runs.sort(key=lambda r: version_key(r["version"]))
    return groups


def print_tables(device: str, runs: list[dict]) -> None:
    env = runs[-1]["env"]
    print(f"\n## {device}  ({env['gpu'] or env['cpu']}, {env['dtype']})\n")
    base = runs[0]
    scenarios = list(dict.fromkeys(s for r in runs for s in r["scenarios"]))
    for name in scenarios:
        rows = [r for r in runs if name in r["scenarios"]]
        s0 = rows[0]["scenarios"][name]
        print(f"### {name}: prompt {s0['prompt_len']} -> output {s0['output_len']} tokens\n")
        print("| version | TTFT ms | TPOT ms | decode tok/s | ITL first -> last ms | e2e s | speedup | peak MB |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        base_e2e = rows[0]["scenarios"][name]["e2e_s"]
        for r in rows:
            s = r["scenarios"][name]
            mem = f"{s['peak_mem_mb']:.0f}" if s["peak_mem_mb"] is not None else "n/a"
            print(f"| {r['version']} | {s['ttft_ms']:.1f} | {s['tpot_ms']:.2f} | {s['decode_tok_s']:.1f} | "
                  f"{s['itl_ms'][0]:.2f} -> {s['itl_ms'][-1]:.2f} | {s['e2e_s']:.2f} | "
                  f"{base_e2e / s['e2e_s']:.2f}x | {mem} |")
        print()

    print(f"### output fingerprint (greedy, vs {base['version']})\n")
    for r in runs:
        d = first_divergence(base["fingerprint"]["ids"], r["fingerprint"]["ids"])
        status = "identical" if d is None else f"differs from token {d}"
        print(f"- {r['version']}: {status}")


def plot(device: str, runs: list[dict]) -> None:
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(s for r in runs for s in r["scenarios"]))
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5 * len(scenarios), 3.8), squeeze=False)
    for ax, name in zip(axes[0], scenarios):
        for r in runs:
            if name in r["scenarios"]:
                ax.plot(r["scenarios"][name]["itl_ms"], label=r["version"], linewidth=1.2)
        ax.set_title(name)
        ax.set_xlabel("output token #")
        ax.set_ylabel("inter-token latency (ms)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"ITL per token: {device}")
    fig.tight_layout()
    out = RESULTS_DIR / f"itl_{device}.png"
    fig.savefig(out, dpi=120)
    print(f"\nsaved {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    groups = load_groups()
    if not groups:
        print(f"no results in {RESULTS_DIR}; run `python -m bench.benchmark` first")
    for device, runs in sorted(groups.items()):
        print_tables(device, runs)
        if args.plot:
            plot(device, runs)


if __name__ == "__main__":
    main()
