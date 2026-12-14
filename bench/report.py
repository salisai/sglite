"""
Turn the benchmark JSONs of one device into README material: charts + tables.

    uv run --group plot python -m bench.report --device tesla-t4              # latest version
    uv run --group plot python -m bench.report --device tesla-t4 --version v1

Writes, into bench/results/ (every file is prefixed with the version, so a new
version never overwrites an older version's images or tables):
    <version>_<device>_overview.png   ITL curves + TTFT / decode / e2e per scenario
    <version>_<device>_versions.png   ITL per scenario for every version up to this one
    <version>_<device>_report.md      markdown tables (also printed to stdout)

Versions newer than --version are left out, so re-making an old report gives
the same picture it had when it was first made.

If bench/results/<version>_<device>_correctness.txt exists (written by
scripts/modal_bench.py), its PASS/FAIL line is included in the report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bench.compare import RESULTS_DIR, first_divergence, load_groups

# Reference categorical palette, light mode, in fixed slot order (never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

SCENARIO_LABEL = {
    "short": "short (64 → 128)",
    "long_prompt": "long_prompt (1024 → 128)",
    "long_output": "long_output (64 → 512)",
    "quick": "quick (32 → 32)",
}


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_panel(ax, names, values, fmt, title, unit) -> None:
    colors = [SERIES[i] for i in range(len(names))]
    bars = ax.bar(range(len(names)), values, color=colors, width=0.6,
                  edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(range(len(names)), names, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylabel(unit, color=INK_2, fontsize=9)
    ax.set_ylim(0, max(values) * 1.18)
    style_axes(ax)


def overview_png(device: str, run: dict) -> Path:
    import matplotlib.pyplot as plt

    sc = run["scenarios"]
    names = list(sc)
    env = run["env"]

    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.45, wspace=0.28)

    # Top: ITL curves, one line per scenario, direct-labelled at the end.
    ax = fig.add_subplot(gs[0, :])
    for i, name in enumerate(names):
        itl = sc[name]["itl_ms"]
        x = range(2, len(itl) + 2)  # itl[k] is the gap before token k+2
        ax.plot(x, itl, color=SERIES[i], linewidth=2,
                label=f"{SCENARIO_LABEL.get(name, name)}:  {itl[0]:.1f} → {itl[-1]:.1f} ms")
    ax.set_title("Inter-token latency: the gap before each generated token",
                 loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("output token #", color=INK_2, fontsize=9)
    ax.set_ylabel("ms", color=INK_2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper right",
              title="scenario: first → last ITL", title_fontsize=9)
    style_axes(ax)

    bar_panel(fig.add_subplot(gs[1, 0]), names, [sc[n]["ttft_ms"] for n in names],
              "{:.1f}", "TTFT (lower is better)", "ms")
    bar_panel(fig.add_subplot(gs[1, 1]), names, [sc[n]["decode_tok_s"] for n in names],
              "{:.1f}", "Decode speed (higher is better)", "tokens / s")
    bar_panel(fig.add_subplot(gs[1, 2]), names, [sc[n]["e2e_s"] for n in names],
              "{:.2f}", "End-to-end time (lower is better)", "s")

    hw = env["gpu"] or env["cpu"]
    fig.suptitle(f"sglite {run['version']}  ·  {hw}  ·  {env['dtype']}  ·  batch 1, greedy, "
                 f"{next(iter(sc.values())).get('warmup', 0)} warmup + median of "
                 f"{next(iter(sc.values()))['repeats']} runs",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    out = RESULTS_DIR / f"{run['version']}_{device}_overview.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def versions_png(device: str, runs: list[dict]) -> Path:
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(s for r in runs for s in r["scenarios"]))
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios), 3.8),
                             squeeze=False, facecolor="white")
    for ax, name in zip(axes[0], scenarios):
        for i, r in enumerate(runs):  # colour follows the version, by version order
            if name in r["scenarios"]:
                itl = r["scenarios"][name]["itl_ms"]
                ax.plot(range(2, len(itl) + 2), itl, color=SERIES[i % len(SERIES)],
                        linewidth=2, label=r["version"])
        ax.set_title(SCENARIO_LABEL.get(name, name), loc="left", fontsize=11, color=INK)
        ax.set_xlabel("output token #", color=INK_2, fontsize=9)
        ax.set_ylabel("ITL (ms)", color=INK_2, fontsize=9)
        ax.set_ylim(bottom=0)
        style_axes(ax)
        if len(runs) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle(f"ITL per token, {' vs '.join(r['version'] for r in runs)} · {device}", x=0.02, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    out = RESULTS_DIR / f"{runs[-1]['version']}_{device}_versions.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def correctness_line(version: str, device: str) -> str | None:
    f = RESULTS_DIR / f"{version}_{device}_correctness.txt"
    if not f.exists():
        return None
    lines = [l.strip() for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    verdict = lines[-1] if lines else "?"
    logits = next((l for l in lines if l.startswith("logits")), "")
    greedy = next((l for l in lines if l.startswith("greedy")), "")
    return f"**{verdict}** vs Hugging Face `transformers`: `{logits}`; `{greedy}`"


def markdown(device: str, runs: list[dict]) -> str:
    latest = runs[-1]
    env = latest["env"]
    hw = env["gpu"] or env["cpu"]
    md = []
    md.append(f"**Hardware:** {hw} · {env['dtype']} · torch {env['torch']} · CUDA {env['cuda']} · "
              f"commit `{env['git_commit']}`{' (dirty)' if env['git_dirty'] else ''} · {latest['timestamp']}  ")
    md.append(f"**Model:** {latest['model']} · {latest['n_params'] / 1e6:.0f}M params · "
              f"{latest['weight_mb']:.0f} MB of weights · load {latest['model_load_s']:.1f} s  ")
    check = correctness_line(latest["version"], device)
    if check:
        md.append(f"**Correctness:** {check}")
    md.append("")

    s0 = next(iter(latest["scenarios"].values()))
    md.append(f"#### {latest['version']}: all metrics (median, min–max over {s0['repeats']} timed runs, "
              f"after {s0.get('warmup', 0)} warmup run per scenario)\n")
    md.append("| scenario | prompt → output | TTFT ms | TPOT ms | decode tok/s | prefill tok/s | "
              "output tok/s | e2e s | ITL first → last ms | peak MB |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def rng(s, k, f):
        return f"{s[k]:{f}} <sub>({s[k + '_min']:{f}}–{s[k + '_max']:{f}})</sub>"

    for name, s in latest["scenarios"].items():
        mem = f"{s['peak_mem_mb']:.0f}" if s["peak_mem_mb"] is not None else "n/a"
        md.append(f"| `{name}` | {s['prompt_len']} → {s['output_len']} | {rng(s, 'ttft_ms', '.1f')} | "
                  f"{rng(s, 'tpot_ms', '.2f')} | {rng(s, 'decode_tok_s', '.1f')} | "
                  f"{s['prefill_tok_s']:.0f} | {s['output_tok_s']:.1f} | {rng(s, 'e2e_s', '.2f')} | "
                  f"{s['itl_ms'][0]:.2f} → {s['itl_ms'][-1]:.2f} | {mem} |")
    md.append("")

    if len(runs) > 1:
        md.append(f"#### All versions on {device} (speedup = e2e vs {runs[0]['version']})\n")
        md.append("| scenario | version | TTFT ms | TPOT ms | decode tok/s | e2e s | speedup | peak MB |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for name in dict.fromkeys(n for r in runs for n in r["scenarios"]):
            rows = [r for r in runs if name in r["scenarios"]]
            base = rows[0]["scenarios"][name]["e2e_s"]
            for r in rows:
                s = r["scenarios"][name]
                mem = f"{s['peak_mem_mb']:.0f}" if s["peak_mem_mb"] is not None else "n/a"
                md.append(f"| `{name}` | {r['version']} | {s['ttft_ms']:.1f} | {s['tpot_ms']:.2f} | "
                          f"{s['decode_tok_s']:.1f} | {s['e2e_s']:.2f} | {base / s['e2e_s']:.2f}x | {mem} |")
        md.append("")

    md.append(f"#### Output fingerprint (greedy, {len(latest['fingerprint']['ids'])} tokens)\n")
    md.append(f"> **Prompt:** {latest['fingerprint']['prompt']}  ")
    md.append(f"> **{latest['version']}:** {latest['fingerprint']['text'].strip()}")
    md.append("")
    if len(runs) > 1:
        for r in runs[1:]:
            d = first_divergence(runs[0]["fingerprint"]["ids"], r["fingerprint"]["ids"])
            md.append(f"- {r['version']}: " + ("identical to " + runs[0]["version"] if d is None
                                              else f"differs from {runs[0]['version']} at token {d}"))
        md.append("")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, help="device slug, e.g. tesla-t4 or cpu_quick")
    ap.add_argument("--version", default=None, help="report for this version (default: newest)")
    args = ap.parse_args()
    groups = load_groups()
    if args.device not in groups:
        raise SystemExit(f"no results for {args.device!r}; have {sorted(groups)}")
    runs = groups[args.device]  # sorted by version
    if args.version:
        have = [r["version"] for r in runs]
        if args.version not in have:
            raise SystemExit(f"no {args.version} result for {args.device}; have {have}")
        runs = runs[: have.index(args.version) + 1]
    version = runs[-1]["version"]
    overview_png(args.device, runs[-1])
    versions_png(args.device, runs)
    md = markdown(args.device, runs)
    (RESULTS_DIR / f"{version}_{args.device}_report.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print(md)


if __name__ == "__main__":
    main()
