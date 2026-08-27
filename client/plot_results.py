"""Chart a loadgen sweep.

    python client/plot_results.py results/run-closed-20260821-160000-summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        summaries = sorted(Path(__file__).resolve().parent.parent.glob("results/*-summary.json"),
                           key=lambda p: p.stat().st_mtime)
        if not summaries:
            raise SystemExit("usage: plot_results.py results/<tag>-summary.json")
        path = summaries[-1]
        print(f"using most recent: {path}")
    else:
        path = Path(sys.argv[1])

    data = json.loads(path.read_text())
    rows = data["rows"]
    x = [r["label"] for r in rows]
    mode = data["config"].get("mode", "closed")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(f"vLLM serving sweep — {data['config'].get('model')} ({mode} loop)", fontsize=12)

    def line(ax, series, title, ylabel):
        for name, key, style in series:
            ax.plot(x, [r.get(key, 0) for r in rows], style, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    line(axes[0][0], [("p50", "ttft_p50_ms", "o-"), ("p95", "ttft_p95_ms", "s--")],
         "Time to first token", "ms")
    line(axes[0][1], [("p50", "tpot_p50_ms", "o-"), ("p95", "tpot_p95_ms", "s--")],
         "Time per output token", "ms/token")
    line(axes[1][0], [("output tok/s", "out_tok_per_s", "o-")],
         "Throughput", "tokens/s")
    line(axes[1][1], [("peak running", "peak_running", "o-"),
                      ("peak queued", "peak_waiting", "s--")],
         "Server-side queue (from /metrics)", "requests")

    for ax in axes.flat:
        ax.set_xlabel("concurrency" if mode == "closed" else "arrival rate")

    fig.tight_layout()
    out = path.with_name(path.stem.replace("-summary", "") + ".png")
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
