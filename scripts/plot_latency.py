#!/usr/bin/env python3
"""画 pointer-chase 延迟曲线（log2 x 轴）。

用法: python3 scripts/plot_latency.py results/latency.csv [--y ns_per_load]
"""

import argparse
import csv
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None, help="输出 png 路径（默认与 csv 同名）")
    ap.add_argument(
        "--y", default="cycles_per_load", choices=["cycles_per_load", "ns_per_load"]
    )
    args = ap.parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        sys.exit("需要 matplotlib: pip install matplotlib")

    series = {}
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            series.setdefault(row["op"], []).append(
                (int(row["size_bytes"]), float(row[args.y]))
            )

    if not series:
        sys.exit(f"{args.csv} 里没有数据")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for op, pts in sorted(series.items()):
        pts.sort()
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker="o",
            ms=3,
            lw=1.2,
            label=f"ld.global.{op}",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("working set (bytes)")
    ax.set_ylabel(
        "latency (cycles/load)" if "cycles" in args.y else "latency (ns/load)"
    )
    ax.set_title("pointer-chase latency vs working-set size")
    ax.grid(True, which="both", alpha=0.3)

    def fmt(x, _):
        if x >= 1 << 20:
            return f"{x / (1 << 20):g}M"
        if x >= 1 << 10:
            return f"{x / (1 << 10):g}K"
        return f"{x:g}"

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    ax.legend()
    out = args.out or args.csv.rsplit(".", 1)[0] + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"[plot] {out}")


if __name__ == "__main__":
    main()
