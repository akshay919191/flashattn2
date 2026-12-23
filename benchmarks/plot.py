"""Render the paired, dense and causal benchmark panels from a compare.py run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def plot(rows, direction, out, backend):
    subset = [r for r in rows if r["direction"] == direction]
    dims = sorted({int(r["D"]) for r in subset})
    lengths = sorted({int(r["N"]) for r in subset})
    index = {(int(r["D"]), int(r["N"]), r["causal"]): r for r in subset}
    if len(index) != len(subset) or len(index) != 2 * len(dims) * len(lengths):
        raise ValueError("Expected one complete sweep with both masks")
    label = "PyTorch Flash SDPA" if backend == "flash" else "PyTorch SDPA"
    series = [("custom", "Tuned", "#047968"), ("sdpa", label, "#3857af")]
    if "baseline_ms" in subset[0]:
        series.insert(0, ("baseline", "Original", "#9caec1"))
    width = 0.78 / len(series)
    ink = "#132942"
    fig, axes = plt.subplots(2, len(dims), squeeze=False, sharey=True,
                             figsize=(max(10, 4.2 * len(dims)), 6.5))
    fig.subplots_adjust(left=.085, right=.975, bottom=.13, top=.77, hspace=.54, wspace=.13)
    title = "Forward" if direction == "fwd" else "Backward"
    fig.text(.055, .91, title + " throughput", color=ink, weight="bold", size=20)
    fig.text(.055, .855, f"FP16    /    batch {subset[0]['B']}    /    {subset[0]['H']} heads"
             "    /    higher is better", color="#50657a", size=11)
    fig.legend(handles=[Patch(color=c, label=label) for _, label, c in series],
               frameon=False, ncol=len(series), loc="upper right",
               bbox_to_anchor=(.98, .95), fontsize=11, handlelength=1.2)
    for i, mask in enumerate(["Dense", "Causal"]):
        for j, d in enumerate(dims):
            ax = axes[i, j]
            for k, (key, _, color) in enumerate(series):
                x = [x + width * (k - (len(series)-1)/2) for x in range(len(lengths))]
                values = [float(index[d, n, str(bool(i))][key + "_tflops"]) for n in lengths]
                ax.bar(x, values, width * .94, color=color)
            ax.set_title(f"{mask}   ·   D = {d}", loc="left", color=ink, weight="bold", size=12)
            ax.set_xticks(range(len(lengths)), [f"{n:,}" for n in lengths])
            ax.tick_params(length=0, pad=6, colors="#50657a")
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", color="#e0e7ef")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            if j == 0:
                ax.set_ylabel("TFLOP/s", color=ink)
    axes[0, 0].set_ylim(bottom=0)
    fig.text(.53, .035, "Sequence length", ha="center", color=ink, size=11)
    fig.savefig(out / f"{direction}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("benchmarks/results/compare.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    with args.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    metadata = args.csv.with_suffix(".json")
    backend = json.loads(metadata.read_text())["backend"] if metadata.exists() else "auto"
    args.out.mkdir(parents=True, exist_ok=True)
    for direction in ("fwd", "bwd"):
        plot(rows, direction, args.out, backend)


if __name__ == "__main__":
    main()
