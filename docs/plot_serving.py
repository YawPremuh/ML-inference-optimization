"""Regenerate docs/serving.png with python docs/plot_serving.py (requires matplotlib)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "results/serving.csv").open() as f:
    rows = list(csv.DictReader(f))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.subplots_adjust(top=.72, bottom=.19, wspace=.25, left=.07, right=.96)
fig.text(.055, .88, "ResNet-18 under concurrent load", fontsize=20, weight="bold", color="#152b43")
fig.text(.055, .795, "Two PyTorch pods   /   2 CPUs per pod   /   4 intra-op threads   /   320 requests per point",
         fontsize=11, color="#456077")
for ax, key, title in zip(axes, ["rps", "p95_ms"], ["Throughput (requests/s)", "Client P95 (ms)"]):
    for image, label, color, marker in [
        ("threads-v1", "Synchronous", "#657890", "s"),
        ("async-v1", "Worker pool", "#007b71", "o"),
    ]:
        series = [r for r in rows if r["image"] == image]
        ax.plot([r["clients"] for r in series], [float(r[key]) for r in series],
                label=label, color=color, marker=marker, linewidth=2.5)
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.set_xlabel("Concurrent clients", labelpad=6)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#dce4eb")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(frameon=False, loc="lower left" if key == "rps" else "upper left")
fig.savefig(root / "serving.png", dpi=160)
