"""Plot recorded wall times from https://github.com/uwplasma/ESSOS/pull/351."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CODES = ("ESSOS", "FIRM3D", "SIMPLE", "SIMSOPT", "DESC")
# First and repeat wall times in seconds, in CODES order. None marks a timeout.
CASES = (
    (
        "Circular tokamak",
        "All five agree on 256/256 fates",
        ((40.013, 13.539), (53.523, 51.388), (53.929, 53.029), (448.866, 434.118), (1010.746, None)),
    ),
    (
        "Quasi-axisymmetric stellarator",
        "ESSOS matches 252/253 consensus fates",
        ((57.131, 24.319), (87.787, 81.016), (21.956, 20.648), (468.00, 460.716), (974.929, 812.216)),
    ),
)
REPEAT = "#12696D"
FIRST = "#9A4915"
OUTPUT = Path(__file__).with_name("readme_matched_benchmark.webp")

print("Plotting matched alpha benchmark timings", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45), facecolor="white")
fig.subplots_adjust(left=0.10, right=0.98, bottom=0.28, top=0.76, wspace=0.35)

for ax, (title, agreement, times) in zip(axes, CASES):
    ax.set_title(title, loc="left", y=1.14, fontsize=13, fontweight="bold")
    ax.text(0, 1.045, agreement, transform=ax.transAxes, fontsize=10)
    ax.set(xscale="log", xlim=(9, 2200), ylim=(4.6, -0.6), facecolor="white")
    ax.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1,000"])
    ax.set_yticks(range(len(CODES)), CODES)
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.tick_params(axis="both", length=0, labelsize=10, pad=6)
    ax.grid(axis="x", color="#D6DEE2", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row, (first, repeat) in enumerate(times):
        elapsed = first if repeat is None else repeat
        color, marker = (FIRST, "s") if repeat is None else (REPEAT, "o")
        ax.plot(elapsed, row, color=color, marker=marker, markersize=6, linestyle="none")
        label = f"{elapsed:,.1f}" if elapsed < 100 else f"{elapsed:,.0f}"
        ax.annotate(label, (elapsed, row), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10)

fig.supxlabel("Wall time (seconds, log scale)", fontsize=11, y=0.135)
fig.legend(
    handles=[
        Line2D([], [], color=REPEAT, marker="o", linestyle="none", label="Repeat call"),
        Line2D([], [], color=FIRST, marker="s", linestyle="none", label="First call (DESC repeat timed out)"),
    ],
    loc="lower center", ncol=2, frameon=False, fontsize=10, handletextpad=0.3,
)
fig.savefig(OUTPUT, dpi=160, pil_kwargs={"lossless": True, "method": 6})
plt.close(fig)
print(f"Wrote {OUTPUT.name}", flush=True)
