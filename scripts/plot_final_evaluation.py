"""Render the descriptive fold-1 test figure from the frozen evaluation JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/pbmc/fold1/evaluation.json"
OUTPUT = ROOT / "figures/final"


def main():
    result = json.loads(EVALUATION.read_text())
    names = ["main_reg_s0", "adaln_reg_s0", "xchrom_tf_s0"]
    labels = ["Cross-attention", "adaLN", "TF-input XChrom"]
    grids = ["test_metacells_x_train_chroms", "test_metacells_x_chr8_chr9"]
    contrast = [result["models"][name]["grids"][grids[1]]["strata"]["combined"]["metrics"]["differential"]["contrast"]
                for name in names]
    correlations = np.array([[result["models"][name]["grids"][grid]["strata"][stratum]["metrics"]["all"]["pearson_mean"]
                              for grid in grids for stratum in ("seen", "heldout")] for name in names])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.hashsalt": "pbmc-final-evaluation-2026-11-29"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.3),
                                     gridspec_kw={"width_ratios": [1, 1.5]})
    fig.subplots_adjust(left=0.15, right=0.96, top=0.70, bottom=0.23, wspace=0.57)
    fig.suptitle("PBMC final test: fold 1 / seed 0", x=0.05, y=0.97, ha="left",
                 fontsize=17, fontweight="bold")
    fig.text(0.05, 0.88, "56 test metacells · 31 seen / 25 held-out B cells · descriptive results; no confidence intervals",
             fontsize=10, color="#444444")
    y = np.arange(3)
    left.barh(y, contrast, color=["#2c6f8e", "#6895a8", "#b35b42"], height=0.52)
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.set_xlim(-0.15, 0.36)
    left.axvline(0, color="#777777", linewidth=0.8)
    left.set_xlabel("Cross-fitted contrast Pearson")
    left.set_title("A  Lineage contrast on chr8/chr9", loc="left", fontsize=11, pad=17)
    for i, value in enumerate(contrast):
        left.text(value + 0.009 if value >= 0 else value / 2, i, f"{value:.3f}",
                  ha="left" if value >= 0 else "center", va="center",
                  color="#222222" if value >= 0 else "white", fontsize=10 if value >= 0 else 9)
    left.spines[["top", "right", "left"]].set_visible(False)
    left.tick_params(axis="y", length=0)
    im = right.imshow(correlations, cmap="RdBu", norm=TwoSlopeNorm(0, vmin=-0.5, vmax=0.5), aspect="auto")
    right.set_xticks(range(4), ["Train chr\nSeen", "Train chr\nB cells", "chr8/9\nSeen", "chr8/9\nB cells"])
    right.set_yticks(y, labels)
    right.set_title("B  Mean per-region Pearson", loc="left", fontsize=11, pad=17)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    for i in range(3):
        for j in range(4):
            right.text(j, i, f"{correlations[i, j]:.3f}", ha="center", va="center",
                       color="white" if abs(correlations[i, j]) > 0.33 else "#222222")
    fig.colorbar(im, ax=right, fraction=0.045, pad=0.03, ticks=[-0.5, 0, 0.5])
    fig.text(0.05, 0.06, "A compares held-out versus seen lineage differences. B measures variation across metacells within each stratum.",
             fontsize=9, color="#444444")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(OUTPUT / f"pbmc_fold1_test.{extension}", dpi=180,
                    metadata={"Date": None} if extension == "svg" else None)
    svg = OUTPUT / "pbmc_fold1_test.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
