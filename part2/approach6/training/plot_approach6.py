"""Report figure for Approach 6 from results/*.csv -> results/approach6_figure.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = Path(__file__).resolve().parent.parent / "results"
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
P = pd.read_csv(RES / "approach6_predictions.csv"); R = pd.read_csv(RES / "approach6_results.csv"); A = pd.read_csv(RES / "approach6_ablation.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})

# (a) out-of-fold prediction vs manual grade
a.plot([0, 100], [0, 100], color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
a.scatter(P.manual_grade, P.prediction, s=30, color=BLUE, edgecolor="white", linewidth=0.8, alpha=0.9, zorder=2)
a.text(2, 95, "above the dashed line:\nover-predicted", color=MUTED, fontsize=8, va="top")
a.text(99, 3, "below: under-predicted", color=MUTED, fontsize=8, ha="right")
a.set_xlim(-2, 102); a.set_ylim(-2, 102); a.set_aspect("equal"); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
a.set_xlabel("manual grade   (dashed line: prediction = manual grade)"); a.set_ylabel("predicted grade (held-out fold)")
m = R.iloc[0]
a.set_title(f"Approach 6, 5-fold cross-validation (n = {len(P)})\nRMSE {m.RMSE:.1f}   MAE {m.MAE:.1f}   Pearson {m.Pearson:.2f}", fontsize=9.5, color=INK, loc="left")

# (b) RMSE by variant
ref = R.set_index(R.columns[0])
bars = [("Approach 6: all 88 features, ridge + forest", m.RMSE, BLUE),
        ("  ridge regression only", ref.loc["  ridge only", "RMSE"], BLUE), ("  random forest only", ref.loc["  forest only", "RMSE"], BLUE),
        ("  AST edit-script features only", A.set_index("features").loc["AST edit script only", "RMSE"], BLUE),
        ("  text / token features only", A.set_index("features").loc["text / token only", "RMSE"], BLUE),
        ("  clause-comparison features only", A.set_index("features").loc["clause comparison only", "RMSE"], BLUE),
        ("Reference: always predict the mean grade", ref.loc["Reference: mean training grade", "RMSE"], GRAY),
        ("Reference: 100 x character similarity", ref.loc["Reference: 100 x char-level similarity (uncalibrated)", "RMSE"], GRAY)]
yy = np.arange(len(bars))[::-1]
b.barh(yy, [v for _, v, _ in bars], height=0.62, color=[c for *_, c in bars], edgecolor="white", linewidth=2)
for y_, (lab, v, _) in zip(yy, bars):
    b.text(v + 0.4, y_, f"{v:.1f}", va="center", color=INK, fontsize=8.5)
b.set_yticks(yy); b.set_yticklabels([l for l, *_ in bars], color=INK, fontsize=8.5); b.tick_params(axis="y", length=0)
b.set_xlim(0, 30); b.set_xlabel("RMSE on held-out folds (lower is better)"); b.grid(axis="x", color=GRID, lw=0.6); b.set_axisbelow(True)
b.spines["left"].set_visible(False)
b.set_title("Same folds, same procedure for every row", fontsize=9.5, color=INK, loc="left")
fig.tight_layout(); fig.savefig(RES / "approach6_figure.png", dpi=200, facecolor="white"); print("wrote", RES / "approach6_figure.png")
