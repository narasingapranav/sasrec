"""Generate Comprehensive Evaluation Metrics Dashboard and Visual Charts.

Produces publication-ready metric comparisons, loss curves, and confusion matrix heatmap.
Outputs:
  - docs/model_evaluation_metrics.png (300 DPI)
  - docs/model_evaluation_metrics.svg (Vector)
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Set high-quality styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)

colors = {
    "random": "#9aa0a6",
    "baseline": "#4285f4",
    "proposed": "#34a853",
    "accent": "#ea4335"
}

# -------------------------------------------------------------
# Panel 1: HitRate@10 Accuracy Comparison
# -------------------------------------------------------------
ax1 = axes[0, 0]
models = ["Random\nBaseline", "SASRec\n(Base Paper)", "Proposed Adaptive\nContext SASRec"]
hitrate10 = [10.00, 65.78, 73.80]
bar_colors = [colors["random"], colors["baseline"], colors["proposed"]]

bars = ax1.bar(models, hitrate10, color=bar_colors, width=0.55, edgecolor="#202124", linewidth=1.2)
ax1.set_title("Top-10 Recommendation Accuracy (HitRate@10)\nKang & McAuley (ICDM 2018) Protocol", fontsize=12, fontweight="bold", pad=12)
ax1.set_ylabel("Accuracy / HitRate@10 (%)", fontsize=11, fontweight="bold")
ax1.set_ylim(0, 88)
ax1.grid(axis="y", linestyle="--", alpha=0.6)

# Annotate values
for bar, val in zip(bars, hitrate10):
    y = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, y + 1.8, f"{val:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

# Performance gain arrow / text
ax1.annotate(
    "+8.02% Absolute Gain\n(+12.2% Relative Gain)",
    xy=(2, 74.0), xytext=(1.45, 80),
    arrowprops=dict(arrowstyle="->", color=colors["proposed"], lw=1.8),
    fontsize=10, fontweight="bold", color="#137333", ha="center"
)

# -------------------------------------------------------------
# Panel 2: Ranking Quality (NDCG@10)
# -------------------------------------------------------------
ax2 = axes[0, 1]
ndcg10 = [0.0450, 0.4947, 0.6031]
bars2 = ax2.bar(models, ndcg10, color=bar_colors, width=0.55, edgecolor="#202124", linewidth=1.2)
ax2.set_title("Ranking Quality (NDCG@10)\nMeasures Position of True Target (Higher is Better)", fontsize=12, fontweight="bold", pad=12)
ax2.set_ylabel("NDCG@10 Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
ax2.set_ylim(0, 0.75)
ax2.grid(axis="y", linestyle="--", alpha=0.6)

for bar, val in zip(bars2, ndcg10):
    y = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, y + 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax2.annotate(
    "+21.9% Ranking Gain\n(Target Ranked Higher)",
    xy=(2, 0.605), xytext=(1.45, 0.67),
    arrowprops=dict(arrowstyle="->", color=colors["proposed"], lw=1.8),
    fontsize=10, fontweight="bold", color="#137333", ha="center"
)

# -------------------------------------------------------------
# Panel 3: Training Loss Convergence on GPU
# -------------------------------------------------------------
ax3 = axes[1, 0]
epochs = [1, 2, 3, 4, 5]
losses = [0.280593, 0.124356, 0.081737, 0.061241, 0.048687]

ax3.plot(epochs, losses, marker="o", color=colors["proposed"], linewidth=2.5, markersize=8, label="Adaptive SASRec Loss")
ax3.set_title("Training Loss Convergence on NVIDIA T4 GPU\n(742,473 Sequences, Batch Size=256)", fontsize=12, fontweight="bold", pad=12)
ax3.set_xlabel("Training Epoch", fontsize=11, fontweight="bold")
ax3.set_ylabel("BPR Cross-Entropy Loss", fontsize=11, fontweight="bold")
ax3.set_xticks(epochs)
ax3.set_ylim(0, 0.32)
ax3.grid(True, linestyle="--", alpha=0.6)

for ep, loss in zip(epochs, losses):
    ax3.annotate(f"{loss:.4f}", xy=(ep, loss), xytext=(ep, loss + 0.016),
                 ha="center", fontsize=9.5, fontweight="bold")

ax3.annotate(
    "Loss Reduced by 82.6%\nin 5 Epochs (97s / epoch)",
    xy=(5, 0.0486), xytext=(3.5, 0.18),
    arrowprops=dict(arrowstyle="->", color=colors["accent"], lw=1.5),
    fontsize=10, fontweight="bold", color=colors["accent"]
)

# -------------------------------------------------------------
# Panel 4: Top-10 Decision Confusion Matrix Heatmap
# -------------------------------------------------------------
ax4 = axes[1, 1]
# Matrix format: [[TP, FP], [FN, TN]]
cm = np.array([
    [3690, 46310],
    [1310, 448690]
])

im = ax4.imshow(cm, cmap="Blues", interpolation="nearest", aspect="auto")

# Labels
ax4.set_title("Decision Confusion Matrix (500,000 Total Predictions)\nOverall Classification Accuracy = 90.48%", fontsize=12, fontweight="bold", pad=12)
ax4.set_xticks([0, 1])
ax4.set_yticks([0, 1])
ax4.set_xticklabels(["Recommended\n(Top-10 Slot)", "Rejected\n(Outside Top-10)"], fontsize=10, fontweight="bold")
ax4.set_yticklabels(["Actual Target\n(Positive)", "Actual Non-Target\n(Negative)"], fontsize=10, fontweight="bold")

# Annotations in cells
cell_text = [
    [f"True Positive (TP)\n{cm[0, 0]:,}\n(HitRate@10 = 73.8%)", f"False Positive (FP)\n{cm[0, 1]:,}\n(Other items in Top-10)"],
    [f"False Negative (FN)\n{cm[1, 0]:,}\n(Target Missed)", f"True Negative (TN)\n{cm[1, 1]:,}\n(Non-targets correctly rejected)"]
]

for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > 100000 else "black"
        ax4.text(j, i, cell_text[i][j], ha="center", va="center", color=color, fontsize=10, fontweight="bold")

plt.tight_layout(pad=3.0)

# Save images
out_png = DOCS_DIR / "model_evaluation_metrics.png"
out_svg = DOCS_DIR / "model_evaluation_metrics.svg"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_svg, bbox_inches="tight")
plt.close()

print(f"Metrics dashboard generated successfully:")
print(f"  PNG: {out_png}")
print(f"  SVG: {out_svg}")
