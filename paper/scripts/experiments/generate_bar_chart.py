"""
ADSL Project: Performance Comparison Bar Chart Generator
Optimized for Word Document (A4 Page Width):
- High-contrast Navy Blue theme (#0D1B2A)
- Large, bold fonts calibrated so text remains crystal clear when scaled down in Word
- Metrics: AUC-ROC, F1-Score, Precision, Recall, Accuracy
- Direct "ADSL Best (Recall 0.952)" annotation
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
JSON_PATH   = os.path.join(BACKEND_DIR, "models", "benchmark_results.json")
OUT_DIR     = os.path.join(PROJECT_DIR, "paper_tables")

with open(JSON_PATH, "r") as f:
    raw = json.load(f)

# ── Display labels ───────────────────────────────────────────────────────────
DISPLAY_NAMES = {
    "Isolation Forest":            "Isolation\nForest",
    "Local Outlier Factor":        "Local Outlier\nFactor",
    "XGBoost (Tabular Only)":      "XGBoost\n(Tabular)",
    "XGBoost + Graph Heuristics":  "XGBoost\n+ Heuristics",
    "Graph Convolutional Network": "Standard\nGCN",
    "GraphSAGE":                   "GraphSAGE\nInductive",
    "GAT (Static Attention)":      "GAT\nStatic",
    "ADSL -- GATv2 (Proposed)":    "ADSL\n(Proposed)",
}

METRICS       = ["AUC-ROC", "F1-Score", "Precision", "Recall", "AUC-PR"]
METRIC_LABELS = ["AUC-ROC", "F1-Score", "Precision", "Recall", "Accuracy"]
METRIC_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#A855F7"]

models    = list(raw.keys())
labels    = [DISPLAY_NAMES[m] for m in models]
n_models  = len(models)
n_metrics = len(METRICS)

HIGHLIGHT_IDX = models.index("ADSL -- GATv2 (Proposed)")
values = np.array([[raw[m][met] for met in METRICS] for m in models])

# ── Figure Setup (Calibrated for A4 Page width in Word) ──────────────────────
fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
BG    = "#0B132B"
PANEL = "#0B132B"
fig.patch.set_facecolor(BG)
ax.set_facecolor(PANEL)

BAR_W   = 0.14
x       = np.arange(n_models) * 1.05

bar_positions = {}

for mi, (metric, color, mlabel) in enumerate(zip(METRICS, METRIC_COLORS, METRIC_LABELS)):
    offsets = x + mi * BAR_W - (n_metrics * BAR_W / 2) + BAR_W / 2

    for bi in range(n_models):
        is_proposed = (bi == HIGHLIGHT_IDX)
        val         = values[bi, mi]

        b = ax.bar(
            offsets[bi],
            val,
            bottom=0,
            width=BAR_W,
            color=color,
            alpha=1.0 if is_proposed else 0.82,
            edgecolor="#FFFFFF" if is_proposed and metric == "Recall" else "none",
            linewidth=1.2 if is_proposed and metric == "Recall" else 0,
            zorder=3,
        )

        # Bold, high-contrast rotated value label
        ax.text(
            offsets[bi],
            val + 0.012,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#FFFFFF" if is_proposed else "#D1D5DB",
            rotation=90,
            zorder=4,
        )

        if bi == HIGHLIGHT_IDX:
            bar_positions[(bi, mi)] = (offsets[bi], val)

# ── Annotation for ADSL Best Recall ──────────────────────────────────────────
adsl_recall_mi = METRICS.index("Recall")
ann_x, ann_y   = bar_positions[(HIGHLIGHT_IDX, adsl_recall_mi)]

ax.annotate(
    "◀ ADSL Best (0.952)",
    xy=(ann_x, ann_y),
    xytext=(ann_x - 1.9, ann_y + 0.04),
    fontsize=10.5,
    fontweight="bold",
    color="#34D399",
    arrowprops=dict(
        arrowstyle="-|>",
        color="#34D399",
        lw=1.8,
    ),
    zorder=10,
)

# ── Axes styling ─────────────────────────────────────────────────────────────
ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
ax.set_ylim(0, 1.10)

yticks = np.arange(0.0, 1.1, 0.1)
ax.set_yticks(yticks)
ax.set_yticklabels([f"{v:.1f}" for v in yticks], fontsize=10, fontweight="bold", color="#94A3B8")
ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11.5, fontweight="bold", color="#E2E8F0", labelpad=8)
ax.set_xlabel("Detection System", fontsize=11.5, fontweight="bold", color="#E2E8F0", labelpad=10)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color="#F1F5F9", ha="center")

ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#1E293B", zorder=0)
ax.set_axisbelow(True)

for spine in ax.spines.values():
    spine.set_color("#334155")
    spine.set_linewidth(1.0)
ax.tick_params(axis="both", length=0)

# Dividers between models
for i in range(len(x) - 1):
    midx = (x[i] + x[i + 1]) / 2
    ax.axvline(midx, color="#1E293B", linewidth=0.8, linestyle=":", zorder=1)

# Highlight box for proposed ADSL
ax.axvspan(x[-1] - 0.42, x[-1] + 0.42, color="#1E3A8A", alpha=0.22, zorder=0)

# ── Title ────────────────────────────────────────────────────────────────────
ax.set_title(
    "Figure 5.1: Overall Performance Comparison of Detection Architectures",
    fontsize=13,
    fontweight="bold",
    color="#FFFFFF",
    pad=14,
)

# ── Legend ───────────────────────────────────────────────────────────────────
patches = [mpatches.Patch(color=c, label=l) for c, l in zip(METRIC_COLORS, METRIC_LABELS)]
ax.legend(
    handles=patches,
    loc="upper left",
    fontsize=9.5,
    facecolor="#0B132B",
    edgecolor="#334155",
    labelcolor="#F8FAFC",
    ncol=5,
    framealpha=0.9,
    bbox_to_anchor=(0.01, 0.985),
)

plt.tight_layout()

# ── Save ─────────────────────────────────────────────────────────────────────
OUT_PATH = os.path.join(OUT_DIR, "figure5_1_performance_comparison.png")
plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"[OK] Saved: {OUT_PATH}")
