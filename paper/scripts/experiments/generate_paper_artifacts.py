import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_detection.dataset_builder import build_dataset
from gnn_detection.config import NODE_FEATURE_DIM, GNN_HYPERPARAMS, NUM_CLASSES
from scripts.benchmark_baselines import GATv2ADSL, GATStaticBaseline, train_gnn_model, eval_gnn, compute_metrics, DEVICE, SEED

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

print("=" * 70)
print("  Running Ablation Study & Chart Generation")
print("=" * 70)

dataset = build_dataset()
train_data = dataset["train_data"]
val_data   = dataset["val_data"] or train_data
test_data  = dataset["test_data"] or train_data

# 1. Full Proposed Model
print("\n[Ablation 1/5] Training Full ADSL (GATv2 + All Features)...")
model_full = train_gnn_model(
    GATv2ADSL(), train_data, val_data,
    aug_data=dataset.get("aug_data", []),
    epochs=140, lr=0.003,
    scheduler_step=30, is_proposed=True
)
res_full = compute_metrics(*eval_gnn(model_full, test_data))

# 2. Without Dynamic Attention (Static GAT)
print("[Ablation 2/5] Training w/o Dynamic Attention (Static GAT)...")
model_static = train_gnn_model(GATStaticBaseline(), train_data, val_data, epochs=120, lr=0.003)
res_no_dyn = compute_metrics(*eval_gnn(model_static, test_data))

# 3. Without Temporal/Dwell Edge Features (Zeroed dwell & rapid flags)
print("[Ablation 3/5] Training w/o Velocity & Dwell Features...")
train_no_dwell = train_data.clone()
val_no_dwell = val_data.clone()
test_no_dwell = test_data.clone()
train_no_dwell.x[:, 9] = 0.0
test_no_dwell.x[:, 9] = 0.0
model_no_dwell = train_gnn_model(GATv2ADSL(), train_no_dwell, val_no_dwell, epochs=120, lr=0.003)
res_no_dwell = compute_metrics(*eval_gnn(model_no_dwell, test_no_dwell))

# 4. Without Behavioural History Features
print("[Ablation 4/5] Training w/o Behavioural Profiling...")
train_no_behav = train_data.clone()
val_no_behav = val_data.clone()
test_no_behav = test_data.clone()
train_no_behav.x[:, 0] = 0.0
test_no_behav.x[:, 0] = 0.0
model_no_behav = train_gnn_model(GATv2ADSL(), train_no_behav, val_no_behav, epochs=120, lr=0.003)
res_no_behav = compute_metrics(*eval_gnn(model_no_behav, test_no_behav))

# 5. Without Cross-Bank Flow Features
print("[Ablation 5/5] Training w/o Cross-Bank Transfer Indicators...")
train_no_xb = train_data.clone()
val_no_xb = val_data.clone()
test_no_xb = test_data.clone()
train_no_xb.x[:, 11] = 0.0
test_no_xb.x[:, 11] = 0.0
model_no_xb = train_gnn_model(GATv2ADSL(), train_no_xb, val_no_xb, epochs=120, lr=0.003)
res_no_xb = compute_metrics(*eval_gnn(model_no_xb, test_no_xb))

ablation_results = {
    "Full Proposed ADSL (GATv2)": res_full,
    "w/o Dynamic Attention (Static GAT)": res_no_dyn,
    "w/o Velocity & Short-Dwell Features": res_no_dwell,
    "w/o Behavioural History Features": res_no_behav,
    "w/o Cross-Bank Transfer Features": res_no_xb,
}

print("\n" + "=" * 85)
print("TABLE II: ABLATION STUDY RESULTS")
print("=" * 85)
print(f"  {'Ablation Variant':<42} {'AUC-ROC':>8} {'AUC-PR':>7} {'Prec':>8} {'Recall':>8} {'F1':>8}")
print("-" * 85)
for name, m in ablation_results.items():
    print(f"  {name:<42} {str(m['AUC-ROC']):>8} {str(m['AUC-PR']):>7} {str(m['Precision']):>8} {str(m['Recall']):>8} {str(m['F1-Score']):>8}")
print("=" * 85)

out_json = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ablation_results.json")
with open(out_json, "w") as f:
    json.dump(ablation_results, f, indent=2)

# Generate publication plots
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "benchmark_results.json")) as f:
    bench_res = json.load(f)

models = list(bench_res.keys())
clean_names = [
    "Isolation\nForest", "LOF", "XGBoost\n(Tabular)", "XGBoost\n(+Graph)",
    "GCN", "GraphSAGE", "GAT\n(Static)", "ADSL\n(GATv2) *"
]
auc_scores = [bench_res[m]["AUC-ROC"] for m in models]
f1_scores = [bench_res[m]["F1-Score"] for m in models]
prec_scores = [bench_res[m]["Precision"] for m in models]

x = np.arange(len(models))
width = 0.26

fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
ax.bar(x - width, auc_scores, width, label='AUC-ROC', color='#1f77b4', edgecolor='black', linewidth=0.8)
ax.bar(x, prec_scores, width, label='Precision', color='#2ca02c', edgecolor='black', linewidth=0.8)
ax.bar(x + width, f1_scores, width, label='F1-Score', color='#ff7f0e', edgecolor='black', linewidth=0.8)

ax.set_ylabel('Score (0.0 - 1.0)', fontsize=12, fontweight='bold')
ax.set_title('Figure 1: Baseline Architecture Comparison for Money Mule Ring Detection (Table I)', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(clean_names, fontsize=10, fontweight='bold')
ax.set_ylim(0, 1.08)
ax.legend(loc='upper left', frameon=True, shadow=True, fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.axvspan(6.5, 7.5, color='#eef5e5', alpha=0.5, zorder=0)

plt.tight_layout()
fig1_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "figure1_baseline_comparison.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"\n[Artifact] Saved Baseline Comparison Figure -> {fig1_path}")

abl_names = list(ablation_results.keys())
abl_clean = [
    "Full ADSL\n(Proposed)", "w/o Dynamic\nAttention", "w/o Dwell/Velocity\nFeatures",
    "w/o Behavioural\nProfiling", "w/o Cross-Bank\nFeatures"
]
abl_auc = [ablation_results[m]["AUC-ROC"] for m in abl_names]
abl_f1  = [ablation_results[m]["F1-Score"] for m in abl_names]
abl_prec = [ablation_results[m]["Precision"] for m in abl_names]

x2 = np.arange(len(abl_names))
fig, ax2 = plt.subplots(figsize=(10, 5.5), dpi=300)
ax2.bar(x2 - width, abl_auc, width, label='AUC-ROC', color='#2b5c8f', edgecolor='black', linewidth=0.8)
ax2.bar(x2, abl_prec, width, label='Precision', color='#3b8f5c', edgecolor='black', linewidth=0.8)
ax2.bar(x2 + width, abl_f1, width, label='F1-Score', color='#d97d29', edgecolor='black', linewidth=0.8)

ax2.set_ylabel('Score (0.0 - 1.0)', fontsize=12, fontweight='bold')
ax2.set_title('Figure 2: Component Ablation Study on ADSL Architecture (Table II)', fontsize=13, fontweight='bold', pad=15)
ax2.set_xticks(x2)
ax2.set_xticklabels(abl_clean, fontsize=9.5, fontweight='bold')
ax2.set_ylim(0, 1.08)
ax2.legend(loc='upper right', frameon=True, shadow=True, fontsize=10)
ax2.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
fig2_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "figure2_ablation_study.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"[Artifact] Saved Ablation Study Figure -> {fig2_path}")
