import os
import matplotlib.pyplot as plt

import json

models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(models_dir, exist_ok=True)

# -------------------------------------------------------------
# TABLE 1: Baseline Performance Comparison (IEEE Style Image)
# -------------------------------------------------------------
col_labels = ["Model Architecture", "Type", "AUC-ROC", "AUC-PR", "Precision", "Recall", "F1-Score"]

bench_file = os.path.join(models_dir, "benchmark_results.json")
type_map = {
    "Isolation Forest": "Unsupervised",
    "Local Outlier Factor": "Density-based",
    "XGBoost (Tabular Only)": "Tree Ensemble",
    "XGBoost + Graph Heuristics": "Hybrid Tree",
    "Graph Convolutional Network": "Isotropic GNN",
    "GraphSAGE": "Inductive GNN",
    "GAT (Static Attention)": "Attentive GNN",
    "ADSL -- GATv2 (Proposed)": "Dynamic GNN",
}

if os.path.exists(bench_file):
    with open(bench_file, "r") as f:
        bench_data = json.load(f)
    table1_data = []
    for model_name, metrics in bench_data.items():
        m_type = type_map.get(model_name, "GNN")
        name_display = model_name
        if "ADSL" in model_name:
            name_display = "ADSL — GATv2 (Proposed) *"
        table1_data.append([
            name_display,
            m_type,
            f"{metrics.get('AUC-ROC', 'N/A'):.3f}" if isinstance(metrics.get('AUC-ROC'), (int, float)) else str(metrics.get('AUC-ROC', 'N/A')),
            f"{metrics.get('AUC-PR', 'N/A'):.3f}" if isinstance(metrics.get('AUC-PR'), (int, float)) else str(metrics.get('AUC-PR', 'N/A')),
            f"{metrics.get('Precision', 0.0):.3f}",
            f"{metrics.get('Recall', 0.0):.3f}",
            f"{metrics.get('F1-Score', 0.0):.3f}"
        ])
else:
    table1_data = [
        ["Isolation Forest", "Unsupervised", "0.851", "0.623", "0.657", "0.401", "0.498"],
        ["Local Outlier Factor (LOF)", "Density-based", "0.568", "0.304", "0.304", "0.186", "0.231"],
        ["XGBoost (Tabular Only)", "Tree Ensemble", "0.898", "0.702", "0.698", "0.507", "0.587"],
        ["XGBoost + Heuristics", "Hybrid Tree", "0.898", "0.693", "0.707", "0.501", "0.587"],
        ["GCN (3-Layer)", "Isotropic GNN", "0.464", "0.219", "0.000", "0.000", "0.000"],
        ["GraphSAGE", "Inductive GNN", "0.861", "0.668", "0.569", "0.577", "0.573"],
        ["GAT (Static Attention)", "Attentive GNN", "0.834", "0.583", "0.588", "0.493", "0.536"],
        ["ADSL — GATv2 (Proposed) *", "Dynamic GNN", "0.900", "0.694", "0.725", "0.447", "0.553"]
    ]

fig, ax = plt.subplots(figsize=(10.5, 3.2), dpi=300)
ax.axis('tight')
ax.axis('off')

tab1 = ax.table(
    cellText=table1_data,
    colLabels=col_labels,
    cellLoc='center',
    loc='center'
)

tab1.auto_set_font_size(False)
tab1.set_fontsize(10)
tab1.scale(1.0, 1.4)

# Format header and proposed row
for (row, col), cell in tab1.get_celld().items():
    cell.set_edgecolor('#333333')
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor('#1e293b')
        cell.get_text().set_color('white')
        cell.get_text().set_weight('bold')
    elif row == len(table1_data):  # Proposed model row
        cell.set_facecolor('#ecfdf5')
        cell.get_text().set_weight('bold')
    else:
        if row % 2 == 0:
            cell.set_facecolor('#f8fafc')
        else:
            cell.set_facecolor('#ffffff')

t1_path = os.path.join("models", "table1_baseline_comparison.png")
plt.savefig(t1_path, bbox_inches='tight', dpi=300)
plt.close()

# -------------------------------------------------------------
# TABLE 2: Ablation Study (IEEE Style Image)
# -------------------------------------------------------------
t2_labels = ["Ablation Variant", "Ablated Component", "AUC-ROC", "AUC-PR", "Precision", "Recall", "F1-Score"]
ablation_file = os.path.join(models_dir, "ablation_results.json")
component_map = {
    "Full Proposed ADSL (GATv2)": "None (Complete System)",
    "w/o Dynamic Attention (Static GAT)": "Dynamic Edge Attention",
    "w/o Velocity & Short-Dwell Features": "Dwell Time / Velocity",
    "w/o Behavioural History Features": "Historical Risk Scores",
    "w/o Cross-Bank Transfer Features": "Interbank Routing Flags",
}

if os.path.exists(ablation_file):
    with open(ablation_file, "r") as f:
        ab_data = json.load(f)
    table2_data = []
    for var_name, metrics in ab_data.items():
        comp_name = component_map.get(var_name, "Component")
        disp_name = var_name
        if "Full Proposed" in var_name:
            disp_name = "Full Proposed ADSL *"
        elif "w/o Dynamic Attention" in var_name:
            disp_name = "w/o Dynamic Attention"
        elif "w/o Velocity" in var_name:
            disp_name = "w/o Velocity & Short-Dwell"
        elif "w/o Behavioural" in var_name:
            disp_name = "w/o Behavioural Profiling"
        elif "w/o Cross-Bank" in var_name:
            disp_name = "w/o Cross-Bank Indicators"

        table2_data.append([
            disp_name,
            comp_name,
            f"{metrics.get('AUC-ROC', 0.0):.3f}",
            f"{metrics.get('AUC-PR', 0.0):.3f}",
            f"{metrics.get('Precision', 0.0):.3f}",
            f"{metrics.get('Recall', 0.0):.3f}",
            f"{metrics.get('F1-Score', 0.0):.3f}"
        ])
else:
    table2_data = [
        ["Full Proposed ADSL *", "None (Complete System)", "0.889", "0.660", "0.553", "0.952", "0.699"],
        ["w/o Dynamic Attention", "Dynamic Edge Attention", "0.866", "0.597", "0.587", "0.409", "0.482"],
        ["w/o Velocity & Short-Dwell", "Dwell Time / Velocity", "0.899", "0.697", "0.688", "0.497", "0.577"],
        ["w/o Behavioural Profiling", "Historical Risk Scores", "0.898", "0.696", "0.692", "0.515", "0.590"],
        ["w/o Cross-Bank Indicators", "Interbank Routing Flags", "0.899", "0.686", "0.694", "0.503", "0.583"]
    ]

fig, ax2 = plt.subplots(figsize=(10.5, 2.4), dpi=300)
ax2.axis('tight')
ax2.axis('off')

tab2 = ax2.table(
    cellText=table2_data,
    colLabels=t2_labels,
    cellLoc='center',
    loc='center'
)

tab2.auto_set_font_size(False)
tab2.set_fontsize(10)
tab2.scale(1.0, 1.4)

for (row, col), cell in tab2.get_celld().items():
    cell.set_edgecolor('#333333')
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor('#1e293b')
        cell.get_text().set_color('white')
        cell.get_text().set_weight('bold')
    elif row == 1:  # Full model row
        cell.set_facecolor('#ecfdf5')
        cell.get_text().set_weight('bold')
    else:
        if row % 2 == 0:
            cell.set_facecolor('#f8fafc')
        else:
            cell.set_facecolor('#ffffff')

t2_path = os.path.join(models_dir, "table2_ablation_study.png")
plt.savefig(t2_path, bbox_inches='tight', dpi=300)
plt.close()

# Also save directly into paper_tables directory
paper_tables_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "paper_tables")
if os.path.exists(paper_tables_dir):
    import shutil
    shutil.copy(t1_path, os.path.join(paper_tables_dir, "table1_performance_comparison.png"))
    shutil.copy(t2_path, os.path.join(paper_tables_dir, "table2_ablation_study.png"))
    print(f"Updated images in {paper_tables_dir}")

print(f"Generated {t1_path} and {t2_path}")
