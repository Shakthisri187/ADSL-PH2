"""
ADSL V3 Isolated GNN Detection Package.
Completely isolated from V1/V2 (`backend/gnn_detection`) and production runtime.
"""

from .config_v3 import (
    GATED_EDGE_GATV2_VERSION,
    V3_E0_REFERENCE_PATH,
    V3_E1_DIR,
    V3_E1_RESULTS_PATH,
    V3_MODELS_DIR,
    V3_SEEDS,
)
from .model_v3 import GatedEdgeGATv2V3, compute_gate_diagnostics

__all__ = [
    "GATED_EDGE_GATV2_VERSION",
    "V3_MODELS_DIR",
    "V3_E0_REFERENCE_PATH",
    "V3_E1_DIR",
    "V3_E1_RESULTS_PATH",
    "V3_SEEDS",
    "GatedEdgeGATv2V3",
    "compute_gate_diagnostics",
]
