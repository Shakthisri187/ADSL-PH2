"""
Configuration for ADSL V3 Isolated Experiments.
Reuses V2 feature dimensions, label constants, and hyperparameters without
modifying any V1/V2 source files or output paths.
"""

import os
from typing import List

from gnn_detection.config import (
    EDGE_FEATURE_DIM,
    GNN_HYPERPARAMS,
    LABEL_MULE,
    LABEL_NAMES,
    LABEL_NORMAL,
    LABEL_SUSPICIOUS,
    MODELS_DIR,
    NODE_FEATURE_DIM,
    NUM_CLASSES,
)

V3_MODELS_DIR = os.path.join(MODELS_DIR, "v3")
V3_E0_REFERENCE_PATH = os.path.join(V3_MODELS_DIR, "v3_e0_baseline_reference.json")
V3_E1_DIR = os.path.join(V3_MODELS_DIR, "e1")
V3_E1_RESULTS_PATH = os.path.join(V3_E1_DIR, "v3_e1_results.json")

GATED_EDGE_GATV2_VERSION = "v3.0.0-e1-gated-edge-gatv2"
GATED_EDGE_GATV2_TYPE = "GATED_EDGE_GATV2_V3"

V3_SEEDS: List[int] = [42, 123, 456]

__all__ = [
    "NODE_FEATURE_DIM",
    "EDGE_FEATURE_DIM",
    "NUM_CLASSES",
    "LABEL_NORMAL",
    "LABEL_SUSPICIOUS",
    "LABEL_MULE",
    "LABEL_NAMES",
    "GNN_HYPERPARAMS",
    "MODELS_DIR",
    "V3_MODELS_DIR",
    "V3_E0_REFERENCE_PATH",
    "V3_E1_DIR",
    "V3_E1_RESULTS_PATH",
    "GATED_EDGE_GATV2_VERSION",
    "GATED_EDGE_GATV2_TYPE",
    "V3_SEEDS",
]
