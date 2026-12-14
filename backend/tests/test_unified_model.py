"""
Unit & integration tests for ADSLUnifiedModel (ADSL OPT + EdgeGAE in one checkpoint).

Run from backend/:   python -m pytest tests/test_unified_model.py -q
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from adsl_opt.unified_predictor import (  # noqa: E402
    GLOBAL_UNIFIED_PREDICTOR,
    UNIFIED_META_PATH,
    UNIFIED_MODEL_PATH,
)
from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.world import BackgroundConfig  # noqa: E402


def test_unified_checkpoint_loads_and_predicts_both_branches():
    assert os.path.exists(UNIFIED_MODEL_PATH), "adsl_unified_opt.pt missing"
    assert os.path.exists(UNIFIED_META_PATH), "adsl_unified_opt_metadata.json missing"

    GLOBAL_UNIFIED_PREDICTOR._try_load()
    assert GLOBAL_UNIFIED_PREDICTOR.is_loaded

    ds = build_dataset(101, DatasetConfig(n_per_bank=80, background=BackgroundConfig(scale=0.3)))
    g = ds.graphs["test_mixed"]
    acc = next(iter(g.nodes()))
    res = GLOBAL_UNIFIED_PREDICTOR.predict_account(acc, graph=g, trigger_tx_id="TEST-UNI-01")

    assert res["model_loaded"] is True
    assert res["model_version"] == "v1.0.0-adsl-unified-opt"
    assert 0.0 <= res["unified_score"] <= 100.0
    assert 0.0 <= res["supervised_score"] <= 100.0
    assert 0.0 <= res["novelty_score"] <= 100.0
    assert res["classification"] in ("NORMAL", "SUSPICIOUS", "MULE")
    assert isinstance(res["reasons"], list) and len(res["reasons"]) >= 1


def test_coordinator_api_exposes_unified_route():
    import coordinator_api
    paths = {getattr(r, "path", None) for r in coordinator_api.app.routes}
    paths |= set(coordinator_api.app.openapi().get("paths", {}).keys())
    assert "/api/adsl/unified/account/{account_id}" in paths
