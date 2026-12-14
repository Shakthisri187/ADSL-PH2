"""
Phase 5 integration tests: checkpoint loading, slow-path scoring, SQLite storage,
and FastAPI route registration without breaking any existing services.

Run from backend/:   python -m pytest tests/test_novelty_integration.py -q
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.predictor import GLOBAL_NOVELTY_PREDICTOR, NOVELTY_MODEL_PATH  # noqa: E402
from novelty.storage import (  # noqa: E402
    fetch_flagged_novelty_accounts,
    fetch_latest_novelty_assessment,
    save_novelty_account_assessment,
)
from novelty.world import BackgroundConfig  # noqa: E402


def test_checkpoint_loads_and_scores_with_real_feature_reasons():
    assert os.path.exists(NOVELTY_MODEL_PATH), "Run export_normal_only_checkpoint first"
    GLOBAL_NOVELTY_PREDICTOR._try_load()
    assert GLOBAL_NOVELTY_PREDICTOR.is_loaded

    ds = build_dataset(101, DatasetConfig(n_per_bank=80, background=BackgroundConfig(scale=0.3)))
    g = ds.graphs["test_heldout"]
    acc = next(iter(g.nodes()))
    res = GLOBAL_NOVELTY_PREDICTOR.score_account(acc, graph=g, trigger_tx_id="TEST-TX-P5")

    assert res["model_loaded"] is True
    assert 0.0 <= res["novelty_score"] <= 100.0
    assert isinstance(res["reasons"], list) and len(res["reasons"]) >= 1
    assert res["model_version"] == "v1.0.0-edge-gae"

    aid = save_novelty_account_assessment(res, trigger_tx_id="TEST-TX-P5")
    assert aid.startswith("NOV_")
    fetched = fetch_latest_novelty_assessment(acc)
    assert fetched is not None
    assert fetched["account_id"] == acc
    assert fetched["model_version"] == "v1.0.0-edge-gae"
    assert len(fetch_flagged_novelty_accounts(limit=10)) >= 1


def test_coordinator_api_exposes_novelty_routes():
    import coordinator_api
    paths = {getattr(r, "path", None) for r in coordinator_api.app.routes}
    paths |= set(coordinator_api.app.openapi().get("paths", {}).keys())
    assert "/api/adsl/novelty/account/{account_id}" in paths
    assert "/api/adsl/novelty/flagged" in paths
