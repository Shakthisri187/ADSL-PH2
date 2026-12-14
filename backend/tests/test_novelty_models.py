"""
Unit tests for Phase 2 novelty-detection features, models, and evaluation.

Run from backend/:   python -m pytest tests/test_novelty_models.py -q
"""

import inspect
import os
import sys

import numpy as np
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.evaluation import evaluate_node_scores, select_val_thresholds  # noqa: E402
from novelty.features import LABEL_DEFINING_13, build_feature_bundle  # noqa: E402
from novelty.models import (  # noqa: E402
    EdgeDGIScorer,
    EdgeGAEScorer,
    FeatureAutoencoderScorer,
    IsolationForestScorer,
    LOFScorer,
)
from novelty.world import BackgroundConfig  # noqa: E402


@pytest.fixture(scope="module")
def small_ds():
    cfg = DatasetConfig(n_per_bank=120, background=BackgroundConfig(scale=0.35))
    return build_dataset(101, cfg)


def test_fit_signatures_never_accept_labels():
    for cls in (IsolationForestScorer, LOFScorer, FeatureAutoencoderScorer, EdgeGAEScorer, EdgeDGIScorer):
        params = list(inspect.signature(cls.fit).parameters.keys())
        assert "y" not in params and "labels" not in params, (cls.__name__, params)


def test_feature_sets_dimensions_and_no_rule9_exclusion(small_ds):
    b22 = build_feature_bundle(small_ds, "full22")
    b9 = build_feature_bundle(small_ds, "no_rule9")
    bt = build_feature_bundle(small_ds, "full22_temporal")

    assert b22["train"].x.shape[1] == 22
    assert b9["train"].x.shape[1] == 9
    assert bt["train"].x.shape[1] == 27
    assert b22["train"].edge_attr.shape[1] == 10
    assert set(b9["train"].feature_names).isdisjoint(LABEL_DEFINING_13)


def test_all_models_fit_score_and_threshold_on_normal_only(small_ds):
    bundle = build_feature_bundle(small_ds, "full22")
    tr, va, te = bundle["train"], bundle["val"], bundle["test_heldout"]
    rows = small_ds.eval_rows("test_heldout")

    models = [
        IsolationForestScorer(seed=42, n_estimators=50),
        LOFScorer(seed=42, n_neighbors=10),
        FeatureAutoencoderScorer(seed=42, epochs=10),
        EdgeGAEScorer(seed=42, epochs=10),
        EdgeDGIScorer(seed=42, epochs=10),
    ]
    for m in models:
        m.fit(tr, va)
        s_va = m.score_nodes(va)
        s_te = m.score_nodes(te)
        assert s_va.shape == (va.x.shape[0],)
        assert s_te.shape == (te.x.shape[0],)
        assert np.all(np.isfinite(s_va)) and np.all(np.isfinite(s_te))

        thrs = select_val_thresholds(s_va, va.active_mask, fpr_targets=(0.01, 0.05))
        assert thrs["fpr_1"] >= thrs["fpr_5"]
        res = evaluate_node_scores(s_te, te.id_to_idx, rows, thrs)
        assert 0.0 <= res["roc_auc"] <= 1.0
        assert 0.0 <= res["pr_auc"] <= 1.0

        if isinstance(m, EdgeGAEScorer):
            e_sc = m.score_edges(te)
            assert e_sc.shape == (te.edge_index.shape[1],)
            assert np.all(np.isfinite(e_sc))
        if isinstance(m, EdgeDGIScorer):
            s_knn = m.score_nodes_knn(te)
            assert s_knn.shape == (te.x.shape[0],)
            assert np.all(np.isfinite(s_knn))


def test_models_are_deterministic_for_same_seed(small_ds):
    bundle = build_feature_bundle(small_ds, "no_rule9")
    tr, va, te = bundle["train"], bundle["val"], bundle["test_heldout"]

    m1 = EdgeGAEScorer(seed=42, epochs=6).fit(tr, va)
    m2 = EdgeGAEScorer(seed=42, epochs=6).fit(tr, va)
    np.testing.assert_allclose(m1.score_nodes(te), m2.score_nodes(te), rtol=1e-4, atol=1e-4)
