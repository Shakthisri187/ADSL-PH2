"""
GNN Inference Engine — Money Mule Account Predictor.
Loads the trained GATv2 model and runs real-time account-level and
network-level mule probability scoring on the live transaction graph.

Provides:
  - predict_account(account_id): single account GNN risk profile
  - predict_network(transaction_id): network around a transaction
  - GLOBAL_GNN_PREDICTOR: singleton for lifecycle pipeline integration
"""

import os
import json
import threading
from collections import deque
from typing import Dict, Any, Optional, List, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
import networkx as nx

from .config import (
    MODEL_PATH,
    METADATA_PATH,
    MODEL_PATH_V2,
    METADATA_PATH_V2,
    SCALER_PATH_V2,
    GNN_MODEL_TYPE,
    GNN_MODEL_TYPE_V2,
    GNN_MODEL_VERSION,
    GNN_MODEL_VERSION_V2,
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    NUM_CLASSES,
    LABEL_NORMAL,
    LABEL_SUSPICIOUS,
    LABEL_MULE,
    LABEL_NAMES,
    GNN_HYPERPARAMS,
    SUBGRAPH_CONFIG,
    mule_prob_to_risk_score,
    risk_score_to_level,
    GNN_TRIGGER_LEVELS,
)
from .model import build_model, GATv2MuleDetector, EdgeGATv2MuleDetectorV2
from .graph_features import build_pyg_tensors_from_graph
from .labels import get_network_pattern
from .explainability import generate_explanation


class GNNPredictor:
    """
    Singleton GNN inference engine.

    Thread-safe: All predictions are protected by a read lock.
    The model runs in evaluation mode (no gradient computation).
    """

    def __init__(
        self,
        model_path_v2: str = MODEL_PATH_V2,
        metadata_path_v2: str = METADATA_PATH_V2,
        scaler_path_v2: str = SCALER_PATH_V2,
        model_path_v1: str = MODEL_PATH,
        metadata_path_v1: str = METADATA_PATH,
        device: Optional[str] = "cpu",
    ):
        self._model_path_v2 = model_path_v2
        self._metadata_path_v2 = metadata_path_v2
        self._scaler_path_v2 = scaler_path_v2
        self._model_path_v1 = model_path_v1
        self._metadata_path_v1 = metadata_path_v1

        self._model: Optional[torch.nn.Module] = None
        self._metadata: Dict[str, Any] = {}
        self._norm_params: Optional[Dict[str, float]] = None
        self._scaler_payload: Dict[str, Any] = {}
        self._active_model_version: str = "NONE"
        self._active_model_type: str = "NONE"
        self._active_model_family: str = "NONE"
        self._active_checkpoint_path: Optional[str] = None
        self._active_metadata_path: Optional[str] = None
        self._active_scaler_path: Optional[str] = None
        self._fallback_active: bool = False
        self._fallback_reason: Optional[str] = None
        self._last_load_error: Optional[str] = None

        self._lock = threading.RLock()
        self._loaded = False
        self._device = self._resolve_device(device)

        # Try loading model at startup
        self._try_load_model()

    def _resolve_device(self, requested_device: Optional[str] = "cpu") -> torch.device:
        """Resolves and validates target torch.device with explicit error handling."""
        try:
            dev = torch.device(requested_device or "cpu")
            # Probe allocation on device to catch unavailable CUDA/MPS devices early
            _ = torch.zeros(1, device=dev)
            return dev
        except Exception as e:
            err_msg = f"Device initialization failed for '{requested_device}': {e}"
            print(f"[GNN Predictor] ERROR: {err_msg}")
            self._last_load_error = err_msg
            return torch.device("cpu")

    def _reset_loaded_state(self, error_msg: Optional[str] = None) -> None:
        """Clears active model state when loading fails completely."""
        with self._lock:
            self._model = None
            self._metadata = {}
            self._norm_params = None
            self._scaler_payload = {}
            self._loaded = False
            self._active_model_version = "NONE"
            self._active_model_type = "NONE"
            self._active_model_family = "NONE"
            self._active_checkpoint_path = None
            self._active_metadata_path = None
            self._active_scaler_path = None
            self._fallback_active = False
            self._fallback_reason = error_msg
            self._last_load_error = error_msg

    def _load_and_validate_v2(self) -> None:
        """
        Loads and strictly validates the authoritative EdgeGATv2 V2 checkpoint,
        matching V2 metadata, and frozen normalization scaler.
        Raises ValueError / RuntimeError / FileNotFoundError on any validation failure.
        """
        if not self._model_path_v2 or not os.path.exists(self._model_path_v2):
            raise FileNotFoundError(
                f"V2 checkpoint missing at '{self._model_path_v2}'."
            )
        if not self._metadata_path_v2 or not os.path.exists(self._metadata_path_v2):
            raise FileNotFoundError(
                f"V2 metadata missing at '{self._metadata_path_v2}'."
            )
        if not self._scaler_path_v2 or not os.path.exists(self._scaler_path_v2):
            raise FileNotFoundError(
                f"V2 frozen normalization scaler missing at '{self._scaler_path_v2}'."
            )

        # 1. Load and validate V2 Metadata JSON
        try:
            with open(self._metadata_path_v2, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            raise ValueError(f"Invalid V2 metadata JSON at '{self._metadata_path_v2}': {e}") from e

        if not isinstance(metadata, dict):
            raise ValueError(f"V2 metadata at '{self._metadata_path_v2}' must be a JSON object.")

        meta_version = metadata.get("model_version")
        if meta_version != GNN_MODEL_VERSION_V2:
            raise ValueError(
                f"V2 metadata model_version mismatch: expected '{GNN_MODEL_VERSION_V2}', got '{meta_version}'."
            )

        meta_type = str(metadata.get("model_type", "")).strip().upper()
        if meta_type not in ("EDGE_GATV2", "GATV2_V2", "V2_EDGE_GATV2"):
            raise ValueError(
                f"V2 metadata model_type mismatch: expected '{GNN_MODEL_TYPE_V2}', got '{metadata.get('model_type')}'."
            )

        meta_arch = str(metadata.get("architecture", ""))
        if not meta_arch or "EdgeGATv2Conv" not in meta_arch:
            raise ValueError(
                f"V2 metadata architecture validation failed: expected 'EdgeGATv2Conv' in architecture, got '{meta_arch}'."
            )

        meta_node_dim = metadata.get("node_feature_dim")
        if meta_node_dim != NODE_FEATURE_DIM:
            raise ValueError(
                f"V2 metadata node_feature_dim mismatch: expected {NODE_FEATURE_DIM}, got {meta_node_dim}."
            )

        meta_edge_dim = metadata.get("edge_feature_dim")
        if meta_edge_dim != EDGE_FEATURE_DIM:
            raise ValueError(
                f"V2 metadata edge_feature_dim mismatch: expected {EDGE_FEATURE_DIM}, got {meta_edge_dim}."
            )

        meta_num_classes = metadata.get("num_classes")
        if meta_num_classes != NUM_CLASSES:
            raise ValueError(
                f"V2 metadata num_classes mismatch: expected {NUM_CLASSES}, got {meta_num_classes}."
            )

        # 2. Load and validate V2 Frozen Scaler JSON
        try:
            with open(self._scaler_path_v2, "r", encoding="utf-8") as f:
                scaler_payload = json.load(f)
        except Exception as e:
            raise ValueError(f"Invalid V2 scaler JSON at '{self._scaler_path_v2}': {e}") from e

        if not isinstance(scaler_payload, dict) or not isinstance(scaler_payload.get("norm_params"), dict):
            raise ValueError(
                f"V2 scaler at '{self._scaler_path_v2}' missing required 'norm_params' dictionary."
            )

        required_norm_keys = (
            "max_degree",
            "max_in_degree",
            "max_out_degree",
            "max_tx_count",
            "max_amount",
            "log_amount_scale",
            "num_training_nodes",
        )
        raw_norm_params = scaler_payload["norm_params"]
        norm_params: Dict[str, float] = {}
        for k in required_norm_keys:
            if k not in raw_norm_params:
                raise ValueError(f"V2 scaler 'norm_params' missing required key '{k}'.")
            val = float(raw_norm_params[k])
            if val <= 0.0:
                raise ValueError(f"V2 scaler 'norm_params[{k}]' must be positive, got {val}.")
            norm_params[k] = val

        # Cross-check metadata norm_params if present
        meta_norm = metadata.get("norm_params")
        if isinstance(meta_norm, dict):
            for k in required_norm_keys:
                if k in meta_norm and abs(float(meta_norm[k]) - norm_params[k]) > 1e-6:
                    raise ValueError(
                        f"V2 scaler/metadata norm_params mismatch for '{k}': "
                        f"scaler={norm_params[k]} vs metadata={meta_norm[k]}."
                    )

        # 3. Load and validate V2 Checkpoint
        try:
            checkpoint = torch.load(
                self._model_path_v2,
                map_location=self._device,
                weights_only=False,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load V2 checkpoint from '{self._model_path_v2}' onto device '{self._device}': {e}"
            ) from e

        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                f"V2 checkpoint at '{self._model_path_v2}' is missing 'model_state_dict'."
            )

        ckpt_type = str(checkpoint.get("model_type", "")).strip().upper()
        if ckpt_type != meta_type:
            raise ValueError(
                f"V2 checkpoint/metadata model_type mismatch: checkpoint='{ckpt_type}' vs metadata='{meta_type}'."
            )

        ckpt_version = checkpoint.get("version")
        if ckpt_version is not None and ckpt_version != GNN_MODEL_VERSION_V2:
            raise ValueError(
                f"V2 checkpoint version mismatch: expected '{GNN_MODEL_VERSION_V2}', got '{ckpt_version}'."
            )

        ckpt_node_dim = checkpoint.get("node_feature_dim", NODE_FEATURE_DIM)
        if ckpt_node_dim != NODE_FEATURE_DIM:
            raise ValueError(
                f"V2 checkpoint node_feature_dim mismatch: expected {NODE_FEATURE_DIM}, got {ckpt_node_dim}."
            )

        ckpt_edge_dim = checkpoint.get("edge_feature_dim")
        if ckpt_edge_dim != EDGE_FEATURE_DIM:
            raise ValueError(
                f"V2 checkpoint edge_feature_dim mismatch: expected {EDGE_FEATURE_DIM}, got {ckpt_edge_dim}."
            )

        ckpt_num_classes = checkpoint.get("num_classes", NUM_CLASSES)
        if ckpt_num_classes != NUM_CLASSES:
            raise ValueError(
                f"V2 checkpoint num_classes mismatch: expected {NUM_CLASSES}, got {ckpt_num_classes}."
            )

        # 4. Instantiate EdgeGATv2MuleDetectorV2 and verify architecture + strict state_dict compatibility
        model = build_model(ckpt_type)
        if not isinstance(model, EdgeGATv2MuleDetectorV2):
            raise TypeError(
                f"V2 model instantiation failed: expected EdgeGATv2MuleDetectorV2, got {type(model).__name__}."
            )

        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except Exception as e:
            raise RuntimeError(
                f"V2 checkpoint state_dict incompatible with EdgeGATv2MuleDetectorV2: {e}"
            ) from e

        try:
            model.eval()
            model = model.to(self._device)
        except Exception as e:
            raise RuntimeError(
                f"Failed moving EdgeGATv2MuleDetectorV2 to device '{self._device}': {e}"
            ) from e

        with self._lock:
            self._model = model
            self._metadata = metadata
            self._norm_params = norm_params
            self._scaler_payload = scaler_payload
            self._loaded = True
            self._active_model_version = GNN_MODEL_VERSION_V2
            self._active_model_type = GNN_MODEL_TYPE_V2
            self._active_model_family = "V2"
            self._active_checkpoint_path = self._model_path_v2
            self._active_metadata_path = self._metadata_path_v2
            self._active_scaler_path = self._scaler_path_v2
            self._fallback_active = False
            self._fallback_reason = None
            self._last_load_error = None

        print(
            f"[GNN Predictor] Loaded V2 {type(model).__name__} "
            f"(type={self._active_model_type}, version={self._active_model_version}) "
            f"from {self._model_path_v2} with frozen scaler from {self._scaler_path_v2}"
        )

    def _load_and_validate_v1_fallback(self, v2_failure_reason: str) -> bool:
        """
        Clean fallback to V1 GATv2MuleDetector ONLY when V2 artifacts are missing or invalid.
        Explicitly records that V1 fallback is active and never reports V2 as active.
        """
        if not self._model_path_v1 or not os.path.exists(self._model_path_v1):
            combined_err = (
                f"V2 load failed ({v2_failure_reason}); V1 fallback checkpoint also missing at '{self._model_path_v1}'."
            )
            print(f"[GNN Predictor] ERROR: {combined_err}")
            self._reset_loaded_state(combined_err)
            return False

        try:
            checkpoint = torch.load(
                self._model_path_v1,
                map_location=self._device,
                weights_only=False,
            )
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError(f"V1 checkpoint at '{self._model_path_v1}' missing 'model_state_dict'.")

            ckpt_type = str(checkpoint.get("model_type", GNN_MODEL_TYPE)).strip().upper()
            if ckpt_type not in ("GATV2",):
                raise ValueError(
                    f"V1 fallback checkpoint has incompatible model_type '{ckpt_type}' (expected 'GATv2')."
                )

            ckpt_node_dim = checkpoint.get("node_feature_dim", NODE_FEATURE_DIM)
            if ckpt_node_dim != NODE_FEATURE_DIM:
                raise ValueError(
                    f"V1 checkpoint node_feature_dim mismatch: expected {NODE_FEATURE_DIM}, got {ckpt_node_dim}."
                )

            metadata: Dict[str, Any] = {}
            if self._metadata_path_v1 and os.path.exists(self._metadata_path_v1):
                with open(self._metadata_path_v1, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                if not isinstance(metadata, dict):
                    raise ValueError(f"V1 metadata at '{self._metadata_path_v1}' is not a valid JSON object.")
                meta_ver = metadata.get("model_version", GNN_MODEL_VERSION)
                if meta_ver == GNN_MODEL_VERSION_V2:
                    raise ValueError("V1 metadata erroneously claims V2 model_version.")

            model = build_model(GNN_MODEL_TYPE)
            if not isinstance(model, GATv2MuleDetector):
                raise TypeError(f"Expected GATv2MuleDetector for V1 fallback, got {type(model).__name__}.")

            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            model = model.to(self._device)

            active_ver = metadata.get("model_version", GNN_MODEL_VERSION)
            active_type = metadata.get("model_type", GNN_MODEL_TYPE)

            with self._lock:
                self._model = model
                self._metadata = metadata
                self._norm_params = None
                self._scaler_payload = {}
                self._loaded = True
                self._active_model_version = active_ver
                self._active_model_type = active_type
                self._active_model_family = "V1_FALLBACK"
                self._active_checkpoint_path = self._model_path_v1
                self._active_metadata_path = (
                    self._metadata_path_v1
                    if (self._metadata_path_v1 and os.path.exists(self._metadata_path_v1))
                    else None
                )
                self._active_scaler_path = None
                self._fallback_active = True
                self._fallback_reason = v2_failure_reason
                self._last_load_error = v2_failure_reason

            print(
                f"[GNN Predictor] WARNING: V2 unavailable/invalid ({v2_failure_reason}). "
                f"Fell back to V1 {type(model).__name__} "
                f"(type={self._active_model_type}, version={self._active_model_version}) "
                f"from {self._model_path_v1}"
            )
            return True

        except Exception as v1_err:
            combined_err = f"V2 load failed ({v2_failure_reason}); V1 fallback also failed ({v1_err})."
            print(f"[GNN Predictor] ERROR: {combined_err}")
            self._reset_loaded_state(combined_err)
            return False

    def _try_load_model(self) -> bool:
        """
        Loads the authoritative V2 EdgeGATv2 checkpoint, metadata, and frozen scaler.
        Falls back cleanly to V1 ONLY if V2 artifacts are missing or invalid.
        Returns True if a valid model (V2 primary or V1 explicit fallback) is loaded.
        """
        try:
            self._load_and_validate_v2()
            return True
        except Exception as v2_err:
            v2_reason = f"{type(v2_err).__name__}: {v2_err}"
            print(f"[GNN Predictor] V2 load failed: {v2_reason}")
            return self._load_and_validate_v1_fallback(v2_reason)

    def reload_model(self) -> bool:
        """Reloads the model from disk (called after retraining)."""
        return self._try_load_model()

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def model_metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def norm_params(self) -> Optional[Dict[str, float]]:
        """Frozen training-fitted normalization parameters (loaded from SCALER_PATH_V2 for V2)."""
        return dict(self._norm_params) if self._norm_params is not None else None

    @property
    def active_model_version(self) -> str:
        return self._active_model_version

    @property
    def active_model_type(self) -> str:
        return self._active_model_type

    @property
    def active_model_class(self) -> Optional[str]:
        return type(self._model).__name__ if self._model is not None else None

    @property
    def is_v2_active(self) -> bool:
        return (
            self.is_loaded
            and isinstance(self._model, EdgeGATv2MuleDetectorV2)
            and self._active_model_version == GNN_MODEL_VERSION_V2
            and not self._fallback_active
        )

    @property
    def model_supports_edge_attr(self) -> bool:
        """
        Explicit capability detection for whether the active model accepts edge_attr [E, 10]
        in its forward pass. True for EdgeGATv2MuleDetectorV2; False for V1 GATv2MuleDetector.
        """
        if not self.is_loaded or self._model is None:
            return False
        if isinstance(self._model, EdgeGATv2MuleDetectorV2):
            return True
        return bool(getattr(self._model, "supports_edge_attr", False))

    @staticmethod
    def _cap_subgraph_preserving_targets(
        subgraph: nx.DiGraph,
        target_accounts: Sequence[str],
        max_nodes: int = SUBGRAPH_CONFIG["max_nodes"],
    ) -> nx.DiGraph:
        """
        Deterministically caps a subgraph to at most max_nodes while guaranteeing
        that all target_accounts (and their closest BFS neighbors in canonical order)
        are preserved. Never drops target accounts via arbitrary set/list slicing.
        """
        pinned = [acc for acc in target_accounts if acc and subgraph.has_node(acc)]
        if subgraph.number_of_nodes() <= max_nodes:
            return subgraph

        selected: List[str] = []
        seen: Set[str] = set()
        queue: deque[str] = deque()

        for acc in pinned:
            if acc not in seen:
                seen.add(acc)
                selected.append(acc)
                queue.append(acc)

        while queue and len(selected) < max_nodes:
            curr = queue.popleft()
            neighbors = sorted(
                set(subgraph.predecessors(curr)) | set(subgraph.successors(curr)),
                key=str,
            )
            for nb in neighbors:
                if nb not in seen:
                    seen.add(nb)
                    selected.append(nb)
                    queue.append(nb)
                    if len(selected) >= max_nodes:
                        break

        if len(selected) < max_nodes:
            for node in sorted(subgraph.nodes(), key=str):
                if node not in seen:
                    seen.add(node)
                    selected.append(node)
                    if len(selected) >= max_nodes:
                        break

        return subgraph.subgraph(selected).copy()

    def _forward_model(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Dispatches model forward pass with explicit capability detection and finite output check.
        Passes edge_attr to EdgeGATv2MuleDetectorV2 and omits it for V1 GATv2MuleDetector.
        """
        if not self.is_loaded or self._model is None:
            raise RuntimeError("GNN model is not loaded.")

        if self.model_supports_edge_attr:
            if edge_attr is None:
                raise ValueError(
                    "Active V2 EdgeGATv2MuleDetectorV2 requires edge_attr tensor [E, 10], got None."
                )
            if (
                edge_attr.dim() != 2
                or edge_attr.size(0) != edge_index.size(1)
                or edge_attr.size(1) != EDGE_FEATURE_DIM
            ):
                raise ValueError(
                    f"edge_attr shape {tuple(edge_attr.shape)} is misaligned with "
                    f"edge_index {tuple(edge_index.shape)} (expected ({edge_index.size(1)}, {EDGE_FEATURE_DIM}))."
                )
            logits = self._model(x, edge_index, edge_attr=edge_attr)
        else:
            logits = self._model(x, edge_index)

        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits produced during GNN forward pass.")
        return logits

    def _subgraph_to_data(
        self,
        subgraph: nx.DiGraph,
        context_graph: Optional[nx.DiGraph] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[int, str]]]:
        """
        Converts a NetworkX subgraph to validated PyG tensors using frozen V2 normalization
        parameters when V2 is active.

        When context_graph (a superset graph containing the exterior incident edges and
        2-hop upstream context of subgraph nodes) is provided, node features are extracted
        on context_graph first and then sliced strictly to the canonical nodes of subgraph,
        matching the Stage C-2 _slice_subgraph_from_parent_data() methodology so boundary
        nodes in subgraph do not suffer degree or neighbourhood feature collapse.

        Returns:
            (x, edge_index, edge_attr, node_mapping)
            - x:            torch.FloatTensor of shape [N, 22]
            - edge_index:   torch.LongTensor of shape [2, E]
            - edge_attr:    torch.FloatTensor of shape [E, 10]
            - node_mapping: Dict[int, str] mapping tensor row index -> account_id
        """
        if self.is_v2_active and self._norm_params is None:
            raise RuntimeError(
                "V2 EdgeGATv2 model is active but frozen normalization parameters (_norm_params) are missing. "
                "Refusing to fall back silently to graph-local normalization."
            )

        active_norm_params = self._norm_params if self.is_v2_active else None
        sub_nodes_sorted = sorted(subgraph.nodes(), key=str)
        num_nodes = len(sub_nodes_sorted)
        if num_nodes < 1:
            return None, None, None, None

        use_context = (
            context_graph is not None
            and context_graph.number_of_nodes() >= num_nodes
            and all(context_graph.has_node(n) for n in sub_nodes_sorted)
        )
        feat_graph = context_graph if use_context else subgraph

        tensors = build_pyg_tensors_from_graph(
            feat_graph,
            norm_params=active_norm_params,
            canonical_order=True,
        )

        if self.is_v2_active and tensors.get("norm_mode") != "training_fitted":
            raise RuntimeError(
                f"Expected norm_mode='training_fitted' when V2 is active, got '{tensors.get('norm_mode')}'."
            )

        if int(tensors.get("num_nodes", 0)) < 1:
            return None, None, None, None

        if not use_context or feat_graph.number_of_nodes() == num_nodes:
            x = torch.tensor(tensors["x"], dtype=torch.float32, device=self._device)
            ei = tensors["edge_index"]
            raw_ea = tensors.get("edge_attr", [])
            node_mapping = tensors["node_mapping"]
        else:
            # Slice node features and induced edges from context_graph tensors to subgraph nodes
            ctx_mapping: Dict[int, str] = tensors["node_mapping"]
            acc_to_ctx_idx: Dict[str, int] = {str(acc): int(idx) for idx, acc in ctx_mapping.items()}
            p_indices: List[int] = [acc_to_ctx_idx[acc] for acc in sub_nodes_sorted]
            p_to_sub: Dict[int, int] = {int(p_idx): int(sub_i) for sub_i, p_idx in enumerate(p_indices)}
            node_mapping = {int(sub_i): str(acc) for sub_i, acc in enumerate(sub_nodes_sorted)}

            x_ctx = torch.tensor(tensors["x"], dtype=torch.float32, device=self._device)
            idx_tensor = torch.tensor(p_indices, dtype=torch.long, device=self._device)
            x = x_ctx[idx_tensor].clone()

            ctx_ei = tensors["edge_index"]
            ctx_ea = tensors.get("edge_attr", [])
            sub_src: List[int] = []
            sub_dst: List[int] = []
            raw_ea = []
            for pos in range(len(ctx_ei[0])):
                u_p = int(ctx_ei[0][pos])
                v_p = int(ctx_ei[1][pos])
                if u_p in p_to_sub and v_p in p_to_sub:
                    u_acc = ctx_mapping[u_p]
                    v_acc = ctx_mapping[v_p]
                    if subgraph.has_edge(u_acc, v_acc):
                        sub_src.append(p_to_sub[u_p])
                        sub_dst.append(p_to_sub[v_p])
                        raw_ea.append(ctx_ea[pos])
            ei = [sub_src, sub_dst]

        if x.dim() != 2 or x.size(0) != num_nodes or x.size(1) != NODE_FEATURE_DIM:
            raise ValueError(
                f"Invalid node feature tensor x shape {tuple(x.shape)}; expected ({num_nodes}, {NODE_FEATURE_DIM})."
            )
        if not torch.isfinite(x).all():
            raise ValueError("Node feature tensor x contains non-finite values (NaN or Inf).")

        if not ei[0]:
            idx_list = list(range(num_nodes))
            edge_index = torch.tensor([idx_list, idx_list], dtype=torch.long, device=self._device)
            edge_attr = torch.zeros(
                (num_nodes, EDGE_FEATURE_DIM),
                dtype=torch.float32,
                device=self._device,
            )
        else:
            edge_index = torch.tensor(ei, dtype=torch.long, device=self._device)
            edge_attr = torch.tensor(raw_ea, dtype=torch.float32, device=self._device)

        num_edges = int(edge_index.size(1))
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(
                f"Invalid edge_index shape {tuple(edge_index.shape)}; expected (2, E)."
            )
        if num_edges > 0:
            min_idx = int(edge_index.min().item())
            max_idx = int(edge_index.max().item())
            if min_idx < 0 or max_idx >= num_nodes:
                raise ValueError(
                    f"edge_index out of bounds [{min_idx}, {max_idx}] for num_nodes={num_nodes}."
                )

        if edge_attr.dim() != 2 or edge_attr.size(0) != num_edges or edge_attr.size(1) != EDGE_FEATURE_DIM:
            raise ValueError(
                f"Invalid edge_attr shape {tuple(edge_attr.shape)}; expected ({num_edges}, {EDGE_FEATURE_DIM})."
            )
        if not torch.isfinite(edge_attr).all():
            raise ValueError("Edge feature tensor edge_attr contains non-finite values (NaN or Inf).")

        if x.device != self._device or edge_index.device != self._device or edge_attr.device != self._device:
            raise RuntimeError(
                f"Tensor device mismatch: expected {self._device}, got "
                f"x={x.device}, edge_index={edge_index.device}, edge_attr={edge_attr.device}."
            )

        return x, edge_index, edge_attr, node_mapping

    @staticmethod
    def _extract_feature_context_snapshot(
        parent_graph: nx.DiGraph,
        subgraph_nodes: Set[str],
        full_graph_threshold: int = 5000,
    ) -> nx.DiGraph:
        """
        Creates a thread-safe, immutable snapshot of the feature-extraction context graph
        while the caller holds parent_graph's lock.
        - If parent_graph has <= full_graph_threshold nodes (default 5000; full ADSL graph
          is ~3000 nodes), returns parent_graph.copy() so all 22 node features (including
          global PageRank, bounded cycles, 2-hop risk propagation, and boundary node degrees)
          are 100% identical to full-graph feature extraction.
        - If parent_graph exceeds full_graph_threshold, expands subgraph_nodes by 2 additional
          context hops (capturing all incident edges and 2-hop upstream predecessors of every
          subgraph node) and returns that induced copy.
        """
        if parent_graph.number_of_nodes() <= full_graph_threshold:
            return parent_graph.copy()

        ctx_nodes: Set[str] = set(subgraph_nodes)
        frontier: Set[str] = set(subgraph_nodes)
        for _ in range(2):
            next_frontier: Set[str] = set()
            for n in frontier:
                if parent_graph.has_node(n):
                    next_frontier.update(parent_graph.predecessors(n))
                    next_frontier.update(parent_graph.successors(n))
            next_frontier -= ctx_nodes
            ctx_nodes.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return parent_graph.subgraph(ctx_nodes).copy()

    def predict_account(
        self,
        account_id: str,
        graph_instance=None,
        depth: int = SUBGRAPH_CONFIG["max_hops"],
    ) -> Dict[str, Any]:
        """
        Runs GNN inference on the ego-subgraph around an account.

        Returns:
            {
                "account_id":          str,
                "classification":      "NORMAL" | "SUSPICIOUS" | "MULE",
                "mule_probability":    float [0.0–1.0],
                "suspicious_probability": float,
                "normal_probability":  float,
                "gnn_risk_score":      float [0–100],
                "risk_level":          str,
                "network_pattern":     str,
                "connected_accounts":  List[str],
                "confidence":          float,
                "explanation":         List[str],
                "model_loaded":        bool,
            }
        """
        if not self.is_loaded:
            return self._fallback_response(account_id, "Model not trained yet.")

        if graph_instance is None:
            from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
            graph_instance = GLOBAL_NETWORK_GRAPH

        with graph_instance._lock:
            if not graph_instance.graph.has_node(account_id):
                return self._fallback_response(account_id, "Account not in live graph.")

            # Extract ego-subgraph
            subgraph = graph_instance.get_connected_subgraph(
                account_id,
                depth=min(depth, SUBGRAPH_CONFIG["max_hops"])
            )

            # Limit subgraph size while guaranteeing target account inclusion
            if subgraph.number_of_nodes() > SUBGRAPH_CONFIG["max_nodes"]:
                subgraph = self._cap_subgraph_preserving_targets(
                    subgraph,
                    target_accounts=[account_id],
                    max_nodes=SUBGRAPH_CONFIG["max_nodes"],
                )

            if subgraph.number_of_nodes() < 1 or not subgraph.has_node(account_id):
                return self._fallback_response(account_id, "Empty subgraph.")

            context_snapshot = self._extract_feature_context_snapshot(
                parent_graph=graph_instance.graph,
                subgraph_nodes=set(subgraph.nodes()),
            )

        # Build tensors from parent context snapshot sliced to subgraph
        try:
            x, edge_index, edge_attr, node_mapping = self._subgraph_to_data(
                subgraph,
                context_graph=context_snapshot,
            )
        except Exception as e:
            return self._fallback_response(account_id, f"Feature extraction failed: {e}")

        if x is None or edge_index is None or edge_attr is None or node_mapping is None:
            return self._fallback_response(account_id, "Feature extraction failed.")

        # Run GNN inference
        with self._lock:
            with torch.no_grad():
                logits = self._forward_model(x, edge_index, edge_attr=edge_attr)
                probs  = F.softmax(logits, dim=-1)   # [N, 3]
                if not torch.isfinite(probs).all():
                    return self._fallback_response(account_id, "Non-finite probabilities produced.")

        # Find the index of the target account
        account_idx = None
        for idx, acc in node_mapping.items():
            if acc == account_id:
                account_idx = idx
                break

        if account_idx is None:
            return self._fallback_response(account_id, "Account not found in tensor mapping.")

        # Extract probabilities for target account
        account_probs = probs[account_idx].cpu().tolist()   # [p_normal, p_suspicious, p_mule]
        p_normal  = float(account_probs[LABEL_NORMAL])
        p_susp    = float(account_probs[LABEL_SUSPICIOUS])
        p_mule    = float(account_probs[LABEL_MULE])

        # Classification
        class_idx      = int(torch.argmax(probs[account_idx]).item())
        classification = LABEL_NAMES[class_idx]
        confidence     = float(max(account_probs))

        # GNN Risk Score
        gnn_risk_score = mule_prob_to_risk_score(p_mule)
        risk_level     = risk_score_to_level(gnn_risk_score)

        # Network pattern
        label_int      = class_idx
        net_pattern    = get_network_pattern(subgraph, account_id, label_int)

        # Connected accounts
        connected = [n for n in subgraph.nodes() if n != account_id][:20]

        # Explanations
        explanation = generate_explanation(
            graph=subgraph,
            account_id=account_id,
            classification=classification,
            mule_probability=p_mule,
            gnn_risk_score=gnn_risk_score,
        )

        return {
            "account_id":              account_id,
            "classification":          classification,
            "mule_probability":        round(p_mule, 4),
            "suspicious_probability":  round(p_susp, 4),
            "normal_probability":      round(p_normal, 4),
            "gnn_risk_score":          gnn_risk_score,
            "risk_level":              risk_level,
            "network_pattern":         net_pattern,
            "connected_accounts":      connected,
            "connected_account_count": len(connected),
            "confidence":              round(confidence, 4),
            "explanation":             explanation,
            "model_loaded":            True,
            "model_version":           self._active_model_version,
        }

    def predict_network(
        self,
        transaction_id: str,
        graph_instance=None,
    ) -> Dict[str, Any]:
        """
        Runs GNN on the combined subgraph around both endpoints of a transaction.

        Returns:
            {
                "transaction_id":        str,
                "node_count":            int,
                "edge_count":            int,
                "node_classifications":  {account_id: {classification, gnn_risk_score, ...}},
                "mule_accounts":         List[str],
                "suspicious_accounts":   List[str],
                "network_pattern":       str,
                "network_risk_score":    float,
                "model_loaded":          bool,
            }
        """
        if not self.is_loaded:
            return {
                "transaction_id": transaction_id,
                "model_loaded": False,
                "error": "Model not trained yet."
            }

        if graph_instance is None:
            from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
            graph_instance = GLOBAL_NETWORK_GRAPH

        # Find the transaction edge in the graph
        sender_id   = None
        receiver_id = None
        with graph_instance._lock:
            if transaction_id in graph_instance.transactions_by_id:
                edge = graph_instance.transactions_by_id[transaction_id]
                sender_id   = edge.get("sender_account_id") or edge.get("sender")
                receiver_id = edge.get("receiver_account_id") or edge.get("receiver")

            if not sender_id or not receiver_id:
                # Search edges
                for u, v, d in graph_instance.graph.edges(data=True):
                    if d.get("transaction_id") == transaction_id:
                        sender_id   = u
                        receiver_id = v
                        break
                    tx_recs = d.get("tx_records")
                    if isinstance(tx_recs, list) and any(r.get("transaction_id") == transaction_id for r in tx_recs):
                        sender_id   = u
                        receiver_id = v
                        break

        if not sender_id or not receiver_id:
            return {
                "transaction_id": transaction_id,
                "model_loaded": True,
                "error": "Transaction not found in live graph."
            }

        # Build merged subgraph from both endpoints while guaranteeing sender & receiver inclusion
        with graph_instance._lock:
            sender_sub   = graph_instance.get_connected_subgraph(sender_id,   depth=2)
            receiver_sub = graph_instance.get_connected_subgraph(receiver_id, depth=2)
            all_nodes    = set(sender_sub.nodes()) | set(receiver_sub.nodes()) | {sender_id, receiver_id}
            merged_sub   = graph_instance.graph.subgraph(all_nodes).copy()

            if merged_sub.number_of_nodes() > SUBGRAPH_CONFIG["max_nodes"]:
                merged_sub = self._cap_subgraph_preserving_targets(
                    merged_sub,
                    target_accounts=[sender_id, receiver_id],
                    max_nodes=SUBGRAPH_CONFIG["max_nodes"],
                )

            context_snapshot = self._extract_feature_context_snapshot(
                parent_graph=graph_instance.graph,
                subgraph_nodes=set(merged_sub.nodes()),
            )

        if merged_sub.number_of_nodes() < 2:
            return {
                "transaction_id": transaction_id,
                "model_loaded": True,
                "node_count": 0, "edge_count": 0,
                "mule_accounts": [], "suspicious_accounts": [],
                "node_classifications": {}, "network_risk_score": 0.0,
                "network_pattern": "UNKNOWN",
            }

        # Build tensors via _subgraph_to_data (slicing parent context features to merged_sub)
        try:
            x, edge_index, edge_attr, node_mapping = self._subgraph_to_data(
                merged_sub,
                context_graph=context_snapshot,
            )
        except Exception as e:
            return {
                "transaction_id": transaction_id,
                "model_loaded": True,
                "error": f"Feature extraction failed: {e}",
            }

        if x is None or edge_index is None or edge_attr is None or node_mapping is None:
            return {
                "transaction_id": transaction_id,
                "model_loaded": True,
                "error": "Feature extraction failed.",
            }

        # Run GNN
        with self._lock:
            with torch.no_grad():
                logits = self._forward_model(x, edge_index, edge_attr=edge_attr)
                probs  = F.softmax(logits, dim=-1)
                if not torch.isfinite(probs).all():
                    return {
                        "transaction_id": transaction_id,
                        "model_loaded": True,
                        "error": "Non-finite probabilities produced.",
                    }

        # Build per-node results
        mule_accounts       = []
        suspicious_accounts = []
        node_classifications = {}
        max_mule_prob = 0.0

        for idx, account_id in node_mapping.items():
            p = probs[idx].cpu().tolist()
            p_normal, p_susp, p_mule = p[0], p[1], p[2]
            class_idx = int(torch.argmax(probs[idx]).item())
            classification = LABEL_NAMES[class_idx]
            gnn_score = mule_prob_to_risk_score(p_mule)

            node_classifications[account_id] = {
                "classification":     classification,
                "mule_probability":   round(p_mule, 4),
                "gnn_risk_score":     gnn_score,
                "risk_level":         risk_score_to_level(gnn_score),
                "confidence":         round(max(p), 4),
            }

            if classification == "MULE":
                mule_accounts.append(account_id)
                max_mule_prob = max(max_mule_prob, p_mule)
            elif classification == "SUSPICIOUS":
                suspicious_accounts.append(account_id)

        # Network-level pattern from sender/receiver
        sender_class   = node_classifications.get(sender_id, {}).get("classification", "NORMAL")
        receiver_class = node_classifications.get(receiver_id, {}).get("classification", "NORMAL")

        if mule_accounts:
            network_pattern = "MULE_NETWORK_DETECTED"
        elif suspicious_accounts:
            network_pattern = "SUSPICIOUS_NETWORK"
        else:
            network_pattern = "NORMAL_NETWORK"

        network_risk_score = mule_prob_to_risk_score(max_mule_prob)

        return {
            "transaction_id":       transaction_id,
            "node_count":           merged_sub.number_of_nodes(),
            "edge_count":           merged_sub.number_of_edges(),
            "node_classifications": node_classifications,
            "mule_accounts":        mule_accounts,
            "suspicious_accounts":  suspicious_accounts,
            "network_pattern":      network_pattern,
            "network_risk_score":   network_risk_score,
            "sender_id":            sender_id,
            "receiver_id":          receiver_id,
            "sender_classification": sender_class,
            "receiver_classification": receiver_class,
            "model_loaded":         True,
            "model_version":        self._active_model_version,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns model status for the /api/gnn/status endpoint."""
        meta = self._metadata
        return {
            "model_loaded":      self._loaded,
            "model_type":        self._active_model_type if self._loaded else "NONE",
            "model_version":     self._active_model_version if self._loaded else "NONE",
            "model_class":       self.active_model_class,
            "model_family":      self._active_model_family,
            "is_v2_active":      self.is_v2_active,
            "fallback_active":   self._fallback_active,
            "fallback_reason":   self._fallback_reason,
            "last_load_error":   self._last_load_error,
            "checkpoint_path":   self._active_checkpoint_path,
            "metadata_path":     self._active_metadata_path,
            "scaler_path":       self._active_scaler_path,
            "scaler_loaded":     self._norm_params is not None,
            "norm_params":       self.norm_params,
            "architecture":      meta.get(
                "architecture",
                "EdgeGATv2Conv(edge_dim=10) x 3 + LayerNorm + Residual + Linear x 2"
                if self.is_v2_active
                else ("GATv2Conv × 3 + Linear × 2" if self._loaded else "NONE"),
            ),
            "node_feature_dim":  meta.get("node_feature_dim", NODE_FEATURE_DIM),
            "edge_feature_dim":  meta.get("edge_feature_dim", EDGE_FEATURE_DIM),
            "num_classes":       meta.get("num_classes", NUM_CLASSES),
            "class_names":       meta.get("class_names", ["NORMAL", "SUSPICIOUS", "MULE"]),
            "training_date":     meta.get("training_date"),
            "training_time_sec": meta.get("training_time_sec"),
            "training_samples":  meta.get("training_samples", 0),
            "status":            (
                "ACTIVE_V1_FALLBACK"
                if (self._loaded and self._fallback_active)
                else ("ACTIVE" if self._loaded else "NOT_TRAINED")
            ),
            "accuracy":          meta.get("test_metrics", {}).get("accuracy", 0.0),
            "f1_score":          meta.get("test_metrics", {}).get("f1_score", 0.0),
            "validation_metrics": meta.get("validation_metrics", {}),
            "test_metrics":      meta.get("test_metrics", {}),
            "label_distribution": meta.get("label_distribution", {}),
        }

    @staticmethod
    def _fallback_response(account_id: str, reason: str) -> Dict[str, Any]:
        return {
            "account_id":              account_id,
            "classification":          "UNKNOWN",
            "mule_probability":        0.0,
            "suspicious_probability":  0.0,
            "normal_probability":      1.0,
            "gnn_risk_score":          0.0,
            "risk_level":              "LOW",
            "network_pattern":         "UNKNOWN",
            "connected_accounts":      [],
            "connected_account_count": 0,
            "confidence":              0.0,
            "explanation":             [reason],
            "model_loaded":            False,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
GLOBAL_GNN_PREDICTOR = GNNPredictor()
