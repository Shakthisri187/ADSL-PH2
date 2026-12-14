# Label–Feature Overlap Matrix (`generate_labels()` vs. 22 Node & 10 Edge Features)

**Audit Date:** 2026-11-22  
**Sources:**
- Label Generator: `backend/gnn_detection/labels.py` (lines 30–145) & `backend/gnn_detection/config.py` (`LABEL_THRESHOLDS`, lines 95–107)
- Node & Edge Features: `backend/gnn_detection/graph_features.py` (lines 435–688) & `backend/gnn_detection/config.py` (`NODE_FEATURE_NAMES`, `EDGE_FEATURE_NAMES`, lines 37–79)
- A3-C Mask Definition: `backend/scripts/run_v3_a3_experiment.py` (lines 76–81)

---

## 1. Exact Label-Generator Rules (`backend/gnn_detection/labels.py`)

| Rule ID | Target Class | Exact Boolean Condition in `generate_labels(graph)` (`labels.py` lines 113–141) | Underlying Graph Variables |
|---|---|---|---|
| **MULE-1** | `MULE (2)` | `in_deg >= 9 and out_deg >= 12 and node in rapid_nodes` | `graph.in_degree(v)`, `graph.out_degree(v)`, `min(dwell_time_seconds) <= 120` on outgoing edges |
| **MULE-2** | `MULE (2)` | `in_deg >= 12 and out_deg >= 16` | `graph.in_degree(v)`, `graph.out_degree(v)` |
| **MULE-3** | `MULE (2)` | `node in cycle_nodes` | Strongly Connected Component (`nx.strongly_connected_components`) of size $\ge 2$ |
| **MULE-4** | `MULE (2)` | `node in split_nodes and out_deg >= 12` | `_detect_amount_split_nodes(graph)` (`max_in >= 2000`, $\ge 2$ outflows summing to $0.50\text{--}1.20 \times \text{max\_in}$) & `graph.out_degree(v)` |
| **MULE-5** | `MULE (2)` | `node in rapid_nodes and in_deg >= 9` | `min(dwell_time_seconds) <= 120` on outgoing edges & `graph.in_degree(v)` |
| **SUSP-1** | `SUSPICIOUS (1)` | `in_deg >= 8 or out_deg >= 11` | `graph.in_degree(v)`, `graph.out_degree(v)` |
| **SUSP-2** | `SUSPICIOUS (1)` | `node in rapid_nodes` | `min(dwell_time_seconds) <= 120` on outgoing edges |
| **SUSP-3** | `SUSPICIOUS (1)` | `node in split_nodes` | `_detect_amount_split_nodes(graph)` |
| **SUSP-4** | `SUSPICIOUS (1)` | `(in_deg + out_deg) >= 16` | `graph.degree(v)` |
| **NORM-1** | `NORMAL (0)` | Otherwise (`not MULE and not SUSPICIOUS`) | Complement of above rules |

---

## 2. Complete 22 Node Feature Overlap & Single-Feature Predictability Matrix

*(Single-feature ROC-AUC and PR-AUC measured across the 5 benchmark test splits `test_data.eval_mask`, `DATA_SEEDS = [101, 202, 303, 404, 505]`.)*

| Idx | Feature Name (`config.py:37-60`) | Formula in `graph_features.py` (Lines) | Overlap Type With `generate_labels()` | Removed in A3-C? | Single-Feature Test ROC-AUC | Single-Feature Test PR-AUC | Leakage Classification |
|---:|---|---|---|---:|---:|---:|---|
| **0** | `behavioural_risk_score` | `n_data["risk_score"] / 100.0` (489) | None (`0.0` when `hydrate_risk=False`) | No | 0.5000 | 0.0660 | `NO LEAKAGE FOUND` |
| **1** | `avg_tx_amount` | `log10(mean_amt+1)/log_scale` (492–497) | Weak indirect (via `MULE-4` `max_in >= 2000`) | No | 0.6327 | 0.0831 | `NO LEAKAGE FOUND` |
| **2** | `total_tx_count` | `(in_tx + out_tx) / max_tx_count` (500) | **Collinear** with `in_deg + out_deg` (`MULE-1,2`, `SUSP-4`) | **Yes** | **0.9961** | **0.9229** | `CONFIRMED LEAKAGE` |
| **3** | `sent_count` | `out_tx_count / max_tx_count` (503) | **Collinear** with `out_deg` (`MULE-1,2,4`, `SUSP-1`) | **Yes** | **0.9929** | **0.8849** | `CONFIRMED LEAKAGE` |
| **4** | `received_count` | `in_tx_count / max_tx_count` (506) | **Collinear** with `in_deg` (`MULE-1,2,5`, `SUSP-1`) | **Yes** | **0.9929** | **0.8738** | `CONFIRMED LEAKAGE` |
| **5** | `unique_sender_count` | `in_deg / max_in_degree` (509) | **Exact formula** of `in_deg` (`MULE-1,2,5`, `SUSP-1`) | **Yes** | **0.9878** | **0.8215** | `CONFIRMED LEAKAGE` |
| **6** | `unique_recipient_count` | `out_deg / max_out_degree` (512) | **Exact formula** of `out_deg` (`MULE-1,2,4`, `SUSP-1`) | **Yes** | **0.9920** | **0.8832** | `CONFIRMED LEAKAGE` |
| **7** | `fan_in_score` | `min(1.0, in_deg / 9.0)` (515–516) | **Exact threshold** `in_deg / fan_in_min_degree` (`1.0` iff `in_deg >= 9`!) | **Yes** | **0.9878** | **0.8215** | `CONFIRMED LEAKAGE` |
| **8** | `fan_out_score` | `min(1.0, out_deg / 12.0)` (519–520) | **Exact threshold** `out_deg / fan_out_min_degree` (`1.0` iff `out_deg >= 12`!) | **Yes** | **0.9920** | **0.8812** | `CONFIRMED LEAKAGE` |
| **9** | `short_dwell_count` | `short_dwell_edges / 5.0` (`<=120s`, 523–534) | **Direct encoding** of `rapid_nodes` (`MULE-1,5`, `SUSP-2`) | **Yes** | **0.9920** | **0.8239** | `CONFIRMED LEAKAGE` |
| **10** | `amount_split_flag` | `1.0` if split ratio in `[0.50, 1.20]` (537–550) | **Exact boolean copy** of `split_nodes` (`MULE-4`, `SUSP-3`) | **Yes** | **0.9100** | 0.2824 | `CONFIRMED LEAKAGE` |
| **11** | `cross_bank_tx_count` | `cross_tx / max_tx_count` (553–555) | **Unmasked linear proxy** for `total_tx_count` (`~47%` of all txs are cross-bank!) | **NO (Unmasked!)** | **0.9934** | **0.8504** | `CONFIRMED LEAKAGE` |
| **12** | `is_monitored` | `1.0` if status in `{MONITORED, ...}` (558) | None (`0.0` in benchmark) | No | 0.5000 | 0.0660 | `NO LEAKAGE FOUND` |
| **13** | `degree_centrality` | `(in_deg + out_deg) / (N_train - 1)` (561) | **Exact linear scaling** of `tot_deg` (`MULE-1,2`, `SUSP-4`) | **Yes** | **0.9977** | **0.9567** | `CONFIRMED LEAKAGE` |
| **14** | `in_degree` | `in_deg / max_in_degree` (564) | **Duplicate of idx=5** (`in_deg`, `MULE-1,2,5`) | **Yes** | **0.9878** | **0.8215** | `CONFIRMED LEAKAGE` |
| **15** | `out_degree` | `out_deg / max_out_degree` (567) | **Duplicate of idx=6** (`out_deg`, `MULE-1,2,4`) | **Yes** | **0.9920** | **0.8835** | `CONFIRMED LEAKAGE` |
| **16** | `pagerank_score` | `min(1.0, PR(v) * N_train / 10)` (569–570) | **Unmasked topological proxy** for `in_degree` / centrality | **NO (Unmasked!)** | **0.9142** | 0.3979 | `POTENTIAL LEAKAGE` |
| **17** | `risk_propagation_score` | `_compute_2hop_propagated_risk / 100` (573) | None (`0.0` when `hydrate_risk=False`) | No | 0.5000 | 0.0660 | `NO LEAKAGE FOUND` |
| **18** | `bank_sbi` | `1.0` if `bank == "SBI"` (576) | None (bank one-hot) | No | 0.5578 | 0.0755 | `NO LEAKAGE FOUND` |
| **19** | `bank_axis` | `1.0` if `bank == "AXIS"` (577) | None (bank one-hot) | No | 0.5260 | 0.0697 | `NO LEAKAGE FOUND` |
| **20** | `bank_iob` | `1.0` if `bank == "IOB"` (578) | None (bank one-hot) | No | 0.5555 | 0.0743 | `NO LEAKAGE FOUND` |
| **21** | `has_cycle` | `1.0` if `v in cycle_nodes` (581) | **Exact boolean copy** of `MULE-3` (`cycle_nodes`) | **Yes** | **0.9790** | **0.6292** | `CONFIRMED LEAKAGE` |

---

## 3. Complete 10 Edge Feature Overlap Matrix

*(Single-edge ROC-AUC measured for predicting whether an edge is incident to a `MULE` node across the 5 test graphs.)*

| Edge Idx | Edge Feature Name (`config.py:67-78`) | Formula in `graph_features.py` (Lines 620–687) | Overlap With `generate_labels()` | Single-Edge Test ROC-AUC | Leakage Classification |
|---:|---|---|---|---:|---|
| **0** | `amount_normalized` | `log10(amount+1) / log_amount_scale` (634) | Weak indirect (`MULE-4` split inflow `>=2000`) | 0.5141 | `NO LEAKAGE FOUND` |
| **1** | `dwell_time_normalized` | `min(1.0, min_dwell_sec / 3600.0)` (636–641) | **Direct encoding** of `rapid_nodes` (`dwell <= 120s` $\iff \text{norm\_dwell} \le 0.0333$) | **0.7362** | `CONFIRMED LEAKAGE` |
| **2** | `is_cross_bank` | `1.0` if `sender_bank != receiver_bank` (643) | Indirect (pattern generator uses cross-bank chains) | 0.6161 | `POTENTIAL LEAKAGE` |
| **3** | `tx_type_upi` | `1.0` if `UPI` (646) | None | 0.5237 | `NO LEAKAGE FOUND` |
| **4** | `tx_type_imps` | `1.0` if `IMPS` (647) | None | 0.5253 | `NO LEAKAGE FOUND` |
| **5** | `tx_type_neft` | `1.0` if `NEFT` (648) | None | 0.5411 | `NO LEAKAGE FOUND` |
| **6** | `tx_risk_estimate` | `min(1.0, norm_amt * (1.5 if dwell < 60 else 1.0))` (651) | **Encodes `dwell < 60s`** (subset of `rapid_nodes`) | **0.6567** | `POTENTIAL LEAKAGE` |
| **7** | `rapid_forwarding_flag` | `1.0` if `0 <= dwell < 60s` (655) | **Direct subset** of `rapid_nodes` (`dwell <= 120s`) | **0.6609** | `CONFIRMED LEAKAGE` |
| **8** | `recipient_is_new` | `1.0` if first transfer on `(u, v)` (658) | None (`1.0` for all unique edges) | 0.5000 | `NO LEAKAGE FOUND` |
| **9** | `hour_of_day_normalized` | `last_ts.hour / 23.0` (661–669) | None | 0.5264 | `NO LEAKAGE FOUND` |

---

## 4. Critical Finding on A3-C Feature Masking
Even when all 13 A3-C node features (`[2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21]`) are masked to zero:
1. **`cross_bank_tx_count` (`idx=11`) remains unmasked** and achieves **`ROC-AUC = 0.9934` and `PR-AUC = 0.8504` by itself**, because ~47% of transactions in the simulator are cross-bank, making `cross_bank_tx_count` tightly collinear with `total_tx_count` (`idx=2`) and `degree_centrality` (`idx=13`).
2. **`pagerank_score` (`idx=16`) remains unmasked** (`ROC-AUC = 0.9142`).
3. **`dwell_time_normalized` (`edge_idx=1`) and `rapid_forwarding_flag` (`edge_idx=7`) remain unmasked** in `edge_attr`, allowing `BiDirGatedEdgeGATv2`'s incident edge pooling (`_pool_edges`) to directly reconstruct `short_dwell_count` (`idx=9`).
4. **A simple Random Forest on only the 9 unmasked non-A3-C node features** (with zero graph message passing) achieves **`ROC-AUC = 0.9939`, `PR-AUC = 0.8843`, and `MULE F1 = 0.8221`**.
