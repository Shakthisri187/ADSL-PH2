"""
Authorized Simulated Action Management & Bank-Specific Visual PDF Reports (Part 13 & 14).
- All consequential simulated actions require authorization check, recorded reason,
  audit trail, service identity, and support explicit rollback.
- Bank-scoped PDF forensic reports enforce bank isolation and include ReportLab
  visual diagrams (network path flow, calibrated probability & uncertainty bar, timeline).
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from adapters.tokenization import authorize_bank_access
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .investigation_engine import get_blue_investigation

VALID_ACTION_TYPES = {"HONEYPOT_DIVERSION", "SHADOW_LIEN", "ESCALATE", "MONITOR", "RELEASE"}


def apply_authorized_action(
    investigation_id: str,
    action_type: str,
    reason: str,
    authorized_by: str,
    actor_bank_scope: str = "CONSORTIUM",
) -> Dict[str, Any]:
    initialize_master_phase2_tables()
    act = action_type.strip().upper()
    if act not in VALID_ACTION_TYPES:
        raise ValueError(f"Unsupported action_type '{action_type}'. Allowed: {sorted(VALID_ACTION_TYPES)}")
    if not (reason or "").strip():
        raise ValueError("Action reason is mandatory for auditability")

    inv = get_blue_investigation(investigation_id, bank_scope=actor_bank_scope)
    if not inv:
        raise PermissionError(f"Not authorized or investigation {investigation_id} not found for scope {actor_bank_scope}")

    if not authorize_bank_access(actor_bank_scope, inv["primary_bank"]):
        raise PermissionError(f"Bank scope {actor_bank_scope} is not authorized to enforce on {inv['primary_bank']}")

    action_id = f"ACT_{uuid.uuid4().hex[:10].upper()}"
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO action_authorizations (
                    action_id, investigation_id, transaction_id, subject_token,
                    bank, action_type, status, reason, authorized_by, service_identity
                ) VALUES (%s, %s, %s, %s, %s, %s, 'APPLIED', %s, %s, 'ADSL_SIMULATED_DEFENSE_CONTROLLER')
                """,
                (action_id, investigation_id, inv["transaction_id"], inv["subject_token"], inv["primary_bank"], act, reason, authorized_by),
            )
            cur.execute(
                """
                INSERT INTO phase2_audit_logs (actor_id, actor_role, bank_scope, event_type, resource_id, details)
                VALUES (%s, 'AUTHORIZED_OFFICER', %s, 'SIMULATED_ACTION_APPLIED', %s, %s::jsonb)
                """,
                (authorized_by, actor_bank_scope, action_id, json.dumps({"investigation_id": investigation_id, "action_type": act, "reason": reason})),
            )
        conn.commit()
    finally:
        conn.close()

    return {"status": "ok", "action_id": action_id, "action_type": act, "investigation_id": investigation_id, "simulated_only": True}


def rollback_authorized_action(action_id: str, authorized_by: str, reason: str, actor_bank_scope: str = "CONSORTIUM") -> Dict[str, Any]:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT investigation_id, transaction_id, subject_token, bank, action_type FROM action_authorizations WHERE action_id = %s",
                (action_id,),
            )
            row = cur.fetchone()
            if not row:
                raise ValueError(f"Action {action_id} not found")
            inv_id, tx_id, tok, bank, orig_act = row
            if not authorize_bank_access(actor_bank_scope, bank):
                raise PermissionError(f"Scope {actor_bank_scope} cannot roll back {bank} action")

            rb_id = f"ACT_RB_{uuid.uuid4().hex[:8].upper()}"
            cur.execute("UPDATE action_authorizations SET status = 'ROLLED_BACK' WHERE action_id = %s", (action_id,))
            cur.execute(
                """
                INSERT INTO action_authorizations (
                    action_id, investigation_id, transaction_id, subject_token,
                    bank, action_type, status, reason, authorized_by, rollback_of_action_id
                ) VALUES (%s, %s, %s, %s, %s, 'ROLLBACK', 'APPLIED', %s, %s, %s)
                """,
                (rb_id, inv_id, tx_id, tok, bank, f"Rollback of {orig_act}: {reason}", authorized_by, action_id),
            )
            cur.execute(
                """
                INSERT INTO phase2_audit_logs (actor_id, actor_role, bank_scope, event_type, resource_id, details)
                VALUES (%s, 'AUTHORIZED_OFFICER', %s, 'ACTION_ROLLED_BACK', %s, %s::jsonb)
                """,
                (authorized_by, actor_bank_scope, rb_id, json.dumps({"rolled_back": action_id, "reason": reason})),
            )
        conn.commit()
        return {"status": "ok", "rollback_action_id": rb_id, "rolled_back": action_id}
    finally:
        conn.close()


def generate_bank_forensic_report(investigation_id: str, bank_scope: str = "CONSORTIUM", created_by: str = "BLUE_TEAM_ENGINE") -> Dict[str, Any]:
    """Builds a bank-scoped 17-section reproducible forensic report."""
    initialize_master_phase2_tables()
    scope = (bank_scope or "CONSORTIUM").strip().upper()
    inv = get_blue_investigation(investigation_id, bank_scope=scope)
    if not inv:
        raise PermissionError(f"Investigation {investigation_id} not found or inaccessible for bank scope {scope}")

    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT action_id, action_type, status, reason, authorized_by, created_at FROM action_authorizations WHERE investigation_id = %s ORDER BY id ASC",
                (investigation_id,),
            )
            actions = [
                {"action_id": a[0], "action_type": a[1], "status": a[2], "reason": a[3], "authorized_by": a[4], "created_at": a[5].isoformat() if a[5] else None}
                for a in cur.fetchall()
            ]
            cur.execute("SELECT COALESCE(MAX(version), 0) FROM bank_forensic_reports WHERE investigation_id = %s AND bank_scope = %s", (investigation_id, scope))
            next_ver = int(cur.fetchone()[0] or 0) + 1
    finally:
        conn.close()

    report_id = f"BRPT_{scope}_{uuid.uuid4().hex[:8].upper()}"
    snap = inv.get("graph_snapshot") or {}
    payload = {
        "report_id": report_id,
        "bank_scope": scope,
        "generated_at": datetime.now().isoformat(),
        "sections": {
            "1_investigation_summary": inv["lead_summary"].get("narrative", {}).get("summary", ""),
            "2_involved_banks": inv["participating_banks"],
            "3_transaction_timeline": (inv.get("agent_executions") or [{}])[0].get("structured_output", {}).get("canonical_history", []),
            "4_relevant_account_activity": {
                "subject_token": inv["subject_token"],
                "subject_ref_scoped": inv["subject_account_ref"],
                "primary_bank": inv["primary_bank"],
            },
            "5_cross_bank_paths": snap.get("graph_payload", {}).get("cross_bank_paths", []),
            "6_transaction_graph_metrics": {
                "node_count": snap.get("node_count", 0),
                "edge_count": snap.get("edge_count", 0),
                "cross_bank_edges": snap.get("cross_bank_edge_count", 0),
            },
            "7_mule_network_structure": snap.get("graph_payload", {}),
            "8_gatv2_model_findings": {
                "classification": inv["gnn_classification"],
                "mule_probability": inv["gnn_mule_probability"],
            },
            "9_specialist_agent_findings": [
                {"agent": a["agent_name"], "model_used": a["model_used"], "output": a["structured_output"]}
                for a in inv.get("agent_executions", [])
            ],
            "10_supporting_evidence": [e for e in inv.get("evidence_items", []) if e["evidence_kind"] == "OBSERVED_FACT"],
            "11_contradictory_evidence": [e for e in inv.get("evidence_items", []) if e["evidence_kind"] == "CONTRADICTORY_EVIDENCE"],
            "12_human_review_decision": inv.get("reviews", []),
            "13_model_predictions": {
                "predicted_finding": inv["predicted_finding"],
                "calibrated_probability": inv["calibrated_probability"],
                "uncertainty_score": inv["uncertainty_score"],
                "rl_recommended_action": inv["rl_recommended_action"],
            },
            "14_investigation_actions": actions,
            "15_evidence_limitations": [e for e in inv.get("evidence_items", []) if e["evidence_kind"] == "MISSING_EVIDENCE"],
            "16_final_investigation_status": inv["status"],
            "17_model_and_dataset_version": {
                "model_version": inv["model_version"],
                "llm_mode": inv["llm_mode"],
            },
        },
    }

    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO bank_forensic_reports (
                    report_id, investigation_id, bank_scope, version, status,
                    report_payload, model_version, created_by
                ) VALUES (%s, %s, %s, %s, 'DRAFT', %s::jsonb, %s, %s)
                """,
                (report_id, investigation_id, scope, next_ver, json.dumps(payload), inv["model_version"], created_by),
            )
        conn.commit()
    finally:
        conn.close()

    return get_bank_report(report_id)


def get_bank_report(report_id: str) -> Optional[Dict[str, Any]]:
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_id, investigation_id, bank_scope, version, status,
                       report_payload, model_version, created_by, approved_by, created_at
                FROM bank_forensic_reports WHERE report_id = %s
                """,
                (report_id,),
            )
            r = cur.fetchone()
            if not r:
                return None
            return {
                "report_id": r[0],
                "investigation_id": r[1],
                "bank_scope": r[2],
                "version": int(r[3]),
                "status": r[4],
                "report_payload": dict(r[5] or {}),
                "model_version": r[6],
                "created_by": r[7],
                "approved_by": r[8],
                "created_at": r[9].isoformat() if r[9] else None,
            }
    finally:
        conn.close()


def list_bank_reports(bank_scope: str = "CONSORTIUM", limit: int = 30) -> List[Dict[str, Any]]:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        scope = (bank_scope or "CONSORTIUM").strip().upper()
        with conn.cursor() as cur:
            if scope in ("CONSORTIUM", "ALL"):
                cur.execute(
                    """
                    SELECT report_id, investigation_id, bank_scope, version, status, model_version, created_at
                    FROM bank_forensic_reports ORDER BY id DESC LIMIT %s
                    """,
                    (limit,),
                )
            else:
                cur.execute(
                    """
                    SELECT report_id, investigation_id, bank_scope, version, status, model_version, created_at
                    FROM bank_forensic_reports WHERE bank_scope = %s ORDER BY id DESC LIMIT %s
                    """,
                    (scope, limit),
                )
            return [
                {
                    "report_id": r[0],
                    "investigation_id": r[1],
                    "bank_scope": r[2],
                    "version": int(r[3]),
                    "status": r[4],
                    "model_version": r[5],
                    "created_at": r[6].isoformat() if r[6] else None,
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def _esc(v: Any) -> str:
    return str(v if v is not None else "N/A").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_bank_forensic_pdf(report: Dict[str, Any]) -> bytes:
    """Renders bank-scoped 17-section forensic dossier with ReportLab vector visuals."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("BT", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#0F172A"))
    sec_st = ParagraphStyle("BS", parent=styles["Heading2"], fontSize=10, textColor=colors.HexColor("#1E293B"), spaceBefore=8, spaceAfter=3)
    body_st = ParagraphStyle("BB", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1E293B"))

    secs = report["report_payload"]["sections"]
    story: List[Any] = [
        Paragraph(f"ADSL Bank-Scoped Forensic Report [{_esc(report['bank_scope'])}]", title_st),
        Paragraph(
            f"Report: {_esc(report['report_id'])} | Inv: {_esc(report['investigation_id'])} | "
            f"Model: {_esc(report['model_version'])} | Status: {_esc(report['status'])}",
            body_st,
        ),
        Spacer(1, 6),
    ]

    # Visual 1: Network Flow Diagram (ReportLab Drawing)
    d_graph = Drawing(440, 85)
    d_graph.add(Rect(0, 0, 440, 85, fillColor=colors.HexColor("#F8FAFC"), strokeColor=colors.HexColor("#CBD5E1")))
    d_graph.add(String(10, 70, "Visual Graph Topology Snapshot (Tokenized Cross-Bank Entities)", fontSize=8.5, fillColor=colors.HexColor("#0F172A")))
    nodes = secs.get("7_mule_network_structure", {}).get("nodes", [])[:4]
    if not nodes:
        nodes = [{"token": secs["4_relevant_account_activity"]["subject_token"], "bank": secs["4_relevant_account_activity"]["primary_bank"]}]
    x_positions = [55 + i * 105 for i in range(len(nodes))]
    for i in range(len(x_positions) - 1):
        d_graph.add(Line(x_positions[i] + 16, 38, x_positions[i + 1] - 16, 38, strokeColor=colors.HexColor("#2563EB"), strokeWidth=1.5))
    for x, nd in zip(x_positions, nodes):
        d_graph.add(Circle(x, 38, 15, fillColor=colors.HexColor("#1E293B"), strokeColor=colors.HexColor("#3B82F6")))
        d_graph.add(String(x - 10, 35, _esc(nd.get("bank", "BNK")), fontSize=7, fillColor=colors.white))
        d_graph.add(String(x - 28, 10, _esc(str(nd.get("token", ""))[:13]), fontSize=6.5, fillColor=colors.HexColor("#334155")))
    story.append(d_graph)
    story.append(Spacer(1, 6))

    # Visual 2: Model Probability & Uncertainty Bar Chart
    preds = secs.get("13_model_predictions", {})
    cal_p = float(preds.get("calibrated_probability") or 0.0) * 100.0
    unc = float(preds.get("uncertainty_score") or 0.0) * 100.0
    gnn_p = float(secs.get("8_gatv2_model_findings", {}).get("mule_probability") or 0.0) * 100.0
    d_chart = Drawing(440, 95)
    bc = HorizontalBarChart()
    bc.x, bc.y, bc.width, bc.height = 110, 15, 290, 65
    bc.data = [[cal_p, gnn_p, unc]]
    bc.categoryAxis.categoryNames = ["Calibrated ML (%)", "GATv2 Mule (%)", "Uncertainty (%)"]
    bc.valueAxis.valueMin, bc.valueAxis.valueMax = 0, 100
    bc.bars[0].fillColor = colors.HexColor("#2563EB")
    d_chart.add(bc)
    story.append(d_chart)
    story.append(Spacer(1, 6))

    ordered_titles = [
        ("1. Investigation Summary", secs.get("1_investigation_summary")),
        ("2. Involved Banks", ", ".join(secs.get("2_involved_banks", []))),
        ("3. Transaction Timeline Count", f"{len(secs.get('3_transaction_timeline', []))} canonical records"),
        ("4. Account Activity (Bank-Scoped)", json.dumps(secs.get("4_relevant_account_activity"))),
        ("5. Cross-Bank Paths", "; ".join(secs.get("5_cross_bank_paths", [])[:4]) or "None observed"),
        ("6. Graph Metrics", json.dumps(secs.get("6_transaction_graph_metrics"))),
        ("7. Network Structure Nodes", f"{len(secs.get('7_mule_network_structure', {}).get('nodes', []))} nodes"),
        ("8. GATv2 Findings", json.dumps(secs.get("8_gatv2_model_findings"))),
        ("9. Specialist Agent Count", f"{len(secs.get('9_specialist_agent_findings', []))} agents executed"),
        ("10. Supporting Facts", "; ".join(e.get("description", "") for e in secs.get("10_supporting_evidence", [])[:4]) or "None"),
        ("11. Contradictory Evidence", "; ".join(e.get("description", "") for e in secs.get("11_contradictory_evidence", [])) or "None"),
        ("12. Human Review Decisions", json.dumps(secs.get("12_human_review_decision"))),
        ("13. Model Predictions", json.dumps(preds)),
        ("14. Investigation Actions", json.dumps(secs.get("14_investigation_actions"))),
        ("15. Evidence Limitations", "; ".join(e.get("description", "") for e in secs.get("15_evidence_limitations", [])) or "None"),
        ("16. Final Status", secs.get("16_final_investigation_status")),
        ("17. Model & Dataset Version", json.dumps(secs.get("17_model_and_dataset_version"))),
    ]
    for title, content in ordered_titles:
        story.append(Paragraph(_esc(title), sec_st))
        story.append(Paragraph(_esc(content), body_st))

    doc.build(story)
    return buf.getvalue()
