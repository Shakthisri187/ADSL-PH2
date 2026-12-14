"""
PDF Dossier Renderer using ReportLab for ADSL Phase II Forensic Reports.
Renders all 14 required sections cleanly, clearly separating verified records
from AI-assisted interpretation and preserving original ML numerical scores.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _esc(val: Any) -> str:
    txt = str(val if val is not None else "N/A")
    return txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_forensic_pdf_bytes(report: Dict[str, Any]) -> bytes:
    """Renders a persisted forensic report dict into PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"ADSL Forensic Dossier {report.get('case_id', '')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AdslTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AdslSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    sec_style = ParagraphStyle(
        "AdslSection",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AdslBody",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3,
    )
    ai_tag_style = ParagraphStyle(
        "AdslAiTag",
        parent=styles["Normal"],
        fontSize=8.3,
        leading=11.8,
        textColor=colors.HexColor("#334155"),
        leftIndent=6,
        spaceAfter=3,
    )

    payload = report.get("report_payload", {})
    secs = payload.get("sections", {})

    story: List[Any] = []
    status_badge = report.get("status", "DRAFT")
    story.append(Paragraph(f"ADSL Forensic Investigation Dossier [{_esc(status_badge)}]", title_style))
    story.append(
        Paragraph(
            f"Report ID: {_esc(report.get('report_id'))} | Version: v{_esc(report.get('version'))} | "
            f"Case ID: {_esc(report.get('case_id'))} | Generated: {_esc(payload.get('generated_at'))}",
            subtitle_style,
        )
    )

    def add_kv_table(rows: List[List[str]]) -> None:
        t = Table([[Paragraph(f"<b>{_esc(k)}</b>", body_style), Paragraph(_esc(v), body_style)] for k, v in rows], colWidths=[54 * mm, 120 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 4))

    # 1. Case Identification
    s1 = secs.get("1_case_identification_and_status", {})
    story.append(Paragraph("1. Case Identification & Investigation Status [Verified Record]", sec_style))
    add_kv_table([
        ("Case ID", s1.get("case_id")),
        ("Investigation Status", s1.get("investigation_status")),
        ("Audit Status", s1.get("audit_status")),
        ("Trigger Source", f"{s1.get('trigger_source')} (Tx: {s1.get('trigger_transaction_id') or 'N/A'})"),
        ("Agent Iterations / Mode", f"{s1.get('iteration_count', 1)} | {s1.get('llm_mode')}"),
    ])

    # 2. Executive Summary
    s2 = secs.get("2_executive_summary", {})
    story.append(Paragraph("2. Executive Summary", sec_style))
    story.append(Paragraph(f"<b>[Verified Policy Notice]</b> {_esc(s2.get('verified_classification_notice'))}", body_style))
    story.append(Paragraph(f"<b>[AI-Assisted Interpretation]</b> {_esc(s2.get('ai_assisted_summary'))}", ai_tag_style))
    story.append(Paragraph(f"<b>Suspicion Tier:</b> {_esc(s2.get('suspicion_tier'))} | <b>Confirmed Fraud:</b> False (Pending Human Review)", body_style))

    # 3. Suspicious Account Info
    s3 = secs.get("3_suspicious_account_information", {})
    story.append(Paragraph("3. Suspicious Account Information [Verified Ledger Record]", sec_style))
    add_kv_table([
        ("Account ID / Masked", f"{s3.get('account_id')} ({s3.get('masked_account_id')})"),
        ("Bank / Type / Class", f"{s3.get('bank')} | {s3.get('account_type')} | {s3.get('account_classification')}"),
        ("Status / Created / Location", f"{s3.get('account_status')} | {s3.get('account_created_date')} | {s3.get('home_location')}"),
        ("Current Balance", f"INR {int(s3.get('current_balance_inr', 0) or 0):,}"),
        ("Stored Behaviour Risk", f"{s3.get('stored_behaviour_risk_score', 0):.1f}/100 ({s3.get('stored_behaviour_risk_level')})"),
    ])

    # 4. Transaction Timeline
    s4 = secs.get("4_transaction_timeline", [])
    story.append(Paragraph(f"4. Transaction Timeline ({len(s4)} recent ledger records) [Verified]", sec_style))
    if s4:
        trows = [[
            Paragraph("<b>Tx ID</b>", body_style),
            Paragraph("<b>Dir</b>", body_style),
            Paragraph("<b>Route</b>", body_style),
            Paragraph("<b>Amount</b>", body_style),
            Paragraph("<b>Status</b>", body_style),
        ]]
        for tx in s4[:10]:
            trows.append([
                Paragraph(_esc(tx.get("transaction_id")), body_style),
                Paragraph(_esc(tx.get("direction")), body_style),
                Paragraph(_esc(f"{tx.get('banks')} ({tx.get('counterparty_masked')})"), body_style),
                Paragraph(_esc(f"INR {int(tx.get('amount_inr', 0)):,}"), body_style),
                Paragraph(_esc(tx.get("status")), body_style),
            ])
        tt = Table(trows, colWidths=[40 * mm, 20 * mm, 52 * mm, 30 * mm, 32 * mm])
        tt.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(tt)
        story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("No transactions found in ledger.", body_style))

    # 5. Incoming/Outgoing Patterns
    s5 = secs.get("5_incoming_and_outgoing_patterns", {})
    s5m = s5.get("verified_metrics", {})
    s5ai = s5.get("ai_interpretation", {})
    story.append(Paragraph("5. Incoming & Outgoing Transaction Patterns", sec_style))
    story.append(Paragraph(
        f"<b>[Verified Metrics]</b> Inflow: {s5m.get('incoming_count', 0)} tx (INR {int(s5m.get('total_incoming_amount', 0)):,}), "
        f"Outflow: {s5m.get('outgoing_count', 0)} tx (INR {int(s5m.get('total_outgoing_amount', 0)):,}), "
        f"Pass-through ratio: {s5m.get('pass_through_ratio', 0)}, Cross-bank: {s5m.get('cross_bank_count', 0)}.",
        body_style,
    ))
    story.append(Paragraph(f"<b>[AI-Assisted Interpretation]</b> {_esc(s5ai.get('summary'))}", ai_tag_style))

    # 6. Graph Relationships
    s6 = secs.get("6_graph_relationships_and_connections", {})
    s6m = s6.get("verified_graph_metrics", {})
    s6ai = s6.get("ai_interpretation", {})
    story.append(Paragraph("6. Graph Relationships & Suspicious Account Connections", sec_style))
    story.append(Paragraph(
        f"<b>[Verified Graph]</b> Nodes: {s6m.get('subgraph_node_count', 0)}, Edges: {s6m.get('subgraph_edge_count', 0)}, "
        f"In-Degree: {s6m.get('in_degree', 0)}, Out-Degree: {s6m.get('out_degree', 0)}, "
        f"Connected: {_esc(', '.join(s6m.get('connected_accounts_masked', [])[:8]) or 'None')}.",
        body_style,
    ))
    story.append(Paragraph(f"<b>[AI-Assisted Interpretation]</b> {_esc(s6ai.get('summary'))}", ai_tag_style))

    # 7. XGBoost Findings
    s7 = secs.get("7_existing_xgboost_findings", {})
    story.append(Paragraph("7. Existing XGBoost Risk Findings [Original Model Output]", sec_style))
    story.append(Paragraph(
        f"Max XGBoost Risk Score: {float(s7.get('max_xgboost_risk_score', 0.0)):.2f}/100 | "
        f"Max Combined Score: {float(s7.get('max_combined_risk_score', 0.0)):.2f}/100 | "
        f"Linked Assessments: {len(s7.get('assessments', []))}",
        body_style,
    ))

    # 8. GATv2 Findings
    s8 = secs.get("8_existing_gatv2_findings", {})
    story.append(Paragraph("8. Existing GATv2 Classification & Graph Evidence [Original Model Output]", sec_style))
    story.append(Paragraph(
        f"Classification: {_esc(s8.get('classification'))} | "
        f"Mule Probability: {float(s8.get('mule_probability', 0.0))*100:.1f}% | "
        f"GNN Risk Score: {float(s8.get('gnn_risk_score', 0.0)):.1f}/100 | "
        f"Pattern: {_esc(s8.get('network_pattern'))}",
        body_style,
    ))

    # 9. Q-Learning Path
    s9 = secs.get("9_q_learning_investigation_path", {})
    story.append(Paragraph("9. Q-Learning Investigation Path & Selected Actions [Original RL Output]", sec_style))
    story.append(Paragraph(f"Primary RL Action: {_esc(s9.get('primary_rl_action'))} ({len(s9.get('decisions', []))} logged decisions)", body_style))

    # 10. Historical Similarities
    s10 = secs.get("10_historical_investigation_similarities", {})
    story.append(Paragraph("10. Retrieved Historical Investigation Similarities", sec_style))
    story.append(Paragraph(f"<i>{_esc(s10.get('disclaimer'))}</i>", body_style))
    sims = s10.get("similar_cases", [])
    if sims:
        for sim in sims[:3]:
            story.append(Paragraph(
                f"- {_esc(sim.get('similar_case_id'))} ({_esc(sim.get('bank'))} {_esc(sim.get('masked_account_id'))}): "
                f"{sim.get('similarity_percent', 0)}% similarity | Outcome: {_esc(sim.get('human_review_status'))}",
                body_style,
            ))
    else:
        story.append(Paragraph("No prior similar cases found in fraud intelligence memory.", body_style))

    # 11. Evidence Supporting Suspicion
    s11 = secs.get("11_evidence_supporting_suspicion", {})
    story.append(Paragraph("11. Evidence Supporting the Suspicion", sec_style))
    for pt in (s11.get("key_evidence_points") or s11.get("verified_facts") or ["See sections 4-9."])[:6]:
        story.append(Paragraph(f"- {_esc(pt)}", body_style))

    # 12. Gaps and Conflicts
    s12 = secs.get("12_evidence_gaps_and_conflicts", {})
    story.append(Paragraph("12. Evidence Gaps & Conflicting Findings [Evidence Auditor]", sec_style))
    story.append(Paragraph(f"Audit Status: {_esc(s12.get('audit_status'))} | {_esc(s12.get('audit_notes'))}", body_style))
    for item in (s12.get("conflicting_findings", []) + s12.get("missing_information", []) + s12.get("unsupported_claims", []))[:6]:
        story.append(Paragraph(f"- {_esc(item)}", body_style))

    # 13. Next Steps
    s13 = secs.get("13_suggested_next_steps", {})
    story.append(Paragraph("13. Suggested Next Investigation Steps [AI-Assisted Recommendation]", sec_style))
    story.append(Paragraph(_esc(s13.get("recommended_next_step")), ai_tag_style))

    # 14. Human Review & Approval Status
    s14 = secs.get("14_human_review_and_approval_status", {})
    story.append(Paragraph("14. Human Review & Approval Status", sec_style))
    add_kv_table([
        ("Human Case Review Status", s14.get("human_review_status")),
        ("Case Reviewed By", s14.get("reviewed_by") or "Pending"),
        ("Report Status", s14.get("report_approval_status")),
        ("Approved By / At", f"{s14.get('approved_by') or 'Pending'} ({s14.get('approved_at') or 'N/A'})"),
    ])

    doc.build(story)
    return buf.getvalue()
