"""
FastAPI Router for Phase 7 Read-Only Investigator Agent, FAISS RAG, Topology Matching,
and Draft Forensic Dossier Export.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional
from fastapi import APIRouter, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from adsl_core.llm import GLOBAL_LLM_CLIENT

from .agent_graph import GLOBAL_INVESTIGATOR_AGENT, export_draft_dossier_pdf
from .agent_tools import GLOBAL_TOOL_EXECUTOR
from .rag_store import GLOBAL_RAG_INDEX
from .topology_matcher import GLOBAL_TOPOLOGY_MATCHER

investigations_v2_router = APIRouter(prefix="/api/agent/v2", tags=["Investigator Agent V2 (Phase 7)"])

BankLiteral = Literal["SBI", "AXIS", "IOB"]


class AgentInvestigateRequest(BaseModel):
    bank: BankLiteral
    account_id: str
    question: str = "Why was this decision selected and are there similar historical cases or rings?"
    counterpart_id: Optional[str] = None
    destination_bank: Optional[BankLiteral] = None
    amount: int = Field(default=10000, gt=0)
    channel: str = "UPI"
    transaction_id: Optional[str] = None
    case_id: Optional[str] = None


class ToolExecuteRequest(BaseModel):
    tool_name: str
    args: Dict[str, Any] = Field(default_factory=dict)


@investigations_v2_router.get("/llm/status")
def llm_adapter_status():
    return GLOBAL_LLM_CLIENT.status()


@investigations_v2_router.post("/investigate")
def run_read_only_investigation(req: AgentInvestigateRequest):
    return GLOBAL_INVESTIGATOR_AGENT.investigate(**req.model_dump(), enforce_domain_guard=False)


@investigations_v2_router.post("/ask")
def ask_adsl_grounded(req: AgentInvestigateRequest):
    return GLOBAL_INVESTIGATOR_AGENT.investigate(**req.model_dump(), enforce_domain_guard=True)


@investigations_v2_router.post("/dossier/pdf")
def download_draft_dossier_pdf(req: AgentInvestigateRequest):
    meta, pdf_bytes = export_draft_dossier_pdf(
        bank=req.bank,
        account_id=req.account_id,
        question=req.question,
        transaction_id=req.transaction_id,
        case_id=req.case_id,
        counterpart_id=req.counterpart_id,
        destination_bank=req.destination_bank,
        amount=req.amount,
    )
    sig = meta.get("signature") or {}
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="draft_dossier_{req.account_id}.pdf"',
            "X-Report-ID": str(meta.get("report_id") or ""),
            "X-Case-ID": str(meta.get("case_id") or ""),
            "X-Report-Signature-ID": str(sig.get("signature_id") or ""),
            "X-Report-Signature-B64": str(sig.get("signature_b64") or ""),
            "X-Report-Key-ID": str(sig.get("key_id") or ""),
        },
    )


@investigations_v2_router.get("/rag/search")
def rag_search(query: str = Query(...), top_k: int = Query(5, ge=1, le=20)):
    return {"query": query, "matches": GLOBAL_RAG_INDEX.retrieve(query, top_k=top_k, refresh_first=True)}


@investigations_v2_router.post("/topology/similar")
def match_ring_topology(ego: Dict[str, Any]):
    return {
        "matches": GLOBAL_TOPOLOGY_MATCHER.find_similar_rings(
            nodes=ego.get("nodes", []), edges=ego.get("edges", []), refresh_first=True
        )
    }


@investigations_v2_router.post("/tools/execute")
def execute_readonly_agent_tool(req: ToolExecuteRequest):
    return GLOBAL_TOOL_EXECUTOR.execute_tool(req.tool_name, req.args)
