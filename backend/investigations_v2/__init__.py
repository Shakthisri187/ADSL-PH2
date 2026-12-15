"""
Phase 7 Read-Only LangGraph Investigator Agent Subsystem:
- Unified Gemini LLMClient adapter with evidence-grounded deterministic fallback
- Local FAISS RAG index over reviewed cases & fraud-typology documents
- Graph-embedding FAISS nearest-neighbor topology ring matcher
- Strictly read-only tool executor (all lien/ledger/shadow writes rejected)
- Draft dossier synthesis reusing existing ReportLab PDF renderer
Never sits in the real-time transaction scoring/settlement path.
"""

from .agent_graph import (
    ADSLInvestigatorAgent,
    GLOBAL_INVESTIGATOR_AGENT,
    InvestigatorAnalysisOutput,
    export_draft_dossier_pdf,
)
from .agent_tools import AgentToolExecutor, GLOBAL_TOOL_EXECUTOR
from .rag_store import GLOBAL_RAG_INDEX, LocalFaissRAGIndex
from .topology_matcher import GLOBAL_TOPOLOGY_MATCHER, RingTopologyMatcher, compute_topology_embedding

__all__ = [
    "ADSLInvestigatorAgent",
    "AgentToolExecutor",
    "GLOBAL_INVESTIGATOR_AGENT",
    "GLOBAL_RAG_INDEX",
    "GLOBAL_TOOL_EXECUTOR",
    "GLOBAL_TOPOLOGY_MATCHER",
    "InvestigatorAnalysisOutput",
    "LocalFaissRAGIndex",
    "RingTopologyMatcher",
    "compute_topology_embedding",
    "export_draft_dossier_pdf",
]
