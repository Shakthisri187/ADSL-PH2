"""
Strict Pydantic v2 schemas for ADSL Phase II Multi-Agent Investigation,
Fraud Intelligence Memory, Forensic Dossiers, and Analyst Assistant.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class TransactionAnalystOutput(BaseModel):
    summary: str
    velocity_assessment: str
    fund_movement_patterns: List[str] = Field(default_factory=list)
    anomalies_detected: List[str] = Field(default_factory=list)
    supporting_tx_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_additional_data: bool = False
    ai_interpretation_note: str = "AI-assisted summary grounded strictly in retrieved ledger transactions."


class GraphInvestigatorOutput(BaseModel):
    summary: str
    gatv2_classification: str = "UNKNOWN"
    gatv2_mule_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    network_pattern: str = "UNKNOWN"
    suspicious_connected_accounts: List[str] = Field(default_factory=list)
    graph_paths: List[str] = Field(default_factory=list)
    graph_evidence: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_additional_data: bool = False
    ai_interpretation_note: str = "AI-assisted graph interpretation grounded in NetworkX subgraph and GATv2 output."


class BehaviourAnalystOutput(BaseModel):
    summary: str
    account_profile_type: str = "PERSONAL"
    baseline_comparison: List[str] = Field(default_factory=list)
    behavioural_deviations: List[str] = Field(default_factory=list)
    supporting_metrics: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_additional_data: bool = False
    ai_interpretation_note: str = "AI-assisted behavioural comparison grounded in behaviour_history and profile tables."


class EvidenceAuditorOutput(BaseModel):
    audit_status: Literal["VERIFIED", "NEEDS_ADDITIONAL_EVIDENCE", "CONFLICTS_FOUND"] = "VERIFIED"
    verified_facts: List[str] = Field(default_factory=list)
    model_predictions_separated: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    conflicting_findings: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    reinvestigation_requested: bool = False
    requested_agents: List[str] = Field(default_factory=list)
    audit_notes: str = ""


class LeadInvestigatorOutput(BaseModel):
    case_assessment: str
    suspicion_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    confirmed_fraud: bool = False  # Always False — human review required for confirmation
    key_evidence_points: List[str] = Field(default_factory=list)
    model_vs_fact_distinction: str = ""
    disagreements_or_gaps: List[str] = Field(default_factory=list)
    similar_case_context: str = ""
    recommended_next_step: str = "Human SOC analyst review required prior to any enforcement action."
    recommended_human_options: List[str] = Field(
        default_factory=lambda: ["MONITOR", "REQUEST_KYC_VERIFICATION", "RESTRICT_PENDING_REVIEW", "RELEASE"]
    )


class StartInvestigationRequest(BaseModel):
    account_id: str
    bank: Optional[str] = None
    transaction_id: Optional[str] = None
    trigger_source: str = "MANUAL"
    force_new: bool = False


class OutcomeReviewRequest(BaseModel):
    human_status: Literal["CONFIRMED_SUSPICIOUS", "FALSE_POSITIVE", "ESCALATED", "CLEARED"]
    reviewer_id: str = "COMPLIANCE_OFFICER_01"
    notes: str = ""


class ApproveReportRequest(BaseModel):
    approved_by: str = "COMPLIANCE_OFFICER_01"
    notes: str = ""


class AssistantQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


class AssistantResponse(BaseModel):
    case_id: str
    question: str
    answer: str
    grounded_in_evidence: bool
    evidence_citations: List[str] = Field(default_factory=list)
    memory_citations: List[str] = Field(default_factory=list)
    llm_mode: str
