"""Serializable LangGraph state and public execution contracts."""

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints
from typing_extensions import NotRequired, TypedDict

from .complexity import Assessment
from .cost import BudgetSummary, CostSummary, Invocation
from .router import Mode, Strategy


class WorkflowStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"


Actor = Literal["navigator", "extractor", "evaluator"]
Node = Literal["supervisor", "navigator", "extractor", "evaluator", "__end__"]
Requirement = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class SupervisorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    next_node: Actor
    instruction: Requirement


ClaimType = Literal["FACTUAL", "NUMERICAL", "DATE", "COMPARATIVE", "ATTRIBUTED_STATEMENT", "INFERENCE"]
ClaimStatus = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONTRADICTED",
                      "CONFLICTING", "INSUFFICIENT_EVIDENCE", "UNVERIFIED"]


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement: Requirement
    claim_text: Requirement | None = None
    claim_type: ClaimType = "FACTUAL"
    source_url: Requirement | None = None
    evidence_id: Requirement
    quote: Requirement


class EvaluatorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_complete: StrictBool
    findings: list[Finding] = Field(max_length=32)
    missing_requirements: list[Requirement] = Field(max_length=32)
    summary_markdown: str = Field(max_length=12000)


class Evidence(TypedDict):
    evidence_id: str
    source_url: str
    extraction_method: str
    timestamp: str
    content: str
    content_type: Literal["text", "binary"]
    metadata: dict[str, str | int | bool]


ExecutionType = Literal["SEQUENTIAL", "PARALLEL"]
Parallelism = Literal["auto", "sequential", "parallel"]


class WorkerResult(BaseModel):
    worker_id: str
    task_id: str
    execution_id: str
    target_url: str
    confirmed_url: str | None = None
    status: Literal["QUEUED", "RUNNING", "COMPLETED", "PARTIAL", "FAILED",
                    "TIMED_OUT", "CANCELLED", "SKIPPED"] = "QUEUED"
    evidence: list[Evidence] = Field(default_factory=list)
    completed_requirements: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    model_call_count: int = 0
    tool_call_count: int = 0
    retry_count: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: float = 0
    error_category: str | None = None
    failure_reason: str | None = None


class StepRecord(TypedDict):
    worker_id: NotRequired[str]
    task_id: NotRequired[str]
    execution_id: str
    event_type: str
    node_name: str
    action: str
    status: str
    timestamp: str
    duration_ms: float
    retry_count: int
    source_url: str | None
    error_category: str | None
    message: str
    details: NotRequired[dict]


class ModelUsage(BaseModel):
    successful_calls: int = 0
    failed_calls: int = 0
    fallback_attempts: int = 0
    escalation_count: int = 0
    duration_ms: float = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class Claim(BaseModel):
    claim_id: str
    claim_text: str
    claim_type: ClaimType
    requirement_ids: list[str]
    proposed_evidence_ids: list[str]
    verified_evidence_ids: list[str] = Field(default_factory=list)
    supporting_quotes: list[str] = Field(default_factory=list)
    verification_status: ClaimStatus = "UNVERIFIED"
    verification_reason: str = "Review pending."
    verification_method: str = "deterministic"
    conflicting_claim_ids: list[str] = Field(default_factory=list)
    source_count: int = 0
    limitations: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    number: int
    evidence_id: str
    source_url: str
    domain: str
    captured_at: str
    title: str | None = None
    author: str | None = None
    publication_date: str | None = None
    worker_id: str | None = None
    task_id: str | None = None
    quotes: list[str] = Field(default_factory=list)
    supported_claims: int = 0
    conflicting_claims: int = 0


class Conflict(BaseModel):
    conflict_id: str
    subject: str
    property: str
    involved_claim_ids: list[str]
    evidence_ids: list[str]
    source_urls: list[str]
    reported_values: list[str]
    conflict_type: str
    explanation: str
    resolution_status: Literal["UNRESOLVED", "CONTEXT_DIFFERS"]


class VerificationMetrics(BaseModel):
    initial_draft_findings: int = 0
    initial_invalid_citations: int = 0
    published_findings: int = 0
    total_claims: int = 0
    supported_claims: int = 0
    partially_supported_claims: int = 0
    unsupported_claims: int = 0
    contradicted_claims: int = 0
    conflicting_claims: int = 0
    insufficient_evidence_claims: int = 0
    unverified_claims: int = 0
    valid_citation_count: int = 0
    invalid_citation_count: int = 0
    unique_source_count: int = 0
    required_source_count: int = 0
    covered_source_count: int = 0
    unresolved_conflicts: int = 0
    verification_model_calls: int = 0
    verification_duration_ms: float = 0
    claim_support_rate: float | None = None
    citation_validity_rate: float | None = None
    source_coverage: float | None = None


class RequirementCoverage(BaseModel):
    requirement_id: str
    subject: str | None = None
    requested_property: str
    scope: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    supporting_claim_ids: list[str] = Field(default_factory=list)
    conflicting_claim_ids: list[str] = Field(default_factory=list)
    coverage_status: Literal["SATISFIED", "MISSING", "CONFLICTING", "UNVERIFIED", "PARTIALLY_SATISFIED"]
    missing_reason: str | None = None


class RoutingOption(BaseModel):
    plan_id: str
    queues: str
    large_percent: int
    monthly_usd: str
    eligible: bool


class RoutingChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    rationale: str = Field(min_length=10, max_length=600)
    quality_gate: str = Field(min_length=10, max_length=400)


class SupportBrief(BaseModel):
    monthly_budget: int
    spending_cap: str
    options: list[RoutingOption]
    proposal: RoutingChoice | None = None


class InterviewOption(BaseModel):
    plan_id: Literal["compact", "buffered"]
    london_first: str
    bengaluru: str
    london_second: str
    new_york: str
    gap_minutes: int


class InterviewChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    plan_id: Literal["compact", "buffered"]
    rationale: str = Field(min_length=12, max_length=350)
    invitation: str = Field(min_length=12, max_length=300)


class InterviewBrief(BaseModel):
    day: str
    overlap_minutes: int
    options: list[InterviewOption]
    choice: InterviewChoice | None = None
    draft: str | None = None


class Verification(BaseModel):
    interview_brief: InterviewBrief | None = None
    support_brief: SupportBrief | None = None
    requirement_coverage: list[RequirementCoverage] = Field(default_factory=list)
    excluded_claims: list[Claim] = Field(default_factory=list)
    claim_requirements: dict[str, str] = Field(default_factory=dict)
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    verification_summary: str = "No findings assessed."
    verification_metrics: VerificationMetrics = Field(default_factory=VerificationMetrics)
    verification_limitations: list[str] = Field(default_factory=list)


class ExecutionResult(Verification):
    cost_summary: CostSummary = Field(default_factory=CostSummary)
    budget_summary: BudgetSummary = Field(default_factory=BudgetSummary)
    invocations: list[Invocation] = Field(default_factory=list)
    persistence_status: Literal["OFF", "RECORDED", "FAILED"] = "OFF"
    history_available: bool = False
    execution_type: ExecutionType = "SEQUENTIAL"
    parallelism_reason: str = ""
    planned_task_count: int = 0
    completed_task_count: int = 0
    failed_task_count: int = 0
    skipped_task_count: int = 0
    peak_active_workers: int = 0
    worker_results: list[WorkerResult] = Field(default_factory=list)
    collection_duration_ms: float | None = None
    execution_mode: Mode = "auto"
    complexity: Assessment | None = None
    strategy: Strategy | None = None
    model_usage: ModelUsage = Field(default_factory=ModelUsage)
    execution_id: str
    objective: str
    workflow_status: WorkflowStatus
    final_report: str
    termination_reason: str
    completed_requirements: list[str]
    missing_requirements: list[str]
    iteration_count: int
    model_call_count: int
    tool_call_count: int
    retry_count: int
    started_at: str
    finished_at: str
    duration_ms: float
    evidence: list[Evidence]
    execution_steps: list[StepRecord]


class AgentState(TypedDict):
    collection: NotRequired[list[dict]]
    warnings: NotRequired[list[str]]
    execution_id: str
    objective: str
    started_at: str
    current_url: str | None
    observation: str
    next_node: Node
    last_instruction: str
    iteration_count: int
    workflow_status: WorkflowStatus | None
    termination_reason: str
    error_category: str | None
    completed_requirements: list[str]
    missing_requirements: list[str]
    evidence: list[Evidence]
    cited_ids: list[str]
    summary: str
    evaluated_count: int
    actions: list[str]
    stagnant_steps: int
    visited_targets: list[str]
    snapshot: str
    needs_capture: bool


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_initial_state(objective: str) -> AgentState:
    return AgentState(
        execution_id=uuid4().hex, objective=objective.strip(), started_at=utc_now(),
        current_url=None, observation="", next_node="supervisor", last_instruction="",
        iteration_count=0, workflow_status=None, termination_reason="", error_category=None,
        completed_requirements=[], missing_requirements=[], evidence=[], cited_ids=[], summary="",
        evaluated_count=0, actions=[], stagnant_steps=0, visited_targets=[], snapshot="", needs_capture=False,
    )
