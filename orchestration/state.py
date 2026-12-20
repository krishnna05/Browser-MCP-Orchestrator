"""Serializable LangGraph state and public execution contracts."""

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints
from typing_extensions import NotRequired, TypedDict

from .complexity import Assessment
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


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement: Requirement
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


class ExecutionResult(BaseModel):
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
