"""Public contracts and local server limits."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orchestration.config import BrowserLimits
from orchestration.cost import CostPolicy
from orchestration.planner import ExecutionPlan
from orchestration.router import Mode, Preview
from orchestration.state import ClaimStatus, Parallelism, WorkflowStatus

PersistenceMode = Literal["OFF", "METADATA", "FULL"]


class Settings(BrowserLimits, CostPolicy):
    persistence_mode: PersistenceMode = "METADATA"
    database_path: Path = Path("data/orchestrator.db")
    pricing_configuration_path: Path = Path("pricing.yaml")
    retention_days: int = Field(30, ge=1, le=365)
    max_records: int = Field(1000, ge=1, le=10000)
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    max_concurrent_runs: int = Field(2, ge=1, le=16)
    max_objective_length: int = Field(4096, ge=1, le=4096)
    workflow_timeout: float = Field(180, ge=1, le=3600)
    max_iterations: int = Field(8, ge=1, le=100)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(**{
            name: os.environ[key] for name in cls.model_fields
            if (key := f"API_{name.upper()}") in os.environ
        })


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    objective: str = Field(min_length=1, max_length=4096, examples=["Extract the title from example.org"])
    parallelism: Parallelism = Field("auto", examples=["auto", "sequential", "parallel"])
    execution_mode: Mode = Field("auto", examples=["auto", "accuracy"])
    max_iterations: int | None = Field(None, ge=1, le=100)
    timeout_seconds: float | None = Field(None, ge=1, le=3600)

    @field_validator("objective")
    @classmethod
    def validate_objective(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("An objective is required.")
        return value


class RoutingPreview(Preview):
    execution_plan: ExecutionPlan | None = None


class Health(BaseModel):
    status: Literal["healthy"] = "healthy"
    service: str = "browser-mcp-orchestrator"
    version: str = "0.2.0"


class Readiness(BaseModel):
    status: Literal["ready", "unavailable"]
    configuration_present: bool
    unavailable: list[str]
    provider_connection: Literal["unverified"] = "unverified"
    browser_connection: Literal["unverified"] = "unverified"


class VerificationConfig(BaseModel):
    deterministic_enabled: bool = True
    semantic_available: bool
    max_batches: int
    claims_per_batch: int
    supported_statuses: list[ClaimStatus]


class PublicConfig(CostPolicy):
    hosted: bool = False
    interview_example: str | None = None
    support_example: str | None = None
    run_key_available: bool = False
    persistence_enabled: bool
    persistence_mode: PersistenceMode
    history_available: bool
    pricing_available: bool
    pricing_invalid: bool
    cost_currency: Literal["USD"] = "USD"
    retention_days: int
    max_records: int
    verification: VerificationConfig
    browser_limits: BrowserLimits
    provider: str | None
    model: str | None
    max_iterations: int
    max_objective_length: int
    workflow_timeout: float
    terminal_statuses: list[WorkflowStatus]
    streaming: bool = True
    execution_modes: list[Mode]
    configured_profiles: int
    single_model: bool
    max_model_calls: int | None
    cross_provider_fallback: bool
    configuration_present: bool
    ready: bool


class ErrorDetail(BaseModel):
    code: str
    message: str
    execution_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
