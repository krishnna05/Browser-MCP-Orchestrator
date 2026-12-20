"""Application-scoped graph and admission control, with request-scoped resources."""

import asyncio
import re
import shutil
import sys
from collections.abc import AsyncIterator, Callable
from importlib.util import find_spec
from typing import Any, get_args

from fastapi import Request

from orchestration.config import BrowserLimits, ConfigurationError, ProviderConfig, WorkflowConfig, load_llm_config
from orchestration.cost import CostPolicy
from orchestration.pricing import Prices, load_prices
from storage.repository import Repository
from orchestration.graph import build_orchestrator_graph
from orchestration.model_registry import Registry, load_registry
from orchestration.planner import plan_execution
from orchestration.router import Mode, Router
from orchestration.state import ClaimStatus, WorkflowStatus
from orchestration.telemetry import redact
from orchestration.tools import BrowserPool, PlaywrightFactory, browser_parameters, requires_review

from .schemas import ErrorDetail, PublicConfig, Readiness, RoutingPreview, RunRequest, Settings, VerificationConfig


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.detail = ErrorDetail(code=code, message=message)


class Runtime:
    def __init__(
        self, settings: Settings, provider_loader: Callable[[], ProviderConfig] = load_llm_config,
        model_factory: Callable[[], Any] | None = None, client_factory: Callable | None = None,
        registry_loader: Callable = load_registry, profile_factory: Callable | None = None,
        isolated_sessions: bool = False,
    ):
        self.settings = settings
        self.cost_policy = CostPolicy(**settings.model_dump(include=set(CostPolicy.model_fields)))
        self.pricing_invalid = False
        try:
            self.prices = load_prices(settings.pricing_configuration_path)
        except ConfigurationError:
            self.prices = Prices()
            self.pricing_invalid = True
        self.history = None
        if settings.persistence_mode != "OFF":
            self.history = Repository(settings.database_path, full=settings.persistence_mode == "FULL",
                                      days=settings.retention_days, limit=settings.max_records)
        self.isolated_sessions = isolated_sessions
        self.pool = BrowserPool(settings.max_global_browser_sessions)
        self.browser_limits = BrowserLimits.model_validate(settings.model_dump(include=set(BrowserLimits.model_fields)))
        self.registry_loader = registry_loader
        self.profile_factory = profile_factory
        self.provider_loader = provider_loader
        self.model_factory = model_factory
        self.client_factory = client_factory
        self.graph = build_orchestrator_graph()
        self.active: set[asyncio.Task] = set()
        self.closing = False

    async def startup(self) -> None:
        self.closing = False
        if self.history:
            try:
                await self.history.open()
            except Exception:
                self.history.db.close()

    async def shutdown(self) -> None:
        self.closing = True
        pending = list(self.active)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if self.history:
            self.history.db.close()

    def check(self) -> tuple[Readiness, ProviderConfig | None, Callable | None, Registry | None]:
        unavailable = []
        try:
            provider = self.provider_loader()
        except ConfigurationError:
            provider = None
        if not provider or not provider.api_key or not provider.api_key.get_secret_value().strip():
            unavailable.append("provider_configuration")
        if provider and self.model_factory is None and not find_spec(f"langchain_{provider.provider}"):
            unavailable.append("provider_package")

        registry = None
        if provider:
            try:
                registry = self.registry_loader(provider)
                if not any(p.provider == registry.primary and p.supports("evaluator") for p in registry.profiles):
                    unavailable.append("routing_configuration")
            except ConfigurationError:
                unavailable.append("routing_configuration")
        factory = self.client_factory
        if factory is None:
            try:
                params = browser_parameters()
                factory = PlaywrightFactory(params)
                if not shutil.which(params.command):
                    unavailable.append("mcp_command")
            except ConfigurationError:
                unavailable.append("browser_configuration")
            if sys.platform == "win32" and not isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
                unavailable.append("subprocess_event_loop")
        if self.closing:
            unavailable.append("shutting_down")
        report = Readiness(
            status="unavailable" if unavailable else "ready",
            configuration_present=not any(item.endswith("_configuration") for item in unavailable),
            unavailable=unavailable,
        )
        return report, provider, factory, registry

    def public_config(self) -> PublicConfig:
        report, provider, _, registry = self.check()
        count = len(registry.profiles) if registry else 0
        model = provider.model if provider else ""
        if (not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", model) or redact(model) != model
                or (provider and provider.api_key and model == provider.api_key.get_secret_value())):
            model = None
        batches = registry.policy.max_verification_batches if registry else 0
        return PublicConfig(
            **self.cost_policy.model_dump(),
            persistence_enabled=self.history is not None, persistence_mode=self.settings.persistence_mode,
            history_available=bool(self.history and self.history.db.ready),
            pricing_available=bool(registry and any(self.prices.lookup(p.provider, p.model)
                                                    for p in registry.profiles)),
            pricing_invalid=self.pricing_invalid, retention_days=self.settings.retention_days,
            max_records=self.settings.max_records,
            verification=VerificationConfig(
                semantic_available=bool(batches and registry.policy.max_model_calls > 1
                                        and report.configuration_present and "provider_package" not in report.unavailable),
                max_batches=batches, claims_per_batch=registry.policy.verification_batch_size if registry else 0,
                supported_statuses=list(get_args(ClaimStatus)),
            ),
            browser_limits=self.browser_limits,
            provider=provider.provider if provider else None, model=model,
            max_iterations=self.settings.max_iterations,
            max_objective_length=self.settings.max_objective_length,
            workflow_timeout=self.settings.workflow_timeout,
            terminal_statuses=list(WorkflowStatus), execution_modes=list(get_args(Mode)),
            configured_profiles=count, single_model=count == 1,
            max_model_calls=registry.policy.max_model_calls if registry else None,
            cross_provider_fallback=bool(registry and registry.policy.allow_cross_provider_fallback),
            configuration_present=report.configuration_present, ready=report.status == "ready",
        )

    def limits(self, payload: RunRequest) -> WorkflowConfig:
        limits = self.settings
        iterations = payload.max_iterations or limits.max_iterations
        timeout = payload.timeout_seconds or limits.workflow_timeout
        if (len(payload.objective) > limits.max_objective_length or
                iterations > limits.max_iterations or timeout > limits.workflow_timeout):
            raise ApiError(422, "VALIDATION_ERROR", "Request exceeds the configured execution limits.")
        return WorkflowConfig(max_iterations=iterations, deadline=timeout, **self.browser_limits.model_dump())

    def isolated(self, factory: Callable | None) -> bool:
        if isinstance(factory, PlaywrightFactory):
            return factory.isolated
        return self.isolated_sessions

    def preview(self, payload: RunRequest) -> RoutingPreview:
        limits = self.limits(payload)
        report, _, factory, registry = self.check()
        if not registry:
            raise ApiError(503, "CONFIGURATION_ERROR", "Routing configuration unavailable.")
        objective = payload.objective.strip()
        safe = redact(objective)
        router = Router(registry, safe, payload.execution_mode)
        preview = RoutingPreview(**router.preview().model_dump())
        if requires_review(objective) or safe != objective:
            preview.planned_routes.clear()
            preview.requires_browser = False
            preview.warnings = ["This objective requires human review before execution."]
        else:
            preview.execution_plan = plan_execution(
                safe, router, limits, payload.parallelism, isolated=self.isolated(factory),
            )
            preview.warnings.extend(preview.execution_plan.warnings)
        if report.unavailable:
            preview.warnings.append("Local execution prerequisites are missing. Check /ready.")
        return preview

    def options(self, payload: RunRequest) -> dict:
        limits = self.limits(payload)
        report, provider, factory, registry = self.check()
        if not report.configuration_present:
            raise ApiError(503, "CONFIGURATION_ERROR", "Required provider, routing or browser configuration is unavailable.")
        if report.unavailable:
            raise ApiError(503, "DEPENDENCY_ERROR", "A required local dependency is unavailable. Check /ready.")
        return {
            "user_objective": payload.objective.strip(),
            "config": limits, "registry": registry, "execution_mode": payload.execution_mode,
            "profile_factory": self.profile_factory,
            "recorder": self.history, "prices": self.prices, "cost_policy": self.cost_policy,
            "compiled_graph": self.graph, "provider_config": provider,
            "client_factory": factory, "browser_pool": self.pool,
            "isolated_sessions": self.isolated(factory), "parallelism": payload.parallelism,
            "model": self.model_factory() if self.model_factory and not self.profile_factory else None,
        }


async def execution(request: Request, payload: RunRequest) -> AsyncIterator[dict]:
    """Hold admission through the response body, including cancellation and cleanup."""
    runtime: Runtime = request.app.state.runtime
    if len(runtime.active) >= runtime.settings.max_concurrent_runs:
        raise ApiError(429, "CAPACITY_EXHAUSTED", "Execution capacity is full. Try again later.")
    task = asyncio.current_task()
    runtime.active.add(task)
    try:
        yield runtime.options(payload)
    finally:
        runtime.active.discard(task)
