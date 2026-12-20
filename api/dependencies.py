"""Application-scoped graph and admission control, with request-scoped resources."""

import asyncio
import re
import shutil
import sys
from collections.abc import AsyncIterator, Callable
from functools import partial
from importlib.util import find_spec
from typing import Any, get_args

from fastapi import Request

from orchestration.config import ConfigurationError, ProviderConfig, WorkflowConfig, load_llm_config
from orchestration.graph import build_orchestrator_graph
from orchestration.model_registry import Registry, load_registry
from orchestration.router import Mode, Preview, Router
from orchestration.state import WorkflowStatus
from orchestration.telemetry import redact
from orchestration.tools import browser_parameters, browser_session, requires_review

from .schemas import ErrorDetail, PublicConfig, Readiness, RunRequest, Settings


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.detail = ErrorDetail(code=code, message=message)


class Runtime:
    def __init__(
        self, settings: Settings, provider_loader: Callable[[], ProviderConfig] = load_llm_config,
        model_factory: Callable[[], Any] | None = None, client_factory: Callable | None = None,
        registry_loader: Callable = load_registry, profile_factory: Callable | None = None,
    ):
        self.settings = settings
        self.registry_loader = registry_loader
        self.profile_factory = profile_factory
        self.provider_loader = provider_loader
        self.model_factory = model_factory
        self.client_factory = client_factory
        self.graph = build_orchestrator_graph()
        self.active: set[asyncio.Task] = set()
        self.closing = False

    async def shutdown(self) -> None:
        self.closing = True
        pending = list(self.active)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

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
                factory = partial(browser_session, params)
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
        return PublicConfig(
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
        return WorkflowConfig(max_iterations=iterations, deadline=timeout)

    def preview(self, payload: RunRequest) -> Preview:
        self.limits(payload)
        report, _, _, registry = self.check()
        if not registry:
            raise ApiError(503, "CONFIGURATION_ERROR", "Routing configuration unavailable.")
        objective = payload.objective.strip()
        safe = redact(objective)
        preview = Router(registry, safe, payload.execution_mode).preview()
        if requires_review(objective) or safe != objective:
            preview.planned_routes.clear()
            preview.requires_browser = False
            preview.warnings = ["This objective requires human review before execution."]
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
            "compiled_graph": self.graph, "provider_config": provider,
            "client_factory": factory,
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
