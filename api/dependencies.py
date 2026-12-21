"""Application-scoped graph and admission control, with request-scoped resources."""

import asyncio
import os
import re
import shutil
import sys
from collections.abc import AsyncIterator, Callable
from importlib.util import find_spec
from typing import Any, get_args

from fastapi import Request
from pydantic import SecretStr

from orchestration.config import BrowserLimits, ConfigurationError, ProviderConfig, WorkflowConfig, load_llm_config
from orchestration.cost import CostPolicy
from orchestration.pricing import Prices, load_prices
from storage.repository import Repository
from orchestration.graph import build_orchestrator_graph
from orchestration.model_registry import Registry, load_registry
from orchestration.planner import plan_execution
from orchestration.router import Mode, Router
from orchestration.interview import OBJECTIVE as INTERVIEW
from orchestration.support import OBJECTIVE, pilot_budget
from orchestration.records import package_targets
from orchestration.state import ClaimStatus, WorkflowStatus
from orchestration.telemetry import redact
from orchestration.tools import BrowserPool, PlaywrightFactory, browser_parameters, requires_review

from .schemas import ErrorDetail, PublicConfig, Readiness, RoutingPreview, RunRequest, Settings, VerificationConfig


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.detail = ErrorDetail(code=code, message=message)


RunKey = tuple[str, SecretStr]


def local_request(request: Request) -> bool:
    hosts = {"localhost", "127.0.0.1", "::1"}
    origin = request.headers.get("origin")
    return bool(request.client and request.client.host in {"127.0.0.1", "::1"}
                and request.url.hostname in hosts
                and (origin is None or origin == str(request.base_url).rstrip("/")))


def standard_endpoint(provider: str) -> bool:
    # A personal key must never follow a locally configured provider proxy.
    names = ("GROQ_BASE_URL", "GROQ_API_BASE") if provider == "groq" else ("OPENAI_BASE_URL", "OPENAI_API_BASE")
    return not any(os.getenv(name) for name in names)


def run_key(request: Request) -> RunKey | None:
    auth = request.headers.getlist("authorization")
    providers = request.headers.getlist("x-run-provider")
    if not auth and not providers:
        return None
    hosted = (getattr(request.app.state.runtime, "hosted", False)
              and request.headers.get("origin") == "https://" + request.headers.get("host", "")
              and request.headers.get("sec-fetch-site") == "same-origin")
    if not hosted and not local_request(request):
        raise ApiError(403, "LOCAL_ONLY", "Personal keys require a local, same-origin workspace.")
    match = re.fullmatch(r"Bearer ([!-~]{1,512})", auth[0]) if len(auth) == 1 else None
    if not match or len(providers) != 1 or providers[0] not in ("groq", "openai"):
        raise ApiError(422, "INVALID_RUN_KEY", "Check the provider and re-enter your key.")
    key = match[1]
    if key.startswith("sk-" if providers[0] == "groq" else "gsk_"):
        raise ApiError(422, "INVALID_RUN_KEY", "The key appears to belong to another provider.")
    return providers[0], SecretStr(key)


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

    def check(self, override: RunKey | None = None) -> tuple[Readiness, ProviderConfig | None, Callable | None, Registry | None]:
        unavailable = []
        try:
            provider = self.provider_loader()
        except ConfigurationError:
            provider = None
        if override:
            name, secret = override
            if not provider or provider.provider != name or not standard_endpoint(name):
                raise ApiError(422, "INVALID_RUN_KEY", "Check the local provider settings and refresh.")
            provider = provider.model_copy(update={"api_key": secret})
        if not provider or not provider.api_key or not provider.api_key.get_secret_value().strip():
            unavailable.append("provider_configuration")
        if provider and self.model_factory is None and not find_spec(f"langchain_{provider.provider}"):
            unavailable.append("provider_package")

        registry = None
        if provider:
            try:
                if override:
                    options = {"primary_only": True} if self.registry_loader is load_registry else {}
                    registry = self.registry_loader(provider, **options)
                    policy = registry.policy.model_copy(update={"allow_cross_provider_fallback": False})
                    registry = Registry(provider, policy)
                else:
                    registry = self.registry_loader(provider)
                    if "provider_configuration" in unavailable:
                        # Preview may plan against the configured model. options() still checks readiness.
                        registry = Registry(provider, registry.policy, borrowed=True)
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

    def public_config(self, *, local: bool = False) -> PublicConfig:
        report, provider, _, registry = self.check()
        count = len(registry.profiles) if registry else 0
        model = provider.model if provider else ""
        if (not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", model) or redact(model) != model
                or (provider and provider.api_key and model == provider.api_key.get_secret_value())):
            model = None
        batches = registry.policy.max_verification_batches if registry else 0
        return PublicConfig(
            interview_example=INTERVIEW if provider and provider.provider == 'groq' else None,
            support_example=OBJECTIVE if provider and provider.provider == "groq" else None,
            **self.cost_policy.model_dump(),
            run_key_available=bool(local and provider and standard_endpoint(provider.provider)
                                   and not set(report.unavailable).difference({"provider_configuration"})),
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
        packages = package_targets(objective)
        if (pilot_budget(objective) or objective == INTERVIEW) and preview.execution_plan:
            preview.planned_routes = [route for route in preview.planned_routes if route.role == "evaluator"]
            preview.warnings = [*preview.execution_plan.warnings,
                                "Check three city clocks and compare schedules. At most one Groq call for the invitation."
                                if objective == INTERVIEW else
                                "Check three pricing pages locally. At most one Groq call for the pilot."]
        if packages and preview.execution_plan:
            preview.planned_routes.clear()
            preview.execution_plan.estimated_model_call_demand = 0
            preview.warnings = [*preview.execution_plan.warnings, "Read package details directly from PyPI without a model call."]
        if report.unavailable == ["provider_configuration"] and not packages:
            preview.warnings.append("Preview only. Supply a provider key to execute.")
        elif set(report.unavailable) - {"provider_configuration"}:
            preview.warnings.append("Local execution prerequisites are missing. Check /ready.")
        return preview

    def options(self, payload: RunRequest, override: RunKey | None = None) -> dict:
        limits = self.limits(payload)
        report, provider, factory, registry = self.check(override)
        if payload.objective.strip() == INTERVIEW and (not provider or provider.provider != "groq"):
            raise ApiError(503, "CONFIGURATION_ERROR", "Configure Groq to run the interview planner.")
        if pilot_budget(payload.objective) and (not provider or provider.provider != "groq"):
            raise ApiError(503, "CONFIGURATION_ERROR", "Configure Groq to run the support pilot.")
        packages = package_targets(payload.objective)
        local_only = bool(packages and registry and report.unavailable == ["provider_configuration"])
        if not report.configuration_present and not local_only:
            raise ApiError(503, "CONFIGURATION_ERROR", "Required provider, routing or browser configuration is unavailable.")
        if report.unavailable and not local_only:
            raise ApiError(503, "DEPENDENCY_ERROR", "A required local dependency is unavailable. Check /ready.")
        return {
            "user_objective": payload.objective.strip(),
            "config": limits, "registry": registry, "execution_mode": payload.execution_mode,
            "profile_factory": self.profile_factory,
            "recorder": self.history, "prices": self.prices, "cost_policy": self.cost_policy,
            "compiled_graph": self.graph, "provider_config": provider,
            "client_factory": factory, "browser_pool": self.pool,
            "isolated_sessions": self.isolated(factory), "parallelism": payload.parallelism,
            "model": self.model_factory() if self.model_factory and not self.profile_factory and not packages else None,
        }


async def execution(request: Request, payload: RunRequest) -> AsyncIterator[dict]:
    """Hold admission through the response body, including cancellation and cleanup."""
    runtime: Runtime = request.app.state.runtime
    if len(runtime.active) >= runtime.settings.max_concurrent_runs:
        raise ApiError(429, "CAPACITY_EXHAUSTED", "Execution capacity is full. Try again later.")
    task = asyncio.current_task()
    runtime.active.add(task)
    try:
        yield runtime.options(payload, run_key(request))
    finally:
        runtime.active.discard(task)
