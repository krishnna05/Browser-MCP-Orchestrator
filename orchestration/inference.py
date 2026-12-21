"""Run-local lazy model sessions and one shared retry/fallback budget."""

from contextlib import AsyncExitStack
from typing import Any, Callable

from .config import WorkflowConfig, model_session
from .cost import BudgetStop
from .state import utc_now
from .model_registry import ModelProfile, Role
from .recovery import Failure, attempt, backoff
from .router import STRATEGIES, Router
from .telemetry import Telemetry, elapsed_ms


def reported_tokens(response: Any) -> dict[str, int | None]:
    metadata = getattr(response, "response_metadata", None) or {}
    # Some adapters zero-fill missing fields in normalized usage.
    usage = metadata.get("token_usage") if "token_usage" in metadata else getattr(response, "usage_metadata", None)
    usage = usage if isinstance(usage, dict) else {}
    counts = {}
    for field, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                         ("total_tokens", "total_tokens")):
        value = usage.get(field, usage.get(alias))
        counts[field] = value if type(value) is int and value >= 0 else None
    normalized = getattr(response, "usage_metadata", None) or {}
    detail = (normalized.get("input_token_details") or usage.get("input_token_details")
              or usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {})
    cached = detail.get("cache_read", detail.get("cached_tokens")) if isinstance(detail, dict) else None
    counts["cached_tokens"] = cached if type(cached) is int and cached >= 0 else None
    return counts


class Inference:
    def __init__(
        self, router: Router, limits: WorkflowConfig, log: Telemetry, stack: AsyncExitStack,
        model: Any = None, profile_factory: Callable[[ModelProfile], Any] | None = None,
    ):
        self.router, self.limits, self.log, self.stack = router, limits, log, stack
        self.borrowed, self.factory = model, profile_factory
        self.clients: dict[str, Any] = {}
        self.ledger = log.root.ledger
        self.ledger.budget.max_model_calls = router.registry.policy.max_model_calls

    def for_worker(self, log: Telemetry) -> "Inference":
        router = self.router.fork()
        return Inference(router, self.limits, log, self.stack, self.borrowed, self.factory)

    @property
    def remaining(self) -> int:
        reserve = 1 if self.log.worker else 0
        return self.router.registry.policy.max_model_calls - self.log.root.model_calls - reserve

    async def client(self, profile: ModelProfile) -> Any:
        if profile.profile_id not in self.clients:
            if self.factory:
                client = self.factory(profile)
            elif self.borrowed is not None:
                if len(self.router.registry.profiles) != 1:
                    raise Failure("configuration", "Multiple profiles require individual model clients.")
                client = self.borrowed
            else:
                settings = self.router.registry.settings_for(profile)
                limit = self.ledger.policy.max_output_tokens_per_call
                session = model_session(settings, output_limit=limit) if limit else model_session(settings)
                client = await self.stack.enter_async_context(session)
            self.clients[profile.profile_id] = client
        return self.clients[profile.profile_id]

    def alternative(self, role: Role, profile: ModelProfile, failure: Failure) -> ModelProfile | None:
        router = self.router
        reasoning = failure.category in {"invalid_evidence", "verification_failed", "malformed_response"}
        next_strategy = router.strategy
        if reasoning and not self.log.worker and router.strategy != "enhanced":
            next_strategy = STRATEGIES[STRATEGIES.index(router.strategy) + 1]
        router.failed[role].add(profile.profile_id)
        alternative = router.select(
            role, self.remaining, fallback=True, strategy=next_strategy,
            stronger_than=profile if reasoning else None,
        )
        if not alternative and failure.category == "malformed_response":
            alternative = router.select(role, self.remaining, fallback=True)
            next_strategy = router.strategy
        if not alternative:
            router.failed[role].discard(profile.profile_id)
            return None
        if next_strategy != router.strategy:
            previous, router.strategy = router.strategy, next_strategy
            router.escalations += 1
            route = router.decision(role, alternative, True, self.remaining)
            self.log.record(
                "strategy_escalated", role, "escalate", "running",
                f"Retry verification with {next_strategy} policy and a stronger profile.",
                details={**route.model_dump(), "previous_strategy": previous,
                         "trigger": failure.category, "remaining_calls": self.remaining,
                         "remaining_ms": max(0, self.limits.deadline * 1000 - elapsed_ms(self.log.root.started))},
            )
        return alternative

    async def invoke(
        self, role: Role, bind: Callable, messages: Callable, validate: Callable,
        *, verification: bool = False,
    ) -> Any:
        router = self.router
        if self.remaining <= 0:
            raise Failure("model_budget", "Model call limit reached.")
        profile = router.select(role, self.remaining)
        if verification and router.registry.policy.independent_review:
            previous_id = next((s["details"]["profile_id"] for s in reversed(self.log.steps)
                                if s["event_type"] == "model" and not s["details"].get("verification")), None)
            alternate = router.select(role, self.remaining, exclude=previous_id)
            if alternate and alternate.provider == router.registry.primary:
                profile = alternate
        if not profile:
            raise Failure("configuration", f"No compatible primary model for {role}.")
        previous, trigger, index = None, None, 0
        limited_profiles = set()
        while True:
            if self.limits.require_complete_usage and any(
                call.cost_status != "KNOWN" for call in self.ledger.calls.values()
            ):
                raise BudgetStop("ACCOUNTING_INCOMPLETE", "Incomplete provider accounting. Further calls blocked.")
            if self.ledger.budget.stop_cause:
                raise BudgetStop(self.ledger.budget.stop_cause, "Further model calls blocked by budget.")
            if self.ledger.budget.mode == "STRICT":
                self.ledger.bound(self.ledger.prices.lookup(profile.provider, profile.model))
            client = await self.client(profile)
            if self.remaining <= 0:
                raise Failure("model_budget", "Model call limit reached.")
            route = router.decision(role, profile, bool(router.failed[role]), self.remaining)
            details = route.model_dump()
            if verification:
                details["verification"] = True
            try:
                try:
                    selected = client
                    if self.factory or self.borrowed is not None:
                        limit = self.ledger.policy.max_output_tokens_per_call
                        if limit and hasattr(client, "with_output_limit"):
                            selected = client.with_output_limit(limit)
                        elif self.ledger.budget.mode == "STRICT":
                            raise BudgetStop("TOKEN_LIMIT", "Injected model cannot enforce the output limit.")
                    bound = bind(selected, profile)
                except (NotImplementedError, AttributeError):
                    raise Failure("incompatible_model", "Model cannot bind the required capability.") from None
                prompt = messages()

                async def call():
                    try:
                        response = await bound.ainvoke(prompt)
                    except NotImplementedError:
                        raise Failure("incompatible_model", "Required model capability unavailable.") from None
                    structured = isinstance(response, dict) and "raw" in response and "parsed" in response
                    raw = response["raw"] if structured else response
                    details.update(reported_tokens(raw))
                    meta = getattr(raw, "response_metadata", None) or {}
                    extra = getattr(raw, "additional_kwargs", None) or {}
                    if meta.get("finish_reason") == "length":
                        details["parse_status"] = "truncated"
                        raise Failure("malformed_response", "Model output reached its token limit.")
                    if extra.get("refusal") or meta.get("finish_reason") == "content_filter":
                        details["parse_status"] = "refused"
                        raise Failure("model_refusal", "Provider declined the request.")
                    details["parse_status"] = "invalid"
                    if structured:
                        if response.get("parsing_error") or response["parsed"] is None:
                            raise Failure("malformed_response", "Invalid structured response.", True)
                        response = response["parsed"]
                        details["parse_status"] = "parsed"
                    value = validate(response)
                    details["parse_status"] = "valid"
                    return value

                protect = None
                if self.ledger.budget.mode == "STRICT" and (self.log.worker or role != "evaluator"):
                    final = router.select("evaluator", 1)
                    if final:
                        protect = (final.provider, final.model)
                key = self.ledger.reserve(profile.provider, profile.model, protect=protect)
                if index:
                    self.log.count("retries")
                    self.log.record("retry", role, "model", "retrying", "Retrying the model decision.")
                if previous:
                    self.log.record(
                        "model_fallback", role, "fallback", "running", f"Switching to {profile.model}.",
                        details={**details, "previous_profile": previous.profile_id, "trigger": trigger},
                    )
                self.log.record("model_selected", role, "select", "running",
                                f"{profile.provider} / {profile.model}. {route.routing_reason}", details=details)
                self.log.record("model_call_started", role, "invoke", "running",
                                f"Requesting {profile.model}.", details=details)
                details.update(invocation_id=key, started_at=utc_now(), retry=bool(index),
                               retry_index=index, parse_status="no_response",
                               fallback_category=trigger if previous else None)
                try:
                    return await attempt(
                        call, kind="model", node=role, action=f"{role} decision", limits=self.limits,
                        log=self.log, provider=profile.provider, allow_retry=False, details=details,
                    )
                finally:
                    await self.log.root.checkpoint(key)
            except Failure as failure:
                trigger = failure.category
                if not failure.recoverable and trigger not in {
                    "invalid_evidence", "verification_failed", "incompatible_model",
                }:
                    raise
                if index >= self.limits.max_retries or getattr(client, "max_retries", 0):
                    raise
                if self.remaining <= 0:
                    raise Failure("model_budget", "Model call limit reached.") from None
                alternative = self.alternative(role, profile, failure)
                if not alternative and not failure.recoverable:
                    raise
                if trigger == "rate_limit":
                    if profile.profile_id in limited_profiles and not alternative:
                        raise
                    limited_profiles.add(profile.profile_id)
                previous = profile if alternative else None
                profile = alternative or profile
                await backoff(self.limits, index, failure, self.log.root.started)
                index += 1
