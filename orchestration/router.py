"""Shared deterministic routing for previews and actual invocations."""

from copy import copy
from typing import Literal

from pydantic import BaseModel

from .complexity import Assessment, assess_complexity
from .model_registry import ROLES, ModelProfile, Registry, Role

Mode = Literal["auto", "economy", "balanced", "accuracy"]
Strategy = Literal["lightweight", "standard", "enhanced"]
STRATEGIES: tuple[Strategy, ...] = ("lightweight", "standard", "enhanced")


def strategy_for(assessment: Assessment, mode: Mode) -> Strategy:
    if mode == "auto":
        return {"simple": "lightweight", "moderate": "standard", "complex": "enhanced"}[
            assessment.complexity_level.value
        ]
    return {"economy": "lightweight", "balanced": "standard", "accuracy": "enhanced"}[mode]


class Route(BaseModel):
    role: Role
    provider: str
    model: str
    profile_id: str
    strategy: Strategy
    execution_mode: Mode
    routing_reason: str
    fallback_used: bool
    escalation_level: int


class Preview(BaseModel):
    complexity: Assessment
    execution_mode: Mode
    strategy: Strategy
    planned_routes: list[Route]
    requires_browser: bool = True
    warnings: list[str]


class Router:
    def __init__(self, registry: Registry, objective: str, mode: Mode):
        self.registry = registry
        self.mode = mode
        self.complexity = assess_complexity(objective, registry.policy.scoring)
        self.strategy = strategy_for(self.complexity, mode)
        self.escalations = 0
        self.failed: dict[Role, set[str]] = {role: set() for role in ROLES}

    def fork(self) -> "Router":
        """Reuse the assessment while isolating each worker's fallback history."""
        child = copy(self)
        child.failed = {role: set(failed) for role, failed in self.failed.items()}
        return child

    def select(
        self, role: Role, remaining: int, *, fallback: bool = False,
        strategy: Strategy | None = None, stronger_than: ModelProfile | None = None, exclude: str | None = None,
    ) -> ModelProfile | None:
        if remaining <= 0:
            return None
        policy = strategy or self.strategy
        strength = {None: 0, "low": 1, "medium": 2, "high": 3}
        economy = {"low": 3, "medium": 2, "high": 1, None: 0}

        def rank(p: ModelProfile) -> tuple:
            reasoning, speed, cost = strength[p.reasoning], strength[p.speed], economy[p.cost]
            if stronger_than and policy == "standard":
                scores = (-reasoning, cost, speed)
            elif policy == "lightweight":
                scores = (cost, speed, reasoning)
            elif policy == "enhanced" or remaining == 1:
                scores = (reasoning, speed, cost)
            elif role in ("navigator", "extractor"):
                scores = (speed, cost, reasoning)
            else:
                scores = (reasoning, cost, speed)
            return (p.provider != self.registry.primary, *(-v for v in scores), -p.priority, p.profile_id)

        failed = self.failed[role]
        candidates = (
            p for p in self.registry.profiles
            if p.supports(role) and p.profile_id not in failed and p.profile_id != exclude
            and (p.fallback_eligible if fallback or failed else p.provider == self.registry.primary)
            and (not stronger_than or strength[p.reasoning] > strength[stronger_than.reasoning])
        )
        return min(candidates, key=rank, default=None)

    def decision(self, role: Role, profile: ModelProfile, fallback: bool, remaining: int) -> Route:
        if self.strategy == "lightweight":
            reason = "Prefer lower relative cost and faster responses."
        elif self.strategy == "enhanced" or remaining == 1:
            reason = "Prefer stronger reasoning for verification or the last available call."
        elif role in ("navigator", "extractor"):
            reason = "Prefer fast tool-capable models."
        else:
            reason = "Prefer structured decisions with stronger reasoning."
        if fallback and self.strategy == "standard" and self.escalations:
            reason = "Use the next eligible reasoning tier after verification failure."
        if len(self.registry.profiles) == 1:
            reason = "Only configured compatible model."
        return Route(
            role=role, provider=profile.provider, model=profile.model, profile_id=profile.profile_id,
            strategy=self.strategy, execution_mode=self.mode, routing_reason=reason,
            fallback_used=fallback, escalation_level=self.escalations,
        )

    def preview(self) -> Preview:
        routes, warnings = [], []
        remaining = self.registry.policy.max_model_calls
        for role in ROLES:
            profile = self.select(role, remaining)
            if profile:
                routes.append(self.decision(role, profile, False, remaining))
            else:
                warnings.append(f"No compatible primary profile for {role}.")
        if len(self.registry.profiles) == 1:
            warnings.append("Single model configured. No alternative model is available.")
        warnings.append("Conditional plan only. Navigation and extraction can run without model calls.")
        return Preview(complexity=self.complexity, execution_mode=self.mode, strategy=self.strategy,
                       planned_routes=routes, warnings=warnings)
