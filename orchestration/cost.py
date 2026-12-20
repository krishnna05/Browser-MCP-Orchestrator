"""Per-execution USD estimates and single-event-loop reservations."""

from decimal import Decimal, localcontext
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pricing import Money, Price, Prices

CostStatus = Literal["KNOWN", "PARTIAL", "UNKNOWN", "NOT_APPLICABLE"]
ZERO = Decimal(0)


class CostPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    monetary_budget_enabled: bool = False
    max_estimated_cost_usd_per_run: Money | None = None
    strict_cost_budget: bool = False
    max_output_tokens_per_call: int | None = Field(None, ge=1, le=1_000_000)

    @model_validator(mode="after")
    def check_limit(self):
        if self.monetary_budget_enabled and self.max_estimated_cost_usd_per_run is None:
            raise ValueError("A monetary budget requires a USD limit")
        return self


class CostSummary(BaseModel):
    cost_status: CostStatus = "NOT_APPLICABLE"
    estimated_cost_usd: Decimal | None = ZERO
    known_cost_subtotal_usd: Decimal | None = ZERO


class Invocation(CostSummary):
    invocation_id: str
    execution_id: str
    worker_id: str | None
    provider: str
    model: str
    agent_role: str
    invocation_purpose: str
    status: str
    started_at: str
    duration_ms: float
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    total_tokens: int | None
    input_cost_usd: Decimal | None
    output_cost_usd: Decimal | None
    pricing_snapshot: Price | None
    retry: bool
    fallback: bool
    fallback_category: str | None
    escalation_level: int


class BudgetSummary(BaseModel):
    mode: Literal["OFF", "ADVISORY", "STRICT"] = "OFF"
    limit_usd: Decimal | None = None
    remaining_usd: Decimal | None = None
    reserved_usd: Decimal = ZERO
    max_model_calls: int = 24
    remaining_model_calls: int = 24
    stop_cause: str | None = None
    warnings: list[str] = Field(default_factory=list)


class BudgetStop(Exception):
    def __init__(self, cause: str, message: str):
        super().__init__(message)
        self.cause = cause


def add(values) -> Decimal | None:
    known = [v for v in values if v is not None]
    with localcontext() as ctx:
        ctx.prec = 64
        return sum(known, ZERO) if known else None


def summarize_cost(calls: list[Invocation]) -> CostSummary:
    if not calls:
        return CostSummary()
    subtotal = add(c.known_cost_subtotal_usd for c in calls)
    complete = all(c.cost_status == "KNOWN" for c in calls)
    return CostSummary(
        known_cost_subtotal_usd=subtotal, estimated_cost_usd=subtotal if complete else None,
        cost_status="KNOWN" if complete else "UNKNOWN" if subtotal is None else "PARTIAL",
    )


def estimate(price: Price | None, inputs: int | None, outputs: int | None, cached: int | None) -> dict:
    input_cost = output_cost = uncached = None
    with localcontext() as ctx:
        ctx.prec = 64
        if price:
            if outputs is not None:
                output_cost = outputs * price.output_price_per_million_tokens / 1_000_000
            rate = price.cached_input_price_per_million_tokens
            if inputs is not None and (cached is None or 0 <= cached <= inputs):
                if cached is None and rate is None:
                    cached = 0
                if cached is not None:
                    standard = (inputs - cached) * price.input_price_per_million_tokens / 1_000_000
                    if not cached or rate is not None:
                        input_cost = standard + cached * (rate or ZERO) / 1_000_000
                    elif inputs > cached:
                        uncached = standard
        subtotal = add([input_cost, uncached, output_cost])
        complete = input_cost is not None and output_cost is not None
        return dict(input_cost_usd=input_cost, output_cost_usd=output_cost,
                    known_cost_subtotal_usd=subtotal, estimated_cost_usd=subtotal if complete else None,
                    cost_status="KNOWN" if complete else "UNKNOWN" if subtotal is None else "PARTIAL")


class Ledger:
    def __init__(self, execution_id: str, prices: Prices, policy: CostPolicy):
        self.execution_id, self.prices, self.policy = execution_id, prices, policy
        self.calls: dict[str, Invocation] = {}
        self.pending: dict[str, tuple[Price | None, Decimal]] = {}
        self.budget = BudgetSummary()
        if policy.monetary_budget_enabled:
            self.budget.mode = "STRICT" if policy.strict_cost_budget else "ADVISORY"
            self.budget.limit_usd = self.budget.remaining_usd = policy.max_estimated_cost_usd_per_run

    def bound(self, price: Price | None) -> Decimal:
        if price is None:
            raise BudgetStop("MONETARY_LIMIT", "Strict budget requires configured model pricing.")
        output = self.policy.max_output_tokens_per_call
        if not price.hard_input_token_limit or not price.output_limit_enforced or not output:
            raise BudgetStop("TOKEN_LIMIT", "Strict budget requires enforced input and output bounds.")
        with localcontext() as ctx:
            ctx.prec = 64
            highest = max(price.input_price_per_million_tokens, price.cached_input_price_per_million_tokens or ZERO)
            return (price.hard_input_token_limit * highest + output * price.output_price_per_million_tokens) / 1_000_000

    def reserve(self, provider: str, model: str, *, protect: tuple[str, str] | None = None) -> str:
        """No await between checking capacity and charging the reservation."""
        price = self.prices.lookup(provider, model)
        amount = ZERO
        if self.budget.stop_cause:
            raise BudgetStop(self.budget.stop_cause, "Further model calls blocked by budget.")
        if self.budget.mode == "STRICT":
            amount = self.bound(price)
            final = self.bound(self.prices.lookup(*protect)) if protect else ZERO
            with localcontext() as ctx:
                ctx.prec = 64
                if amount + final > self.budget.remaining_usd:
                    raise BudgetStop("MONETARY_LIMIT", "Insufficient remaining estimated USD budget.")
                self.budget.remaining_usd -= amount
                self.budget.reserved_usd += amount
        key = uuid4().hex
        self.pending[key] = (price, amount)
        return key

    def warn(self, message: str) -> None:
        if message not in self.budget.warnings:
            self.budget.warnings.append(message)

    def settle(self, key: str, **data) -> Invocation:
        if key in self.calls:
            return self.calls[key]
        price, reserved = self.pending.pop(key)
        costs = estimate(price, data["input_tokens"], data["output_tokens"], data["cached_tokens"])
        call = Invocation(invocation_id=key, execution_id=self.execution_id, pricing_snapshot=price,
                          **data, **costs)
        self.calls[key] = call
        budget = self.budget
        with localcontext() as ctx:
            ctx.prec = 64
            if budget.mode == "STRICT":
                if call.estimated_cost_usd is None:
                    self.warn("Usage incomplete. The full reservation remains held.")
                else:
                    budget.reserved_usd -= reserved
                    budget.remaining_usd += reserved - call.estimated_cost_usd
                if ((call.input_tokens or 0) > price.hard_input_token_limit
                        or (call.output_tokens or 0) > self.policy.max_output_tokens_per_call
                        or (call.total_tokens or 0) > price.hard_input_token_limit + self.policy.max_output_tokens_per_call
                        or (call.known_cost_subtotal_usd or ZERO) > reserved):
                    budget.stop_cause = "TOKEN_LIMIT"
                    self.warn("Reported usage exceeded a declared bound. Further calls are blocked.")
                if budget.stop_cause:
                    budget.remaining_usd = ZERO
            elif budget.mode == "ADVISORY":
                if call.estimated_cost_usd is None:
                    budget.remaining_usd = None
                    self.warn("Advisory estimate incomplete. Usage or pricing is unavailable.")
                elif budget.remaining_usd is not None:
                    budget.remaining_usd -= call.estimated_cost_usd
                if (self.summary().known_cost_subtotal_usd or ZERO) >= budget.limit_usd:
                    self.warn("Advisory estimated cost limit reached.")
        return call

    def summary(self) -> CostSummary:
        return summarize_cost(list(self.calls.values()))
