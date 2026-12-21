"""Reproducible offline demonstration. All token counts and rates are fictional."""

import asyncio
from contextlib import AsyncExitStack
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from conftest import Model, evaluation, reply
from test_inference import FAST, STRONG, options, raw
from test_parallel import PAIR, Sessions
from test_recovery import ProviderError
from test_routing import registry
from test_semantic import OBJECTIVE, PARAPHRASE, SOURCE, draft, verdict

from orchestration.config import ConfigurationError, WorkflowConfig
from orchestration.cost import BudgetStop, CostPolicy, Ledger, estimate
from orchestration.graph import run_orchestrator_execution
from orchestration.inference import Inference, reported_tokens
from orchestration.model_registry import Registry, RoutingPolicy
from orchestration.pricing import Price, Prices, load_prices
from orchestration.router import Router
from orchestration.state import WorkerResult
from orchestration.telemetry import Telemetry
from storage.repository import Repository

EXAMPLE = Path(__file__).parents[1] / "pricing.example.yaml"
RATE = load_prices(EXAMPLE).prices[0]
STRICT = CostPolicy(monetary_budget_enabled=True, strict_cost_budget=True,
                    max_estimated_cost_usd_per_run="0.028", max_output_tokens_per_call=2000)
TOKENS = dict(prompt_tokens=10000, completion_tokens=2000, total_tokens=12000)


def prices(model="injected", **changes):
    return Prices(prices=[RATE.model_copy(update=dict(model=model, **changes))])


def test_fictional_offline_cost():
    costs = estimate(RATE, 10000, 2000, None)
    assert costs["input_cost_usd"] == D("0.010")
    assert costs["output_cost_usd"] == D("0.004")
    assert costs["estimated_cost_usd"] == D("0.014")
    print("Fictional USD", costs["input_cost_usd"], "+", costs["output_cost_usd"], "=", costs["estimated_cost_usd"])


@pytest.mark.parametrize("bad", [
    {"provider": "other"}, {"currency": "EUR"}, {"input_price_per_million_tokens": -1},
    {"output_price_per_million_tokens": "NaN"}, {"cached_input_price_per_million_tokens": "Infinity"},
    {"model": "../private"}, {"model": "a b"}, {"effective_date": "2025-02-30"},
    {"effective_date": 1}, {"hard_input_token_limit": 0}, {"pricing_source": "sk-private"},
])
def test_invalid_registry(bad):
    with pytest.raises(ValueError):
        Price.model_validate({**RATE.model_dump(), **bad})


def test_registry_isolation_and_exact_yaml(tmp_path):
    path = tmp_path / "sample.yaml"
    assert not load_prices(path).prices
    path.write_text(EXAMPLE.read_text().replace("1.00", "12345678.123456789012345"))
    rate, = load_prices(path).prices
    assert rate.input_price_per_million_tokens == D("12345678.123456789012345")
    other = RATE.model_copy(update={"provider": "openai"})
    catalog = Prices(prices=[rate, other])
    assert catalog.lookup("openai", RATE.model) == other
    assert catalog.lookup("groq", RATE.model) == rate
    assert not prices(enabled=False).lookup("groq", "injected")
    with pytest.raises(ValueError):
        Prices(prices=[rate, rate])
    path.write_text("prices: [invalid")
    with pytest.raises(ConfigurationError):
        load_prices(path)
    with pytest.raises(ValueError):
        CostPolicy(monetary_budget_enabled=True)


def test_cached_usage_partial_and_unknown():
    measured = NS(usage_metadata={"input_tokens": 100},
                  response_metadata={"token_usage": {"prompt_tokens_details": {"cached_tokens": 40}}})
    assert reported_tokens(measured)["cached_tokens"] == 40
    measured.usage_metadata["input_token_details"] = {"cache_read": 20}
    assert reported_tokens(measured)["cached_tokens"] == 20
    cached = RATE.model_copy(update={"cached_input_price_per_million_tokens": D("0.25")})
    assert estimate(cached, 100, 0, 40)["input_cost_usd"] == D("0.000070")
    assert estimate(cached, 100, 0, None)["cost_status"] == "PARTIAL"
    assert estimate(RATE, 100, 0, 40)["known_cost_subtotal_usd"] == D("0.00006")
    assert estimate(RATE, 100, None, 101)["cost_status"] == "UNKNOWN"
    assert estimate(None, 100, 20, 0)["estimated_cost_usd"] is None
    assert estimate(RATE, None, 50, None)["cost_status"] == "PARTIAL"
    assert estimate(RATE, 0, 0, None)["cost_status"] == "KNOWN"


class Limited(Model):
    def with_output_limit(self, limit):
        assert limit == 2000
        return self


@pytest.mark.anyio
@pytest.mark.parametrize("catalog,model,cause", [
    (Prices(), Limited(), "MONETARY_LIMIT"), (prices(output_limit_enforced=False), Limited(), "TOKEN_LIMIT"),
    (prices(), Model(), "TOKEN_LIMIT"),
])
async def test_strict_refuses_unbounded_calls(catalog, model, cause, browser):
    result = await run_orchestrator_execution(OBJECTIVE, model=model, mcp_agent=browser,
                                              cost_policy=STRICT, prices=catalog)
    assert result.workflow_status == "BUDGET_EXCEEDED" and result.evidence
    assert result.budget_summary.stop_cause == cause
    assert result.cost_summary.cost_status == "NOT_APPLICABLE" and not model.prompts


@pytest.mark.anyio
async def test_simultaneous_workers_reserve_once_and_protect_parent():
    root = Telemetry("shared", lambda _: None)
    root.ledger = Ledger("shared", prices("fast"), STRICT)
    entered, release = asyncio.Event(), asyncio.Event()

    class Slow(Limited):
        async def ainvoke(self, messages):
            entered.set()
            await release.wait()
            return NS(usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100})

    async with AsyncExitStack() as stack:
        parent = Inference(Router(registry(FAST), PAIR, "auto"), WorkflowConfig(), root, stack, model=Slow())

        async def invoke(client):
            return await client.invoke("evaluator", lambda model, _: model, list, str)

        def worker(key):
            return parent.for_worker(root.for_worker(WorkerResult(
                worker_id=key, task_id=key, execution_id="shared", target_url="https://a.org")))

        task = asyncio.create_task(invoke(worker("first")))
        await asyncio.wait_for(entered.wait(), 2)
        with pytest.raises(BudgetStop):
            await invoke(worker("second"))
        assert root.ledger.budget.reserved_usd == D("0.014")
        release.set()
        await task
        assert root.ledger.budget.remaining_usd == D("0.0268")
        await invoke(parent)
        assert root.ledger.budget.remaining_usd == D("0.0256")
        assert root.model_calls == 2 and not root.ledger.pending
        assert [c.worker_id for c in root.ledger.calls.values()] == ["first", None]


@pytest.mark.anyio
async def test_parallel_exhaustion_keeps_sources_and_workers(tmp_path):
    sessions = Sessions(2)
    store = Repository(tmp_path / "parallel.db")
    await store.open()
    try:
        result = await run_orchestrator_execution(
            PAIR, client_factory=sessions.open, isolated_sessions=True, model=Limited(), prices=prices(),
            cost_policy=STRICT.model_copy(update={"max_estimated_cost_usd_per_run": D("0.013")}), recorder=store)
        assert result.workflow_status == "BUDGET_EXCEEDED" and result.budget_summary.stop_cause == "MONETARY_LIMIT"
        assert result.peak_active_workers == len(result.evidence) == len(sessions.closed) == 2
        records = (await store.detail(result.execution_id))["worker_results"]
        assert len(records) == 2 and all(w["evidence_count"] == 1 for w in records)
        assert all("target_url" not in w for w in records)
    finally:
        store.db.close()


@pytest.mark.anyio
async def test_fallback_and_failed_attempt_use_distinct_prices(browser):
    fast, backup = Limited(), Limited()
    fast.answers = [ProviderError(429)]
    backup.answers = [raw(evaluation(), **TOKENS)]
    catalog = Prices(prices=[*prices("fast").prices, *prices("strong", input_price_per_million_tokens=D("2")).prices])
    result = await run_orchestrator_execution(
        OBJECTIVE, **options(registry(FAST, STRONG), {"fast": fast, "strong": backup}, browser),
        prices=catalog, cost_policy=STRICT.model_copy(update={"max_estimated_cost_usd_per_run": D("0.04")}))
    failed, fallback = result.invocations
    assert failed.cost_status == "UNKNOWN" and failed.status == "failure"
    assert fallback.retry and fallback.fallback and fallback.fallback_category == "rate_limit"
    assert fallback.estimated_cost_usd == D("0.024")
    assert result.cost_summary.cost_status == "PARTIAL" and result.cost_summary.estimated_cost_usd is None
    assert result.cost_summary.known_cost_subtotal_usd == D("0.024")
    assert result.budget_summary.reserved_usd == D("0.014") and result.budget_summary.remaining_usd == D("0.002")
    assert result.budget_summary.warnings and result.budget_summary.remaining_model_calls == 22


@pytest.mark.anyio
async def test_review_and_retry_are_single_invocations(browser):
    browser.responses[1] = reply(SOURCE)
    model = Limited()
    model.answers = [raw(draft(PARAPHRASE), **TOKENS), ProviderError(429), raw(verdict("SUPPORTED"), **TOKENS)]
    policy = CostPolicy(monetary_budget_enabled=True, max_estimated_cost_usd_per_run="0.012")
    result = await run_orchestrator_execution(OBJECTIVE, model=model, mcp_agent=browser, prices=prices(),
                                              cost_policy=policy, config=WorkflowConfig(backoff=0))
    assert result.workflow_status == "SUCCESS"
    assert result.model_call_count == len({c.invocation_id for c in result.invocations}) == 3
    assert result.verification_metrics.verification_model_calls == 2
    assert result.invocations[-1].invocation_purpose == "verification"
    assert result.invocations[-1].retry and not result.invocations[-1].fallback
    assert result.cost_summary.known_cost_subtotal_usd == D("0.028")
    assert len(result.budget_summary.warnings) == 2 and result.budget_summary.remaining_usd is None
    assert sum(e["event_type"] == "budget_warning" for e in result.execution_steps) == 2


@pytest.mark.anyio
async def test_cancelled_invocation_keeps_reservation(browser):
    entered = asyncio.Event()
    events = []

    class Pending(Limited):
        async def ainvoke(self, messages):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(run_orchestrator_execution(
        OBJECTIVE, model=Pending(), mcp_agent=browser, prices=prices(), cost_policy=STRICT, on_event=events.append))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = events[-1]["result"]
    assert result["invocations"][0]["status"] == "cancelled"
    assert D(result["budget_summary"]["reserved_usd"]) == D("0.014")
    assert result["cost_summary"]["cost_status"] == "UNKNOWN"


@pytest.mark.anyio
async def test_declared_bound_violation_stops_even_with_unused_funds(browser):
    model = Limited()
    model.answers = [raw(evaluation(), prompt_tokens=10001, completion_tokens=1, total_tokens=10002)]
    result = await run_orchestrator_execution(OBJECTIVE, model=model, mcp_agent=browser, prices=prices(),
                                              cost_policy=STRICT)
    assert result.budget_summary.stop_cause == "TOKEN_LIMIT" and result.budget_summary.remaining_usd == 0
    assert result.workflow_status == "BUDGET_EXCEEDED" and result.evidence
    assert result.cost_summary.estimated_cost_usd == D("0.010003")


@pytest.mark.anyio
async def test_strict_budget_blocks_retry_without_billing_an_attempt(browser):
    model = Limited()
    model.answers = [ProviderError(429), evaluation()]
    limit = STRICT.model_copy(update={"max_estimated_cost_usd_per_run": D("0.014")})
    result = await run_orchestrator_execution(OBJECTIVE, model=model, mcp_agent=browser, prices=prices(),
                                              cost_policy=limit, config=WorkflowConfig(backoff=0))
    assert result.budget_summary.stop_cause == "MONETARY_LIMIT" and not result.retry_count
    assert result.model_call_count == len(result.invocations) == len(model.prompts) == 1
    assert result.cost_summary.cost_status == "UNKNOWN"
    assert result.budget_summary.reserved_usd == D("0.014")


@pytest.mark.anyio
async def test_semantic_budget_stop_retains_verified_claims(browser):
    browser.responses[1] = reply(SOURCE)
    model = Limited()
    model.answers = [raw(draft(SOURCE, PARAPHRASE), **TOKENS), verdict("SUPPORTED")]
    limit = STRICT.model_copy(update={"max_estimated_cost_usd_per_run": D("0.014")})
    result = await run_orchestrator_execution(OBJECTIVE, model=model, mcp_agent=browser,
                                              prices=prices(), cost_policy=limit)
    assert result.workflow_status == "BUDGET_EXCEEDED" and result.model_call_count == 1
    assert result.verification_metrics.supported_claims == 1 and len(result.evidence) == 1
    assert result.verification_metrics.verification_model_calls == 0 and len(browser.calls) == 2
    assert sum(e["event_type"] == "monetary_budget_exceeded" for e in result.execution_steps) == 1


@pytest.mark.anyio
async def test_human_review_precedes_monetary_stop(browser):
    result = await run_orchestrator_execution("Submit a form", model=Limited(), mcp_agent=browser,
                                              prices=Prices(), cost_policy=STRICT)
    assert result.workflow_status == "HUMAN_REVIEW_REQUIRED" and not result.budget_summary.stop_cause
    assert not result.invocations and result.cost_summary.estimated_cost_usd == 0



@pytest.mark.anyio
@pytest.mark.parametrize("provider_name,adapter", [("groq", "ChatGroq"), ("openai", "ChatOpenAI")])
async def test_owned_provider_receives_output_cap(monkeypatch, browser, provider, provider_name, adapter):
    import sys

    received = {}

    def constructor(**options):
        received.update(options)
        return Model()

    monkeypatch.setitem(sys.modules, "langchain_" + provider_name, NS(**{adapter: constructor}))
    configuration = provider.model_copy(update={"provider": provider_name})
    catalog = Registry(configuration, RoutingPolicy())
    result = await run_orchestrator_execution(
        OBJECTIVE, registry=catalog, mcp_agent=browser, cost_policy=STRICT,
        prices=prices(configuration.model, provider=provider_name))
    assert result.workflow_status == "SUCCESS", (result.termination_reason, result.budget_summary, result.invocations)
    if provider_name == "groq":
        assert received["model_kwargs"]["max_completion_tokens"] == 2000 and "max_tokens" not in received
    else:
        assert received["max_tokens"] == 2000
    assert received["max_retries"] == 0 and received["http_async_client"].is_closed
    assert result.cost_summary.cost_status == "UNKNOWN" and result.budget_summary.reserved_usd == D("0.014")

