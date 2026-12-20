import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from conftest import Model, evaluation, reply
from test_recovery import ProviderError
from test_routing import profile, registry

from orchestration.config import WorkflowConfig
from orchestration.graph import run_orchestrator_execution, stream_orchestrator_execution

pytestmark = pytest.mark.anyio

FAST = profile("fast", reasoning="low", cost="low", speed="high")
STRONG = profile("strong", reasoning="high", cost="high", fallback_eligible=True)


def options(catalog, clients, browser, **limits):
    return dict(
        registry=catalog, mcp_agent=browser, profile_factory=lambda profile: clients[profile.profile_id],
        config=WorkflowConfig(backoff=0, **limits),
    )


def events(result, kind):
    return [step for step in result.execution_steps if step["event_type"] == kind]


def raw(answer, **usage):
    def respond(data):
        return {"raw": NS(response_metadata={"token_usage": usage}), "parsed": answer(data)}
    return respond


@pytest.mark.parametrize("mode,tool_count", [("auto", 1), ("economy", 1), ("balanced", 2), ("accuracy", 2)])
async def test_strategy_changes_snapshot_use_without_skipping_verification(browser, model, mode, tool_count):
    browser.responses[0] = reply("Page URL: https://example.org\n### Snapshot\nBlue tea costs 12 dollars")
    result = await run_orchestrator_execution(
        "Find the price at example.org", execution_mode=mode, mcp_agent=browser, model=model,
    )
    assert result.workflow_status == "SUCCESS" and result.tool_call_count == tool_count
    assert model.bindings == ["EvaluatorDecision"]
    assert result.execution_mode == mode and result.evidence[0]["source_url"] == "https://example.org"
    assert result.model_usage.successful_calls == 1
    assert result.model_usage.total_tokens is None and result.model_usage.input_tokens is None


async def test_enhanced_visits_each_source_and_tracks_coverage(browser):
    strong = Model()
    browser.responses.extend([reply("Page URL: https://other.org"), reply("Shipping is free")])
    result = await run_orchestrator_execution(
        "Compare price and shipping at example.org and other.org, verify the claims",
        **options(registry(FAST, STRONG), {"strong": strong}, browser),
    )
    assert result.workflow_status == "SUCCESS" and result.strategy == "enhanced"
    assert len(result.evidence) == 2 and set(result.completed_requirements) == {"Price", "Shipping"}
    assert result.model_call_count == 1 and result.tool_call_count == 4
    selected, = events(result, "model_selected")
    assert selected["details"]["profile_id"] == "strong" and selected["details"]["routing_reason"]
    assert "Blue tea" in strong.prompts[0] and "Shipping" in strong.prompts[0]


async def test_accuracy_rejects_underreported_records(browser, model):
    result = await run_orchestrator_execution(
        "Extract three quotes at example.org", mcp_agent=browser, model=model, execution_mode="accuracy",
    )
    assert result.workflow_status == "PARTIAL" and "3 requested records" in result.missing_requirements[0]


async def test_accuracy_rejects_uncovered_field(browser, model):
    result = await run_orchestrator_execution(
        "Read price and shipping from example.org", mcp_agent=browser, model=model,
        execution_mode="accuracy",
    )
    assert result.workflow_status == "PARTIAL" and result.missing_requirements == ["shipping"]
    assert result.model_usage.escalation_count == 0


@pytest.mark.parametrize("error", [asyncio.TimeoutError(), ProviderError(429), ProviderError(503),
                                   NotImplementedError(), {"bad": "output"}])
async def test_recoverable_fallback_preserves_snapshot_and_usage(browser, error):
    first, backup = Model(), Model()
    first.answers = [error]
    backup.answers = [raw(evaluation(), prompt_tokens=20, completion_tokens=7, total_tokens=27)]
    result = await run_orchestrator_execution(
        "Read example.org", **options(registry(FAST, STRONG), {"fast": first, "strong": backup}, browser),
    )
    assert result.workflow_status == "SUCCESS" and result.retry_count == 1
    assert len(browser.calls) == 2 and len(result.evidence) == 1
    assert result.model_call_count == 2 and result.model_usage.fallback_attempts == 1
    assert result.model_usage.successful_calls == result.model_usage.failed_calls == 1
    assert result.model_usage.total_tokens is None
    assert events(result, "model")[-1]["details"]["total_tokens"] == 27
    assert result.evidence[0]["evidence_id"] in first.prompts[0] and first.prompts == backup.prompts
    assert "dummy-primary" not in result.model_dump_json()


@pytest.mark.parametrize("enabled,status,expected", [
    (False, 429, "PARTIAL"), (True, 429, "SUCCESS"), (True, 401, "PARTIAL"), (True, 403, "PARTIAL"),
])
async def test_cross_provider_policy(browser, enabled, status, expected):
    backup = STRONG.model_copy(update={"provider": "openai"})
    first, other = Model(), Model()
    first.answers = [ProviderError(status)] * 3
    result = await run_orchestrator_execution(
        "Read example.org",
        **options(registry(FAST, backup, cross=enabled), {"fast": first, "strong": other}, browser),
    )
    assert result.workflow_status == expected and bool(other.prompts) == (expected == "SUCCESS")
    assert result.model_usage.fallback_attempts == len(other.prompts)
    if status != 429:
        assert result.model_call_count == 1


async def test_no_fallback_cycle(browser):
    first, second = Model(), Model()
    first.answers = second.answers = [ProviderError(429)] * 4
    result = await run_orchestrator_execution(
        "Read example.org",
        **options(registry(FAST, STRONG), {"fast": first, "strong": second}, browser, max_retries=3),
    )
    assert result.workflow_status == "PARTIAL" and result.model_call_count == 4
    assert [s["details"]["profile_id"] for s in events(result, "model")] == ["fast", "strong", "strong", "strong"]
    assert result.model_usage.fallback_attempts == 1


async def test_strict_budget_even_when_retries_remain(browser):
    first = Model()
    first.answers = [ProviderError(429)]
    result = await run_orchestrator_execution(
        "Read example.org", **options(registry(FAST, STRONG, limit=1), {"fast": first}, browser),
    )
    assert result.workflow_status == "BUDGET_EXCEEDED" and result.model_call_count == 1
    assert result.evidence and result.retry_count == 0 and not events(result, "model_fallback")


async def test_bad_quotes_escalate_at_most_twice_and_keep_evidence(browser):
    medium = profile("medium", reasoning="medium", priority=1, fallback_eligible=True)
    catalog = registry(FAST, medium, STRONG)
    clients = {name: Model() for name in ("fast", "medium", "strong")}

    def incorrect(data):
        answer = evaluation()(data)
        answer["findings"][0]["quote"] = "invented evidence"
        return answer

    for client in clients.values():
        client.answers = [incorrect]
    result = await run_orchestrator_execution(
        "Find the price at example.org", **options(catalog, clients, browser, max_retries=5),
    )
    assert result.workflow_status == "PARTIAL" and result.evidence and result.tool_call_count == 2
    assert result.model_usage.escalation_count == 2 and result.strategy == "enhanced"
    transitions = [s["details"] for s in events(result, "strategy_escalated")]
    assert [(t["previous_strategy"], t["strategy"]) for t in transitions] == [
        ("lightweight", "standard"), ("standard", "enhanced"),
    ]
    assert all(t["trigger"] == "invalid_evidence" and t["remaining_calls"] > 0 for t in transitions)
    assert result.model_call_count == 3


async def test_untiered_backup_can_handle_structured_parse_errors(browser):
    first, second = Model(), Model()
    first.answers = [{"bad": "shape"}]
    catalog = registry(profile("one", priority=1), profile("two", fallback_eligible=True))
    result = await run_orchestrator_execution(
        "Read example.org", **options(catalog, {"one": first, "two": second}, browser),
    )
    assert result.workflow_status == "SUCCESS" and result.model_usage.fallback_attempts == 1
    assert result.model_usage.escalation_count == 0


async def test_usage_from_raw_and_no_double_count_on_retries(browser):
    model = Model()
    model.answers = [
        {"raw": NS(usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}),
         "parsed": None, "parsing_error": ValueError("private")},
        raw(evaluation(), prompt_tokens=9, completion_tokens=2, total_tokens=11),
    ]
    frames = [event async for event in stream_orchestrator_execution(
        user_objective="Read example.org", **options(registry(FAST), {"fast": model}, browser),
    )]
    assert len([e for e in frames if e["event_type"] == "terminal"]) == 1
    usage = frames[-1]["result"]["model_usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (12, 3, 15)
    assert usage["failed_calls"] == usage["successful_calls"] == 1
    assert usage["duration_ms"] == round(sum(s["duration_ms"] for s in frames if s["event_type"] == "model"), 3)
    assert "private" not in json.dumps(frames)


@pytest.mark.parametrize("failure", ["navigation", "empty", "missing", "missing_sources"])
async def test_missing_information_never_triggers_reasoning_escalation(browser, failure):
    first, other = Model(), Model()
    objective = "Read example.org"
    if failure == "navigation":
        browser.responses = [reply("not found", error=True)]
    elif failure == "empty":
        browser.responses[1:] = [reply()] * 3
    elif failure == "missing":
        first.answers = [evaluation(False)]
    else:
        objective = "Compare and verify prices across three sources starting at example.org"
    result = await run_orchestrator_execution(
        objective, **options(registry(FAST, STRONG), {"fast": first, "strong": other}, browser, max_iterations=2),
    )
    assert result.workflow_status != "SUCCESS"
    assert result.model_usage.escalation_count == result.model_usage.fallback_attempts == 0


async def test_owned_model_sessions_are_lazy_scoped_and_closed(browser, monkeypatch):
    import orchestration.inference as inference

    actions = []
    first, other = Model(), Model()
    first.answers = [ProviderError(429)]
    clients = {"fast": first, "strong": other}
    backup = STRONG.model_copy(update={"provider": "openai"})

    @asynccontextmanager
    async def session(settings):
        key = "dummy-primary" if settings.provider == "groq" else "dummy-secondary"
        assert settings.api_key.get_secret_value() == key
        actions.append(("open", settings.provider))
        try:
            yield clients[settings.model]
        finally:
            actions.append(("close", settings.provider))

    monkeypatch.setattr(inference, "model_session", session)
    result = await run_orchestrator_execution(
        "Read example.org", registry=registry(FAST, backup, cross=True), mcp_agent=browser,
        config=WorkflowConfig(backoff=0),
    )
    assert result.workflow_status == "SUCCESS"
    assert actions == [("open", "groq"), ("open", "openai"), ("close", "openai"), ("close", "groq")]
    assert not any(key in result.model_dump_json() for key in ["dummy-primary", "dummy-secondary"])


async def test_runtime_incompatibility_before_invocation_is_not_billed_as_a_call(browser):
    backup = Model()
    result = await run_orchestrator_execution(
        "Read example.org", **options(registry(FAST, STRONG), {"fast": object(), "strong": backup}, browser),
    )
    assert result.workflow_status == "SUCCESS" and result.model_call_count == 1
    assert len(events(result, "model_call_started")) == result.model_usage.successful_calls == 1
    assert events(result, "model_fallback")[0]["details"]["trigger"] == "incompatible_model"


async def test_budget_stops_further_planning(browser):
    client = Model()
    client.answers = [evaluation(False)]
    result = await run_orchestrator_execution(
        "Find shipping at example.org", **options(registry(FAST, limit=1), {"fast": client}, browser),
    )
    assert result.workflow_status == "BUDGET_EXCEEDED" and result.missing_requirements == ["Shipping"]
    assert len(client.prompts) == 1 and len(browser.calls) == 2


async def test_role_specific_inference_after_fallback(browser):
    first, second = Model(), Model()
    first.answers = [ProviderError(429), {"next_node": "evaluator", "instruction": "Assess price"}]
    second.answers = [evaluation(False)]
    evaluator = STRONG.model_copy(update={"roles": frozenset({"evaluator"})})
    result = await run_orchestrator_execution(
        "Find price at example.org", **options(registry(FAST, evaluator), {"fast": first, "strong": second}, browser),
    )
    assert [e["details"]["role"] for e in events(result, "model")] == ["evaluator", "evaluator", "supervisor"]
    assert result.workflow_status == "PARTIAL" and result.model_usage.fallback_attempts == 1


async def test_cancellation_during_fallback_releases_browser(browser):
    started, closed = asyncio.Event(), asyncio.Event()
    first, second = Model(), Model()
    first.answers = [ProviderError(429)]

    async def blocked(messages):
        started.set()
        await asyncio.Event().wait()

    @asynccontextmanager
    async def owned():
        try:
            yield browser
        finally:
            closed.set()

    second.ainvoke = blocked
    opts = options(registry(FAST, STRONG), {"fast": first, "strong": second}, None)
    output = []
    task = asyncio.create_task(run_orchestrator_execution(
        "Read example.org", **opts, client_factory=owned, on_event=output.append,
    ))
    await asyncio.wait_for(started.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set() and output[-1]["error_category"] == "cancelled"
    assert output[-1]["result"]["model_usage"]["failed_calls"] == 2
