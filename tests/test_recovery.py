import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from conftest import evaluation, reply

from orchestration.config import WorkflowConfig
from orchestration.graph import run_orchestrator_execution, stream_orchestrator_execution

pytestmark = pytest.mark.anyio


class ProviderError(Exception):
    def __init__(self, code):
        self.status_code = code
        super().__init__("do-not-echo")


async def blocked():
    await asyncio.Event().wait()


async def test_exponential_backoff(monkeypatch):
    from orchestration.recovery import Failure, attempt
    from orchestration.telemetry import Telemetry

    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    async def failing():
        failure = ProviderError(429)
        failure.response = type("Response", (), {"headers": {"Retry-After": "2"}})()
        raise failure

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    log = Telemetry("test", lambda event: None)
    with pytest.raises(Failure, match="rate limited"):
        await attempt(failing, kind="model", node="evaluator", action="assess",
                      limits=WorkflowConfig(max_retries=4, backoff=2), log=log)
    assert delays == [2, 4, 8, 8] and log.retries == 4 and log.model_calls == 5


async def test_tool_timeout_and_bounded_retries(execute, browser):
    browser.responses = [blocked] * 3
    result, error = await execute(tool_timeout=0.02)
    assert result["workflow_status"] == "FAILED" and error == "tool_timeout"
    assert result["retry_count"] == 2 and result["tool_call_count"] == 3
    assert len([e for e in result["execution_steps"] if e["event_type"] == "retry"]) == 2


async def test_recoverable_navigation_failure(execute, browser, model):
    browser.responses.insert(0, reply("unconfirmed"))
    result, error = await execute()
    assert result["workflow_status"] == "SUCCESS" and error is None
    assert result["retry_count"] == 1 and result["tool_call_count"] == 3
    assert "missing_observation" in model.prompts[0]


async def test_empty_then_valid_snapshot(execute, browser):
    browser.responses.insert(1, reply())
    result, error = await execute()
    assert error is None and result["retry_count"] == 1
    assert len(result["evidence"]) == 1


@pytest.mark.parametrize("failure", [ProviderError(429), asyncio.TimeoutError(), ConnectionError(),
                                     ProviderError(503), {"invalid": True}])
async def test_recoverable_model_failures(execute, model, failure):
    model.answers = [failure, evaluation()]
    result, error = await execute()
    assert result["workflow_status"] == "SUCCESS" and error is None
    assert result["retry_count"] == 1 and result["model_call_count"] == 2
    assert "do-not-echo" not in json.dumps(result)


async def test_sdk_retries_are_not_stacked(execute, model):
    model.max_retries = 2
    model.answers = [ProviderError(429)]
    result, error = await execute()
    assert error == "rate_limit" and result["retry_count"] == 0


async def test_no_retry_on_authentication_failure(execute, model):
    model.answers = [ProviderError(401)]
    result, error = await execute()
    assert error == "configuration" and result["retry_count"] == 0


async def test_real_model_timeout(execute, model):
    async def timeout(messages):
        model.prompts.append(messages)
        await blocked()
    model.ainvoke = timeout
    result, error = await execute(model_timeout=0.01, max_retries=1)
    assert error == "model_timeout" and result["workflow_status"] == "PARTIAL"
    assert result["model_call_count"] == 2


@pytest.fixture
def session(browser):
    entered, closed = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def manager():
        try:
            entered.set()
            yield browser
        finally:
            closed.set()
    return manager, entered, closed


async def test_deadline_includes_discovery(session, browser, graph, model):
    manager, _, closed = session
    browser.list_tools = blocked
    result = await run_orchestrator_execution(
        "Check example.org", client_factory=manager, model=model, compiled_graph=graph,
        config=WorkflowConfig(deadline=0.05),
    )
    assert result.workflow_status == "BUDGET_EXCEEDED" and closed.is_set()
    assert result.tool_call_count == 0 and result.retry_count == 0


async def test_cancellation_propagates_and_closes_session(session, browser, model, graph):
    manager, entered, closed = session
    browser.responses = [blocked]
    events = []
    task = asyncio.create_task(run_orchestrator_execution(
        "Check example.org", on_event=events.append, client_factory=manager, model=model, compiled_graph=graph,
    ))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    assert [e["error_category"] for e in events if e["event_type"] == "terminal"] == ["cancelled"]


async def test_closing_stream_stops_inflight_work(session, model, browser, graph):
    manager, entered, closed = session
    browser.responses = [blocked]
    events = stream_orchestrator_execution(
        graph, user_objective="Check example.org", client_factory=manager, model=model,
    )
    assert (await anext(events))["event_type"] == "start"
    await asyncio.wait_for(entered.wait(), 2)
    await events.aclose()
    assert closed.is_set()


async def test_unexpected_graph_error_closes_and_redacts(session, model):
    manager, _, closed = session

    class Broken:
        async def astream(self, state, **kwargs):
            yield state
            raise RuntimeError("do-not-echo")

    events = [e async for e in stream_orchestrator_execution(
        Broken(), user_objective="Read example.org", model=model, client_factory=manager,
    )]
    assert closed.is_set() and events[-1]["status"] == "FAILED"
    assert events[-1]["error_category"] == "unexpected"
    assert sum(e["event_type"] == "terminal" for e in events) == 1
    assert "do-not-echo" not in json.dumps(events)
