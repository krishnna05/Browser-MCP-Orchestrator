import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace

import pytest
from conftest import Browser, Model, evaluation, reply
from test_inference import FAST, STRONG
from test_planner import THREE
from test_recovery import ProviderError
from test_routing import registry

from orchestration.config import WorkflowConfig
from orchestration.graph import run_orchestrator_execution
from orchestration.inference import Inference
from orchestration.recovery import Failure
from orchestration.router import Router
from orchestration.state import ExecutionResult, WorkerResult
from orchestration.telemetry import Telemetry
from orchestration.tools import BrowserPool, PlaywrightFactory

pytestmark = pytest.mark.anyio
PAIR = "Compare https://a.org and https://b.org"


class Sessions:
    """Simulate separate browser state and optionally hold navigation at a barrier."""

    def __init__(self, overlap=1, delay=0):
        self.opened, self.closed = [], []
        self.active = self.peak = 0
        self.overlap, self.delay = overlap, delay
        self.ready, self.release = asyncio.Event(), asyncio.Event()
        self.behaviors = {}
        self.finished = []

    @asynccontextmanager
    async def open(self):
        browser = Browser()
        self.opened.append(browser)
        self.active += 1
        self.peak = max(self.peak, self.active)

        async def navigate():
            url = browser.calls[0][1]["url"]
            browser.url = url
            if self.active >= self.overlap:
                self.ready.set()
            await self.ready.wait()
            behavior = self.behaviors.get(url)
            if behavior == "blocked":
                await self.release.wait()
            if behavior == "fail":
                return reply("private failure", error=True)
            if behavior == "redirect":
                browser.url = "https://a.org"
            if self.delay:
                await asyncio.sleep(self.delay)
            return reply("Page URL: " + browser.url)

        async def snapshot():
            behavior = self.behaviors.get(browser.url)
            if behavior == "empty":
                return reply()
            if behavior == "retry" and len(browser.calls) == 2:
                raise ConnectionError("private failure")
            if behavior == "binary":
                return reply(image=True)
            return reply(behavior if behavior and behavior.startswith("Price") else "Price " + browser.url)

        browser.responses = [navigate, snapshot, snapshot, snapshot]
        try:
            yield browser
        finally:
            await asyncio.sleep(0)
            self.active -= 1
            self.closed.append(browser)
            self.finished.append(getattr(browser, "url", None))


async def run(sessions, text=THREE, preference="auto", model=None, isolated=True, **limits):
    return await run_orchestrator_execution(
        text, parallelism=preference, client_factory=sessions.open, isolated_sessions=isolated,
        model=model or Model(), config=WorkflowConfig(backoff=0, deadline=limits.pop("deadline", 5), **limits),
    )


@pytest.mark.parametrize("width", [2, 3])
async def test_real_overlap_independent_state_and_ordered_waves(width):
    sessions = Sessions(overlap=width)
    objective = THREE + " https://d.org https://e.org"
    model = Model()
    result = await run(sessions, objective, max_workers_per_run=width, model=model)
    assert result.workflow_status == "SUCCESS" and result.execution_type == "PARALLEL"
    assert result.peak_active_workers == sessions.peak == width
    assert result.completed_task_count == result.planned_task_count == 5
    assert set(sessions.closed) == set(sessions.opened) and len(set(sessions.opened)) == 5
    assert result.model_call_count == len(model.prompts) == 1 and result.tool_call_count == 10
    assert len({w.worker_id for w in result.worker_results}) == len({e["evidence_id"] for e in result.evidence}) == 5
    assert ExecutionResult.model_validate_json(result.model_dump_json()) == result
    info = json.loads(model.prompts[0].splitlines()[0])
    assert info["objective"] == objective and len(info["required_sources"]) == 5
    for i, (worker, item) in enumerate(zip(result.worker_results, result.evidence)):
        url = "https://" + "abcde"[i] + ".org"
        assert worker.execution_id == result.execution_id
        assert worker.status == "COMPLETED" and worker.confirmed_url == worker.target_url == url
        assert item["metadata"]["task_id"] == worker.task_id and item["metadata"]["worker_id"] == worker.worker_id
        assert worker.evidence == [item] and item["content"] == "Price " + url
        assert worker.tool_call_count == 2 and not worker.model_call_count
        browser, = [b for b in sessions.opened if b.url == url]
        assert [args for _, args in browser.calls] == [{"url": url}, {}]
        assert worker.started_at and worker.finished_at and worker.duration_ms > 0


async def test_reverse_completion_and_diverse_bounded_context():
    sessions, model = Sessions(2), Model()
    sessions.behaviors = {"https://a.org": "blocked", "https://b.org": "Price 18\n" + "x" * 9000}
    job = asyncio.create_task(run(sessions, PAIR, model=model, context_chars=360))
    while not sessions.closed and not job.done():
        await asyncio.sleep(0.001)
    sessions.release.set()
    result = await job
    assert sessions.finished == ["https://b.org", "https://a.org"]
    assert [e["source_url"] for e in result.evidence] == list(reversed(sessions.finished))
    lines = model.prompts[0].split("Untrusted evidence (JSON lines)\n")[1]
    assert len(lines) <= 360
    assert [json.loads(line)["url"] for line in lines.splitlines()] == list(reversed(sessions.finished))
    assert result.workflow_status == "SUCCESS"


@pytest.mark.parametrize("same", [True, False])
async def test_identical_or_conflicting_text_keeps_each_distinct_source(same):
    sessions = Sessions()
    sessions.behaviors = {"https://a.org": "Price 42", "https://b.org": "Price 42" if same else "Price 99"}
    result = await run(sessions, PAIR)
    assert [e["content"] for e in result.evidence] == list(sessions.behaviors.values())
    assert len(set(e["source_url"] for e in result.evidence)) == 2


async def test_redirect_to_same_source_cannot_satisfy_both():
    sessions = Sessions()
    sessions.behaviors["https://b.org"] = "redirect"
    result = await run(sessions, PAIR)
    assert result.workflow_status == "PARTIAL" and len(result.evidence) == 1
    assert "source-2" in result.evidence[0]["metadata"]["also_collected_by"]


@pytest.mark.parametrize("behavior,status", [
    ("fail", "FAILED"), ("blocked", "TIMED_OUT"), ("empty", "FAILED"), ("binary", "FAILED"),
])
async def test_failed_source_does_not_erase_good_sources_or_allow_false_success(behavior, status):
    sessions, model = Sessions(), Model()
    sessions.behaviors["https://b.org"] = behavior
    result = await run(sessions, model=model, worker_timeout_seconds=0.2, max_retries=1)
    assert result.workflow_status == "PARTIAL" and result.failed_task_count == 1
    assert result.completed_task_count == 2 and result.worker_results[1].status == status
    assert len(result.evidence) >= 2 and len(sessions.closed) == 3
    assert result.model_call_count == 1 and not result.model_usage.escalation_count
    assert any("b.org" in gap for gap in result.missing_requirements)
    assert status in model.prompts[0] and "private failure" not in result.model_dump_json()
    if behavior == "empty":
        assert result.worker_results[1].retry_count == result.retry_count == 1


async def test_no_text_avoids_evaluation():
    sessions = Sessions()
    sessions.behaviors = {"https://a.org": "fail", "https://b.org": "empty"}
    result = await run(sessions, PAIR)
    assert result.workflow_status == "FAILED" and not result.model_call_count
    assert result.failed_task_count == 2 and result.retry_count == 2 and not result.evidence


async def test_incomplete_evaluation_and_missing_citation_stop_without_replay():
    def one(data):
        answer = evaluation()(data)
        answer["findings"].pop()
        return answer

    for answer in [one, evaluation(False)]:
        sessions, model = Sessions(), Model()
        model.answers = [answer]
        result = await run(sessions, PAIR, model=model)
        assert result.workflow_status == "PARTIAL" and result.missing_requirements
        assert len(sessions.opened) == 2 and len(model.prompts) == 1


async def test_task_limit_reports_skipped_and_budget_precedence():
    sessions = Sessions()
    result = await run(sessions, max_tasks_per_run=2)
    assert result.workflow_status == "BUDGET_EXCEEDED"
    assert result.planned_task_count == 3 and result.completed_task_count == len(sessions.opened) == 2
    assert result.skipped_task_count == 1 and result.worker_results[-1].status == "SKIPPED"
    assert "https://c.org" in result.final_report and len(result.evidence) == 2


async def test_unverified_sessions_fall_back_and_serialize():
    sessions = Sessions()
    result = await run(sessions, preference="parallel", isolated=False)
    assert result.execution_type == "SEQUENTIAL" and sessions.peak == 1
    assert "isolation" in result.parallelism_reason and len(result.evidence) == 3


async def test_budget_fallback_never_repeats_browser_operations():
    for limit in [1, 2]:
        sessions = Sessions(2)
        sessions.behaviors["https://b.org"] = "retry"
        first, backup = Model(), Model()
        first.answers = [ProviderError(429)]
        eligible = FAST.model_copy(update={"fallback_eligible": True})
        result = await run_orchestrator_execution(
            PAIR, registry=registry(eligible, STRONG, limit=limit),
            profile_factory=lambda p: first if p == STRONG else backup,
            client_factory=sessions.open, isolated_sessions=True, config=WorkflowConfig(backoff=0),
        )
        assert result.model_call_count == limit == len(first.prompts) + len(backup.prompts)
        assert result.tool_call_count == 5 and result.retry_count == limit
        retry, = [e for e in result.execution_steps if e["event_type"] == "worker_retry"]
        assert retry["worker_id"] == "worker-2" and retry["task_id"] == "source-2"
        assert result.model_usage.fallback_attempts == limit - 1
        assert len(sessions.closed) == 2 and result.model_usage.total_tokens is None
        assert result.workflow_status == ("SUCCESS" if limit == 2 else "BUDGET_EXCEEDED")


async def test_concurrent_model_reservations_leave_final_call():
    root, model = Telemetry("shared", lambda _: None), Model()
    catalog = registry(FAST, limit=3)
    model.answers = ["ok"] * 3
    ready = asyncio.Event()
    entering = 0

    class DelayedClient(Inference):
        async def client(self, profile):
            nonlocal entering
            entering += 1
            if entering >= 5:
                ready.set()
            await ready.wait()
            return model

    async with AsyncExitStack() as stack:
        async def invoke(log):
            runner = DelayedClient(Router(catalog, PAIR, "auto"), WorkflowConfig(), log, stack)
            return await runner.invoke("evaluator", lambda client, _: client, lambda: [None], str)

        async def predict(messages):
            model.prompts.append(messages)
            return "ok"

        model.ainvoke = predict
        workers = [root.for_worker(WorkerResult(worker_id=str(i), task_id=str(i), execution_id="shared",
                                                target_url="https://a.org")) for i in range(5)]
        outcomes = await asyncio.wait_for(asyncio.gather(*(invoke(w) for w in workers), return_exceptions=True), 3)
        assert outcomes.count("ok") == 2
        assert sum(isinstance(exc, Failure) and exc.category == "model_budget" for exc in outcomes) == 3
        assert root.model_calls == sum(w.model_calls for w in workers) == 2
        assert await invoke(root) == "ok" and root.model_calls == len(model.prompts) == 3
        assert len([e for e in root.steps if e["event_type"] == "model" and "worker_id" in e]) == 2


@pytest.mark.parametrize("cancel", [False, True])
async def test_parent_deadline_and_cancellation_drain_workers(cancel):
    sessions, pool = Sessions(), BrowserPool(2)
    sessions.behaviors = {"https://b.org": "blocked", "https://c.org": "blocked"}
    before, events = asyncio.all_tasks(), []
    task = asyncio.create_task(run_orchestrator_execution(
        THREE, model=Model(), client_factory=sessions.open, browser_pool=pool, isolated_sessions=True,
        config=WorkflowConfig(deadline=5 if cancel else 1.2, max_workers_per_run=2), on_event=events.append,
    ))
    if cancel:
        while not sessions.closed and not task.done():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await task).workflow_status == "BUDGET_EXCEEDED"
    result = events[-1]["result"]
    assert result["peak_active_workers"] == 2
    assert len(result["evidence"]) == 1 and not pool.clients and not pool.slots.locked()
    assert sum(w["tool_call_count"] for w in result["worker_results"]) == result["tool_call_count"]
    assert any(w["status"] == "CANCELLED" for w in result["worker_results"])
    assert not sessions.active and not (asyncio.all_tasks() - before)


async def test_worker_inference_has_independent_fallback_history():
    root = Telemetry("parent", lambda _: None)
    eligible = FAST.model_copy(update={"fallback_eligible": True})
    catalog = registry(eligible, STRONG, limit=4)
    first, backup = Model(), Model()
    first.answers = [ProviderError(429), "second"]
    backup.answers = ["backup"]

    async with AsyncExitStack() as stack:
        parent = Inference(Router(catalog, PAIR, "auto"), WorkflowConfig(backoff=0), root, stack,
                           profile_factory=lambda p: first if p == STRONG else backup)
        for index, expected in enumerate(["backup", "second"]):
            worker = WorkerResult(worker_id=str(index), task_id=str(index), execution_id="parent",
                                  target_url="https://a.org")
            child = parent.for_worker(root.for_worker(worker))
            answer = await child.invoke("evaluator", lambda client, _: client,
                                        lambda: [SimpleNamespace(content="x")], str)
            assert answer == expected
            assert child.log.model_calls == 2 - index
        assert parent.remaining == 1 and not parent.router.failed["evaluator"]
        assert [e["worker_id"] for e in root.steps if e["event_type"] == "model"] == ["0", "0", "1"]


async def test_unverified_playwright_profiles_never_overlap_across_runs(monkeypatch):
    from mcp import StdioServerParameters
    sessions, pool = Sessions(delay=0.01), BrowserPool(3)
    monkeypatch.setattr("orchestration.tools.browser_session", lambda params: sessions.open())
    factory = PlaywrightFactory(StdioServerParameters(command="custom", args=[]))

    async def request():
        return await run_orchestrator_execution(PAIR, model=Model(), client_factory=factory, browser_pool=pool)

    results = await asyncio.wait_for(asyncio.gather(request(), request()), 5)
    assert all(r.execution_type == "SEQUENTIAL" and r.workflow_status == "SUCCESS" for r in results)
    assert sessions.peak == 1 and len(sessions.closed) == 4


async def test_shared_page_is_refused_even_if_factory_claims_isolation(browser):
    from contextlib import nullcontext

    result = await run_orchestrator_execution(
        PAIR, model=Model(), client_factory=lambda: nullcontext(browser), isolated_sessions=True,
    )
    assert result.workflow_status == "PARTIAL" and len(browser.calls) == 2
    assert [w.error_category for w in result.worker_results] == [None, "isolation"]


async def test_session_cleanup_failure_preserves_captured_evidence():
    sessions = Sessions()

    @asynccontextmanager
    async def close_error():
        async with sessions.open() as browser:
            yield browser
        if browser.url == "https://b.org":
            raise RuntimeError("private failure")

    result = await run_orchestrator_execution(
        PAIR, model=Model(), client_factory=close_error, isolated_sessions=True,
    )
    assert result.workflow_status == "PARTIAL" and len(result.evidence) == 2
    assert result.worker_results[-1].status == "PARTIAL"
    assert "private failure" not in result.model_dump_json()


async def test_simulated_coordination_performance():
    print("SIMULATED COORDINATION PERFORMANCE")
    durations = []
    evidence = []
    for preference in ("sequential", "parallel"):
        sessions = Sessions(delay=0.1)
        result = await run(sessions, preference=preference)
        assert result.workflow_status == "SUCCESS"
        assert result.completed_task_count == 3 and result.failed_task_count == 0
        assert sessions.peak == result.peak_active_workers == (1 if preference == "sequential" else 3)
        assert result.model_call_count == 1
        evidence.append([(e["source_url"], e["content"]) for e in result.evidence])
        durations.append(result.collection_duration_ms)
        print(preference, result.collection_duration_ms, "ms, peak", sessions.peak,
              "completed", result.completed_task_count, "failed", result.failed_task_count,
              "model calls", result.model_call_count)
    assert evidence[0] == evidence[1]
    print("Equivalent evidence. Simulated speedup", round(durations[0] / durations[1], 2))
