"""Exercise provider serialization, budget and scoring using an in-memory HTTP transport."""

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from decimal import Decimal

import httpx
import pytest

from api.schemas import Settings
from benchmarks import adapters, cli, runner
from benchmarks.adapters import Blocked
from benchmarks.dataset import Dataset
from benchmarks.reporting import command
from benchmarks.runner import Options, plan, run
from orchestration.config import ProviderConfig
from orchestration.pricing import Prices

IDS = ["simple-11", "structured-02", "comparison-01"]
MODEL = "openai/gpt-oss-120b"
CAP = Decimal("0.27697152")
USAGE = dict(prompt_tokens=500, completion_tokens=100, total_tokens=600,
             prompt_tokens_details={"cached_tokens": 100})


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("GROQ_BASE_URL", "GROQ_API_BASE", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING",
                 "LANGSMITH_TRACING_V2", "LLM_PROVIDER", "LLM_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Settings, "from_env", lambda: Settings(database_path=tmp_path/"operations.db"))
    return Options(mode="live_model", profile="fixed_sequential", model_profile="default", groq_snapshot=True,
                   split="development", limit=3, task_id=IDS, max_calls=6, repetitions=1, max_seconds=120,
                   timeout=45, max_usd=CAP, output_dir=tmp_path/"reports")


def test_explicit_ids_are_ordered_unique_and_split_safe(pilot):
    data = Dataset()
    options = replace(pilot, dry_run=True)
    assert [t.task_id for t, _, _ in plan(data, options)] == IDS
    reserved = next(t.task_id for t in data.tasks if "holdout" in t.tags)
    for change in [dict(task_id=[reserved]), dict(task_id=IDS[:1]*2), dict(limit=2), dict(task_id=[]),
                   dict(task_id=["unknown"]), dict(model_profile=None), dict(max_usd=None)]:
        with pytest.raises(Blocked):
            plan(data, replace(options, **change))
    with pytest.raises(Blocked, match="authorization"):
        plan(data, pilot)


def test_snapshot_cli_preview_no_io(pilot, monkeypatch, capsys):
    def blocked(*a, **kw):
        pytest.fail("Unexpected browser, model or history access")

    for name in ("installed_mcp", "execute", "TrialRecorder", "site"):
        monkeypatch.setattr(runner, name, blocked)
    original = runner.load_llm_config

    def public_only(**kwargs):
        assert kwargs["resolve_credentials"] is False
        return original(**kwargs)

    monkeypatch.setattr(runner, "load_llm_config", public_only)
    args = ["run", "--mode", pilot.mode, "--profile", pilot.profile, "--split", "development", "--limit", "3",
            "--max-seconds", "120", "--timeout", "45", "--repetitions", "1", "--max-calls", "6", "--dry-run",
            "--model-profile", "default", "--groq-snapshot", "--max-usd", str(CAP)]
    for key in IDS:
        args.extend(["--task-id", key])
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["task_ids"] == IDS and result["model"] == MODEL and result["max_calls"] == 6
    assert result["strict"] and result["output_token_limit"] == 4096
    assert Decimal(result["max_reservation_usd"])*6 == CAP
    assert not pilot.output_dir.exists()


@pytest.mark.anyio
async def test_snapshot_fails_closed(pilot, monkeypatch):
    preview = replace(pilot, dry_run=True)
    for change in (dict(model_profile="another"), dict(max_usd=Decimal("0.001"))):
        with pytest.raises(Blocked):
            await run(replace(preview, **change))
    for name in ("GROQ_BASE_URL", "GROQ_API_BASE"):
        monkeypatch.setenv(name, "https://invalid.test")
        with pytest.raises(Blocked, match="endpoint"):
            await run(preview)
        monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(Blocked, match="does not match"):
        await run(preview)
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.setattr(runner, "load_prices", lambda _: Prices())
    with pytest.raises(Blocked, match="pricing"):
        await run(preview)


@pytest.fixture
def transport(pilot, monkeypatch):
    requests, closed, answers = [], [], []

    async def intercept(client, request, **kwargs):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.host == "api.groq.com" and body["model"] == MODEL
        answer = answers.pop(0)
        if callable(answer):
            answer = await answer(body)
        if isinstance(answer, int):
            return httpx.Response(answer, request=request, json={"error": {"message": "private error"}})
        raw, usage, finish = answer
        message = dict(role="assistant", content=None, tool_calls=[dict(
            type="function", id="stub", function=dict(name="EvaluatorDecision", arguments=raw))])
        return httpx.Response(200, request=request, json=dict(
            id="mock", created=1, object="chat.completion", model=MODEL, usage=usage,
            choices=[dict(index=0, message=message, finish_reason=finish)]))

    @asynccontextmanager
    async def fake_browser(pages, fault, origin):
        assert origin == "fixture"
        browser = adapters.Browser(pages, fault)
        try:
            yield browser
        finally:
            closed.append(browser.attempts)

    monkeypatch.setattr(httpx.AsyncClient, "send", intercept)
    monkeypatch.setattr(runner, "load_llm_config", lambda **kw: ProviderConfig(
        provider="groq", model=MODEL, api_key="dummy-isolated"))
    monkeypatch.setattr(runner, "installed_mcp", lambda: None)
    monkeypatch.setattr(runner, "site", lambda _: nullcontext("fixture"))
    monkeypatch.setattr(runner, "session", fake_browser)
    monkeypatch.setattr(runner, "SimulatedModel", lambda: pytest.fail("Simulated model fallback"))
    return replace(pilot, authorize_live=True), requests, closed, answers


def records(opts):
    folder, = opts.output_dir.iterdir()
    raw = (folder/"task_results.jsonl").read_text()
    assert "dummy-isolated" not in raw and "private error" not in raw and "private draft" not in raw
    assert not (opts.output_dir.parent/"operations.db").exists()
    return [json.loads(line) for line in raw.splitlines()]


async def quote_first_fact(body):
    prompt = body["messages"][-1]["content"]
    source = json.loads(prompt.partition("Untrusted evidence (JSON lines)\n")[2].splitlines()[0])
    line = next(s for s in source["text"].splitlines() if " is " in s)
    answer = dict(is_complete=True, findings=[dict(requirement="author", quote=line, claim_text=line,
                                                   evidence_id=source["id"])],
                  missing_requirements=[], summary_markdown="private draft")
    return json.dumps(answer), USAGE, "tool_calls"


@pytest.mark.anyio
async def test_real_binding_and_accounting_over_mock_http(transport):
    opts, requests, closed, answers = transport
    answers.extend([("{", USAGE, "tool_calls"), quote_first_fact])
    item = await run(replace(opts, task_id=IDS[:1]))
    row, = records(opts)
    assert len(requests) == row["model_calls"] == len(row["invocations"]) == 2
    assert len(closed) == 1 and all(attempt == 1 for attempt in closed[0].values())
    for request in requests:
        assert request["max_completion_tokens"] == 4096 and "max_tokens" not in request
        assert request["tool_choice"]["function"]["name"] == "EvaluatorDecision"
        assert not any(k in json.dumps(request) for k in IDS + ["task_id", "expected_facts", "expected_records"])
    assert row["experiment_id"] == item["experiment_id"] and row["collection_ms"] > 0
    assert row["total_tokens"] == 1200 and row["input_tokens"] == 1000 and row["output_tokens"] == 200
    assert Decimal(row["cost"]) == Decimal(".00044") and Decimal(row["reserved"]) == 0
    first, second = row["invocations"]
    assert first["parse_status"] == "invalid" and second["parse_status"] == "valid"
    assert first["invocation_id"] != second["invocation_id"] and second["retry_index"] == 1
    assert second["cached_tokens"] == 100 and second["execution_id"] == row["execution_id"]
    assert row["verification"]["valid_citation_count"] == 1


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 404, 429])
async def test_unpriced_provider_failure_stops_live_campaign(transport, status):
    opts, requests, closed, answers = transport
    answers.append(status)
    result = await run(opts)
    assert result["attempted"] == len(requests) == len(closed) == 1
    row, = records(opts)
    assert row["cost"] is None and row["total_tokens"] is None and Decimal(row["reserved"])*6 == CAP
    assert ("configuration" if status != 429 else "rate_limit") in row["diagnostics"]
    assert row["status"] != "SUCCESS"


@pytest.mark.anyio
async def test_omitted_usage_is_not_synthetic_zero(transport):
    opts, requests, _, answers = transport
    answers.append(("{}", {"prompt_tokens": 10}, "tool_calls"))
    await run(opts)
    row, = records(opts)
    assert len(requests) == 1 and row["input_tokens"] == 10 and row["output_tokens"] is None
    assert row["total_tokens"] is None and row["cost"] is None and Decimal(row["reserved"])*6 == CAP


@pytest.mark.anyio
async def test_campaign_retry_ceiling_without_replay(transport):
    opts, requests, closed, answers = transport
    answers.extend([("{}", USAGE, "tool_calls"), ('{"extra":true}', USAGE, "tool_calls")]*3)
    result = await run(opts)
    assert result["attempted"] == len(closed) == 2
    trials = records(opts)
    assert sum(r["model_calls"] for r in trials) == len(requests) == 6
    assert sum(r["retries"] for r in trials) == 4
    assert all(r["status"] != "SUCCESS" for r in trials)
    manifest = json.loads((opts.output_dir/result["experiment_id"]/"manifest.json").read_text())
    preview = command(manifest)
    assert preview.count("--task-id") == 3 and "--groq-snapshot" in preview and "--dry-run" in preview
    assert "--authorize-live" not in preview


@pytest.mark.anyio
async def test_cancelled_live_attempt_preserves_cost_uncertainty(transport):
    opts, requests, closed, answers = transport
    entered = asyncio.Event()

    async def stall(body):
        entered.set()
        await asyncio.Event().wait()

    answers.append(stall)
    task = asyncio.create_task(run(opts))
    try:
        await asyncio.wait_for(entered.wait(), 12)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    row, = records(opts)
    assert row["status"] == "CANCELLED" and len(requests) == len(closed) == row["model_calls"] == 1
    assert row["invocations"][0]["status"] == "cancelled" and row["cost"] is None



@pytest.mark.anyio
@pytest.mark.parametrize("finish,parse_status", [("length", "truncated"), ("content_filter", "refused")])
async def test_truncation_or_refusal_never_earns_success(transport, finish, parse_status):
    opts, requests, _, answers = transport
    answers.append(("{}", USAGE, finish))
    await run(replace(opts, task_id=IDS[:1]))
    row, = records(opts)
    assert row["status"] != "SUCCESS" and len(requests) == 1
    assert row["invocations"][0]["parse_status"] == parse_status and row["total_tokens"] == 600


@pytest.mark.anyio
async def test_tighter_server_cap_and_campaign_accounting(transport, monkeypatch):
    opts, requests, _, answers = transport
    monkeypatch.setattr(Settings, "from_env", lambda: Settings(
        max_output_tokens_per_call=1024, monetary_budget_enabled=True, max_estimated_cost_usd_per_run="0.045",
        workflow_timeout=15))
    preview = await run(replace(opts, dry_run=True, max_usd=Decimal("0.044")))
    assert preview["workflow_seconds"] == 15 and preview["workflow_usd"] == "0.044"
    answers.append(("{}", USAGE, "tool_calls"))
    await run(replace(opts, max_usd=Decimal("0.044")))
    row, = records(opts)
    assert len(requests) == 1 and requests[0]["max_completion_tokens"] == 1024
    assert row["stop_cause"] == "MONETARY_LIMIT"


@pytest.mark.anyio
async def test_failed_session_blocks_provider_and_further_tasks(transport, monkeypatch):
    opts, requests, _, _ = transport

    @asynccontextmanager
    async def failed(*args):
        raise Blocked("No browser")
        yield

    monkeypatch.setattr(runner, "session", failed)
    await run(replace(opts, task_id=IDS[::-1]))
    row, = records(opts)
    assert not requests and row["status"] == "FAILED" and "isolation" in row["diagnostics"]


@pytest.mark.anyio
async def test_campaign_timeout_before_admission(transport):
    opts, requests, closed, _ = transport
    result = await run(replace(opts, max_seconds=0.000001))
    assert result["attempted"] == 0 and result["planned"] == 3
    assert not requests and not closed
