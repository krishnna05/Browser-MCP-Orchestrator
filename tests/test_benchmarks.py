import asyncio
import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace as NS

import httpx
import pytest

from api import benchmarks as api
from benchmarks import adapters, cli, runner
from benchmarks.adapters import Blocked, Browser, SimulatedModel, reply
from benchmarks.dataset import Dataset
from benchmarks.reporting import csv_safe
from benchmarks.runner import Options, plan, run
from orchestration.cost import CostPolicy


def rows(path):
    return [json.loads(line) for line in (path/"task_results.jsonl").read_text().splitlines()]


def test_reproducible_plans_and_live_admission(tmp_path):
    data = Dataset()
    opts = Options(output_dir=tmp_path, limit=3, split="development", repetitions=2)
    trials = plan(data, opts)
    assert trials == plan(data, opts) and len(trials) == 18
    assert all("holdout" not in task.tags for task, _, _ in trials)
    assert trials != plan(data, replace(opts, seed=33))
    for bad in (dict(limit=0), dict(repetitions=0), dict(max_usd=Decimal("NaN")), dict(timeout=-1),
                dict(task_id="other"), dict(mode="live_model"), dict(mode="invalid"), dict(max_calls=0)):
        with pytest.raises(Blocked):
            plan(data, replace(opts, **bad))
    live = replace(opts, mode="live_model", profile="adaptive_parallel", max_seconds=60, max_calls=12)
    with pytest.raises(Blocked):
        plan(data, live)
    with pytest.raises(Blocked):
        plan(data, replace(live, authorize_live=True, resume="a"*32))
    assert len(plan(data, replace(live, authorize_live=True))) == 6


def test_cli_no_live_execution_and_safe_exports(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_llm_config", lambda: pytest.fail("Credential lookup"))
    assert cli.main(["validate"]) == 0
    assert cli.main(["list", "--task-id", "simple-01"]) == 0
    assert cli.main(["run", "--mode", "live_model"]) == 2
    assert cli.main(["compare", "--mode", "live_model"]) == 2
    assert cli.main(["run", "--dry-run", "--mode", "live_model", "--profile", "fixed_sequential",
                     "--limit", "2", "--max-seconds", "30", "--max-calls", "4", "--repetitions", "2"]) == 0
    assert '"max_calls": 4' in capsys.readouterr().out
    assert cli.main(["report", "--run-id", "../x"]) == 2
    assert cli.main(["report", "--run-id", "a"*32, "--output-dir", str(tmp_path)]) == 2
    for cell in ["=cmd", " +5", "-danger", "\t@x"]:
        assert csv_safe(cell).startswith("'")
    assert cli.main(["run", "--max-usd", "0.01", "--task-id", "simple-01", "--output-dir", str(tmp_path)]) == 0
    folder, = tmp_path.iterdir()
    assert rows(folder)[0]["status"] == "BUDGET_EXCEEDED"
    assert cli.main(["report", "--run-id", folder.name, "--output-dir", str(tmp_path)]) == 0


@pytest.mark.anyio
async def test_real_engine_isolation_pairing_and_reporting(tmp_path, monkeypatch):
    def no_provider(*args):
        pytest.fail("Offline inference must never resolve credentials")

    monkeypatch.setattr(runner, "load_llm_config", no_provider)
    monkeypatch.setattr(runner, "installed_mcp", no_provider)
    history = tmp_path/"operational.db"
    history.write_bytes(b"unrelated")
    monkeypatch.setenv("API_DATABASE_PATH", str(history))
    prompts = []
    original = SimulatedModel.ainvoke

    async def capture(self, messages):
        prompts.append(messages[-1].content)
        return await original(self, messages)

    monkeypatch.setattr(SimulatedModel, "ainvoke", capture)
    outcome = await run(Options(task_id="comparison-01", output_dir=tmp_path))
    assert outcome["attempted"] == 3 and history.read_bytes() == b"unrelated"
    folder = tmp_path/outcome["experiment_id"]
    trials = rows(folder)
    assert len(prompts) == 3 and len({json.loads(p.splitlines()[0])["objective"] for p in prompts}) == 1
    assert not any(name in str(prompts) for name in ("comparison-01", "expected_facts", "mandatory_requirements"))
    assert {r["execution_type"] for r in trials} == {"SEQUENTIAL", "PARALLEL"}
    assert len({r["execution_id"] for r in trials}) == 3
    assert all(len(r["evidence_sources"]) == 2 and r["cost_status"] == "KNOWN" for r in trials)
    assert len({c["invocation_id"] for r in trials for c in r["invocations"]}) == 3
    assert all(c["model"].startswith("sim-") for r in trials for c in r["invocations"])
    assert (folder/"trials.db").is_file()
    assert "OFFLINE SIMULATION" in (folder/"report.md").read_text(encoding="utf8")
    assert "OFFLINE SIMULATION" in (folder/"failures.md").read_text(encoding="utf8")
    assert len(json.loads((folder/"metrics.json").read_text())["comparisons"]) == 2
    with (folder/"task_results.csv").open(encoding="utf8") as stream:
        assert len(list(csv.DictReader(stream))) == 3
    with (folder/"comparison.csv").open(encoding="utf8") as stream:
        assert len(list(csv.DictReader(stream))) == 2


@pytest.mark.anyio
async def test_incorrect_simulated_success_and_verification_capture(tmp_path, monkeypatch):
    original = SimulatedModel.ainvoke

    async def omit(self, messages):
        response = await original(self, messages)
        response["parsed"]["findings"].pop()
        return response

    monkeypatch.setattr(SimulatedModel, "ainvoke", omit)
    result = await run(Options(task_id="structured-01", profile="verification_analysis", output_dir=tmp_path))
    row, = rows(tmp_path/result["experiment_id"])
    assert row["candidate_claims"] == row["published_claims"] == 3
    assert row["status"] == "SUCCESS" and not row["correct"] and "false_success" in row["errors"]
    assert "Spruce shortcut" in (tmp_path/result["experiment_id"]/"failures.md").read_text(encoding="utf8")


@pytest.mark.anyio
async def test_cancel_then_resume_without_repeating_completed_attempts(tmp_path, monkeypatch):
    opts = Options(output_dir=tmp_path, profile="adaptive_sequential", task_id="simple-01", repetitions=3)
    original = runner.execute
    pending = asyncio.Event()

    async def stall(*args):
        if pending.is_set():
            await asyncio.Event().wait()
        result = await original(*args)
        pending.set()
        return result

    monkeypatch.setattr(runner, "execute", stall)
    task = asyncio.create_task(run(opts))
    await asyncio.wait_for(pending.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    folder, = tmp_path.iterdir()
    with closing(sqlite3.connect(folder/"trials.db")) as db:
        first, = runner.read_rows(db)
    monkeypatch.setattr(runner, "execute", original)
    resume = replace(opts, resume=folder.name)
    with pytest.raises(Blocked):
        await run(replace(resume, seed=9))
    result = await run(resume)
    assert result["attempted"] == 3 and rows(folder)[0] == first
    with pytest.raises(Blocked):
        await run(resume)


@pytest.mark.anyio
async def test_harness_failure_is_separate_and_sanitized(tmp_path, monkeypatch):
    async def broken(*args):
        raise RuntimeError("private internal path")

    monkeypatch.setattr(runner, "execute", broken)
    with pytest.raises(Blocked):
        await run(Options(output_dir=tmp_path, limit=1))
    folder, = tmp_path.iterdir()
    item, = rows(folder)
    assert item["errors"] == ["harness_error"] and item["status"] == "HARNESS_ERROR"
    assert item["model_calls"] is None and not item["assessable"] and "private internal" not in str(item)


@pytest.mark.anyio
async def test_campaign_limits_and_budget_reconciliation(tmp_path):
    item = await run(Options(output_dir=tmp_path, category="simple", max_calls=1, max_seconds=20))
    assert item["attempted"] == 1
    assert rows(tmp_path/item["experiment_id"])[0]["model_calls"] == 1
    short = await run(Options(output_dir=tmp_path, task_id="simple-01", max_seconds=.000001))
    assert short["attempted"] == 0
    policy = CostPolicy(max_output_tokens_per_call=100, monetary_budget_enabled=True,
                        max_estimated_cost_usd_per_run="0.02")
    assert runner.budget(policy, Decimal("1")).max_estimated_cost_usd_per_run == Decimal("0.02")
    with pytest.raises(Blocked):
        runner.budget(CostPolicy(), Decimal("1"))
    assert runner.remaining_usd(Decimal("1"), {"invocations": [{"estimated_cost_usd": None},
                                {"estimated_cost_usd": "0.4"}], "reserved": "0.2"}) == Decimal("0.4")


@pytest.mark.anyio
async def test_fixture_server_and_narrow_mcp_adapter():
    data = Dataset()
    pages = {k: data.pages[k] for k in ["birch-language-guide", "timber-platform-guide"]}
    async with adapters.site(pages) as origin:
        async with httpx.AsyncClient(trust_env=False) as client:
            page = await client.get(origin + "/timber-platform-guide")
            assert "<table>" in page.text and "default-src 'none'" in page.headers["content-security-policy"]
            assert "<ul>" in (await client.get(origin + "/birch-language-guide")).text
            assert (await client.get(origin + "/absent")).status_code == 404
        calls = []

        class Client:
            async def list_tools(self):
                return "local"

            async def call_tool(self, name, args):
                calls.append(args)
                return reply("Page URL: " + (args.get("url") or "https://elsewhere.test"))

        url = "https://manual.test/birch-language-guide"
        adapter = Browser({url: data.pages["birch-language-guide"]}, "none", Client(), origin)
        assert await adapter.list_tools() == "local"
        for action, args in [("navigate", {"url": "http://localhost"}), ("snapshot", {}), ("click", {})]:
            assert (await adapter.call_tool(action, args)).isError
        response = await adapter.call_tool("browser_navigate", {"url": url})
        assert url in response.content[0].text and calls == [{"url": origin+"/birch-language-guide"}]
        assert (await adapter.call_tool("browser_snapshot", {})).isError
    assert "aside" in adapters.render(data.pages["kestrel-owner-guide"])


@pytest.mark.anyio
@pytest.mark.parametrize("fault,category", [
    ("navigate_once", "navigation"), ("timeout_once", "tool_timeout"), ("empty_once", "empty_extraction"),
    ("snapshot_reset", "connection"), ("unconfirmed_once", "missing_observation"),
    ("navigate_twice", "navigation"), ("empty_twice", "empty_extraction"), ("navigation_down", "navigation"),
    ("second_reset", "connection"), ("second_empty", "empty_extraction"),
])
async def test_failure_scenarios_retain_telemetry(tmp_path, fault, category):
    task = next(t for t in Dataset().tasks if t.fault == fault)
    result = await run(Options(output_dir=tmp_path, task_id=task.task_id, profile="adaptive_parallel"))
    row, = rows(tmp_path/result["experiment_id"])
    assert category in row["diagnostics"]
    if fault in ("navigation_down", "second_empty"):
        assert not row["correct"] and row["errors"]
    else:
        assert row["retries"] >= 1


@pytest.mark.anyio
async def test_benchmark_reports_are_read_only_local_and_bounded(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    base = "/api/v1/benchmarks"
    assert (await client.get(base)).json() == []
    result = await run(Options(output_dir=tmp_path, limit=1))
    key = result["experiment_id"]
    record, = (await client.get(base)).json()
    assert record["mode"] == "offline" and record["experiment_id"] == key
    path = base+"/"+key
    detail = (await client.get(path)).json()
    assert len(detail["metrics"]["profiles"]) == 3 and str(tmp_path) not in str(detail)
    assert (await client.get(path+"/comparison")).json() == detail["metrics"]["comparisons"]
    for kind in ("json", "markdown", "csv", "failures"):
        export = await client.get(path+"/export?format="+kind)
        assert export.status_code == 200 and "attachment" in export.headers["content-disposition"]
    assert (await client.get(path+"/export?format=trials.db")).status_code == 422
    assert (await client.get(base+"/invalid")).status_code == 422
    assert (await client.get(base+"/"+"f"*32)).status_code == 404
    assert (await client.post(base)).status_code == 405
    assert (await client.delete(path)).status_code == 405
    assert (await client.get(base, headers={"Origin": "https://outside.test"})).status_code == 403
    (tmp_path/key/"manifest.json").write_text("{}")
    assert (await client.get(base)).json() == []
    assert (await client.get(path)).status_code == 404
