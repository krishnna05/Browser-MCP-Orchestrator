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
async def test_incomplete_structured_records_and_verification_capture(tmp_path, monkeypatch):
    original = SimulatedModel.ainvoke

    async def omit(self, messages):
        response = await original(self, messages)
        response["parsed"]["findings"].pop()
        return response

    monkeypatch.setattr(SimulatedModel, "ainvoke", omit)
    result = await run(Options(task_id="structured-01", profile="verification_analysis", output_dir=tmp_path))
    row, = rows(tmp_path/result["experiment_id"])
    assert row["candidate_claims"] == row["published_claims"] == 3
    assert row["status"] == "PARTIAL" and not row["correct"] and "missing_facts" in row["errors"]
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
        await run(Options(output_dir=tmp_path, limit=1, split="development"))
    folder, = tmp_path.iterdir()
    item, = rows(folder)
    assert item["errors"] == ["harness_error"] and item["status"] == "HARNESS_ERROR"
    assert item["model_calls"] is None and not item["assessable"] and "private internal" not in str(item)


@pytest.mark.anyio
async def test_campaign_limits_and_budget_reconciliation(tmp_path):
    item = await run(Options(output_dir=tmp_path, category="simple", split="development", max_calls=1, max_seconds=20))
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
async def test_failure_scenarios_retain_telemetry(tmp_path, fault, category, monkeypatch):
    data = Dataset()
    recovery = [t for t in data.tasks if t.category == "recovery" and "development" in t.tags]
    template = next(t for t in recovery if (len(t.source_references) > 1) == fault.startswith("second_"))
    task = template.model_copy(update={"fault": fault})
    data.tasks = [task]
    monkeypatch.setattr(runner, "Dataset", lambda: data)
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
    result = await run(Options(output_dir=tmp_path, limit=1, split="development"))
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


@pytest.mark.anyio
async def test_local_adapter_prerequisites_and_observed_content(monkeypatch):
    adapters.installed_mcp.cache_clear()
    monkeypatch.setattr(adapters.shutil, "which", lambda _: None)
    with pytest.raises(Blocked, match="Node"):
        adapters.installed_mcp()
    async with adapters.site({}) as origin:
        assert origin.active
    for invalid in [origin, "http://127.0.0.1:3000"]:
        with pytest.raises(Blocked, match="active"):
            async with adapters.session({}, "none", invalid):
                pytest.fail("Invalid origin reached browser")

    class MCP:
        async def call_tool(self, name, args):
            header = "### Page\n- Page URL: http://127.0.0.1:5000/fiction\n### Snapshot\n"
            return reply(header + ("- [Snapshot](./file.yml)" if args else
                                   '- heading "News" [level=1] [ref=e1]\n- complementary [ref=e2]: Readable.'))

    url = "https://manual.test/fiction"
    browser = Browser({url: None}, "none", MCP(), "http://127.0.0.1:5000")
    assert (await browser.call_tool("browser_navigate", {"url": url})).content[0].text == "Page URL: " + url
    assert (await browser.call_tool("browser_snapshot", {})).content[0].text == "News\nReadable."


@pytest.mark.anyio
async def test_live_preview_is_inert_and_bounded(tmp_path, monkeypatch):
    opts = Options(mode="live_model", split="development", profile="fixed_sequential", model_profile="default",
                   limit=3, repetitions=1, max_calls=6, max_seconds=120, timeout=45, output_dir=tmp_path,
                   max_usd=Decimal("0.50"), dry_run=True)
    for name in ("configuration", "installed_mcp", "execute", "site"):
        monkeypatch.setattr(runner, name, lambda *_: pytest.fail("Preview performed IO"))
    preview = await run(opts)
    assert preview["model_profile"] == "default" and preview["tasks"] == preview["trials"] == 3
    assert preview["max_calls"] == 6 and preview["workflow_seconds"] == 45
    assert preview["max_seconds"] == 120 and preview["max_usd"] == Decimal("0.50")
    assert "unknown" in preview["commercial_pricing"] and not list(tmp_path.iterdir())
    for bad in [dict(repetitions=101), dict(limit=101), dict(max_seconds=0), dict(model_profile="a/b"),
                dict(dry_run=False), dict(profile="adaptive_parallel")]:
        with pytest.raises(Blocked):
            await run(replace(opts, **bad))


def test_explicit_primary_profile_and_unknown_prices(monkeypatch):
    from api.schemas import Settings
    from orchestration.cost import BudgetStop, Ledger
    from orchestration.pricing import Prices

    catalog = runner.configuration(Options())[0]
    monkeypatch.setattr(Settings, "from_env", lambda: Settings(max_output_tokens_per_call=200, workflow_timeout=30))
    monkeypatch.setattr(runner, "load_llm_config", lambda: None)
    monkeypatch.setattr(runner, "load_registry", lambda _: catalog)
    monkeypatch.setattr(runner, "load_prices", lambda _: Prices())
    opts = Options(mode="live_model", profile="fixed_sequential", model_profile="sim-compact",
                   max_seconds=120, max_calls=4, limit=3, repetitions=1)
    registry, prices, policy, limits = runner.configuration(opts)
    assert limits.deadline == 30
    assert runner.route(registry, opts.profile, 1).policy.max_model_calls == 1
    assert runner.route(registry, opts.profile, 100).policy.max_model_calls == 24
    ledger = Ledger("mock", prices, runner.budget(policy, Decimal("1")))
    with pytest.raises(BudgetStop, match="pricing"):
        ledger.reserve("groq", "unknown")
    with pytest.raises(Blocked, match="profile"):
        runner.configuration(replace(opts, model_profile="unexpected"))



@pytest.mark.anyio
async def test_paired_trials_require_complete_development_controls(tmp_path):
    from benchmarks.paired import compare

    data = Dataset()
    task = next(t for t in data.tasks if t.category == "simple" and "development" in t.tags)
    data.tasks = [task]
    opts = Options(output_dir=tmp_path, split="development", task_id=task.task_id)
    before = tmp_path / (await run(opts))["experiment_id"]
    after = tmp_path / (await run(opts))["experiment_id"]
    result = compare(before, after, data)
    assert len(result) == 3 and all(m["transitions"]["retained"] == 1 for m in result.values())
    path = after / "manifest.json"
    manifest = json.loads(path.read_text())
    for key, value in (("seed", 0), ("price_version", "new"), ("checksum", "wrong"), ("trial_order", [])):
        path.write_text(json.dumps(dict(manifest, **{key: value})))
        with pytest.raises(Blocked):
            compare(before, after, data)
    path.write_text(json.dumps(manifest))
    (after / "task_results.jsonl").write_text("")
    with pytest.raises(Blocked):
        compare(before, after, data)



@pytest.mark.anyio
async def test_sandboxed_launcher_owns_only_ephemeral_state(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from pathlib import Path

    params = []
    closed = []

    class Stub:
        async def call_tool(self, name, args):
            assert (name, args) == ("browser_tabs", {"action": "list"})
            return reply(error=len(params) > 1)

    @asynccontextmanager
    async def launch(settings):
        params.append(settings)
        try:
            yield Stub()
        finally:
            closed.append(settings.cwd)

    monkeypatch.setattr(adapters, "browser_session", launch)
    monkeypatch.setattr(adapters, "installed_mcp", lambda: ("node", "cli.js", "chromium"))
    async with adapters.site({}) as origin:
        times = {}
        async with adapters.session({}, "none", origin, timings=times):
            settings = params[0]
            assert settings.command == "node" and Path(settings.cwd).is_dir()
            assert {"--sandbox", "--isolated", "--headless"} <= set(settings.args)
            assert settings.args[settings.args.index("--allowed-origins")+1] == origin
            assert "--no-sandbox" not in settings.args
        assert set(times) == {"init_ms", "launch_ms", "close_ms"}
        with pytest.raises(Blocked, match="launch"):
            async with adapters.session({}, "none", origin, timings={}):
                pytest.fail("Unexpected launch")
    assert len(set(closed)) == 2 and not any(Path(folder).exists() for folder in closed)


def test_browser_prerequisites_check_local_pin_and_cached_executable(monkeypatch, tmp_path):
    root = tmp_path / "node_modules/@playwright/mcp"
    root.mkdir(parents=True)
    (root / "cli.js").touch()
    monkeypatch.setattr(adapters, "__file__", str(tmp_path / "benchmarks/adapters.py"))
    monkeypatch.setattr(adapters.shutil, "which", lambda _: "node")
    executable = tmp_path / "chromium"
    monkeypatch.setattr(adapters.subprocess, "check_output", lambda *a, **kw: str(executable))
    adapters.installed_mcp.cache_clear()
    with pytest.raises(Blocked, match="verify"):
        adapters.installed_mcp()
    (root / "package.json").write_text('{"version":"0.0.01"}')
    with pytest.raises(Blocked, match="locked"):
        adapters.installed_mcp()
    (root / "package.json").write_text('{"version":"0.0.84"}')
    with pytest.raises(Blocked, match="Chromium"):
        adapters.installed_mcp()
    executable.touch()
    try:
        assert adapters.installed_mcp() == ("node", str(root / "cli.js"), str(executable))
    finally:
        adapters.installed_mcp.cache_clear()
