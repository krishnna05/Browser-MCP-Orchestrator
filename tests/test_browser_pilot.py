"""Explicitly opt-in, local-only Playwright MCP integration test."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from functools import partial

import pytest

from benchmarks import adapters, runner, scoring
from benchmarks.dataset import Dataset, Page, Task
from orchestration.tools import BrowserPool

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(os.getenv("RUN_LOCAL_MCP_PILOT") != "1", reason="opt-in local MCP pilot"),
]


async def isolation():
    pages = {key: Page(title=key, intro="Synthetic probe", lines=["Local"], layout="paragraph")
             for key in ("left", "right", "next")}
    pool = BrowserPool(2)
    assigned = {}
    signals = [asyncio.Event(), asyncio.Event()]
    async with adapters.site(pages, isolation_probe=True) as origin:
        factory = partial(adapters.session, {scoring.ORIGIN+k: p for k, p in pages.items()}, "none", origin)

        async def read(client, slug):
            url = scoring.ORIGIN + slug
            nav = await client.call_tool("browser_navigate", {"url": url})
            assert not nav.isError and client.current == url
            snapshot = await client.call_tool("browser_snapshot", {})
            assert not snapshot.isError
            return snapshot.content[0].text

        async def worker(index, key):
            async with pool.session(factory, assigned) as client:
                assert "Previous storage empty tab empty" in await read(client, key)
                signals[index].set()
                await asyncio.wait_for(signals[1-index].wait(), 20)
                assert f"Previous storage {key} tab {key}" in await read(client, "next")

        await asyncio.gather(worker(0, "left"), worker(1, "right"))
        assert len({id(c.client) for c in assigned.values()}) == 2 and not pool.clients
        for timeout in (True, False):
            ready = asyncio.Event()

            async def stall():
                async with pool.session(factory) as client:
                    await read(client, "left")
                    ready.set()
                    await asyncio.Event().wait()

            task = asyncio.create_task(stall())
            try:
                await asyncio.wait_for(ready.wait(), 30)
                if timeout:
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(task, .05)
                else:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            assert not pool.clients
    print("ISOLATION success, timeout and cancellation passed", flush=True)


@pytest.mark.parametrize("section", ["smoke", "sample", "paired"])
async def test_real_browser_pilot(tmp_path, section):
    data = Dataset()
    tasks = {t.task_id: t for t in data.tasks if "development" in t.tags}
    title = "Lighthouse title is Coastal guide."
    pages = {"title-test": Page(title=title, intro="Fictional guide", layout="paragraph", lines=["Local page."])}
    tasks["title-test"] = Task(
        task_id="title-test", dataset_version="1.0", category="simple", difficulty="easy",
        objective="Read Lighthouse title.", source_references=["title-test"],
        applicable_execution_profiles=["adaptive_sequential"], tags=["development"], fault="none",
    )
    smoke = ["title-test", "structured-01", "comparison-01"]
    sample = ["simple-01", "research-06", "numeric-02", "conflict-03", "missing-02"]
    for key in smoke[1:] + sample:
        for slug in tasks[key].source_references:
            pages[slug] = data.pages[slug]
    config = runner.configuration(runner.Options())
    graph = runner.build_orchestrator_graph()
    recorder = runner.Repository(tmp_path/"isolated.db")
    await recorder.open()
    baseline = {}

    async def trial(key, parallel=False):
        task = tasks[key]
        profile = "adaptive_parallel" if parallel else "adaptive_sequential"
        sessions = []
        active = peak = 0

        @asynccontextmanager
        async def measured(*args):
            nonlocal active, peak
            stats = {}
            sessions.append(stats)
            async with adapters.session(*args, timings=stats) as browser:
                active += 1
                peak = max(active, peak)
                try:
                    yield browser
                finally:
                    active -= 1

        result = await runner.execute(task, pages, profile, runner.route(config[0], profile, 24),
                                      config, config[3], config[2], graph, recorder, origin, True,
                                      browser_factory=measured)
        evidence = {e["source_url"].split("/")[-1]: e["content"] for e in result.evidence}
        if key == "title-test":
            errors = [] if any(c.claim_text == title and c.verification_status == "SUPPORTED"
                               for c in result.claims) and result.workflow_status == "SUCCESS" else ["title"]
        else:
            errors = scoring.grade(result, data.labels[key], pages)["errors"]
        print("PILOT", json.dumps(dict(
            key=key, profile=profile, sessions=sessions, peak_ready=peak, peak_workers=result.peak_active_workers,
            sources=len(evidence),
            status=result.workflow_status.value, errors=errors, diagnostics=runner.measurements(result)["diagnostics"],
            duration=result.duration_ms, collection=result.collection_duration_ms,
        )), flush=True)
        assert not errors and result.history_available and active == 0
        assert all(t.get("rows") and "close_ms" in t for t in sessions)
        assert set(evidence) == set(task.source_references) == {t["confirmed"] for t in sessions}
        assert baseline.setdefault(key, evidence) == evidence
        for slug, content in evidence.items():
            assert pages[slug].title in content
            assert all(line in content for line in pages[slug].lines)
            assert all(other.title not in content for s, other in pages.items() if s != slug)
        if parallel:
            assert result.peak_active_workers == 2 and result.execution_type == "PARALLEL"

    try:
        async with adapters.site(pages) as origin:
            if section == "smoke":
                for key in smoke:
                    await trial(key)
                await isolation()
            elif section == "sample":
                for key in sample:
                    await trial(key)
            else:
                for parallel in (False, True, True, False):
                    await trial("comparison-01", parallel)
    finally:
        recorder.db.close()
