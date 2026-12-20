import asyncio
import json

import pytest
from conftest import Model, api_client
from test_parallel import PAIR, Sessions
from test_planner import THREE
from test_streaming import STREAM, parse

from api.schemas import Settings

pytestmark = pytest.mark.anyio
RUN, PREVIEW = "/api/v1/runs", "/api/v1/routing/preview"


async def test_preview_without_client_creation_and_openapi(app_factory):
    def forbidden():
        pytest.fail("Preview attempted to create a client")

    app = app_factory(client_factory=forbidden, model_factory=forbidden, isolated_sessions=True)
    async with api_client(app) as client:
        schema = (await client.get("/openapi.json")).json()["components"]["schemas"]
        assert schema["RunRequest"]["properties"]["parallelism"]["enum"] == ["auto", "sequential", "parallel"]
        assert "worker_results" in schema["ExecutionResult"]["properties"]
        assert "execution_plan" in schema["RoutingPreview"]["properties"]
        config = (await client.get("/api/v1/config")).json()
        assert config["browser_limits"]["max_global_browser_sessions"] == 4
        for preference, width in [("auto", 3), ("sequential", 1), ("parallel", 3)]:
            body = {"objective": THREE, "parallelism": preference}
            plan = (await client.post(PREVIEW, json=body)).json()["execution_plan"]
            assert plan == (await client.post(PREVIEW, json=body)).json()["execution_plan"]
            assert plan["planned_concurrency"] == width and len(plan["ordered_tasks"]) == 3
        private = {"objective": PAIR + "?token=private"}
        response = await client.post(PREVIEW, json=private)
        assert response.json()["execution_plan"] is None and "private" not in response.text


async def test_local_playwright_preview_uses_checked_arguments(app_factory, monkeypatch):
    from mcp import StdioServerParameters
    params = StdioServerParameters(command="npx", args=["@playwright/mcp", "--isolated", "--browser", "chromium"])
    monkeypatch.setattr("api.dependencies.browser_parameters", lambda: params)
    async with api_client(app_factory(client_factory=None)) as client:
        async def preview():
            return (await client.post(PREVIEW, json={"objective": PAIR})).json()["execution_plan"]
        assert (await preview())["execution_type"] == "PARALLEL"
        params.args.extend(["--user-data-dir", "shared"])
        fallback = await preview()
        assert fallback["execution_type"] == "SEQUENTIAL" and "isolation" in fallback["decomposition_reason"]


@pytest.mark.parametrize("path", [RUN, STREAM, PREVIEW])
async def test_cannot_override_server_limits(client, path):
    for override in [{"parallelism": "force"}, {"max_workers_per_run": 50}, {"isolated_sessions": True},
                     {"browser_profile": "other"}, {"worker_timeout_seconds": 500}]:
        response = await client.post(path, json={"objective": PAIR, **override})
        assert response.status_code == 422


async def test_competing_requests_share_permits_and_keep_sources_separate(app_factory):
    sessions = Sessions(3)
    app = app_factory(client_factory=sessions.open, isolated_sessions=True, model_factory=Model,
                      settings=Settings(max_global_browser_sessions=3))
    async with api_client(app) as client:
        responses = await asyncio.wait_for(asyncio.gather(*(
            client.post(RUN, json={"objective": THREE.replace(".org", f".{site}.org")})
            for site in ("red", "blue")
        )), 6)
    first, second = (r.json() for r in responses)
    assert first["execution_id"] != second["execution_id"]
    assert sessions.peak == 3 and not sessions.active and len(sessions.closed) == 6
    for result, site in [(first, "red"), (second, "blue")]:
        assert result["workflow_status"] == "SUCCESS" and result["model_call_count"] == 1
        assert len(result["evidence"]) == len(result["worker_results"]) == 3
        assert all(site in e["source_url"] for e in result["evidence"])
        assert all(w["execution_id"] == result["execution_id"] for w in result["worker_results"])


@pytest.mark.parametrize("disconnect", [False, True])
async def test_incremental_worker_progress_during_blocked_navigation_and_disconnect(app_factory, disconnect):
    before, sessions = asyncio.all_tasks(), Sessions(2)
    sessions.behaviors["https://b.org"] = "blocked"
    app = app_factory(client_factory=sessions.open, isolated_sessions=True)
    messages, first_done, chunks = asyncio.Queue(), asyncio.Event(), []
    messages.put_nowait({"type": "http.request", "body": json.dumps({"objective": PAIR}).encode()})

    async def send(message):
        if message.get("body"):
            chunk = message["body"].decode()
            chunks.append(chunk)
            if chunk.startswith("event: worker_completed"):
                first_done.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": STREAM,
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    task = asyncio.create_task(app(scope, messages.get, send))
    try:
        await asyncio.wait_for(first_done.wait(), 3)
        assert not task.done() and sessions.active == 1
        if disconnect:
            messages.put_nowait({"type": "http.disconnect"})
        else:
            sessions.release.set()
        await asyncio.wait_for(task, 3)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert len(sessions.closed) == 2 and not app.state.runtime.pool.clients
    assert not (asyncio.all_tasks() - before)
    frames = parse("".join(chunks))
    assert len({e["execution_id"] for e in frames}) == 1
    assert sum(e["event_type"] == "terminal" for e in frames) == int(not disconnect)
    if not disconnect:
        assert frames[-1]["result"]["execution_steps"] == frames[:-1]
        assert frames[-1]["status"] == "SUCCESS"
        assert frames[-1]["result"]["peak_active_workers"] == 2
        for i in [1, 2]:
            steps = [e for e in frames if e.get("worker_id") == f"worker-{i}"]
            assert all(e["task_id"] == f"source-{i}" and e["source_url"] for e in steps)
            assert [e["event_type"] for e in steps] == [
                "worker_queued", "worker_started", "discovery", "tool", "worker_navigation_completed",
                "tool", "evidence", "worker_evidence_collected", "worker_completed",
            ]
