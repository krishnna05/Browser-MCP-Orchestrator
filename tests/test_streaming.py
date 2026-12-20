import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from conftest import api_client, reply

from api import streaming
from api.schemas import Settings
from orchestration.state import ExecutionResult, StepRecord
from orchestration.telemetry import Telemetry

pytestmark = pytest.mark.anyio
STREAM = "/api/v1/runs/stream"
PAYLOAD = {"objective": "Find tea at example.org"}


def parse(body):
    assert body.endswith("\n\n")
    frames = []
    for frame in body[:-2].split("\n\n"):
        kind, line = frame.split("\n")
        assert line.startswith("data: ")
        data = json.loads(line.removeprefix("data: "))
        assert kind == "event: " + data["event_type"]
        assert StepRecord.__required_keys__.issubset(data)
        frames.append(data)
    return frames


@pytest.mark.parametrize("fail", [True, False])
async def test_stream_contract(client, browser, model, fail):
    if fail:
        browser.responses = [reply("sensitive", error=True)]
    else:
        browser.responses.insert(0, reply("retry navigation"))
        browser.responses[-1] = reply("Tea costs 12 dollars\n多行\ndata: nested\n\nevent: terminal")
    response = await client.post(STREAM, json=PAYLOAD)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    frames = parse(response.text)
    kinds = [f["event_type"] for f in frames]
    assert [k for k in kinds if k in {"start", "discovery", "decision"}][:3] == ["start", "discovery", "decision"]
    assert kinds[-1] == "terminal" and kinds.count("terminal") == 1
    result = ExecutionResult.model_validate(frames[-1]["result"])
    assert all(e["execution_id"] == result.execution_id for e in frames)
    assert result.execution_steps == frames[:-1]
    assert browser.discoveries == 1
    assert result.tool_call_count == len(browser.calls)
    assert result.model_call_count == len(model.prompts)
    assert frames[-1]["status"] == result.workflow_status == ("FAILED" if fail else "SUCCESS")
    assert "sensitive" not in response.text
    if not fail:
        assert kinds.index("retry") < kinds.index("evidence") < kinds.index("model")
        assert "多行" in result.evidence[0]["content"]


@pytest.mark.parametrize("interruption", ["raise", "eof", "wrong_id", "wrong_status"])
async def test_interrupted_stream_finishes_once_with_matching_id(client, monkeypatch, interruption):
    closed = asyncio.Event()

    async def broken(**options):
        output = []
        log = Telemetry("fixed-id", output.append)
        log.record("start", "system", "start", "running", "Start")
        log.record("tool", "navigator", "navigate", "success", "Navigated")
        try:
            for event in output:
                yield event
            if interruption == "raise":
                raise RuntimeError("private stack trace")
            if interruption == "wrong_id":
                yield {**output[1], "execution_id": "other-id", "message": "private"}
            if interruption == "wrong_status":
                from orchestration.state import create_initial_state
                state = create_initial_state("test")
                log.finish(state)
                yield {**output[-1], "status": "SUCCESS"}
        finally:
            closed.set()

    monkeypatch.setattr(streaming, "stream_orchestrator_execution", broken)
    response = await client.post(STREAM, json=PAYLOAD)
    assert response.status_code == 200 and "private" not in response.text
    start, step, end = parse(response.text)
    result = ExecutionResult.model_validate(end["result"])
    assert result.workflow_status == end["status"] == "FAILED"
    assert end["error_category"] == "stream_error"
    assert result.execution_id == end["execution_id"] == start["execution_id"]
    assert result.execution_steps == [start, step] and result.tool_call_count == 1
    assert closed.is_set()


@pytest.mark.parametrize("spec,disconnect", [("2.3", False), ("2.4", True), ("2.3", True)])
async def test_incremental_asgi_delivery_and_disconnect(app_factory, browser, model, spec, disconnect):
    pending_before = asyncio.all_tasks()
    release = asyncio.Event()
    entered = asyncio.Event()
    closed = asyncio.Event()
    delivered = asyncio.Event()
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps(PAYLOAD).encode()})
    chunks = []

    async def slow_navigation():
        entered.set()
        await release.wait()
        return reply("Page URL: https://example.org")

    @asynccontextmanager
    async def owned():
        try:
            yield browser
        finally:
            await asyncio.sleep(0)
            closed.set()

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            chunks.append(message["body"].decode())
            delivered.set()

    app = app_factory(settings=Settings(max_concurrent_runs=1), client_factory=owned)
    browser.responses[0] = slow_navigation
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": STREAM,
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    request = asyncio.create_task(app(scope, messages.get, send))
    try:
        await asyncio.wait_for(asyncio.gather(entered.wait(), delivered.wait()), 3)
        assert parse(chunks[0])[0]["event_type"] == "start" and not request.done()
        async with api_client(app) as client:
            for path in (STREAM, "/api/v1/runs"):
                response = await client.post(path, json=PAYLOAD)
                assert response.status_code == 429
                assert response.json()["error"]["code"] == "CAPACITY_EXHAUSTED"
        if disconnect:
            messages.put_nowait({"type": "http.disconnect"})
        else:
            release.set()
        await asyncio.wait_for(request, 3)
    finally:
        if not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
    assert closed.is_set() and not app.state.runtime.active
    events = parse("".join(chunks))
    if disconnect:
        assert not model.prompts and len(browser.calls) == 1
        assert all(e["event_type"] != "terminal" for e in events)
    else:
        assert events[-1]["status"] == "SUCCESS"
    assert not (asyncio.all_tasks() - pending_before)
