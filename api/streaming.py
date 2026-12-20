"""SSE encoding and disconnect handling for both run endpoints."""

import asyncio
import json
from collections.abc import AsyncIterator, Coroutine
from contextlib import aclosing
from typing import Any

from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter
from starlette.types import Receive, Scope, Send

from orchestration.graph import stop, stream_orchestrator_execution
from orchestration.state import ExecutionResult, StepRecord, WorkflowStatus, create_initial_state
from orchestration.telemetry import Telemetry, redact

STEP = TypeAdapter(StepRecord)


async def while_connected(work: Coroutine, receive: Receive) -> Any:
    """Monitor disconnects even while the workflow is waiting on a slow provider."""
    async def disconnected() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    worker = asyncio.create_task(work)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((worker, watcher), return_when=asyncio.FIRST_COMPLETED)
        if worker in done:
            return worker.result()
    finally:
        for task in (worker, watcher):
            if not task.done():
                task.cancel()
        await asyncio.gather(worker, watcher, return_exceptions=True)


class EventStream(StreamingResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with aclosing(self.body_iterator):
            try:
                await while_connected(self.stream_response(send), receive)
            except OSError:
                # A socket write can fail before the disconnect message arrives.
                return


def frame(event: dict) -> bytes:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"event: {event['event_type']}\ndata: {data}\n\n".encode()


async def events(options: dict) -> AsyncIterator[bytes]:
    state = create_initial_state(redact(options["user_objective"]))
    fallback: list[dict] = []
    log = Telemetry(state["execution_id"], fallback.append, options.get("execution_mode", "auto"))
    try:
        async with aclosing(stream_orchestrator_execution(**options)) as stream:
            async for raw in stream:
                event = STEP.validate_python(raw)
                if not log.steps:
                    state["execution_id"] = log.execution_id = event["execution_id"]
                    state["started_at"] = event["timestamp"]
                if event["execution_id"] != log.execution_id:
                    raise ValueError("Execution ID changed")
                kind = event["event_type"]
                if not kind.isidentifier():
                    raise ValueError("Invalid SSE event name")
                if kind == "terminal":
                    result = ExecutionResult.model_validate(raw["result"])
                    if result.execution_id != log.execution_id or result.workflow_status != event["status"]:
                        raise ValueError("Inconsistent terminal result")
                    terminal = frame({**event, "result": result.model_dump(mode="json")})
                    break
                encoded = frame(event)
                log.steps.append(event)
                log.model_calls += kind == "model"
                log.tool_calls += kind == "tool"
                log.retries = event["retry_count"]
                state["iteration_count"] += kind == "decision" and event["node_name"] == "supervisor"
                yield encoded
            else:
                raise ValueError("Missing terminal event")
    except Exception:
        stop(state, "Execution stream interrupted.", "stream_error", WorkflowStatus.FAILED)
        log.finish(state)
        terminal = frame(fallback[0])
    yield terminal
