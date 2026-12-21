from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse

from orchestration.graph import run_orchestrator_execution
from orchestration.state import ExecutionResult

from .dependencies import execution, local_request
from .schemas import ErrorResponse, Health, PublicConfig, Readiness, RoutingPreview, RunRequest
from .streaming import EventStream, events, while_connected

STATIC = Path(__file__).resolve().parent.parent / "static"
router = APIRouter()
RunOptions = Annotated[dict, Depends(execution)]
ERRORS = {status: {"model": ErrorResponse} for status in (403, 422, 429, 500, 503)}


@router.get("/", include_in_schema=False)
async def interface() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


@router.get("/health")
async def health() -> Health:
    return Health()


@router.get("/ready", responses={503: {"model": Readiness}})
async def ready(request: Request, response: Response) -> Readiness:
    report, *_ = request.app.state.runtime.check()
    if report.unavailable:
        response.status_code = 503
    return report


@router.get("/api/v1/config")
async def config(request: Request, response: Response) -> PublicConfig:
    runtime = request.app.state.runtime
    if getattr(runtime, "hosted", False):
        runtime.session_id(request, response)
        return runtime.public_config(local=True).model_copy(update={"hosted": True})
    return runtime.public_config(local=local_request(request))


@router.post("/api/v1/routing/preview", responses={code: ERRORS[code] for code in (422, 503)})
async def preview(request: Request, payload: RunRequest) -> RoutingPreview:
    """Assess complexity and conditional routes locally, without creating model or browser clients."""
    return request.app.state.runtime.preview(payload)


@router.post("/api/v1/runs", response_model=ExecutionResult, responses=ERRORS)
async def run(request: Request, options: RunOptions) -> ExecutionResult | Response:
    """HTTP 200 reports completion of the request. Inspect workflow_status for the outcome."""
    result = await while_connected(run_orchestrator_execution(**options), request.receive)
    return result if result is not None else Response(status_code=204)


@router.post(
    "/api/v1/runs/stream", response_class=EventStream,
    responses={**ERRORS, 200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def stream(options: RunOptions) -> EventStream:
    """POST a run and consume ordered SSE events. The terminal event includes result."""
    return EventStream(events(options), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
