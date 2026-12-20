"""Read-only local history and analytics, plus confirmed single-run deletion."""

import json
import sqlite3
from datetime import date
from textwrap import indent
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from orchestration.pricing import Identifier
from orchestration.router import Mode, Strategy
from orchestration.state import ExecutionType, WorkflowStatus
from storage.repository import Repository

from .dependencies import ApiError
from .schemas import ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["Local history and analytics"],
                   responses={code: {"model": ErrorResponse} for code in (403, 404, 409, 422, 503)})
Key = Annotated[str, Path(pattern="^[0-9a-f]{32}$")]


class Dates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_date: date | None = Field(None, description="Inclusive UTC execution start date.")
    end_date: date | None = Field(None, lt=date.max, description="Inclusive UTC end date.")

    @model_validator(mode="after")
    def ordered(self):
        if self.start_date and self.end_date and not 0 <= (self.end_date - self.start_date).days < 366:
            raise ValueError("Expected an ordered range up to 366 days")
        return self


class HistoryQuery(Dates):
    workflow_status: WorkflowStatus | None = None
    execution_mode: Mode | None = None
    strategy: Strategy | None = None
    execution_type: ExecutionType | None = None
    provider: Literal["groq", "openai"] | None = None
    model: Identifier | None = None
    page: int = Field(1, ge=1, le=1_000_000)
    page_size: int = Field(20, ge=1, le=100)


async def local_only(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    origin = request.headers.get("origin")
    if (not request.client or request.client.host not in {"127.0.0.1", "::1"}
            or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or (origin and origin != str(request.base_url).rstrip("/"))):
        raise ApiError(403, "LOCAL_ONLY", "History requires same-origin local access.")


async def repository(request: Request, response: Response):
    await local_only(request, response)
    store = request.app.state.runtime.history
    if not store:
        raise ApiError(409, "HISTORY_DISABLED", "Local history is disabled.")
    try:
        yield store
    except (sqlite3.Error, OSError, ValueError):
        raise ApiError(503, "HISTORY_UNAVAILABLE", "Local history is unavailable.") from None


Store = Annotated[Repository, Depends(repository)]


@router.get("/history")
async def history(store: Store, filters: Annotated[HistoryQuery, Query()]) -> dict:
    return await store.history(filters.model_dump(mode="python"), filters.page, filters.page_size)


def missing():
    return ApiError(404, "NOT_FOUND", "Execution not found.")


@router.get("/history/{execution_id}")
async def detail(execution_id: Key, store: Store) -> dict:
    item = await store.detail(execution_id)
    if not item:
        raise missing()
    return item


@router.get("/history/{execution_id}/usage")
async def usage(execution_id: Key, store: Store) -> dict:
    item = await store.detail(execution_id, usage=True)
    if not item:
        raise missing()
    return item


@router.get("/history/{execution_id}/export", response_class=Response,
            responses={200: {"content": {"text/markdown": {}, "application/json": {}}}})
async def export(execution_id: Key, store: Store, format: Literal["json", "markdown"] = "json"):
    item = await detail(execution_id, store)
    if not item["report_available"]:
        raise ApiError(409, "REPORT_UNAVAILABLE", "A stored FULL report is required.")
    if format == "markdown":
        body = f"# Execution {execution_id}\n\n" + indent(item["report"], "    ")
        media, extension = "text/markdown", "md"
    else:
        body = json.dumps(item, ensure_ascii=False)
        media, extension = "application/json", "json"
    return Response(body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{execution_id}.{extension}"',
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@router.delete("/history/{execution_id}", status_code=204)
async def delete(execution_id: Key, store: Store, x_confirm_execution_id: Annotated[str, Header()]):
    if x_confirm_execution_id != execution_id:
        raise ApiError(409, "CONFIRMATION_REQUIRED", "Confirm the exact execution ID.")
    status = await store.delete(execution_id)
    if status == "missing":
        raise missing()
    if status == "active":
        raise ApiError(409, "EXECUTION_ACTIVE", "Cannot delete an active execution.")
    return Response(status_code=204)


def analytics_route(name: str):
    async def query(store: Store, dates: Annotated[Dates, Query()]) -> dict | list[dict]:
        return await store.analytics(name, dates.model_dump())

    router.add_api_route("/analytics/" + name, query, methods=["GET"], name="Analytics " + name)


for dimension in ("overview", "models", "agents", "strategies", "trends"):
    analytics_route(dimension)
