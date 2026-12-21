"""Single-process Render Free entrypoint. The desktop server remains local-only."""
import asyncio
import secrets
import tempfile
from collections import deque
from contextlib import aclosing, asynccontextmanager, suppress
from pathlib import Path
from time import monotonic

from fastapi import Request, Response
from api.application import create_app
from api.dependencies import ApiError, execution
from api.history import local_only, repository
from api.schemas import RunRequest, Settings
from orchestration import interview, support
from orchestration.records import package_targets
from orchestration.tools import target_urls
from public_capture import public_browser, allowed
from storage.repository import Repository

COOKIE = "__Host-orchestrator"
settings = Settings(persistence_mode="OFF", max_concurrent_runs=1, max_global_browser_sessions=2,
                    max_workers_per_run=2, max_tasks_per_run=4, workflow_timeout=150)
app = create_app(settings, client_factory=public_browser, isolated_sessions=True)
runtime = app.state.runtime
runtime.hosted = True
sessions = {}
started = deque()
lock = asyncio.Lock()


def session_id(request, response):
    response.headers["Cache-Control"] = "no-store"
    sid = request.cookies.get(COOKIE, "")
    if len(sid) != 48 or not sid.isalnum():
        sid = secrets.token_hex(24)
        response.set_cookie(COOKIE, sid, max_age=86400, secure=True, httponly=True, samesite="strict")
    return sid


runtime.session_id = session_id


async def store(request):
    sid = request.cookies.get(COOKIE, "")
    if len(sid) != 48 or not sid.isalnum():
        raise ApiError(403, "SESSION", "Refresh the page to start your private history.")
    async with lock:
        if sid not in sessions:
            if len(sessions) >= 128:
                raise ApiError(429, "CAPACITY", "Session capacity reached. Please try later.")
            folder = tempfile.TemporaryDirectory()
            db = Repository(Path(folder.name) / "runs.db", full=True, days=1, limit=25)
            await db.open()
            sessions[sid] = [db, folder, monotonic(), 0]
        item = sessions[sid]
        item[2] = monotonic()
        item[3] += 1
    try:
        yield item[0]
    finally:
        item[3] -= 1
        item[2] = monotonic()


async def private_history(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with aclosing(store(request)) as dbs:
        async for db in dbs:
            yield db


async def run(request: Request, payload: RunRequest):
    text = payload.objective.strip()
    example = text == interview.OBJECTIVE or support.pilot_budget(text) is not None
    if not example and not package_targets(text) and not request.headers.get("authorization"):
        raise ApiError(403, "KEY_REQUIRED", "Choose a free example or supply a Groq key for custom research.")
    urls = target_urls(text)
    if not urls or len(urls) > 4 or not all(map(allowed, urls)):
        raise ApiError(422, "URL_REQUIRED", "Include one to four direct public HTTPS links without query strings.")
    async with aclosing(execution(request, payload)) as runs:
        async for options in runs:
            now = monotonic()
            while started and started[0][0] <= now - 3600:
                started.popleft()
            sid = request.cookies.get(COOKIE)
            if len(started) >= 60 or sum(key == sid for _, key in started) >= 10:
                raise ApiError(429, "LIMIT", "The hourly demo limit was reached. Please try later.")
            started.append((now, sid))
            async with aclosing(store(request)) as dbs:
                async for db in dbs:
                    yield {**options, "recorder": db}


async def published_benchmarks(response: Response):
    response.headers["Cache-Control"] = "no-store"


async def reap():
    while True:
        await asyncio.sleep(300)
        async with lock:
            for sid, (db, folder, last, busy) in list(sessions.items()):
                if not busy and monotonic() - last > 3600:
                    sessions.pop(sid)
                    db.db.close()
                    folder.cleanup()


original_lifespan = app.router.lifespan_context


@asynccontextmanager
async def lifespan(app):
    async with original_lifespan(app):
        task = asyncio.create_task(reap())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            for db, folder, _, _ in sessions.values():
                db.db.close()
                folder.cleanup()
            sessions.clear()


app.router.lifespan_context = lifespan
app.dependency_overrides[execution] = run
app.dependency_overrides[repository] = private_history
app.dependency_overrides[local_only] = published_benchmarks
