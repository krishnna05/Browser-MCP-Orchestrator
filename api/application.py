from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from orchestration.config import ProviderConfig, load_llm_config
from orchestration.model_registry import load_registry

from .benchmarks import router as benchmark_router
from .dependencies import ApiError, Runtime
from .history import router as history_router
from .routes import STATIC, router
from .schemas import ErrorResponse, Health, Settings


def error_response(error: ApiError) -> JSONResponse:
    return JSONResponse(ErrorResponse(error=error.detail).model_dump(), status_code=error.status)


def create_app(
    settings: Settings | None = None, *,
    provider_loader: Callable[[], ProviderConfig] = load_llm_config,
    model_factory: Callable | None = None, client_factory: Callable | None = None,
    registry_loader: Callable = load_registry, profile_factory: Callable | None = None,
    isolated_sessions: bool = False,
) -> FastAPI:
    runtime = Runtime(settings or Settings.from_env(), provider_loader, model_factory, client_factory,
                      registry_loader, profile_factory, isolated_sessions)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="Browser-MCP Orchestrator", version=Health().version, lifespan=lifespan)
    app.state.runtime = runtime
    app.include_router(router)
    app.include_router(history_router)
    app.include_router(benchmark_router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(ApiError)
    async def known_error(request: Request, exc: ApiError):
        return error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response(ApiError(422, "VALIDATION_ERROR", "Check the objective and execution settings."))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if exc.status_code == 400:
            return error_response(ApiError(422, "VALIDATION_ERROR", "Invalid request body."))
        return error_response(ApiError(exc.status_code, "HTTP_ERROR", "Request unavailable."))

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        return error_response(ApiError(500, "INTERNAL_ERROR", "Unexpected application error."))

    return app
