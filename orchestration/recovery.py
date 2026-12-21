"""One bounded retry policy for async model, discovery and browser calls."""

import asyncio
import json
import math
from email.utils import parsedate_to_datetime
from collections.abc import Awaitable, Callable
from time import monotonic, time
from typing import Literal, TypeVar

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from .config import WorkflowConfig
from .telemetry import Telemetry, elapsed_ms

T = TypeVar("T")


class Failure(Exception):
    def __init__(self, category: str, message: str, recoverable: bool = False, *, retry_after: int = 0):
        super().__init__(message)
        self.category = category
        self.recoverable = recoverable
        self.retry_after = retry_after


def retry_seconds(exc: Exception) -> int:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return 0
    try:
        try:
            delay = float(raw)
        except ValueError:
            delay = parsedate_to_datetime(raw).timestamp() - time()
        return max(0, math.ceil(delay))
    except (ValueError, OverflowError, TypeError, OSError):
        return 0


def classify(exc: Exception, kind: str, provider: str) -> Failure:
    if isinstance(exc, Failure):
        return exc
    code = getattr(exc, "status_code", None)
    if kind == "model" and code == 400 and getattr(exc, "code", None) in {
        "model_not_found", "model_decommissioned", "model_not_available",
    }:
        return Failure("configuration", "The configured model is unavailable.")
    if code in (401, 403) or (code == 404 and kind == "model"):
        return Failure("configuration", f"Check {provider} credentials and model access.")
    if code == 429 or type(exc).__name__ == "RateLimitError":
        if getattr(exc, "code", None) in ("insufficient_quota", "billing_hard_limit_reached", "quota_exceeded"):
            return Failure("rate_limit", "Provider quota exhausted. Check the account limits before retrying.")
        delay = retry_seconds(exc)
        hint = f" Retry after {delay} seconds." if delay else " Wait before trying again."
        return Failure("rate_limit", "Request rate limited." + hint, True, retry_after=delay)
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or type(exc).__name__ == "APITimeoutError":
        return Failure(f"{kind}_timeout", f"{kind.title()} request timed out.", True)
    if isinstance(exc, (ValidationError, OutputParserException, json.JSONDecodeError)):
        return Failure("malformed_response", "Invalid structured response.", True)
    if isinstance(exc, ConnectionError) or type(exc).__name__ == "APIConnectionError" or code in (500, 502, 503, 504):
        return Failure("connection", "Temporary connection failure.", True)
    return Failure(f"{kind}_error", f"{kind.title()} request failed.")


async def backoff(limits: WorkflowConfig, index: int, failure: Failure, started: float) -> None:
    delay = min(8.0, limits.backoff * 2 ** index)
    if failure.category == "rate_limit":
        delay = max(delay, failure.retry_after or min(8.0, limits.backoff * 10))
        if delay >= limits.deadline - (monotonic() - started):
            raise failure
    await asyncio.sleep(delay)


async def attempt(
    operation: Callable[[], Awaitable[T]], *, kind: Literal["tool", "model", "discovery"],
    node: str, action: str, limits: WorkflowConfig, log: Telemetry,
    provider: str = "provider", url: str | None = None, allow_retry: bool = True,
    details: dict | None = None,
) -> T:
    timeout = limits.model_timeout if kind == "model" else limits.tool_timeout
    index = 0
    while True:
        if index:
            log.count("retries")
            log.record("retry", node, action, "retrying", f"Retrying {action}.", url=url)
        if kind == "model":
            log.count("model_calls")
        elif kind == "tool":
            log.count("tool_calls")
        started = monotonic()
        try:
            value = await asyncio.wait_for(operation(), timeout)
        except asyncio.CancelledError:
            log.record(kind, node, action, "cancelled", "Request interrupted.",
                       url=url, duration=elapsed_ms(started), error="cancelled", details=details)
            raise
        except Exception as exc:
            failure = classify(exc, kind, provider)
            log.record(kind, node, action, "failure", str(failure), url=url,
                       duration=elapsed_ms(started), error=failure.category, details=details)
            if not (allow_retry and failure.recoverable and index < limits.max_retries):
                raise failure from None
            await backoff(limits, index, failure, log.root.started)
            index += 1
        else:
            log.record(kind, node, action, "success", f"{action} returned.",
                       url=getattr(value, "source_url", None) or url, duration=elapsed_ms(started), details=details)
            return value
