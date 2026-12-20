"""Bounded source collection. Only the parent can evaluate or finish a workflow."""

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any

from .config import WorkflowConfig
from .cost import BudgetStop
from .evidence import merge_evidence
from .inference import Inference
from .planner import ExecutionPlan, SourceTask
from .recovery import Failure
from .state import AgentState, WorkerResult, create_initial_state, utc_now
from .telemetry import Telemetry, elapsed_ms
from .tools import BrowserPool

Collector = Callable[[AgentState, Telemetry, Any], Awaitable[None]]


async def run_worker(
    task: SourceTask, worker: WorkerResult, log: Telemetry, limits: WorkflowConfig,
    pool: BrowserPool, factory: Callable, collect: Collector, assigned: dict[int, Any] | None,
) -> None:
    state = create_initial_state(task.assigned_objective)
    state["execution_id"] = worker.execution_id
    started = monotonic()
    worker.started_at, worker.status = utc_now(), "RUNNING"
    log.record("worker_started", "worker", "collect", worker.status, "Starting source collection.")

    async def capture():
        async with pool.session(factory, assigned) as client:
            try:
                await collect(state, log, client)
            except (Failure, BudgetStop) as failure:
                # Return through the stdio context normally to preserve the failure category.
                return failure

    try:
        failure = await asyncio.wait_for(capture(), limits.worker_timeout_seconds)
        if failure:
            raise failure
        worker.status = "COMPLETED"
        worker.completed_requirements = [f"Text captured from {state['current_url']}"]
    except asyncio.CancelledError:
        worker.status, worker.error_category = "CANCELLED", "cancelled"
        worker.failure_reason = "Source collection cancelled."
        raise
    except asyncio.TimeoutError:
        worker.status, worker.error_category = "TIMED_OUT", "worker_timeout"
        worker.failure_reason = "Source collection timed out."
    except BudgetStop as exc:
        log.root.ledger.budget.stop_cause = exc.cause
        worker.status, worker.error_category = "FAILED", exc.cause.lower()
        worker.failure_reason = str(exc)
    except Failure as exc:
        worker.status, worker.error_category = "FAILED", exc.category
        worker.failure_reason = str(exc)
    except Exception:
        worker.status, worker.error_category = "FAILED", "browser_session"
        worker.failure_reason = "Browser session failed."
    finally:
        worker.evidence, worker.confirmed_url = state["evidence"], state["current_url"]
        worker.model_call_count, worker.tool_call_count = log.model_calls, log.tool_calls
        worker.retry_count = log.retries
        worker.finished_at, worker.duration_ms = utc_now(), elapsed_ms(started)
        if worker.status != "COMPLETED":
            worker.missing_requirements = [task.assigned_objective]
            if worker.status == "FAILED" and any(e["content_type"] == "text" for e in worker.evidence):
                worker.status = "PARTIAL"
        kind = {"COMPLETED": "worker_completed", "CANCELLED": "worker_cancelled"}.get(
            worker.status, "worker_failed",
        )
        log.record(kind, "worker", "finish", worker.status, worker.failure_reason or "Source captured.",
                   url=worker.confirmed_url, duration=worker.duration_ms, error=worker.error_category,
                   details={"evidence_count": len(worker.evidence), "model_call_count": log.model_calls})


async def collect_sources(
    state: AgentState, plan: ExecutionPlan, inference: Inference,
    pool: BrowserPool, factory: Callable, collect: Collector,
) -> None:
    log, limits = inference.log, inference.limits
    started = monotonic()
    workers = [
        WorkerResult(worker_id=f"worker-{task.original_index + 1}", task_id=task.task_id,
                     execution_id=log.execution_id, target_url=task.target_url)
        for task in plan.ordered_tasks
    ]
    active = peak = 0
    assigned = {} if plan.execution_type == "PARALLEL" else None
    pending = iter(zip(plan.ordered_tasks[:limits.max_tasks_per_run], workers))
    for worker in workers[:limits.max_tasks_per_run]:
        log.for_worker(worker).record("worker_queued", "worker", "queue", worker.status, "Source queued.")

    async def consume():
        nonlocal active, peak
        for task, worker in pending:
            async with pool.slots:
                if log.ledger.budget.stop_cause or inference.remaining < 1 or monotonic() - log.started >= limits.deadline:
                    return
                active += 1
                peak = max(peak, active)
                try:
                    await run_worker(task, worker, log.for_worker(worker), limits, pool, factory, collect, assigned)
                finally:
                    active -= 1

    runners = [asyncio.create_task(consume()) for _ in range(plan.planned_concurrency)]
    try:
        await asyncio.wait(runners, return_when=asyncio.FIRST_EXCEPTION)
        for runner in runners:
            if runner.done():
                runner.result()
    finally:
        for runner in runners:
            if not runner.done():
                runner.cancel()
        await asyncio.gather(*runners, return_exceptions=True)
        for index, worker in enumerate(workers):
            if worker.status == "QUEUED":
                capped = index >= limits.max_tasks_per_run
                worker.status, worker.finished_at = "SKIPPED", utc_now()
                worker.error_category = "task_limit" if capped else "interrupted"
                worker.failure_reason = "Source exceeds task limit." if capped else "Collection interrupted."
                worker.missing_requirements = [plan.ordered_tasks[index].assigned_objective]
                log.for_worker(worker).record("worker_skipped", "worker", "skip", "SKIPPED",
                                              worker.failure_reason, error=worker.error_category)
        completed = sum(w.status == "COMPLETED" for w in workers)
        skipped = sum(w.status == "SKIPPED" for w in workers)
        log.collection.update(
            worker_results=workers, peak_active_workers=peak, completed_task_count=completed,
            failed_task_count=len(workers) - completed - skipped, skipped_task_count=skipped,
            collection_duration_ms=elapsed_ms(started),
        )
        log.record("evidence_merge_started", "system", "merge", "running", "Merging source evidence.")
        state["evidence"] = merge_evidence(workers)
        state["collection"] = [w.model_dump(include={"task_id", "target_url", "confirmed_url", "status",
                                                    "missing_requirements", "error_category"}) for w in workers]
        state["warnings"] = plan.warnings
        state["missing_requirements"] = [r for w in workers for r in w.missing_requirements]
        log.record("evidence_merge_completed", "system", "merge", "completed",
                   f"Merged {len(state['evidence'])} evidence records.")
        log.record("parallel_collection_completed" if plan.execution_type == "PARALLEL" else "collection_completed",
                   "system", "collect", "completed", f"Captured {completed} of {len(workers)} sources.",
                   duration=log.collection["collection_duration_ms"], details={"peak_active_workers": peak})
