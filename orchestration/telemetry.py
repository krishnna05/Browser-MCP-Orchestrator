"""Per-execution event history and terminal result assembly."""

import re
from collections.abc import Callable
from time import monotonic

from .router import Mode
from .state import AgentState, ExecutionResult, ModelUsage, StepRecord, WorkerResult, WorkflowStatus, utc_now


def redact(value: str) -> str:
    value = re.sub(r"(?i)(?:file:///|(?<!\w)[a-z]:[\\/]|(?<!\w)/(?:home|Users|tmp|var|etc)/)[^\r\n]*",
                   "[private path]", value)
    value = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1", value)
    value = re.sub(r"(?i)\b[\w.+-]{1,64}@[\w.-]{1,255}\.\w+\b", "[redacted]", value)
    value = re.sub(r"(?i)(https?://[^\s?#]+)[?#]\S*", r"\1", value)
    value = re.sub(r"(?i)\b(?:gsk_|sk-)[\w-]{6,}", "[redacted]", value)
    value = re.sub(r"(?i)\b(?:bearer|basic)\s+[^\s,]+", "[redacted]", value)
    return re.sub(
        r"""(?i)\b(?:[\w-]{0,64}api[_-]?key|[\w-]{0,64}token|password|secret|authorization|cookie)["']?\s*[:=]\s*.*""",
        "[redacted]", value,
    )


def elapsed_ms(start: float) -> float:
    return round((monotonic() - start) * 1000, 3)


def usage_summary(steps: list[StepRecord]) -> ModelUsage:
    calls = [step for step in steps if step["event_type"] == "model"]
    totals = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [step.get("details", {}).get(field) for step in calls]
        totals[field] = sum(values) if values and None not in values else None
    success = sum(call["status"] == "success" for call in calls)
    return ModelUsage(
        successful_calls=success, failed_calls=len(calls) - success,
        duration_ms=round(sum(call["duration_ms"] for call in calls), 3),
        fallback_attempts=sum(s["event_type"] == "model_fallback" for s in steps),
        escalation_count=sum(s["event_type"] == "strategy_escalated" for s in steps),
        **totals,
    )


class Telemetry:
    def __init__(self, execution_id: str, send: Callable[[dict], None], mode: Mode = "auto"):
        self.mode = mode
        self.execution_id = execution_id
        self.send = send
        self.started = monotonic()
        self.steps: list[StepRecord] = []
        self.model_calls = self.tool_calls = self.retries = 0
        self.root = self
        self.worker: WorkerResult | None = None
        self.collection: dict = {}

    def for_worker(self, worker: WorkerResult) -> "Telemetry":
        child = Telemetry(self.execution_id, self.send, self.mode)
        child.root, child.worker = self, worker
        return child

    def count(self, field: str) -> None:
        # No suspension between a budget check and its increment on the owning loop.
        setattr(self, field, getattr(self, field) + 1)
        if self.root is not self:
            setattr(self.root, field, getattr(self.root, field) + 1)

    def record(
        self, kind: str, node: str, action: str, status: str, message: str,
        *, url: str | None = None, error: str | None = None, duration: float = 0,
        result: ExecutionResult | None = None, details: dict | None = None,
    ) -> None:
        step = StepRecord(
            execution_id=self.execution_id, event_type=kind, node_name=node,
            action=action, status=status, timestamp=utc_now(), duration_ms=duration,
            retry_count=self.root.retries, source_url=redact(url) if url else None,
            error_category=error, message=redact(message),
        )
        if self.worker:
            if kind == "retry":
                step["event_type"] = "worker_retry"
            step.update(worker_id=self.worker.worker_id, task_id=self.worker.task_id)
            step["source_url"] = step["source_url"] or self.worker.target_url
            self.root.steps.append(step)
        if details is not None:
            step["details"] = dict(details)
        if result is None:
            self.steps.append(step)
            self.send(dict(step))
        else:
            self.send({**step, "result": result.model_dump(mode="json")})

    def finish(self, state: AgentState) -> ExecutionResult:
        status = state["workflow_status"] or WorkflowStatus.FAILED
        reason = state["termination_reason"] or "Workflow ended without a decision."
        missing = state["missing_requirements"]
        if status != WorkflowStatus.SUCCESS and not missing:
            missing = [state["objective"] or "A nonempty objective"]
        sections = [f"### {status.value}", reason]
        if state["summary"]:
            sections.append(state["summary"])
        if missing:
            sections.append("Still needed\n" + "\n".join(f"- {item}" for item in missing))
        if state["evidence"]:
            sources = [
                f"- {e['evidence_id']}  {e['source_url']}" + (" (cited)" if e["evidence_id"] in state["cited_ids"] else "")
                for e in state["evidence"]
            ]
            sections.append("Collected sources\n" + "\n".join(sources))
        complexity = next((s["details"] for s in self.steps if s["event_type"] == "complexity_assessed"), None)
        routing = next((s["details"] for s in reversed(self.steps)
                        if s["event_type"] in ("strategy_selected", "strategy_escalated")), {})
        if self.collection.get("planned_task_count") == 1:
            complete = status == WorkflowStatus.SUCCESS
            self.collection.update(completed_task_count=int(complete), failed_task_count=int(not complete))
        result = ExecutionResult(
            **self.collection, complexity=complexity, model_usage=usage_summary(self.steps),
            strategy=routing.get("strategy"), execution_mode=self.mode,
            execution_id=self.execution_id, objective=state["objective"], workflow_status=status,
            final_report=redact("\n\n".join(sections)), termination_reason=reason,
            completed_requirements=state["completed_requirements"], missing_requirements=missing,
            iteration_count=state["iteration_count"], model_call_count=self.model_calls,
            tool_call_count=self.tool_calls, retry_count=self.retries, started_at=state["started_at"],
            finished_at=utc_now(), duration_ms=elapsed_ms(self.started),
            evidence=state["evidence"], execution_steps=self.steps,
        )
        self.record("terminal", "system", "finish", status.value, reason,
                    error=state["error_category"], duration=result.duration_ms, result=result)
        return result
