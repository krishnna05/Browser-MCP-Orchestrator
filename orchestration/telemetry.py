"""Per-execution event history and terminal result assembly."""

import re
from collections.abc import Callable
from time import monotonic

from .state import AgentState, ExecutionResult, StepRecord, WorkflowStatus, utc_now


def redact(value: str) -> str:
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


class Telemetry:
    def __init__(self, execution_id: str, send: Callable[[dict], None]):
        self.execution_id = execution_id
        self.send = send
        self.started = monotonic()
        self.steps: list[StepRecord] = []
        self.model_calls = self.tool_calls = self.retries = 0

    def record(
        self, kind: str, node: str, action: str, status: str, message: str,
        *, url: str | None = None, error: str | None = None, duration: float = 0,
        result: ExecutionResult | None = None,
    ) -> None:
        step = StepRecord(
            execution_id=self.execution_id, event_type=kind, node_name=node,
            action=action, status=status, timestamp=utc_now(), duration_ms=duration,
            retry_count=self.retries, source_url=redact(url) if url else None,
            error_category=error, message=redact(message),
        )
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
        result = ExecutionResult(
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
