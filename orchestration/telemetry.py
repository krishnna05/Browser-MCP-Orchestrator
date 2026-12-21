"""Per-execution event history and terminal result assembly."""

import asyncio
import re
from collections.abc import Callable
from time import monotonic

from .cost import CostPolicy, CostSummary, Ledger
from .pricing import Prices
from .router import Mode
from .state import AgentState, ExecutionResult, ModelUsage, StepRecord, Verification, WorkerResult, WorkflowStatus, utc_now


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


def report_sections(report: Verification) -> list[str]:
    numbers = {c.evidence_id: c.number for c in report.citations}

    def references(ids):
        return " ".join(f"[{numbers[key]}]" for key in ids if key in numbers)

    sections = [report.verification_summary]
    schedule = report.interview_brief
    if schedule:
        sections.append(f"{schedule.day} · {schedule.overlap_minutes} minutes of shared office hours.")
        for option in schedule.options:
            sections.append(f"{option.plan_id.title()} · London {option.london_first} with Bengaluru "
                            f"({option.bengaluru} local), London {option.london_second} with New York "
                            f"({option.new_york} local). Break of {option.gap_minutes} minutes.")
        if schedule.choice:
            sections.extend([f"Groq recommends {schedule.choice.plan_id}. {schedule.choice.rationale}",
                             "Draft invitation · Nothing sent or booked", schedule.draft])
    brief = report.support_brief
    if brief:
        sections.append(f"Support pilot estimates for 100,000 tickets/month. Cap USD {brief.spending_cap} after reserve.")
        for row in brief.options:
            label = "eligible" if row.eligible else "over cap"
            sections.append(f"120B queues: {row.queues} ({row.large_percent}%). USD {row.monthly_usd}/month, {label}.")
        if brief.proposal:
            selected = next(row for row in brief.options if row.plan_id == brief.proposal.plan_id)
            sections.extend([f"Groq proposal for 120B: {selected.queues}. {brief.proposal.rationale}",
                             f"Proposed quality test: {brief.proposal.quality_gate}"])
    groups = {}
    for claim in report.claims:
        if claim.verification_status == "SUPPORTED":
            title = {"INFERENCE": "Supported interpretations", "ATTRIBUTED_STATEMENT": "Source statements"}.get(
                claim.claim_type, "Verified findings",
            )
            text = " ".join(claim.claim_text.split())
            groups.setdefault(title, []).append(f"- {text} {references(claim.verified_evidence_ids)}")
        else:
            groups.setdefault("Incomplete or disputed findings", []).append(
                f"- {claim.claim_id} · {claim.verification_status} · {claim.verification_reason}"
            )
    for conflict in report.conflicts:
        lines = groups.setdefault("Source comparisons", [])
        lines.append(f"- {conflict.explanation} {references(conflict.evidence_ids)}")
        for text, key in zip(conflict.reported_values, conflict.evidence_ids):
            lines.append(f'  “{text}” {references([key])}')
    if report.citations:
        groups["Sources"] = [f"[{c.number}] {c.source_url} · {c.evidence_id}" for c in report.citations]
    if report.verification_limitations:
        groups["Verification limitations"] = report.verification_limitations
    return sections + [title + "\n" + "\n".join(lines) for title, lines in groups.items()]


class Telemetry:
    def __init__(self, execution_id: str, send: Callable[[dict], None], mode: Mode = "auto"):
        self.mode = mode
        self.execution_id = execution_id
        self.send = send
        self.started = monotonic()
        self.steps: list[StepRecord] = []
        self.model_calls = self.tool_calls = self.retries = 0
        self.root = self
        self.ledger = Ledger(execution_id, Prices(), CostPolicy())
        self.recorder = None
        self.worker: WorkerResult | None = None
        self.collection: dict = {}
        self.verification = Verification()
        self.verification_batches = 0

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

        if kind == "model" and details and "invocation_id" in details:
            self._account(node, status, duration, details)

    def _account(self, node: str, status: str, duration: float, details: dict) -> None:
        ledger = self.root.ledger
        budget = ledger.budget
        previous = len(budget.warnings)
        call = ledger.settle(
            details["invocation_id"], status=status, duration_ms=duration,
            worker_id=self.worker.worker_id if self.worker else None, agent_role=node,
            invocation_purpose="verification" if details.get("verification") else node,
            fallback=bool(details.get("fallback_category")),
            **{k: details.get(k) for k in (
                "provider", "model", "started_at", "input_tokens", "output_tokens", "cached_tokens",
                "total_tokens", "retry", "fallback_category", "escalation_level",
            )},
        )
        budget.remaining_model_calls = budget.max_model_calls - self.root.model_calls
        self.record("model_usage_recorded", node, "usage", status, "Model attempt recorded.",
                    details=call.model_dump(mode="json", exclude={"pricing_snapshot"}))
        self.record("cost_updated", node, "estimate", "running", "Updated model cost estimate.",
                    details={"cost_summary": ledger.summary().model_dump(mode="json"),
                             "budget_summary": budget.model_dump(mode="json"),
                             "model_usage": usage_summary(self.root.steps).model_dump()})
        for warning in budget.warnings[previous:]:
            self.record("budget_warning", node, "estimate", "warning", warning)

    async def persist(self, operation: str, *args) -> bool:
        if self.recorder is None:
            return False
        try:
            await getattr(self.recorder, operation)(*args)
            return True
        except Exception:
            self.record("persistence_warning", "system", operation, "warning",
                        "Local history write unavailable.", error="storage")
            return False

    async def checkpoint(self, key: str) -> None:
        if key in self.ledger.calls:
            await self.persist("checkpoint", self.ledger.calls[key])

    def finish(self, state: AgentState, *, emit: bool = True) -> ExecutionResult:
        status = state["workflow_status"] or WorkflowStatus.FAILED
        reason = state["termination_reason"] or "Workflow ended without a decision."
        missing = state["missing_requirements"]
        if status != WorkflowStatus.SUCCESS and not missing:
            missing = [state["objective"] or "A nonempty objective"]
        metrics = self.verification.verification_metrics
        if not self.verification.claims:
            metrics.unique_source_count = len({e["source_url"] for e in state["evidence"]
                                              if e["content_type"] == "text"})
        sections = [f"### {status.value}", reason]
        if self.verification.claims:
            sections.extend(report_sections(self.verification))
        if missing:
            gaps = [" ".join(re.sub(r"\[\s*\d+\s*\]", "", item).split()) for item in missing]
            sections.append("Still needed\n" + "\n".join(f"- {item}" for item in gaps))
        if state["evidence"] and not self.verification.citations:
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
        if self.verification.claims:
            self.record("report_generated", "system", "report", "completed", "Evidence report assembled.")
        budget = self.ledger.budget
        budget.remaining_model_calls = budget.max_model_calls - self.model_calls
        if status == WorkflowStatus.BUDGET_EXCEEDED:
            budget.stop_cause = {"deadline": "EXECUTION_DEADLINE", "model_budget": "MODEL_CALL_LIMIT"}.get(
                state["error_category"], budget.stop_cause or (state["error_category"] or "budget").upper(),
            )
        cost = self.ledger.summary()
        if self.model_calls != len(self.ledger.calls):
            cost = CostSummary(cost_status="UNKNOWN", estimated_cost_usd=None, known_cost_subtotal_usd=None)
        result = ExecutionResult(
            cost_summary=cost, budget_summary=budget, invocations=list(self.ledger.calls.values()),
            **self.verification.model_dump(), **self.collection, complexity=complexity, model_usage=usage_summary(self.steps),
            strategy=routing.get("strategy"), execution_mode=self.mode,
            execution_id=self.execution_id, objective=state["objective"], workflow_status=status,
            final_report=redact("\n\n".join(sections)), termination_reason=reason,
            completed_requirements=state["completed_requirements"], missing_requirements=missing,
            iteration_count=state["iteration_count"], model_call_count=self.model_calls,
            tool_call_count=self.tool_calls, retry_count=self.retries, started_at=state["started_at"],
            finished_at=utc_now(), duration_ms=elapsed_ms(self.started),
            evidence=state["evidence"], execution_steps=self.steps,
        )
        if emit:
            self.terminal(result, state)
        return result

    def terminal(self, result: ExecutionResult, state: AgentState) -> None:
        self.record("terminal", "system", "finish", result.workflow_status.value, result.termination_reason,
                    error=state["error_category"], duration=result.duration_ms, result=result)

    async def finalize(self, state: AgentState) -> ExecutionResult:
        result = self.finish(state, emit=False)
        if self.recorder is not None:
            try:
                stored = await self.persist("finish", result, state["error_category"])
            except asyncio.CancelledError:
                await self.persist("cancel", result)
                raise
            result.history_available = stored
            result.persistence_status = "RECORDED" if stored else "FAILED"
            if stored:
                self.record("execution_persisted", "system", "finish", "completed", "Local history recorded.")
            result.execution_steps = self.steps
        self.terminal(result, state)
        return result
