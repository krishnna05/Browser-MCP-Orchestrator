"""Conservative decomposition of explicit read-only source requests."""

import re
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from .config import WorkflowConfig
from .router import Router
from .state import ExecutionType, Parallelism
from .tools import requires_review, target_urls, valid_url


class SourceTask(BaseModel):
    task_id: str
    original_index: int
    assigned_objective: str
    target_url: str | None
    required_information: list[str]
    dependencies: list[str] = Field(default_factory=list)
    eligibility_for_parallel_execution: bool


class ExecutionPlan(BaseModel):
    execution_id: str | None
    original_objective: str
    execution_type: ExecutionType
    decomposition_reason: str
    ordered_tasks: list[SourceTask]
    task_count: int
    planned_concurrency: int
    configured_concurrency_limit: int
    estimated_model_call_demand: int | None
    dependencies: list[str]
    warnings: list[str]


_URL = re.compile(r"""(?i)\bhttps?://[^\s"<>]+""")
_DEPENDENT = re.compile(
    r"(?i)\b(?:then|after|before|using the|based on|if|otherwise|follow|next|navigate to|"
    r"click|search|first open|from there|paste|copy|use|login|filter|redirect|session|"
    r"depending|subsequently|only when|result of|in order|one at a time|open first|"
    r"returned|obtained|pass (?:it|them)|fill|derived from|look up|enter|select|download|"
    r"and (?:go|navigate)|using (?:it|that|its(?! (?:documentation|manuals?|changelog|guides?|reports?|pages?)\b))|"
    r"with (?:that|those|its)|sequentially)\b"
)
_COLLECT = re.compile(
    r"(?i)\b(?:compare|contrast|find|show|extract|collect|retrieve|read|list|summari[sz]e|check|"
    r"verify|validate|review|cross-check|gather|fetch|report|identify|differences?)\b"
)


def equivalent_key(url: str) -> tuple:
    parsed = urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, parsed.hostname, port, parsed.path or "/", parsed.query, parsed.fragment


def plan_execution(
    objective: str, router: Router, limits: WorkflowConfig, preference: Parallelism = "auto",
    *, isolated: bool, execution_id: str | None = None, remaining_seconds: float | None = None,
    remaining_calls: int | None = None,
) -> ExecutionPlan:
    assessment = router.complexity
    tokens = [m[0].rstrip(".,;:!?)]}") for m in _URL.finditer(objective)]
    explicit = bool(tokens) and tokens == target_urls(objective) and all(map(valid_url, tokens))
    clean = _URL.sub(" ", objective)
    targets = {}
    if explicit:
        for index, url in enumerate(tokens):
            targets.setdefault(equivalent_key(url), (index, url))
    warnings, dependencies = [], []
    if explicit and len(tokens) > len(targets):
        warnings.append("Equivalent destinations share one snapshot and retain the full objective.")
    independent = False
    if requires_review(objective):
        reason = "Human review required before browser collection."
    elif _DEPENDENT.search(clean) or "dependent_steps" in assessment.detected_signals:
        reason = "Later steps may depend on earlier browser state."
        dependencies.append("Preserve the original order of browser operations.")
    elif len(targets) < 2:
        reason = "Fewer than two distinct explicit HTTP(S) destinations."
    elif not _COLLECT.search(clean) or assessment.estimated_source_count > len(targets):
        reason = "Ambiguous collection or additional destinations require sequential planning."
    else:
        independent = True
        reason = "Independent public sources can be collected before one combined assessment."

    tasks = []
    if independent:
        for index, url in targets.values():
            tasks.append(SourceTask(
                task_id=f"source-{index + 1}", original_index=index, target_url=url,
                assigned_objective=f"Capture {', '.join(assessment.requested_fields) or 'page text'} from {url}",
                required_information=assessment.requested_fields or ["Page text for the original objective"],
                eligibility_for_parallel_execution=True,
            ))
    else:
        tasks.append(SourceTask(
            task_id="task-1", original_index=0, assigned_objective=objective,
            target_url=tokens[0] if explicit else None, required_information=[objective],
            eligibility_for_parallel_execution=False,
        ))

    ceiling = min(limits.max_workers_per_run, limits.max_global_browser_sessions)
    count = min(len(tasks), limits.max_tasks_per_run)
    width = min(count, ceiling)
    if len(tasks) > count:
        warnings.append(f"Task limit permits {count} sources. Remaining sources will be skipped.")
    seconds = remaining_seconds if remaining_seconds is not None else limits.deadline
    calls = remaining_calls if remaining_calls is not None else router.registry.policy.max_model_calls
    if independent:
        if router.mode == "balanced" or assessment.complexity_level == "moderate":
            width = min(2, width)
        restrictions = [
            (preference == "sequential", "Sequential collection requested."),
            (not limits.parallel_enabled, "Parallel collection is disabled on this server."),
            (not isolated, "Independent browser isolation is unconfirmed."),
            (router.mode == "economy" and not limits.economy_parallel, "Economy policy prefers one session."),
            (width <= 1, "Server capacity allows one worker."),
            (seconds < 1 or calls < 1, "Insufficient budget for parallel collection and assessment."),
            (assessment.complexity_level == "simple" and preference == "auto" and router.mode == "auto",
             "Simple task defaults to sequential collection."),
        ]
        for blocked, explanation in restrictions:
            if blocked:
                width, reason = 1, explanation
                break
    if preference == "parallel" and width == 1:
        warnings.append(reason)
    return ExecutionPlan(
        execution_id=execution_id, original_objective=objective,
        execution_type="PARALLEL" if width > 1 else "SEQUENTIAL",
        decomposition_reason=reason, ordered_tasks=tasks, task_count=len(tasks),
        planned_concurrency=width, configured_concurrency_limit=ceiling,
        estimated_model_call_demand=1 if independent else None,
        dependencies=dependencies, warnings=warnings,
    )
