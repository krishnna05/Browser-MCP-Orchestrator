"""UTC execution cohorts. All financial aggregates use stored Decimal strings."""

from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from math import ceil
from statistics import mean, median

from orchestration.cost import add
from orchestration.state import WorkflowStatus


def amount(row, key="known_cost_subtotal_usd"):
    value = row.get(key)
    return Decimal(value) if value is not None else None


def money(value):
    return None if value is None else format(value, "f")


class Usage:
    """Fold a cursor one row at a time without retaining every price snapshot."""

    fields = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens")

    def __init__(self):
        self.counts = Counter()
        self.tokens = Counter()
        self.fallbacks = Counter()
        self.cost = self.review_cost = None
        self.duration = 0.0

    def record(self, call):
        counts = self.counts
        counts["calls"] += 1
        counts[call["status"]] += 1
        counts["retry"] += call["retry"]
        counts["incomplete"] += call["cost_status"] != "KNOWN"
        counts["unknown"] += any(call[k] is None for k in self.fields[:3])
        for field in self.fields:
            if call[field] is not None:
                counts[field] += 1
                self.tokens[field] += call[field]
        if call["fallback"]:
            self.fallbacks[call["fallback_category"]] += 1
        self.duration += call["duration_ms"]
        cost = amount(call)
        self.cost = add((self.cost, cost))
        if call["invocation_purpose"] == "verification":
            counts["review"] += 1
            self.review_cost = add((self.review_cost, cost))

    def summary(self):
        c = self.counts
        result = {}
        for field in self.fields:
            known = self.tokens[field] if c[field] else None
            result[field] = known if c[field] == c["calls"] else None
            result["known_" + field] = known
        return dict(
            **result, invocation_count=c["calls"], known_cost_subtotal_usd=money(self.cost),
            unknown_usage_count=c["unknown"], incomplete_cost_calls=c["incomplete"],
            successful_calls=c["success"], failed_calls=c["failure"], cancelled_calls=c["cancelled"],
            fallback_count=sum(self.fallbacks.values()), retry_count=c["retry"],
        )


def breakdown(calls, dimension):
    groups = defaultdict(Usage)
    for call in calls:
        key = (call["provider"], call["model"]) if dimension == "models" else call["invocation_purpose"]
        groups[key].record(call)
    rows = []
    for key, group in sorted(groups.items()):
        label = dict(provider=key[0], model=key[1]) if dimension == "models" else dict(role=key)
        rows.append(dict(**label, **group.summary(), duration_ms=group.duration,
                         average_duration_ms=group.duration / group.counts["calls"]))
    return rows


def cohort(runs):
    outcomes = Counter(r["workflow_status"] for r in runs)
    durations = sorted(r["duration_ms"] for r in runs if r.get("duration_ms") is not None)
    collection = [r["collection_duration_ms"] for r in runs if r.get("collection_duration_ms") is not None]
    return dict(
        total_executions=len(runs), successful_executions=outcomes["SUCCESS"],
        completion_rate=outcomes["SUCCESS"] / len(runs) if runs else None,
        duration_samples=len(durations), average_duration_ms=mean(durations) if durations else None,
        median_duration_ms=median(durations) if durations else None,
        p95_duration_ms=durations[ceil(0.95 * len(durations)) - 1] if durations else None,
        collection_samples=len(collection), average_collection_ms=mean(collection) if collection else None,
    )


def aggregate(name, runs, calls):
    if name in ("models", "agents"):
        return breakdown(calls, name)
    if name in ("strategies", "trends"):
        rows = []
        for dimension in (("strategy", "execution_type") if name == "strategies" else ("date",)):
            groups = defaultdict(list)
            for r in runs:
                key = r["started_at"][:10] if dimension == "date" else r[dimension] or "unassigned"
                groups[key].append(r)
            for key, group in sorted(groups.items()):
                rows.append(dict(dimension=dimension, label=key, **cohort(group)))
        return rows

    lifecycle = Counter(r["lifecycle"] for r in runs)
    outcomes = Counter(r["workflow_status"] for r in runs)
    statuses = Counter(r.get("cost_summary", {}).get("cost_status", "UNKNOWN") for r in runs)
    known = [amount(r["cost_summary"], "estimated_cost_usd") for r in runs
             if r.get("cost_summary", {}).get("cost_status") in {"KNOWN", "NOT_APPLICABLE"}]
    usage = Usage()
    for call in calls:
        usage.record(call)
    subtotal, review_cost = usage.cost, usage.review_cost
    if not usage.counts["calls"] and known:
        usage.cost = Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 40
        average = money(add(known) / len(known)) if known else None
        share = money(review_cost / subtotal) if subtotal and review_cost is not None else None
    metrics = [r["verification_metrics"] for r in runs if "verification_metrics" in r]
    return dict(
        **cohort(runs), **usage.summary(),
        outcomes={s.value: outcomes[s.value] for s in WorkflowStatus},
        partial_executions=outcomes["PARTIAL"], failed_executions=outcomes["FAILED"],
        budget_exceeded_executions=outcomes["BUDGET_EXCEEDED"], human_review_executions=outcomes["HUMAN_REVIEW_REQUIRED"],
        cancelled_executions=lifecycle["CANCELLED"], interrupted_executions=lifecycle["INTERRUPTED"],
        active_executions=lifecycle["STARTED"] + lifecycle["RUNNING"],
        unknown_cost_executions=statuses["UNKNOWN"], partial_cost_executions=statuses["PARTIAL"],
        known_cost_samples=len(known), average_known_cost_usd=average,
        verification=dict(
            samples=len(metrics), model_calls=usage.counts["review"], known_spending_share=share,
            **{field: sum(m[field] for m in metrics) for field in
               ("total_claims", "supported_claims", "unresolved_conflicts", "verification_duration_ms")},
        ),
        fallback_categories=dict(usage.fallbacks),
    )
