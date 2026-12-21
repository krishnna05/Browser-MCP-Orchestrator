"""Pooled counts, task-level summaries and matched, task-clustered comparisons."""

import math
import random
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from statistics import mean, median

from orchestration.cost import add


def ratio(n, d):
    return n / d if d else None


def wilson(n, d):
    if not d:
        return None
    z = 1.959963984540054
    p = n / d
    center = p + z * z / (2 * d)
    delta = z * math.sqrt((p * (1 - p) + z * z / (4 * d)) / d)
    return [max(0, (center - delta) / (1 + z*z/d)), min(1, (center + delta) / (1 + z*z/d))]


def distribution(values):
    known = sorted(v for v in values if v is not None)
    n = len(known)
    return dict(samples=n, missing=len(values) - n, mean=mean(known) if n else None,
                median=median(known) if n else None, p95=known[math.ceil(.95*n)-1] if n else None,
                min=min(known, default=None), max=max(known, default=None))


def groups(rows, field):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[field]].append(row)
    return buckets


def quality(rows):
    total = lambda key: sum(r[key] for r in rows)
    tp, predicted, expected = total("correct_facts"), total("published_claims"), total("required_facts")
    structured = [r for r in rows if r["structured"]]
    conflicts = total("correct_conflicts")
    return {
        "factual_precision": ratio(tp, predicted), "factual_recall": ratio(tp, expected),
        "factual_f1": ratio(2*tp, predicted + expected),
        "structured_f1": ratio(2*sum(r["correct_facts"] for r in structured),
                               sum(r["published_claims"] + r["required_facts"] for r in structured)),
        "citation_correctness": ratio(total("valid_associations"), total("associations")),
        "citation_completeness": ratio(total("cited_claims"), predicted),
        "unsupported_claim_rate": ratio(total("unsupported"), predicted - total("unassessable_claims")),
        "conflict_precision": ratio(conflicts, total("detected_conflicts")),
        "conflict_recall": ratio(conflicts, total("required_conflicts")),
        "conflict_f1": ratio(2*conflicts, total("detected_conflicts") + total("required_conflicts")),
        "abstention_accuracy": ratio(sum(r["abstained"] and r["abstention_expected"] for r in rows),
                                     total("abstention_expected")),
        "requirement_coverage": ratio(total("satisfied"), total("required")),
    }


def summary(rows, applicable=None):
    n = len(rows)
    tasks = groups(rows, "task_id")
    correct = sum(r["correct"] for r in rows)
    completed = sum(r["status"] == "SUCCESS" for r in rows)
    false = sum("false_success" in r["errors"] for r in rows)
    costs = [Decimal(r["cost"]) for r in rows if r["cost"] is not None]
    subtotal = add(Decimal(r["subtotal"]) for r in rows if r["subtotal"] is not None)
    with localcontext() as ctx:
        ctx.prec = 40
        per_success = str(add(costs) / correct) if len(costs) == n and correct else None
    data = dict(
        applicable=applicable if applicable is not None else n, attempted=n, unique_tasks=len(tasks),
        scored=sum(r["assessable"] for r in rows), correct=correct, workflow_success=completed,
        false_success=false, task_success_rate=ratio(correct, n), workflow_completion_rate=ratio(completed, n),
        false_success_rate=ratio(false, completed),
        unassessed_success=sum(not r["assessable"] and r["status"] == "SUCCESS" for r in rows),
        failed=sum(r["status"] in ("FAILED", "HARNESS_ERROR") for r in rows),
        incomplete=sum(r["status"] in ("PARTIAL", "HUMAN_REVIEW_REQUIRED", "BUDGET_EXCEEDED") for r in rows),
        timeouts=sum(r["timeout"] for r in rows), outcomes=dict(Counter(r["status"] for r in rows)),
        failures=dict(Counter(e for r in rows for e in r["errors"])),
        cost_states=dict(Counter(r["cost_status"] for r in rows)),
        known_cost_coverage=ratio(len(costs), n), known_subtotal_usd=str(subtotal) if subtotal is not None else None,
        cost_per_success_usd=per_success,
        warning="Small sample. Descriptive only." if len(tasks) < 30 else "Controlled fixtures only.",
        micro=quality(rows),
    )
    calls = [c for r in rows for c in r.get("invocations", [])]
    if calls:
        data["inference"] = dict(
            attempts=len(calls), duration_ms=distribution([c["duration_ms"] for c in calls]),
            outcomes=dict(Counter(c["status"] for c in calls)),
            parsing=dict(Counter(c.get("parse_status", "unrecorded") for c in calls)),
            unknown_spend_attempts=sum(c["estimated_cost_usd"] is None for c in calls),
            retries=sum(c["retry"] for c in calls), fallbacks=sum(c["fallback"] for c in calls),
        )
    if len(tasks) == n:
        data["wilson95"] = dict(task_success=wilson(correct, n), workflow_completion=wilson(completed, n),
                                false_success=wilson(false, completed))
    else:
        data["wilson95"] = None
    per_task = [quality(group) for group in tasks.values()]
    data["macro"] = {}
    for key in data["micro"]:
        values = [q[key] for q in per_task if q[key] is not None]
        data["macro"][key] = dict(mean=mean(values) if values else None, tasks=len(values), missing=len(tasks)-len(values))
    data["timings"] = {}
    for field in ("duration_ms", "collection_ms", "verification_ms", "peak_workers"):
        data["timings"][field] = distribution([row[field] for row in rows])
    data["totals"] = {}
    for field in ("model_calls", "tool_calls", "retries", "fallbacks", "escalations", "worker_failures",
                  "input_tokens", "output_tokens", "total_tokens", "candidate_claims", "candidate_supported",
                  "published_claims", "published_supported", "unassessable_claims", "unsupported", "correct_facts",
                  "required_facts", "associations", "valid_associations", "required", "satisfied",
                  "required_conflicts", "correct_conflicts", "detected_conflicts"):
        values = [r[field] for r in rows if r[field] is not None]
        data["totals"][field] = dict(known_sum=sum(values) if values else None, missing=n-len(values))
    data["verification_analysis"] = dict(
        paired_drafts=sum(r["candidate_claims"] > 0 for r in rows),
        candidate_supported=sum(r["candidate_supported"] for r in rows),
        candidate_unsupported=sum(r["candidate_claims"] - r["candidate_supported"] for r in rows),
        published_supported=sum(r["published_supported"] for r in rows),
        published_unsupported=sum(r["unsupported"] for r in rows),
        published_unassessable=sum(r["unassessable_claims"] for r in rows),
        overhead_ms=distribution([r["verification_ms"] for r in rows if r["candidate_claims"]]),
    )
    return data


def paired(rows, left, right, seed):
    by_id = {(r["task_id"], r["repetition"]): r for r in rows if r["profile"] == left}
    pairs = [(by_id[(r["task_id"], r["repetition"])], r) for r in rows if r["profile"] == right
             and (r["task_id"], r["repetition"]) in by_id]
    if not pairs:
        return None
    comparable = [(a, b) for a, b in pairs if not a["timeout"] and not b["timeout"]
                  and a["status"] == b["status"] == "SUCCESS"]
    parallel = [(a, b) for a, b in comparable if a["execution_type"] == "SEQUENTIAL"
                and b["execution_type"] == "PARALLEL" and a["collection_ms"] and b["collection_ms"]]
    complete = [(a, b) for a, b in pairs if a["cost"] is not None and b["cost"] is not None
                and a["price_version"] == b["price_version"]]
    calls = [(a, b) for a, b in pairs if a["model_calls"] is not None and b["model_calls"] is not None]
    baseline = sum(a["model_calls"] for a, b in calls)
    base_cost = add(Decimal(a["cost"]) for a, b in complete)
    with localcontext() as ctx:
        ctx.prec = 40
        savings = str((base_cost - add(Decimal(b["cost"]) for a, b in complete)) / base_cost) if base_cost else None
    differences = defaultdict(list)
    for a, b in comparable:
        differences[a["task_id"]].append(b["duration_ms"] - a["duration_ms"])
    deltas = [mean(v) for v in differences.values()]
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(1000)) if len(deltas) >= 2 else []
    return dict(
        baseline=left, variant=right, pairs=len(pairs), latency_pairs=len(comparable),
        excluded_latency_pairs=len(pairs)-len(comparable), task_latency_delta_ms=distribution(deltas),
        bootstrap95_ms=[samples[24], samples[974]] if samples else None,
        collection_pairs=len(parallel), collection_speedup=ratio(sum(a["collection_ms"] for a, b in parallel),
                                                               sum(b["collection_ms"] for a, b in parallel)),
        model_pairs=len(calls), model_call_reduction=ratio(baseline-sum(b["model_calls"] for a, b in calls), baseline),
        cost_pairs=len(complete), estimated_cost_reduction=savings,
        lost_correct=sum(a["correct"] and not b["correct"] for a, b in pairs),
        gained_correct=sum(b["correct"] and not a["correct"] for a, b in pairs),
    )


def analyze(rows, manifest):
    stats = {}
    for profile, trials in groups(rows, "profile").items():
        entry = summary(trials, manifest["planned"][profile])
        entry["categories"] = {k: summary(v) for k, v in groups(trials, "category").items()}
        stats[profile] = entry
    comparisons = [paired(rows, "fixed_sequential", "adaptive_sequential", manifest["seed"]),
                   paired(rows, "adaptive_sequential", "adaptive_parallel", manifest["seed"])]
    return dict(profiles=stats, comparisons=[p for p in comparisons if p])
