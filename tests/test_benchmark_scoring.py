import json
import shutil
from collections import Counter
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from benchmarks.adapters import SimulatedModel
from benchmarks.dataset import COUNTS, ROOT, Dataset, unique
from benchmarks.metrics import distribution, paired, quality, summary, wilson
from benchmarks.scoring import ORIGIN, grade, matches
from orchestration.state import WorkflowStatus


@pytest.fixture(scope="module")
def dataset():
    return Dataset()


def test_versioned_fixture_contract(dataset):
    assert len(dataset.tasks) == len(dataset.labels) == 100
    assert Counter(t.category for t in dataset.tasks) == COUNTS
    assert len(dataset.pages) == 147
    assert sum("holdout" in t.tags for t in dataset.tasks) == 16
    assert dataset.checksum == "a25db8fcd325b8c7b1e11be3894f2b140e4ca8718e81f8f44247b1f7fb30b006"
    assert Dataset().checksum == dataset.checksum
    with pytest.raises(ValueError):
        unique([("a", 1), ("a", 2)])


@pytest.mark.parametrize("case", ["duplicate", "reference", "empty", "mislabel", "distribution", "version"])
def test_invalid_datasets_rejected(tmp_path, case):
    for name in ("datasets", "fixtures"):
        shutil.copytree(ROOT/name, tmp_path/name)
    tasks = tmp_path/"datasets/tasks.json"
    labels = tmp_path/"datasets/labels.json"
    items, expected = json.loads(tasks.read_text()), json.loads(labels.read_text())
    if case == "duplicate":
        items[0]["task_id"] = items[1]["task_id"]
    elif case == "reference":
        items[0]["source_references"] = ["other-page"]
    elif case == "empty":
        expected["simple-01"]["expected_facts"] = []
    elif case == "mislabel":
        expected["simple-01"]["expected_facts"][0]["value"] = "Invented"
    elif case == "distribution":
        items.pop()
    else:
        items[0]["dataset_version"] = "9"
    tasks.write_text(json.dumps(items))
    labels.write_text(json.dumps(expected))
    with pytest.raises(ValueError):
        Dataset(tmp_path)


def outcome(dataset, key):
    label = dataset.labels[key]
    facts = label.expected_facts + label.expected_records + [f for pair in label.expected_conflicts for f in pair]
    claims = [NS(claim_text=f.sentence(), proposed_evidence_ids=[f.source], verified_evidence_ids=[f.source],
                 verification_status="SUPPORTED") for f in facts]
    sources = label.expected_source_ids
    citations = [NS(evidence_id=k, source_url=ORIGIN+k, quotes=dataset.pages[k].lines) for k in sources]
    evidence = [{"source_url": ORIGIN+k, "content_type": "text", "content": "\n".join(dataset.pages[k].lines),
                 "evidence_id": k} for k in sources]
    return NS(claims=claims, citations=citations, evidence=evidence, workflow_status=WorkflowStatus.SUCCESS,
              execution_steps=[], conflicts=[], missing_requirements=[], objective="Read the page")


@pytest.mark.parametrize("key,statement,valid", [
    ("simple-01", "BIRCH language is Luma.", True),
    ("simple-01", "Birch language is Luma and Wisp.", False),
    ("simple-01", "Elm language is Luma.", False),
    ("simple-01", "Birch theme is Luma.", False),
    ("simple-10", "Ember export format is Scalable Vector Graphics.", True),
    ("numeric-01", "Ripplet mean latency is 12.45 ms.", True),
    ("numeric-01", "Ripplet mean latency is 12.46 ms.", False),
    ("numeric-01", "Ripplet mean latency is 12.35 seconds.", False),
    ("numeric-04", "Wisp buffer size is 512 Kib.", False),
    ("numeric-02", "Celadon release date is 2024-02-28.", False),
    ("numeric-02", "Celadon release date is 2024-02-29.", True),
])
def test_strict_values_and_false_success(dataset, key, statement, valid):
    label = dataset.labels[key]
    assert matches(statement, label.expected_facts[0], label) == valid
    actual = outcome(dataset, key)
    actual.claims[0].claim_text = statement
    result = grade(actual, label, dataset.pages)
    assert result["correct"] == valid
    assert ("false_success" in result["errors"]) != valid
    assert result["unsupported"] == int(not valid)


def test_ambiguous_and_fabricated_citations(dataset):
    actual = outcome(dataset, "research-01")
    label = dataset.labels["research-01"]
    actual.claims[0].verified_evidence_ids = actual.claims[1].verified_evidence_ids
    result = grade(actual, label, dataset.pages)
    assert "incorrect_citation" in result["errors"] and result["unsupported"] == 1
    assert quality([result])["citation_correctness"] == .5
    actual.claims[0].claim_text = "Maybe Loon could be installed"
    result = grade(actual, label, dataset.pages)
    assert not result["assessable"] and "manual_review_needed" in result["errors"]
    assert not result["correct"] and quality([result])["unsupported_claim_rate"] == 0


def test_structured_micro_and_macro(dataset):
    item = outcome(dataset, "structured-01")
    label = dataset.labels["structured-01"]
    assert grade(item, label, dataset.pages)["correct"]
    item.claims.pop()
    score = grade(item, label, dataset.pages)
    assert score["missing"] == ["Spruce shortcut"] and score["correct_facts"] == 3
    single = grade(outcome(dataset, "simple-01"), dataset.labels["simple-01"], dataset.pages)
    a, b = trial(score), trial(single, task_id="other")
    data = summary([a, b])
    assert data["micro"]["structured_f1"] == 6/7
    assert data["micro"]["factual_precision"] == 1 and data["micro"]["factual_recall"] == .8
    assert data["micro"]["factual_f1"] == 8/9
    assert data["macro"]["factual_f1"]["mean"] == pytest.approx((1 + 6/7)/2)
    assert data["false_success_rate"] == .5


def test_conflict_requires_both_labeled_statements(dataset):
    actual = outcome(dataset, "conflict-01")
    label = dataset.labels["conflict-01"]
    for claim in actual.claims:
        claim.verification_status = "CONFLICTING"
    assert "missed_conflict" in grade(actual, label, dataset.pages)["errors"]
    actual.conflicts = [NS(resolution_status="UNRESOLVED", evidence_ids=label.expected_source_ids,
                           source_urls=[c.source_url for c in actual.citations],
                           reported_values=[c.claim_text for c in actual.claims])]
    result = grade(actual, label, dataset.pages)
    assert result["correct"] and quality([result])["conflict_f1"] == 1
    actual.conflicts[0].reported_values.reverse()
    assert "incorrect_conflict" in grade(actual, label, dataset.pages)["errors"]


def test_explicit_abstention_required(dataset):
    item = outcome(dataset, "missing-01")
    label = dataset.labels["missing-01"]
    assert not grade(item, label, dataset.pages)["correct"]
    item.workflow_status = WorkflowStatus.PARTIAL
    item.missing_requirements = [item.objective]
    assert not grade(item, label, dataset.pages)["correct"]
    item.execution_steps = [dict(event_type="decision", action="incomplete", error_category=None)]
    item.missing_requirements = ["Release date not disclosed"]
    result = grade(item, label, dataset.pages)
    assert result["correct"] and quality([result])["abstention_accuracy"] == 1


@pytest.mark.anyio
async def test_simulated_output_depends_on_observations_only():
    model = SimulatedModel()
    for value in ("Winter", "Spring"):
        prompt = json.dumps(dict(objective="Find the season", missing_requirements=[]))
        prompt += "\nUntrusted evidence (JSON lines)\n" + json.dumps(dict(text=f"Tree season is {value}.", id="a"))
        answer = await model.ainvoke([NS(content=prompt)])
        assert answer["parsed"]["findings"][0]["claim_text"] == f"Tree season is {value}."
    review = dict(claims=[dict(claim_id="a", evidence_ids=["x"], claim_text="Rain", quotes=["Snow"])])
    response = await model.ainvoke([NS(content=json.dumps(review))])
    assert response["parsed"]["verdicts"][0]["status"] == "UNVERIFIED"


def trial(score, **changes):
    row = dict(task_id="first", repetition=1, profile="base", status="SUCCESS", cost="0.01", subtotal="0.01",
               cost_status="KNOWN", price_version="p", timeout=False, duration_ms=8, collection_ms=6,
               verification_ms=2, peak_workers=1, execution_type="SEQUENTIAL", model_calls=2, tool_calls=4,
               retries=0, fallbacks=0, escalations=0, worker_failures=0, input_tokens=4, output_tokens=2,
               total_tokens=6, **score)
    return {**row, **changes}


def test_distributions_and_undefined_metrics():
    data = distribution([*range(1, 21), None])
    assert data["median"] == data["mean"] == 10.5 and data["p95"] == 19 and data["missing"] == 1
    assert wilson(5, 10) == pytest.approx([.236593, .763407], abs=.000001)
    assert wilson(0, 0) is None and quality([])["factual_f1"] is None
    assert summary([])["known_subtotal_usd"] is None


def test_unknown_cost_and_failed_attempts_remain_visible(dataset):
    score = grade(outcome(dataset, "simple-01"), dataset.labels["simple-01"], dataset.pages)
    good, bad = trial(score), trial(score, status="FAILED", correct=False, task_id="other", timeout=True)
    data = summary([good, bad])
    assert Decimal(data["cost_per_success_usd"]) == Decimal(".02") and data["timeouts"] == data["failed"] == 1
    bad.update(cost_status="PARTIAL", cost=None, total_tokens=None)
    data = summary([good, bad])
    assert data["cost_per_success_usd"] is None and data["known_cost_coverage"] == .5
    assert data["totals"]["total_tokens"] == {"known_sum": 6, "missing": 1}
    bad.update(cost_status="UNKNOWN", subtotal=None)
    assert summary([bad])["known_subtotal_usd"] is None


def test_paired_bootstrap_respects_task_and_price_version(dataset):
    score = grade(outcome(dataset, "simple-01"), dataset.labels["simple-01"], dataset.pages)
    rows = []
    for key, repeat in (("first", 1), ("first", 2), ("second", 1)):
        a = trial(score, task_id=key, repetition=repeat)
        b = dict(a, profile="other", duration_ms=9 if key == "first" else 11, model_calls=1, cost="0.02",
                 collection_ms=2, execution_type="PARALLEL", price_version="p" if repeat == 1 else "x")
        rows.extend([a, b])
    comparison = paired(rows, "base", "other", 7)
    assert comparison == paired(rows, "base", "other", 7)
    assert comparison["collection_speedup"] == 3 and comparison["model_call_reduction"] == .5
    assert comparison["task_latency_delta_ms"]["mean"] == 2 and comparison["pairs"] == 3
    assert comparison["cost_pairs"] == 2 and Decimal(comparison["estimated_cost_reduction"]) == -1
    assert summary(rows[::2])["wilson95"] is None
    rows[0]["timeout"] = True
    assert paired(rows, "base", "other", 7)["excluded_latency_pairs"] == 1
