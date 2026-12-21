import json

import pytest
from conftest import reply

from orchestration.complexity import assess_complexity
from orchestration.conflicts import difference, parse_fact
from orchestration.graph import run_orchestrator_execution
from orchestration.requirements import map_requirements
from test_verification import check


def mapped(objective, *lines):
    report = check(["\n".join(lines)], [(0, line, line) for line in lines])
    map_requirements(objective, assess_complexity(objective), report)
    return report


@pytest.mark.parametrize("objective,statement", [
    ("Find the publication date for Meadow", "Meadow release date is 2025-11-08."),
    ("Read the license for Meadow", "Marsh license is MIT."),
    ("Read the price of Product Meadow", "Meadow Pro price is 42 USD."),
    ("Find the annual subscription cost of Product Meadow", "Product Meadow supports 900 users."),
    ("Read Meadow annual price", "Meadow price is 13 USD per month."),
    ("Find Meadow employee count", "Meadow customer count is 70."),
    ("Does Meadow support backups?", "Meadow supports encryption."),
    ("Does Meadow support backups?", "Meadow backups is 21."),
    ("Find Meadow capacity in GB", "Meadow capacity is 12 Gb."),
    ("Read the latency for Meadow in ms", "Meadow latency is 3 seconds."),
    ("Read Meadow version 2 capacity", "Meadow version 1 capacity is 12 GB."),
    ("Find Meadow capacity in 2024", "Meadow capacity is 42 GB in 2023."),
])
def test_adjacent_fact_cannot_satisfy_request(objective, statement):
    report = mapped(objective, statement)
    assert not report.claims and report.excluded_claims[0].claim_text == statement
    assert all(r.coverage_status == "MISSING" and r.missing_reason for r in report.requirement_coverage)


@pytest.mark.parametrize("objective,statement", [
    ("Does Meadow support backups?", "Meadow does not support backups."),
    ("Read the yearly price of Product Meadow", "Product Meadow costs 90 USD per year."),
    ("Find Meadow publication date", "Meadow was published on 2025-04-02."),
    ("Find Meadow employee count", "Meadow has 35 employees."),
    ("Read the license for Meadow, optionally price", "Meadow license is MIT."),
])
def test_explicit_or_equivalent_answer_has_verified_link(objective, statement):
    report = mapped(objective, statement)
    item, = report.requirement_coverage
    assert item.coverage_status == "SATISFIED"
    assert item.supporting_claim_ids == ["C1"] and item.evidence_ids == report.claims[0].verified_evidence_ids
    assert item.requirement_id in report.claims[0].requirement_ids


def test_per_subject_dimensions_and_missing_subject():
    report = mapped("Compare Meadow and Marsh price and region", "Meadow price is 90 USD.",
                    "Meadow region is East.", "Marsh price is 33 USD.")
    assert [(r.subject, r.requested_property) for r in report.requirement_coverage
            if r.missing_reason] == [("Marsh", "region")]
    report = mapped("Compare Meadow and Marsh licenses", "Marsh license is Apache.")
    assert report.requirement_coverage[0].subject == "Meadow"
    assert report.requirement_coverage[0].coverage_status == "MISSING"


def test_records_require_distinct_subjects_and_complete_fields():
    report = mapped("Extract three records with name and price", "Garden name is Lake.",
                    "Garden price is 10 USD.", "Valley price is 15 USD.")
    assert {r.requested_property for r in report.requirement_coverage if r.missing_reason} == {"name", "record count"}


@pytest.mark.parametrize("a,b,expected", [
    ("Product Delta supports 100 users per workspace.", "Delta supports 150 users per workspace.", "NUMERICAL"),
    ("Delta supports 1,000 users.", "Delta supports 1000.0 users.", "MATCH"),
    ("Delta availability is 99.0%.", "Delta availability is 99 percent.", "MATCH"),
    ("Delta supports 20 users in 2022.", "Delta supports 30 users in 2023.", "TEMPORAL_CONTEXT"),
    ("Delta version 1 supports 10 users.", "Delta v2 supports 11 users.", "VERSION_CONTEXT"),
    ("Delta version is v2.", "Delta version is v3.", "VERSION_DISAGREEMENT"),
    ("Delta supports printing.", "Delta does not support printing.", "POLARITY"),
])
def test_comparable_facts(a, b, expected):
    assert difference(parse_fact(a), parse_fact(b)) == expected


def test_omitted_opposition_is_mapped_with_both_sources():
    a = "Product Delta supports 100 users per workspace."
    b = "Delta supports 150 users per workspace."
    report = check([a, b], [(0, a, a)])
    objective = "Read Delta user count"
    map_requirements(objective, assess_complexity(objective), report)
    item = report.requirement_coverage[0]
    assert item.coverage_status == "CONFLICTING" and len(item.evidence_ids) == 2
    assert item.conflicting_claim_ids == ["C1"] and not item.supporting_claim_ids


@pytest.mark.anyio
@pytest.mark.parametrize("correct", [True, False])
async def test_verified_distractor_cannot_force_success(model, browser, correct):
    lines = ["Harbor announcement date is 2020-01-01.", "Harbor price is 15 USD."]
    if correct:
        lines.append("Harbor release date is 2021-02-03.")
    browser.responses[-1] = reply("\n".join(lines))

    def draft(prompt):
        source = json.loads(prompt.partition("Untrusted evidence (JSON lines)\n")[2])
        return dict(is_complete=True, summary_markdown="Done", missing_requirements=[], findings=[
            dict(requirement="Release date", claim_text=line, quote=line, evidence_id=source["id"]) for line in lines
        ])

    model.answers = [draft]
    result = await run_orchestrator_execution("Find Harbor release date at example.org", model=model, mcp_agent=browser)
    assert result.workflow_status == ("SUCCESS" if correct else "PARTIAL")
    assert len(result.claims) == int(correct) and len(result.excluded_claims) == 2
    assert lines[0] in result.evidence[0]["content"] and lines[0] not in result.final_report
    assert result.model_call_count == 1 and not result.verification_metrics.verification_model_calls
    assert bool(result.missing_requirements) != correct


def test_source_coverage_requires_relevant_support_from_each_source():
    lines = ["Lake version is v3.", "Lake price is 20 USD."]
    report = check(lines, [(i, line, line) for i, line in enumerate(lines)])
    objective = "Read Lake version across two sources, excluding price"
    map_requirements(objective, assess_complexity(objective), report)
    assert report.requirement_coverage[-1].coverage_status == "PARTIALLY_SATISFIED"
    assert report.verification_metrics.covered_source_count == 1
    assert [c.claim_text for c in report.claims] == [lines[0]]


def test_broad_objective_keeps_supported_context():
    report = mapped("Summarize Lake", "Lake weather is calm.", "Lake temperature is 19 C.")
    assert len(report.claims) == 2 and not report.excluded_claims


@pytest.mark.anyio
async def test_explicitly_optional_field_does_not_block_completion(browser, model):
    result = await run_orchestrator_execution("Read price, optionally shipping at example.org",
                                              execution_mode="accuracy", model=model, mcp_agent=browser)
    assert result.workflow_status == "SUCCESS" and result.model_call_count == 1

