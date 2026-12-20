import json

import pytest
from conftest import Model, evaluation, reply
from pydantic import ValidationError

from orchestration.citations import original_quote, resolve
from orchestration.config import WorkflowConfig
from orchestration.evidence import collect
from orchestration.graph import run_orchestrator_execution
from orchestration.state import EvaluatorDecision, Finding, create_initial_state
from orchestration.verification import assess, split_claims


def document_state(*texts):
    state = create_initial_state("Compare the sources")
    for i, text in enumerate(texts):
        url = f"https://source{i}.example.org"
        records = collect(state["evidence"], url, "snapshot", text, state["objective"], WorkflowConfig())
        records[-1]["metadata"].update(execution_id=state["execution_id"], confirmed_url=url)
        state["evidence"] = records
    return state


def check(texts, examples):
    state = document_state(*texts)
    decision = EvaluatorDecision(is_complete=True, summary_markdown="Unused", missing_requirements=[],
                                 findings=[Finding(requirement="Check", claim_text=claim,
                                                   evidence_id=state["evidence"][i]["evidence_id"], quote=quote)
                                           for i, claim, quote in examples])
    visible = {e["evidence_id"]: e["content"] for e in state["evidence"]}
    return assess(decision, state, visible, len(texts))


@pytest.mark.parametrize("quote,valid", [
    ("Café “Pro” costs −15.5% per year.", True),
    ('Cafe\u0301 "Pro"   costs\n−15.5% per year.', True),
    ('Café "Pro" costs 15.5% per year.', False), ("15.5%", False),
    ("−15", False), ("5%", False), ("monthly", False),
])
def test_conservative_quote_matching(quote, valid):
    source = "Café “Pro” costs  −15.5%\nper year."
    match = original_quote(source, quote)
    assert bool(match) is valid
    if valid:
        assert match[0] == source


@pytest.mark.parametrize("invalid", ["unknown", "foreign", "url", "binary", "unconfirmed", "invisible", "invented"])
def test_bad_citation_cannot_resolve(invalid):
    state = document_state("A real statement.")
    record, = state["evidence"]
    key = record["evidence_id"]
    finding = Finding(requirement="Fact", quote=record["content"], evidence_id=key)
    visible = {key: record["content"]}
    if invalid == "unknown":
        finding.evidence_id = "made-up"
    elif invalid == "foreign":
        record["metadata"]["execution_id"] = "other-run"
    elif invalid == "url":
        finding.source_url = "https://unrelated.example.org"
    elif invalid == "binary":
        record["content_type"] = "binary"
    elif invalid == "unconfirmed":
        record["metadata"].pop("confirmed_url")
    elif invalid == "invisible":
        visible.clear()
    else:
        finding.quote = "A fabricated quote."
    assert resolve(finding, {key: record}, visible, state["execution_id"]) is None


@pytest.mark.parametrize("update", [
    {"quote": ""}, {"evidence_id": " "}, {"claim_text": "  "}, {"claim_type": "RUMOR"}, {"citation_number": 4},
])
def test_invalid_finding_shape(update):
    with pytest.raises(ValidationError):
        Finding.model_validate({"quote": "text", "requirement": "test", "evidence_id": "one", **update})


@pytest.mark.parametrize("source,claim,status", [
    ("A supports 100 connections.", "A supports 1,000 connections.", "CONTRADICTED"),
    ("A supports 100 connections.", "B supports 100 connections.", "UNSUPPORTED"),
    ("Product A costs $15 per month.", "Product A costs $15 per year.", "CONTRADICTED"),
    ("Product A costs $1.25.", "Product A costs $1.52.", "CONTRADICTED"),
    ("A supports 25 Mb.", "A supports 25 MB.", "INSUFFICIENT_EVIDENCE"),
    ("A is fast.", "A is the fastest.", "INSUFFICIENT_EVIDENCE"),
    ("Storage is 80 GB.", "Storage is 80 MB.", "INSUFFICIENT_EVIDENCE"),
    ("Rate is 20%.", "Rate is 21%.", "CONTRADICTED"),
    ("The free plan does not include offline access.", "The free plan includes offline access.", "CONTRADICTED"),
    ("A was released on 2024-01-01.", "A was released on 2024-02-01.", "CONTRADICTED"),
    ("Product A supports version 2.", "Product A supports version 3.", "INSUFFICIENT_EVIDENCE"),
    ("A supports 50 users in 2020.", "A supports 50 users in 2021.", "INSUFFICIENT_EVIDENCE"),
    ("A supports 50 users.", "A supports 50 connections.", "UNSUPPORTED"),
    ("A is fast.", "A is faster than B.", "INSUFFICIENT_EVIDENCE"),
    ("A is fastest.", "A is fastest.", "INSUFFICIENT_EVIDENCE"),
    ("A offers shipping.", "A offers shipping [99].", "UNSUPPORTED"),
    ("Revenue rose 20%.", "Profit rose 20%.", "INSUFFICIENT_EVIDENCE"),
    ("The free plan excludes downloads.", "The free plan includes downloads.", "UNSUPPORTED"),
])
def test_deterministic_checks(source, claim, status):
    report = check([source], [(0, claim, source)])
    assert report.claims[0].verification_status == status
    assert not report.claims[0].verified_evidence_ids


def test_compound_claim_is_split_and_scored_independently():
    source = "Framework A supports async requests."
    text = source[:-1] + " and is the fastest framework available."
    assert split_claims(text) == [source[:-1], "Framework A is the fastest framework available."]
    report = check([source], [(0, text, source)])
    good, bad = report.claims
    assert good.claim_id != bad.claim_id and good.requirement_ids == bad.requirement_ids
    assert good.verification_status == "SUPPORTED" and bad.verification_status == "INSUFFICIENT_EVIDENCE"
    assert bad.claim_type == "COMPARATIVE"


@pytest.mark.parametrize("first,second,kind", [
    ("A supports 10 users.", "A supports 20 users.", "NUMERICAL"),
    ("A supports offline access.", "A does not support offline access.", "POLARITY"),
    ("A is enabled.", "A is disabled.", "POLARITY"),
    ("A costs $10 per month.", "A costs $10 per year.", "BILLING_PERIOD"),
    ("A supports v2.", "A supports v3.", "VERSION_DISAGREEMENT"),
    ("A was released on May 4.", "A was released on May 5.", "RELEASE_DATE"),
    ("A supports 10 users in 2020.", "A supports 20 users in 2021.", "TEMPORAL_CONTEXT"),
    ("A v1 supports 10 users.", "A v2 supports 20 users.", "VERSION_CONTEXT"),
    ("A free plan supports 10 users.", "A pro plan supports 20 users.", "PLAN_CONTEXT"),
    ("A supports 10 users in India.", "A supports 20 users in Europe.", "REGIONAL_CONTEXT"),
    ("A supports 10 GB.", "A supports 20 MB.", "MEASUREMENT_CONTEXT"),
    ("A supports 10 users.", "A supports up to 20 users.", "AMBIGUOUS"),
    ("X reports that A supports 10 users.", "Y reports that A supports 20 users.", "NUMERICAL"),
])
def test_cross_source_comparability(first, second, kind):
    report = check([first, second], [(0, first, first), (1, second, second)])
    conflict, = report.conflicts
    assert conflict.conflict_type == kind and conflict.reported_values == [first, second]
    assert conflict.involved_claim_ids == ["C1", "C2"]
    if kind.endswith("_CONTEXT"):
        assert conflict.resolution_status == "CONTEXT_DIFFERS"
        assert all(c.verification_status == "SUPPORTED" for c in report.claims)
    else:
        assert all(c.verification_status == "CONFLICTING" for c in report.claims)
        assert report.claims[0].conflicting_claim_ids == ["C2"]


def test_copied_sources_preserve_attribution_without_independence_claim():
    line = "Product Alpha supports 50 users."
    report = check([line, line], [(1, line, line), (0, line, line), (0, line, line)])
    assert not report.conflicts and len(report.citations) == 2
    assert [c.number for c in report.citations] == [1, 2]
    assert report.citations[0].domain == "source0.example.org"
    assert report.verification_limitations and all(c.quotes == [line] for c in report.citations)


def test_offline_fictional_demonstration():
    print("OFFLINE FUNCTIONAL VALIDATION - deterministic checks only")
    a = "Product Alpha supports 100 users per workspace."
    price = "The subscription costs $20 per month."
    offline = "Offline access is unavailable."
    b = "Product Alpha supports 150 users per workspace."
    beta = "Product Beta supports 200 users per workspace."
    examples = [
        (0, "Product Alpha costs $20 per month.", price, "SUPPORTED"),
        (0, "Product Alpha supports offline access.", offline, "CONTRADICTED"),
        (0, "Product Alpha supports 100 users.", a, "CONFLICTING"),
        (2, beta, beta, "SUPPORTED"),
        (0, "Product Alpha is the fastest available product.", a, "INSUFFICIENT_EVIDENCE"),
        (0, "Product Alpha costs $20 per year.", price, "CONTRADICTED"),
    ]
    report = check([" ".join([a, price, offline]), b + " " + price, beta],
                   [(i, claim, quote) for i, claim, quote, _ in examples])
    for (_, text, _, expected), claim in zip(examples, report.claims):
        print(text, expected, claim.verification_status)
    assert [c.verification_status for c in report.claims] == [row[-1] for row in examples]
    conflict, = report.conflicts
    assert conflict.reported_values == [a, b] and len(conflict.source_urls) == 2


@pytest.mark.anyio
async def test_report_does_not_publish_free_form_summary_or_unsupported_claim(browser):
    model = Model()
    source = "Product Alpha costs $20 per month."
    browser.responses[1] = reply("Title: Example\nAuthor: Example Org\nPublished: 2025-02-01\n" + source)

    def draft(data):
        answer = evaluation(summary_markdown="The imaginary price is $900. [17]")(data)
        base = answer["findings"][0]
        answer["findings"] = [dict(base, quote=source, claim_text=t) for t in
                              [source, "Product Alpha costs $90 per month."]]
        return answer

    model.answers = [draft]
    result = await run_orchestrator_execution("Find the price at example.org", model=model, mcp_agent=browser)
    assert result.workflow_status == "PARTIAL"
    assert source + " [1]" in result.final_report and "$90" not in result.final_report
    assert "[17]" not in result.final_report and len(result.citations) == 1
    citation = result.citations[0]
    assert (citation.title, citation.author, citation.publication_date) == ("Example", "Example Org", "2025-02-01")
    metrics = result.verification_metrics
    assert metrics.initial_draft_findings == metrics.total_claims == metrics.valid_citation_count == 2
    assert metrics.published_findings == 1 and metrics.claim_support_rate == 0.5
    assert metrics.citation_validity_rate == metrics.source_coverage == 1
    assert json.loads(result.model_dump_json())["claims"][1]["verification_status"] == "CONTRADICTED"
