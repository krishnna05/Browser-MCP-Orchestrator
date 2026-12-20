"""Independent exact-field grading. Production statuses only select published claims."""

import re
import unicodedata
from decimal import Decimal

from orchestration.state import ExecutionResult

from .dataset import Fact, Label, Page

VERSION = "1.0"
ORIGIN = "https://manual.test/"
MEASURE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*([A-Za-z%]*)")
STATEMENT = re.compile(r"([\w-]+) ([\w -]+?) is (.+)", re.I)


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).strip().removesuffix(".").split())


def matches(statement: str, fact: Fact, label: Label) -> bool:
    match = STATEMENT.fullmatch(clean(statement))
    if not match or " ".join(match.groups()[:2]).casefold() != fact.key().casefold():
        return False
    value = match[3]
    expected = MEASURE.fullmatch(fact.value)
    if expected:
        actual = MEASURE.fullmatch(value)
        return bool(actual and actual[2] == expected[2]
                    and abs(Decimal(actual[1]) - Decimal(expected[1])) <= fact.tolerance)
    options = [fact.value, *label.acceptable_alternatives.get(fact.key(), [])]
    return value.casefold() in {clean(s).casefold() for s in options}


def grade(result: ExecutionResult, label: Label, pages: dict[str, Page]) -> dict:
    status = result.workflow_status.value
    facts = label.expected_facts + label.expected_records
    conflicts = label.expected_conflicts
    expected = facts + [f for pair in conflicts for f in pair]
    sources = {ORIGIN + slug: slug for slug in label.expected_source_ids}
    evidence = {e["evidence_id"]: sources[e["source_url"]] for e in result.evidence
                if e["source_url"] in sources and e["content_type"] == "text"}
    texts = {e["evidence_id"]: e["content"] for e in result.evidence}
    quotes = {c.evidence_id: c.quotes for c in result.citations}
    citations = {c.evidence_id: evidence[c.evidence_id] for c in result.citations
                 if c.evidence_id in evidence and sources.get(c.source_url) == evidence[c.evidence_id]}

    def supports(text, key, published=True):
        source = (citations if published else evidence).get(key)
        if source is None:
            return False
        for line in pages[source].lines:
            if line not in texts[key] or published and line not in quotes.get(key, []):
                continue
            if clean(text) == clean(line) or any(
                    f.source == source and f.sentence() == line and matches(text, f, label) for f in expected):
                return True
        return False

    draft = supported = ambiguous = published = cited = valid = associations = 0
    correct, attributed, errors = set(), set(), set()
    for claim in result.claims:
        text = claim.claim_text
        draft += any(supports(text, key, False) for key in claim.proposed_evidence_ids)
        if claim.verification_status != "SUPPORTED":
            continue
        published += 1
        refs = claim.verified_evidence_ids
        associations += len(refs)
        good = [citations[key] for key in refs if supports(text, key)]
        valid += len(good)
        if good:
            cited += 1
        if not good or len(good) != len(refs):
            errors.add("incorrect_citation")
        if not STATEMENT.fullmatch(clean(text)):
            ambiguous += 1
            errors.add("manual_review_needed")
            continue
        supported += bool(good)
        fact = next((f for f in facts if matches(text, f, label)), None)
        if fact is None:
            errors.add("unexpected_fact" if good else "incorrect_value")
        elif fact.key() in correct:
            errors.add("duplicate_fact")
        else:
            correct.add(fact.key())
            if fact.source in good:
                attributed.add(fact.key())

    detected = [c for c in result.conflicts if c.resolution_status == "UNRESOLVED"]
    found = set()
    for item in detected:
        observations = list(zip(item.evidence_ids, item.reported_values, item.source_urls))
        for index, pair in enumerate(conflicts):
            if (len(observations) == 2 and all(
                    any(citations.get(key) == sources.get(url) == f.source and matches(text, f, label)
                        and supports(text, key) for key, text, url in observations) for f in pair)):
                found.add(index)
                break
    if len(found) < len(conflicts):
        errors.add("missed_conflict")
    if len(found) < len(detected):
        errors.add("incorrect_conflict")
    missing = [f.key() for f in facts if f.key() not in attributed]
    if missing:
        errors.add("missing_facts")
    if not set(label.expected_source_ids) <= set(evidence.values()):
        errors.add("missing_sources")
    abstained = (not published and not detected and bool(result.missing_requirements)
                 and result.missing_requirements != [result.objective]
                 and status == "PARTIAL" and bool(result.evidence)
                 and any(s["event_type"] == "decision" and s["action"] == "incomplete"
                         for s in result.execution_steps))
    if label.expected_abstention != abstained:
        errors.add("incorrect_abstention")
    if (label.expected_abstention and not abstained) or len(found) < len(conflicts):
        missing = label.mandatory_requirements
    if status not in label.expected_terminal_outcomes:
        errors.add("wrong_terminal")
    if status == "BUDGET_EXCEEDED":
        errors.add("budget_exhaustion")
    if errors:
        for step in result.execution_steps:
            if step["error_category"] and step["event_type"] in {"failure", "worker_failed"}:
                errors.add(step["error_category"])
    unsupported = published - ambiguous - supported
    if unsupported:
        errors.add("unsupported_claim")
    correct_task = not errors
    if status == "SUCCESS" and not correct_task and not ambiguous:
        errors.add("false_success")
    return dict(
        correct=correct_task, assessable=not ambiguous, errors=sorted(errors), missing=missing,
        expected_outcomes=[s.value for s in label.expected_terminal_outcomes],
        evidence_sources=sorted(set(evidence.values())), candidate_claims=len(result.claims),
        candidate_supported=draft, published_claims=published, published_supported=supported,
        unassessable_claims=ambiguous, unsupported=unsupported, correct_facts=len(correct),
        required_facts=len(facts), structured=bool(label.expected_records),
        cited_claims=cited, associations=associations, valid_associations=valid,
        required_conflicts=len(conflicts), detected_conflicts=len(detected), correct_conflicts=len(found),
        abstention_expected=label.expected_abstention, abstained=abstained,
        required=len(label.mandatory_requirements), satisfied=len(label.mandatory_requirements) - len(missing),
    )
