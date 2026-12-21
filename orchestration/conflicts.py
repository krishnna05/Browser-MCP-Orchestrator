"""Small, explicit English fact patterns. No ranking or automatic conflict resolution."""

import re
from dataclasses import dataclass

from .citations import normalize
from .state import Claim, Conflict, Evidence

NUMBER = re.compile(r"(?<!\w)[+$€£−-]?\d+(?:,\d{3})*(?:\.\d+)*(?:%|\b)")
NEGATION = re.compile(r"\b(?:never|not|no|without|unavailable|unsupported|disabled|excludes?|excluded|cannot)\b|n't\b")
COMPARATIVE = re.compile(r"\b(?:fastest|best|largest|smallest|cheapest|highest|lowest|most|least|"
                         r"more|less|faster|slower|better|worse|higher|lower|than|outperforms)\b")
_PERIOD = re.compile(r"\b(?:per (?:month|year|day|week)|monthly|yearly|annually|daily|weekly)\b")
_CONTEXT = {
    "TEMPORAL_CONTEXT": r"\b(?:in|for|during|as of|since) (?:19|20)\d{2}\b",
    "VERSION_CONTEXT": r"\b(?:v|version )\d+(?:\.\d+)*\b",
    "REGIONAL_CONTEXT": r"\b(?:in |for )?(?:us|usa|uk|eu|europe|india|canada|asia|australia|germany|france)\b",
    "PLAN_CONTEXT": r"\b(?:free|pro|premium|enterprise|basic|starter) (?:plan|tier)\b",
}
_VERB = re.compile(
    r"^(.+?) (?:does |do |did )?(not |never )?"
    r"(supports?|supported|allows?|includes?|offers?|provides?|costs?|has|has a limit of|"
    r"is limited to|can handle|was released on|released on|launches on|is|are) (.+)$"
)
_UNITS = re.compile(r"\b(?:kb|mb|gb|tb|kib|mib|gib|ms|seconds?|minutes?|hours?|days?|kg|km|miles?)\b")


@dataclass(frozen=True)
class Fact:
    subject: str
    metric: str
    value: str
    context: tuple[tuple[str, str], ...]
    unit: str
    period: str
    qualifier: str


def plain(text: str) -> str:
    return normalize(text).casefold().strip().removesuffix(".")


def parse_fact(text: str, subject_hint: str = "") -> Fact | None:
    value = plain(text).removeprefix("the ")
    if not value or len(value) > 512 or re.search(r"\b(?:may(?! \d)|might|could|if|unless|or|and|up to about)\b", value):
        return None
    attribution = re.match(r"(.+?) (?:reports|states|says) (?:that )?(.+)", value)
    if attribution:
        value = attribution[2]
    context = []
    for kind, pattern in _CONTEXT.items():
        if kind == "PLAN_CONTEXT" and re.match(pattern, value):
            continue
        if kind == "VERSION_CONTEXT" and re.search(r"(?:supports?|is) (?:v|version )\d", value):
            continue
        for token in re.findall(pattern, value):
            token = token.replace("version ", "v")
            if kind == "REGIONAL_CONTEXT":
                token = token.removeprefix("in ").removeprefix("for ")
            context.append((kind, token))
        value = re.sub(pattern, " ", value)
    match = _VERB.fullmatch(" ".join(value.split()))
    if not match:
        return None
    subject, negative, verb, body = match.groups()
    if subject in {"subscription", "plan", "it"} and subject_hint:
        subject = subject_hint
    periods = {"yearly": "per year", "annually": "per year", "monthly": "per month",
               "daily": "per day", "weekly": "per week"}
    period = " ".join(periods.get(p, p) for p in _PERIOD.findall(body))
    unit = " ".join(_UNITS.findall(body))
    qualifier = " ".join(re.findall(r"\b(?:up to|at least|at most|more than|less than|over|under|"
                                    r"per workspace|per user|per seat|per account)\b|[<>]=?", body))
    body = re.sub(r"\s*percent\b", "%", body)
    numbers = NUMBER.findall(body)
    if "released" in verb or "launches" in verb or "release date" in subject:
        metric, result = "release date", body
    elif verb.startswith("cost") or "price" in subject:
        metric, result = "price", body
        unit += "".join(re.findall(r"[$€£]|\b(?:usd|eur|gbp)\b", body))
    elif re.fullmatch(r"(?:not )?(?:available|unavailable|enabled|disabled|supported|unsupported)", body):
        if subject_hint and subject != subject_hint:
            subject, metric = subject_hint, subject
        else:
            metric = "availability"
        result = "no" if NEGATION.search(body) else "yes"
    elif re.match(r"^(?:v|version )\d", body):
        metric, result = "supported version", body.replace("version ", "v")
    elif numbers:
        if len(numbers) == 1:
            metric = NUMBER.sub("", _UNITS.sub("", _PERIOD.sub("", body)))
            metric = " ".join(re.sub(r"\b(?:per workspace|per user|per seat|per account|up to|at least|"
                                     r"at most|over|under)\b", "", metric).split()) or "value"
            unit += "%" if numbers[0].endswith("%") else ""
            result = numbers[0]
        else:
            return None
    else:
        metric, result = body, "yes"
    if negative:
        result = "no" if result == "yes" else "not " + result
    return Fact(subject, metric, result, tuple(context), unit, period, qualifier)


def identity(fact: Fact) -> tuple[str, str]:
    return fact.subject.removeprefix("product "), fact.metric


def normalize_numbers(value: str) -> str:
    def decimal(match: re.Match) -> str:
        integer, _, fraction = match[0].replace(",", "").partition(".")
        return (integer + "." + fraction.rstrip("0")).rstrip(".")

    return re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", decimal, value)


def difference(left: Fact, right: Fact) -> str | None:
    if identity(left) != identity(right):
        return None
    if left.context != right.context:
        a, b = dict(left.context), dict(right.context)
        return next((k for k in _CONTEXT if a.get(k) != b.get(k)), "AMBIGUOUS")
    if left.unit != right.unit:
        return "MEASUREMENT_CONTEXT"
    if left.period != right.period:
        return "BILLING_PERIOD" if left.period and right.period else "AMBIGUOUS"
    if left.qualifier != right.qualifier:
        return "AMBIGUOUS"
    if left.value == right.value:
        return "MATCH"
    if left.metric not in {"release date", "supported version"}:
        if normalize_numbers(left.value) == normalize_numbers(right.value):
            return "MATCH"
    if left.metric == "release date":
        return "RELEASE_DATE"
    if left.metric == "supported version":
        return "VERSION_DISAGREEMENT"
    if {left.value, right.value} == {"yes", "no"}:
        return "POLARITY"
    if left.metric == "price" and NUMBER.findall(left.value) == NUMBER.findall(right.value):
        return "AMBIGUOUS"
    return "NUMERICAL"


def detect_conflicts(
    claims: list[Claim], records: list[Evidence], quotes: dict[str, list[str]],
) -> list[Conflict]:
    """Compare cited subjects with observed facts, including omitted opposing statements."""
    if len({r["source_url"] for r in records}) < 2:
        return []
    by_metric, by_source = {}, {}
    for item in records:
        hint = ""
        seen = set()
        for sentence in re.split(r"(?<=[.!?])\s+|\n", item["content"]):
            sentence = sentence.strip()
            fact = parse_fact(sentence, hint)
            if fact and sentence not in seen:
                seen.add(sentence)
                by_source.setdefault(item["evidence_id"], []).append((item, sentence, fact))
                by_metric.setdefault(identity(fact), []).append((item, sentence, fact))
                if not hint:
                    hint = fact.subject
    conflicts = {}
    for claim in claims:
        if not claim.supporting_quotes:
            continue
        proposed = parse_fact(claim.claim_text)
        cited = (entry for key in claim.proposed_evidence_ids for entry in by_source.get(key, []))
        for item, sentence, left in cited:
            if not any(normalize(q) in normalize(sentence) for q in claim.supporting_quotes):
                continue
            if proposed and identity(proposed) != identity(left):
                continue
            for other, opposing, right in by_metric[identity(left)]:
                if other["source_url"] == item["source_url"]:
                    continue
                kind = difference(left, right)
                if kind == "MATCH":
                    continue
                key = (identity(left), kind, tuple(sorted((item["evidence_id"], other["evidence_id"]))))
                contextual = kind.endswith("_CONTEXT")
                if key not in conflicts:
                    conflict = Conflict(
                        conflict_id=f"conflict-{len(conflicts) + 1}", subject=left.subject, property=left.metric,
                        involved_claim_ids=[], evidence_ids=[item["evidence_id"], other["evidence_id"]],
                        source_urls=[item["source_url"], other["source_url"]],
                        reported_values=[sentence, opposing], conflict_type=kind,
                        explanation=("Contexts differ. Direct comparison is unsafe." if contextual else
                                     "Available sources disagree or lack comparable qualifiers."),
                        resolution_status="CONTEXT_DIFFERS" if contextual else "UNRESOLVED",
                    )
                    conflicts[key] = conflict
                    for record, line in ((item, sentence), (other, opposing)):
                        examples = quotes.setdefault(record["evidence_id"], [])
                        if line not in examples:
                            examples.append(line)
                conflict = conflicts[key]
                if claim.claim_id not in conflict.involved_claim_ids:
                    conflict.involved_claim_ids.append(claim.claim_id)
                aligned = proposed and proposed.value == left.value and proposed.context == left.context
                if not contextual and (claim.verification_status in {"SUPPORTED", "UNVERIFIED"} or
                                       (aligned and claim.verification_status == "INSUFFICIENT_EVIDENCE")):
                    claim.verification_status = "CONFLICTING"
                    claim.verification_reason = conflict.explanation
                    claim.verified_evidence_ids.clear()
    for conflict in conflicts.values():
        if conflict.resolution_status == "UNRESOLVED":
            for claim in claims:
                if claim.claim_id in conflict.involved_claim_ids:
                    claim.conflicting_claim_ids = list(dict.fromkeys(
                        claim.conflicting_claim_ids + [i for i in conflict.involved_claim_ids if i != claim.claim_id]
                    ))
    return list(conflicts.values())
