"""Map explicit English requests to checked statements, independently of evaluator labels."""

import re

from .complexity import Assessment
from .state import Claim, RequirementCoverage, Verification

_URL = re.compile(r"(?i)https?://\S+|(?:[\w-]+\.)+[a-z]{2,}\S*")
_ALIASES = {
    "annually": "annual", "yearly": "annual", "cost": "price", "costs": "price",
    "pricing": "price", "fee": "price", "released": "release", "published": "publication",
    "supports": "support", "employees": "employee", "customers": "customer", "users": "user",
    "telephone": "phone", "percentage": "%", "percent": "%", "licence": "license",
    "includes": "include", "allows": "allow", "offers": "offer",
}
_FIELDS = re.compile(
    r"\b(?:(?:release|publication|launch|start|end|announcement|expiration) date|"
    r"(?:employee|customer|user|star|retry|replica) count|"
    r"(?:export|import|archive|package|interchange) format|"
    r"(?:refund|trial|maintenance|support|recovery) window|"
    r"(?:buffer|disk|packet|sample|transfer|file) size|"
    r"(?:minimum|maximum|legacy) (?:runtime|memory)|(?:support|service) (?:tier|phone)|"
    r"(?:archival|primary|access) region|(?:default|peak) (?:disk )?quota|"
    r"(?:mean|peak|estimated|measured|average) latency|"
    r"price|version|date|license|channel|window|tier|region|size|format|quota|latency|uptime|"
    r"phone|author|language|title|description|shipping|rating|name|link|capacity|retention|"
    r"platform|shortcut|maintainer|release cycle|range|resolution|retry delay|policy|"
    r"suffix|encoding|city|floor|cohort|endpoint|method|label|weight|host|observer|schedule)\b"
)
_SCOPE = re.compile(r"\b(?:annual|monthly|weekly|daily|v\d+(?:\.\d+)*|(?:19|20)\d{2}|"
                    r"ms|seconds?|minutes?|hours?|kib|mib|gib|kb|mb|gb|tb|kg|km|usd|eur|gbp)\b|%")
_ENTITY = re.compile(r"^(?:The )?(?:(?:Product|Service|Company) )?([A-Z][\w-]*)(?:'s)? (.+?) is ", re.ASCII)
_IGNORE = {"Product", "Service", "Company", "Version", "The", "Return", "SDK", "ISO", "FAQ",
           "JSON", "CSV", "UTC", "Celsius", "Sources", "Table", "US", "UK", "EU"}


def canonical(text: str) -> str:
    text = re.sub(r"\bversion (\d)", r"v\1", text.casefold())
    text = text.replace("per year", "annual").replace("per month", "monthly")
    text = re.sub(r"\b(released|published) on\b", r"\1 date", text)
    tokens = re.findall(r"v\d+(?:\.\d+)*|\w+|%", text)
    return " ".join(_ALIASES.get(t, t[:-1] if t.endswith("s") and _FIELDS.fullmatch(t[:-1]) else t)
                    for t in tokens)


def request_parts(objective: str) -> tuple[str, list[str], list[str], list[str], list[str]]:
    clean = _URL.sub(" ", objective).replace("Sources:", "")
    main, *exclusions = re.split(r"(?i)\b(?:excluding|except|omit|exclude|do not include|but not)\b", clean)
    main, *optional = re.split(r"(?i)\b(?:optionally|optional)\b", main)
    text = canonical(main)
    phrase = re.sub(r"(?i)^(?:find|read|give|what|who|which|when|how|is|can|does|do|list|identify|"
                    r"extract|verify|locate|report|look|determine|collect|show|compare|check|create|build|"
                    r"group|map|return|tabulate|inventory|retrieve|summarize|describe|review|get)\b", "", main.strip())
    names = re.findall(r"\b[A-Z][\w-]*\b", phrase)
    subjects = list(dict.fromkeys(n for n in names if n not in _IGNORE
                                  and not _SCOPE.fullmatch(n.lower()) and not _FIELDS.fullmatch(n.lower())))
    focus = re.split(r"\b(?:across|between|from|on the|of the|in the|for the|that|used by|governing)\b", text)[0]
    focus = re.sub(r"\b\w+ (?:notes|guides|manuals|pages|reports|notices) for\b", " ", focus)
    fields = list(dict.fromkeys(_FIELDS.findall(focus)))
    if not fields and not re.search(r"\b(?:on the|of the|in the|from)\b", text):
        fields = list(dict.fromkeys(_FIELDS.findall(text)))
    if len(fields) > 1 and " and " not in text and "," not in main:
        fields = fields[:1]
    question = re.search(r"\b(?:support|include|offer|allow) (.+)", text)
    if question and re.match(r"(?:does|do|can|is) ", text):
        fields = [question[1].removesuffix(" at").removesuffix(" from")]
    return (text, subjects, fields, _FIELDS.findall(canonical(" ".join(exclusions))),
            _FIELDS.findall(canonical(" ".join(optional))))


def matches(text: str, field: str) -> bool:
    if field == "version":
        return "version" in text.split() or bool(re.search(r"\bv\d", text))
    if field == "price" and re.search(r"\b(?:dollars?|usd|eur|gbp)\b", text):
        return True
    if field.endswith(" count") and field.split()[0] in text.split() and re.search(r"\d", text):
        return True
    return f" {field} " in f" {text} "


def map_requirements(objective: str, assessment: Assessment, report: Verification) -> None:
    text, subjects, fields, excluded, optional = request_parts(objective)
    scope = list(dict.fromkeys(_SCOPE.findall(text)))
    statements = {c.claim_id: canonical(c.claim_text) for c in report.claims}
    rows = {}
    for c in report.claims:
        match = _ENTITY.match(c.claim_text)
        if match:
            rows[c.claim_id] = match[1], canonical(match[2])
    matrix = bool(re.search(r"\b(?:each|both|table|matrix|tabulate|records|structured|inventory)\b", text)
                  or assessment.requires_comparison or assessment.requested_records)
    if matrix and not subjects and rows:
        subjects = list(dict.fromkeys(subject for subject, _ in rows.values()))
    yes_no = re.match(r"(?:does|do|can|is) ", text) and re.search(r"\b(support|offer|allow|include) ", text)
    for _, prop in rows.values():
        if matches(text, prop) and not any(matches(prop, f) for f in fields):
            fields.append(prop)

    coverage = report.requirement_coverage
    relevant = set()

    def add(subject: str | None, field: str, claims: list[Claim], reason: str | None = None) -> None:
        support = [c for c in claims if c.verification_status == "SUPPORTED" and c.verified_evidence_ids]
        conflict = [c for c in claims if c.verification_status == "CONFLICTING"]
        keys = [k for c in claims for k in c.requirement_ids]
        used = {r.requirement_id for r in coverage}
        rid = next((k for k in keys if k not in used), f"Q{len(coverage)+1}")
        status = ("CONFLICTING" if conflict else "PARTIALLY_SATISFIED" if reason and support else
                  "SATISFIED" if support else "UNVERIFIED" if claims else "MISSING")
        label = " ".join(filter(None, [subject, *scope, field]))
        if status != "SATISFIED" and not reason:
            reason = label + (" has conflicting evidence." if conflict else
                              " could not be verified." if claims else " was not established by collected evidence.")
        ids = [i for c in support for i in c.verified_evidence_ids]
        ids.extend(i for pair in report.conflicts if any(c.claim_id in pair.involved_claim_ids for c in conflict)
                   for i in pair.evidence_ids)
        coverage.append(RequirementCoverage(
            requirement_id=rid, requested_property=field, subject=subject, scope=scope,
            supporting_claim_ids=[c.claim_id for c in support], conflicting_claim_ids=[c.claim_id for c in conflict],
            evidence_ids=list(dict.fromkeys(ids)), coverage_status=status, missing_reason=reason,
        ))
        relevant.update(c.claim_id for c in claims)

    if len(subjects) * max(1, len(fields)) > 128:
        add(None, "objective scope", [], "Too many separate requirements to verify in one assessment.")
        return
    for subject in subjects or [None]:
        for field in fields or ["requested information"]:
            claims = []
            for c in report.claims:
                row = rows.get(c.claim_id)
                statement = statements[c.claim_id]
                if subject and (row[0] != subject if row else subject.casefold() not in statement.split()):
                    continue
                if yes_no and not re.search(r"\b(?:support|offer|allow|include|supported|unsupported|"
                                            r"available|unavailable|enabled|disabled|included|excluded)\b", statement):
                    continue
                prop = row[1] if row else statement
                if any(matches(prop, x) for x in excluded):
                    continue
                if fields and not matches(prop, field):
                    continue
                if row and fields and not set(prop.split()) <= set(text.split()):
                    continue
                if any(not matches(statement, s) for s in scope):
                    continue
                if any(u not in c.claim_text for u in re.findall(r"\b[KMGT]i?[Bb]\b", objective)):
                    continue
                claims.append(c)
            add(subject, field, claims)

    for c in report.claims:
        if (c.claim_id not in relevant and c.verification_status == "SUPPORTED"
                and not (any(matches(statements[c.claim_id], x) for x in optional if x not in excluded)
                         and (not subjects or any(s.casefold() in statements[c.claim_id].split() for s in subjects)))):
            report.excluded_claims.append(c)
    report.claims = [c for c in report.claims if c not in report.excluded_claims]
    metrics = report.verification_metrics
    cited = {i for item in coverage for i in item.evidence_ids}
    sources = {s.source_url for s in report.citations if s.evidence_id in cited}
    metrics.covered_source_count = min(metrics.required_source_count, len(sources))
    if metrics.unique_source_count < metrics.required_source_count:
        add(None, "source coverage", report.claims,
            f"Only {metrics.unique_source_count} of {metrics.required_source_count} required sources were available.")
    elif len(sources) < metrics.required_source_count:
        add(None, "source coverage", report.claims,
            f"{len(sources)} of {metrics.required_source_count} required sources support relevant findings.")
    count = assessment.requested_records
    if count:
        records = {rows[c.claim_id][0] if c.claim_id in rows else canonical(c.claim_text)
                   for c in report.claims if c.verification_status == "SUPPORTED"}
        if len(records) < count:
            add(None, "record count", report.claims, f"Only {len(records)} of {count} distinct records supported.")
