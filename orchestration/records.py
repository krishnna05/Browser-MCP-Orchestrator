"""Extract complete ordered pairs from confirmed Playwright accessibility snapshots."""

import re

from .citations import citation, confirmed, normalize, original_quote
from .complexity import Assessment
from .planner import equivalent_key
from .state import AgentState, Claim, Verification
from .tools import target_urls

_REQUEST = re.compile(
    r"(?:list|show|get|extract|return|give me) (?:the )?first (?:\d{1,2}|\w+) "
    r"(?:(repositories|repos) (?:and|with) (?:their )?descriptions|"
    r"quotes (?:and|with) (?:their )?authors) (?:from|on|at) https?://\S+", re.I,
)
_ARTICLE = re.compile(r"^([ ]*)- article(?: \[ref=e\d+\])?:[ ]*$", re.M)
_LINK = re.compile(r'- link "([\w.-]+ */ *[\w.-]+)"(?: \[[^]\n]+\])*:$')
_QUOTE = re.compile(r"^([ ]*)- generic(?: \[ref=e\d+\])?: (\u201c.*)$", re.M)
_UNSAFE = re.compile(r"\[(?:redacted|private path|\d+)\]|https?://|www\.", re.I)


def repositories(text: str):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        article = _ARTICLE.fullmatch(line)
        if not article:
            if line.lstrip().startswith("- article"):
                return
            continue
        # Take only the direct children of this article. Never borrow the next description.
        pad = article[1] + "  "
        names, descriptions = [], []
        for j in range(i + 1, len(lines)):
            child = lines[j]
            if not child.startswith(pad):
                break
            if re.fullmatch(r"- heading \[level=2\](?: \[ref=e\d+\])?:", child[len(pad):]) and j + 2 < len(lines):
                link = _LINK.fullmatch(lines[j + 1], len(pad) + 2) if lines[j + 1].startswith(pad + "  ") else None
                if link and lines[j + 2] == pad + "    - /url: /" + link[1].replace(" ", ""):
                    names.append(link[1])
            paragraph = re.fullmatch(r"- paragraph(?: \[ref=e\d+\])?: (.+)", child[len(pad):])
            if paragraph:
                descriptions.append(paragraph[1])
        if len(names) != 1 or len(descriptions) != 1:
            return
        yield names[0], descriptions[0]


def quotations(text: str):
    for quote in _QUOTE.finditer(text):
        # Require the attribution to be a sibling of the quote, in the same block.
        pad = quote[1]
        attribution = re.compile(
            rf"\n{pad}- generic(?: \[ref=e\d+\])?:\n{pad}  - text: by ([^\n]+)"
        ).match(text, quote.end())
        if not attribution or not quote[2].endswith("\u201d"):
            return
        yield quote[2], attribution[1]


def document_title(state: AgentState) -> Verification | None:
    """Cite only title metadata prepended by the HTML reader, never body text."""
    objective = " ".join(state["objective"].split())
    if not re.fullmatch(r"(?:show|get|extract|find|give me|what is) (?:the )?"
                        r"(?:title(?: of the page)?|page title) (?:at|on|from|of) https://\S+", objective, re.I):
        return None
    if len(state["evidence"]) != 1 or "collection" in state:
        return None
    item = state["evidence"][0]
    if (item["metadata"].get("truncated") or not confirmed(item, state["execution_id"])
            or item["source_url"] != state["current_url"] or list(target_urls(objective)) != [item["source_url"]]):
        return None
    match = re.match(r"HTML capture \| Document title: ([^\n]{1,240})(?:\n|$)", item["content"])
    if not match or _UNSAFE.search(match[1]) or not original_quote(item["content"], match[1]):
        return None
    title, key = match[1], item["evidence_id"]
    report = Verification()
    report.claim_requirements["R1"] = "Page title"
    report.claims.append(Claim(
        claim_id="C1", claim_text=f"Page title: {title}", claim_type="ATTRIBUTED_STATEMENT",
        requirement_ids=["R1"], source_count=1, proposed_evidence_ids=[key], verified_evidence_ids=[key],
        supporting_quotes=[title], verification_status="SUPPORTED",
        verification_reason="Matched the document title in the captured page header.",
    ))
    report.citations.append(citation(item, 1, [title]))
    metrics = report.verification_metrics
    metrics.required_source_count = metrics.unique_source_count = 1
    metrics.initial_draft_findings = metrics.valid_citation_count = 1
    return report


def ordered_records(state: AgentState, assessment: Assessment) -> Verification | None:
    count = assessment.requested_records
    if not count or count > 32 or len(state["evidence"]) != 1 or "collection" in state:
        return None
    objective = state["objective"]
    request = _REQUEST.fullmatch(" ".join(objective.split()))
    urls = target_urls(objective)
    item = state["evidence"][0]
    if (not request or len(urls) != 1 or not confirmed(item, state["execution_id"])
            or equivalent_key(item["source_url"]) != equivalent_key(urls[0])
            or item["metadata"].get("truncated") or item["source_url"] != state["current_url"]):
        return None

    field, extract = ("Description", repositories) if request[1] else ("Author", quotations)
    text = item["content"]
    report = Verification()
    evidence_id = item["evidence_id"]
    quotes, seen = [], set()
    for name, value in extract(text):
        identity = normalize(name).casefold()
        if not value.strip(' "').strip() or identity in seen or _UNSAFE.search(name + " " + value):
            return None
        seen.add(identity)
        # Both displayed fields must be exact spans of the original captured record.
        if any(not original_quote(text, part) for part in (name, value)):
            return None
        quotes.extend([name, value])
        index = len(seen)
        rid = f"R{index}"
        report.claim_requirements[rid] = f"{field} for record {index}"
        report.claims.append(Claim(
            claim_id=f"C{index}", claim_text=f"{name} | {field}: {value}",
            claim_type="ATTRIBUTED_STATEMENT", requirement_ids=[rid], source_count=1,
            proposed_evidence_ids=[evidence_id], verified_evidence_ids=[evidence_id],
            supporting_quotes=[name, value], verification_status="SUPPORTED",
            verification_reason="Both fields appear together in the same source record.",
        ))
        if index == count:
            report.citations.append(citation(item, 1, quotes))
            metrics = report.verification_metrics
            metrics.required_source_count = metrics.unique_source_count = 1
            metrics.initial_draft_findings = metrics.valid_citation_count = count
            return report
    return None


_PACKAGE_URL = r"https://pypi\.org/project/([a-z0-9][a-z0-9._-]{0,99})/"
_PACKAGE_REQUEST = re.compile(
    rf"(?:Show the package version and description from {_PACKAGE_URL}|"
    rf"Compare the package versions and descriptions from {_PACKAGE_URL} and {_PACKAGE_URL})",
    re.I,
)
_PACKAGE_HEADER = re.compile(
    r'^([ ]*)- heading "([\w.-]+) ([0-9][a-zA-Z0-9.+!-]*)" \[level=1\](?: \[ref=\w+\])?:?\n'
    r'\1- paragraph(?: \[ref=\w+\])?: ([^\n]+)$', re.M,
)


def package_targets(objective: str) -> dict[str, str]:
    """Only allow the narrowly scoped PyPI metadata tasks to run without credentials."""
    match = _PACKAGE_REQUEST.fullmatch(objective.strip())
    if not match:
        return {}
    names = [name for name in match.groups() if name]
    urls = target_urls(objective)
    if len(urls) != len(names) or len(set(urls)) != len(names):
        return {}
    return dict(zip(urls, names))


def package_records(state: AgentState, targets: dict[str, str]) -> Verification:
    """Pair the top package heading with its adjacent summary. Keep partial results."""
    report = Verification()
    metrics = report.verification_metrics
    metrics.required_source_count = len(targets)
    for url, package in targets.items():
        records = [e for e in state["evidence"] if e["source_url"] == url and confirmed(e, state["execution_id"])]
        if len(records) != 1:
            continue
        item = records[0]
        metrics.unique_source_count += 1
        text = item["content"]
        header = _PACKAGE_HEADER.search(text)
        if not header or header[2].casefold() != package.casefold():
            continue
        # A long README may be clipped after the complete heading and summary.
        # If clipped, require the following snapshot node to prove the summary ended.
        if item["metadata"].get("truncated") and not re.match(r"\n *- \w+", text[header.end():]):
            continue
        _, name, version, description = header.groups()
        quotes = [f"{name} {version}", description]
        if (not description.strip() or _UNSAFE.search(description)
                or not all(original_quote(text, part) for part in quotes)):
            continue
        index = len(report.claims) + 1
        key = item["evidence_id"]
        rid = f"R{index}"
        report.claim_requirements[rid] = f"{name} version and description"
        report.claims.append(Claim(
            claim_id=f"C{index}", claim_text=f"{name} | Version {version} | Description: {description}",
            claim_type="ATTRIBUTED_STATEMENT", requirement_ids=[rid], source_count=1,
            proposed_evidence_ids=[key], verified_evidence_ids=[key], supporting_quotes=quotes,
            verification_status="SUPPORTED", verification_reason="Matched the PyPI project heading and summary.",
        ))
        report.citations.append(citation(item, index, quotes))
    metrics.initial_draft_findings = metrics.valid_citation_count = len(report.claims)
    return report
