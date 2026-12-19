"""Bounded, source-aware in-memory evidence and deterministic text selection."""

import hashlib
import json
import re
from uuid import uuid4

from .config import WorkflowConfig
from .state import Evidence, utc_now
from .telemetry import redact


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.casefold())) - {
        "the", "and", "from", "for", "with", "extract", "https", "www", "com",
    }


def excerpt(text: str, keywords: set[str], limit: int) -> str:
    if len(text) <= limit or not keywords:
        return text[:limit]
    stride = max(1, limit // 2)
    start = max(range(0, len(text), stride),
                key=lambda i: len(terms(text[i:i + limit]) & keywords))
    return text[start:start + limit]


def collect(
    records: list[Evidence], url: str, method: str, text: str, objective: str,
    limits: WorkflowConfig, *, binary: bool = False,
) -> list[Evidence]:
    url = redact(url)
    content = "[Binary content omitted]" if binary else redact(text.strip())
    if not content:
        return records
    digest = hashlib.sha256(" ".join(content.split()).encode()).hexdigest()
    if any(e["source_url"] == url and e["metadata"].get("digest") == digest for e in records):
        return records
    item = Evidence(
        evidence_id=uuid4().hex, source_url=url, extraction_method=method,
        timestamp=utc_now(), content_type="binary" if binary else "text",
        content=excerpt(content, terms(objective), limits.evidence_chars),
        metadata={"digest": digest, "original_chars": len(content),
                  "truncated": len(content) > limits.evidence_chars},
    )
    return [*records, item]


def select_evidence(
    records: list[Evidence], objective: str, limits: WorkflowConfig,
) -> tuple[str, dict[str, str]]:
    """Return JSON lines and only the IDs actually visible to the evaluator."""
    keywords = terms(objective)
    ranked = sorted(
        (e for e in records if e["content_type"] == "text" and e["content"].strip()),
        key=lambda e: len(terms(e["content"]) & keywords), reverse=True,
    )
    remaining = limits.context_chars
    lines, visible = [], {}
    for item in ranked:
        header = {"id": item["evidence_id"], "url": item["source_url"], "text": ""}
        room = remaining - len(json.dumps(header, ensure_ascii=False)) - bool(lines)
        if room <= 0:
            continue
        snippet = excerpt(item["content"], keywords, min(room, limits.snippet_chars))
        while snippet.strip():
            line = json.dumps({**header, "text": snippet}, ensure_ascii=False)
            excess = len(line) + bool(lines) - remaining
            if excess <= 0:
                remaining -= len(line) + bool(lines)
                visible[item["evidence_id"]] = snippet
                lines.append(line)
                break
            snippet = snippet[:max(1, len(snippet) - excess)] if len(snippet) > 1 else ""
    return "\n".join(lines), visible
