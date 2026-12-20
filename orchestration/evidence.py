"""Bounded, source-aware in-memory evidence and deterministic text selection."""

import hashlib
import json
import re
from uuid import uuid4

from .config import WorkflowConfig
from .state import Evidence, WorkerResult, utc_now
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


def merge_evidence(workers: list[WorkerResult]) -> list[Evidence]:
    """Keep distinct citations per confirmed source, even for identical page text."""
    merged = []
    seen = {}
    for worker in workers:
        for item in worker.evidence:
            metadata = item["metadata"]
            metadata.update(task_id=worker.task_id, worker_id=worker.worker_id, target_url=worker.target_url)
            key = (item["source_url"], item["content_type"], metadata["digest"])
            if key in seen:
                original = seen[key]
                original["metadata"]["also_collected_by"] = ", ".join(filter(None, [
                    original["metadata"].get("also_collected_by"), worker.task_id + "/" + worker.worker_id,
                ]))
                item["evidence_id"] = original["evidence_id"]
                continue
            item["evidence_id"] = f"{worker.execution_id}-{len(merged) + 1}"
            seen[key] = item
            merged.append(item)
    return merged


def select_evidence(
    records: list[Evidence], objective: str, limits: WorkflowConfig,
) -> tuple[str, dict[str, str]]:
    """Return JSON lines and only the IDs actually visible to the evaluator."""
    keywords = terms(objective)
    ranked = [e for e in records if e["content_type"] == "text" and e["content"].strip()]
    diverse = any("task_id" in item["metadata"] for item in ranked)
    if not diverse:
        ranked.sort(key=lambda e: len(terms(e["content"]) & keywords), reverse=True)
    headers = [{"id": e["evidence_id"], "url": e["source_url"], "text": ""} for e in ranked]
    sizes = [len(json.dumps(header, ensure_ascii=False)) for header in headers]
    remaining = limits.context_chars
    overhead = sum(sizes) + len(sizes) - 1
    lines, visible = [], {}
    for index, (item, header) in enumerate(zip(ranked, headers)):
        base = sizes[index] + bool(lines)
        room = remaining - base
        if diverse:
            share = (remaining - overhead) // (len(ranked) - index)
            overhead -= base
            room = min(room, max(1, share))
        allowance = room + base
        if room <= 0:
            continue
        snippet = excerpt(item["content"], keywords, min(room, limits.snippet_chars))
        while snippet.strip():
            line = json.dumps({**header, "text": snippet}, ensure_ascii=False)
            excess = len(line) + bool(lines) - allowance
            if excess <= 0:
                remaining -= len(line) + bool(lines)
                visible[item["evidence_id"]] = snippet
                lines.append(line)
                break
            snippet = snippet[:max(1, len(snippet) - excess)] if len(snippet) > 1 else ""
    return "\n".join(lines), visible
