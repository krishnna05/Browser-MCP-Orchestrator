"""Resolve references only against confirmed, execution-local stored text."""

import re
import unicodedata
from urllib.parse import urlsplit

from .state import Citation, Evidence, Finding
from .telemetry import redact
from .tools import valid_url

_QUOTES = str.maketrans("“”‘’", "\"\"''")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).translate(_QUOTES).split())


def original_quote(text: str, quote: str) -> tuple[str, str] | None:
    """Map a normalized match back to its verbatim span and enclosing sentence."""
    wanted = normalize(quote)
    if not wanted or len(wanted) > 512:
        return None
    normalized = normalize(text)
    match = re.search(r"(?<![\w$€£+−-])(?<!\d[.,])" + re.escape(wanted) + r"(?![\w%]|\.\d|,\d)", normalized)
    if not match:
        return None
    words = list(re.finditer(r"\S+", text))
    index = normalized[:match.start()].count(" ")
    first, last = words[index], words[index + wanted.count(" ")]
    left = match.start() - (normalized.rfind(" ", 0, match.start()) + 1)
    start = first.start() + left
    end = last.end() - len(normalized[match.end():].partition(" ")[0])
    if normalize(text[start:end]) != wanted:
        return None
    prefix = re.split(r"(?<=[.!?])\s+|\n", text[:start])[-1]
    suffix = "" if wanted.endswith((".", "!", "?")) else re.split(r"(?<=[.!?])\s+|\n", text[end:])[0]
    return text[start:end], prefix + text[start:end] + suffix


def confirmed(item: Evidence, execution_id: str) -> bool:
    meta, url = item["metadata"], item["source_url"]
    return (meta.get("execution_id") == execution_id and meta.get("confirmed_url") == url
            and valid_url(url) and redact(url) == url and item["content_type"] == "text"
            and bool(item["content"].strip()))


def resolve(
    finding: Finding, records: dict[str, Evidence], visible: dict[str, str], execution_id: str,
) -> tuple[str, str] | None:
    item = records.get(finding.evidence_id)
    if not item or not confirmed(item, execution_id):
        return None
    if finding.source_url is not None and finding.source_url != item["source_url"]:
        return None
    if normalize(finding.quote) not in normalize(visible.get(finding.evidence_id, "")):
        return None
    return original_quote(item["content"], finding.quote)


def citation(item: Evidence, number: int, quotes: list[str]) -> Citation:
    meta = item["metadata"]

    def label(name: str) -> str | None:
        match = re.search(rf"(?im)^(?:- )?{name}:[ \t]*([^\r\n]{{1,160}})$", item["content"])
        return redact(match[1].strip()) if match else None

    return Citation(
        number=number, evidence_id=item["evidence_id"], source_url=item["source_url"],
        domain=urlsplit(item["source_url"]).hostname, captured_at=item["timestamp"],
        worker_id=meta.get("worker_id"), task_id=meta.get("task_id"), quotes=quotes,
        title=label("(?:Page )?Title"), author=label("Author"), publication_date=label("Published"),
    )
