import json

from orchestration.config import WorkflowConfig
from orchestration.evidence import collect, select_evidence


def test_deduplication_is_source_aware():
    limits = WorkflowConfig()
    records = []
    for url, text in [("a", ""), ("a", " Blue  tea "), ("a", "Blue tea"), ("b", "Blue tea")]:
        records = collect(records, "https://" + url, "snapshot", text, "tea", limits)
    assert len(records) == len({r["evidence_id"] for r in records}) == 2
    assert records[0]["content"] == "Blue  tea"
    assert records[1]["source_url"] == "https://b"


def test_earlier_evidence_and_bounded_json():
    limits = WorkflowConfig(context_chars=210, snippet_chars=90)
    records = []
    for i in range(12):
        text = "Darjeeling" if not i else "Newer unrelated text"
        records = collect(records, f"https://site/{i}", "snapshot", text + '"\\' * 100, "tea", limits)
    context, ids = select_evidence(records, "Darjeeling", limits)
    assert len(context) <= limits.context_chars
    assert "Darjeeling" in context and records[0]["evidence_id"] in ids
    assert {json.loads(line)["id"] for line in context.splitlines()} == set(ids)
    assert select_evidence(records, "Tea", WorkflowConfig(context_chars=5)) == ("", {})


def test_binary_and_oversized_text():
    limits = WorkflowConfig(evidence_chars=100)
    records = collect([], "https://a", "snapshot", "raw bytes", "", limits, binary=True)
    assert select_evidence(records, "data", limits) == ("", {})
    assert "raw bytes" not in str(records)
    records = collect(records, "https://a", "snapshot", "noise " * 2000 + "oolong", "oolong", limits)
    assert "oolong" in records[-1]["content"]
    assert len(records[-1]["content"]) <= 100 and records[-1]["metadata"]["truncated"]
