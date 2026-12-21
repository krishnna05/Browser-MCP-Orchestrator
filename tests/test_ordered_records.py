"""Replay structured snapshots and provider failures without network access."""

from types import SimpleNamespace

import pytest
from conftest import evaluation, reply

from orchestration.graph import run_orchestrator_execution
from test_recovery import ProviderError

pytestmark = pytest.mark.anyio
URL = "https://github.com/trending"
OBJECTIVE = "List the first five repositories and their descriptions from " + URL


def article(number):
    return f"""  - article [ref=e{number}]:
    - heading [level=2] [ref=e1]:
      - link "sample / repo-{number}" [ref=e2] [cursor=pointer]:
        - /url: /sample/repo-{number}
    - paragraph [ref=e3]: Example description {number}. More detail follows.
    - generic [ref=e4]: {"x" * 950}
"""


def page(browser, snapshot, url=URL):
    browser.responses = [reply("Page URL: " + url), reply("### Snapshot\n- main:\n" + snapshot)]


@pytest.mark.parametrize("mode", ["auto", "balanced", "economy", "accuracy"])
async def test_ordered_repositories_beyond_short_excerpt(browser, model, mode):
    page(browser, "".join(article(n) for n in range(1, 7)))
    result = await run_orchestrator_execution(
        OBJECTIVE, mcp_agent=browser, model=model, execution_mode=mode, parallelism="parallel",
    )
    assert result.workflow_status == "SUCCESS"
    assert result.model_call_count == result.retry_count == len(model.prompts) == 0
    assert result.tool_call_count == 2 and len(result.claims) == 5
    assert result.verification_metrics.valid_citation_count == 5
    assert all(req.coverage_status == "SATISFIED" for req in result.requirement_coverage)
    assert "repo-6" not in result.final_report
    for i, claim in enumerate(result.claims, 1):
        assert claim.supporting_quotes == [f"sample / repo-{i}", f"Example description {i}. More detail follows."]
        assert claim.verified_evidence_ids == [result.evidence[0]["evidence_id"]]
        assert all(s in result.evidence[0]["content"] and s in result.citations[0].quotes
                   for s in claim.supporting_quotes)


async def test_quotes_preserve_authors(browser, model):
    url = "https://quotes.toscrape.com"
    page(browser, "".join(
        f"  - generic [ref=e1]:\n    - generic [ref=e2]: \u201cSaying {i}.\u201d\n"
        f"    - generic [ref=e3]:\n      - text: by Author {i}\n" for i in range(4)
    ), url + "/")
    result = await run_orchestrator_execution(
        "Extract the first three quotes and their authors from " + url, model=model, mcp_agent=browser,
    )
    assert result.workflow_status == "SUCCESS" and result.model_call_count == 0
    assert [c.supporting_quotes[1] for c in result.claims] == [f"Author {i}" for i in range(3)]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "url", "scope", "cropped", "mismatch"])
async def test_ambiguous_rows_fall_back_once_without_renavigation(browser, model, execute, problem):
    rows = [article(n) for n in range(6)]
    if problem == "missing":
        rows[1] = rows[1].replace("paragraph", "generic")
    if problem == "duplicate":
        rows[1] = rows[0]
    if problem == "mismatch":
        rows[1] = rows[1].replace("/sample/repo-1", "/sample/other")
    page(browser, "".join(rows), "https://other.org/" if problem == "url" else URL)
    objective = OBJECTIVE.replace("descriptions", "descriptions and stars") if problem == "scope" else OBJECTIVE
    model.answers = [evaluation(False, findings=[], missing_requirements=["More records"])]
    result, error = await execute(objective, evidence_chars=5000 if problem == "cropped" else 50000)
    assert result["workflow_status"] == "PARTIAL" and error == "incomplete"
    assert len(model.prompts) == 1 and len(browser.calls) == 2
    assert not result["completed_requirements"]


def limit(seconds):
    error = ProviderError(429)
    error.response = SimpleNamespace(headers={"retry-after": seconds})
    return error


async def test_provider_delay_respected(monkeypatch, model, execute):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("orchestration.recovery.asyncio.sleep", sleep)
    model.answers = [limit("9.1"), evaluation()]
    result, error = await execute()
    assert not error and result["workflow_status"] == "SUCCESS" and 10 in delays


async def test_provider_delay_outside_deadline(model, execute):
    model.answers = [limit("3600")]
    result, error = await execute(deadline=12)
    assert error == "rate_limit" and result["model_call_count"] == 1 and result["retry_count"] == 0
    assert "3600 seconds" in result["termination_reason"]


async def test_exhausted_quota_does_not_retry(model, execute):
    failure = ProviderError(429)
    failure.code = "insufficient_quota"
    model.answers = [failure]
    result, error = await execute()
    assert error == "rate_limit" and result["retry_count"] == 0
    assert "quota exhausted" in result["termination_reason"]


async def test_persistent_rate_limit_closes_after_one_same_profile_retry(model, execute):
    model.answers = [ProviderError(429)] * 3
    result, error = await execute()
    assert error == "rate_limit" and result["model_call_count"] == 2 and result["retry_count"] == 1
