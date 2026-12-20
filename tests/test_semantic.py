import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from conftest import Browser, Model, api_client, evaluation, reply
from test_inference import FAST, STRONG
from test_parallel import PAIR, Sessions
from test_recovery import ProviderError
from test_routing import registry
from test_streaming import parse

from orchestration.config import WorkflowConfig
from orchestration.graph import run_orchestrator_execution
from orchestration.model_registry import Registry, RoutingPolicy
from orchestration.state import ExecutionResult

pytestmark = pytest.mark.anyio
SOURCE = "Product Alpha provides encryption."
PARAPHRASE = "Product Alpha offers encryption."
OBJECTIVE = "Read https://example.org"
RUN = "/api/v1/runs"


def draft(*claims, kind="FACTUAL"):
    def answer(data):
        result = evaluation(summary_markdown="Do not publish this draft.")(data)
        original = result["findings"][0]
        result["findings"] = [dict(original, claim_text=text, claim_type=kind) for text in claims]
        return result
    return answer


def verdict(*statuses, bad_id=False):
    def answer(data):
        items = json.loads(data)["claims"]
        return {"verdicts": [
            {"claim_id": item["claim_id"], "evidence_ids": ["other"] if bad_id else item["evidence_ids"],
             "status": status, "reason": "untrusted verifier explanation"}
            for status, item in zip(statuses, items)
        ]}
    return answer


async def execute(answers, *, model=None, catalog=None, browser=None, **limits):
    model = model or Model()
    model.answers = answers
    browser = browser or Browser()
    browser.responses[1] = reply(SOURCE)
    return await run_orchestrator_execution(
        OBJECTIVE, mcp_agent=browser, model=model, registry=catalog,
        config=WorkflowConfig(backoff=0, max_retries=limits.pop("max_retries", 0), **limits),
    )


@pytest.mark.parametrize("status", ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONTRADICTED",
                                    "INSUFFICIENT_EVIDENCE", "UNVERIFIED"])
async def test_semantic_verdict_is_bound_to_exact_evidence(status, model, browser):
    result = await execute([draft(PARAPHRASE), verdict(status)], model=model, browser=browser)
    claim, = result.claims
    assert claim.verification_status == status and claim.verification_method == "semantic"
    assert bool(claim.verified_evidence_ids) == (status == "SUPPORTED")
    assert (result.workflow_status == "SUCCESS") == (status == "SUPPORTED")
    assert (PARAPHRASE in result.final_report) == (status == "SUPPORTED")
    assert "untrusted verifier" not in result.model_dump_json()
    assert result.verification_metrics.verification_model_calls == 1
    assert result.model_call_count == 2 and len(browser.calls) == 2
    review = json.loads(model.prompts[1])
    assert review["objective"] == OBJECTIVE and review["claims"][0]["quotes"] == [SOURCE]
    assert "Do not publish" not in result.final_report


async def test_inference_is_separate_from_direct_facts():
    result = await execute([draft(PARAPHRASE, kind="INFERENCE"), verdict("SUPPORTED")])
    assert "Supported interpretations" in result.final_report and "Verified findings" not in result.final_report


@pytest.mark.parametrize("response", [
    verdict("SUPPORTED", bad_id=True), {"verdicts": []}, ProviderError(401), asyncio.TimeoutError(),
])
async def test_review_failure_retains_deterministic_results(response):
    result = await execute([draft(SOURCE, PARAPHRASE), response])
    assert result.workflow_status == "PARTIAL"
    assert [c.verification_status for c in result.claims] == ["SUPPORTED", "UNVERIFIED"]
    assert result.model_usage.failed_calls == 1 and result.verification_metrics.verification_model_calls == 1
    assert result.tool_call_count == 2 and "Do not publish" not in result.final_report
    assert any("review" in text for text in result.verification_limitations)


async def test_mandatory_citation_check_cannot_be_overridden():
    def invalid(data):
        result = draft(PARAPHRASE, SOURCE)(data)
        result["findings"][0]["evidence_id"] = "foreign"
        return result

    result = await execute([invalid, verdict("SUPPORTED")])
    assert result.model_call_count == 1 and result.workflow_status == "PARTIAL"
    assert result.verification_metrics.citation_validity_rate == 0.5
    assert len(result.citations) == 1 and result.claims[0].verification_status == "UNSUPPORTED"
    assert "foreign" not in result.final_report and SOURCE in result.final_report


async def test_polarity_rejection_cannot_enter_semantic_batch():
    result = await execute([draft("Product Alpha does not provide encryption.", PARAPHRASE), verdict("SUPPORTED")])
    assert result.workflow_status == "PARTIAL" and result.verification_metrics.verification_model_calls == 1
    assert [c.verification_status for c in result.claims] == ["CONTRADICTED", "SUPPORTED"]


async def test_shared_ceiling_includes_review_retries_and_keeps_evidence():
    for cap in [1, 2]:
        result = await execute([draft(SOURCE, PARAPHRASE), ProviderError(429), verdict("SUPPORTED")],
                               catalog=registry(FAST, limit=cap), max_retries=2)
        assert result.workflow_status == "BUDGET_EXCEEDED" and result.model_call_count == cap
        assert result.verification_metrics.verification_model_calls == cap - 1
        assert result.claims[0].verified_evidence_ids and result.claims[1].verification_status == "UNVERIFIED"
        assert result.tool_call_count == 2


async def test_batched_review_honors_logical_limit_and_individual_results(provider):
    policy = RoutingPolicy(verification_batch_size=2)
    answers = [draft(*[PARAPHRASE] * 5), verdict("SUPPORTED", "PARTIALLY_SUPPORTED"),
               verdict("INSUFFICIENT_EVIDENCE", "CONTRADICTED")]
    result = await execute(answers, catalog=Registry(provider, policy))
    assert result.model_call_count == 3 and result.verification_metrics.verification_model_calls == 2
    assert [c.verification_status for c in result.claims] == [
        "SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "CONTRADICTED", "UNVERIFIED",
    ]
    assert result.verification_metrics.claim_support_rate == 0.2 and result.workflow_status == "PARTIAL"


@pytest.mark.parametrize("enabled", [False, True])
async def test_disabled_or_too_small_context_never_approves_ambiguous_claim(provider, enabled):
    catalog = Registry(provider, RoutingPolicy(max_verification_batches=2 if enabled else 0))
    result = await execute([draft(PARAPHRASE)], catalog=catalog, context_chars=180)
    assert result.workflow_status == "PARTIAL" and result.model_call_count == 1
    assert result.claims[0].verification_status == "UNVERIFIED"


@pytest.mark.parametrize("independent", [False, True])
async def test_permitted_second_profile_and_fallback_without_browser_replay(browser, independent):
    catalog = registry(FAST, STRONG)
    catalog.policy = catalog.policy.model_copy(update={"independent_review": independent})
    clients = {"fast": Model(), "strong": Model()}
    clients["fast"].answers = [draft(PARAPHRASE), ProviderError(429)]
    clients["strong"].answers = [verdict("SUPPORTED")]
    browser.responses[1] = reply(SOURCE)
    result = await run_orchestrator_execution(
        OBJECTIVE, registry=catalog, profile_factory=lambda p: clients[p.profile_id], mcp_agent=browser,
        config=WorkflowConfig(backoff=0),
    )
    assert result.workflow_status == "SUCCESS" and len(browser.calls) == 2
    assert len(clients["strong"].prompts) == 1 and len(clients["fast"].prompts) == (1 if independent else 2)
    assert result.model_usage.fallback_attempts == int(not independent)
    assert result.verification_metrics.verification_model_calls == (1 if independent else 2)


async def test_cancelling_review_closes_owned_browser_and_counts_attempts():
    entered, closed = asyncio.Event(), asyncio.Event()
    model, browser, output = Model(), Browser(), []
    browser.responses[1] = reply(SOURCE)
    initial = model.ainvoke
    model.answers = [draft(SOURCE, PARAPHRASE)]

    async def invoke(messages):
        if model.answers:
            return await initial(messages)
        entered.set()
        await asyncio.Event().wait()

    @asynccontextmanager
    async def session():
        try:
            yield browser
        finally:
            closed.set()

    model.ainvoke = invoke
    task = asyncio.create_task(run_orchestrator_execution(
        OBJECTIVE, model=model, client_factory=session, on_event=output.append,
    ))
    await asyncio.wait_for(entered.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set() and output[-1]["error_category"] == "cancelled"
    assert output[-1]["result"]["model_call_count"] == 2 and len(browser.calls) == 2
    assert output[-1]["result"]["verification_metrics"]["verification_model_calls"] == 1


@pytest.mark.parametrize("disagreement", [True, False])
async def test_parallel_conflict_only_satisfies_explicit_disagreement(app_factory, disagreement):
    sessions = Sessions(2)
    sessions.behaviors = {"https://a.org": "Price is $20 per month.", "https://b.org": "Price is $25 per month."}
    app = app_factory(client_factory=sessions.open, isolated_sessions=True)
    async with api_client(app) as client:
        objective = PAIR + (" and identify disagreements" if disagreement else "")
        result = ExecutionResult.model_validate((await client.post(RUN, json={"objective": objective})).json())
    assert result.workflow_status == ("SUCCESS" if disagreement else "PARTIAL")
    assert result.verification_metrics.unresolved_conflicts == 1
    assert result.verification_metrics.conflicting_claims == 2 and result.model_call_count == 1
    assert "Available sources disagree" in result.final_report and "Verified findings" not in result.final_report
    assert [c.worker_id for c in result.citations] == ["worker-1", "worker-2"]
    assert [c.task_id for c in result.citations] == ["source-1", "source-2"]
    assert [c.evidence_id for c in result.citations] == [e["evidence_id"] for e in result.evidence]


async def test_api_config_openapi_and_streaming_verification(client, browser, model):
    config = (await client.get("/api/v1/config")).json()["verification"]
    assert config["semantic_available"] and config["max_batches"] == 2
    assert len(config["supported_statuses"]) == 7
    schema = (await client.get("/openapi.json")).json()["components"]["schemas"]
    assert {"Claim", "Citation", "Conflict", "VerificationMetrics"} <= schema.keys()
    browser.responses[1] = reply(SOURCE)
    model.answers = [draft(PARAPHRASE), verdict("SUPPORTED")]
    events = parse((await client.post(RUN + "/stream", json={"objective": OBJECTIVE})).text)
    kinds = [e["event_type"] for e in events]
    assert [k for k in kinds if k not in {"model_selected", "model_call_started", "model",
                                          "cost_updated", "model_usage_recorded"}][-9:] == [
        "verification_started", "claims_extracted", "citations_validated", "numerical_checks_completed",
        "semantic_verification_started", "semantic_verification_completed", "verification_completed",
        "report_generated", "terminal",
    ]
    result = ExecutionResult.model_validate(events[-1]["result"])
    assert kinds.count("terminal") == 1 and result.execution_steps == events[:-1]
    assert result.verification_metrics.verification_model_calls == 1 and result.model_call_count == 2
    assert SOURCE not in json.dumps(events[:-1])


async def test_incomplete_parallel_collection_retains_verified_finding(app_factory):
    sessions = Sessions(2)
    sessions.behaviors["https://b.org"] = "fail"
    app = app_factory(client_factory=sessions.open, isolated_sessions=True)
    async with api_client(app) as client:
        result = (await client.post(RUN, json={"objective": PAIR})).json()
    assert result["workflow_status"] == "PARTIAL"
    assert result["verification_metrics"]["source_coverage"] == 0.5
    assert result["verification_metrics"]["supported_claims"] == 1
    assert result["citations"][0]["worker_id"] == "worker-1" and len(sessions.opened) == 2


async def test_repair_does_not_erase_original_draft_counts(browser):
    def invented(data):
        response = draft(SOURCE, SOURCE)(data)
        response["findings"][0]["quote"] = "not recorded"
        return response

    first, backup = Model(), Model()
    first.answers = [invented]
    backup.answers = [draft(SOURCE)]
    browser.responses[1] = reply(SOURCE)
    result = await run_orchestrator_execution(
        OBJECTIVE, mcp_agent=browser, registry=registry(FAST, STRONG),
        profile_factory=lambda p: first if p == FAST else backup, config=WorkflowConfig(backoff=0),
    )
    assert result.workflow_status == "SUCCESS"
    assert result.verification_metrics.initial_draft_findings == 2
    assert result.verification_metrics.initial_invalid_citations == 1
    assert result.verification_metrics.published_findings == 1 and len(browser.calls) == 2


async def test_inflight_review_progress_and_asgi_disconnect(app_factory):
    browser, model = Browser(), Model()
    browser.responses[1] = reply(SOURCE)
    model.answers = [draft(PARAPHRASE)]
    original = model.ainvoke
    progress, cancelled, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def invoke(messages):
        if model.answers:
            return await original(messages)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    @asynccontextmanager
    async def owned():
        try:
            yield browser
        finally:
            closed.set()

    model.ainvoke = invoke
    app = app_factory(client_factory=owned, model_factory=lambda: model)
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps({"objective": OBJECTIVE}).encode()})

    async def send(message):
        if message.get("body", b"").startswith(b"event: semantic_verification_started"):
            progress.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": RUN + "/stream",
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    before = asyncio.all_tasks()
    task = asyncio.create_task(app(scope, messages.get, send))
    try:
        await asyncio.wait_for(progress.wait(), 4)
        assert not closed.is_set() and not task.done()
        messages.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(task, 4)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert cancelled.is_set() and closed.is_set() and not (asyncio.all_tasks() - before)


async def test_no_source_reached_measures_missing_coverage(app_factory):
    sessions = Sessions(2)
    sessions.behaviors = {"https://a.org": "fail", "https://b.org": "fail"}
    async with api_client(app_factory(client_factory=sessions.open, isolated_sessions=True)) as client:
        result = (await client.post(RUN, json={"objective": PAIR})).json()
    assert result["workflow_status"] == "FAILED"
    assert result["verification_metrics"]["required_source_count"] == 2
    assert result["verification_metrics"]["source_coverage"] == 0.0
    assert result["verification_metrics"]["citation_validity_rate"] is None


async def test_empty_metrics_have_no_fabricated_ratios(client):
    result = (await client.post(RUN, json={"objective": "Buy a book"})).json()
    metrics = result["verification_metrics"]
    assert metrics["total_claims"] == 0 and metrics["claim_support_rate"] is None
    assert metrics["citation_validity_rate"] is metrics["source_coverage"] is None
