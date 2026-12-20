import asyncio
from contextlib import asynccontextmanager

import pytest
from conftest import Browser, Model, api_client, evaluation, reply
from test_inference import FAST, STRONG, raw
from test_routing import profile, registry
from test_streaming import parse

from orchestration.config import ConfigurationError

pytestmark = pytest.mark.anyio
RUN = "/api/v1/runs"
PREVIEW = "/api/v1/routing/preview"


@pytest.mark.parametrize("objective,level,strategy", [
    ("Extract the page title from https://example.com", "simple", "lightweight"),
    ("Extract five GitHub trending repositories with names, descriptions, languages and star counts",
     "moderate", "standard"),
    ("Compare five AI frameworks across their official documentation and verify contradictory claims",
     "complex", "enhanced"),
])
async def test_preview_without_clients(app_factory, objective, level, strategy):
    def forbidden():
        pytest.fail("Preview created a client")

    async with api_client(app_factory(client_factory=forbidden, model_factory=forbidden)) as client:
        response = await client.post(PREVIEW, json={"objective": objective})
        plan = response.json()
        assert plan == (await client.post(PREVIEW, json={"objective": objective})).json()
        assert plan["complexity"]["complexity_level"] == level and plan["strategy"] == strategy
        assert len(plan["planned_routes"]) == 4
        assert "dummy-local" not in response.text and "Single model" in plan["warnings"][0]
        assert "execution_id" not in plan and plan["execution_mode"] == "auto"


@pytest.mark.parametrize("mode,strategy", [
    ("auto", "lightweight"), ("balanced", "standard"), ("accuracy", "enhanced"), ("economy", "lightweight"),
])
async def test_stream_uses_preview_policy_and_budget(app_factory, mode, strategy):
    catalog = registry(FAST, STRONG)
    body = {"objective": "Find price at example.org", "execution_mode": mode}
    app = app_factory(registry_loader=lambda _: catalog, profile_factory=lambda p: Model())
    async with api_client(app) as client:
        config = (await client.get("/api/v1/config")).json()
        assert mode in config["execution_modes"] and config["configured_profiles"] == 2
        assert not config["cross_provider_fallback"] and config["max_model_calls"] == 24
        preview = (await client.post(PREVIEW, json=body)).json()
        planned = next(r for r in preview["planned_routes"] if r["role"] == "evaluator")
        response = await client.post(RUN + "/stream", json=body)
        frames = parse(response.text)
    assert sum(e["event_type"] == "terminal" for e in frames) == 1
    actual, = [e["details"] for e in frames if e["event_type"] == "model_call_started"]
    assert planned == actual and planned["strategy"] == strategy
    result = frames[-1]["result"]
    assert result["workflow_status"] == "SUCCESS" and result["execution_mode"] == mode
    assert result["complexity"] == preview["complexity"] and result["model_call_count"] == 1
    assert result["execution_steps"] == frames[:-1]


@pytest.mark.parametrize("path", [PREVIEW, RUN, RUN + "/stream"])
async def test_no_client_policy_overrides(client, browser, path):
    for fields in [{"execution_mode": "expert"}, {"provider": "openai"}, {"model": "other"},
                   {"allow_cross_provider_fallback": True}, {"max_model_calls": 300}]:
        response = await client.post(path, json={"objective": "Read example.org", **fields})
        assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert browser.discoveries == 0


async def test_incompatible_profiles_and_invalid_server_policy(app_factory, browser):
    def bad_config(_):
        raise ConfigurationError("internal private details")

    for loader in [bad_config, lambda _: registry(profile("tool", structured_output=False))]:
        async with api_client(app_factory(registry_loader=loader)) as client:
            response = await client.post(RUN, json={"objective": "Read example.org"})
            assert response.status_code == 503 and "private" not in response.text
            assert "routing_configuration" in (await client.get("/ready")).json()["unavailable"]
    assert not browser.calls


async def test_review_preserves_requested_mode_without_planning_calls(client, browser, model):
    data = {"objective": "Submit a form at example.org", "execution_mode": "accuracy"}
    plan = (await client.post(PREVIEW, json=data)).json()
    assert not plan["planned_routes"] and not plan["requires_browser"]
    result = (await client.post(RUN, json=data)).json()
    assert result["execution_mode"] == "accuracy" and result["workflow_status"] == "HUMAN_REVIEW_REQUIRED"
    assert not browser.discoveries and not model.prompts


async def test_missing_registry_preview_error_is_sanitized(app_factory):
    def broken(provider):
        raise ConfigurationError("sensitive routing configuration")
    async with api_client(app_factory(registry_loader=broken)) as client:
        response = await client.post(PREVIEW, json={"objective": "Read example.org"})
        assert response.status_code == 503 and "sensitive" not in response.text


async def test_independent_concurrent_strategies_usage_and_evidence(app_factory):
    entered = asyncio.Event()
    sessions = []

    @asynccontextmanager
    async def browser_factory():
        browser = Browser()
        sessions.append(browser)

        async def wait_for_both():
            if len(sessions) == 2:
                entered.set()
            await entered.wait()
            return reply("Page URL: " + browser.calls[0][1]["url"])

        async def snapshot():
            return reply("Price from " + browser.calls[0][1]["url"])

        browser.responses = [wait_for_both, snapshot]
        yield browser

    def model_factory(selected):
        client = Model()
        tokens = 10 if selected.profile_id == "fast" else 40
        client.answers = [raw(evaluation(), prompt_tokens=tokens, completion_tokens=3, total_tokens=tokens + 3)]
        return client

    app = app_factory(client_factory=browser_factory, registry_loader=lambda _: registry(FAST, STRONG),
                      profile_factory=model_factory)
    async with api_client(app) as client:
        responses = await asyncio.wait_for(asyncio.gather(
            client.post(RUN, json={"objective": "Find price at one.org"}),
            client.post(RUN, json={"objective": "Find price at two.org", "execution_mode": "accuracy"}),
        ), 5)
    first, second = [r.json() for r in responses]
    assert first["execution_id"] != second["execution_id"]
    for result, site, strategy, name, tokens in [
        (first, "one", "lightweight", "fast", 13), (second, "two", "enhanced", "strong", 43),
    ]:
        assert result["strategy"] == strategy and result["workflow_status"] == "SUCCESS"
        assert result["model_usage"]["total_tokens"] == tokens
        assert result["evidence"][0]["source_url"] == f"https://{site}.org"
        actual, = [e for e in result["execution_steps"] if e["event_type"] == "model"]
        assert actual["details"]["model"] == name
