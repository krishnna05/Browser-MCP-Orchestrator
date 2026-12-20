import json

import pytest
from conftest import api_client, evaluation, reply

from api.schemas import Settings
from orchestration.state import ExecutionResult, WorkflowStatus

pytestmark = pytest.mark.anyio
RUN = "/api/v1/runs"


async def test_liveness_never_loads_configuration(app_factory):
    def forbidden():
        pytest.fail("Liveness cannot depend on configuration")

    async with api_client(app_factory(provider_loader=forbidden)) as client:
        response = await client.get("/health")
    assert response.json() == {
        "status": "healthy", "service": "browser-mcp-orchestrator", "version": "0.2.0",
    }


async def test_ready_is_local_and_config_has_no_secrets(client, browser, model):
    readiness = await client.get("/ready")
    assert readiness.status_code == 200
    assert readiness.json() == {
        "status": "ready", "configuration_present": True, "unavailable": [],
        "provider_connection": "unverified", "browser_connection": "unverified",
    }
    config = await client.get("/api/v1/config")
    assert config.status_code == 200 and "dummy-local" not in config.text
    assert config.json()["model"] == "dummy-model" and config.json()["provider"] == "groq"
    assert config.json()["terminal_statuses"] == [s.value for s in WorkflowStatus]
    assert config.json()["streaming"] and browser.discoveries == 0 and not model.prompts


async def test_schema_and_docs(client):
    for path in ("/docs", "/redoc"):
        response = await client.get(path)
        assert response.status_code == 200 and "/openapi.json" in response.text
    schema = (await client.get("/openapi.json")).json()
    assert schema["info"]["version"] == "0.2.0"
    assert set(schema["paths"]) == {
        "/health", "/ready", "/api/v1/config", RUN, RUN + "/stream", "/api/v1/routing/preview",
        "/api/v1/history", "/api/v1/history/{execution_id}", "/api/v1/history/{execution_id}/usage",
        "/api/v1/history/{execution_id}/export",
        "/api/v1/benchmarks", "/api/v1/benchmarks/{experiment_id}",
        "/api/v1/benchmarks/{experiment_id}/comparison", "/api/v1/benchmarks/{experiment_id}/export",
        *("/api/v1/analytics/" + view for view in ("overview", "models", "agents", "strategies", "trends")),
    }
    request = schema["components"]["schemas"]["RunRequest"]
    assert request["required"] == ["objective"] and not request["additionalProperties"]
    for suffix, kind in [("", "application/json"), ("/stream", "text/event-stream")]:
        route = schema["paths"][RUN + suffix]["post"]
        assert route["requestBody"]["required"]
        assert list(route["responses"]["200"]["content"]) == [kind]
        for status in ("422", "429", "500", "503"):
            assert list(route["responses"][status]["content"]) == ["application/json"]


@pytest.mark.parametrize("outcome", list(WorkflowStatus))
async def test_api_keeps_terminal_outcome(client, model, browser, outcome):
    body = {"objective": "  Read example.org  ", "timeout_seconds": 10}
    if outcome == "PARTIAL":
        model.answers = [evaluation(False), {"next_node": "evaluator", "instruction": "Check again"}]
    elif outcome == "FAILED":
        browser.responses = [reply("private failure", error=True)]
    elif outcome == "BUDGET_EXCEEDED":
        body["max_iterations"] = 1
    elif outcome == "HUMAN_REVIEW_REQUIRED":
        body["objective"] = "Submit the form on example.org"
    response = await client.post(RUN, json=body)
    assert response.status_code == 200
    result = ExecutionResult.model_validate_json(response.content)
    assert result.workflow_status == outcome
    assert result.objective == body["objective"].strip()
    assert result.final_report.startswith("### " + outcome.value)
    assert result.termination_reason in result.final_report
    assert bool(result.missing_requirements) == (outcome != "SUCCESS")
    assert all(e["execution_id"] == result.execution_id for e in result.execution_steps)
    assert result.tool_call_count == len(browser.calls)
    if outcome == "PARTIAL":
        assert result.missing_requirements == ["Shipping"]
    if outcome == "BUDGET_EXCEEDED":
        assert result.iteration_count == 1 and not model.prompts
    if outcome == "SUCCESS":
        assert result.evidence[0]["source_url"] == "https://example.org/landing"


async def test_private_values_in_browser_observation_are_removed(client, browser):
    browser.responses[1] = reply("Blue tea 12\nC:\\Users\\Private\\file\n/home/user/file\napi_key: leaked")
    result = (await client.post(RUN, json={"objective": "Find tea at example.org"})).json()
    assert result["workflow_status"] == "SUCCESS"
    assert all(value not in json.dumps(result) for value in ("Private", "/home/user", "leaked"))


async def test_settings_and_lower_server_limits(monkeypatch, app_factory, browser):
    monkeypatch.setenv("API_MAX_OBJECTIVE_LENGTH", "18")
    monkeypatch.setenv("API_WORKFLOW_TIMEOUT", "9")
    monkeypatch.setenv("API_MAX_ITERATIONS", "3")
    settings = Settings.from_env()
    async with api_client(app_factory(settings=settings)) as client:
        for extra in [{"max_iterations": 4}, {"timeout_seconds": 10}, {"objective": "x" * 19}]:
            response = await client.post(RUN, json={"objective": "Test", **extra})
            assert response.status_code == 422
        assert browser.discoveries == 0
        config = (await client.get("/api/v1/config")).json()
        assert (config["workflow_timeout"], config["max_objective_length"]) == (9, 18)
