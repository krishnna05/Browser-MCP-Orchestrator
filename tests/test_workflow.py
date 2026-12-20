import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from conftest import evaluation, reply

from orchestration.state import ExecutionResult, create_initial_state

pytestmark = pytest.mark.anyio


def route(node):
    return {"next_node": node, "instruction": "Check shipping at example.org/shipping"}


def navigate(url):
    return NS(tool_calls=[{"name": "browser_navigate", "args": {"url": url}}])


def test_initial_state_is_serializable_and_independent():
    first, second = create_initial_state("  test "), create_initial_state("test")
    assert first["execution_id"] != second["execution_id"]
    assert first["objective"] == "test" and first["iteration_count"] == 0
    assert first["current_url"] is None and first["workflow_status"] is None
    assert first["next_node"] == "supervisor"
    assert first["evidence"] is not second["evidence"]
    assert json.loads(json.dumps(first)) == first


async def test_success_end_to_end(execute, browser, model):
    result, error = await execute()
    assert error is None
    assert result["workflow_status"] == "SUCCESS"
    assert result["completed_requirements"] == ["Price"]
    assert not result["missing_requirements"]
    assert result["iteration_count"] == 2
    assert browser.calls == [
        ("playwright-browser_navigate", {"url": "https://example.org"}),
        ("browser_snapshot", {}),
    ]
    assert model.bindings == ["EvaluatorDecision"]
    item, = result["evidence"]
    assert item["source_url"] == "https://example.org/landing"
    assert item["evidence_id"] in model.prompts[0] and item["content"] in model.prompts[0]
    assert item["source_url"] in result["final_report"]
    assert result["duration_ms"] > 0
    for key in ("started_at", "finished_at"):
        assert datetime.fromisoformat(result[key]).utcoffset() == timedelta(0)
    tools = [e for e in result["execution_steps"] if e["event_type"] == "tool"]
    assert len(tools) == 2
    assert all(0 <= e["duration_ms"] <= result["duration_ms"] for e in tools)
    assert all(e["execution_id"] == result["execution_id"] for e in tools)
    assert ExecutionResult.model_validate_json(json.dumps(result)).model_dump(mode="json") == result


async def test_partial_and_no_reassessment_without_progress(execute, model):
    model.answers = [evaluation(False), route("evaluator")]
    result, error = await execute()
    assert error == "no_progress" and result["workflow_status"] == "PARTIAL"
    assert result["missing_requirements"] == ["Shipping"]
    assert "Blue tea costs 12 dollars [1]" in result["final_report"]
    assert "Tea costs 12 dollars." not in result["final_report"]
    assert "Shipping" in model.prompts[-1] and len(model.prompts) == 2


async def test_planner_navigator_context_and_second_page(execute, model, browser):
    url = "https://example.org/shipping"
    model.answers = [evaluation(False), route("navigator"), navigate(url), route("extractor"),
                     evaluation()]
    browser.responses.extend([reply(f"Page URL: {url}"), reply("Shipping is free")])
    result, error = await execute("Find tea price at example.org and shipping at " + url)
    assert error is None and result["workflow_status"] == "SUCCESS"
    assert model.bindings[2] == ["playwright-browser_navigate"]
    assert len(result["evidence"]) == 2
    for prompt in model.prompts[1:3]:
        assert all(term in prompt for term in (
            "confirmed_url", "example.org/landing", "Blue tea", "Shipping",
            "iterations_left", "browser_snapshot", "untrusted_observation",
        ))
    assert "Shipping is free" in model.prompts[-1] and "Blue tea" in model.prompts[-1]


async def test_iteration_limit_before_evidence(execute, model):
    result, error = await execute(max_iterations=1)
    assert (result["workflow_status"], error) == ("BUDGET_EXCEEDED", "iteration_limit")
    assert not model.prompts and result["missing_requirements"]


async def test_iteration_limit_after_incomplete_evaluation(execute, model):
    model.answers = [evaluation(False)]
    result, error = await execute(max_iterations=2)
    assert error == "iteration_limit" and result["workflow_status"] == "BUDGET_EXCEEDED"
    assert result["missing_requirements"] == ["Shipping"]
    assert len(result["evidence"]) == 1 and len(model.prompts) == 1


@pytest.mark.parametrize("decision,category", [
    (RuntimeError("sensitive-value"), "model_error"),
    (evaluation(findings=[{"requirement": "Price", "quote": "tea", "evidence_id": "invented"}]), "invalid_evidence"),
    (evaluation(missing_requirements=["author"]), "inconsistent_evaluation"),
    (evaluation(summary_markdown=" "), "inconsistent_evaluation"),
    (evaluation(findings=[]), "inconsistent_evaluation"),
    ({"is_complete": "true"}, "malformed_response"),
])
async def test_evaluator_failure_never_succeeds(execute, model, decision, category):
    model.answers = [decision]
    result, error = await execute(max_retries=0)
    assert result["workflow_status"] == "PARTIAL" and error == category
    assert result["missing_requirements"] and result["evidence"]
    assert "sensitive-value" not in json.dumps(result)
    assert "SUCCESS" not in result["final_report"]


@pytest.mark.parametrize("node,error", [
    ("arbitrary", "malformed_response"), ("evaluator", "missing_evidence"),
    ("extractor", "missing_observation"),
])
async def test_invalid_or_premature_route(execute, model, node, error):
    model.answers = [route(node)]
    result, actual = await execute("Find the price", max_retries=0)
    assert error == actual and result["workflow_status"] == "FAILED"
    assert result["tool_call_count"] == 0


async def test_valid_id_cannot_support_fabricated_quote(execute, model):
    def fabricate(data):
        response = evaluation()(data)
        response["findings"][0]["quote"] = "No charge"
        return response

    model.answers = [fabricate]
    result, error = await execute()
    assert error == "invalid_evidence" and result["workflow_status"] == "PARTIAL"
    assert not result["completed_requirements"]


async def test_context_too_small_does_not_trigger_model(execute):
    result, error = await execute(context_chars=3)
    assert error == "missing_evidence" and result["model_call_count"] == 0


async def test_repeated_action(execute, model, browser):
    model.answers = [evaluation(False), route("extractor"), route("extractor")]
    browser.responses.append(reply("Blue tea costs 12 dollars"))
    result, error = await execute()
    assert error == "repeated_action" and result["workflow_status"] == "PARTIAL"
    assert len(browser.calls) == 3 and len(result["evidence"]) == 1


async def test_no_progress_limit(execute, model, browser):
    model.answers = [evaluation(False), route("extractor")]
    browser.responses.append(reply("Blue tea costs 12 dollars"))
    result, error = await execute(max_stagnant_steps=1)
    assert error == "no_progress" and len(result["evidence"]) == 1


async def test_consequential_objective_stops_before_discovery(execute, browser):
    result, error = await execute("Buy the tea at example.org")
    assert result["workflow_status"] == "HUMAN_REVIEW_REQUIRED" and error == "human_review"
    assert browser.discoveries == 0


@pytest.mark.parametrize("action,error", [
    (navigate("https://outside.org"), "human_review"),
    (NS(tool_calls=[{"name": "browser_click", "args": {}}]), "human_review"),
    (NS(tool_calls=[{"name": "browser_snapshot", "args": {}}]), "unauthorized_tool"),
    (NS(tool_calls=[{"name": "browser_magic", "args": {}}]), "missing_tool"),
    (NS(tool_calls=[]), "malformed_response"),
])
async def test_navigator_policy(execute, model, browser, action, error):
    model.answers = [route("navigator"), action]
    result, actual = await execute("Find tea")
    assert error == actual and not browser.calls
    assert result["workflow_status"] == ("HUMAN_REVIEW_REQUIRED" if error == "human_review" else "FAILED")
