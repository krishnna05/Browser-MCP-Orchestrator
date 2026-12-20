import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from conftest import reply, tool

from orchestration import tools
from orchestration.graph import run_orchestrator_execution
from orchestration.recovery import Failure
from orchestration.tools import partition_mcp_tools, validate_tool


def test_default_playwright_args_isolate_browser_state(monkeypatch):
    server = {"command": "npx", "args": ["@playwright/mcp@latest", "--headless"]}
    monkeypatch.setattr(tools, "read_yaml", lambda _: {"mcp": {"servers": {"playwright": server}}})
    first = tools.browser_parameters()
    second = tools.browser_parameters()
    assert first.args == second.args == [*server["args"], "--isolated"]
    assert "--isolated" not in server["args"]


def test_discovery_is_exact_and_schema_checked(browser):
    tools = partition_mcp_tools(browser.tools + [tool("something_navigate"), tool("browser_snapshot_delete")])
    assert [len(schemas) for schemas in tools.values()] == [1, 1]
    url = "https://example.org"
    assert validate_tool(tools, "navigator", "browser_navigate", {"url": url}, url) == browser.tools[0].name
    with pytest.raises(Failure, match="schema"):
        validate_tool(tools, "navigator", "navigate", {"url": 99}, url)
    with pytest.raises(Failure, match="snapshot"):
        validate_tool(tools, "extractor", "snapshot", {"filename": "out"}, url)


@pytest.mark.parametrize("role,name", [
    ("extractor", "browser_navigate"), ("supervisor", "snapshot"), ("evaluator", "navigate"),
    ("extractor", "browser_evaluate"), ("navigator", "run_code"),
])
def test_forbidden_roles_and_actions(browser, role, name):
    with pytest.raises(Failure):
        validate_tool(partition_mcp_tools(browser.tools), role, name, {}, "")


@pytest.mark.parametrize("url", ["file:///page", "javascript:void(0)", "https://user:pass@host/", "http://a:bad"])
def test_unsafe_navigation_denied(browser, url):
    with pytest.raises(Failure):
        validate_tool(partition_mcp_tools(browser.tools), "navigator", "navigate", {"url": url}, url)


def test_remote_references_are_never_fetched():
    tools = partition_mcp_tools([tool("browser_snapshot", **{"$ref": "https://invalid.example"})])
    with pytest.raises(Failure, match="External"):
        validate_tool(tools, "extractor", "snapshot", {}, "")


@pytest.mark.anyio
@pytest.mark.parametrize("tools", [[], [tool("browser_navigate")], [tool("browser_snapshot")]])
async def test_missing_tool_is_explicit(execute, browser, tools):
    browser.tools = tools
    result, error = await execute()
    assert error == "missing_tool" and result["workflow_status"] == "FAILED"


@pytest.mark.anyio
@pytest.mark.parametrize("response,category", [
    (reply("unconfirmed"), "missing_observation"),
    (reply("Page URL: https://false.org", error=True), "navigation"),
])
async def test_failed_navigation_never_assumes_target(execute, browser, response, category):
    browser.responses = [response] * 3
    result, error = await execute()
    assert error == category and result["workflow_status"] == "FAILED"
    assert not result["evidence"] and all(e["source_url"] is None for e in result["execution_steps"])
    assert result["model_call_count"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("response,category", [
    (reply("  "), "empty_extraction"),
    (reply("Page URL: https://example.org"), "empty_extraction"),
    (reply("raw error containing sensitive-value", error=True), "mcp_error"),
    (reply("### Error\npermission denied"), "mcp_error"),
    (reply(image=True), "missing_evidence"),
    (reply("[Binary/Image Content: image/png]"), "missing_evidence"),
    (reply("### Page\n- Page URL: https://example.org\n### Snapshot\n```yaml\n```"), "empty_extraction"),
])
async def test_extraction_errors_not_evidence(execute, browser, response, category):
    browser.responses[1:] = [response] * 3
    result, error = await execute()
    assert error == category and result["workflow_status"] == "FAILED"
    assert result["model_call_count"] == 0
    assert "sensitive-value" not in json.dumps(result)
    assert "raw-binary" not in json.dumps(result)


@pytest.mark.anyio
async def test_redaction_in_observations_and_history(execute, browser, model):
    browser.responses = [
        reply("Page URL: https://example.org/path?token=private-query"),
        reply("Tea costs 12 dollars\nAuthorization: Bearer private-value\npassword=sensitive-value"),
    ]
    result, _ = await execute()
    assert result["workflow_status"] == "SUCCESS"
    for secret in ("private-query", "private-value", "sensitive-value"):
        assert secret not in json.dumps(result) and secret not in str(model.prompts)


@pytest.mark.anyio
async def test_paginated_discovery_with_cycle_detection(browser):
    async def pages(cursor=None):
        if not cursor:
            return NS(tools=browser.tools[:1], nextCursor="second")
        return NS(tools=browser.tools[1:])
    browser.list_tools = pages
    schemas = await tools.discover_tools(browser)
    assert schemas["navigator"] and schemas["extractor"]

    async def cyclic(cursor=None):
        return NS(tools=[], nextCursor="second")
    browser.list_tools = cyclic
    with pytest.raises(Failure, match="converge"):
        await tools.discover_tools(browser)


@pytest.mark.anyio
async def test_stdio_lifecycle_with_simulated_transport(monkeypatch, graph, model, browser):
    history = []

    @asynccontextmanager
    async def transport(params, errlog):
        assert params.command == "fake"
        history.append("open")
        try:
            yield ("read", "write")
        finally:
            history.append("close")

    @asynccontextmanager
    async def session(reader, writer):
        assert (reader, writer) == ("read", "write")
        try:
            yield browser
        finally:
            history.append("session closed")

    async def initialize():
        history.append("initialize")

    server = {"command": "fake", "args": []}
    browser.initialize = initialize
    browser.responses = [reply("permission denied", error=True)]
    monkeypatch.setattr(tools, "read_yaml", lambda _: {"mcp": {"servers": {"playwright": server}}})
    monkeypatch.setattr(tools, "stdio_client", transport)
    monkeypatch.setattr(tools, "ClientSession", session)
    result = await run_orchestrator_execution("Read example.org", model=model, compiled_graph=graph)
    assert result.workflow_status == "FAILED" and result.retry_count == 0
    assert history == ["open", "initialize", "session closed", "close"]

