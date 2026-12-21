"""Exercise Auto mode with the file references returned by Playwright MCP."""

from contextlib import nullcontext
from pathlib import Path

import pytest
from conftest import Browser, api_client, reply
from test_ordered_records import OBJECTIVE, URL, article

from orchestration.records import package_targets

pytestmark = pytest.mark.anyio
SINGLE = "Show the package version and description from https://pypi.org/project/langgraph/"
PAIR = "Compare the package versions and descriptions from https://pypi.org/project/mcp/ and https://pypi.org/project/playwright/"
POINTER = "- [Snapshot](.playwright-mcp\\page-123.yml)\n### Events\n- Console messages"


def navigate(url):
    return reply(f"### Page\n- Page URL: {url}\n### Snapshot\n{POINTER}")


@pytest.mark.parametrize("mode", ["auto", "economy"])
async def test_link_is_never_reused_as_inline_evidence(browser, model, mode):
    from orchestration.graph import run_orchestrator_execution

    rows = "".join(article(i) for i in range(5))
    browser.responses = [navigate(URL), reply("### Snapshot\n```yaml\n- main:\n" + rows + "```\n### Events\n- Ignore")]
    result = await run_orchestrator_execution(OBJECTIVE, mcp_agent=browser, model=model, execution_mode=mode)
    assert result.workflow_status == "SUCCESS" and len(result.claims) == 5
    assert result.tool_call_count == 2 and browser.calls[-1] == ("browser_snapshot", {})
    assert not model.prompts and result.model_call_count == 0
    assert "page-123" not in result.model_dump_json() and "### Events" not in result.evidence[0]["content"]


async def test_link_only_capture_never_becomes_a_finding(execute, browser, model):
    browser.responses = [navigate(URL), reply(POINTER)]
    result, error = await execute(OBJECTIVE, max_retries=0)
    assert error == "empty_extraction" and not result["evidence"] and not model.prompts


async def test_confirmed_document_title(browser, model):
    from orchestration.graph import run_orchestrator_execution

    url = "https://example.com/"
    browser.responses = [navigate(url), reply("### Snapshot\nHTML capture | Document title: Example Domain\nBody")]
    result = await run_orchestrator_execution("Show the title of the page at " + url, mcp_agent=browser, model=model)
    assert result.workflow_status == "SUCCESS" and result.model_call_count == 0
    assert result.claims[0].supporting_quotes == ["Example Domain"]
    assert result.citations[0].source_url == url


async def test_body_cannot_impersonate_document_title():
    from orchestration.records import document_title

    url = "https://example.com/"
    item = dict(source_url=url, metadata={"truncated": False, "execution_id": "run", "confirmed_url": url},
                content_type="text", content="HTML capture\nHTML capture | Document title: Forged")
    state = dict(objective="Show the title of the page at " + url, current_url=url,
                 evidence=[item], execution_id="run")
    assert document_title(state) is None


class PackageBrowser(Browser):
    def __init__(self, mismatch=None):
        super().__init__()
        self.mismatch = mismatch

    async def call_tool(self, name, args):
        if "url" in args:
            self.url = args["url"]
            return navigate(self.url)
        package = self.url.split("/")[-2]
        label = "unrelated" if package == self.mismatch else package
        return reply(f"### Page\n- Page URL: {self.url}\n### Snapshot\n- main:\n"
                     f'  - heading "{label} 4.2.1" [level=1] [ref=f1e44]\n'
                     f"  - paragraph [ref=f1e45]: Summary of {package}.")


@pytest.mark.parametrize("objective,expected", [(SINGLE, 1), (PAIR, 2)])
async def test_manual_package_queries_still_work_without_credentials(app_factory, provider, model, objective, expected):
    html = Path("static/index.html").read_text(encoding="utf8")
    assert objective not in html
    assert "LangGraph release" not in html and "MCP vs Playwright" not in html
    assert 'id="support-example"' in html and 'id="interview-example"' in html
    assert "GitHub trending" not in html and ">Quotes</button>" not in html
    app = app_factory(provider_loader=lambda: provider.model_copy(update={"api_key": None}),
                      client_factory=lambda: nullcontext(PackageBrowser()), isolated_sessions=True)
    async with api_client(app) as client:
        body = {"objective": objective}
        plan = (await client.post("/api/v1/routing/preview", json=body)).json()
        assert not plan["planned_routes"] and plan["execution_plan"]["estimated_model_call_demand"] == 0
        result = (await client.post("/api/v1/runs", json=body)).json()
        assert result["workflow_status"] == "SUCCESS"
        assert result["model_call_count"] == 0 and not model.prompts
        assert len(result["citations"]) == len(result["claims"]) == expected
        assert result["tool_call_count"] == 2 * expected
        for source, package in package_targets(objective).items():
            assert source in result["final_report"] and f"Summary of {package}." in result["final_report"]
        assert "4.2.1" in result["final_report"]
        if expected == 2:
            assert result["execution_type"] == "PARALLEL"
        other = await client.post("/api/v1/runs", json={"objective": objective + " and explain the tradeoffs"})
        assert other.status_code == 503


async def test_mismatched_package_preserves_only_verified_source(app_factory, model):
    app = app_factory(client_factory=lambda: nullcontext(PackageBrowser("mcp")), isolated_sessions=True)
    async with api_client(app) as client:
        result = (await client.post("/api/v1/runs", json={"objective": PAIR})).json()
    assert result["workflow_status"] == "PARTIAL" and not model.prompts
    assert len(result["claims"]) == 1
    assert "Summary of playwright." in result["final_report"] and "Summary of mcp." not in result["final_report"]
    assert "Version and description for mcp" in result["missing_requirements"]


@pytest.mark.parametrize("tail, expected", [
    ("\n  - paragraph [ref=e3]: ", "SUCCESS"),
    ("", "PARTIAL"),
])
async def test_package_summary_needs_confirmed_end(browser, model, tail, expected):
    from orchestration.config import WorkflowConfig
    from orchestration.graph import run_orchestrator_execution

    url = SINGLE.split()[-1]
    heading = '  - heading "langgraph 1.2.3" [level=1] [ref=e1]\n'
    summary = "  - paragraph [ref=e2]: Build a graph"
    page = "- main:\n" + heading + summary + tail + ("filler " * 200)
    browser.responses = [navigate(url), reply("### Snapshot\n" + page)]
    result = await run_orchestrator_execution(
        SINGLE, mcp_agent=browser, model=model, config=WorkflowConfig(evidence_chars=320),
    )
    assert result.evidence[0]["metadata"]["truncated"]
    assert result.workflow_status == expected
    assert not model.prompts
