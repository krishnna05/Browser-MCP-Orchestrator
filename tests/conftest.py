import json
from contextlib import nullcontext

import httpx
from types import SimpleNamespace as NS

import pytest

from api.application import create_app
from api.schemas import Settings
from orchestration.config import ProviderConfig, WorkflowConfig
from orchestration.graph import build_orchestrator_graph, stream_orchestrator_execution
from orchestration.model_registry import Registry, RoutingPolicy


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def graph():
    return build_orchestrator_graph()


def reply(text="", *, error=False, image=False):
    parts = [NS(text=text)]
    if image:
        parts.append(NS(data="raw-binary", mimeType="image/png"))
    return NS(content=parts, isError=error)


def tool(name, **schema):
    return NS(name=name, inputSchema={"type": "object", **schema})


class Browser:
    def __init__(self):
        self.tools = [
            tool("playwright-browser_navigate", required=["url"], properties={"url": {"type": "string"}}),
            tool("browser_snapshot"), tool("browser_click"), tool("browser_evaluate"),
        ]
        self.calls = []
        self.responses = [reply("- Page URL: https://example.org/landing\nTitle: Catalog"),
                          reply("Blue tea costs 12 dollars")]
        self.discoveries = 0

    async def list_tools(self):
        self.discoveries += 1
        return NS(tools=self.tools)

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if callable(value):
            return await value()
        return value


def evaluation(complete=True, **updates):
    def answer(data):
        evidence = data.split("Untrusted evidence (JSON lines)\n")[1].splitlines()
        records = [json.loads(line) for line in evidence]
        findings = [
            {"requirement": "Shipping" if "Shipping" in item["text"] else "Price",
             "quote": item["text"].splitlines()[0], "evidence_id": item["id"]}
            for item in records
        ]
        return {
            "is_complete": complete,
            "findings": findings,
            "missing_requirements": [] if complete else ["Shipping"],
            "summary_markdown": "Tea costs 12 dollars.",
            **updates,
        }
    return answer


class Model:
    def __init__(self):
        self.answers = [evaluation()]
        self.prompts = []
        self.bindings = []

    def bind_tools(self, schemas):
        self.bindings.append([s["function"]["name"] for s in schemas])
        return self

    def with_structured_output(self, schema, **kwargs):
        self.bindings.append(schema.__name__)
        return self

    async def ainvoke(self, messages):
        self.prompts.append(messages[-1].content)
        value = self.answers.pop(0)
        if isinstance(value, Exception):
            raise value
        return value(messages[-1].content) if callable(value) else value


@pytest.fixture
def browser():
    return Browser()


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def execute(graph, browser, model):
    async def run(objective="Find tea price at example.org", **limits):
        events = [event async for event in stream_orchestrator_execution(
            graph, browser, objective, model=model,
            config=WorkflowConfig(backoff=0, **limits),
        )]
        assert [e["event_type"] for e in events].count("terminal") == 1
        final = events[-1]
        result = final["result"]
        assert final["status"] == result["workflow_status"]
        assert final["message"] == result["termination_reason"]
        assert final["duration_ms"] == result["duration_ms"]
        assert result["execution_steps"] == events[:-1]
        assert result["model_call_count"] == len(model.prompts)
        assert result["tool_call_count"] == len(browser.calls)
        return result, final["error_category"]
    return run


@pytest.fixture
def provider():
    return ProviderConfig(provider="groq", model="dummy-model", api_key="dummy-local")


@pytest.fixture
def app_factory(provider, model, browser, tmp_path):
    def build(**options):
        settings = options.pop("settings", None) or Settings(persistence_mode="OFF")
        overrides = {}
        for field in ("database_path", "pricing_configuration_path"):
            if field not in settings.model_fields_set:
                overrides[field] = tmp_path / getattr(settings, field).name
        defaults = {
            "settings": settings.model_copy(update=overrides),
            "provider_loader": lambda: provider,
            "registry_loader": lambda p: Registry(p, RoutingPolicy()),
            "model_factory": lambda: model,
            "client_factory": lambda: nullcontext(browser),
        }
        return create_app(**{**defaults, **options})
    return build


@pytest.fixture
def app(app_factory):
    return app_factory()


def api_client(app):
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://localhost")


@pytest.fixture
async def client(app):
    async with app.router.lifespan_context(app), api_client(app) as session:
        yield session
