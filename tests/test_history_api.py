import asyncio
import json
from contextlib import nullcontext
from decimal import Decimal

import pytest
from conftest import Browser, Model, api_client, evaluation, reply
from test_cost_budget import EXAMPLE, TOKENS
from test_inference import raw
from test_semantic import OBJECTIVE, PARAPHRASE, SOURCE, draft, verdict
from test_storage import result, save
from test_streaming import parse

from api.schemas import Settings
from orchestration.state import utc_now

pytestmark = pytest.mark.anyio
HISTORY = "/api/v1/history"
ANALYTICS = "/api/v1/analytics/"
RUN = "/api/v1/runs"
REQUEST = {"objective": OBJECTIVE}


@pytest.fixture
async def local(app_factory, tmp_path):
    app = app_factory(settings=Settings(database_path=tmp_path / "test.db", pricing_configuration_path=EXAMPLE))
    async with app.router.lifespan_context(app), api_client(app) as client:
        yield client, app.state.runtime.history


async def test_empty_config_and_preview(local, tmp_path):
    client, store = local
    config = (await client.get("/api/v1/config")).json()
    assert config["persistence_mode"] == "METADATA" and config["history_available"]
    assert config["pricing_available"] and not config["monetary_budget_enabled"]
    assert str(tmp_path) not in str(config) and "dummy-local" not in str(config)
    assert (await client.post("/api/v1/routing/preview", json=REQUEST)).status_code == 200
    assert (await client.post(RUN, json={**REQUEST, "max_estimated_cost_usd_per_run": "90"})).status_code == 422
    assert (await client.get(HISTORY)).json()["items"] == []
    overview = (await client.get(ANALYTICS + "overview")).json()
    assert overview["total_executions"] == 0 and overview["completion_rate"] is None
    assert overview["p95_duration_ms"] is overview["average_known_cost_usd"] is None
    for group in ("models", "agents", "trends", "strategies"):
        assert (await client.get(ANALYTICS + group)).json() == []


@pytest.mark.parametrize("stream", [False, True])
async def test_record_once_and_aggregate_verification(local, stream, browser, model):
    client, store = local
    browser.responses[1] = reply(SOURCE)
    model.answers = [raw(draft(PARAPHRASE), **TOKENS), raw(verdict("SUPPORTED"), **TOKENS)]
    response = await client.post(RUN + ("/stream" if stream else ""), json=REQUEST)
    if stream:
        events = parse(response.text)
        data = events[-1]["result"]
        kinds = [e["event_type"] for e in events]
        assert kinds[-2:] == ["execution_persisted", "terminal"] and kinds.count("terminal") == 1
        assert kinds.count("model_usage_recorded") == kinds.count("cost_updated") == 2
        assert data["execution_steps"] == events[:-1]
    else:
        data = response.json()
    assert data["history_available"] and data["persistence_status"] == "RECORDED"
    assert data["workflow_status"] == "SUCCESS"
    assert data["cost_summary"]["estimated_cost_usd"] == "0.028"
    path = HISTORY + "/" + data["execution_id"]
    detail = (await client.get(path)).json()
    assert detail["workflow_status"] == data["workflow_status"] and detail["report"] is None
    assert detail["model_usage"] == data["model_usage"]
    assert detail["budget_summary"] == data["budget_summary"] and detail["source_count"] == 1
    assert (await client.get(path + "/export")).status_code == 409
    usage = (await client.get(path + "/usage")).json()
    assert usage["invocations"] == data["invocations"]
    assert {r["role"] for r in usage["agents"]} == {"verification", "evaluator"}
    assert (await client.get(ANALYTICS + "agents")).json() == usage["agents"]
    summary = (await client.get(ANALYTICS + "overview")).json()
    assert summary["total_executions"] == 1 and summary["total_tokens"] == 24000
    assert summary["verification"]["known_spending_share"] == "0.5"
    assert summary["verification"]["supported_claims"] == 1
    assert Decimal(summary["average_known_cost_usd"]) == Decimal("0.028")
    row, = (await client.get(ANALYTICS + "models")).json()
    assert row["invocation_count"] == row["successful_calls"] == 2
    assert row["model"] == "dummy-model" and row["known_cost_subtotal_usd"] == "0.028"
    assert row["duration_ms"] == pytest.approx(data["model_usage"]["duration_ms"])
    for group in ("trends", "strategies"):
        rows = (await client.get(ANALYTICS + group)).json()
        assert all(row["total_executions"] == 1 for row in rows)
        assert len(rows) == (1 if group == "trends" else 2)
    query = dict(strategy=data["strategy"], execution_type="SEQUENTIAL", workflow_status="SUCCESS",
                 execution_mode="auto", provider="groq", model="dummy-model")
    assert (await client.get(HISTORY, params=query)).json()["total"] == 1
    for field, value in [("model", "other"), ("provider", "openai"), ("workflow_status", "FAILED")]:
        assert (await client.get(HISTORY, params={**query, field: value})).json()["total"] == 0


async def test_paginate_utc_boundaries_and_errors(local):
    client, store = local
    stamp = utc_now()[:10]
    for i in range(3):
        await save(store, result(i, started=stamp + "T23:59:59.999999+00:00"))
    params = dict(start_date=stamp, end_date=stamp, page_size=1, page=2)
    page = (await client.get(HISTORY, params=params)).json()
    assert page["total"] == 3 and page["items"][0]["execution_id"] == f"{1:032x}"
    assert (await client.get(HISTORY + "?end_date=2000-02-01")).json()["total"] == 0
    for q in ["page_size=101", "page=0", "model=bad%20model", "workflow_status=OTHER", "provider=unsupported",
              "start_date=2026-02-29", "start_date=2026-01-01&end_date=2025-01-01", "execution_type=wrong"]:
        assert (await client.get(HISTORY + "?" + q)).status_code == 422
    assert (await client.get(ANALYTICS + "models?start_date=2001-01-01&end_date=2025-01-01")).status_code == 422
    path = HISTORY + "/" + "b" * 32
    for suffix in ("", "/export", "/usage"):
        assert (await client.get(path + suffix)).status_code == 404
    headers = {"X-Confirm-Execution-ID": "b" * 32}
    assert (await client.delete(path, headers=headers)).status_code == 404
    await store.start("b" * 32, utc_now(), "auto")
    assert (await client.delete(path, headers=headers)).status_code == 409
    assert (await client.get(HISTORY, headers={"Origin": "https://other.org"})).status_code == 403


async def test_export_and_confirmed_delete(app_factory, tmp_path):
    app = app_factory(settings=Settings(persistence_mode="FULL", database_path=tmp_path / "test.db"))
    async with app.router.lifespan_context(app), api_client(app) as client:
        item = (await client.post(RUN, json=REQUEST)).json()
        key = item["execution_id"]
        path = HISTORY + "/" + key
        for kind in ("json", "markdown"):
            response = await client.get(path + "/export?format=" + kind)
            assert "attachment" in response.headers["content-disposition"]
            assert "Blue tea" in response.text and "execution_steps" not in response.text
            if kind == "json":
                assert response.json()["report"] == item["final_report"]
        assert (await client.delete(path)).status_code == 422
        assert (await client.delete(path, headers={"X-Confirm-Execution-ID": "no"})).status_code == 409
        assert (await client.delete(path, headers={"X-Confirm-Execution-ID": key})).status_code == 204
        assert (await client.get(path)).status_code == 404
        assert (await client.get(ANALYTICS + "models")).json() == []


async def test_disabled_and_unavailable_history_do_not_change_results(app_factory, tmp_path):
    broken = tmp_path / "broken"
    broken.write_text("malformed pricing and storage")
    for mode in ("OFF", "METADATA"):
        settings = Settings(database_path=broken, persistence_mode=mode, pricing_configuration_path=broken)
        app = app_factory(settings=settings, model_factory=Model, client_factory=lambda: nullcontext(Browser()))
        async with app.router.lifespan_context(app), api_client(app) as client:
            config = (await client.get("/api/v1/config")).json()
            assert not config["history_available"] and config["pricing_invalid"]
            assert (await client.get(HISTORY)).status_code == (409 if mode == "OFF" else 503)
            data = (await client.post(RUN, json=REQUEST)).json()
            assert data["workflow_status"] == "SUCCESS" and not data["history_available"]
            assert data["persistence_status"] == ("OFF" if mode == "OFF" else "FAILED")
            assert "broken" not in str(data)
    assert broken.read_text() == "malformed pricing and storage"


async def test_concurrent_runs_unknown_and_partial_costs(app_factory, tmp_path):
    models = [Model(), Model()]
    models[0].answers = [raw(evaluation(), prompt_tokens=100)]
    app = app_factory(settings=Settings(database_path=tmp_path / "isolated.db", pricing_configuration_path=EXAMPLE),
                      model_factory=models.pop, client_factory=lambda: nullcontext(Browser()))
    async with app.router.lifespan_context(app), api_client(app) as client:
        first, second = await asyncio.gather(client.post(RUN, json=REQUEST), client.post(RUN + "/stream", json=REQUEST))
        results = [first.json(), parse(second.text)[-1]["result"]]
        assert len({r["execution_id"] for r in results}) == 2
        for item in results:
            data = (await client.get(HISTORY + "/" + item["execution_id"] + "/usage")).json()
            assert data["invocations"] == item["invocations"]
        overview = (await client.get(ANALYTICS + "overview")).json()
        assert overview["unknown_cost_executions"] == overview["partial_cost_executions"] == 1
        assert overview["known_input_tokens"] == 100 and overview["input_tokens"] is None
        assert overview["average_known_cost_usd"] is None
        assert Decimal(overview["known_cost_subtotal_usd"]) == Decimal("0.0001")


async def test_sse_disconnect_during_model_call(app_factory, tmp_path):
    pending = asyncio.Event()
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps(REQUEST).encode()})

    class Slow(Model):
        async def ainvoke(self, messages):
            pending.set()
            await asyncio.Event().wait()

    async def send(message):
        pass

    app = app_factory(settings=Settings(database_path=tmp_path / "cancel.db"), model_factory=Slow)
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": RUN + "/stream", "query_string": b"",
             "headers": [(b"content-type", b"application/json")]}
    async with app.router.lifespan_context(app), api_client(app) as client:
        task = asyncio.create_task(app(scope, messages.get, send))
        await asyncio.wait_for(pending.wait(), 3)
        messages.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(task, 3)
        item, = (await client.get(HISTORY)).json()["items"]
        assert item["lifecycle"] == "CANCELLED" and item["workflow_status"] is None
        assert item["cost_summary"]["cost_status"] == "UNKNOWN"
        data = (await client.get(HISTORY + "/" + item["execution_id"] + "/usage")).json()
        assert data["invocations"][0]["status"] == "cancelled"
        assert not app.state.runtime.active


async def test_server_cost_settings_and_pricing_change(app_factory, tmp_path, monkeypatch):
    path = tmp_path / "rates.yaml"
    path.write_text(EXAMPLE.read_text())
    monkeypatch.setenv("API_PRICING_CONFIGURATION_PATH", str(path))
    monkeypatch.setenv("API_DATABASE_PATH", str(tmp_path / "isolated.db"))
    monkeypatch.setenv("API_MONETARY_BUDGET_ENABLED", "true")
    monkeypatch.setenv("API_MAX_ESTIMATED_COST_USD_PER_RUN", "0.013")
    monkeypatch.setenv("API_STRICT_COST_BUDGET", "false")
    monkeypatch.setenv("API_PERSISTENCE_MODE", "METADATA")
    settings = Settings.from_env()
    assert settings.max_estimated_cost_usd_per_run == Decimal("0.013")
    for index in range(2):
        model = Model()
        model.answers = [raw(evaluation(), **TOKENS)]
        app = app_factory(settings=settings, model_factory=lambda: model, client_factory=lambda: nullcontext(Browser()))
        async with app.router.lifespan_context(app), api_client(app) as client:
            data = (await client.post(RUN, json=REQUEST)).json()
            assert data["budget_summary"]["mode"] == "ADVISORY" and data["budget_summary"]["warnings"]
            if not index:
                key = data["execution_id"]
                path.write_text(EXAMPLE.read_text().replace("1.00", "2.00").replace("demo-1", "demo-2"))
            else:
                assert data["cost_summary"]["estimated_cost_usd"] == "0.024"
                old = (await client.get(HISTORY + "/" + key + "/usage")).json()["invocations"][0]
                assert old["estimated_cost_usd"] == "0.014" and old["pricing_snapshot"]["pricing_version"] == "demo-1"
                overview = (await client.get(ANALYTICS + "overview")).json()
                assert overview["known_cost_subtotal_usd"] == "0.038"

