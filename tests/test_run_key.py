"""Request-local credential handling. All model and browser calls are simulated."""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from conftest import api_client

from api.schemas import Settings
from orchestration.config import ProviderConfig
from orchestration.model_registry import Registry, RoutingPolicy, load_registry
from orchestration.tools import LOCAL_MCP, browser_parameters, isolated_launch

pytestmark = pytest.mark.anyio
RUN = "/api/v1/runs"
BODY = {"objective": "Read example.org"}
KEY = {"Authorization": "Bearer personal-test-123", "X-Run-Provider": "groq"}


@pytest.mark.parametrize("suffix", ["", "/stream"])
async def test_keyless_preview_and_temporary_execution(app_factory, provider, suffix, caplog):
    saved = provider.model_copy(update={"api_key": None})
    app = app_factory(provider_loader=lambda: saved, settings=Settings(persistence_mode="FULL"))
    async with app.router.lifespan_context(app), api_client(app) as client:
        config = (await client.get("/api/v1/config")).json()
        assert config["run_key_available"] and not config["ready"]
        preview = await client.post("/api/v1/routing/preview", json=BODY)
        assert preview.status_code == 200 and preview.json()["planned_routes"]
        response = await client.post(RUN + suffix, headers=KEY, json=BODY)
        assert response.status_code == 200 and "SUCCESS" in response.text
        assert "personal-test" not in response.text + caplog.text
        assert (await client.post(RUN, json=BODY)).status_code == 503
        assert (await client.get("/ready")).status_code == 503
        assert saved.api_key is None
        database = app.state.runtime.settings.database_path
        assert database.exists()
    for suffix in ("", "-wal", "-shm"):
        file = database.with_name(database.name + suffix)
        if file.exists():
            assert b"personal-test" not in file.read_bytes()


@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer personal-test"}, {"X-Run-Provider": "groq"},
    {**KEY, "Authorization": "Bearer personal-test space"},
    {**KEY, "Authorization": "Bearer " + "x" * 513},
    {**KEY, "Authorization": "Bearer sk-personal-test"},
    {**KEY, "X-Run-Provider": "openai"},
])
async def test_invalid_override_never_uses_saved_key(client, headers, browser):
    result = await client.post(RUN, headers=headers, json=BODY)
    assert result.status_code == 422 and "personal-test" not in result.text
    assert not browser.calls


async def test_local_origin_only(app, client, monkeypatch):
    for extra in ({"Origin": "http://other.example"}, {"Host": "other.example"}):
        assert (await client.post(RUN, headers={**KEY, **extra}, json=BODY)).status_code == 403
    remote = httpx.ASGITransport(app=app, client=("192.0.2.1", 4567))
    async with httpx.AsyncClient(transport=remote, base_url="http://localhost") as other:
        assert not (await other.get("/api/v1/config")).json()["run_key_available"]
        assert (await other.post(RUN, headers=KEY, json=BODY)).status_code == 403
    monkeypatch.setenv("GROQ_BASE_URL", "http://example.org")
    assert not (await client.get("/api/v1/config")).json()["run_key_available"]
    assert (await client.post(RUN, headers=KEY, json=BODY)).status_code == 422


async def test_concurrent_credentials_are_independent(app_factory, provider, monkeypatch):
    def registry(primary):
        other = ProviderConfig(provider="openai", model="dummy", api_key="unused")
        return Registry(primary, RoutingPolicy(allow_cross_provider_fallback=True), {"openai": other})

    app = app_factory(registry_loader=registry, settings=Settings(persistence_mode="OFF", max_concurrent_runs=2))
    observed = []

    async def record(**kwargs):
        await asyncio.sleep(0)
        reg = kwargs["registry"]
        key = reg.settings_for(reg.profiles[0]).api_key
        observed.append((key.get_secret_value(), reg.policy.allow_cross_provider_fallback, sorted(reg.providers)))
        raise ValueError("simulated failure")

    monkeypatch.setattr("api.routes.run_orchestrator_execution", record)
    async with api_client(app) as client:
        responses = await asyncio.gather(*(client.post(
            RUN, json=BODY, headers={**KEY, "Authorization": "Bearer " + key}
        ) for key in ("first", "second")))
        assert all(r.status_code == 500 for r in responses)
        assert sorted(observed) == [("first", False, ["groq"]), ("second", False, ["groq"])]
        await client.post(RUN, json=BODY)
        assert observed[-1] == (provider.api_key.get_secret_value(), True, ["groq", "openai"])


@pytest.mark.parametrize("provider", ["openai", "groq"])
async def test_key_reaches_only_selected_model_session(provider, model, app_factory, monkeypatch):
    saved = ProviderConfig(provider=provider, model="dummy-model", api_key="saved")
    observed = []

    @asynccontextmanager
    async def session(settings, **kwargs):
        observed.append((settings.provider, settings.api_key.get_secret_value()))
        yield model

    monkeypatch.setattr("orchestration.inference.model_session", session)
    app = app_factory(provider_loader=lambda: saved, model_factory=None, registry_loader=load_registry)
    async with api_client(app) as client:
        headers = {**KEY, "X-Run-Provider": provider, "Origin": "http://localhost"}
        result = await client.post(RUN, headers=headers, json=BODY)
        assert result.status_code == 200 and result.json()["workflow_status"] == "SUCCESS"
        assert observed == [(provider, "personal-test-123")]
        assert "personal-test" not in str(model.prompts) + result.text
        assert saved.api_key.get_secret_value() == "saved"


def test_locked_launcher(tmp_path, monkeypatch):
    from pathlib import Path

    config = Path("mcp_agent.config.yaml").read_bytes()
    monkeypatch.chdir(tmp_path)
    Path("mcp_agent.config.yaml").write_bytes(config)
    Path(LOCAL_MCP).parent.mkdir(parents=True)
    Path(LOCAL_MCP).touch()
    params = browser_parameters()
    assert isolated_launch(params)
    params.args.append("--no-sandbox")
    assert not isolated_launch(params)
