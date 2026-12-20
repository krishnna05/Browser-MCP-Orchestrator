import pytest
from conftest import api_client

from orchestration.config import ConfigurationError, ProviderConfig

pytestmark = pytest.mark.anyio
RUN = "/api/v1/runs"


@pytest.mark.parametrize("payload", [
    {}, {"objective": ""}, {"objective": "  \t "}, {"objective": "A" * 4097},
    {"objective": 42}, {"objective": "a", "api_key": "sensitive"},
    {"objective": "a", "max_iterations": True}, {"objective": "a", "max_iterations": 0},
    {"objective": "a", "max_iterations": 9}, {"objective": "a", "max_iterations": "2"},
    {"objective": "a", "timeout_seconds": -1}, {"objective": "a", "timeout_seconds": 181},
    {"objective": "a", "mcp_command": "sensitive"},
])
async def test_bad_payloads_are_rejected_before_execution(client, browser, payload):
    response = await client.post(RUN, json=payload)
    assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "sensitive" not in response.text and browser.discoveries == 0


@pytest.mark.parametrize("content", [b'{"sensitive":', b'\xff\xff', b'{"objective":"a","timeout_seconds":NaN}'])
async def test_invalid_json_never_echoes_input(client, content):
    response = await client.post(RUN + "/stream", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422 and response.headers["content-type"] == "application/json"
    assert response.json()["error"]["execution_id"] is None and "sensitive" not in response.text


@pytest.mark.parametrize("invalid_file", [True, False])
async def test_unavailable_configuration(app_factory, invalid_file, browser):
    def missing():
        if invalid_file:
            raise ConfigurationError("sensitive")
        return ProviderConfig(provider="openai", model="C:\\Users\\sensitive")

    async with api_client(app_factory(provider_loader=missing)) as client:
        ready = await client.get("/ready")
        assert ready.status_code == 503 and "provider_configuration" in ready.json()["unavailable"]
        config = await client.get("/api/v1/config")
        assert not config.json()["ready"] and "sensitive" not in config.text
        for path in (RUN, RUN + "/stream"):
            response = await client.post(path, json={"objective": "Read example.org"})
            assert response.status_code == 503 and "sensitive" not in response.text
            assert response.json()["error"]["code"] == "CONFIGURATION_ERROR"
    assert not browser.calls


async def test_missing_local_packages_and_browser_configuration(monkeypatch, app_factory):
    monkeypatch.setattr("api.dependencies.find_spec", lambda _: None)

    def broken_config():
        raise ConfigurationError("sensitive")

    monkeypatch.setattr("api.dependencies.browser_parameters", broken_config)
    async with api_client(app_factory(client_factory=None, model_factory=None)) as client:
        response = await client.get("/ready")
        assert response.status_code == 503 and "sensitive" not in response.text
        assert {"provider_package", "browser_configuration"} <= set(response.json()["unavailable"])


async def test_missing_mcp_command(monkeypatch, app_factory):
    monkeypatch.setattr("api.dependencies.shutil.which", lambda _: None)
    async with api_client(app_factory(client_factory=None)) as client:
        response = await client.get("/ready")
        assert response.status_code == 503 and "mcp_command" in response.json()["unavailable"]
        response = await client.post(RUN, json={"objective": "Read example.org"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "DEPENDENCY_ERROR"


async def test_internal_error_releases_capacity_and_hides_details(app_factory):
    def broken():
        raise RuntimeError("sensitive")
    app = app_factory(model_factory=broken)
    async with api_client(app) as client:
        response = await client.post(RUN, json={"objective": "Read example.org"})
        assert response.status_code == 500 and "sensitive" not in response.text
        assert response.json()["error"]["code"] == "INTERNAL_ERROR"
        assert not app.state.runtime.active
        assert (await client.get(RUN + "/unknown")).status_code == 404
