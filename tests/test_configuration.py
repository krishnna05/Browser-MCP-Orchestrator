import sys
from types import SimpleNamespace as NS

import pytest

from orchestration import config
from orchestration.graph import run_orchestrator_execution


@pytest.mark.parametrize("provider,variable,model", [
    ("groq", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    ("openai", "OPENAI_API_KEY", "gpt-4o-mini"),
])
@pytest.mark.anyio
async def test_environment_priority_and_model_selection(tmp_path, monkeypatch, provider, variable, model):
    (tmp_path / "mcp_agent.config.yaml").write_text(
        "llm: {provider: groq, model: openai/gpt-oss-120b}\nopenai: {default_model: gpt-4o-mini}"
    )
    env = {"LLM_PROVIDER": provider, variable: "dummy-env"}
    settings = config.load_llm_config(tmp_path, environ=env, ui_secrets={variable: "dummy-ui"})
    assert settings.provider == provider and settings.model == model
    assert settings.api_key.get_secret_value() == "dummy-env"
    assert "dummy-env" not in repr(settings)
    monkeypatch.setitem(sys.modules, "langchain_groq", NS(ChatGroq=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "langchain_openai", NS(ChatOpenAI=lambda **kw: kw))
    async with config.model_session(settings) as options:
        assert not options["http_async_client"].is_closed
    assert options["http_async_client"].is_closed and options["http_client"].is_closed
    assert options["max_retries"] == 0
    assert options["groq_api_key" if provider == "groq" else "api_key"] == settings.api_key
    assert env == {"LLM_PROVIDER": provider, variable: "dummy-env"}


@pytest.mark.anyio
async def test_provider_keys_do_not_cross(monkeypatch):
    monkeypatch.setattr(config, "read_yaml", lambda path: {"openai": {"api_key": "dummy-local"}})
    settings = config.load_llm_config(environ={"OPENAI_API_KEY": "dummy-env"})
    assert settings.api_key is None
    with pytest.raises(config.ConfigurationError, match="GROQ_API_KEY"):
        async with config.model_session(settings):
            pytest.fail("Provider should have been rejected")
    settings = config.load_llm_config(environ={"LLM_PROVIDER": "openai"})
    assert settings.api_key.get_secret_value() == "dummy-local"
    settings = config.load_llm_config(environ={}, ui_secrets={"groq": {"api_key": "dummy-ui"}})
    assert settings.api_key.get_secret_value() == "dummy-ui"


@pytest.mark.parametrize("content", ["llm: [", "llm: {provider: unknown}", "llm: {model: 123}", "[]"])
def test_invalid_settings_do_not_silently_fallback(tmp_path, content):
    (tmp_path / "mcp_agent.config.yaml").write_text(content)
    with pytest.raises(config.ConfigurationError):
        config.load_llm_config(tmp_path, environ={})


@pytest.mark.anyio
async def test_missing_configuration_before_browser(browser):
    settings = config.ProviderConfig(provider="openai", model="test")
    result = await run_orchestrator_execution("Read example.org", provider_config=settings, mcp_agent=browser)
    assert result.workflow_status == "FAILED" and "OPENAI_API_KEY" in result.termination_reason
    assert browser.discoveries == 0 and result.model_call_count == 0
