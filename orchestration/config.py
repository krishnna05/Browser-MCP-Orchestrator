"""Runtime limits and provider-specific settings. No import-time configuration."""

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError


class BrowserLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    parallel_enabled: bool = True
    economy_parallel: bool = False
    max_workers_per_run: int = Field(3, ge=1, le=8)
    max_global_browser_sessions: int = Field(4, ge=1, le=32)
    max_tasks_per_run: int = Field(8, ge=1, le=32)
    worker_timeout_seconds: float = Field(60, gt=0, le=3600)


class WorkflowConfig(BrowserLimits):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    max_iterations: int = Field(default=8, ge=1, le=100)
    deadline: float = Field(default=180, gt=0)
    model_timeout: float = Field(default=60, gt=0)
    require_complete_usage: bool = False
    tool_timeout: float = Field(default=40, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    backoff: float = Field(default=0.5, ge=0)
    max_stagnant_steps: int = Field(default=2, ge=1)
    evidence_chars: int = Field(default=50000, ge=1)
    context_chars: int = Field(default=12000, ge=1)
    snippet_chars: int = Field(default=3500, ge=1)
    observation_chars: int = Field(default=1200, ge=1)


class ProviderConfig(BaseModel):
    provider: Literal["groq", "openai"]
    model: str = Field(min_length=1)
    api_key: SecretStr | None = Field(default=None, repr=False)


class ConfigurationError(Exception):
    """Only static, user-facing messages belong here."""


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        if data is None or isinstance(data, dict):
            return data or {}
    except (OSError, ValueError, yaml.YAMLError):
        pass
    raise ConfigurationError("Check the local YAML configuration.") from None


def load_llm_config(
    directory: Path = Path("."), *, environ: Mapping[str, str] | None = None,
    provider_override: str | None = None, resolve_credentials: bool = True,
) -> ProviderConfig:
    env = os.environ if environ is None else environ
    config = read_yaml(directory / "mcp_agent.config.yaml")
    try:
        llm = config.get("llm", {})
        original = llm.get("provider", "groq").lower()
        provider = (provider_override or env.get("LLM_PROVIDER", original)).strip().lower()
        defaults = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4o-mini"}
        if provider not in defaults:
            raise ConfigurationError("Choose groq or openai as the LLM provider.")
        prefix = provider.upper()
        model = (
            env.get(f"{prefix}_MODEL") or env.get("LLM_MODEL")
            or (llm.get("model") if original == provider else None)
            or config.get(provider, {}).get("default_model") or defaults[provider]
        )
        if not resolve_credentials:
            return ProviderConfig(provider=provider, model=model.strip())
        key_name = f"{prefix}_API_KEY"
        key = env.get(key_name, "").strip()
        if not key:
            local = read_yaml(directory / "mcp_agent.secrets.yaml")
            key = local.get(provider, {}).get("api_key", "").strip()
        return ProviderConfig(provider=provider, model=model.strip(), api_key=key or None)
    except (AttributeError, TypeError, ValidationError):
        raise ConfigurationError("Invalid provider settings. Check provider, model and key fields.") from None


@asynccontextmanager
async def model_session(settings: ProviderConfig, *, output_limit: int | None = None) -> AsyncIterator[Any]:
    provider = settings.provider
    if not settings.api_key or not settings.api_key.get_secret_value().strip():
        raise ConfigurationError(f"Missing {provider.upper()}_API_KEY for {provider}.")
    with httpx.Client() as sync_client:
        async with httpx.AsyncClient() as async_client:
            options = dict(
                model=settings.model, temperature=0.0, max_retries=0,
                http_client=sync_client, http_async_client=async_client,
            )
            if output_limit and provider == "groq":
                options["model_kwargs"] = {"max_completion_tokens": output_limit}
            elif output_limit:
                options["max_tokens"] = output_limit
            try:
                if provider == "groq":
                    from langchain_groq import ChatGroq

                    model = ChatGroq(groq_api_key=settings.api_key, **options)
                else:
                    from langchain_openai import ChatOpenAI

                    model = ChatOpenAI(api_key=settings.api_key, **options)
            except Exception:
                raise ConfigurationError(f"Could not initialize {provider}. Check its model and API key.") from None
            yield model
