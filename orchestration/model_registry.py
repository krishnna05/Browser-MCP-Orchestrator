"""Non-secret model policy and independent, local provider readiness."""

import re
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .complexity import ScoringRules
from .config import ConfigurationError, ProviderConfig, load_llm_config, read_yaml

Role = Literal["supervisor", "navigator", "extractor", "evaluator"]
ROLES = get_args(Role)
Tier = Literal["low", "medium", "high"]


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    profile_id: str = Field(pattern=r"^[\w.-]{1,64}$")
    provider: Literal["groq", "openai"]
    model: str = Field(pattern=r"^[\w.-]+(?:/[\w.-]+)?$", max_length=160)
    enabled: bool = Field(True, strict=True)
    roles: frozenset[Role] = Field(default=frozenset(ROLES), min_length=1)
    tool_calling: bool = Field(strict=True)
    structured_output: bool = Field(strict=True)
    reasoning: Tier | None = None
    speed: Tier | None = None
    cost: Tier | None = None
    context_window: int | None = Field(None, gt=0, strict=True)
    priority: int = Field(0, strict=True)
    fallback_eligible: bool = Field(False, strict=True)

    @field_validator("profile_id", "model")
    @classmethod
    def public_identifier(cls, value: str) -> str:
        if re.search(r"(?i)(?:^|/)(?:sk-|gsk_|\.\.?(?:/|$))", value):
            raise ValueError("Expected a public identifier")
        return value

    def supports(self, role: Role) -> bool:
        if role not in self.roles:
            return False
        if role in ("navigator", "extractor"):
            return self.tool_calling
        return self.structured_output


class RoutingPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    profiles: tuple[ModelProfile, ...] = ()
    allow_cross_provider_fallback: bool = Field(False, strict=True)
    max_model_calls: int = Field(24, ge=1, le=100, strict=True)
    max_verification_batches: int = Field(2, ge=0, le=2, strict=True)
    verification_batch_size: int = Field(6, ge=1, le=12, strict=True)
    independent_review: bool = Field(False, strict=True)
    scoring: ScoringRules = Field(default_factory=ScoringRules)

    @model_validator(mode="after")
    def unique_profiles(self):
        if len({p.profile_id for p in self.profiles}) != len(self.profiles):
            raise ValueError("Duplicate profile ID")
        if len({(p.provider, p.model) for p in self.profiles}) != len(self.profiles):
            raise ValueError("Duplicate provider and model")
        return self


class Registry:
    def __init__(
        self, primary: ProviderConfig, policy: RoutingPolicy,
        providers: dict[str, ProviderConfig] | None = None, *, borrowed: bool = False,
    ):
        self.primary = primary.provider
        self.policy = policy
        self.providers = {**(providers or {}), primary.provider: primary}
        profiles = list(policy.profiles)
        if not any((p.provider, p.model) == (primary.provider, primary.model) for p in profiles):
            if any(p.profile_id == "default" for p in profiles):
                raise ConfigurationError("Profile ID default is reserved for the configured model.")
            try:
                profiles.append(ModelProfile(
                    profile_id="default", provider=primary.provider, model=primary.model,
                    tool_calling=True, structured_output=True,
                ))
            except ValidationError:
                raise ConfigurationError("Invalid public model identifier.") from None
        self.profiles: list[ModelProfile] = []
        for profile in profiles:
            settings = self.providers.get(profile.provider)
            if not profile.enabled or not settings or settings.provider != profile.provider:
                continue
            if profile.provider != self.primary and not (
                policy.allow_cross_provider_fallback and profile.fallback_eligible
            ):
                continue
            key = settings.api_key.get_secret_value().strip() if settings.api_key else ""
            if key and key in (profile.model, profile.profile_id):
                raise ConfigurationError("A profile identifier cannot be a credential.")
            if key or (borrowed and profile.provider == self.primary):
                self.profiles.append(profile)

    def settings_for(self, profile: ModelProfile) -> ProviderConfig:
        return self.providers[profile.provider].model_copy(update={"model": profile.model})


def load_registry(
    primary: ProviderConfig, directory: Path = Path("."), *,
    resolve: Callable = load_llm_config, primary_only: bool = False, preview: bool = False,
) -> Registry:
    try:
        policy = RoutingPolicy.model_validate(read_yaml(directory / "routing.yaml"))
    except ValidationError as exc:
        location = exc.errors(include_input=False)[0]["loc"]
        field = ".".join(str(part) for part in location if isinstance(part, int)
                         or part in ModelProfile.model_fields or part in RoutingPolicy.model_fields)
        raise ConfigurationError(f"Invalid routing policy. Check {field or 'profile definitions'}.") from None
    providers = {}
    if primary_only:
        return Registry(primary, policy, borrowed=preview)
    if policy.allow_cross_provider_fallback:
        for p in policy.profiles:
            if (p.enabled and p.fallback_eligible and p.provider != primary.provider
                    and p.provider not in providers and find_spec(f"langchain_{p.provider}")):
                providers[p.provider] = resolve(directory, provider_override=p.provider)
    return Registry(primary, policy, providers)
