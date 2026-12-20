import pytest
from pydantic import ValidationError

from orchestration.complexity import ScoringRules, assess_complexity
from orchestration.config import ConfigurationError, ProviderConfig, load_llm_config
from orchestration.model_registry import ModelProfile, Registry, RoutingPolicy, load_registry
from orchestration.router import Router, strategy_for


@pytest.mark.parametrize("objective,level,score", [
    ("Extract the page title from https://example.com", "simple", 0),
    ("Extract five GitHub trending repositories with their names, descriptions, languages, and star counts",
     "moderate", 28),
    ("Compare five AI frameworks across their official documentation and verify contradictory claims",
     "complex", 93),
    ("Verify conflicting claims, then compare three tools across multiple sources in a JSON table",
     "complex", 100),
    ("Find something interesting", "moderate", 25),
    ("Read the title at https://example.com/2026/50?q=999", "simple", 0),
    ("Find the release date of v2.7.15 for 2024 at example.org within 30 seconds", "simple", 0),
])
def test_complexity(objective, level, score):
    result = assess_complexity(objective)
    assert result.complexity_level == level and result.complexity_score == score
    assert result == assess_complexity(objective)
    assert result.concise_reason and len(set(result.detected_signals)) == len(result.detected_signals)


def test_distinct_sources_and_non_overlapping_signals():
    result = assess_complexity("Compare and verify conflicting claims at a.org/1, a.org/1 and b.org/2")
    assert result.requires_comparison and result.requires_multi_page_navigation and result.requires_verification
    assert result.estimated_source_count == 2
    assert result.detected_signals == ["multiple_sources", "comparison", "conflicting_claims"]
    assert assess_complexity("Read a.org/x and a.org/y").detected_signals == ["multi_page"]
    assert assess_complexity("Read three pages").requires_multi_page_navigation
    assert assess_complexity("Read 2024 articles from example.org").requested_records is None
    assert assess_complexity("Extract 12 quotes from example.org").requested_records == 12


def test_configurable_thresholds():
    rules = ScoringRules(moderate=12, complex=40, weights={"comparison": 40})
    assert assess_complexity("Compare a and b", rules).complexity_level == "complex"
    assert assess_complexity("Read a.org then summarize", rules).complexity_level == "moderate"
    for kwargs in [{"moderate": 90}, {"weights": {"unknown": 10}}, {"weights": {"comparison": 101}}]:
        with pytest.raises(ValidationError):
            ScoringRules(**kwargs)


@pytest.mark.parametrize("mode,expected", [
    ("auto", "lightweight"), ("economy", "lightweight"), ("balanced", "standard"), ("accuracy", "enhanced"),
])
def test_mode_preferences(mode, expected):
    assert strategy_for(assess_complexity("Read example.org"), mode) == expected


def profile(name, **values):
    return ModelProfile(**{
        "profile_id": name, "model": name, "provider": "groq", "structured_output": True,
        "tool_calling": True, **values,
    })


def registry(*profiles, cross=False, limit=24):
    first = profiles[0]
    primary = ProviderConfig(provider="groq", model=first.model, api_key="dummy-primary")
    other = ProviderConfig(provider="openai", model="other", api_key="dummy-secondary")
    policy = RoutingPolicy(profiles=profiles, allow_cross_provider_fallback=cross, max_model_calls=limit)
    return Registry(primary, policy, {"openai": other})


def test_role_requirements_and_deterministic_ties():
    catalog = registry(
        profile("reason", tool_calling=False, reasoning="high"),
        profile("nav", roles=["navigator"], speed="high", structured_output=False),
        profile("z", structured_output=False), profile("a", structured_output=False),
        profile("off", enabled=False, speed="high", reasoning="high", priority=20),
    )
    plan = Router(catalog, "Read example.org", "balanced").preview()
    assert {r.role: r.profile_id for r in plan.planned_routes} == {
        "supervisor": "reason", "evaluator": "reason", "navigator": "nav", "extractor": "a",
    }
    only_tools = registry(profile("tool", structured_output=False))
    router = Router(only_tools, "Find the page title", "auto")
    assert router.select("evaluator", 1) is None and router.select("navigator", 0) is None
    assert any("evaluator" in w for w in router.preview().warnings)


def test_remaining_budget_and_strategy_rank():
    catalog = registry(profile("fast", speed="high", cost="low"), profile("strong", reasoning="high"))
    router = Router(catalog, "Read example.org", "balanced")
    assert router.select("navigator", 10).model == "fast"
    assert router.select("navigator", 1).model == "strong"
    assert Router(catalog, "Read example.org", "economy").select("evaluator", 5).model == "fast"


@pytest.mark.parametrize("overrides", [
    {"provider": "unknown"}, {"roles": []}, {"roles": ["admin"]}, {"speed": "instant"},
    {"context_window": -1}, {"enabled": "true"}, {"api_key": "dummy"},
    {"model": "https://private/path"}, {"profile_id": "sk-dummy-private"},
])
def test_invalid_profile_rejected(overrides):
    with pytest.raises(ValidationError):
        profile("test", **overrides)


def test_registry_rejects_duplicate_or_sensitive_identifiers(tmp_path, provider):
    for entries in [(profile("same"), profile("same", model="other")),
                    (profile("same"), profile("other", model="same"))]:
        with pytest.raises(ValidationError):
            RoutingPolicy(profiles=entries)
    with pytest.raises(ConfigurationError):
        Registry(provider, RoutingPolicy(profiles=(profile("default"),)))
    with pytest.raises(ConfigurationError):
        Registry(provider, RoutingPolicy(profiles=(profile("dummy-local"),)))
    (tmp_path / "routing.yaml").write_text("profiles: [{model: sensitive}]")
    with pytest.raises(ConfigurationError, match="profiles") as caught:
        load_registry(provider, tmp_path)
    assert "sensitive" not in str(caught.value)


def test_legacy_model_and_cross_provider_opt_in(tmp_path):
    (tmp_path / "mcp_agent.config.yaml").write_text("llm: {provider: groq, model: openai/gpt-oss-120b}")
    env = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "dummy-primary", "OPENAI_API_KEY": "dummy-secondary"}
    settings = load_llm_config(tmp_path, environ=env)
    single = load_registry(settings, tmp_path)
    assert len(single.profiles) == 1 and single.profiles[0].model == "openai/gpt-oss-120b"
    fallback = profile("backup", provider="openai", fallback_eligible=True)
    path = tmp_path / "routing.yaml"
    policy = RoutingPolicy(profiles=(fallback,))
    path.write_text(policy.model_dump_json())
    assert len(load_registry(settings, tmp_path, resolve=lambda *_: pytest.fail()).profiles) == 1
    path.write_text(policy.model_copy(update={"allow_cross_provider_fallback": True}).model_dump_json())

    def resolve(directory, provider_override):
        return load_llm_config(directory, environ=env, provider_override=provider_override)

    catalog = load_registry(settings, tmp_path, resolve=resolve)
    assert len(catalog.profiles) == 2
    assert catalog.settings_for(fallback).api_key.get_secret_value() == "dummy-secondary"
    assert Router(catalog, "Read example.org", "accuracy").select("evaluator", 2).provider == "groq"
    env.pop("OPENAI_API_KEY")
    assert len(load_registry(settings, tmp_path, resolve=resolve).profiles) == 1
