"""Deterministic English-language heuristics for planning, independent of model calls."""

import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ComplexityLevel(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ScoringRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    moderate: int = Field(25, ge=1, le=99)
    complex: int = Field(60, ge=2, le=100)
    weights: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_rules(self):
        if self.moderate >= self.complex or self.weights.keys() - WEIGHTS.keys():
            raise ValueError("Invalid scoring thresholds or signal names")
        if any(not 0 <= value <= 100 for value in self.weights.values()):
            raise ValueError("Signal weights must be between 0 and 100")
        return self


class Assessment(BaseModel):
    complexity_level: ComplexityLevel
    complexity_score: int
    detected_signals: list[str]
    concise_reason: str
    estimated_source_count: int
    requires_comparison: bool
    requires_verification: bool
    requires_multi_page_navigation: bool
    requested_fields: list[str]
    requested_records: int | None


WEIGHTS = {
    "multiple_sources": 25, "multi_page": 16, "multiple_records": 14, "large_collection": 25,
    "multiple_fields": 14, "comparison": 22, "verification": 22, "conflicting_claims": 32,
    "synthesis": 14, "dependent_steps": 12, "structured_output": 10, "ambiguous": 25,
}
_URL = re.compile(r"(?i)\b(?:https?://[^\s<>]+|(?:[\w-]+\.)+[a-z]{2,}(?:/[^\s<>]*)?)")
_NUMBERS = "one two three four five six seven eight nine ten eleven twelve".split()
_QUANTITY = re.compile(
    r"(?<![\w.])(" + "|".join(_NUMBERS) + r"|\d{1,3})\s+"
    r"(?:(?:github|trending|official|different|web|ai|python|top|latest|independent)\s+){0,4}"
    r"(sources?|sites?|websites?|pages?|frameworks?|repositories|repos?|records?|items?|"
    r"quotes?|products?|articles?|companies|projects?|results?|entries|tools?|models?|rows?)\b"
)
_FIELDS = re.compile(
    r"\b(star counts?|names?|titles?|descriptions?|languages?|prices?|authors?|dates?|"
    r"ratings?|reviews?|links?|urls?|versions?|licen[cs]es?|shipping|features?|scores?)\b"
)


def assess_complexity(objective: str, rules: ScoringRules | None = None) -> Assessment:
    rules = rules or ScoringRules()
    urls = {m[0].rstrip(".,;:!?)]}") for m in _URL.finditer(objective)}
    hosts = {x.split("://")[-1].split("/")[0].split("?")[0].lower().removeprefix("www.") for x in urls}
    text = _URL.sub(" ", objective.casefold())
    counts = {"source": len(hosts), "page": len(urls), "record": 0}
    for value, unit in _QUANTITY.findall(text):
        count = int(value) if value.isdigit() else _NUMBERS.index(value) + 1
        key = "record"
        if unit.startswith(("source", "site", "website")):
            key = "source"
        elif unit.startswith("page"):
            key = "page"
        counts[key] = max(counts[key], count)

    def has(pattern: str) -> bool:
        return bool(re.search(r"\b(?:" + pattern + r")\b", text))

    fields = list(dict.fromkeys(word.removesuffix("s") for word in _FIELDS.findall(text)))
    comparison = has(r"compar\w*|versus|vs|differences?|contrast\w*")
    conflicting = has(r"conflict\w*|contradict\w*|inconsisten\w*|discrepanc\w*")
    verify = conflicting or has(r"verif\w*|validate|fact[- ]check\w*|corroborate|cross[- ]check")
    if has(r"cross[- ]source|multiple sources|different sites|official (?:docs|documentation)") and (
        comparison or has(r"cross[- ]source|multiple sources|different sites")
    ):
        counts["source"] = max(counts["source"], 2)
    multi = counts["source"] > 1 or counts["page"] > 1 or has(
        r"multi[- ]page|next page|each page|multiple pages|paginat\w*|follow links?"
    )
    signals = []
    if counts["source"] > 1:
        signals.append("multiple_sources")
    elif multi:
        signals.append("multi_page")
    if counts["record"] > 1:
        signals.append("large_collection" if counts["record"] >= 10 else "multiple_records")
    if len(fields) >= 3:
        signals.append("multiple_fields")
    if comparison:
        signals.append("comparison")
    if verify:
        signals.append("conflicting_claims" if conflicting else "verification")
    if has(r"synthesi\w*|aggregat\w*|summari[sz]e|average|rank|combine"):
        signals.append("synthesis")
    if has(r"then|after that|based on|using (?:these|those|the results)"):
        signals.append("dependent_steps")
    if has(r"json|csv|table|yaml|structured output"):
        signals.append("structured_output")
    if not urls and not fields and not counts["record"] and not signals:
        signals.append("ambiguous")
    score = min(100, sum(rules.weights.get(signal, WEIGHTS[signal]) for signal in signals))
    level = ComplexityLevel.SIMPLE
    if score >= rules.complex:
        level = ComplexityLevel.COMPLEX
    elif score >= rules.moderate:
        level = ComplexityLevel.MODERATE
    return Assessment(
        complexity_level=level, complexity_score=score, detected_signals=signals,
        concise_reason=", ".join(s.replace("_", " ") for s in signals) or "Focused extraction",
        estimated_source_count=max(1, counts["source"]), requires_comparison=comparison,
        requires_verification=verify, requires_multi_page_navigation=multi,
        requested_fields=fields, requested_records=counts["record"] or None,
    )
