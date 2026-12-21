"""A bounded, evidence-backed routing decision for a hypothetical support team."""

import json
import re
from decimal import Decimal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field, create_model

from .citations import citation, confirmed
from .inference import Inference
from .recovery import Failure
from .state import (
    AgentState, Claim, RequirementCoverage, RoutingChoice, RoutingOption, SupportBrief, Verification,
)
from .telemetry import redact

CATALOG = "https://console.groq.com/docs/models"
MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
PAGES = [CATALOG, *("https://console.groq.com/docs/model/" + model for model in MODELS)]
WORKLOAD = (
    "100,000 tickets/month (70% FAQ, 20% technical, 10% urgent), "
    "2,000 input and 300 billed output tokens per ticket"
)
OBJECTIVE = (
    "Compare Groq models for support routing on a $60 monthly budget with a 10% reserve. "
    + WORKLOAD + ". Recommend a pilot and a quality test. " + " ".join(PAGES)
)
_TEMPLATE = re.escape(OBJECTIVE).replace("60", r"([1-9][0-9]{0,4})")


def pilot_budget(objective: str) -> int | None:
    match = re.fullmatch(_TEMPLATE, objective.strip())
    return int(match[1]) if match else None


def prices(catalog: str, detail: str, model: str) -> tuple[str, str]:
    """Match one production row and the corresponding model's uncached pricing block."""
    if catalog.startswith("HTML capture\n"):
        rows = [row.split(" | ") for row in catalog.splitlines()]
        values = [row[2] for row in rows if len(row) > 2 and row[0].endswith(" " + model)]
        match = re.fullmatch(r"\$(\d+\.\d+) input \$(\d+\.\d+) output", values[0]) if len(values) == 1 else None
        if not match or len(rows) < 3 or rows[2][2:3] != ["PRICE PER 1M TOKENS"]:
            raise Failure("missing_evidence", "Production pricing was unavailable.")
        rates = list(match.groups())
        detail_lines = detail.splitlines()
        actual = [v for k, v in zip(detail_lines, detail_lines[1:]) if k in ("Input", "Output")]
        if detail_lines[:3] != ["HTML capture", model, "PRICING"] or actual != ["$" + v for v in rates]:
            raise Failure("verification_failed", "The two published price sources did not agree.")
        return tuple(rates)
    production = catalog.partition('- link "Production Models"')[2].split("- table ", 2)
    if len(production) < 2 or 'columnheader "PRICE PER 1M TOKENS"' not in production[1]:
        raise Failure("missing_evidence", "Groq production pricing units could not be verified.")
    rows = [row for row in re.split(r"- row \[ref=\w+\]:", production[1])
            if re.search(r'- cell "[^"\n]*\b' + re.escape(model) + '"', row)]
    rates = re.findall(r'- cell "\$(\d{1,4}\.\d{1,6}) input \$(\d{1,4}\.\d{1,6}) output"',
                       rows[0]) if len(rows) == 1 else []
    header, _, section = detail.partition('- heading "PRICING"')
    if len(rates) != 1 or not re.search(r"- code \[ref=\w+\]: " + re.escape(model) + r"\s*$", header, re.M):
        raise Failure("missing_evidence", f"Could not match the production price row to {model}.")
    fields = re.findall(
        r"- generic \[ref=\w+\]: (Input|Output)\s*\n\s*- generic \[ref=\w+\]:\s*\n"
        r"\s*- generic \[ref=\w+\]: \$(\d+\.\d+)\s*$", section.partition("- heading ")[0], re.M,
    )
    if fields != [("Input", rates[0][0]), ("Output", rates[0][1])]:
        raise Failure("verification_failed", f"Could not reconcile both published rates for {model}.")
    return rates[0]


def compare(state: AgentState, budget: int) -> Verification:
    pages = {item["source_url"]: item for item in state["evidence"]
             if confirmed(item, state["execution_id"]) and not item["metadata"].get("truncated")}
    if len(state["evidence"]) != len(PAGES) or set(pages) != set(PAGES):
        raise Failure("missing_evidence", "Need complete captures of the Groq catalog and both model pages.")
    report = Verification()
    quotes = {url: [] for url in PAGES}
    totals = []
    for number, model in enumerate(MODELS, 1):
        url = PAGES[number]
        inp, out = prices(pages[CATALOG]["content"], pages[url]["content"], model)
        quotes[CATALOG].extend([model, f"${inp} input ${out} output"])
        quotes[url] = [model, f"${inp}", f"${out}"]
        ids = [pages[key]["evidence_id"] for key in (CATALOG, url)]
        key, claim = f"R{number}", f"C{number}"
        report.claim_requirements[key] = f"{model} pricing"
        report.claims.append(Claim(
            claim_id=claim, claim_type="ATTRIBUTED_STATEMENT", requirement_ids=[key],
            claim_text=f"{model} · ${inp} input / ${out} output per million tokens",
            proposed_evidence_ids=ids, verified_evidence_ids=ids, source_count=2,
            supporting_quotes=quotes[CATALOG][-2:], verification_status="SUPPORTED",
            verification_reason="Matched the production catalog to the model page. Cached input excluded.",
        ))
        report.requirement_coverage.append(RequirementCoverage(
            requirement_id=key, requested_property=report.claim_requirements[key], evidence_ids=ids,
            supporting_claim_ids=[claim], coverage_status="SATISFIED",
        ))
        totals.append((Decimal(inp) * 2000 + Decimal(out) * 300) * 100_000 / 1_000_000)
    report.citations = [citation(pages[url], n, quotes[url]) for n, url in enumerate(PAGES, 1)]
    metrics = report.verification_metrics
    metrics.initial_draft_findings = len(report.claims)
    metrics.valid_citation_count = sum(len(c.verified_evidence_ids) for c in report.claims)
    metrics.unique_source_count = metrics.required_source_count = metrics.covered_source_count = len(pages)
    report.verification_limitations.append(
        "Three pages from one publisher. Projections assume one uncached call per ticket, no retries or "
        "other fees. Quality and latency have not been measured."
    )
    cap = Decimal(budget) * Decimal("0.90")
    brief = SupportBrief(monthly_budget=budget, spending_cap=f"{cap:.2f}", options=[])
    for plan, queues, share in [
        ("base", "None", 0), ("urgent", "Urgent", 10), ("technical", "Technical", 20),
        ("both", "Technical + urgent", 30), ("all", "All queues", 100),
    ]:
        cost = (totals[0] * (100 - share) + totals[1] * share) / 100
        brief.options.append(RoutingOption(plan_id=plan, queues=queues, large_percent=share,
                                           monthly_usd=f"{cost:.2f}", eligible=cost <= cap))
    report.support_brief = brief
    return report


async def recommend(brief: SupportBrief, inference: Inference) -> RoutingChoice:
    eligible = {row.plan_id: row.queues for row in brief.options if row.eligible}
    if not eligible:
        raise Failure("verification_failed", "No routing option fits the budget with the reserve intact.")

    # Constrain the tool schema as well as validating the returned ID locally.
    schema = create_model(
        "ChooseRoutingPilot", __base__=RoutingChoice,
        plan_id=(str, Field(description="Copy exactly one eligible plan_id.",
                            json_schema_extra={"enum": list(eligible)})),
    )

    def bind(model, profile):
        if profile.provider != "groq":
            raise Failure("configuration", "The support pilot requires a Groq evaluator.")
        return model.with_structured_output(schema, method="function_calling", include_raw=True)

    def messages():
        return [
            SystemMessage(content=(
                "Design a support triage pilot. Copy one plan_id verbatim from the options. Each option "
                "lists queues on GPT-OSS 120B, all others get 20B. Prioritize complex reasoning, keep urgent cases under "
                "human review. Give a concrete rationale and one measurable quality_gate against the 20B "
                "baseline on labeled tickets. Be concise. Do not assert measured performance or quote costs."
            )),
            HumanMessage(content=json.dumps({
                "workload": WORKLOAD,
                "options": [{"plan_id": key, "queues_on_120b": value} for key, value in eligible.items()],
            })),
        ]

    def validate(raw):
        choice = RoutingChoice.model_validate(raw)
        choice.plan_id = choice.plan_id.strip().lower()
        if choice.plan_id not in eligible:
            raise Failure("verification_failed", "Groq selected an unknown or over-budget plan.")
        for text in (choice.rationale, choice.quality_gate):
            if len(text.strip()) < 10 or redact(text) != text or "://" in text:
                raise Failure("verification_failed", "Groq did not return a usable recommendation.")
        return choice

    return await inference.invoke("evaluator", bind, messages, validate)
