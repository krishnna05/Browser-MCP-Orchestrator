"""Compare workday overlap and offer a candidate two interviews without overtime."""

import json
import re
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import HumanMessage, SystemMessage

from .citations import citation, confirmed
from .inference import Inference
from .recovery import Failure
from .state import (
    AgentState, Claim, InterviewBrief, InterviewChoice, InterviewOption, RequirementCoverage, Verification,
)
from .telemetry import redact

CITIES = {
    "London": ("Europe/London", "uk/london"),
    "New York": ("America/New_York", "usa/new-york"),
    "Bengaluru": ("Asia/Kolkata", "india/bengaluru"),
}
PAGES = ["https://www.timeanddate.com/worldclock/" + path for _, path in CITIES.values()]
OBJECTIVE = (
    "Find an interview schedule for a London candidate and teams in Bengaluru and New York. "
    "Keep everyone within 9 am to 5 pm local time. Compare a one-hour panel with two half-hour "
    "interviews and draft a friendly invitation.\n" + " ".join(PAGES)
)
HALF = timedelta(minutes=30)


def schedule(now: datetime, zones: dict[str, ZoneInfo]) -> InterviewBrief:
    london = zones["London"]
    day = now.astimezone(london).date() + timedelta(days=2)
    while day.weekday() >= 5:
        day += timedelta(days=1)

    def boundary(city: str, hour: int) -> datetime:
        return datetime.combine(day, time(hour), zones[city]).astimezone(london)

    def span(start: datetime, city: str) -> str:
        local = start.astimezone(zones[city])
        return f"{local:%H:%M}–{local + HALF:%H:%M}"

    opening = {city: boundary(city, 9) for city in zones}
    closing = {city: boundary(city, 17) for city in zones}
    overlap = min(closing.values()) - max(opening.values())
    options = []
    for name, margin in (("compact", timedelta()), ("buffered", HALF)):
        first = min(closing["London"], closing["Bengaluru"]) - HALF - margin
        second = max(opening["London"], opening["New York"]) + margin
        if (first < max(opening["London"], opening["Bengaluru"]) or first + HALF > second
                or second + HALF > min(closing["London"], closing["New York"])):
            raise Failure("verification_failed", "The split interviews fall outside office hours.")
        options.append(InterviewOption(
            plan_id=name, london_first=span(first, "London"), bengaluru=span(first, "Bengaluru"),
            london_second=span(second, "London"), new_york=span(second, "New York"),
            gap_minutes=int((second - first - HALF).total_seconds() // 60),
        ))
    return InterviewBrief(day=day.strftime("%A, %d %B %Y"), options=options,
                          overlap_minutes=max(0, int(overlap.total_seconds() // 60)))


def compare(state: AgentState, now: datetime | None = None) -> Verification:
    now = now or datetime.now(timezone.utc)
    try:
        zones = {city: ZoneInfo(name) for city, (name, _) in CITIES.items()}
    except ZoneInfoNotFoundError:
        raise Failure("configuration", "Install the project's tzdata dependency to check local times.") from None
    report = Verification()
    for number, (city, url) in enumerate(zip(CITIES, PAGES), 1):
        pages = [e for e in state["evidence"] if e["source_url"] == url and
                 confirmed(e, state["execution_id"]) and not e["metadata"].get("truncated")]
        if len(pages) != 1:
            raise Failure("missing_evidence", f"Need one complete clock page for {city}.")
        page = pages[0]
        text = page["content"]
        delta = now.astimezone(zones[city]).utcoffset()
        hours, minutes = divmod(abs(int(delta.total_seconds())) // 60, 60)
        amount = f"{hours}:{minutes:02}" if minutes else str(hours)
        direction = "ahead of" if delta > timedelta() else "behind"
        unit = "hour" if amount == "1" else "hours"
        offset = f"{amount} {unit} {direction} UTC/GMT" if delta else "on UTC/GMT time"
        quote = f"{city} is currently {offset}"
        observed = re.findall(r'- generic "(' + re.escape(city) + r' is currently [^"\n]*UTC/GMT[^"\n]*)"', text)
        if f'- heading "Current Local Time in {city},' not in text or observed != [quote]:
            raise Failure("verification_failed", f"Could not match the live {city} clock to the time zone database.")
        ref, claim_id, req = page["evidence_id"], f"C{number}", f"R{number}"
        report.citations.append(citation(page, number, [quote]))
        report.claims.append(Claim(
            claim_id=claim_id, claim_type="ATTRIBUTED_STATEMENT", claim_text=quote, requirement_ids=[req],
            proposed_evidence_ids=[ref], verified_evidence_ids=[ref], source_count=1, supporting_quotes=[quote],
            verification_status="SUPPORTED", verification_reason="Matched the city's current UTC offset to local time zone rules.",
        ))
        report.claim_requirements[req] = city + " clock"
        report.requirement_coverage.append(RequirementCoverage(
            requirement_id=req, requested_property=city + " clock", evidence_ids=[ref],
            supporting_claim_ids=[claim_id], coverage_status="SATISFIED",
        ))
    metrics = report.verification_metrics
    metrics.initial_draft_findings = metrics.valid_citation_count = len(report.claims)
    metrics.unique_source_count = metrics.required_source_count = metrics.covered_source_count = len(PAGES)
    report.interview_brief = schedule(now, zones)
    report.verification_limitations.append(
        "One publisher. Future times use time zone rules for the proposed date. "
        "Office hours are assumed. Public holidays and personal calendars were not checked."
    )
    return report


async def recommend(brief: InterviewBrief, inference: Inference) -> None:
    def bind(model, profile):
        if profile.provider != "groq":
            raise Failure("configuration", "Configure Groq to plan the interview.")
        return model.with_structured_output(InterviewChoice, method="function_calling", include_raw=True)

    def messages():
        return [
            SystemMessage(content=(
                "You are a recruiting coordinator. Recommend compact or buffered for a London candidate "
                "meeting Bengaluru first and New York second. Compact minimizes the candidate's wait. "
                "Buffered leaves space at each team's workday boundary. Explain the trade-off in one "
                "plain sentence to the recruiter. Write invitation as a warm, concise opening to the "
                "candidate inviting them to meet both teams. No greetings, names, dates, times, numbers, "
                "links or signoffs. The app appends the verified schedule. Nothing has been booked."
            )),
            HumanMessage(content=json.dumps([row.model_dump() for row in brief.options])),
        ]

    def validate(raw):
        choice = InterviewChoice.model_validate(raw)
        for text in (choice.invitation, choice.rationale):
            if redact(text) != text or "://" in text or (text == choice.invitation and re.search(r"\d", text)):
                raise Failure("verification_failed", "Groq added unverified details. Review the calculated times below.")
        return choice

    choice = await inference.invoke("evaluator", bind, messages, validate)
    slot = next(row for row in brief.options if row.plan_id == choice.plan_id)
    brief.choice = choice
    brief.draft = (
        f"Hi,\n\n{choice.invitation}\n\n{brief.day} · London time\n"
        f"{slot.london_first} · Bengaluru team\n{slot.london_second} · New York team\n\n"
        "Would these times work for you? We can suggest alternatives if needed."
    )
