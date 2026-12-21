"""Serial campaign admission around the production async execution service."""

import asyncio
import hashlib
import os
import json
import platform
import random
import re
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from orchestration.config import ProviderConfig, WorkflowConfig, load_llm_config
from orchestration.cost import BudgetStop, CostPolicy, Ledger
from orchestration.graph import build_orchestrator_graph, run_orchestrator_execution
from orchestration.model_registry import ModelProfile, Registry, RoutingPolicy, load_registry
from orchestration.pricing import Price, Prices, load_prices
from storage.repository import Repository

from . import scoring
from .adapters import Blocked, SimulatedModel, installed_mcp, session, site
from .dataset import PROFILES, ROOT, VERSION, Dataset

MODES = {"offline": "OFFLINE SIMULATION", "local_browser": "LOCAL BROWSER INTEGRATION",
         "live_model": "LIVE MODEL EVALUATION"}
RESULTS = ROOT / "results"
FROZEN_CHECKSUM = "a25db8fcd325b8c7b1e11be3894f2b140e4ca8718e81f8f44247b1f7fb30b006"


@dataclass(frozen=True)
class Options:
    mode: str = "offline"
    profile: str | None = None
    category: str | None = None
    difficulty: str | None = None
    task_id: str | list[str] | None = None
    groq_snapshot: bool = False
    limit: int | None = None
    repetitions: int | None = None
    seed: int = 42
    output_dir: Path = RESULTS
    timeout: float = 60
    max_calls: int | None = None
    max_seconds: float | None = None
    max_usd: Decimal | None = None
    authorize_live: bool = False
    resume: str | None = None
    dry_run: bool = False
    split: str = "all"
    model_profile: str | None = None


def plan(data, opts):
    if (opts.mode not in MODES or opts.profile and opts.profile not in PROFILES
            or not 0 < opts.timeout <= 3600 or opts.limit is not None and not 1 <= opts.limit <= 100
            or opts.repetitions is not None and not 1 <= opts.repetitions <= 100
            or opts.max_calls is not None and not 1 <= opts.max_calls <= 1_000_000
            or opts.max_seconds is not None and not 0 < opts.max_seconds <= 86400
            or opts.max_usd is not None and (not opts.max_usd.is_finite() or opts.max_usd < 0)):
        raise Blocked("Invalid campaign limits or profile.")
    if opts.model_profile is not None and (
        opts.mode != "live_model" or opts.profile != "fixed_sequential"
        or not re.fullmatch(r"[\w.-]{1,64}", opts.model_profile)
    ):
        raise Blocked("Select a valid primary model profile for a fixed live pilot.")
    if opts.groq_snapshot and (opts.mode != "live_model" or opts.profile != "fixed_sequential"
                               or not opts.model_profile or not opts.max_usd):
        raise Blocked("Groq snapshot requires a fixed live profile, primary model ID and positive strict USD cap.")
    if opts.mode == "live_model":
        if not all((opts.profile, opts.limit, opts.max_calls, opts.max_seconds, opts.repetitions)):
            raise Blocked("Live pilots require one profile, limit, repetitions, max-calls and max-seconds.")
        if not opts.dry_run and (not opts.authorize_live or opts.resume):
            raise Blocked("Live execution requires explicit authorization and a fresh campaign.")
    selected = [opts.task_id] if isinstance(opts.task_id, str) else opts.task_id
    tasks = [t for t in data.tasks if (not selected or t.task_id in selected)
             and (not opts.category or t.category == opts.category)
             and (not opts.difficulty or t.difficulty == opts.difficulty)
             and (opts.split == "all" or opts.split in t.tags)]
    rng = random.Random(opts.seed)
    if selected is not None:
        if not selected or len(tasks) != len(selected) or opts.limit and len(selected) > opts.limit:
            raise Blocked("Task IDs must be unique, applicable, within the limit and in the selected split.")
        tasks.sort(key=lambda t: selected.index(t.task_id))
    else:
        rng.shuffle(tasks)
    trials = []
    for task in tasks[:opts.limit]:
        profiles = [opts.profile] if opts.profile else list(PROFILES[:3])
        for repetition in range(1, (opts.repetitions or 1) + 1):
            rng.shuffle(profiles)
            trials.extend((task, p, repetition) for p in profiles if p in task.applicable_execution_profiles)
    if not trials or selected and set(selected) != {t.task_id for t, _, _ in trials}:
        raise Blocked("No applicable tasks or incompatible selection.")
    return trials


def git_state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return None, None


def configuration(opts):
    if opts.mode == "live_model":
        from api.schemas import Settings
        from orchestration.config import BrowserLimits

        settings = Settings.from_env()
        if opts.groq_snapshot:
            primary = load_llm_config(resolve_credentials=not opts.dry_run)
            if (primary.provider, primary.model) != ("groq", "openai/gpt-oss-120b"):
                raise Blocked("Configured provider or model does not match the Groq pricing snapshot.")
            if not opts.dry_run and not primary.api_key:
                raise Blocked("Groq credentials are unavailable.")
            if os.getenv("GROQ_BASE_URL") or os.getenv("GROQ_API_BASE") or any(os.getenv(k, "").lower() in {"1", "true"} for k in (
                "LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2",
            )):
                raise Blocked("The benchmark requires the standard Groq endpoint and tracing disabled.")
            registry = load_registry(primary, primary_only=True, preview=opts.dry_run)
        else:
            registry = load_registry(load_llm_config())
        if not registry.profiles:
            raise Blocked("No configured model.")
        if opts.model_profile and route(registry, opts.profile, opts.max_calls).profiles[0].profile_id != opts.model_profile:
            raise Blocked("Configured primary model profile does not match the requested profile.")
        prices = load_prices(ROOT/"groq-pricing.yaml" if opts.groq_snapshot else settings.pricing_configuration_path)
        policy = CostPolicy(**settings.model_dump(include=set(CostPolicy.model_fields)))
        if opts.groq_snapshot:
            policy = policy.model_copy(update={
                "max_output_tokens_per_call": min(4096, policy.max_output_tokens_per_call or 4096),
            })
            registry = route(registry, opts.profile, opts.max_calls)
        policy = budget(policy, opts.max_usd)
        limits = WorkflowConfig(**settings.model_dump(include=set(BrowserLimits.model_fields)),
                                max_iterations=settings.max_iterations,
                                require_complete_usage=policy.monetary_budget_enabled and policy.strict_cost_budget,
                                deadline=min(settings.workflow_timeout, opts.timeout))
        return registry, prices, policy, limits
    models = tuple(ModelProfile(
        profile_id=name, model=name, provider="groq", reasoning=tier, cost=tier,
        tool_calling=True, structured_output=True, fallback_eligible=True,
    ) for name, tier in (("sim-compact", "low"), ("sim-deep", "high")))
    primary = ProviderConfig(provider="groq", model=models[0].model)
    registry = Registry(primary, RoutingPolicy(profiles=models), borrowed=True)
    prices = Prices(prices=tuple(Price(
        provider=p.provider, model=p.model, pricing_version="fictional-v1", pricing_source="Offline fixture",
        input_price_per_million_tokens=1, output_price_per_million_tokens=2,
        hard_input_token_limit=50000, output_limit_enforced=True,
    ) for p in models))
    return registry, prices, CostPolicy(max_output_tokens_per_call=2048), WorkflowConfig(deadline=opts.timeout, backoff=0)


def route(registry, profile, remaining):
    policy = registry.policy
    updates = {"max_model_calls": min(remaining, policy.max_model_calls, 24)}
    if profile == "fixed_sequential":
        fixed = next((p for p in registry.profiles if p.provider == registry.primary
                      and p.model == registry.providers[registry.primary].model
                      and all(p.supports(r) for r in ("supervisor", "navigator", "extractor", "evaluator"))), None)
        if not fixed:
            raise Blocked("The configured primary model cannot serve all four roles.")
        updates.update(profiles=(fixed,), allow_cross_provider_fallback=False)
    return Registry(registry.providers[registry.primary], policy.model_copy(update=updates), registry.providers,
                    borrowed=not registry.providers[registry.primary].api_key)


def budget(policy, remaining):
    if remaining is None:
        return policy
    if policy.monetary_budget_enabled:
        remaining = min(remaining, policy.max_estimated_cost_usd_per_run)
    if not policy.max_output_tokens_per_call:
        raise Blocked("A campaign USD limit requires an enforceable output limit.")
    return CostPolicy(monetary_budget_enabled=True, strict_cost_budget=True, max_estimated_cost_usd_per_run=remaining,
                      max_output_tokens_per_call=policy.max_output_tokens_per_call)


def fingerprint(files):
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(files))).hexdigest()


def routing_checksum(policy):
    settings = policy.model_dump(mode="json")
    for profile in settings["profiles"]:
        profile["roles"] = sorted(profile["roles"])
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def manifest_for(data, opts, trials, config):
    registry, prices, policy, limits = config
    revision, dirty = git_state()
    price_hash = hashlib.sha256(prices.model_dump_json().encode()).hexdigest()
    return dict(
        schema_version=1, dataset_version=VERSION, checksum=data.checksum, scoring_version=scoring.VERSION,
        git_revision=revision, dirty=dirty, python=platform.python_version(),
        code_checksum=fingerprint([p for pkg in (ROOT, ROOT.parent/"orchestration", ROOT.parent/"storage")
                                   for p in pkg.glob("*.py")]),
        mode=opts.mode, label=MODES[opts.mode], seed=opts.seed, repetitions=opts.repetitions or 1,
        planned=dict(Counter(p for _, p, _ in trials)), task_count=len({t.task_id for t, _, _ in trials}),
        trial_order=[[t.task_id, p, r] for t, p, r in trials],
        profiles=[p.profile_id for p in registry.profiles],
        model_limits=dict(max_calls=min(24, registry.policy.max_model_calls),
                          verification_batches=registry.policy.max_verification_batches,
                          claims_per_batch=registry.policy.verification_batch_size),
        routing_checksum=routing_checksum(registry.policy),
        price_version=price_hash, pricing_versions=sorted({p.pricing_version or "unversioned" for p in prices.prices}),
        workflow_limits=limits.model_dump(exclude=set() if opts.mode == "live_model" else {"require_complete_usage"}),
        policy=policy.model_dump(mode="json"),
        max_calls=min(opts.max_calls or 24*len(trials), min(24, registry.policy.max_model_calls)*len(trials)),
        max_seconds=opts.max_seconds, max_usd=str(opts.max_usd) if opts.max_usd is not None else None,
        filters={key: getattr(opts, key) for key in ("category", "difficulty", "task_id", "limit", "split", "profile")},
        browser="simulated" if opts.mode == "offline" else "isolated local Playwright MCP",
        provider=registry.primary if opts.mode == "live_model" else "simulated literal extractor",
        **({"model_profile": opts.model_profile, "groq_snapshot": opts.groq_snapshot}
           if opts.mode == "live_model" else {}),
    )


def invocation_records(result):
    steps = {s["details"]["invocation_id"]: s for s in result.execution_steps
             if s["event_type"] == "model" and s.get("details", {}).get("invocation_id")}
    records = []
    for call in result.invocations:
        step = steps[call.invocation_id]
        details = step["details"]
        records.append(dict(
            call.model_dump(mode="json", exclude={"pricing_snapshot"}),
            retry_index=details["retry_index"], parse_status=details["parse_status"],
            error_category=step["error_category"],
        ))
    return records


def measurements(result):
    usage, cost = result.model_usage, result.cost_summary
    status = result.workflow_status.value
    return dict(
        execution_id=result.execution_id, status=status, strategy=result.strategy, execution_type=result.execution_type,
        duration_ms=result.duration_ms, collection_ms=result.collection_duration_ms,
        verification_ms=result.verification_metrics.verification_duration_ms, peak_workers=result.peak_active_workers,
        worker_failures=result.failed_task_count if result.worker_results else 0, model_calls=result.model_call_count,
        tool_calls=result.tool_call_count, retries=result.retry_count, fallbacks=usage.fallback_attempts,
        escalations=usage.escalation_count, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens, cost_status=cost.cost_status, cost=cost.model_dump(mode="json")["estimated_cost_usd"],
        subtotal=cost.model_dump(mode="json")["known_cost_subtotal_usd"], stop_cause=result.budget_summary.stop_cause,
        reserved=str(result.budget_summary.reserved_usd), timeout=result.budget_summary.stop_cause == "EXECUTION_DEADLINE"
        or any(s["error_category"] in {"worker_timeout", "tool_timeout", "model_timeout"} and s["event_type"] == "failure"
               for s in result.execution_steps),
        invocations=invocation_records(result),
        verification=result.verification_metrics.model_dump(),
        browser_tool_ms=sum(s["duration_ms"] for s in result.execution_steps if s["event_type"] == "tool"),
        diagnostics=sorted({s["error_category"] for s in result.execution_steps if s["error_category"]}),
    )


async def execute(task, pages, profile, registry, config, limits, policy, graph, recorder, origin, simulated,
                  *, browser_factory=None):
    if not simulated and not origin:
        raise Blocked("Live inference requires an active fixture server.")
    selected = {scoring.ORIGIN + k: pages[k] for k in task.source_references}
    objective = task.objective + " Sources: " + " ".join(selected)
    capture_start = None
    capture_ms = None

    def measure(event):
        nonlocal capture_start, capture_ms
        if event["event_type"] == "execution_plan_created":
            capture_start = monotonic()
        if event["event_type"] == "evidence" and capture_start is not None and capture_ms is None:
            capture_ms = round((monotonic() - capture_start)*1000, 3)

    result = await run_orchestrator_execution(
        objective, compiled_graph=graph, registry=registry, config=limits, on_event=measure,
        prices=config[1], cost_policy=policy, recorder=recorder,
        parallelism="parallel" if profile == "adaptive_parallel" else "sequential",
        client_factory=partial(browser_factory or session, selected, task.fault, origin), isolated_sessions=True,
        profile_factory=(lambda _: SimulatedModel()) if simulated else None,
    )
    if not simulated and result.collection_duration_ms is None:
        result.collection_duration_ms = capture_ms
    return result


def unscored(label):
    return dict(correct=False, assessable=False, errors=["harness_error"],
                missing=label.mandatory_requirements, expected_outcomes=[s.value for s in label.expected_terminal_outcomes],
                evidence_sources=[], candidate_claims=0, candidate_supported=0, published_claims=0,
                published_supported=0, unassessable_claims=0, unsupported=0, correct_facts=0,
                required_facts=len(label.expected_facts + label.expected_records), structured=bool(label.expected_records),
                cited_claims=0, associations=0, valid_associations=0, required_conflicts=len(label.expected_conflicts),
                detected_conflicts=0, correct_conflicts=0, abstention_expected=label.expected_abstention,
                abstained=False, required=len(label.mandatory_requirements), satisfied=0)


def remaining_usd(funds, row):
    if funds is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 64
        spent = sum(Decimal(c["estimated_cost_usd"]) for c in row["invocations"]
                    if c["estimated_cost_usd"] is not None)
        return funds - spent - Decimal(row["reserved"])


def experiment_path(root, key):
    if not re.fullmatch("[0-9a-f]{32}", key) or (root/key).resolve() != root.resolve()/key:
        raise Blocked("Invalid experiment ID.")
    return root/key


def read_rows(db):
    return [json.loads(row[0]) for row in db.execute("SELECT payload FROM trials ORDER BY rowid")]


def initialize(db, manifest, resume):
    if resume:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise Blocked("Unsupported experiment format.")
        saved = json.loads(db.execute("SELECT manifest FROM campaign").fetchone()[0])
        for key in manifest.keys() - {"git_revision", "dirty"}:
            if saved.get(key) != manifest[key]:
                raise Blocked("Incompatible experiment configuration.")
        return saved
    db.executescript("""PRAGMA user_version=1;
        CREATE TABLE campaign(manifest TEXT, elapsed REAL);
        CREATE TABLE trials(task TEXT, profile TEXT, repetition INTEGER, payload TEXT,
                            PRIMARY KEY(task, profile, repetition));""")
    db.execute("INSERT INTO campaign VALUES (?,0)", (json.dumps(manifest),))
    db.commit()
    return manifest


class TrialRecorder(Repository):
    """Keep the final accounting snapshot if execution propagates cancellation."""

    latest = None

    async def finish(self, result, category=None):
        self.latest = result
        await super().finish(result, category)


def snapshot_limits(config, opts, trials):
    catalog, prices, policy, limits = config
    profile, = catalog.profiles
    rate = prices.lookup(profile.provider, profile.model)
    try:
        bound = Ledger("preview", prices, policy).bound(rate)
    except BudgetStop:
        raise Blocked("Strict benchmark pricing or enforceable token bounds unavailable.") from None
    if bound > policy.max_estimated_cost_usd_per_run:
        raise Blocked("Strict USD cap cannot reserve even one request.")
    per_run = catalog.policy.max_model_calls
    calls = min(opts.max_calls, per_run * len(trials))
    return dict(provider=profile.provider, model=profile.model, model_profile=profile.profile_id,
                max_calls=calls, workflow_call_ceiling=per_run, workflow_seconds=limits.deadline,
                output_token_limit=policy.max_output_tokens_per_call, input_token_bound=rate.hard_input_token_limit,
                max_retries=limits.max_retries, verification_batches=catalog.policy.max_verification_batches,
                strict=True, commercial_pricing=rate.pricing_version, max_reservation_usd=str(bound),
                workflow_usd=str(policy.max_estimated_cost_usd_per_run),
                maximum_estimated_usd=str(min(opts.max_usd, calls*bound)),
                authentication="unverified")


def live_stop(row, strict):
    for reason in ("configuration", "isolation", "browser_session", "discovery_error",
                   "incompatible_model", "unexpected", "missing_tool", "model_error", "cancelled"):
        if reason in row["diagnostics"]:
            return reason
    if row["stop_cause"] in {"TOKEN_LIMIT", "MONETARY_LIMIT", "ACCOUNTING_INCOMPLETE"}:
        return row["stop_cause"]
    if strict and (row["model_calls"] != len(row["invocations"]) or
                   any(c["cost_status"] != "KNOWN" for c in row["invocations"])):
        return "ACCOUNTING_INCOMPLETE"
    return None


async def run(opts, progress=print):
    from .reporting import report

    campaign_start = monotonic()
    data = Dataset()
    trials = plan(data, opts)
    if opts.mode == "live_model" and data.checksum != FROZEN_CHECKSUM:
        raise Blocked("Live evaluation requires the frozen dataset.")
    config = configuration(opts) if opts.groq_snapshot else None
    snapshot = snapshot_limits(config, opts, trials) if config else {}
    if opts.dry_run:
        live = opts.mode == "live_model"
        ids = list(dict.fromkeys(t.task_id for t, _, _ in trials))
        preview = dict(
            mode=opts.mode, task_ids=ids, tasks=len(ids), trials=len(trials), repetitions=opts.repetitions or 1,
            planned=dict(Counter(p for _, p, _ in trials)), max_calls=min(opts.max_calls or 24*len(trials), 24*len(trials)),
            max_seconds=opts.max_seconds, max_usd=opts.max_usd, workflow_seconds=opts.timeout,
            workflow_call_ceiling=min(opts.max_calls or 24, 24),
            model_profile=opts.model_profile or ("configured at execution" if live else "simulated"),
            commercial_pricing="unknown (not loaded)" if live else "not applicable",
            prerequisites=["explicit authorization", "matching configured provider and credentials",
                           "isolated local Playwright MCP and Chromium",
                           "verified pricing and enforced token bounds for a USD cap"] if live else [],
        )
        return {**preview, **snapshot}
    if opts.mode != "offline":
        installed_mcp()
    config = config or configuration(opts)
    catalog, prices, policy, limits = config
    budget(policy, opts.max_usd)
    manifest = manifest_for(data, opts, trials, config)
    if snapshot:
        manifest["snapshot"] = snapshot
    key = opts.resume or uuid4().hex
    manifest["experiment_id"] = key
    folder = experiment_path(opts.output_dir, key)
    journal = folder/"trials.db"
    if opts.resume:
        if not journal.is_file() or journal.is_symlink() or (folder/"metrics.json").exists():
            raise Blocked("Expected an incomplete experiment.")
    else:
        folder.mkdir(parents=True)
    progress(f"{MODES[opts.mode]} {key} - {len(trials)} planned attempts")
    with closing(sqlite3.connect(journal, timeout=0)) as db, TemporaryDirectory() as temp:
        manifest = initialize(db, manifest, opts.resume)
        db.execute("BEGIN IMMEDIATE")
        rows = read_rows(db)
        completed = {(r["task_id"], r["profile"], r["repetition"]) for r in rows}
        calls_left = manifest["max_calls"] - sum(r["model_calls"] or 0 for r in rows)
        funds = opts.max_usd
        if funds is not None:
            for r in rows:
                funds = remaining_usd(funds, r)
        elapsed = db.execute("SELECT elapsed FROM campaign").fetchone()[0]
        started = campaign_start if opts.mode == "live_model" else monotonic()
        recorder = TrialRecorder(Path(temp)/"scratch.db")
        graph = build_orchestrator_graph()
        await recorder.open()
        try:
            pages = {slug: data.pages[slug] for task, _, _ in trials for slug in task.source_references}
            async with (site(pages) if opts.mode != "offline" else nullcontext(None)) as origin:
                for task, profile, repeat in trials:
                    identity = task.task_id, profile, repeat
                    if identity in completed:
                        continue
                    seconds = opts.max_seconds - elapsed - (monotonic()-started) if opts.max_seconds else limits.deadline
                    if calls_left <= 0 or seconds <= 0 or funds is not None and funds <= 0:
                        break
                    registry = route(catalog, profile, calls_left)
                    current = limits.model_copy(update={"deadline": min(seconds, limits.deadline)})
                    label = data.labels[task.task_id]
                    measures = dict(status="HARNESS_ERROR", diagnostics=[], timeout=False, cost_status="UNKNOWN",
                                    cost=None, subtotal=None, invocations=[], reserved="0", execution_type=None,
                                    **dict.fromkeys(("duration_ms", "collection_ms", "verification_ms", "peak_workers",
                                                     "worker_failures", "model_calls", "tool_calls", "retries",
                                                     "fallbacks", "escalations", "input_tokens", "output_tokens",
                                                     "total_tokens")))
                    recorder.latest = None
                    cancelled = False
                    try:
                        result = await execute(task, data.pages, profile, registry, config, current, budget(policy, funds),
                                               graph, recorder, origin, opts.mode != "live_model")
                        measures = measurements(result)
                        score = scoring.grade(result, label, data.pages)
                        if not result.history_available:
                            score["errors"].append("harness_storage")
                    except asyncio.CancelledError:
                        if opts.mode != "live_model":
                            raise
                        cancelled = True
                        score = unscored(label)
                        score["errors"] = ["cancelled"]
                        if recorder.latest is not None:
                            measures = measurements(recorder.latest)
                        measures.update(status="CANCELLED", diagnostics=["cancelled"])
                    except Exception:
                        score = unscored(label)
                    row = dict(experiment_id=key, task_id=task.task_id, profile=profile, repetition=repeat, category=task.category,
                               holdout="holdout" in task.tags, price_version=manifest["price_version"],
                               **score, **measures)
                    if opts.mode == "live_model":
                        row["campaign_stop"] = live_stop(row, current.require_complete_usage)
                        row["timeout"] |= "model_timeout" in row["diagnostics"]
                    db.execute("INSERT INTO trials VALUES(?,?,?,?)", (*identity, json.dumps(row)))
                    db.execute("UPDATE campaign SET elapsed=?", (elapsed + monotonic()-started,))
                    db.commit()
                    rows.append(row)
                    if cancelled:
                        report(folder, manifest, rows)
                        raise asyncio.CancelledError()
                    if "harness_error" in row["errors"] or "harness_storage" in row["errors"]:
                        break
                    calls_left -= result.model_call_count
                    funds = remaining_usd(funds, row)
                    if row.get("campaign_stop"):
                        break
                    if funds is not None and result.budget_summary.stop_cause in {"TOKEN_LIMIT", "MONETARY_LIMIT"}:
                        break
                    if len(rows) % 10 == 0 or len(rows) == len(trials):
                        progress(f"{len(rows)}/{len(trials)}")
                    db.execute("BEGIN IMMEDIATE")
        finally:
            recorder.db.close()
        db.rollback()
    report(folder, manifest, rows)
    if any("harness_error" in r["errors"] or "harness_storage" in r["errors"] for r in rows):
        raise Blocked("Harness error. Inspect the retained failure report before retrying.")
    return dict(experiment_id=key, attempted=len(rows), planned=len(trials),
                correct=sum(r["correct"] for r in rows), false_success=sum("false_success" in r["errors"] for r in rows))
