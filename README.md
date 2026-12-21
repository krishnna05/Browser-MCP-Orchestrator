# Browser-MCP Orchestrator

Turn a question about public web pages into a report with source quotes. Four LangGraph roles plan the research, navigate with Playwright MCP, extract evidence and check whether the answer covers the request. FastAPI serves the workspace and streams each decision.

**Explore the project** · [Windows setup](#windows-setup) · [One-minute tour](#one-minute-tour) · [Evaluation results](#controlled-evaluation) · [API](#http-api) · [Tests](#verification)

**[Global interview planner](#global-interview-planner)** · Find a time for a London candidate to meet teams in Bengaluru and New York without asking anyone to work late.

**[Groq support routing pilot](#groq-support-routing-pilot)** · See how three live pricing pages, five cost projections and one Groq call inform a support team's model choice.

![Global interview planner with two working-hours interviews, local times and a draft invitation](assets/interview-planner.png)

## Windows setup

Tested with Python 3.13.5, Node.js 24.21.0 and PowerShell. Start in the project root after extracting the source archive or cloning the repository. Use a local folder with a short path, such as `C:\work\browser-mcp`. The first install needs internet access. No activation or frontend build is required.

```powershell
python --version
node --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-windows-py313.txt
npm.cmd ci --ignore-scripts --no-audit --no-fund
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000/). On subsequent starts, run only the last command. Stop with Ctrl+C. Keep one worker and omit `--reload` on Windows so the browser subprocess can start.

## One-minute tour

1. Choose **Global interview planner** and click **Analyze task**. The preview shows the plan without opening websites or calling Groq.
2. For a live run, [install Chromium and configure Groq](#run-a-live-task). Click **Execute workflow** to see the recommendation, a second schedule and a candidate invitation.
3. Switch to **Groq · Support routing** for a budget decision. Both examples use public sources and at most one Groq request each. The screenshots show real runs with hypothetical scenarios.

**What the evaluation establishes.** On 84 matched development tasks with simulated models and browser responses, independent grading improved from 61 to 83 correct outcomes. False successes fell from 16 of 74 reported successes to 0 of 75. The 16 holdouts were excluded from this comparison. A separate browser pilot used local pages and a simulated model. Live AI evaluation has reached preflight only. [Review the protocol and limitations](benchmarks/README.md).

To inspect a local report without a provider key, run this optional command in a second terminal and select **Benchmarks → Refresh**. It uses simulated model and browser responses on ten development tasks.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli run --mode offline --profile adaptive_parallel --limit 10 --split development
```

## Run a live task

Install the Chromium version matched to the npm lockfile once, from a second PowerShell window in the project root.

```powershell
node node_modules/playwright/cli.js install chromium
```

Use a trusted local machine and public pages. **Execute workflow** can send your objective and page excerpts to the provider and incur charges.

- **One run** · Paste a key for the provider shown in the masked field and select **Execute workflow**. The field clears on submission. The key overrides any saved credential for this request and disables cross-provider fallback. The app keeps it out of objectives, history and exports. Decline browser password-saving prompts and keep request headers private.
- **Saved configuration** · Leave the field blank to use existing credentials. Preview works without a key. Both featured examples require Groq for execution. For credentials with exhausted account quota, use an authorized key with available quota. A new key on the same account may share the same limits. Context limits and workflow budgets still apply.
- **Local API clients** · Only the two run endpoints accept a temporary override. Send both `Authorization: Bearer <key>` and `X-Run-Provider: groq` or `openai` with the matching provider. Use loopback and the standard provider endpoint. Keep credentials out of JSON, URLs and screenshots.

### Global interview planner

A London candidate needs to meet two teams. Can everyone stay within their own 9 am to 5 pm workday?

The app checks live clocks for [London](https://www.timeanddate.com/worldclock/uk/london), [Bengaluru](https://www.timeanddate.com/worldclock/india/bengaluru) and [New York](https://www.timeanddate.com/worldclock/usa/new-york) against local time zone rules. All three pages come from one publisher. If a clock is missing or disagrees, the planner stops before calling Groq.

The planner picks the first weekday at least two calendar days ahead in London. It applies daylight saving rules for that date and checks whether a one-hour panel fits. For these cities there is no shared workday window. Two shorter conversations preserve an hour of interview time. One schedule minimizes the candidate's wait. The other leaves each team a half-hour buffer.

Groq receives the two proposed schedules. It recommends one and drafts the opening of an invitation. The app inserts the calculated times in the candidate's time zone. Review calendars and holidays separately. The planner never books meetings or sends messages.

### Groq support routing pilot

Can a support team reserve 10% of a $60 monthly inference budget and still route its most complex tickets to a larger model?

1. Configure Groq and Chromium as above. Choose **Groq · Support routing**, then **Analyze task** to preview the three sources for free.
2. Select **Execute workflow**. The browser reads the [production catalog](https://console.groq.com/docs/models) and the [20B](https://console.groq.com/docs/model/openai/gpt-oss-20b) and [120B](https://console.groq.com/docs/model/openai/gpt-oss-120b) pages. These share a publisher. Missing or inconsistent rates stop the comparison before inference.
3. Inspect **Results**. The app calculates five monthly projections locally for 100,000 tickets (70% FAQ, 20% technical, 10% urgent). Each ticket uses one uncached call with 2,000 input and 300 billed output tokens. The estimate excludes retries and other fees. The configured Groq evaluator receives only the hypothetical workload and affordable queue assignments. It gets one attempt to suggest a pilot and a quality test. Actual API usage is reported separately.
4. Change only the dollar amount to a positive whole number up to 99,999 and rerun. If no plan fits, the comparison remains available without a model call. Other objective edits return to the general workflow.

In the sample run below, the app projected $53.30/month for technical tickets on 120B and the rest on 20B, versus $44.80 for 20B alone. The pilot asks whether better technical triage justifies the extra $8.50. The percentages in the quality test are proposed targets. Live prices and recommendations can change.

![Live Groq example with a proposed 80/20 split, five cost projections and published rates](assets/support-routing.png)

The pilot does not process customer tickets or measure accuracy. Keep urgent cases under human review. Test the proposal on labeled examples before rollout.

For large pages, Playwright can return a link to a saved snapshot during navigation. The app requests the actual page text from the same browser session before extracting evidence. Only inline content can be reused directly.

If the provider rate-limits a request, the client respects its retry delay within the workflow deadline and limits repeated attempts on the same model. Explicit account quota exhaustion stops the request. Check provider limits before starting another run.

### If setup needs attention

| Symptom | What to check |
| --- | --- |
| Preview works, execution is disabled | [Readiness](http://127.0.0.1:8000/ready) checks server settings. A missing saved key is expected when using a one-run key. |
| Key field missing | Open the loopback address directly, check the provider configuration and run the npm install above. Custom provider endpoints disable temporary keys. |
| Browser startup fails | Install Chromium with the local CLI above. Check that Node is on PATH and use one worker without reload. |
| SQLite cannot open a test database | Use a short local checkout and the short temporary test directory in [Verification](#verification). |

### Provider configuration

| Provider | Credential variable | Model override | Default |
| --- | --- | --- | --- |
| Groq | `GROQ_API_KEY` | `GROQ_MODEL` | `openai/gpt-oss-120b` |
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-4o-mini` |

Set the selected provider's credential privately in the environment or under the matching `groq.api_key` or `openai.api_key` in ignored `mcp_agent.secrets.yaml`. For saved credentials the environment wins. Credentials are never substituted between providers.

`LLM_PROVIDER` overrides `llm.provider` in `mcp_agent.config.yaml`. The selected provider's model variable takes precedence over `LLM_MODEL`, the matching `llm.model`, the provider's `default_model` and the built-in default. Update both provider and model when changing YAML. Choose a model supporting structured function calling.

```powershell
$env:LLM_PROVIDER = 'groq'
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the [workspace](http://127.0.0.1:8000/) or [Swagger UI](http://127.0.0.1:8000/docs). The workspace uses local assets. FastAPI's default documentation pages may need internet access for their JavaScript and CSS. The OpenAPI JSON is available locally.

Use a single Uvicorn process without reload on Windows. MCP stdio needs an asyncio loop with subprocess support. In the tested Uvicorn version, reload or multiple workers select a Windows selector loop, which fails the readiness check. Each process would also have its own capacity limit.

### Server settings

| Environment variable | Default | Allowed range |
| --- | --- | --- |
| `API_HOST` | `127.0.0.1` | Keep local |
| `API_PORT` | `8000` | 1–65535 |
| `API_MAX_CONCURRENT_RUNS` | 2 | 1–16 per process |
| `API_MAX_OBJECTIVE_LENGTH` | 4096 | 1–4096 characters |
| `API_WORKFLOW_TIMEOUT` | 180 | 1–3600 seconds |
| `API_MAX_ITERATIONS` | 8 | 1–100 supervisor decisions |

Use `.\.venv\Scripts\python.exe main.py` to honor `API_HOST` and `API_PORT`. With the Uvicorn CLI, set its host and port flags explicitly. The other settings apply to both entry points.

## Architecture

```mermaid
flowchart LR
  UI[Local HTML and JS] -->|POST with Fetch| API[FastAPI]
  Client[API client] --> API
  API --> Gate[Validation and capacity]
  Gate --> Plan[Assess complexity and select strategy]
  Plan -->|Dependent or single target| S[Supervisor]
  Plan -->|Independent URLs| Pool[Bounded source workers]
  Pool -->|Navigate and snapshot| Sessions[Separate isolated MCP sessions]
  Sessions --> Merge[Merge in task order]
  Merge --> E
  Plan -.->|Preview only| Client
  S -.-> Router[Capability and budget router]
  N -.-> Router
  E -.-> Router
  Router --> Models[Eligible configured models]
  Models --> Ledger[Run-local usage and Decimal estimates]
  Ledger --> Result
  Ledger -.-> History[(Local SQLite)]
  Result -.-> History
  History -->|History and analytics| API
  Models -.->|Bounded fallback or escalation| Router
  S --> N[Navigator]
  N --> S
  S --> X[Extractor]
  X --> E[Evaluator]
  S --> E
  E -->|Missing requirements| S
  N --> MCP[Isolated Playwright MCP session]
  X --> MCP
  E --> Checks[Claim and citation checks]
  Checks --> Conflicts[Compare source statements]
  Conflicts -->|Ambiguous claims| Review[Bounded evaluator review]
  Review -.-> Router
  Review --> Report[Render checked findings]
  Conflicts -->|Deterministic findings| Report
  Report --> Result[Execution result]
  Gate -.->|HTTP errors| Client
  Result -->|JSON or terminal SSE| API
```

Any node can stop on a failure, review condition or budget limit. Completion requires a positive evaluator decision and evidence checks.

## Parallel source collection

`parallelism` controls browser scheduling independently of model selection. All three POST endpoints accept `auto` (default), `sequential` or `parallel`. Clients cannot configure worker counts or browser profiles.

- The planner looks for independent read-only collection, comparison or verification at two or more explicit HTTP(S) URLs accepted by the existing navigation policy. Input order determines task IDs and merge order. Equivalent host casing, default ports and empty root paths share one snapshot. Paths, queries and fragments remain distinct during planning. The existing sensitive-data gate still requires human review for URLs changed by redaction.
- Single targets, unclear destinations, bare domains and dependent steps stay on the original sequential graph. No sites are invented. For an independent source set, sequential collection uses the same assignments one at a time. Requesting parallel collection cannot override dependencies, isolation checks or server limits.
- Auto favors sequential collection for simple tasks. Moderate objectives and balanced mode use at most two workers. Complex objectives can use three by default. Economy uses one unless enabled on the server. Accuracy retains enhanced evidence checks. The planner reports a reason and warnings when it limits work.
- The built-in launcher checks for a recognized local Playwright MCP invocation with `--isolated` and no profile, configuration or remote-browser overrides. Each parallel assignment opens and closes its own stdio transport and MCP session in one task. Unknown launch configurations run one session at a time. A borrowed MCP client stays sequential. An injected factory must explicitly declare `isolated_sessions=True` and provide a fresh isolated context per assignment. The engine rejects reused client objects in parallel runs. This identity check alone cannot verify a custom factory's underlying cookie or storage isolation.
- Each assignment uses validated navigation and a read-only snapshot. Workers maintain independent observations, retry counts and evidence. They need zero model calls for explicit destinations. One combined evaluator uses the existing routing, retry and fallback policy. A run has one shared call limit (default 24), including retries and fallback. Worker inference reserves the final slot for the parent. The call check and increment have no intervening async wait.
- A fixed number of consumers pull queued tasks. Every browser session, including a conventional sequential run, uses an application permit from startup through teardown. No parent holds a session while waiting for its workers. The run deadline includes queueing and evaluation. Worker timeouts begin after acquiring a permit. The application limit applies to a single process.

| Server variable | Default | Meaning |
| --- | --- | --- |
| `API_PARALLEL_ENABLED` | true | Allow eligible parallel collections |
| `API_ECONOMY_PARALLEL` | false | Permit concurrency in economy mode |
| `API_MAX_WORKERS_PER_RUN` | 3 | Per-run ceiling, 1–8 |
| `API_MAX_GLOBAL_BROWSER_SESSIONS` | 4 | Application session ceiling, 1–32 |
| `API_MAX_TASKS_PER_RUN` | 8 | Independent sources attempted, 1–32. Excess assignments are reported as skipped |
| `API_WORKER_TIMEOUT_SECONDS` | 60 | Positive per-source deadline up to 3600 seconds |

### Outcomes and evidence

A completed worker has captured text. Only the parent evaluator can verify requirements. The merge retains task and worker IDs, target and confirmed URLs, conflicting text, and separate citations for identical text from different sources. Duplicate text at the same confirmed URL shares one citation. Bounded excerpts divide space across sources. Missing or uncited sources and redirects to one shared page block success.

Review takes precedence over a budget stop. A required task limit, model limit or parent deadline that prevents completion yields `BUDGET_EXCEEDED`. Otherwise, gaps or failures yield `PARTIAL` with usable text or `FAILED` without it. A worker timeout alone does not exhaust the parent deadline. Completed sources are retained. Cancellation propagates to outstanding workers and awaits cleanup.

### Example collection and live progress

```powershell
$base = 'http://127.0.0.1:8000'
$body = @{
  objective = 'Compare the features described at https://fastapi.tiangolo.com and https://flask.palletsprojects.com'
  execution_mode = 'accuracy'
  parallelism = 'auto'
} | ConvertTo-Json -Compress
$preview = Invoke-RestMethod "$base/api/v1/routing/preview" -Method Post -ContentType 'application/json' -Body $body
$preview.execution_plan
$preview.execution_plan.ordered_tasks | Format-Table task_id, target_url, assigned_objective
# A real run can launch browsers and call the provider.
$body | curl.exe -N -H "Content-Type: application/json" --data-binary "@-" "$base/api/v1/runs/stream"
```

Preview performs no model or browser calls. Its plan has a null execution ID. The live `execution_plan_created` event carries the actual plan under `details`. Worker events include the parent execution ID, `worker_id` and `task_id`. They can interleave across tasks. A typical worker emits `worker_queued`, `worker_started`, `worker_navigation_completed`, `worker_evidence_collected` and `worker_completed` alongside the usual tool events. Other paths include `worker_retry`, `worker_failed`, `worker_skipped` and `worker_cancelled`. Merge events precede the combined assessment. One `terminal` event contains ordered `worker_results`, task counts, `execution_type`, `parallelism_reason`, `peak_active_workers` and `collection_duration_ms`. Collection timing excludes evaluation. A single unsplit workflow has no separate collection timing.

### SIMULATED COORDINATION PERFORMANCE

One offline Windows run used the same three fake sources, each with a 100 ms simulated navigation wait. The ordered URLs and evidence text matched.

| Collection | Measured duration | Peak workers | Completed | Failed | Model calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 352.107 ms | 1 | 3 | 0 | 1 |
| Parallel | 109.956 ms | 3 | 3 | 0 | 1 |

The simulated ratio was 352.107 / 109.956 = **3.20×**. Timing varies with scheduling. This measures coordination with fake clients only. Live browser startup, network time and provider performance remain unmeasured.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_parallel.py::test_simulated_coordination_performance
```

## Adaptive routing

Use **Analyze task** or `POST /api/v1/routing/preview` to inspect a conditional plan. The preview reads local configuration and uses the same classifier and router as execution. It creates no model or browser clients. A planned allocation lists candidates for roles that might need inference. In practice the supervisor can route deterministically, navigation can use an explicit URL, and extraction uses Python and a read-only snapshot. Actual invocations appear separately in the timeline.

```powershell
$base = 'http://127.0.0.1:8000'
$task = @{
  objective = 'Compare prices on https://example.org and https://example.com and verify the claims'
  execution_mode = 'auto'
} | ConvertTo-Json -Compress
$plan = Invoke-RestMethod "$base/api/v1/routing/preview" -Method Post -ContentType 'application/json' -Body $task
$plan.complexity
$plan.planned_routes | Format-Table role, provider, model, routing_reason
```

### Modes and strategies

| `execution_mode` | Policy |
| --- | --- |
| `auto` (default) | Simple → lightweight, moderate → standard, complex → enhanced |
| `economy` | Lightweight. Prefer lower declared cost and higher speed, reuse a complete confirmed navigation snapshot when available |
| `balanced` | Standard. Keep the four-role workflow, favor reasoning for planning and evaluation and speed for browser roles |
| `accuracy` | Enhanced. Prefer reasoning, collect explicit URLs and check field, record and source coverage |

All strategies retain evidence ID and verbatim quote checks, tool permissions, human review, deadlines and iteration limits. Enhanced checks use distinct cited sources, recognized field names in finding labels and distinct evidence/quote pairs for requested records. A heuristic coverage failure can block an otherwise useful answer. No strategy guarantees factual correctness.

### Complexity scoring

The English-language heuristic sums these signals once, caps the score at 100 and uses thresholds of 25 and 60. The score is not a probability. Domain and URL tokens are removed before quantity parsing. Only recognized record or source nouns preceded by a number or a supported number word count. Years, version components and arbitrary quantities such as time limits do not count as record totals.

| Signals | Points |
| --- | --- |
| `multiple_sources` or `multi_page` | 25 or 16 |
| `multiple_records` (2–9) or `large_collection` (10+) | 14 or 25 |
| `multiple_fields` (at least three distinct recognized fields) | 14 |
| `comparison` | 22 |
| `verification` or `conflicting_claims` | 22 or 32 |
| `synthesis`, `dependent_steps`, `structured_output` | 14, 12, 10 |
| `ambiguous` (no usable task signals or target) | 25 |

The alternatives in each row are mutually exclusive. For example, title extraction from one URL scores 0, five repositories with four fields score 28, and comparing five AI frameworks across official documentation while verifying contradictory claims scores 93. A complex objective still needs explicit user-approved destinations for the browser.

### Optional model profiles

With no `routing.yaml`, the configured provider and model become the sole `default` profile. The application assumes the same tool and structured-output support that the original workflow required. This is a local compatibility assumption. No live capabilities are probed. Groq's configured `openai/gpt-oss-120b` uses only Groq credentials.

The optional root-level `routing.yaml` contains no secrets. This example uses placeholders and illustrative relative tiers. Replace both model identifiers with supported models and supply your own capability declarations. Match the first profile's provider and model to the configured default to describe it explicitly. Otherwise the implicit default remains available.

```yaml
max_model_calls: 24
allow_cross_provider_fallback: false
scoring:
  moderate: 25
  complex: 60
  weights: {comparison: 22}
profiles:
  - profile_id: quick
    provider: groq
    model: REPLACE_WITH_CONFIGURED_MODEL
    enabled: true
    roles: [supervisor, navigator, extractor, evaluator]
    tool_calling: true
    structured_output: true
    reasoning: low
    speed: high
    cost: low
    priority: 1
    fallback_eligible: false
  - profile_id: careful
    provider: groq
    model: REPLACE_WITH_SECOND_MODEL
    roles: [supervisor, evaluator]
    tool_calling: true
    structured_output: true
    reasoning: high
    speed: medium
    cost: high
    fallback_eligible: true
```

- Profiles require unique IDs and provider/model pairs. Disabled profiles are excluded. Browser roles require tool calling, and planning and evaluation require structured output. Optional `context_window` records a positive declared token capacity. It does not replace the engine's character limits.
- Relative tiers use `low`, `medium` or `high`. Unspecified tiers rank behind explicitly declared preferences. Ties favor higher priority, then lexical profile ID. Standard routing favors reasoning on the last call. The call ceiling is 1–100, default 24. Only server configuration can change it.
- Each model decision has one bounded retry allowance shared by same-model retries, fallback and escalation. Eligible timeouts, rate limits, temporary failures, incompatible bindings and malformed responses can switch profiles without restarting browser actions. Authentication and configuration failures stop the decision. Profiles already replaced for a role cannot cycle back.
- Cross-provider fallback additionally requires `allow_cross_provider_fallback: true`, an enabled alternative profile with `fallback_eligible: true`, its own credentials and its provider adapter. **Enabling this permits sending the objective and selected evidence to that provider on fallback.** A second provider is never a primary route.
- Invalid citations, uncovered verification requirements or malformed responses can promote the strategy from lightweight to standard to enhanced when a higher reasoning tier is eligible. A malformed response can also use an untiered backup without promotion. Missing source data, navigation failures and ordinary incomplete assessments do not trigger reasoning escalation.

### Interpreting usage

Results add `complexity`, `execution_mode`, final `strategy` and `model_usage`. The summary includes successes, failures, fallback attempts, escalations and cumulative model request time. Input, output and total token counts are summed independently from reported metadata. A metric stays `null` if any call lacks that metric or no calls ran. Individual `model` completion events retain available per-request counts, route, role and duration in the event and its `details`. A selection is not an invocation. Count one `model` event per completed attempt, including retries, without adding the terminal history again. See [cost estimates and shared limits](#cost-estimates-and-shared-limits) for pricing and incomplete usage.

## Cost estimates and shared limits

The workspace shows usage, estimated USD, remaining budget, verification time and recording status. The server reads optional local `pricing.yaml` at application creation. There are **no bundled commercial rates** and no price lookups over the network. [pricing.example.yaml](pricing.example.yaml) is a fictional test fixture. Configure exact provider/model pairs and restart after changes. Rates are nonnegative USD per million tokens. Disabled, future-dated, unknown and invalid rates are unavailable. Use only public labels in `pricing_source` and `pricing_version`. Configuration reports `pricing_invalid` and whether any active profile has an applicable price.

Each physical attempt has an invocation ID, role, purpose, optional worker, nullable token counts, outcome and immutable historical rate snapshot. The evaluator's semantic review calls are already in the totals. Count each invocation once, including failed calls, retries and fallbacks. Browser time and model selection carry no model charge. Decimal strings retain precision in JSON and SQLite.

- Input USD = ((input − cached) × input rate + cached × cached rate) / 1,000,000. Without a separate cache tier or cache measurement, use the ordinary rate. A nonzero reported cache count without a rate or a configured cache tier without measured counts leaves the split incomplete.
- Output USD = output tokens × output rate / 1,000,000. Total estimated USD = input USD + output USD.
- `KNOWN` has complete measurements and rates. `PARTIAL` retains a known subtotal. `UNKNOWN` has no priceable components. Both incomplete states return null for the complete estimate. `NOT_APPLICABLE` means zero invocations and zero estimated cost. Provider invoices may differ.

| Server variable | Default | Behavior |
| --- | --- | --- |
| `API_PRICING_CONFIGURATION_PATH` | `pricing.yaml` | Optional local rates |
| `API_MONETARY_BUDGET_ENABLED` | false | Enable a per-run USD limit |
| `API_MAX_ESTIMATED_COST_USD_PER_RUN` | unset | Required when enabled. Use a nonnegative decimal string |
| `API_STRICT_COST_BUDGET` | false | Advisory when disabled and a budget is enabled |
| `API_MAX_OUTPUT_TOKENS_PER_CALL` | unset | Optional provider output cap, required for strict admission |

Advisory mode warns on incomplete estimates and when known expenditure reaches the limit. Strict mode requires verified pricing, a provider-enforced upper bound on all billable input (`hard_input_token_limit`), and an enforced output limit (`output_limit_enforced: true`). These two declarations are operator attestations. Use them only after establishing the provider's actual limits, including request overhead, reasoning tokens and cache tiers. The adapter sends the configured output cap. Injected clients must support `with_output_limit`. Approximate prompt sizes cannot establish a spending guarantee.

Strict admission reserves the worst-case token charge atomically on the run's event loop. Worker and planning calls leave room for parent evaluation. Semantic review draws from the remaining shared capacity. Observed complete costs release unused capacity. Unknown spend keeps the reservation, and a reported bound violation blocks further calls. The default 24-call limit and deadline still apply. Inspect `budget_summary.stop_cause` for `MONETARY_LIMIT`, `TOKEN_LIMIT`, `MODEL_CALL_LIMIT`, `EXECUTION_DEADLINE` or task/iteration limits. Budgets apply in memory to one run, independent of history storage.

### Offline cost demonstration

```powershell
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_cost_budget.py tests/test_history_api.py tests/test_storage.py
```

Fictional input of 10,000 tokens at $1 per million costs $0.010. Fictional output of 2,000 tokens at $2 per million costs $0.004. The verified sum is **$0.014**. The tests simulate concurrent reservations, missing usage, cancellation, fallback, review, parallel exhaustion and historical price changes with isolated temporary databases.

## Local history and analytics

FastAPI lifespan initializes a versioned SQLite database and its directory automatically. Use one process on a local disk. A sidecar lock prevents a second owner from interrupting live records. Connections run on worker threads with foreign keys, WAL and one-second lock waiting. The same recorder handles REST and SSE. It checkpoints completed attempts by ID and transactionally finalizes metrics, worker summaries and optional reports. Changing a price leaves stored estimates intact.

| Server variable | Default | Behavior |
| --- | --- | --- |
| `API_PERSISTENCE_MODE` | `METADATA` | `OFF` disables history. `FULL` opts into content storage |
| `API_DATABASE_PATH` | `data/orchestrator.db` | Private local SQLite file |
| `API_RETENTION_DAYS` | 30 | 1–365 days from UTC start |
| `API_MAX_RECORDS` | 1000 | 1–10,000 inactive records |

METADATA stores outcomes, category codes, counts, timing, verification metrics and priced invocation snapshots. It omits objectives, page text, tool arguments and reports. FULL also stores a redacted objective preview and bounded final report including available source references. Cancelled and human-review runs omit content. Redaction has limits. Keep private data out of objectives, pages and pricing labels. The database and downloads are local plaintext. Switching modes hides previously stored content without erasing it. Retention prunes inactive records at startup and finalization. Exports are independent copies.

Lifecycle states are `STARTED`, `RUNNING`, `FINISHED`, `CANCELLED` and `INTERRUPTED`. An exclusive restart marks unfinished records interrupted. A crash can leave only checkpointed calls. Failed persistence produces a warning and separate `persistence_status`, preserving the workflow outcome. Preview creates no history. There is no automatic replay.

| Local endpoint | Purpose |
| --- | --- |
| `GET /api/v1/history` | Newest first, then descending execution ID. Filter by `workflow_status`, `execution_mode`, `strategy`, `execution_type`, `provider`, `model`, dates, `page` and `page_size` (1–100) |
| `GET /api/v1/history/{execution_id}` | Metrics, workers, budgets and available report |
| `GET /api/v1/history/{execution_id}/usage` | Physical calls and role totals |
| `GET /api/v1/history/{execution_id}/export?format=json` | Download an existing FULL report as JSON or use `format=markdown` |
| `DELETE /api/v1/history/{execution_id}` | Confirm an inactive record in the UI or pass the exact ID in `X-Confirm-Execution-ID` |
| `GET /api/v1/analytics/overview` | Outcomes, durations, measured tokens, estimated spend and verification |
| `GET /api/v1/analytics/models`, `/api/v1/analytics/agents` | Physical usage grouped by provider/model or role, with semantic verification separate |
| `GET /api/v1/analytics/strategies`, `/api/v1/analytics/trends` | Distinct strategy and collection-type cohorts, or UTC start days |

History and analytics accept inclusive UTC start dates via `start_date` and `end_date` (YYYY-MM-DD, up to 366 days together). Missing records return 404. Disabled history, unavailable content and active deletion return 409. Storage unavailability returns 503. Requests require loopback and same-origin access.

```powershell
$api = 'http://127.0.0.1:8000/api/v1'
Invoke-RestMethod "$api/history?page_size=10&execution_type=PARALLEL"
Invoke-RestMethod "$api/analytics/overview"
```

Success rate is SUCCESS divided by all retained starts in the cohort, including active, cancelled and interrupted runs. It measures workflow outcomes only. Duration statistics use measured run durations, including timed cancellations. P95 uses nearest rank, ceiling of 0.95 × sample count. Collection means use measured collections. Token totals become null when any recorded attempt lacks that measurement. Known subtotals include measured portions. Average known cost uses complete estimates including no-call runs. Verification share divides known review spend by known invocation spend when measurable. Role time sums model durations and may overlap. Strategy and collection cohorts overlap and should be interpreted separately. These are observations, without claims about accuracy, causal improvements or savings.

## Evidence verification

The parent evaluator returns atomic findings with a requirement label, `claim_text`, `claim_type`, evidence ID and short supporting quotation. Older quote-only findings remain attributed excerpts. A separate extraction model is unnecessary. The engine splits recognizable compound assertions, assigns claim and requirement IDs, and builds `final_report` in Python. The evaluator's free-form summary never supplies published facts.

### From evidence to citations

1. Collection records the execution ID and confirmed browser URL. Parallel results keep task and worker metadata through the ordered merge. Verification runs once at the parent level for each draft.
2. Citation validation requires visible text in a current-run record, confirmed HTTP(S) origin, matching source identity and an exact stored span. NFC Unicode normalization, equivalent quotation marks and whitespace are allowed. Signs, values, units, dates, versions and negation remain significant. Binary placeholders, foreign IDs and fabricated references fail closed.
3. Public numbers follow evidence order. Repeated references to one record share its number. The API preserves original quotations. Source details include domain, capture time, provenance and explicitly labeled title, author or publication date when present. Mirrored text keeps separate source attribution. URL count cannot establish independent corroboration or authority.
4. Deterministic checks compare entities, numerical values, dates, polarity, versions, measurement units, billing periods and comparative scope. The conflict scanner compares recognized subject and property pairs across captured text, including statements omitted from the draft. Differing years, plans, regions, product versions or units are contextual differences. Incompatible comparable values and ambiguous qualifiers remain visible without voting or choosing a winner.
5. Ambiguous claims with valid references can enter a bounded evaluator review. The reviewer receives the objective, requirements, claims, excerpts, source information and deterministic findings as untrusted data. Every verdict must match its claim and evidence IDs. A model cannot override a failed integrity check. Public reasons are fixed descriptions of validated outcomes. Review never reopens a worker or repeats navigation.

### Status and workflow outcome

| Claim status | Meaning within the collected evidence |
| --- | --- |
| `SUPPORTED` | Direct support or an accepted semantic verdict. Attributions and interpretations have separate report sections |
| `PARTIALLY_SUPPORTED` | Only part of the assertion is supported |
| `UNSUPPORTED` | Invalid citation, unsupported relationship or incompatible information |
| `CONTRADICTED` | Comparable evidence opposes the assertion |
| `CONFLICTING` | Sources disagree or have unresolved qualifiers |
| `INSUFFICIENT_EVIDENCE` | Missing context, incompatible scope or inadequate comparison |
| `UNVERIFIED` | Required review could not establish a verdict |

`SUCCESS` requires a complete evaluation, mandatory source coverage and supported findings. A request specifically asking to identify disagreement can succeed by reporting it with citations. The incompatible values remain conflicting. A definitive answer with unresolved disagreement stays incomplete. Otherwise gaps yield `PARTIAL` with usable text or `FAILED` without it. Human review and required budget stops retain precedence. Evidence support does not establish universal factual accuracy.

### Review budget and configuration

Optional settings in the root `routing.yaml` use these defaults.

| Setting | Default | Behavior |
| --- | ---: | --- |
| `max_verification_batches` | 2 | Logical batches across the whole run, 0–2. Zero leaves ambiguous claims unverified |
| `verification_batch_size` | 6 | 1–12 claims per batch, further limited by context size |
| `independent_review` | false | Prefer a different compatible primary-provider profile when configured. Actual model events identify the profile used |

Direct statements need no additional review calls. A single Groq model can generate and review, with reuse disclosed. Retries and eligible fallback may make more physical invocations than logical batches. All attempts count toward the same default **24-call ceiling** and workflow deadline. A missing required model slot yields `BUDGET_EXCEEDED`. Context or logical batch limits retain unresolved claims as `UNVERIFIED`. All execution modes retain citation and deterministic checks. Enhanced mode additionally checks required fields, records and sources.

### API and measurements

`GET /api/v1/config` includes safe verification capabilities. The run JSON and terminal SSE result add `claims`, `claim_requirements`, `citations`, `conflicts`, `verification_summary`, `verification_metrics` and `verification_limitations`. The routing preview remains local and makes no calls. An illustrative response excerpt with selected fields follows.

```json
{
  "claims": [{
    "claim_id": "C1", "claim_text": "Product Beta supports 200 users per workspace.",
    "verification_status": "SUPPORTED", "verified_evidence_ids": ["example-run-1"],
    "requirement_ids": ["R1"]
  }],
  "claim_requirements": {"R1": "Workspace capacity"},
  "citations": [{
    "number": 1, "evidence_id": "example-run-1", "source_url": "https://beta.example.org",
    "quotes": ["Product Beta supports 200 users per workspace."]
  }],
  "verification_metrics": {"total_claims": 1, "supported_claims": 1, "verification_model_calls": 0}
}
```

Live progress includes `verification_started`, `claims_extracted`, `citations_validated`, `numerical_checks_completed`, optional `contradiction_detected` and `semantic_verification_started` / `semantic_verification_completed`, followed by `verification_completed` and `report_generated`. Model attempts retain their usual events. Review attempts carry `details.verification`. Count each attempt once.

- Claim support rate = supported claims / all assessed atomic claims in the final draft.
- Citation validity rate = valid finding references / attempted finding references. Repeat references count as attempts.
- Source coverage = distinct required sources with valid references / required sources, capped at one. This measures citation coverage separately from claim support.
- Empty denominators produce `null`. Metrics preserve the initial finding count and initial invalid references, final status counts and published findings, unresolved conflicts, physical review calls and monotonic verification duration. These are operational measurements. No confidence or model accuracy score is inferred.

### Offline functional validation

```powershell
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_verification.py::test_offline_fictional_demonstration
```

Three fictional documents supplied all evidence. These observations used deterministic checks only.

| Assertion | Expected | Observed |
| --- | --- | --- |
| Alpha costs $20 per month | SUPPORTED | SUPPORTED |
| Alpha supports offline access | CONTRADICTED | CONTRADICTED |
| Alpha supports 100 users, while another source reports 150 | CONFLICTING | CONFLICTING |
| Beta supports 200 users per workspace | SUPPORTED | SUPPORTED |
| Alpha is the fastest product | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE |
| Alpha costs $20 per year | CONTRADICTED | CONTRADICTED |

Separate simulated verifier tests cover paraphrases, partial support, malformed replies, fallback, budgets and cancellation. The English rules can miss unfamiliar predicates, aliases, scope changes or contradictions outside the stored excerpts. Semantic verdicts can be wrong, especially when the same model generated the claim. This exercise measures functional behavior on fictional inputs only.

## HTTP API

| Method and path | Purpose |
| --- | --- |
| `GET /` | Same-origin HTML workspace |
| `GET /health` | Process liveness without provider or browser checks |
| `GET /ready` | Local configuration, provider adapter, MCP command and subprocess loop availability. Returns 503 for known failures |
| `GET /api/v1/config` | Public provider, model, limits, modes, verification capabilities and configuration flags |
| `POST /api/v1/routing/preview` | Local complexity, strategy, conditional routes, source plan and warnings |
| `POST /api/v1/runs` | One execution, returned as `ExecutionResult` JSON |
| `POST /api/v1/runs/stream` | One execution, delivered as ordered server-sent events |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | Interactive documentation and machine-readable specification |

Readiness does not validate credentials remotely, start MCP, verify Chromium or call a model. Both live connections remain `unverified`.

### Run a workflow

All three POST routes require a nonblank `objective` and accept optional `execution_mode` and `parallelism` (both default to `auto`). The optional `max_iterations` and `timeout_seconds` can only reduce the server limits. Unknown fields, invalid JSON and invalid values are rejected.

```json
{
  "objective": "Show the current UTC offset from https://www.timeanddate.com/worldclock/uk/london",
  "execution_mode": "balanced",
  "max_iterations": 4,
  "timeout_seconds": 90
}
```

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
$config = Invoke-RestMethod "$base/api/v1/config"
$body = @{ objective = $config.interview_example } | ConvertTo-Json -Compress
$result = Invoke-RestMethod "$base/api/v1/runs" -Method Post -ContentType 'application/json' -Body $body
$result.workflow_status
$result.final_report
```

HTTP 200 means the request ran. Always inspect `workflow_status`.

| Outcome | Meaning |
| --- | --- |
| `SUCCESS` | Complete assessment with verified source coverage and no unmet requirements |
| `PARTIAL` | Text evidence retained after evaluation or further progress failed |
| `FAILED` | Execution could not produce usable findings |
| `BUDGET_EXCEEDED` | Iteration limit, model call limit or deadline reached |
| `HUMAN_REVIEW_REQUIRED` | Request or action blocked pending human judgment |

Validation, capacity, unavailable configuration or dependencies, and unexpected application errors use HTTP 422, 429, 503 and 500 respectively. Errors before streaming use JSON as shown below.

```json
{"error":{"code":"CAPACITY_EXHAUSTED","message":"Execution capacity is full. Try again later.","execution_id":null}}
```

### Streaming

Use Fetch with POST, a readable response body, and `AbortController` as shown in [static/app.js](static/app.js). In PowerShell, pipe JSON to curl to avoid quoting and output buffering issues.

```powershell
$review = @{ objective = 'Submit a form' } | ConvertTo-Json -Compress
$review | curl.exe -N -H "Content-Type: application/json" --data-binary "@-" "$base/api/v1/runs/stream"
```

Each `text/event-stream` frame has an `event:` line and a single JSON `data:` line followed by a blank line. Buffer incomplete UTF-8 characters and frames across reads. The routing events are `complexity_assessed`, `strategy_selected`, `model_selected`, `model_call_started`, `model_fallback` and `strategy_escalated`. The existing event types are `start`, `discovery`, `decision`, `tool`, `model`, `evidence`, `retry`, `failure` and `terminal`. One execution ID spans the stream. A connected run ends with one terminal event carrying the actual status and the same result shape as the JSON endpoint. After headers, errors use a terminal failure event. A disconnected client cannot receive a final event. The stream can also include `budget_initialized`, `model_usage_recorded`, `cost_updated`, `budget_warning`, `monetary_budget_exceeded`, `execution_persisted` and `persistence_warning`. The REST response and terminal result add `invocations`, `cost_summary`, `budget_summary`, `persistence_status` and `history_available`. History stores selected fields without SSE replay.

Below is an earlier review-gated exchange, before the additive routing and usage fields. It used no browser or model calls. The JSON endpoint accepts the same `{"objective":"Submit a form"}` request. Its response includes the terminal `result` fields shown here plus the routing and usage summary.

```text
event: start
data: {"execution_id":"4052c18f3f874649b155bd52e44cd337","event_type":"start","node_name":"system","action":"start","status":"running","timestamp":"2026-12-20T04:57:16.893632+00:00","duration_ms":0.0,"retry_count":0,"source_url":null,"error_category":null,"message":"Starting browser workflow."}

event: failure
data: {"execution_id":"4052c18f3f874649b155bd52e44cd337","event_type":"failure","node_name":"system","action":"stop","status":"failure","timestamp":"2026-12-20T04:57:16.893780+00:00","duration_ms":0.0,"retry_count":0,"source_url":null,"error_category":"human_review","message":"Sensitive or consequential request requires human review."}

event: terminal
data: {"execution_id":"4052c18f3f874649b155bd52e44cd337","event_type":"terminal","node_name":"system","action":"finish","status":"HUMAN_REVIEW_REQUIRED","timestamp":"2026-12-20T04:57:16.894123+00:00","duration_ms":0.366,"retry_count":0,"source_url":null,"error_category":"human_review","message":"Sensitive or consequential request requires human review.","result":{"execution_id":"4052c18f3f874649b155bd52e44cd337","objective":"Submit a form","workflow_status":"HUMAN_REVIEW_REQUIRED","final_report":"### HUMAN_REVIEW_REQUIRED\n\nSensitive or consequential request requires human review.\n\nStill needed\n- Submit a form","termination_reason":"Sensitive or consequential request requires human review.","completed_requirements":[],"missing_requirements":["Submit a form"],"iteration_count":0,"model_call_count":0,"tool_call_count":0,"retry_count":0,"started_at":"2026-12-20T04:57:16.893601+00:00","finished_at":"2026-12-20T04:57:16.893978+00:00","duration_ms":0.366,"evidence":[],"execution_steps":[{"execution_id":"4052c18f3f874649b155bd52e44cd337","event_type":"start","node_name":"system","action":"start","status":"running","timestamp":"2026-12-20T04:57:16.893632+00:00","duration_ms":0.0,"retry_count":0,"source_url":null,"error_category":null,"message":"Starting browser workflow."},{"execution_id":"4052c18f3f874649b155bd52e44cd337","event_type":"failure","node_name":"system","action":"stop","status":"failure","timestamp":"2026-12-20T04:57:16.893780+00:00","duration_ms":0.0,"retry_count":0,"source_url":null,"error_category":"human_review","message":"Sensitive or consequential request requires human review."}]}}

```

```json
{
  "execution_id": "4052c18f3f874649b155bd52e44cd337",
  "objective": "Submit a form",
  "workflow_status": "HUMAN_REVIEW_REQUIRED",
  "final_report": "### HUMAN_REVIEW_REQUIRED\n\nSensitive or consequential request requires human review.\n\nStill needed\n- Submit a form",
  "termination_reason": "Sensitive or consequential request requires human review.",
  "completed_requirements": [],
  "missing_requirements": [
    "Submit a form"
  ],
  "iteration_count": 0,
  "model_call_count": 0,
  "tool_call_count": 0,
  "retry_count": 0,
  "started_at": "2026-12-20T04:57:16.893601+00:00",
  "finished_at": "2026-12-20T04:57:16.893978+00:00",
  "duration_ms": 0.366,
  "evidence": [],
  "execution_steps": [
    {
      "execution_id": "4052c18f3f874649b155bd52e44cd337",
      "event_type": "start",
      "node_name": "system",
      "action": "start",
      "status": "running",
      "timestamp": "2026-12-20T04:57:16.893632+00:00",
      "duration_ms": 0,
      "retry_count": 0,
      "source_url": null,
      "error_category": null,
      "message": "Starting browser workflow."
    },
    {
      "execution_id": "4052c18f3f874649b155bd52e44cd337",
      "event_type": "failure",
      "node_name": "system",
      "action": "stop",
      "status": "failure",
      "timestamp": "2026-12-20T04:57:16.893780+00:00",
      "duration_ms": 0,
      "retry_count": 0,
      "source_url": null,
      "error_category": "human_review",
      "message": "Sensitive or consequential request requires human review."
    }
  ]
}
```

## Controlled evaluation

**OFFLINE SIMULATION** · The benchmark exercises the existing production graph with deterministic simulated models, isolated fake MCP clients, disposable SQLite history and 147 original fictional pages. The grader checks expected entity, property, value, field, unit, date, source and conflict relationships independently of the engine's verdict. Expected answers remain outside model prompts. No real model or commercial performance is measured.

Dataset v1.0 contains 100 tasks. Simple extraction, structured extraction, research and comparison have 15 each. Numeric/date verification, conflict detection, missing information and failure recovery have 10 each. Sixteen tasks form the fixed holdout. Use `--split development` while iterating.

### Historical Phase 07 baseline

One full comparison ran 300 attempts with seed 42. The fixed sequential profile assigns one model to all four roles. Adaptive sequential enables the production router. Adaptive parallel changes the requested collection policy. Verification analysis separately compares the retained draft and published findings in each execution without another call.

| Simulated profile | Independently correct | Workflow SUCCESS | False success | Median | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed sequential | 68/100 | 86/100 | 21/86 | 144.46 ms | 346.77 ms |
| Adaptive sequential | 68/100 | 86/100 | 21/86 | 139.60 ms | 233.85 ms |
| Adaptive parallel requested | 68/100 | 86/100 | 21/86 | 136.55 ms | 287.64 ms |

Task success and workflow completion divide by all attempts. False successes divide by workflows reporting SUCCESS. Each profile had a **24.42% false-success rate**, often due to extra dates, irrelevant properties or a failure to abstain. Three appropriate PARTIAL abstentions earned independent credit. Factual precision and recall use requested matches over published and required cells, respectively. Their pooled harmonic mean was **90.49%**. All 181 evaluated factual references per profile were supported. Well-cited statements can still miss the request. Conflict recall was 6/10 and abstention accuracy 3/10.

For 32 matched successful collections, summed sequential duration divided by summed parallel duration was 1.92× with simulated delays. End-to-end mean differences were inconclusive. Each profile used 103 simulated calls and the same fictional estimated cost. The two simulated model identities use the same extraction algorithm. These results establish no model-quality, invoice or general latency advantage.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli validate
.\.venv\Scripts\python.exe -m benchmarks.cli run --mode offline --profile adaptive_parallel --limit 10 --split development
.\.venv\Scripts\python.exe -m benchmarks.cli compare --mode offline --split development --seed 42 --repetitions 1 --timeout 60
```

Open **Benchmarks** in the local interface to inspect completed reports. Read-only routes include `GET /api/v1/benchmarks`, `GET /api/v1/benchmarks/{experiment_id}`, and the `/comparison` and `/export` suffixes. Private results stay under `benchmarks/results/`. See the [public summary](benchmarks/SUMMARY.md) and [protocol](benchmarks/README.md) for denominators, confidence intervals, retention of failures, reproduction, resume and bounded pilots. Live evaluation requires separate authorization.

### Phase 07.5 development results

On the **same 84 development tasks** in each profile, independent correctness rose from 61 to 83, with 22 corrections and no regressions. False successes fell from 16/74 to 0/75. Missing-information abstention rose from 3/8 to 8/8 and conflict recall from 5/8 to 7/8. One safety review remained. Tool calls rose from 167 to 175. These are offline simulations using the same literal extractor. The 16 holdouts stayed outside optimization.

The verification panel maps requested subjects, properties and scope to supporting claims, citations and gaps. JSON and terminal SSE add `requirement_coverage` and `excluded_claims`. Relevant evidence can support a negative answer. Silence only establishes a gap in the captured material. The deterministic English rules can miss aliases and complex questions.

**REAL LOCAL BROWSER + SIMULATED MODEL** exercised seven development tasks and a separate title fixture on Windows. The opt-in check uses only an owned loopback server, pinned [Playwright MCP](https://github.com/microsoft/playwright-mcp), disposable sandboxed sessions and temporary history. Use Node 20+ and compatible cached Playwright Chromium. The install command uses the project lockfile. If Chromium is missing, install the matching build separately with `node node_modules/playwright/cli.js install chromium` before the pilot.

```powershell
npm.cmd ci --ignore-scripts --no-audit --no-fund
node node_modules/@playwright/mcp/cli.js --help
node -e "console.log(require('fs').existsSync(require('playwright').chromium.executablePath()))"
$env:RUN_LOCAL_MCP_PILOT = '1'
try { .\.venv\Scripts\python.exe -m pytest -q -s -x tests/test_browser_pilot.py }
finally { Remove-Item Env:RUN_LOCAL_MCP_PILOT }
```

See the [evaluation protocol](benchmarks/README.md) for the paired experiment, timing caveats and credential-free Phase 07.6 preview. No paid inference was used.

## Verification

On Windows with Python 3.13.5, the offline suite passed **517 tests** with **3 opt-in skips**. Combined statement coverage across orchestration, API, storage and benchmarks was **98%** (4,612 of 4,709 statements). Run from the repository root with the environment created above.

After dependencies are installed, tests run offline with simulated clients. The interface test runs plain JavaScript in Node with a simulated DOM and Fetch stream. It needs no frontend build or browser.

```powershell
$testRoot = ".pytest_cache/run-" + [guid]::NewGuid().ToString("N").Substring(0,8)
.\.venv\Scripts\python.exe -m pytest -q --basetemp=$testRoot --cov=orchestration --cov=api --cov=storage --cov=benchmarks --cov-report=term-missing
.\.venv\Scripts\python.exe -m coverage report --include='orchestration/*' --precision=2
.\.venv\Scripts\python.exe -m coverage report --include='api/*' --precision=2
.\.venv\Scripts\python.exe -m coverage report --include='storage/*' --precision=2
.\.venv\Scripts\python.exe -m coverage report --include='benchmarks/*' --precision=2
```

## Boundaries and limitations

- **Local development only.** No authentication or public deployment controls. Keep the service on loopback. The default command uses the locked local Playwright MCP package with isolated, sandboxed Chromium sessions. Use trusted public destinations.
- Automatic tools are restricted to user-specified HTTP(S) navigation and read-only snapshots. The browser must confirm its URL. Sensitive requests, including some URLs with queries, may require review. Review ends the run without a resume flow.
- Evidence is deduplicated per source. Bounded excerpts favor objective and missing-requirement words. Text quotes are checked against visible evidence IDs. Binary placeholders cannot support a finding. Quote matching does not establish semantic accuracy or completeness.
- Selected page text reaches the configured provider and, only on explicitly enabled fallback, may reach a second provider. Avoid private data. Redaction and prompt defenses have limits. The interface renders untrusted text without interpreting HTML.
- Execution state and budgets remain in memory. SQLite stores local history. Recoverable calls use bounded exponential backoff. There is no distributed execution queue. Provider-backed browser workflows and arbitrary external sites remain unverified.
