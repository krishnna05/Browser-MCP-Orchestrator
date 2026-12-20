# Browser-MCP Multi-Agent Orchestrator

A local FastAPI application for read-only browser research. Give it a public URL and an objective. Follow the four LangGraph roles in real time or request a structured JSON result. Application routes model decisions by role, task complexity, execution mode and remaining budget. A single configured Groq or OpenAI model is sufficient.

```mermaid
flowchart LR
  UI[Local HTML and JS] -->|POST with Fetch| API[FastAPI]
  Client[API client] --> API
  API --> Gate[Validation and capacity]
  Gate --> Plan[Assess complexity and select strategy]
  Plan --> S[Supervisor]
  Plan -.->|Preview only| Client
  S -.-> Router[Capability and budget router]
  N -.-> Router
  E -.-> Router
  Router --> Models[Eligible configured models]
  Models -.->|Bounded fallback or escalation| Router
  S --> N[Navigator]
  N --> S
  S --> X[Extractor]
  X --> E[Evaluator]
  S --> E
  E -->|Missing requirements| S
  N --> MCP[Isolated Playwright MCP session]
  X --> MCP
  E --> Result[Execution result]
  Gate -.->|HTTP errors| Client
  Result -->|JSON or terminal SSE| API
```

Any node can stop on a failure, review condition or budget limit. Only the evaluator can confirm success.

## Local setup on Windows

Use Python 3.10+, Node.js 20+ with npm and npx, and PowerShell. Clone and create the virtual environment only for a fresh checkout.

```powershell
git clone https://github.com/krishnna05/Browser-MCP-Orchestrator.git
cd Browser-MCP-Orchestrator
python -m venv .venv
```

Install dependencies in the existing virtual environment from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

For runtime dependencies alone use `requirements.txt`. Live browsing also needs Playwright MCP and compatible Chromium. Provision these separately from offline tests.

```powershell
npx --yes @playwright/mcp@latest --version
npx --yes playwright install chromium
```

### Provider configuration

| Provider | Credential variable | Model override | Default |
| --- | --- | --- | --- |
| Groq | `GROQ_API_KEY` | `GROQ_MODEL` | `openai/gpt-oss-120b` |
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-4o-mini` |

Set the selected provider's credential privately in the environment or under the matching `groq.api_key` or `openai.api_key` in ignored `mcp_agent.secrets.yaml`. The environment wins. Credentials are never substituted between providers.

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
| `accuracy` | Enhanced. Prefer reasoning, collect explicit URLs sequentially and check field, record and source coverage |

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

Results add `complexity`, `execution_mode`, final `strategy` and `model_usage`. The summary includes successes, failures, fallback attempts, escalations and cumulative model request time. Input, output and total token counts are summed independently from reported metadata. A metric stays `null` if any call lacks that metric or no calls ran. Individual `model` completion events retain available per-request counts, route, role and duration in the event and its `details`. A selection is not an invocation. Count one `model` event per completed attempt, including retries, without adding the terminal history again. No financial costs are computed.

## HTTP API

| Method and path | Purpose |
| --- | --- |
| `GET /` | Same-origin HTML workspace |
| `GET /health` | Process liveness without provider or browser checks |
| `GET /ready` | Local configuration, provider adapter, MCP command and subprocess loop availability. Returns 503 for known failures |
| `GET /api/v1/config` | Public provider, model, limits, modes, profile count and configuration flags |
| `POST /api/v1/routing/preview` | Local complexity, strategy, conditional routes and warnings |
| `POST /api/v1/runs` | One execution, returned as `ExecutionResult` JSON |
| `POST /api/v1/runs/stream` | One execution, delivered as ordered server-sent events |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | Interactive documentation and machine-readable specification |

Readiness does not validate credentials remotely, start MCP, verify Chromium or call a model. Both live connections remain `unverified`.

### Run a workflow

All three POST routes require a nonblank `objective` and accept optional `execution_mode` (default `auto`). The optional `max_iterations` and `timeout_seconds` can only reduce the server limits. Unknown fields, invalid JSON and invalid values are rejected.

```json
{
  "objective": "Extract three quotes and authors from https://quotes.toscrape.com",
  "execution_mode": "balanced",
  "max_iterations": 4,
  "timeout_seconds": 90
}
```

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/ready"
$body = @{ objective = 'Read https://quotes.toscrape.com and list three quotes with authors' } | ConvertTo-Json -Compress
$result = Invoke-RestMethod "$base/api/v1/runs" -Method Post -ContentType 'application/json' -Body $body
$result.workflow_status
$result.final_report
```

HTTP 200 means the request ran. Always inspect `workflow_status`.

| Outcome | Meaning |
| --- | --- |
| `SUCCESS` | Explicit complete assessment with cited findings, a summary and no gaps |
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

Each `text/event-stream` frame has an `event:` line and a single JSON `data:` line followed by a blank line. Buffer incomplete UTF-8 characters and frames across reads. The routing events are `complexity_assessed`, `strategy_selected`, `model_selected`, `model_call_started`, `model_fallback` and `strategy_escalated`. The existing event types are `start`, `discovery`, `decision`, `tool`, `model`, `evidence`, `retry`, `failure` and `terminal`. One execution ID spans the stream. A connected run ends with one terminal event carrying the actual status and the same result shape as the JSON endpoint. After headers, errors use a terminal failure event. A disconnected client cannot receive a final event. There is no replay or history service.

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

## Verification

After dependencies are installed, tests run offline with simulated clients. The interface test runs plain JavaScript in Node with a simulated DOM and Fetch stream. It needs no frontend build or browser.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest --cov=orchestration --cov=api --cov-report=term-missing
.\.venv\Scripts\python.exe -m coverage report --include='orchestration/*' --precision=2
.\.venv\Scripts\python.exe -m coverage report --include='api/*' --precision=2
```

## Boundaries and limitations

- **Local development only.** No authentication or public deployment controls. Keep the service on loopback. The current server command uses `@latest` and `--no-sandbox`. Use an isolated environment with trusted public destinations. The engine adds `--isolated` for separate per-run Playwright profiles.
- Automatic tools are restricted to user-specified HTTP(S) navigation and read-only snapshots. The browser must confirm its URL. Sensitive requests, including some URLs with queries, may require review. Review ends the run without a resume flow.
- Evidence is deduplicated per source. Bounded excerpts favor objective and missing-requirement words. Text quotes are checked against visible evidence IDs. Binary placeholders cannot support a finding. Quote matching does not establish semantic accuracy or completeness.
- Selected page text reaches the configured provider and, only on explicitly enabled fallback, may reach a second provider. Avoid private data. Redaction and prompt defenses have limits. The interface renders untrusted text without interpreting HTML.
- In-memory execution only. Recoverable calls use bounded exponential backoff. There is no storage or distributed execution queue. Live provider and browser interoperability remains unverified.
