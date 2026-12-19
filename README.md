# Browser-MCP Multi-Agent Orchestrator

Phase 01 is an in-memory, read-only browser research workflow. LangGraph coordinates four roles, Playwright MCP supplies browser observations, and Streamlit displays progress and results. Each run uses one configured model from Groq or OpenAI.

![Earlier Streamlit demonstration of a GitHub Trending run](assets/Browser-Multi-Agent-Orchestrator-11-04-2026_04_29_PM.png)

The screenshot shows an earlier version of the dashboard.

## Install and run

Use Python 3.10+ and Node.js with npm and npx. From PowerShell, run the following commands. Skip cloning and virtual environment creation in an existing checkout.

```powershell
git clone https://github.com/krishnna05/Browser-MCP-Orchestrator.git
cd Browser-MCP-Orchestrator
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npx --yes @playwright/mcp@latest --version
npx --yes playwright install chromium
```

The local MCP server command and arguments come from `mcp.servers.playwright` in `mcp_agent.config.yaml`. Check the Chromium installation against the MCP version on your machine. The checked-in launch arguments include `--no-sandbox`. Use an isolated environment and trusted public destinations. The dashboard does not install software at startup.

### Configure a provider

| Provider | Credential variable | Model override | Default model |
| --- | --- | --- | --- |
| Groq | `GROQ_API_KEY` | `GROQ_MODEL` | `openai/gpt-oss-120b` |
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-4o-mini` |

Set the selected provider's credential outside source control. Its environment variable takes precedence over the matching `groq.api_key` or `openai.api_key` in the ignored local secrets YAML file. The UI also accepts the matching environment-style name or provider section in Streamlit secrets as a fallback.

`LLM_PROVIDER` overrides `llm.provider` in YAML. Model selection checks the provider-specific environment variable, then `LLM_MODEL`, then the matching `llm.model`, then the provider's `default_model` and built-in default. When editing YAML, change provider and model together. The selected model must support structured function calling.

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Try “Read quotes.toscrape.com and list the first three quotes with their authors.” Live operation needs network access, a working MCP browser installation and a configured provider.

## Execution lifecycle

1. The engine checks the objective and provider, opens an MCP session and discovers tools. It validates the role, advertised tool name, JSON Schema and local argument restrictions before dispatch.
2. **Supervisor** routes an explicit URL to **Navigator**, then requests a snapshot from **Extractor**. Navigation needs a browser-reported page URL. The requested URL alone proves nothing.
3. **Evaluator** assesses the objective using selected evidence. Each completed requirement needs an evidence ID and a matching quote. An incomplete assessment sends missing requirements back to the supervisor. Subsequent decisions include bounded observations, recent actions, evidence and remaining budget.
4. The session closes and one terminal event carries the result. Events contain operational summaries, timings and error categories. The history excludes the terminal envelope to avoid recursive or duplicate records.

| Outcome | Meaning |
| --- | --- |
| `SUCCESS` | Explicit complete assessment, supported findings, a summary and no missing requirements |
| `PARTIAL` | Text was collected but evaluation or further progress failed |
| `FAILED` | No usable text, invalid configuration or a cancelled run |
| `BUDGET_EXCEEDED` | Iteration limit or deadline stopped the run, with any available findings retained |
| `HUMAN_REVIEW_REQUIRED` | Sensitive or consequential request, interactive action or unapproved destination blocked |

### Evidence and recovery

Snapshots are untrusted data. The engine stores source, method, UTC timestamp, ID, content type and truncation metadata. It deduplicates normalized text per source, scores excerpts using objective and missing-requirement words, and favors earlier evidence on ties. Binary placeholders cannot support findings. Default limits are 50,000 characters per record, 3,500 per excerpt and 12,000 for the evidence context.

`WorkflowConfig` controls these limits, eight supervisor decisions, a 180-second workflow deadline, 60-second model and 40-second tool timeouts. Recoverable failures receive at most two retries per operation with capped exponential backoff. Built-in provider retries are disabled. Repeated actions and stalled runs stop. Configuration errors, policy violations and permanent tool failures do not trigger automatic fallback actions.

### Async integration

Import `run_orchestrator_execution` or `stream_orchestrator_execution` from `orchestration.graph`. Pass `user_objective=` and optionally `model`, `provider_config`, `config`, `compiled_graph`, and either a borrowed `mcp_agent` or an owned asynchronous `client_factory`. The caller closes borrowed clients. Serialize the returned `ExecutionResult` using `model_dump(mode="json")`. Streaming yields dictionaries with `event_type`, including a final `terminal` event with `result`. Use `contextlib.aclosing` when consuming only part of a stream. Cancellation propagates to the caller.

## Offline tests

Install development dependencies once, then run locally. Tests use scripted model answers, simulated MCP sessions and headless Streamlit checks. No credentials, live browser, server or internet connection are needed during testing.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest --cov=orchestration --cov-report=term-missing
```

## Limitations

- Automatic actions are limited to user-specified HTTP(S) destinations and read-only page snapshots. Sensitive URLs, including query-bearing links, may require review. Review stops the run and has no in-app approval or resume flow.
- Quote matching checks provenance. Factual interpretation and completeness still depend on the model. Bounded excerpts can omit relevant content.
- URL checks, redaction and untrusted-data prompts are best effort. Avoid sensitive objectives and pages. Selected page content reaches the configured provider. Redirects and browser isolation require deployment controls.
- No persistent history or backend service is included. Offline tests do not certify live model, browser or MCP compatibility. See the [Phase 01 report](docs/phase-01-report.md).
