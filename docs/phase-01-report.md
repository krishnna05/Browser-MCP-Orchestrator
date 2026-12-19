# Phase 01 · Core stabilization

## Defects and changes

| Original issue | Resolution |
| --- | --- |
| Budget exhaustion and evaluator errors could produce a success report. UI inferred success from report presence. | One terminal result drives status, reason, missing requirements, history and UI. Completion needs an explicit decision, findings with verified quotes, a summary and no gaps. |
| The last four extractions displaced earlier results. Empty data, binary placeholders and duplicate text could enter evaluation. | In-memory, source-aware evidence records with bounded keyword selection. Only visible text can support a finding. |
| Requested URLs became browser state. Substring matching exposed unrelated tools and schema validation was missing. | Require observed URLs, map exact permitted actions to advertised names, validate arguments, and block interactive actions for review. |
| No workflow deadline, incomplete timing and raw exceptions in output. | Centralized timeouts, retry limits, loop detection, monotonic durations, UTC events, call counters and sanitized failures. |
| Groq could use OpenAI credentials. The core imported Streamlit and mutated the environment. Sessions outlived runs. | Independent settings, UI-only Streamlit secrets, injected dependencies and scoped HTTP and MCP resources. |

## Architecture and files

The four LangGraph roles remain sequential. The supervisor retains direct routing for explicit domains and the extractor uses snapshots. The engine opens a Playwright stdio session through the MCP SDK using the existing server command. This avoids the extra agent wrapper and its logging configuration. A single execution function powers the event stream and returns a Pydantic result. State contains serializable data. Clients and event delivery stay outside graph state.

```text
.
├── .gitignore, README.md, main.py, requirements.txt          modified
├── mcp_agent.config.yaml, packages.txt                       preserved
├── assets/                                                   preserved demo
├── requirements-dev.txt                                      new
├── orchestration/
│   ├── __init__.py, graph.py, state.py                       modified
│   └── config.py, evidence.py, recovery.py, telemetry.py, tools.py  new
├── tests/                                                    new
│   ├── conftest.py, test_configuration.py, test_evidence.py
│   └── test_recovery.py, test_tools.py, test_ui.py, test_workflow.py
└── docs/phase-01-report.md                                   new
```

## Verification

On Windows with the existing Python 3.13.5 virtual environment, both pytest commands passed **83 tests**. Coverage measured **98%** across `orchestration` (664 of 675 statements covered, 11 missed). The repository had no pre-existing test suite.

Compilation and Python 3.10 grammar parsing passed for all 16 Python files. The core imported without initializing Streamlit. Five headless Streamlit checks exercised all terminal statuses. `git diff --check` passed with Windows line-ending warnings.

## Run from the repository root

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest --cov=orchestration --cov-report=term-missing
git diff --check
```

See the [README](../README.md) for provider and Chromium setup.

## Limits and Phase 02 handoff

- Browser and model behavior was simulated. Live provider support, Chromium availability and the local MCP launch command remain unverified. The existing server configuration uses `@latest` and `--no-sandbox`.
- Text matching verifies provenance. Semantic accuracy, complete extraction and detection of sensitive content or side effects remain fallible. Review ends a run. No persistence or approval workflow exists.
- The asynchronous runner and stream are ready for a FastAPI adapter. Preserve the execution ID and status contract, close streams on disconnect and respect ownership of borrowed clients. Validate live integrations and browser isolation separately. No API endpoints were added.
