# Browser-MCP controlled evaluation

**Protocol, scorer and dataset v1.0.** This is a controlled engineering experiment on fictional pages. Offline results describe the simulator and application together. They cannot establish real model accuracy, provider latency, pricing, savings or behavior on arbitrary sites.

## Reproduce on Windows

Use Python 3.10+ and the existing virtual environment at the repository root. The original offline measurement used Windows Python 3.13.5. Install the project's existing requirements and development requirements in advance. No FastAPI server, provider configuration, website access or browser installation is necessary for offline campaigns. Tests of the interface also use Node. Keep the environment and CPU load comparable for timing work.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli validate
.\.venv\Scripts\python.exe -m benchmarks.cli list --category comparison --profile adaptive_parallel --split development
.\.venv\Scripts\python.exe -m benchmarks.cli run --mode offline --profile adaptive_parallel --limit 10 --split development
.\.venv\Scripts\python.exe -m benchmarks.cli compare --mode offline --split development --seed 42 --repetitions 1 --timeout 60
.\.venv\Scripts\python.exe -m benchmarks.cli run --profile verification_analysis --category numeric --split development
.\.venv\Scripts\python.exe -m benchmarks.cli report --run-id RUN_ID
```

Replace RUN_ID with the printed 32-character hexadecimal ID. The development comparison schedules 252 attempts across 84 tasks. The historical all-task campaign scheduled 300 attempts. Each profile gets one attempt per task. A fourth analysis uses the candidate and published claims from those same attempts. Do not count the analysis as another inference or trial. Use `--dry-run` for a plan, `--output-dir` for an isolated output root and `--task-id`, `--category`, `--difficulty`, `--split` or `--limit` to select inputs. A limit counts distinct tasks before repetitions. The seed controls task and within-task profile ordering. The seed also controls paired resampling. UUIDs, timestamps and timings vary.

## Data and isolation

- [Tasks](datasets/tasks.json) hold objectives, source references, profile eligibility, fault conditions, difficulty and split. The eight categories contain 15 simple, 15 structured, 15 research, 15 comparison, 10 numeric/date, 10 conflict, 10 missing-information and 10 recovery tasks.
- [Pages](fixtures/pages.json) contain 147 original fictional sources. Examples include library inventories, storage policies, regional notices, changelogs and lab reports. Paragraphs, lists, notes and tables render as escaped HTML on the owned fixture server. Offline clients receive a deterministic text projection. All objectives use logical HTTPS aliases under `manual.test`. No DNS lookup is required.
- [Answer labels](datasets/labels.json) define expected entity/property/value cells, approved alternatives, numeric tolerances, attribution, outcome, conflict pairs and abstention requirements. They are public for audit, withheld from adapters, browser pages and model prompts. Avoid reading holdout answers while developing heuristics. The final two IDs in each category form the fixed 16-task holdout. Use the 84 development tasks during iteration. The original Phase 07 offline sweep included the holdout for plumbing validation. Never treat that sweep as an untouched model evaluation. Reserve real-model holdout evaluation for a frozen protocol.
- SHA-256 over canonical sorted-key JSON in tasks/pages/labels order is `a25db8fcd325b8c7b1e11be3894f2b140e4ca8718e81f8f44247b1f7fb30b006`. Duplicate keys, invalid distributions, unknown source IDs, missing fields and inconsistent supported facts fail validation. Change dataset or grading versions explicitly before modifying their definitions. Save the old files for historical comparisons.
- The CLI calls `run_orchestrator_execution` with its graph, configuration, profile registry, session factory and a disposable SQLite recorder. It never opens operational history. The independent scorer sees the execution result and grading labels after the workflow. Only compact measurements, diagnostic categories and fictional source references go into permanent benchmark results.

## Conditions and controls

| Condition | What changes |
| --- | --- |
| `fixed_sequential` | Primary compatible model for all four roles, sequential collection. This is a multi-agent control. |
| `adaptive_sequential` | Runtime router and eligible fallback profiles with sequential collection |
| `adaptive_parallel` | Same adaptive policy with parallel collection requested. Production planning may keep dependent or single targets sequential. |
| `verification_analysis` | Analyze proposed evidence IDs and candidate text from the retained evaluator draft, then published claims and validated references from the same run. Standalone execution uses adaptive sequential routing. |

The four roles, browser permission checks, evidence validation, verification and retry accounting stay active. There is no independent single-agent implementation. Per-run defaults are auto routing, up to 24 physical calls, eight planning iterations, two retries, two semantic batches, three workers and four global browser slots. The comparison uses 60-second deadlines. A smaller remaining campaign limit takes precedence. Collection time is available only where the engine reports it. Calls, failures and semantic reviews use the existing invocation ledger once.

**OFFLINE SIMULATION** uses a fresh fake MCP client per session. Operations yield for a nominal 3 ms, subject to OS scheduling. The simulator can reuse a navigation snapshot. Specified extraction faults require a separate capture. Scenarios exercise timeouts, connection resets, delayed confirmation, empty snapshots and permanent source failures. The engine handles recovery. Backoff is zero in simulations. The simulated model parses literal statements with objective word overlap. It can return distractors or miss fields. Both model identities use this same algorithm and the same fictional prices. Routing advantages cannot be inferred. User-prompt and response whitespace counts proxy tokens. Fictional rates are $1 and $2 per million respectively, with a 2,048 output limit. No commercial prices are implied.

**REAL LOCAL BROWSER + SIMULATED MODEL** (CLI label LOCAL BROWSER INTEGRATION) requires an already installed project-local `node_modules/@playwright/mcp/cli.js`, Node and compatible local Chromium. Run a bounded pilot only when installed.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli run --mode local_browser --profile adaptive_parallel --task-id comparison-01 --limit 1 --max-calls 4 --max-seconds 90 --repetitions 1
```

Each real session uses the existing stdio context, isolated headless browser state and an origin allowlist. A benchmark-only adapter maps exact supplied aliases to its own ephemeral 127.0.0.1 server, checks the confirmed URL, and rejects external destinations and interactive operations. Pages have a restrictive content policy. No automatic installation or profile reuse is attempted. A blocked launch is an integration failure. Check successful navigation, distinct confirmed sources, concurrency and cleanup before interpreting results. Simulated inference still applies in this mode.

**LIVE MODEL EVALUATION** uses the same local pages and isolated sessions, with the configured provider registry, pricing and server limits. Preview a single bounded pilot without activating model access.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli run --mode live_model --profile fixed_sequential --model-profile default --split development --limit 3 --repetitions 1 --max-calls 6 --max-seconds 120 --timeout 45 --max-usd 0.50 --dry-run
```

The `default` ID is a requested primary profile for fixed routing. The preview loads no credentials or prices and makes no connection. The six-call campaign ceiling also bounds any one workflow, subject to tighter configured limits. A USD cap of 0.50 is illustrative and grants no spending permission. Unknown pricing or unenforceable token limits block strict admission. Actual live activation requires removing `--dry-run` and explicitly passing `--authorize-live` after operator approval. A task limit, repetitions, call ceiling and campaign deadline are mandatory. No live compare-all or live resume exists. An optional `--max-usd` requires strict pricing and enforceable bounds. Unknown expenditure keeps its reservation. Model limits must be verified with the operator's provider. Invoice caps cannot be guaranteed. Check credentials and permitted fallback settings separately. Start with a small development selection, review failures and freeze settings before the holdout. Live and simulated populations are kept separate.

## Independent grading

The scorer uses complete normalized entity/property/value statements. Unicode normalization, whitespace, trailing stops and case are handled conservatively. Dates and versions require exact text, units preserve case, and only labeled tolerances allow numeric deviation. Both the source and the quoted fixture statement must support a reference. A valid citation to an irrelevant field does not satisfy a requirement. Ambiguous free-form claims are flagged for manual review and cannot earn success automatically. This grammar can underserve paraphrases in live experiments.

Published factual claims are the engine's published SUPPORTED subset. That filter identifies what reached the findings section. Matching is then independent of the production verdict. Disputed comparisons are checked separately against both labeled source/value pairs. Abstention requires an explicit incomplete assessment with missing requirements, usable evidence and no published answer. A failure alone earns no abstention credit. Expected outage outcomes still lose task credit when required content is missing.

| Measurement | Definition |
| --- | --- |
| Task success | All mandatory checks including values, sources and terminal behavior satisfied / attempts |
| Workflow completion | Engine SUCCESS / attempts |
| False success | Independently incorrect SUCCESS / all SUCCESS. Unassessable successes are shown separately. |
| Factual precision and recall | Unique correct extracted cells / published claims and / required facts respectively |
| F1 | Twice correct / (predicted + expected). Structured F1 restricts this to required entity/field cells. |
| Citation correctness and completeness | Independently supported references / evaluated associations, and cited supported claims / published claims |
| Unsupported rate | Unsupported published factual claims / assessable published factual claims |
| Conflict detection | Matched conflict pairs / reported pairs for precision and / expected pairs for recall. F1 uses both counts. |
| Abstention and coverage | Correct abstentions / missing-information cases, and satisfied / mandatory requirements |
| Cost per success | Complete sample expenditure, including failures, / correct attempts. Null if any cost is incomplete. |

Null means unavailable or undefined. Known subtotals and missing counts remain visible. Pooled micro metrics use counts. Macro quality averages defined per-task values after pooling repetitions within each ID. Rates show attempted counts, outcomes, errors, ambiguous cases and measured denominators. Wilson 95% intervals accompany unrepeated task proportions only. They are descriptive for these fixtures. There is no significance or population-generalization claim.

Timing summaries include failures and measured time to deadline. Timeouts are censored observations, with no imputed completion time. P95 is nearest rank. Cold and warm starts were not distinguished. Paired duration differences use variant minus baseline on matching task/repetition pairs with two uncensored SUCCESS outcomes. Bootstrap intervals use 1,000 fixed-seed resamples of per-task mean differences. Collection speedup uses summed sequential / summed parallel collection times for actual eligible paired execution types. Call and comparable complete-cost reductions use (baseline − variant) / baseline, including failed attempts. Zero baselines yield null. Small samples need caution.

## Results and recovery

Each private `benchmarks/results/<id>/` contains a schema-v1 SQLite journal, manifest, JSONL and CSV trial rows, metrics JSON, comparison CSV and Markdown result and failure reports. Manifests capture input, code, routing and pricing hashes, Git revision and dirty state, policy limits, versions, seed and order. Store reports privately. Repeated IDs cannot replace an experiment. For interrupted simulated runs use the original command with `--resume ID`. Committed attempts are skipped. An interrupted in-flight attempt may be retried. Campaign limits are checked at admission and against committed trials. Interrupted live attempts require separate reconciliation. Exit 0 means the command ran, including a budget-limited run. Exit 2 signals rejected input or a blocked campaign, 1 an unexpected error and 130 interruption. Review planned and attempted counts.

The app's read-only Benchmarks view discovers reports under the default results directory. `GET /api/v1/benchmarks`, `/{experiment_id}`, `/{experiment_id}/comparison` and `/{experiment_id}/export?format=json|markdown|csv|failures` expose summaries and selected report downloads on loopback. No endpoint starts campaigns. See [verified offline summary](SUMMARY.md).

## Phase 07.5 paired protocol

Keep `953a1466606e4acc985eca9004f4ecd9` read-only. Tag membership defines the 84 development tasks. The CLI still defaults to all tasks, so always specify `--split development` during iteration. Never inspect holdout failures to tune the engine. Reserve the 16 holdouts for a frozen and separately authorized live protocol.

The pre-edit development run `7f04e234bf8843d3a707db380576e9b9` reproduced all 252 corresponding original rows on outcomes, errors, quality counts, calls and cost. Phase 07 hashed unordered role sets. Sorting roles before hashing makes the routing checksum reproducible across Python processes. The paired reference used the original engine with only this metadata correction. Grade rules, model simulation and source data stayed fixed.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli compare --mode offline --split development --seed 42 --repetitions 1 --timeout 60
.\.venv\Scripts\python.exe -m benchmarks.paired 25f1d9a3c67447949314e4880cec8f29 1d14e102334b43f3979efccad27f4220
```

The second command reads the recorded pair. Substitute your new IDs when reproducing. The reader requires complete trial sets with identical order, task/profile/repetition keys, dataset and pricing checksums, simulator identifiers, limits, routing checksum and controls. It retains incomplete workflow outcomes and rejects missing trials. Preserve the same simulator source and scorer. The older hash may prevent resuming an interrupted Phase 07 campaign.

<details>
<summary>Recreate the reference from the original local revision in Windows PowerShell</summary>

This checks the archived code against the original local manifest, copies only Python sources and three public fixture files into temporary storage, changes the routing hash function in that copy and writes a fresh experiment. It requires local access to the original manifest and revision.

```powershell
@"
import hashlib, io, json, subprocess, sys, tempfile, zipfile
from pathlib import Path
rev="fa794fb9314ecb06e2b728aafc367b117d6abf0d"
dest=Path("benchmarks/results").resolve()
orig=json.loads((dest/"953a1466606e4acc985eca9004f4ecd9/manifest.json").read_text())
names=subprocess.check_output(["git","ls-tree","-r","--name-only",rev,"--","benchmarks","orchestration","storage"],text=True).splitlines()
files=[p for p in names if p.endswith(".py") or p in ("benchmarks/fixtures/pages.json","benchmarks/datasets/labels.json","benchmarks/datasets/tasks.json")]
with tempfile.TemporaryDirectory() as d:
 root=Path(d)
 bundle=subprocess.check_output(["git","archive","--format=zip",rev,"--",*files])
 with zipfile.ZipFile(io.BytesIO(bundle)) as z:
  for name in files:
   path=root/name
   path.parent.mkdir(exist_ok=True,parents=True)
   path.write_bytes(z.read(name))
 code=b"".join(p.read_bytes().replace(b"\r\n",b"\n") for p in sorted(root.glob("*/*.py")))
 assert hashlib.sha256(code).hexdigest()==orig["code_checksum"]
 runner=root/"benchmarks/runner.py"
 helper=Path("benchmarks/runner.py").read_text().split("def routing_checksum")[1].split("def manifest_for")[0]
 old=runner.read_text()
 runner.write_text(old.replace("def manifest_for","def routing_checksum"+helper+"def manifest_for").replace("hashlib.sha256(registry.policy.model_dump_json().encode()).hexdigest()","routing_checksum(registry.policy)"))
 subprocess.run([sys.executable,"-m","benchmarks.cli","compare","--mode","offline","--split","development","--seed","42","--repetitions","1","--timeout","60","--output-dir",str(dest)],cwd=root,check=True)
"@ | .\.venv\Scripts\python.exe -
```
</details>

### Opt-in browser checks

The tested [official Playwright MCP package](https://github.com/microsoft/playwright-mcp) is pinned to 0.0.84, with Playwright and Playwright Core 1.65.0-alpha-2026-10-30. Use Node 20+ and matching Chromium. The executable check should print `true`. If absent, provision it separately via `node node_modules/playwright/cli.js install chromium`. Installation may need registry or download access. The pilot never installs anything.

```powershell
npm.cmd ci --ignore-scripts --no-audit --no-fund
node node_modules/@playwright/mcp/cli.js --help
node -e "console.log(require('fs').existsSync(require('playwright').chromium.executablePath()))"
$env:RUN_LOCAL_MCP_PILOT = '1'
try { .\.venv\Scripts\python.exe -m pytest -q -s -x tests/test_browser_pilot.py }
finally { Remove-Item Env:RUN_LOCAL_MCP_PILOT }
```

Use `-x` so a smoke failure stops the pilot. The first group checks title, table and comparison fixtures plus isolation. The second checks five more development cases. The third alternates sequential and parallel order across four timing trials. Each stdio session uses `--sandbox --isolated --headless`, the explicit Chromium executable, a temporary output directory and only the ephemeral fixture origin. A read-only tabs listing measures lazy startup before navigation. Close time covers MCP teardown. Only the synthetic isolation probe runs a fixture script to check window and local storage. Normal pages are script-free.

Navigation can return a snapshot link. The adapter separately requests an accessibility snapshot, checks its page URL and projects visible text. Logical aliases preserve attribution. Scorer v1.0 counts retained claims. Inspect `excluded_claims` separately for supported but off-topic draft text and `requirement_coverage` for unresolved requirements. Raw draft totals are not comparable across these versions.
