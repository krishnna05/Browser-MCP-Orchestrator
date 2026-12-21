// Exercise the shipped client with in-memory streams and a minimal DOM, without a browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const html = fs.readFileSync(path.join(__dirname, "../static/index.html"), "utf8");
const css = fs.readFileSync(path.join(__dirname, "../static/styles.css"), "utf8");

class Element {
  constructor(tag) {
    this.tag = tag;
    this.value = "";
    this.dataset = {};
    this.children = [];
    this.handlers = {};
    this.parentElement = {};
  }
  set textContent(value) {
    if (this.id === "cost") prices.push(value);
    this.text = value;
  }
  get textContent() { return this.text; }
  set innerHTML(_) { throw new Error("HTML injection"); }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}
const prices = [];
const elements = {};
for (const [, tag, id] of html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"/g)) {
  elements[id] = Object.assign(new Element(tag), {id});
}
global.document = {
  createElement: tag => new Element(tag),
  getElementById: id => elements[id],
  querySelectorAll: () => [],
};

const unsafe = '<img src=x onerror=alert(1)> café 茶';
const plan = {
  task_count: 2, planned_concurrency: 2, execution_type: "PARALLEL", warnings: [],
  decomposition_reason: unsafe, ordered_tasks: [1, 2].map(id => ({
    task_id: "source-" + id, target_url: "https://site" + id + ".org", assigned_objective: unsafe,
  })),
};
let calls = 0;
let outcome = "";
global.fetch = async (url, options) => {
  if (url === "/api/v1/config") {
    return Response.json({ready: true, run_key_available: true, provider: "groq", model: "test", max_objective_length: 4096});
  }
  if (url === "/api/v1/routing/preview") {
    assert.equal(options.headers.Authorization, undefined);
    assert.ok(!options.body.includes("test-run-key"));
    const data = {execution_plan: plan, complexity: {complexity_level: "simple", complexity_score: 0, concise_reason: unsafe},
      strategy: "lightweight", planned_routes: [{role: "evaluator", model: unsafe}], warnings: []};
    await new Promise(resolve => setImmediate(resolve));
    return Response.json(data);
  }
  assert.equal(JSON.parse(options.body).execution_mode, "accuracy");
  calls++;
  assert.equal(options.headers.Authorization, calls === 1 ? "Bearer test-run-key" : undefined);
  assert.equal(options.headers["X-Run-Provider"], calls === 1 ? "groq" : undefined);
  assert.equal(elements["run-key"].value, "");
  assert.equal(options.redirect, "error");
  assert.ok(!options.body.includes("test-run-key"));
  assert.equal(options.method, "POST");
  assert.equal(url, "/api/v1/runs/stream");
  if (outcome === "CANCEL") {
    return new Promise((resolve, reject) => options.signal.addEventListener("abort", reject));
  }
  if (outcome === "ERROR") return Response.json({error: {message: unsafe}}, {status: 429});
  const start = {timestamp: "2026-01-01T00:00:00Z", event_type: "start", message: unsafe};
  const terminal = {...start, event_type: "terminal", status: outcome, result: {
    cost_summary: {cost_status: "UNKNOWN", known_cost_subtotal_usd: null},
    budget_summary: {mode: "STRICT", remaining_usd: "0.012", warnings: [], remaining_model_calls: 21, max_model_calls: 24},
    workflow_status: outcome, final_report: unsafe, missing_requirements: [unsafe],
    model_usage: {input_tokens: null, output_tokens: 0, fallback_attempts: 1, escalation_count: 1, duration_ms: 50},
    evidence: [{source_url: "javascript:alert(1)"}, {source_url: "https://example.org"}],
    termination_reason: unsafe, duration_ms: 2000, model_call_count: 3, tool_call_count: 2,
  }};
  const assessed = {...start, event_type: "complexity_assessed",
    details: {complexity_level: "simple", complexity_score: 0, concise_reason: unsafe}};
  const selected = {...start, event_type: "strategy_selected", details: {strategy: "enhanced"}};
  const actual = {...start, event_type: "model_call_started",
    details: {role: "evaluator", provider: "groq", model: unsafe, routing_reason: unsafe}};
  const progress = [];
  if (outcome === "PARTIAL") {
    assert.equal(JSON.parse(options.body).parallelism, "parallel");
    Object.assign(terminal.result, {
      verification_metrics: {total_claims: 2, supported_claims: 1, conflicting_claims: 1, unverified_claims: 0,
        covered_source_count: 1, required_source_count: 2, citation_validity_rate: 0.5, verification_duration_ms: 24},
      verification_summary: unsafe, verification_limitations: [unsafe],
      citations: [{number: 1, evidence_id: "one", source_url: "https://example.org", worker_id: "worker-1",
        task_id: "source-1", domain: "example.org"}, {number: 2, evidence_id: "two", source_url: "javascript:alert(1)"}],
      claims: ["SUPPORTED", "CONFLICTING"].map((status, index) => ({
        claim_id: "C" + index, claim_text: unsafe, claim_type: "FACTUAL", verification_status: status,
        source_count: 1, verification_reason: unsafe, proposed_evidence_ids: [index ? "two" : "one"],
        supporting_quotes: [unsafe],
      })),
      conflicts: [{property: unsafe, resolution_status: "UNRESOLVED", explanation: unsafe,
        reported_values: [unsafe, "Other value"], source_urls: ["javascript:alert(1)", "https://example.org"]}],
    });
    progress.push({...start, event_type: "cost_updated", details: {
      model_usage: terminal.result.model_usage,
      cost_summary: {cost_status: "KNOWN", known_cost_subtotal_usd: "0.014"},
    }});
    progress.push({...start, event_type: "execution_plan_created", details: plan});
    const worker = (id, kind, status) => ({...start, task_id: "source-" + id, worker_id: "worker-" + id,
      event_type: "worker_" + kind, status, duration_ms: 20});
    progress.push(worker(1, "started", "RUNNING"), worker(2, "started", "RUNNING"),
      {...worker(1, "evidence_collected", "RUNNING"), details: {evidence_count: 1}},
      worker(1, "completed", "COMPLETED"), worker(2, "failed", "FAILED"),
      {...start, event_type: "evidence_merge_completed", message: "Merged one record."});
  }
  const frames = outcome === "TRUNCATED" ? [start] : [start, assessed, selected, ...progress, actual, terminal];
  const content = frames.map(e => "event: " + e.event_type + "\r\ndata: " + JSON.stringify(e) + "\r\n\r\n").join("");
  return new Response(new ReadableStream({start(controller) {
    for (const byte of new TextEncoder().encode(content)) controller.enqueue(Uint8Array.of(byte));
    controller.close();
  }}));
};

require("../static/app.js");
const submit = () => elements.workflow.handlers.submit({preventDefault() {}});
async function check() {
  await new Promise(resolve => setImmediate(resolve));
  elements["run-key"].value = "test-run-key";
  elements["run-key"].handlers.input();
  elements.objective.value = "Read example.org";
  elements.objective.handlers.input();
  assert.equal(elements.execute.disabled, false);
  await elements.analyze.handlers.click();
  assert.equal(elements.routes.children[0].children[2].textContent, unsafe);
  assert.equal(elements.routing.hidden, false);
  assert.equal(elements.workers.children.length, 2);
  assert.equal(elements.workers.children[0].children[1].textContent, unsafe);
  elements.parallelism.value = "parallel";
  elements.parallelism.handlers.change();
  assert.equal(elements.collection.hidden, true);
  assert.equal(elements.workers.children.length, 0);
  elements.objective.value = "Read another site";
  elements.objective.handlers.input();
  assert.equal(elements.routing.hidden, true);
  const stale = elements.analyze.handlers.click();
  elements.mode.value = "accuracy";
  elements.mode.handlers.change();
  await stale;
  assert.equal(elements.routes.children.length, 0);
  assert.equal(elements.routing.hidden, true);
  for (outcome of ["SUCCESS", "FAILED", "PARTIAL", "BUDGET_EXCEEDED", "HUMAN_REVIEW_REQUIRED"]) {
    await submit();
    assert.equal(elements.status.dataset.state, outcome);
    assert.match(elements.cost.textContent, /UNKNOWN/);
    assert.equal(elements.remaining.textContent, "STRICT · $0.012");
    assert.equal(elements["calls-left"].textContent, "21 / 24");
    assert.ok(css.includes('data-state="' + outcome + '"'));
    assert.equal(elements.report.textContent, unsafe);
    assert.equal(elements.missing.children[0].textContent, unsafe);
    assert.equal(elements.reason.textContent, unsafe);
    assert.equal(elements.sources.children[0].children.length, 0);
    assert.equal(elements.sources.children[1].children[0].href, "https://example.org");
    if (outcome === "PARTIAL") {
      assert.ok(prices.includes("$0.014 · KNOWN"));
      assert.equal(elements.workers.children.length, 2);
      assert.equal(elements["execution-type"].textContent, "PARALLEL");
      assert.match(elements.workers.children[0].children[0].textContent, /worker-1 · site1.org · COMPLETED/);
      assert.match(elements.workers.children[0].children[2].textContent, /1 evidence/);
      assert.match(elements.workers.children[1].children[0].textContent, /FAILED/);
      assert.match(elements.progress.textContent, /1 incomplete · peak 2/);
      assert.equal(elements.merge.textContent, "Merged one record.");
      assert.equal(elements.verification.hidden, false);
      assert.equal(elements["verification-time"].textContent, "24 ms");
      assert.match(elements["verification-counts"].children[4].textContent, /50.0%/);
      const [supported, disputed] = elements.claims.children;
      assert.equal(supported.children[0].textContent, unsafe);
      assert.equal(elements.results.hidden, false);
      assert.equal(elements.findings.children.length, 1);
      assert.equal(elements.findings.children[0].children[0].textContent, unsafe);
      assert.equal(disputed.children[1].dataset.state, "CONFLICTING");
      const detail = supported.children[3].children[1];
      assert.equal(detail.tag, "details");
      assert.equal(detail.children[1].href, "https://example.org");
      assert.match(detail.children[2].textContent, /worker-1 · source-1/);
      assert.equal(detail.children[3].textContent, unsafe);
      assert.ok(!disputed.children[3].children[1].children.some(node => node.tag === "a"));
      assert.equal(elements.conflicts.children[0].children[2].textContent, unsafe);
      assert.equal(elements.conflicts.children[0].children.filter(n => n.tag === "a").length, 1);
    } else {
      assert.equal(elements.workers.children.length, 0);
      assert.equal(elements.verification.hidden, true);
      assert.equal(elements.claims.children.length, 0);
      assert.equal(elements.conflicts.children.length, 0);
      assert.equal(elements.history.children.length, 4);
      assert.equal(elements.events.children.length, 5);
    }
    assert.equal(elements["route-title"].textContent, "Actual model calls");
    assert.equal(elements.routes.children.length, 1);
    assert.equal(elements.routes.children[0].children[2].textContent, unsafe);
    assert.equal(elements.strategy.textContent, "enhanced");
    assert.equal(elements.models.textContent, 3);
    assert.equal(elements["tokens-in"].textContent, "Unknown");
    assert.equal(elements["tokens-out"].textContent, 0);
    assert.equal(elements["model-time"].textContent, "50 ms");
    assert.equal(elements.evidence.textContent, 2);
    assert.equal(elements.elapsed.textContent, "2.0 s");
  }
  outcome = "CANCEL";
  const inFlight = submit();
  await submit();
  assert.equal(calls, 6);
  assert.equal(elements.execute.disabled, true);
  elements.stop.handlers.click();
  await inFlight;
  assert.equal(elements.status.dataset.state, "STOPPED");
  assert.equal(elements.execute.disabled, false);
  for (outcome of ["TRUNCATED", "ERROR"]) {
    await submit();
    assert.equal(elements.status.dataset.state, "FAILED");
  }
  assert.equal(elements.report.textContent, unsafe);
  let empty = true;
  let deleted = false;
  const item = {execution_id: "b".repeat(32), started_at: "2026-01-01T00:00:00Z", preview: unsafe,
    workflow_status: "SUCCESS", lifecycle: "FINISHED", report: unsafe, report_available: true};
  global.fetch = async (url, options) => {
    if (url.includes("history?")) {
      if (!empty) assert.ok(url.includes("workflow_status=SUCCESS"));
      return Response.json({page: 1, page_size: 10, total: empty ? 0 : 1, items: empty ? [] : [item]});
    }
    if (url.includes("history/")) {
      if (options.method === "DELETE") {
        assert.equal(options.headers["X-Confirm-Execution-ID"], item.execution_id);
        deleted = empty = true;
        return new Response(null, {status: 204});
      }
      return Response.json(url.endsWith("usage") ? {} : item);
    }
    if (url.endsWith("overview")) return Response.json({total_executions: empty ? 0 : 1,
      duration_samples: 1, completion_rate: 1, outcomes: {SUCCESS: 1}, verification: {model_calls: 0}});
    if (url.endsWith("models")) return Response.json([{provider: "groq", model: unsafe, invocation_count: 1}]);
    return Response.json([]);
  };
  await elements["open-archive"].handlers.click();
  assert.match(elements["archive-note"].textContent, /No recorded/);
  await elements["open-analytics"].handlers.click();
  assert.match(elements["analytics-note"].textContent, /No history/);
  empty = false;
  await elements.refresh.handlers.click();
  assert.equal(elements.charts.children.length, 6);
  assert.ok(elements.charts.children[1].children[1].textContent.includes(unsafe));
  elements["filter-status"].value = "SUCCESS";
  await elements.filters.handlers.submit({preventDefault() {}});
  const row = elements.records.children[0];
  assert.equal(row.children[1].children[0].textContent, unsafe);
  const actions = row.children.at(-1);
  assert.match(actions.children[1].href, /export\?format=json/);
  await actions.children[0].handlers.click();
  assert.equal(elements["run-detail"].children[1].textContent, unsafe);
  const remove = elements["run-detail"].children.at(-1);
  global.confirm = () => false;
  await remove.handlers.click();
  assert.equal(deleted, false);
  global.confirm = () => true;
  await remove.handlers.click();
  assert.equal(deleted, true);
  assert.equal(elements.records.children.length, 0);
  global.fetch = async () => Response.json([]);
  await elements["open-benchmarks"].handlers.click();
  assert.match(elements["benchmark-note"].textContent, /No completed/);
  const run = {experiment_id: "a".repeat(32), mode: "offline", task_count: 1,
    label: "OFFLINE SIMULATION", dataset_version: "1.0"};
  const stats = {attempted: 1, correct: 0, micro: {}, timings: {duration_ms: {median: 0, p95: 1}},
    totals: {model_calls: {known_sum: 0}}, failures: {[unsafe]: 1}, categories: {simple: {attempted: 1, micro: {}}}};
  global.fetch = async url => Response.json(url.endsWith("benchmarks") ? [run] :
    {...run, metrics: {profiles: {[unsafe]: stats}, comparisons: []}});
  await elements["refresh-benchmarks"].handlers.click();
  assert.match(elements["benchmark-note"].textContent, /OFFLINE SIMULATION/);
  const results = elements["benchmark-results"].children;
  assert.equal(results[2].textContent, unsafe);
  assert.ok(results[3].textContent.includes(unsafe));
  assert.equal(results[0].children.length, 4);
  await elements["open-workspace"].handlers.click();
  assert.equal(elements.benchmarks.hidden, true);
  global.fetch = async () => Response.json({error: {message: unsafe}}, {status: 503});
  await elements["open-benchmarks"].handlers.click();
  assert.equal(elements["benchmark-note"].textContent, unsafe);
  await elements.refresh.handlers.click();
  assert.equal(elements["analytics-note"].textContent, unsafe);
}
check().catch(error => { console.error(error); process.exitCode = 1; });
