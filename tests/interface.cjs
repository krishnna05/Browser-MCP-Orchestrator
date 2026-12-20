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
  set innerHTML(_) { throw new Error("HTML injection"); }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}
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
    return Response.json({ready: true, provider: "groq", model: "test", max_objective_length: 4096});
  }
  if (url === "/api/v1/routing/preview") {
    const data = {execution_plan: plan, complexity: {complexity_level: "simple", complexity_score: 0, concise_reason: unsafe},
      strategy: "lightweight", planned_routes: [{role: "evaluator", model: unsafe}], warnings: []};
    await new Promise(resolve => setImmediate(resolve));
    return Response.json(data);
  }
  assert.equal(JSON.parse(options.body).execution_mode, "accuracy");
  calls++;
  assert.equal(options.method, "POST");
  assert.equal(url, "/api/v1/runs/stream");
  if (outcome === "CANCEL") {
    return new Promise((resolve, reject) => options.signal.addEventListener("abort", reject));
  }
  if (outcome === "ERROR") return Response.json({error: {message: unsafe}}, {status: 429});
  const start = {timestamp: "2026-01-01T00:00:00Z", event_type: "start", message: unsafe};
  const terminal = {...start, event_type: "terminal", status: outcome, result: {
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
    assert.ok(css.includes('data-state="' + outcome + '"'));
    assert.equal(elements.report.textContent, unsafe);
    assert.equal(elements.missing.children[0].textContent, unsafe);
    assert.equal(elements.reason.textContent, unsafe);
    assert.equal(elements.sources.children[0].children.length, 0);
    assert.equal(elements.sources.children[1].children[0].href, "https://example.org");
    if (outcome === "PARTIAL") {
      assert.equal(elements.workers.children.length, 2);
      assert.equal(elements["execution-type"].textContent, "PARALLEL");
      assert.match(elements.workers.children[0].children[0].textContent, /worker-1 · site1.org · COMPLETED/);
      assert.match(elements.workers.children[0].children[2].textContent, /1 evidence/);
      assert.match(elements.workers.children[1].children[0].textContent, /FAILED/);
      assert.match(elements.progress.textContent, /1 incomplete · peak 2/);
      assert.equal(elements.merge.textContent, "Merged one record.");
    } else {
      assert.equal(elements.workers.children.length, 0);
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
}
check().catch(error => { console.error(error); process.exitCode = 1; });
