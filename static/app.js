"use strict";

const byId = id => document.getElementById(id);
const input = byId("objective");
const examples = document.querySelectorAll("[data-example]");
let controller = null;
let ready = false;
let preview = null;
const mode = byId("mode");
const parallelism = byId("parallelism");
const workers = new Map();
let peak = 0;

function showPlan(plan, planned) {
  if (!plan) return;
  byId("collection").hidden = false;
  byId("collection-title").textContent = planned ? "Collection plan" : "Source collection";
  byId("execution-type").textContent = plan.execution_type;
  byId("planned-workers").textContent = plan.planned_concurrency;
  byId("plan-reason").textContent = [plan.decomposition_reason, ...plan.warnings].filter(
    (value, i, values) => values.indexOf(value) === i).join(" ");
  byId("merge").hidden = true;
  byId("progress").textContent = plan.task_count + (plan.task_count === 1 ? " task" : " tasks");
  byId("workers").replaceChildren();
  workers.clear();
  peak = 0;
  for (const task of plan.ordered_tasks) {
    const card = document.createElement("article");
    const title = document.createElement("strong");
    const body = document.createElement("p");
    const metrics = document.createElement("small");
    const domain = task.target_url ? new URL(task.target_url).hostname : "Sequential workflow";
    title.textContent = task.task_id + " · " + domain;
    body.textContent = task.assigned_objective;
    card.append(title, body, metrics);
    byId("workers").append(card);
    workers.set(task.task_id, {card, title, metrics, domain, status: "QUEUED", calls: 0, evidence: 0});
  }
}

function renderWorkers() {
  let active = 0, completed = 0, incomplete = 0;
  for (const w of workers.values()) {
    if (!w.id) continue;
    const running = w.status === "RUNNING";
    const failed = !["RUNNING", "QUEUED", "COMPLETED"].includes(w.status);
    active += Number(running);
    completed += Number(w.status === "COMPLETED");
    incomplete += Number(failed);
    w.card.dataset.state = failed ? "incomplete" : w.status;
    w.title.textContent = [w.id, w.domain, w.status].join(" · ");
    const elapsed = running ? performance.now() - w.start : w.elapsed || 0;
    w.metrics.textContent = w.evidence + " evidence · " + w.calls + " model calls · " +
      (elapsed / 1000).toFixed(1) + " s" + (w.failure ? " · " + w.failure : "");
  }
  peak = Math.max(peak, active);
  byId("progress").textContent = completed + " / " + workers.size + " completed · " +
    active + " active · " + incomplete + " incomplete · peak " + peak;
}

function collectionEvent(event) {
  const kind = event.event_type;
  if (kind === "execution_plan_created") showPlan(event.details, false);
  if (kind.startsWith("evidence_merge_")) {
    byId("merge").hidden = false;
    byId("merge").textContent = kind.endsWith("started") ? "Merging evidence…" : event.message;
  }
  const w = workers.get(event.task_id);
  if (!w) return;
  w.id = event.worker_id;
  if (kind.startsWith("worker_") && kind !== "worker_retry") {
    w.status = event.status;
    if (kind === "worker_started") w.start = performance.now();
    w.elapsed = event.duration_ms;
    w.evidence = event.details?.evidence_count ?? w.evidence;
    if (event.error_category) w.failure = event.message;
  }
  if (kind === "model_call_started") w.calls++;
  renderWorkers();
}

function payload() {
  return JSON.stringify({objective: input.value, execution_mode: mode.value || "auto",
    parallelism: parallelism.value || "auto"});
}

function invalidatePlan() {
  preview?.abort();
  preview = null;
  workers.clear();
  byId("workers").replaceChildren();
  byId("collection").hidden = true;
  byId("routing").hidden = true;
  byId("routes").replaceChildren();
  updateControls();
}

function showPolicy(assessment, strategy, planned) {
  byId("routing").hidden = false;
  byId("route-title").textContent = planned ? "Planned model allocation" : "Actual model calls";
  byId("complexity").textContent = assessment.complexity_level + " · " + assessment.complexity_score + "/100";
  byId("strategy").textContent = strategy;
  byId("route-note").textContent = assessment.concise_reason;
}

function addRoute(route) {
  const row = document.createElement("tr");
  for (const text of [route.role, route.provider, route.model, route.routing_reason]) {
    const cell = document.createElement("td");
    cell.textContent = text;
    row.append(cell);
  }
  byId("routes").append(row);
}

async function analyze() {
  if (controller || preview || !input.value.trim()) return;
  const request = new AbortController();
  preview = request;
  updateControls();
  try {
    const response = await fetch("/api/v1/routing/preview", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: payload(), signal: request.signal,
    });
    const data = await response.json();
    if (preview !== request) return;
    if (!response.ok) {
      notice(data.error.message);
      return;
    }
    showPolicy(data.complexity, data.strategy, true);
    showPlan(data.execution_plan, true);
    byId("route-note").textContent = [data.complexity.concise_reason, ...data.warnings].join(" · ");
    byId("routes").replaceChildren();
    data.planned_routes.forEach(addRoute);
  } catch {
    if (preview === request) notice("Unable to analyze this task.");
  } finally {
    if (preview === request) preview = null;
    updateControls();
  }
}

function updateControls() {
  const busy = controller !== null;
  input.disabled = busy;
  mode.disabled = busy;
  parallelism.disabled = busy;
  byId("analyze").disabled = busy || !!preview || !input.value.trim();
  byId("analyze").textContent = preview ? "Analyzing…" : "Analyze task";
  byId("stop").disabled = !busy;
  byId("execute").disabled = busy || !ready || !input.value.trim();
  byId("length").textContent = input.value.length + " / " + input.maxLength;
  examples.forEach(button => { button.disabled = busy; });
}

function notice(message) {
  byId("notice").hidden = !message;
  byId("notice").textContent = message;
}

function setStatus(status) {
  byId("status").dataset.state = status;
  byId("status").textContent = status.replaceAll("_", " ");
}

function appendStep(list, event) {
  const entry = document.createElement("li");
  entry.dataset.state = event.status;
  const time = document.createElement("time");
  time.textContent = event.timestamp.slice(11, 19) + "Z";
  const node = document.createElement("strong");
  node.textContent = [event.worker_id, event.node_name].filter(Boolean).join(" · ");
  entry.append(time, node, event.message);
  if (list.id === "history") {
    entry.append(" · " + event.status + " · " + event.duration_ms + " ms");
  }
  list.append(entry);
}

function showList(id, values, links = false) {
  const list = byId(id);
  list.replaceChildren();
  for (const value of values.length ? values : ["None"]) {
    const item = document.createElement("li");
    item.textContent = value;
    if (links && /^https?:\/\//i.test(value)) {
      const link = document.createElement("a");
      link.href = value;
      link.textContent = value;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      item.replaceChildren(link);
    }
    list.append(item);
  }
}

function showResult(result) {
  setStatus(result.workflow_status);
  if (result.worker_results?.length) {
    for (const item of result.worker_results) {
      const w = workers.get(item.task_id);
      if (w) Object.assign(w, {id: item.worker_id, status: item.status, elapsed: item.duration_ms,
        failure: item.failure_reason, calls: item.model_call_count, evidence: item.evidence.length});
    }
    peak = result.peak_active_workers;
    renderWorkers();
  }
  byId("elapsed").textContent = (result.duration_ms / 1000).toFixed(1) + " s";
  byId("models").textContent = result.model_call_count;
  byId("tools").textContent = result.tool_call_count;
  byId("evidence").textContent = result.evidence.length;
  if (result.model_usage) {
    const usage = result.model_usage;
    byId("usage").hidden = false;
    byId("tokens-in").textContent = usage.input_tokens ?? "Unknown";
    byId("tokens-out").textContent = usage.output_tokens ?? "Unknown";
    byId("model-time").textContent = usage.duration_ms + " ms";
    byId("fallbacks").textContent = usage.fallback_attempts;
    byId("escalations").textContent = usage.escalation_count;
  }
  byId("report").textContent = result.final_report;
  byId("reason").textContent = result.termination_reason;
  showList("missing", result.missing_requirements);
  showList("sources", [...new Set(result.evidence.map(e => e.source_url).filter(Boolean))], true);
  byId("details").hidden = false;
}

async function consume(stream, onEvent) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw new Error("Missing terminal event");
      buffer += decoder.decode(value, {stream: true});
      buffer = buffer.replaceAll("\r\n", "\n");
      let end;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const lines = buffer.slice(0, end).split("\n");
        buffer = buffer.slice(end + 2);
        const data = lines.filter(line => line.startsWith("data:"))
          .map(line => line.slice(5).trimStart()).join("\n");
        if (!data) continue;
        const event = JSON.parse(data);
        onEvent(event);
        if (event.event_type === "terminal") return;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function execute(event) {
  event.preventDefault();
  if (controller || !ready || !input.value.trim()) return;
  invalidatePlan();
  byId("usage").hidden = true;
  controller = new AbortController();
  updateControls();
  setStatus("RUNNING");
  notice("");
  const start = performance.now();
  const timer = setInterval(() => {
    if (workers.size > 1) renderWorkers();
    byId("elapsed").textContent = ((performance.now() - start) / 1000).toFixed(1) + " s";
  }, 100);
  byId("empty").hidden = true;
  byId("details").hidden = true;
  byId("events").replaceChildren();
  byId("history").replaceChildren();
  byId("report").textContent = "Waiting for the final report…";
  byId("elapsed").textContent = "0.0 s";
  for (const id of ["models", "tools", "evidence"]) byId(id).textContent = "0";
  try {
    const response = await fetch("/api/v1/runs/stream", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: payload(), signal: controller.signal,
    });
    if (!response.ok) {
      const {error} = await response.json();
      setStatus("FAILED");
      byId("report").textContent = error.message;
      return;
    }
    await consume(response.body, event => {
      const list = byId("events");
      appendStep(list, event);
      list.parentElement.scrollTop = list.parentElement.scrollHeight;
      if (event.event_type === "terminal") {
        clearInterval(timer);
        showResult(event.result);
        return;
      }
      appendStep(byId("history"), event);
      collectionEvent(event);
      if (event.event_type === "complexity_assessed") showPolicy(event.details, "Pending", false);
      if (["strategy_selected", "strategy_escalated"].includes(event.event_type)) {
        byId("strategy").textContent = event.details.strategy;
      }
      if (event.event_type === "model_call_started") addRoute(event.details);
      const id = {model: "models", tool: "tools", evidence: "evidence"}[event.event_type];
      if (id) byId(id).textContent = Number(byId(id).textContent) + 1;
    });
  } catch {
    const stopped = controller.signal.aborted;
    setStatus(stopped ? "STOPPED" : "FAILED");
    for (const w of workers.values()) {
      if (w.status === "RUNNING" || w.status === "QUEUED") {
        w.elapsed = w.start ? performance.now() - w.start : 0;
        w.status = stopped ? "CANCELLED" : "INTERRUPTED";
      }
    }
    if (workers.size > 1) renderWorkers();
    byId("report").textContent = stopped ? "Request cancelled." : "The run ended without a final response.";
  } finally {
    clearInterval(timer);
    controller = null;
    updateControls();
  }
}

async function configure() {
  try {
    const response = await fetch("/api/v1/config", {cache: "no-store"});
    if (!response.ok) throw new Error();
    const config = await response.json();
    ready = config.ready;
    input.maxLength = config.max_objective_length;
    byId("provider").dataset.ready = String(ready);
    byId("provider").textContent = (config.provider || "Provider").toUpperCase() +
      (ready ? " · Locally configured" : " · Setup required");
    byId("model").textContent = config.model || "Model unavailable";
    byId("profile-count").textContent = config.single_model ? "Single model · No fallback" :
      (config.configured_profiles || 0) + " configured profiles";
    if (!ready) notice("Check /ready for missing local requirements, then refresh.");
  } catch {
    byId("provider").textContent = "Configuration unavailable";
    notice("Could not load the runtime settings. Refresh to retry.");
  }
  updateControls();
}

input.addEventListener("input", invalidatePlan);
mode.addEventListener("change", invalidatePlan);
parallelism.addEventListener("change", invalidatePlan);
byId("analyze").addEventListener("click", analyze);
examples.forEach(button => button.addEventListener("click", () => {
  input.value = button.dataset.example;
  input.focus();
  invalidatePlan();
}));
byId("workflow").addEventListener("submit", execute);
byId("stop").addEventListener("click", () => controller?.abort());
configure();
