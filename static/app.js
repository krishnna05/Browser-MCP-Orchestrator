"use strict";

const byId = id => document.getElementById(id);
const input = byId("objective");
let interviewExample = "";
let controller = null;
let ready = false;
let supportExample = "";
let runProvider = null;
const runKey = byId("run-key");

function isPackageLookup() {
  const url = "https://pypi\\.org/project/[a-z0-9][a-z0-9._-]{0,99}/";
  return new RegExp("^(?:Show the package version and description from " + url +
    "|Compare the package versions and descriptions from " + url + " and " + url + ")$", "i").test(input.value.trim());
}

function isInterview() {
  return !!interviewExample && input.value.trim() === interviewExample.split("\n")[0];
}

function canExecute() {
  if (isPackageLookup()) return ready || !!runProvider;
  return runKey.value ? !!runProvider && /^[!-~]{1,512}$/.test(runKey.value) : ready;
}

function executionHeaders() {
  const headers = {"Content-Type": "application/json"};
  if (isPackageLookup()) runKey.value = "";
  if (runKey.value) {
    headers.Authorization = "Bearer " + runKey.value;
    headers["X-Run-Provider"] = runProvider;
    runKey.value = "";
  }
  return headers;
}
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
  return JSON.stringify({objective: isInterview() ? interviewExample : input.value, execution_mode: mode.value || "auto",
    parallelism: parallelism.value || "auto"});
}

function invalidatePlan() {
  preview?.abort();
  preview = null;
  byId("results").hidden = true;
  byId("support-brief").hidden = true;
  byId("interview-brief").hidden = true;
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
    if (isPackageLookup()) byId("route-title").textContent = "Local extraction plan";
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
  const local = isPackageLookup();
  byId("local-note").hidden = !local;
  byId("interview-example").disabled = busy;
  byId("interview-note").hidden = !isInterview();
  byId("support-example").disabled = busy;
  byId("support-note").hidden = !supportExample ||
    input.value.trim().replace(/\$[1-9]\d{0,4} monthly/, "$60 monthly") !== supportExample;
  byId("key-group").hidden = local || !runProvider;
  if (local) runKey.value = "";
  runKey.disabled = busy || local;
  byId("stop").hidden = !busy;
  mode.disabled = busy;
  parallelism.disabled = busy;
  byId("analyze").disabled = busy || !!preview || !input.value.trim();
  byId("analyze").textContent = preview ? "Analyzing…" : "Analyze task";
  byId("stop").disabled = !busy;
  byId("execute").disabled = busy || !canExecute() || !input.value.trim();
  byId("length").textContent = input.value.length + " / " + input.maxLength;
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
    const link = links && sourceLink(value);
    if (link) item.replaceChildren(link);
    list.append(item);
  }
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function sourceLink(value) {
  try {
    const url = new URL(value);
    if (["http:", "https:"].includes(url.protocol) && !url.username && !url.password) {
      const link = element("a", value);
      link.href = value;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      return link;
    }
  } catch {
    // Invalid source references stay inert.
  }
  return null;
}

function showVerification(result) {
  const m = result.verification_metrics;
  if (!m) return;
  const refs = new Map(result.citations.map(c => [c.evidence_id, c]));
  byId("verification").hidden = false;
  byId("verification-summary").textContent = result.verification_summary;
  showList("requirement-coverage", (result.requirement_coverage || []).map(r => {
    const label = [r.subject, ...r.scope, r.requested_property].filter(Boolean).join(" ");
    return r.coverage_status.replaceAll("_", " ") + " · " + (r.missing_reason || label)
      + (r.evidence_ids.length ? " (" + r.evidence_ids.join(", ") + ")" : "");
  }));
  byId("verification-time").textContent = m.verification_duration_ms + " ms";
  const badges = [
    m.supported_claims + " / " + m.total_claims + " supported",
    m.unverified_claims + " unverified",
    m.conflicting_claims + " conflicting",
    m.covered_source_count + " / " + m.required_source_count + " sources covered",
    "Valid citations · " + (m.citation_validity_rate == null ? "N/A" :
      (100 * m.citation_validity_rate).toFixed(1) + "%"),
  ];
  byId("verification-counts").replaceChildren(...badges.map(text => element("span", text)));
  for (const claim of result.claims) {
    const row = document.createElement("tr");
    const name = element("td", claim.claim_text);
    name.append(element("p", claim.claim_id + " · " + claim.claim_type.replaceAll("_", " ")));
    const status = element("td", claim.verification_status.replaceAll("_", " "));
    status.dataset.state = claim.verification_status;
    const evidence = document.createElement("td");
    evidence.append(element("p", claim.verification_reason));
    for (const key of claim.proposed_evidence_ids) {
      const ref = refs.get(key);
      if (!ref || !claim.supporting_quotes.length) continue;
      const details = document.createElement("details");
      details.append(element("summary", "[" + ref.number + "] " + ref.domain));
      const link = sourceLink(ref.source_url);
      if (link) details.append(link);
      details.append(element("p", [ref.title, ref.worker_id, ref.task_id, ref.captured_at].filter(Boolean).join(" · ")));
      for (const quote of claim.supporting_quotes) details.append(element("blockquote", quote));
      evidence.append(details);
    }
    row.append(name, status, element("td", claim.source_count), evidence);
    byId("claims").append(row);
  }
  byId("conflict-panel").hidden = !result.conflicts.length;
  for (const conflict of result.conflicts) {
    const card = document.createElement("article");
    card.append(element("strong", conflict.resolution_status.replaceAll("_", " ") + " · " + conflict.property),
      element("p", conflict.explanation));
    conflict.reported_values.forEach((value, index) => {
      const link = sourceLink(conflict.source_urls[index]);
      card.append(element("p", value));
      if (link) card.append(link);
    });
    byId("conflicts").append(card);
  }
  showList("limitations", result.verification_limitations);
}

function presentResults(message, claims = [], citations = []) {
  const panel = byId("results");
  const list = byId("findings");
  list.replaceChildren();
  const sources = new Map(citations.map(source => [source.evidence_id, source]));
  for (const claim of claims) {
    if (claim.verification_status !== "SUPPORTED") continue;
    const row = element("li", "");
    row.append(element("p", claim.claim_text));
    for (const id of claim.verified_evidence_ids || []) {
      const source = sources.get(id);
      const link = source && sourceLink(source.source_url);
      if (link) row.append(link);
    }
    list.append(row);
  }
  byId("result-summary").textContent = message;
  byId("full-report").open = !list.children.length && byId("details").hidden === false;
  panel.hidden = false;
  if (!byId("workspace").hidden) panel.scrollIntoView?.({block: "nearest"});
}

function showSupport(brief) {
  byId("support-brief").hidden = !brief;
  if (!brief) return;
  const choice = brief.proposal;
  const selected = brief.options.find(row => row.plan_id === choice?.plan_id);
  byId("pilot-title").textContent = selected ? "Groq pilot proposal" : "No pilot selected";
  byId("pilot-split").textContent = selected ?
    (100 - selected.large_percent) + "% on 20B · " + selected.large_percent + "% on 120B" :
    "Cost comparison only";
  byId("pilot-reason").textContent = choice?.rationale || "No validated recommendation is available.";
  byId("pilot-gate-title").hidden = !choice;
  byId("pilot-gate").textContent = choice?.quality_gate || "";
  byId("pilot-cap").textContent = "$" + brief.monthly_budget + " budget · 10% reserve · $" +
    brief.spending_cap + " spending cap";
  const rows = byId("pilot-options");
  rows.replaceChildren();
  for (const option of brief.options) {
    const row = document.createElement("tr");
    const decision = option === selected ? "Proposed" : option.eligible ? "Fits" : "Over cap";
    if (option === selected) row.className = "proposed";
    row.append(element("td", option.queues), element("td", option.large_percent + "%"),
      element("td", "$" + option.monthly_usd), element("td", decision));
    rows.append(row);
  }
}

function showInterview(brief) {
  byId("interview-brief").hidden = !brief;
  if (!brief) return;
  const choice = brief.choice;
  const selected = brief.options.find(row => row.plan_id === choice?.plan_id) || brief.options[0];
  const other = brief.options.find(row => row !== selected);
  byId("interview-headline").textContent = "Two interviews. No after-hours calls.";
  byId("meeting-date").textContent = brief.day;
  byId("panel-overlap").textContent = "The three offices share " + brief.overlap_minutes +
    " minutes of working time. Split the hour into two 30-minute conversations.";
  byId("schedule-title").textContent = (choice ? "Recommended" : "Option one") + " · " +
    (selected.plan_id === "compact" ? "Shorter wait" : "Extra preparation time");
  const slots = byId("meeting-slots");
  slots.replaceChildren();
  for (const [team, candidate, local] of [
    ["Bengaluru", selected.london_first, selected.bengaluru],
    ["New York", selected.london_second, selected.new_york],
  ]) {
    const line = element("div", "");
    line.append(element("strong", candidate + " London"), element("span", local + " " + team));
    slots.append(line);
  }
  byId("meeting-reason").textContent = choice?.rationale || "Calculated times only. No Groq recommendation available.";
  byId("invitation").textContent = brief.draft || "No invitation was generated.";
  byId("other-schedule").open = false;
  byId("alternative").textContent = other.london_first + " London (" + other.bengaluru + " Bengaluru) and " +
    other.london_second + " London (" + other.new_york + " New York).";
}

function showResult(result) {
  showInterview(result.interview_brief);
  showSupport(result.support_brief);
  showVerification(result);
  setStatus(result.workflow_status);
  if (result.model_call_count === 0 && result.workflow_status === "SUCCESS") {
    byId("route-title").textContent = "Local extraction";
    byId("route-note").textContent = "Verified the requested records directly from the captured page. No model calls were needed.";
  }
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
  showUsage(result);
  byId("report").textContent = result.final_report;
  byId("reason").textContent = result.termination_reason;
  showList("missing", result.missing_requirements);
  showList("sources", [...new Set(result.evidence.map(e => e.source_url).filter(Boolean))], true);
  byId("details").hidden = false;
  presentResults(result.termination_reason, result.claims, result.citations);
}

function usd(value) {
  return value == null ? "Unknown" : "$" + value;
}

function estimate(cost) {
  if (!cost || cost.cost_status === "UNKNOWN") return "UNKNOWN";
  if (cost.cost_status === "NOT_APPLICABLE") return "No calls";
  return usd(cost.known_cost_subtotal_usd) + " · " + cost.cost_status;
}

function showUsage(result) {
  const budget = result.budget_summary;
  if (budget) {
    byId("remaining").textContent = budget.mode === "OFF" ? "Off" : budget.mode + " · " + usd(budget.remaining_usd);
    byId("calls-left").textContent = budget.remaining_model_calls + " / " + budget.max_model_calls;
    byId("budget-note").textContent = [...budget.warnings, budget.stop_cause,
      result.persistence_status === "FAILED" ? "Local recording failed." : ""].filter(Boolean).join(" ");
  }
  byId("cost").textContent = estimate(result.cost_summary);
  byId("review-time").textContent = ms(result.verification_metrics?.verification_duration_ms);
  if (result.model_usage) {
    const usage = result.model_usage;
    byId("usage").hidden = false;
    byId("tokens-in").textContent = usage.input_tokens ?? "Unknown";
    byId("tokens-out").textContent = usage.output_tokens ?? "Unknown";
    byId("model-time").textContent = usage.duration_ms + " ms";
    byId("fallbacks").textContent = usage.fallback_attempts;
    byId("escalations").textContent = usage.escalation_count;
  }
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
  if (controller || !canExecute() || !input.value.trim()) return;
  invalidatePlan();
  byId("usage").hidden = true;
  byId("verification").hidden = true;
  for (const id of ["claims", "conflicts", "limitations", "verification-counts"]) byId(id).replaceChildren();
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
      method: "POST", headers: executionHeaders(),
      credentials: "same-origin", cache: "no-store", redirect: "error",
      body: payload(), signal: controller.signal,
    });
    if (!response.ok) {
      const {error} = await response.json();
      setStatus("FAILED");
      byId("report").textContent = error.message;
      presentResults(error.message);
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
      if (event.event_type === "cost_updated") showUsage(event.details);
      if (event.event_type === "budget_initialized") {
        showUsage({budget_summary: event.details, model_usage: {duration_ms: 0, fallback_attempts: 0, escalation_count: 0}});
      }
      if (event.event_type === "verification_completed") byId("review-time").textContent = ms(event.duration_ms);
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
    presentResults(byId("report").textContent);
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
    interviewExample = config.interview_example || "";
    byId("interview-example").hidden = !interviewExample;
    supportExample = config.support_example || "";
    byId("support-example").hidden = !supportExample;
    if (config.run_key_available) {
      runProvider = config.provider;
      byId("key-group").hidden = false;
      const name = runProvider === "groq" ? "Groq" : "OpenAI";
      byId("key-label").textContent = name + " API key" + (ready ? " · Optional" : " · Required for model tasks");
      byId("key-help").textContent = (ready ? "Leave blank to use your saved key. " : "Analyze without a key. ") +
        "Use your own " + name + " key with available quota. Cleared on submit. Provider charges may apply.";
    }
    if (config.pricing_invalid) byId("pricing-note").textContent = "Pricing file invalid. Estimates unavailable.";
    else if (!config.pricing_available) byId("pricing-note").textContent = "No rates configured for active models.";
    byId("privacy").textContent = config.persistence_enabled ?
      config.persistence_mode + " · up to " + config.retention_days + " days / " + config.max_records + " runs" :
      "History disabled";
    input.maxLength = config.max_objective_length;
    byId("provider").dataset.ready = String(ready);
    byId("provider").textContent = (config.provider || "Provider").toUpperCase() +
      (ready ? " · Locally configured" : runProvider ? " · Examples available" : " · Setup required");
    if (config.hosted) {
      document.querySelector(".intro p").textContent = "Try either example on the shared quota. Custom research reads public HTTPS page text without scripts.";
      byId("provider").textContent = "GROQ · " + (ready ? "Demo ready" : "Key required");
      byId("key-help").textContent = "Both examples use the shared quota. Custom tasks need your Groq key and direct HTTPS links. The server forwards your key to Groq for this run only.";
      byId("privacy").textContent = "Private to this browser session · up to 25 runs. Export before the server sleeps or restarts. Inactive sessions expire after an hour.";
    }
    byId("model").textContent = config.model || "Model unavailable";
    byId("profile-count").textContent = config.single_model ? "Single model · No fallback" :
      (config.configured_profiles || 0) + " configured profiles";
    if (!ready && !runProvider) notice("Check /ready for missing local requirements, then refresh.");
  } catch {
    byId("provider").textContent = "Configuration unavailable";
    notice("Could not load the runtime settings. Refresh to retry.");
  }
  updateControls();
}

runKey.addEventListener("keydown", event => {
  if (event.key === "Enter") event.preventDefault();
});
runKey.addEventListener("input", () => {
  notice(runKey.value && !canExecute() ? "Use a key without spaces, up to 512 characters." : "");
  updateControls();
});
if (typeof window !== "undefined") window.addEventListener("pagehide", () => { runKey.value = ""; });
input.addEventListener("input", invalidatePlan);
mode.addEventListener("change", invalidatePlan);
parallelism.addEventListener("change", invalidatePlan);
byId("analyze").addEventListener("click", analyze);
byId("support-example").addEventListener("click", () => {
  input.value = supportExample;
  input.focus();
  invalidatePlan();
});
byId("interview-example").addEventListener("click", () => {
  input.value = interviewExample.split("\n")[0];
  input.focus();
  invalidatePlan();
});
byId("workflow").addEventListener("submit", execute);
byId("stop").addEventListener("click", () => controller?.abort());
configure();

function ms(value) {
  return value == null ? "—" : Math.round(value) + " ms";
}

async function request(path, options = {}) {
  const response = await fetch("/api/v1/" + path, {cache: "no-store", ...options});
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) throw new Error(data.error?.message || "Request failed.");
  return data;
}

for (const view of ["workspace", "archive", "analytics", "benchmarks"]) {
  byId("open-" + view).addEventListener("click", () => {
    if (view !== "workspace") {
      runKey.value = "";
      updateControls();
    }
    for (const name of ["workspace", "archive", "analytics", "benchmarks"]) {
      byId(name).hidden = view !== name;
      byId("open-" + name).ariaPressed = String(view === name);
    }
    if (view === "archive") return loadPage(1);
    if (view === "analytics") return analytics();
    if (view === "benchmarks") return loadBenchmarks();
  });
}

let page = 1;
let historyRequest = 0;
const detail = byId("run-detail");

async function loadPage(number) {
  const current = ++historyRequest;
  const query = new URLSearchParams({page: number, page_size: 10});
  for (const [field, id] of Object.entries({workflow_status: "status", strategy: "strategy", execution_type: "type",
    model: "model", start_date: "start", end_date: "end"})) {
    const value = byId("filter-" + id).value.trim();
    if (value) query.set(field, value);
  }
  const note = byId("archive-note");
  note.textContent = "Loading history…";
  byId("records").replaceChildren();
  byId("runs-table").hidden = detail.hidden = true;
  byId("previous").disabled = byId("next").disabled = true;
  try {
    const data = await request("history?" + query);
    if (current !== historyRequest) return;
    page = data.page;
    note.textContent = data.total ? data.total + " executions · page " + page : "No recorded executions match these filters. Run a task or broaden the filters. Previews are never recorded.";
    byId("previous").disabled = page <= 1;
    byId("next").disabled = page * data.page_size >= data.total;
    byId("runs-table").hidden = !data.items.length;
    for (const item of data.items) {
      const row = document.createElement("tr");
      const id = element("td", item.execution_id);
      if (item.preview) id.append(element("p", item.preview));
      const actions = document.createElement("td");
      const button = element("button", "Details");
      button.addEventListener("click", () => inspectRun(item.execution_id));
      actions.append(button);
      if (item.report_available) {
        for (const format of ["json", "markdown"]) {
          const link = element("a", format === "json" ? "JSON" : "MD");
          link.href = "/api/v1/history/" + encodeURIComponent(item.execution_id) + "/export?format=" + format;
          actions.append(link);
        }
      }
      row.append(element("td", item.started_at.slice(0, 19).replace("T", " ")), id,
        ...[item.workflow_status || item.lifecycle, item.strategy, item.execution_type, ms(item.duration_ms),
          estimate(item.cost_summary), item.source_count].map(value => element("td", value ?? "—")), actions);
      byId("records").append(row);
    }
  } catch (error) {
    if (current === historyRequest) note.textContent = error.message;
  }
}

async function inspectRun(id) {
  const current = ++historyRequest;
  const path = "history/" + encodeURIComponent(id);
  detail.hidden = false;
  detail.replaceChildren(element("p", "Loading details…"));
  try {
    const [item, usage] = await Promise.all([request(path), request(path + "/usage")]);
    if (current !== historyRequest) return;
    const {report, ...metrics} = item;
    detail.replaceChildren(element("h3", (item.workflow_status || item.lifecycle) + " · " + id),
      element("pre", report || "No report stored. Report viewing requires FULL mode."),
      element("h4", "Execution metrics and model usage"), element("pre", JSON.stringify({...metrics, ...usage}, null, 2)));
    if (!["STARTED", "RUNNING"].includes(item.lifecycle)) {
      const remove = element("button", "Delete this execution");
      remove.addEventListener("click", async () => {
        if (!confirm("Permanently delete execution " + id + " and its recorded usage?")) return;
        try {
          await request(path, {method: "DELETE", headers: {"X-Confirm-Execution-ID": id}});
          await loadPage(page);
        } catch (error) {
          detail.append(element("p", error.message));
        }
      });
      detail.append(remove);
    }
    detail.scrollIntoView?.({block: "nearest"});
  } catch (error) {
    if (current === historyRequest) detail.replaceChildren(element("p", error.message));
  }
}

byId("filters").addEventListener("submit", event => { event.preventDefault(); return loadPage(1); });
byId("previous").addEventListener("click", () => loadPage(page - 1));
byId("next").addEventListener("click", () => loadPage(page + 1));

function chart(title, rows, format = String) {
  const panel = document.createElement("section");
  panel.className = "panel";
  panel.append(element("h3", title));
  const max = Math.max(0, ...rows.map(row => Number(row[1])));
  if (!rows.length) panel.append(element("p", "No measurements available."));
  for (const [label, value] of rows) {
    const line = element("label", label + " · " + (value == null ? "Unknown" : format(value)));
    if (value != null) {
      const bar = document.createElement("progress");
      bar.max = max || 1;
      bar.value = Number(value);
      line.append(bar);
    }
    panel.append(line);
  }
  byId("charts").append(panel);
}

async function analytics() {
  const totals = byId("totals");
  const note = byId("analytics-note");
  byId("refresh").disabled = true;
  totals.hidden = true;
  totals.replaceChildren();
  byId("charts").replaceChildren();
  note.textContent = "Loading measurements…";
  try {
    const [overview, models, agents, groups, trends] = await Promise.all(
      ["overview", "models", "agents", "strategies", "trends"].map(name => request("analytics/" + name)));
    if (!overview.total_executions) {
      note.textContent = "No history yet. After a recorded run, return here to review outcomes, duration and model usage.";
      return;
    }
    const v = overview.verification;
    note.textContent = "Success uses all starts, including cancellations. " + overview.duration_samples +
      " timed runs. Estimates include known portions only. " + overview.unknown_cost_executions + " unknown and " +
      overview.partial_cost_executions + " partial. Observed differences depend on workload.";
    const percent = n => n == null ? "—" : (n * 100).toFixed(1) + "%";
    const cards = {"Executions": overview.total_executions, "Success rate": percent(overview.completion_rate),
      "Median": ms(overview.median_duration_ms), "P95": ms(overview.p95_duration_ms),
      "Known estimates": usd(overview.known_cost_subtotal_usd), "Measured tokens": overview.known_total_tokens ?? "Unknown",
      "Models": models.length, "Supported claims": v.supported_claims + " / " + v.total_claims,
      "Review calls": v.model_calls, "Review share of known cost": percent(v.known_spending_share)};
    for (const [name, value] of Object.entries(cards)) {
      const card = document.createElement("div");
      card.append(element("dt", name), element("dd", value));
      totals.append(card);
    }
    totals.hidden = false;
    const label = m => m.provider + " / " + m.model;
    models.sort((a, b) => b.invocation_count - a.invocation_count);
    chart("Executions by UTC day", trends.map(r => [r.label, r.total_executions]));
    chart("Calls by model", models.map(m => [label(m), m.invocation_count]));
    chart("Known cost by model", models.map(m => [label(m), m.known_cost_subtotal_usd]), usd);
    chart("Mean execution duration", groups.map(g => [g.label + " (" + g.duration_samples + ")", g.average_duration_ms]), ms);
    chart("Workflow outcomes", [...Object.entries(overview.outcomes), ["Cancelled", overview.cancelled_executions],
      ["Interrupted", overview.interrupted_executions], ["Active", overview.active_executions]]);
    chart("Model time by role", agents.map(a => [a.role + " (" + a.invocation_count + " calls)", a.duration_ms]), ms);
  } catch (error) {
    note.textContent = error.message;
  } finally {
    byId("refresh").disabled = false;
  }
}
byId("refresh").addEventListener("click", analytics);

const experiment = byId("experiment");
const benchmarkResults = byId("benchmark-results");
const benchmarkNote = byId("benchmark-note");
let benchmarkRequest = 0;

function measurementsTable(title, columns, rows) {
  const section = document.createElement("section");
  section.className = "panel table-scroll";
  const table = document.createElement("table");
  table.append(element("caption", title));
  const header = document.createElement("tr");
  header.append(...columns.map(name => element("th", name)));
  table.append(header);
  for (const data of rows) {
    const row = document.createElement("tr");
    for (const value of data) row.append(typeof value === "object" && value ? value : element("td", value ?? "—"));
    table.append(row);
  }
  section.append(table);
  benchmarkResults.append(section);
}

function rate(value) {
  const cell = element("td", value == null ? "—" : (100 * value).toFixed(1) + "%");
  if (value != null) {
    const bar = document.createElement("progress");
    bar.max = 1;
    bar.value = value;
    bar.ariaLabel = cell.textContent;
    cell.append(bar);
  }
  return cell;
}

async function showBenchmark() {
  const token = ++benchmarkRequest;
  benchmarkResults.replaceChildren();
  const path = "benchmarks/" + encodeURIComponent(experiment.value);
  try {
    const data = await request(path);
    if (token !== benchmarkRequest) return;
    benchmarkNote.textContent = data.label + " · Dataset " + data.dataset_version + " · " + data.task_count +
      " tasks · " + data.experiment_id + (data.mode === "live_model" ? "" : " · Simulated model, fictional costs");
    const links = document.createElement("div");
    links.className = "mode";
    for (const type of ["markdown", "json", "csv", "failures"]) {
      const link = element("a", "Download " + type.toUpperCase());
      link.href = "/api/v1/" + path + "/export?format=" + type;
      links.append(link);
    }
    benchmarkResults.append(links);
    const profiles = Object.entries(data.metrics.profiles);
    measurementsTable("Quality and resources by profile", ["Profile", "Correct / tried", "Task success",
      "Workflow success", "False success", "Factual F1", "Citations", "Unsupported", "Median", "P95",
      "Calls", "Known USD", "Cost coverage"], profiles.map(([profile, s]) => [
      profile, s.correct + " / " + s.attempted, rate(s.task_success_rate), rate(s.workflow_completion_rate),
      rate(s.false_success_rate), rate(s.micro.factual_f1), rate(s.micro.citation_correctness),
      rate(s.micro.unsupported_claim_rate), ms(s.timings.duration_ms.median), ms(s.timings.duration_ms.p95),
      s.totals.model_calls.known_sum, usd(s.known_subtotal_usd), rate(s.known_cost_coverage)]));
    if (data.metrics.comparisons.length) {
      measurementsTable("Paired observations", ["Baseline", "Variant", "Pairs", "Timed pairs", "Mean change",
        "Collection pairs", "Collection speedup"], data.metrics.comparisons.map(c => [c.baseline, c.variant, c.pairs,
        c.latency_pairs, ms(c.task_latency_delta_ms.mean), c.collection_pairs,
        c.collection_speedup == null ? "—" : c.collection_speedup.toFixed(2) + "×"]));
    }
    for (const [name, stats] of profiles) {
      benchmarkResults.append(element("h3", name));
      const reasons = Object.entries(stats.failures).map(([key, count]) => key + " (" + count + ")");
      benchmarkResults.append(element("p", reasons.length ? "Failed checks · " + reasons.join(", ") : "No failed checks."));
      measurementsTable("Category results", ["Category", "Attempts", "Task success", "Workflow success", "Factual F1"],
        Object.entries(stats.categories).map(([key, s]) => [key, s.attempted, rate(s.task_success_rate),
          rate(s.workflow_completion_rate), rate(s.micro.factual_f1)]));
    }
  } catch (error) {
    if (token === benchmarkRequest) benchmarkNote.textContent = error.message;
  }
}

async function loadBenchmarks() {
  const token = ++benchmarkRequest;
  experiment.disabled = true;
  experiment.replaceChildren();
  benchmarkResults.replaceChildren();
  benchmarkNote.textContent = "Checking local reports…";
  try {
    const entries = await request("benchmarks");
    if (token !== benchmarkRequest) return;
    if (!entries.length) {
      benchmarkNote.textContent = "No completed reports on this device. Follow Controlled evaluation in the README to generate an offline report, then select Refresh.";
      return;
    }
    for (const entry of entries) {
      const option = element("option", entry.label + " · " + entry.experiment_id);
      option.value = entry.experiment_id;
      experiment.append(option);
    }
    experiment.value = entries[0].experiment_id;
    experiment.disabled = false;
    return showBenchmark();
  } catch (error) {
    if (token === benchmarkRequest) benchmarkNote.textContent = error.message;
  }
}
experiment.addEventListener("change", showBenchmark);
byId("refresh-benchmarks").addEventListener("click", loadBenchmarks);
