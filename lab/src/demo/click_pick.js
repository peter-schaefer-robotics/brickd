"use strict";

const cameras = Object.fromEntries(
  ["overhead", "top", "wrist", "inspect"].map(name => [name, document.getElementById(name)]),
);
const area = document.querySelector("#pick-area");
const markers = document.querySelector("#markers");
const targets = document.querySelector("#targets");
const setup = document.querySelector("#setup");
const seed = document.querySelector("#seed");
const count = document.querySelector("#count");
const mixedBricks = document.querySelector("#mixed-bricks");
const maxSteps = document.querySelector("#max-steps");
const flowSteps = document.querySelector("#flow-steps");
const reset = document.querySelector("#reset");
const randomize = document.querySelector("#randomize");
const summary = document.querySelector("#summary");
const rows = document.querySelector("#trials");
const exportTrials = document.querySelector("#export");
const phase = document.querySelector("#phase");
const message = document.querySelector("#message");
const light = document.querySelector("#light");
let state = { revision: -1, generation: -1, phase: "loading" };
let pending = false;
let enrolling = false;
const enroll = document.querySelector("#enroll");

const labels = {
  loading: "Loading", ready: "Ready", running: "Picking",
  success: "Placement complete", failed: "Pick incomplete", error: "Simulation unavailable",
};

function updateControls() {
  const busy = pending || ["loading", "running"].includes(state.phase);
  const ready = !busy && state.phase === "ready";
  seed.disabled = busy;
  count.disabled = busy;
  mixedBricks.disabled = busy;
  maxSteps.disabled = busy;
  flowSteps.disabled = busy;
  reset.disabled = busy;
  randomize.disabled = busy;
  enroll.hidden = !state.enrollment_enabled;
  enroll.disabled = !ready || (state.enrollment_count ?? 0) >= 10;
  enroll.textContent = enrolling ? "Click a confirmed normal object" : `Enroll normal (${state.enrollment_count ?? 0}/10)`;
  area.classList.toggle("ready", ready);
  for (const button of targets.children) button.disabled = !ready;
}

function showTrials(trials) {
  exportTrials.disabled = trials.length === 0;
  if (trials.length) {
    const placed = trials.filter(trial => trial.outcome === "Placed").length;
    summary.textContent = `${placed} / ${trials.length} placed · ${Math.round(100 * placed / trials.length)}% success`;
  } else summary.textContent = "No trials yet.";
  rows.replaceChildren();
  for (const trial of trials.slice(-10).reverse()) {
    const row = rows.insertRow();
    for (const value of [trial.seed, trial.count, trial.label, trial.outcome, `${trial.lift_mm} mm`, trial.reason]) {
      const cell = row.insertCell();
      cell.textContent = value;
      if (value === trial.outcome) cell.dataset.outcome = trial.outcome;
    }
  }
}

function display(next) {
  const instanceChanged = next.instance !== state.instance;
  if (!instanceChanged && next.revision < state.revision) return;
  const sceneChanged = instanceChanged || next.generation !== state.generation;
  const refreshTargets = next.phase !== state.phase || sceneChanged;
  if (instanceChanged || state.trials?.length !== next.trials.length) showTrials(next.trials);
  if (instanceChanged) {
    maxSteps.max = next.max_trial_steps;
    maxSteps.value = next.max_steps;
    flowSteps.max = next.max_flow_steps;
  }
  if ((instanceChanged || state.flow_steps == null) && next.flow_steps != null) {
    flowSteps.value = next.flow_steps;
  }
  state = next;
  for (const [name, image] of Object.entries(cameras)) {
    if (state[name]) image.src = `data:image/jpeg;base64,${state[name]}`;
  }
  const title = state.phase === "running" ? `Picking brick ${state.selected} · Step ${state.tick ?? 0} / ${state.max_steps} · ${state.fsm_phase ?? "SORT"} · ${state.inferring ? "Inferring…" : `${state.chunk_latency_ms ?? "–"} ms/chunk`}` : labels[state.phase];
  if (phase.textContent !== title) phase.textContent = title;
  if (message.textContent !== state.message) message.textContent = state.message;
  light.dataset.phase = state.phase;
  if (sceneChanged) {
    seed.value = state.seed;
    count.value = state.count;
    mixedBricks.checked = state.mixed_bricks;
  }
  if (refreshTargets) {
    markers.replaceChildren();
    targets.replaceChildren();
    if (state.phase === "ready") {
      for (const target of state.targets) {
        const marker = document.createElement("span");
        marker.className = "marker";
        marker.style.left = `${target.x * 100}%`;
        marker.style.top = `${target.y * 100}%`;
        marker.textContent = target.label;
        markers.append(marker);

        const button = document.createElement("button");
        button.type = "button";
        button.textContent = `Pick ${target.label}`;
        button.addEventListener("click", () => pick(target.x, target.y));
        targets.append(button);
      }
    }
  }
  updateControls();
}

async function poll() {
  try {
    const response = await fetch(`/api/state?after=${state.revision}&instance=${state.instance ?? ""}`);
    if (response.ok && response.status !== 204) display(await response.json());
    if (!response.ok) throw new Error("Could not read simulation state.");
  } catch {
    message.textContent = "Connection lost. Reconnecting…";
    state.revision = -1;
  } finally {
    window.setTimeout(poll, state.phase === "running" ? 75 : 180);
  }
}

async function submit(path, data) {
  if (pending) return;
  pending = true;
  updateControls();
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ generation: state.generation, ...data }),
    });
    const result = await response.json();
    if (!response.ok) message.textContent = result.error;
    else display(await (await fetch("/api/state")).json());
  } catch {
    message.textContent = "The simulator did not respond.";
  } finally {
    pending = false;
    updateControls();
  }
}

function pick(x, y) {
  if (state.phase !== "ready") return;
  if (enrolling) { enrolling = false; submit("/api/enroll_object", { x, y, confirm_normal: true }); }
  else if (maxSteps.reportValidity() && flowSteps.reportValidity()) {
    submit("/api/pick", { x, y, max_steps: maxSteps.valueAsNumber, flow_steps: flowSteps.valueAsNumber });
  }
}

enroll.addEventListener("click", () => { enrolling = !enrolling; updateControls(); });
area.addEventListener("click", (event) => {
  if (!cameras.overhead.complete || !cameras.overhead.naturalWidth) return;
  const rect = cameras.overhead.getBoundingClientRect();
  pick((event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
});

setup.addEventListener("submit", event => {
  event.preventDefault();
  submit("/api/reset", { seed: seed.valueAsNumber, count: Number(count.value), mixed_bricks: mixedBricks.checked });
});
count.addEventListener("change", () => setup.requestSubmit());
mixedBricks.addEventListener("change", () => setup.requestSubmit());
randomize.addEventListener("click", () => submit("/api/randomize", { count: Number(count.value), mixed_bricks: mixedBricks.checked }));
exportTrials.addEventListener("click", () => {
  const columns = ["seed", "count", "target", "label", "outcome", "lift_mm", "reason", "kind", "mixed_bricks", "max_steps", "flow_steps"];
  const escapeCell = value => `"${String(value).replaceAll('"', '""')}"`;
  const lines = [columns.join(","), ...state.trials.map(trial => columns.map(key => escapeCell(trial[key])).join(","))];
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "so101-pick-trials.csv";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});
poll();
