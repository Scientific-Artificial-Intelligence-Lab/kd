// Search step: choose how derivatives are taken, the discovery methods and the
// coefficient stage, then the seeds and parameters, run kd's pre-launch check and
// queue one fit job per method, mode and seed.
//
// Data: GET /capabilities (forms from kd.instrument_schemas), GET /system
// (default memory cap, queue), GET /datasets/{id} and /datasets/{id}/preview
// (kd's applicability of every mode), POST /preflight, POST /jobs.
// Edit and rerun: #/search?clone=<run_id> reads GET /runs/{id} and submits the
// configuration of that run through POST /runs/{id}/clone.
//
// Only kd's own word blocks: a mode whose declaration refuses the data, a mode
// that declares a sketch clause unsupported, and a refusal of the pre-launch
// check. Availability findings and memory headroom are warnings.

import { ApiError, JOBS_READ, SYSTEM_READ, get, post, store } from "./api.js";
import { derivativePreview } from "./derivative-preview.js";
import { givenParameters } from "./run.js";
import { searchQueue } from "./search-queue.js";
import {
  COEFFICIENT_LABEL,
  button,
  derivativesLabel,
  emptyState,
  errorState,
  frag,
  fmtBytes,
  h,
  href,
  linkButton,
  loadingState,
  machineMemory,
  methodName,
  pageHead,
  panel,
  parseSeeds,
  schemaForm,
  smoothingText,
  table,
  toast,
  warningBlock,
  wholeNumberInput,
} from "./ui.js";
import { denoiseOf, formOfRun, lowpassAxes, preparedForm, preprocessingOf, saveForm, savgolOf, smoothingRefusals, weakFormRefusal } from "./workflow.js";

const GIB = 1024 ** 3;
/** kdui.settings.Settings.hard_slack_seconds, the default hard limit's margin over the time budget. */
const HARD_SLACK_MINUTES = 2;
const SET = "<set>"; // applicability placeholder: the mode needs a value here
const SKETCH_CLAUSES = ["fixed_terms", "anchors", "hole_count", "derivative_order", "operator_set", "field_axis_set"];
const COEFFICIENT_STAGE = [
  ["least_squares", "least squares", null],
  ["weak", "weak form", "on the data as loaded"],
];

let S = null; // page state; null when unmounted

/** Replace the children of el; null children are skipped. */
const fill = (el, ...children) => el.replaceChildren(frag(...children));

// ---------------------------------------------------------------------------
// Mount

export async function mount(container, params) {
  fill(container, loadingState("Reading KD's algorithms and the dataset"));
  try {
    await load(container, params);
  } catch (err) {
    if (!(err instanceof ApiError)) throw err;
    if (!container.isConnected) return;
    const what = params.clone ? `Run ${params.clone} or its dataset could not be read.` : "The chosen dataset or KD's algorithm list could not be read.";
    fill(container, pageHead({ title: "Search" }), errorState(err, { title: what, retry: () => mount(container, params) }), h("p", { class: "note" }, "Choose the dataset again on the ", h("a", { href: href("data") }, "Data"), " page if it was removed."));
  }
}

async function load(container, params) {
  const clone = params.clone ? await get(`/runs/${encodeURIComponent(params.clone)}`) : null;
  const datasetId = clone?.dataset_id ?? store.get("dataset")?.dataset_id ?? null;
  if (!datasetId) {
    fill(container, 
      pageHead({ title: "Search", sub: "Choose algorithms, modes, seeds and parameters, and queue the runs." }),
      emptyState(clone ? `Run ${clone.run_id} names no registered dataset. Choose the data it was fitted on first.` : "No dataset is chosen yet. Search runs on the dataset chosen in step 1.", linkButton("Choose data", href("data"), { kind: "primary" })),
    );
    return;
  }
  const [caps, system, dataset] = await Promise.all([get("/capabilities"), get("/system"), get(`/datasets/${encodeURIComponent(datasetId)}`)]);
  if (!container.isConnected) return;
  if (!caps.snapshot) {
    fill(container, pageHead({ title: "Search" }), emptyState("KD's algorithm list has not been read yet.", button("Read it now", { kind: "primary", onClick: async () => { await post("/capabilities/refresh"); if (container.isConnected) await mount(container, params); } })));
    return;
  }
  let preview = null;
  let previewError = null;
  try {
    preview = await get(`/datasets/${encodeURIComponent(datasetId)}/preview`);
  } catch (err) {
    if (!(err instanceof ApiError)) throw err;
    previewError = err;
  }
  if (!container.isConnected) return;
  S = newState(container, { clone, caps: caps.snapshot, system, dataset, preview, previewError });
  render();
  // The queue tables follow the tray's reading of the jobs, the queues and the
  // memory, not the one taken when the page opened.
  const self = S;
  self.listen(SYSTEM_READ, (event) => {
    const before = systemShown(self.system);
    self.system = event.detail;
    if (systemShown(self.system) === before) return;
    renderQueue();
    renderMachine();
  });
  self.listen(JOBS_READ, (event) => self.queue.update(event.detail));
  self.queue.update((await get("/jobs", { limit: 200 })).jobs);
}

/** The parts of SystemInfo the queue table and its warnings show. */
const systemShown = (system) =>
  JSON.stringify([system.queues, fmtBytes(system.memory.admissible_bytes), fmtBytes(system.memory.default_fit_cap_bytes)]);

export function unmount() {
  if (!S) return;
  S.stop.abort();
  if (S.preview) S.preview.dispose();
  S = null;
}

function newState(container, { clone, caps, system, dataset, preview, previewError }) {
  const request = clone?.request ?? null;
  const report = preview?.report ?? { axes: [], fields: [], topology: null };
  const coefficients = request ? request.coefficients : clone ? "least_squares" : store.get("search.coefficients", "least_squares");
  const stop = new AbortController();
  const state = {
    container,
    clone,
    caps,
    system,
    dataset,
    report,
    applicability: new Map((preview?.applicability ?? []).map((a) => [`${a.algorithm}/${a.mode}`, a])),
    previewError,
    form: preparedForm(dataset.dataset_id, report), // stage 1 as the Prepare page edits it
    prep: null, // what the requests take from stage 1
    methods: new Set(), // algorithms chosen in stage 2, also those stage 1 leaves without a mode
    selected: new Set(), // "algorithm/mode" keys of the runs
    coefficients: preview && weakFormRefusal(report) ? "least_squares" : coefficients,
    seedsText: request ? request.seeds.join(", ") : store.get("search.seeds", "0"),
    sketchText: request?.sketch ? JSON.stringify(request.sketch, null, 1) : "",
    configs: new Map(), // key -> config (form and limits), kept while the page lives
    checks: new Map(), // key -> { sig, result | error }
    cloneKey: null,
    el: {},
    stop,
    listen: (name, fn) => window.addEventListener(name, fn, { signal: stop.signal }),
  };
  if (clone) {
    const mode = request?.mode ?? firstAcceptedMode(state, clone.algorithm);
    state.cloneKey = mode ? `${clone.algorithm}/${mode}` : null;
    if (mode) state.selected.add(state.cloneKey);
    state.methods.add(clone.algorithm);
    state.prep = {
      preprocessing: request?.preprocessing ?? { smoothing: null },
      savgol: request?.params?.savgol_window ?? 0,
      denoise: request?.params?.denoise ?? true,
      derivatives: request?.params?.derivatives ?? modeInfo(state, state.cloneKey)?.provider_kind ?? "finite_diff",
      alsoRaw: false,
    };
    state.form = formOfRun(report, state.prep.preprocessing, state.prep.derivatives, state.prep.denoise);
    return state;
  }
  state.prep = prepOf(state.form);
  for (const algorithm of store.get("search.methods", [])) state.methods.add(algorithm);
  // The modes stored with these derivatives, unless Prepare changed them since.
  const kept = store.get("search.derivatives") === state.prep.derivatives ? store.get("search.selection", []) : null;
  if (kept) state.selected = new Set(kept);
  else selectModes(state);
  return state;
}

/** What a fit request takes from the stage 1 form. */
const prepOf = (form) => ({ preprocessing: preprocessingOf(form), savgol: savgolOf(form), denoise: denoiseOf(form), derivatives: form.derivatives, alsoRaw: form.kind !== "none" && form.alsoRaw });

function modeInfo(state, key) {
  if (!key) return null;
  const [algorithm, name] = key.split("/");
  return state.caps.algorithms.find((a) => a.algorithm === algorithm)?.modes.find((m) => m.name === name) ?? null;
}

function firstAcceptedMode(state, algorithm) {
  const info = state.caps.algorithms.find((a) => a.algorithm === algorithm);
  return info?.modes.find((m) => modeBlock(state, info, m) === null)?.name ?? null;
}

// ---------------------------------------------------------------------------
// Layout

function render() {
  const el = S.el;
  el.checkTop = button("Check settings", { small: true, onClick: checkAll });
  el.queueTop = button("Queue runs", { kind: "primary", onClick: submitAll });
  el.derivatives = h("ul", { class: "stage-opts", role: "radiogroup", "aria-label": "Derivatives" });
  el.methods = h("div", { class: "chips", role: "group", "aria-label": "Discovery methods" });
  el.methodsNote = h("div");
  el.coefficients = h("ul", { class: "stage-opts", role: "radiogroup", "aria-label": "Coefficients" });
  el.algos = h("div", { class: "algo-list" });
  el.machine = h("div");
  el.configs = h("div", { class: "stack" });
  el.limits = h("div");
  el.sketchTable = h("div");
  el.queue = h("div");
  el.checksOut = h("div", { class: "checks" });
  el.summary = h("div", { class: "txt" });
  el.checkBottom = button("Check settings", { onClick: checkAll });
  el.queueBottom = button("Queue runs", { kind: "primary", onClick: submitAll });
  el.accepted = h("div");
  S.queue = searchQueue({ datasetId: S.dataset.dataset_id, snapshot: S.caps });
  S.preview = S.report.topology === "grid" ? derivativePreview({ datasetId: S.dataset.dataset_id, report: S.report }) : null;

  fill(S.container, 
    pageHead({ title: "Search", sub: subLine(), crumbs: S.clone ? [["Run " + S.clone.run_id, href("result", S.clone.run_id)], ["Edit and rerun", null]] : null }),
    warningBlock(S.previewError ? [`KD's applicability of the modes could not be read, so no mode is greyed for this data: ${S.previewError.message}`] : []),
    S.clone ? cloneNote() : null,
    h(
      "div",
      { class: "split search-split" },
      h("div", { class: "stack" }, workflowPanel(), h("div", { class: "narrow-only" }, panel({ title: "This machine" }, el.machine))),
      h(
        "div",
        { class: "stack" },
        S.queue.element,
        S.preview ? S.preview.element : null,
        el.accepted,
        el.configs,
        panel({ title: "Limits and recording", meta: "applied to each run" }, el.limits),
        sketchPanel(),
        panel({ title: "Runs to queue", meta: "one job per method, mode and seed" }, el.queue, el.checksOut),
        h("div", { class: "summary-bar" }, el.summary, el.checkBottom, el.queueBottom),
      ),
    ),
  );
  renderMachine();
  update({ structure: true });
}

/** The memory of this machine, for windows without the run tray. */
function renderMachine() {
  const fit = S.system.queues.find((q) => q.queue === "fit");
  fill(S.el.machine, machineMemory(S.system.memory, { jobsAtATime: fit ? fit.slots : null }));
}

function subLine() {
  const d = S.dataset;
  return h("span", null, "Data: ", h("span", { class: "mono" }, d.label), d.reference_available ? `. Reference equation: ${d.reference_shown ? "shown" : "hidden"}.` : ".");
}

function cloneNote() {
  const run = S.clone;
  return h(
    "p",
    { class: "note clone-note" },
    `Settings from run ${run.run_id} (${run.algorithm}, seed ${run.seed ?? "n/a"}). The new runs start from scratch; `,
    run.request ? "the form holds that run's request." : "that run was not started here, so the form holds the parameters of its sealed record.",
  );
}

/** Re-render what depends on the workflow, the seeds, the forms and the limits. */
function update({ structure = false } = {}) {
  if (!S) return;
  if (structure) {
    renderStages();
    renderAlgos();
    renderConfigs();
    renderLimits();
    renderSketchTable();
    if (S.preview) S.preview.update(S.prep);
    if (!S.clone) {
      store.set("search.selection", [...S.selected]);
      store.set("search.methods", [...S.methods]);
      store.set("search.derivatives", S.prep.derivatives);
    }
  }
  renderQueue();
}

// ---------------------------------------------------------------------------
// Workflow: the three stages

function workflowPanel() {
  const { el } = S;
  const stage = (n, title, ...body) => h("div", { class: "stage" }, h("h3", null, h("span", { class: "n" }, String(n)), title), body);
  return h(
    "section",
    { class: "panel workflow", "aria-label": "Workflow" },
    h("header", null, h("h2", null, "Workflow"), h("span", { class: "meta" }, "each stage chosen separately")),
    stage(1, "Derivatives", el.derivatives),
    stage(2, "Discovery methods", el.methods, el.methodsNote),
    stage(3, "Coefficients", el.coefficients),
    seedsRow(),
    h("div", { class: "actions go" }, el.queueTop, el.checkTop),
    h("details", { class: "algos", open: Boolean(S.clone) }, h("summary", null, "Modes of each method"), h("p", { class: "note" }, "A method runs in its mode for the chosen derivatives; other modes can be ticked here. A mode is greyed when KD's declaration refuses this data or the Sketch, with KD's reason."), el.algos),
  );
}

/** Which row of stage 1 the current choice is; "kept" for what only Prepare or the
 *  edited run can set. */
function derivativeStage({ preprocessing, savgol, derivatives }) {
  const { smoothing } = preprocessing;
  if (savgol || (smoothing && (smoothing.method !== "lowpass" || derivatives === "autograd"))) return "kept";
  if (smoothing) return "lowpass";
  return derivatives === "autograd" ? "network" : "fd";
}

function stageOption(group, { id, label, value = null, why = null, checked, onSelect, more = null }) {
  const radio = h("input", { type: "radio", name: `stage-${group}`, checked, disabled: why !== null });
  radio.addEventListener("change", onSelect);
  return h(
    "li",
    { class: [checked ? "on" : null, why ? "off" : null].filter(Boolean).join(" ") || null, "data-id": id },
    h("label", null, radio, h("span", null, label), value ? h("span", { class: "v" }, value) : null),
    why ? h("span", { class: "why" }, why) : null,
    checked ? more : null,
  );
}

function renderStages() {
  const current = derivativeStage(S.prep);
  const refusal = S.previewError ? "KD's report on this data could not be read." : smoothingRefusals(S.report, S.dataset.label).lowpass;
  const modes = Object.values(S.form.modes);
  const option = (id, rest) => stageOption("derivatives", { id, checked: current === id, onSelect: () => chooseDerivatives(id), ...rest });
  fill(
    S.el.derivatives,
    option("fd", { label: "finite differences", value: S.prep.denoise ? "noise removed if found" : "data as loaded" }),
    option("lowpass", { label: "low-pass + finite differences", value: modes.length ? `${modes.join(", ")} mode${modes.length === 1 && modes[0] === 1 ? "" : "s"}` : null, why: refusal, more: refusal ? null : lowpassKnobs() }),
    option("network", { label: "network surrogate + autograd" }),
    current === "kept"
      ? stageOption("derivatives", { id: "kept", checked: true, label: [derivativesLabel(S.prep.derivatives, S.prep.preprocessing.smoothing, S.prep.savgol), h("span", { class: "sub" }, smoothingText(S.prep.preprocessing.smoothing, S.prep.savgol))], value: S.clone ? "as in the run" : "from Prepare" })
      : null,
    S.prep.alsoRaw ? h("li", { class: "aside" }, "Each run is queued again on the data as loaded (", h("a", { href: href("prepare") }, "Prepare"), ").") : null,
  );
  renderMethods();
  const weakRefusal = S.previewError ? null : weakFormRefusal(S.report);
  fill(
    S.el.coefficients,
    COEFFICIENT_STAGE.map(([id, label, value]) =>
      stageOption("coefficients", {
        id,
        label,
        value,
        why: id === "weak" ? weakRefusal : null,
        checked: S.coefficients === id,
        onSelect: () => {
          S.coefficients = id;
          if (!S.clone) store.set("search.coefficients", id);
          update({ structure: true });
        },
        more: id === "weak" ? h("span", { class: "more" }, "After the search KD refits the terms it found by the weak form, which takes no derivative of the data. An equation outside its class keeps the coefficients of the search.") : null,
      }),
    ),
  );
}

function lowpassKnobs() {
  const knob = (label, value, set, after = null) => h("label", null, label, " ", wholeNumberInput(value, (v) => { set(v); applyForm(); }, label), after);
  return h(
    "div",
    { class: "more knobs" },
    lowpassAxes(S.report).filter((a) => a.name in S.form.modes).map((a) => knob(`modes along ${a.name}`, S.form.modes[a.name], (v) => { S.form.modes[a.name] = v; }, ` of ${a.n}`)),
    knob(`smoothing window along ${S.report.lhs_axis}`, S.form.timeWindow, (v) => { S.form.timeWindow = v; }, ", 0 is off"),
  );
}

function chooseDerivatives(id) {
  S.form.kind = id === "lowpass" ? "lowpass" : S.form.kind === "none" ? "none" : "auto";
  S.form.derivatives = id === "network" ? "autograd" : "finite_diff";
  applyForm();
}

/** Take the stage 1 form over into the requests, the modes and the store. */
function applyForm() {
  const before = S.prep.derivatives;
  S.prep = prepOf(S.form);
  if (!S.clone) saveForm(S.dataset.dataset_id, S.form);
  if (S.prep.derivatives !== before) selectModes(S);
  // A configuration carries the derivative method and the window of stage 1.
  for (const [key, cfg] of S.configs) S.configs.set(key, makeConfig(key, cfg));
  update({ structure: true });
}

/** The mode in which an algorithm runs with the derivatives of stage 1, or why it has none. */
function modeFor(state, info) {
  const open = info.modes.filter((m) => modeBlock(state, info, m) === null);
  if (!open.length) return { mode: null, why: modeBlock(state, info, info.modes[0]) };
  const usable = open.filter((m) => pythonNeeds(info, m).length === 0);
  const { derivatives } = state.prep;
  const mode = usable.find((m) => m.provider_kind === derivatives) ?? (derivatives === "autograd" ? null : usable[0]) ?? null;
  if (mode) return { mode, why: null };
  const python = open.find((m) => m.provider_kind === derivatives);
  const name = methodName(info.algorithm);
  return { mode: null, why: python ? `${name} with the network surrogate needs ${pythonNeeds(info, python).join(", ")}, which can be set from Python only.` : `${name} takes its derivatives by finite differences.` };
}

/** Parameters a mode needs that no form can give. */
function pythonNeeds(info, mode) {
  const formless = new Set(info.fields.filter((f) => f.settable_from === "python" || f.json_kind === null).map((f) => f.facade_param || f.name));
  return mode.required_params.filter((p) => formless.has(p));
}

/** Give every chosen algorithm its mode for the derivatives of stage 1. */
function selectModes(state) {
  state.selected = new Set();
  for (const info of state.caps.algorithms) {
    const { mode } = modeFor(state, info);
    if (state.methods.has(info.algorithm) && mode) state.selected.add(`${info.algorithm}/${mode.name}`);
  }
}

const keysOf = (algorithm) => [...S.selected].filter((k) => k.startsWith(`${algorithm}/`));

function renderMethods() {
  const chips = S.caps.algorithms.map((info) => {
    const { algorithm } = info;
    const on = keysOf(algorithm).length > 0;
    const { mode, why } = modeFor(S, info);
    const chip = h("button", { type: "button", class: on ? "chip on" : "chip", "aria-pressed": String(on), disabled: !on && !mode, title: why ?? info.summary }, methodName(algorithm));
    chip.addEventListener("click", () => {
      if (on) S.methods.delete(algorithm);
      else S.methods.add(algorithm);
      for (const key of keysOf(algorithm)) S.selected.delete(key);
      if (!on) S.selected.add(`${algorithm}/${mode.name}`);
      update({ structure: true });
    });
    return chip;
  });
  fill(S.el.methods, chips);
  const left = S.caps.algorithms.filter((info) => S.methods.has(info.algorithm) && !keysOf(info.algorithm).length);
  fill(S.el.methodsNote, left.map((info) => h("p", { class: "why" }, `Left out: ${modeFor(S, info).why ?? methodName(info.algorithm)}`)));
}

// ---------------------------------------------------------------------------
// Algorithm and mode list

/** Why kd refuses this mode here, or null. */
function modeBlock(state, info, mode) {
  const a = state.applicability.get(`${info.algorithm}/${mode.name}`);
  if (a && !a.accepts) return a.reason ?? "KD's declaration refuses this data.";
  if (!a && !state.previewError && !mode.selectable_from_data) return "This mode is not selectable from input data.";
  const used = sketchClauses(state).used;
  const refused = used.filter((c) => mode.sketch[c] === "unsupported");
  if (refused.length) return `The Sketch uses ${refused.join(", ")}, which this mode declares unsupported.`;
  return null;
}

function renderAlgos() {
  const items = S.caps.algorithms.map((info) => {
    const modes = info.modes.map((mode) => {
      const key = `${info.algorithm}/${mode.name}`;
      const block = modeBlock(S, info, mode);
      const box = h("input", { type: "checkbox", checked: S.selected.has(key) && !block, disabled: block !== null, "aria-label": `${methodName(info.algorithm)} ${mode.name}` });
      box.addEventListener("change", () => {
        if (box.checked) S.selected.add(key);
        else S.selected.delete(key);
        if (keysOf(info.algorithm).length) S.methods.add(info.algorithm);
        else S.methods.delete(info.algorithm);
        update({ structure: true });
      });
      return h("label", { class: block ? "mode off" : "mode" }, box, h("span", null, h("span", { class: "mono" }, mode.name), block ? h("span", { class: "why" }, block) : null));
    });
    return h(
      "div",
      { class: "alg" },
      h("div", { class: "name" }, h("b", null, methodName(info.algorithm)), h("span", { class: "meta" }, `${info.cost_class}, ${info.score_kind} (${info.score_direction})`)),
      info.warnings.length ? h("ul", { class: "alg-warn" }, info.warnings.map((w) => h("li", null, w))) : null,
      h("div", { class: "modes" }, modes),
    );
  });
  fill(S.el.algos, ...items);
}

/** Selected keys that kd does not refuse, in the order of the capability list. */
function activeKeys() {
  const keys = [];
  for (const info of S.caps.algorithms) {
    for (const mode of info.modes) {
      const key = `${info.algorithm}/${mode.name}`;
      if (S.selected.has(key) && modeBlock(S, info, mode) === null) keys.push(key);
    }
  }
  return keys;
}

function lookup(key) {
  const [algorithm, modeName] = key.split("/");
  const info = S.caps.algorithms.find((a) => a.algorithm === algorithm);
  return { info, mode: info.modes.find((m) => m.name === modeName) };
}

// ---------------------------------------------------------------------------
// Seeds

function seedsRow() {
  const input = h("input", { type: "text", value: S.seedsText, class: "seeds-input", "aria-label": "Seeds" });
  S.el.seedsNote = h("span", { class: "note" });
  input.addEventListener("input", () => {
    S.seedsText = input.value;
    if (!S.clone) store.set("search.seeds", input.value);
    update();
  });
  return h("div", { class: "seeds-row" }, h("label", null, "Seeds ", input), S.el.seedsNote);
}

function seeds() {
  try {
    return { seeds: parseSeeds(S.seedsText), error: null };
  } catch (err) {
    return { seeds: [], error: err.message };
  }
}

// ---------------------------------------------------------------------------
// Parameter panels, one per selected algorithm and mode

/** Form fields: the schema's fields without seed and derivatives (set by the
 *  seed list and the mode), plus kd.Model keywords that are not config fields. */
export function formFields(info) {
  const key = (f) => f.facade_param || f.name;
  const fields = info.fields.filter((f) => !["seed", "derivatives"].includes(key(f)));
  const taken = new Set(fields.map(key));
  const extra = [];
  for (const p of info.facade_params) {
    if (taken.has(p.name) || !["max_iterations", "answer_selection"].includes(p.effect)) continue;
    const budget = p.effect === "max_iterations";
    extra.push({
      name: p.name,
      json_kind: p.kind,
      default: p.default,
      literal_values: p.literal_values,
      nullable: false,
      required: false,
      settable_from: "facade",
      facade_param: null,
      resume_tier: budget ? "resume_safe" : "not declared",
      knob: budget,
      description: budget ? `Iteration budget in ${info.segmentation.unit} (kd.Model keyword).` : `kd.Model keyword (${p.effect.replace("_", " ")}).`,
      object_fields: null,
    });
  }
  return [...extra, ...fields];
}

/** Parameters the mode and the Prepare step fix: they select the mode or carry
 *  the derivative method, the Savitzky-Golay window and denoise=false. */
function fixedParams(info, mode) {
  const a = S.applicability.get(`${info.algorithm}/${mode.name}`);
  const fixed = { ...mode.selected_by, ...(a?.params ?? {}) };
  for (const [k, v] of Object.entries(fixed)) if (v === SET) delete fixed[k];
  const facade = new Set(info.facade_params.map((p) => p.name));
  if (facade.has("derivatives") && S.prep.derivatives && mode.derivative_providers.includes(S.prep.derivatives)) fixed.derivatives = S.prep.derivatives;
  if (facade.has("savgol_window") && S.prep.savgol) fixed.savgol_window = S.prep.savgol;
  if (mode.denoise_input && !S.prep.denoise) fixed.denoise = false;
  return fixed;
}

/** The configuration of one mode; `previous` keeps what was entered before a
 *  change of stage 1, which sets the Savitzky-Golay window and denoise itself. */
function makeConfig(key, previous = null) {
  const { info, mode } = lookup(key);
  const request = S.clone?.request;
  const given = S.clone && S.clone.algorithm === info.algorithm ? givenParameters(S.clone, info) : {};
  const { savgol_window, denoise, ...initial } = previous ? previous.form.changes() : given;
  const fixed = fixedParams(info, mode);
  const form = schemaForm(formFields(info), { values: initial, mode });
  for (const tr of form.element.querySelectorAll("tr")) {
    const name = tr.querySelector("td.name")?.textContent;
    if (name in fixed) {
      tr.classList.add("off");
      tr.querySelectorAll("input, select, textarea").forEach((c) => (c.disabled = true));
      tr.querySelector("td.desc").prepend(h("span", { class: "fixed-by" }, "Set by the mode. "));
    }
  }
  form.onChange(() => update());
  const limits = previous ? previous.limits : {
    capGiB: request?.memory_cap_bytes ? request.memory_cap_bytes / GIB : null,
    maxMinutes: request?.max_seconds ? request.max_seconds / 60 : null,
    hardMinutes: request?.hard_seconds ? request.hard_seconds / 60 : null,
    checkpointEvery: request?.checkpoint_every ?? null,
    device: request?.device ?? "cpu",
  };
  return { key, info, mode, fixed, form, limits, isClone: key === S.cloneKey, panel: configPanel(info, mode, fixed, form, previous !== null && previous.panel.querySelector("details").open) };
}

function configPanel(info, mode, fixed, form, open) {
  const a = S.applicability.get(`${info.algorithm}/${mode.name}`);
  const needs = [...new Set([...mode.required_params, ...Object.entries(a?.params ?? {}).filter(([, v]) => v === SET).map(([k]) => k)])].filter((k) => !(k in mode.default_overrides));
  const pythonOnly = new Set(info.fields.filter((f) => f.settable_from === "python" || f.json_kind === null).map((f) => f.facade_param || f.name));
  const generations = info.facade_params.find((p) => p.name === "generations");
  const group = mode.overrides_as_group ? Object.keys(mode.default_overrides) : [];
  const facts = [
    h("span", null, "Native score ", h("b", null, info.score_kind), info.score_direction === "min" ? ", lower is better" : ", higher is better"),
    h("span", null, "Cost ", h("b", null, info.cost_class)),
    h("span", null, "Derivatives ", h("b", null, fixed.derivatives ?? mode.provider_kind ?? "none")),
    info.one_shot ? h("span", null, "One-shot fit") : h("span", null, "Progress unit ", h("b", null, info.segmentation.unit)),
    fixed.savgol_window ? h("span", null, "Savitzky-Golay window ", h("b", null, fixed.savgol_window)) : null,
  ];
  const notes = [
    h("p", { class: "note" }, info.summary, generations?.effect === "unused" ? [" ", h("code", null, "generations"), " is not used by this algorithm."] : null),
    mode.description ? h("p", { class: "note" }, `Mode ${mode.name}: ${mode.description}`) : null,
    mode.derivative_providers.length && !mode.derivative_providers.includes(S.prep.derivatives)
      ? h("p", { class: "note" }, `Stage 1 asks for ${S.prep.derivatives}; this mode takes derivatives by ${mode.derivative_providers.join(" or ")}, so it uses ${fixed.derivatives ?? mode.provider_kind}.`)
      : null,
    mode.provider_kind === "autograd" && ["fd", "network"].includes(derivativeStage(S.prep))
      ? h("p", { class: "note" }, "KD does not denoise before a network surrogate: this mode trains its network on the field as loaded.")
      : null,
    needs.length ? h("p", { class: "note" }, "This mode needs ", needs.map((n, i) => [i ? ", " : null, h("code", null, n), pythonOnly.has(n) ? " (set from Python only)" : null]), ".") : null,
    group.length ? h("p", { class: "note" }, "This mode has defaults of its own for ", group.map((n, i) => [i ? ", " : null, h("code", null, n)]), ". They apply together: entering one of these parameters returns the others to KD's general defaults, shown in the table.") : null,
    Object.keys(mode.refused_fields).length ? h("p", { class: "note" }, "This mode refuses a changed value of ", Object.keys(mode.refused_fields).map((n, i) => [i ? ", " : null, h("code", null, n)]), ".") : null,
  ];
  const warn = h("div", { class: "cfg-warn" });
  const el = h(
    "section",
    { class: "panel cfg" },
    h("div", { class: "algo-head" }, h("h2", null, methodName(info.algorithm), " ", h("span", { class: "mono mode-name" }, `${mode.name} mode`)), h("div", { class: "facts" }, facts)),
    warn,
    h("details", { open: open || needs.length > 0 || S.clone !== null }, h("summary", null, "Parameters"), h("div", { class: "cfg-notes" }, notes), form.element),
  );
  el.warn = warn;
  return el;
}

function renderConfigs() {
  const keys = activeKeys();
  for (const key of keys) if (!S.configs.has(key)) S.configs.set(key, makeConfig(key));
  fill(S.el.configs, ...keys.map((k) => S.configs.get(k).panel));
  if (!keys.length) fill(S.el.configs, panel({ title: "Parameters" }, h("p", { class: "empty" }, "Choose at least one discovery method on the left. Each gets its own parameter table here.")));
}

/** params of FitRequest: the changed form values and the fixed ones. */
function paramsOf(cfg) {
  return { ...cfg.form.changes(), ...cfg.fixed };
}

function refusedChanges(cfg) {
  const changed = cfg.form.changes();
  return Object.keys(cfg.mode.refused_fields).filter((k) => k in changed);
}

// ---------------------------------------------------------------------------
// Limits and recording

function renderLimits() {
  const cfgs = activeKeys().map((k) => S.configs.get(k));
  if (!cfgs.length) {
    fill(S.el.limits, h("p", { class: "empty" }, "The limits of each selected mode appear here."));
    return;
  }
  const mem = S.system.memory;
  const env = S.caps.environment;
  const head = h("thead", null, h("tr", null, h("th", null, "Setting"), cfgs.map((c) => h("th", null, `${methodName(c.info.algorithm)}, ${c.mode.name}`)), h("th", null, "What happens")));
  const row = (label, cell, desc) => h("tr", null, h("td", null, label), cfgs.map((c) => h("td", null, cell(c))), h("td", { class: "desc" }, desc));
  const number = (c, prop, { placeholder, disabled, unit }) => {
    const input = h("input", { type: "text", class: "num", inputmode: "decimal", value: c.limits[prop] ?? "", placeholder, disabled, "aria-label": `${prop} ${c.key}` });
    input.addEventListener("input", () => {
      c.limits[prop] = input.value.trim() === "" ? null : Number(input.value);
      update();
    });
    return [input, " ", unit];
  };
  const gpus = env.gpus.map((g) => ({ value: `cuda:${g.index}`, label: `cuda:${g.index} (${g.name})` }));
  const device = (c) => {
    const select = h("select", { "aria-label": `device ${c.key}` }, [{ value: "cpu", label: "cpu" }, ...gpus].map((o) => h("option", { value: o.value, selected: c.limits.device === o.value }, o.label)));
    select.addEventListener("change", () => {
      c.limits.device = select.value;
      update();
    });
    return select;
  };
  const body = h(
    "tbody",
    null,
    row("Memory cap", (c) => number(c, "capGiB", { placeholder: (mem.default_fit_cap_bytes / GIB).toFixed(1), unit: "GiB" }), `The run is ended when its processes use more than the cap; other applications are not affected. Empty takes the default that fits this machine now, ${fmtBytes(mem.default_fit_cap_bytes)}.`),
    row("Time budget", (c) => number(c, "maxMinutes", { placeholder: c.info.one_shot ? "n/a" : "none", disabled: c.info.one_shot, unit: "min" }), ["KD's soft budget (", h("code", null, "max_seconds"), "): the run stops at the end of an iteration and its result is sealed normally. A one-shot fit has no iterations, so the budget does not apply."]),
    row("Hard time limit", (c) => number(c, "hardMinutes", { placeholder: "auto", unit: "min" }), `The supervisor ends the run's processes when this time has passed since it started. No equation is sealed; the checkpoints written so far stay. Empty: the time budget plus ${HARD_SLACK_MINUTES} min, or no limit without a time budget.`),
    row("Checkpoints", (c) => (c.info.one_shot ? h("span", { class: "note" }, "not available") : number(c, "checkpointEvery", { placeholder: "default", unit: c.info.segmentation.unit })), "Iterations between checkpoints; empty takes the server's default. Needed to resume after a stop or a machine restart. A one-shot fit cannot resume."),
    row("Device", device, env.cuda_available ? "Where the fit computes." : "No CUDA device was found; fits run on the CPU."),
    h("tr", null, h("td", null, "Machine"), h("td", { colspan: cfgs.length }, h("select", { disabled: true }, h("option", null, "this machine"))), h("td", { class: "desc" }, "Runs and their files stay on this machine.")),
  );
  S.el.limitsWarn = h("div");
  fill(S.el.limits, 
    env.memory_cap_kind === "sampled" ? warningBlock([`The cap is enforced by sampling the run's memory, so a run can pass it briefly before it is ended. ${env.memory_cap_reason ?? ""}`.trim()]) : null,
    h("div", { class: "tablebox" }, h("table", { class: "t params limits" }, head, body)),
    S.el.limitsWarn,
  );
}

function capBytes(cfg) {
  const giB = cfg.limits.capGiB;
  return giB === null || !Number.isFinite(giB) || giB <= 0 ? null : Math.round(giB * GIB);
}

const labelOf = (cfg) => `${methodName(cfg.info.algorithm)}, ${cfg.mode.name}`;

function limitProblems(cfg) {
  const out = [];
  const bad = (v) => v !== null && (!Number.isFinite(v) || v <= 0);
  if (bad(cfg.limits.capGiB)) out.push(`${labelOf(cfg)}: the memory cap must be a positive number of GiB.`);
  if (bad(cfg.limits.maxMinutes)) out.push(`${labelOf(cfg)}: the time budget must be a positive number of minutes.`);
  if (bad(cfg.limits.hardMinutes)) out.push(`${labelOf(cfg)}: the hard time limit must be a positive number of minutes.`);
  if (bad(cfg.limits.checkpointEvery) || (cfg.limits.checkpointEvery !== null && !Number.isInteger(cfg.limits.checkpointEvery))) out.push(`${labelOf(cfg)}: checkpoints need a whole number of ${cfg.info.segmentation.unit}.`);
  return out;
}

// ---------------------------------------------------------------------------
// Sketch

function sketchPanel() {
  const area = h("textarea", { class: "sketch-input mono", rows: 5, placeholder: '{"schema": "kd-sketch-v2", "pinned": [...], "anchored": [...], "holes": [...]}', "aria-label": "Sketch document" }, S.sketchText);
  S.el.sketchState = h("span");
  area.addEventListener("input", () => {
    S.sketchText = area.value;
    update({ structure: true });
  });
  return h(
    "section",
    { class: "panel" },
    h(
      "details",
      { open: S.sketchText !== "" },
      h("summary", null, "Sketch: terms known in advance ", S.el.sketchState),
      h("p", { class: "note", style: "margin:.4rem 0 .6rem" }, "A Sketch pins terms with fixed coefficients, requires anchor terms, or bounds the number of free terms. Paste a KD sketch document; KD checks it in the pre-launch check. How each selected mode enforces each kind of clause:"),
      S.el.sketchTable,
      h("p", { class: "note", style: "margin:.5rem 0" }, "A mode whose entry is ", h("code", null, "unsupported"), " is disabled in the list of modes as soon as the Sketch uses a clause of that kind."),
      area,
    ),
  );
}

/** The sketch document and the clause kinds it uses (the keys kd reads:
 *  pinned, anchored, holes and the constraints of the holes). */
function sketchClauses(state) {
  const text = state.sketchText.trim();
  if (!text) return { doc: null, used: [], error: null };
  let doc;
  try {
    doc = JSON.parse(text);
  } catch (err) {
    return { doc: null, used: [], error: `The Sketch is not valid JSON: ${err.message}` };
  }
  if (doc === null || typeof doc !== "object" || Array.isArray(doc)) return { doc: null, used: [], error: "The Sketch must be a JSON object." };
  const used = [];
  const holes = Array.isArray(doc.holes) ? doc.holes : [];
  const constraints = holes.map((hole) => hole?.constraint ?? {});
  if (Array.isArray(doc.pinned) && doc.pinned.length) used.push("fixed_terms");
  if (Array.isArray(doc.anchored) && doc.anchored.length) used.push("anchors");
  if (holes.length) used.push("hole_count");
  if (constraints.some((c) => c.max_deriv_order != null)) used.push("derivative_order");
  if (constraints.some((c) => c.operators != null)) used.push("operator_set");
  if (constraints.some((c) => c.fields != null || c.axes != null)) used.push("field_axis_set");
  return { doc, used, error: null };
}

function renderSketchTable() {
  const { used, error, doc } = sketchClauses(S);
  S.el.sketchState.textContent = error ? "(not readable)" : doc ? `(uses ${used.length ? used.join(", ") : "no clause"})` : "(none set)";
  const keys = S.caps.algorithms.flatMap((info) => info.modes.map((m) => `${info.algorithm}/${m.name}`)).filter((k) => S.selected.has(k));
  if (!keys.length) {
    fill(S.el.sketchTable, h("p", { class: "empty" }, "Select a mode to see how it enforces each clause."));
    return;
  }
  const columns = [{ label: "Clause", render: (c) => h("span", { class: used.includes(c) ? "used" : null }, c), className: "mono" }];
  for (const k of keys) {
    const { info, mode } = lookup(k);
    columns.push({ label: `${methodName(info.algorithm)}, ${mode.name}`, render: (c) => h("span", { class: mode.sketch[c] === "unsupported" ? "unsupported" : null }, mode.sketch[c]) });
  }
  fill(S.el.sketchTable, table(columns, SKETCH_CLAUSES, { className: "sk" }), error ? h("p", { class: "field-error" }, error) : null);
}

// ---------------------------------------------------------------------------
// Requests

function preflightRequest(cfg) {
  return {
    dataset_id: S.dataset.dataset_id,
    algorithm: cfg.info.algorithm,
    mode: cfg.mode.name,
    params: paramsOf(cfg),
    device: cfg.limits.device,
    preprocessing: S.prep.preprocessing,
    sketch: sketchClauses(S).doc,
    schema_digest: S.caps.schema_digest,
  };
}

function fitRequest(cfg, seedList) {
  const { dataset_id, algorithm, mode, params, device, preprocessing, sketch, schema_digest } = preflightRequest(cfg);
  return {
    kind: "fit",
    dataset_id,
    algorithm,
    mode,
    params,
    seeds: seedList,
    device,
    preprocessing,
    sketch,
    max_seconds: cfg.info.one_shot || cfg.limits.maxMinutes === null ? null : cfg.limits.maxMinutes * 60,
    hard_seconds: cfg.limits.hardMinutes === null ? null : cfg.limits.hardMinutes * 60,
    memory_cap_bytes: capBytes(cfg),
    checkpoint_every: cfg.info.one_shot ? null : cfg.limits.checkpointEvery,
    coefficients: S.coefficients,
    schema_digest,
    note: S.clone ? `edit and rerun of ${S.clone.run_id}` : null,
  };
}

/** Prepare's "also queue each run on the data as loaded" (not for edit and rerun). */
const alsoRaw = (cfg) => S.prep.alsoRaw && !cfg.isClone;

/** The same fit on the data as loaded: no smoothing, no Savitzky-Golay window and no
 *  denoising. */
function rawRequest(body, mode) {
  const params = { ...body.params };
  delete params.savgol_window;
  if (mode.denoise_input) params.denoise = false;
  return { ...body, params, preprocessing: { smoothing: null }, note: "on the data as loaded" };
}

/** What stops the request from being built at all (unreadable inputs). */
function inputProblems(cfgs) {
  const problems = [];
  const { error } = seeds();
  if (error) problems.push(`Seeds: ${error}`);
  const sketch = sketchClauses(S);
  if (sketch.error) problems.push(sketch.error);
  for (const cfg of cfgs) {
    for (const e of cfg.form.errors()) problems.push(`${labelOf(cfg)}: ${e.key}: ${e.message}`);
    problems.push(...limitProblems(cfg));
  }
  return problems;
}

/** Run kd's pre-launch check of every selected configuration as it is now; cached
 *  per request. Returns the configurations that kd refuses. */
async function preflightAll(cfgs) {
  const checks = await Promise.all(
    cfgs.map(async (cfg) => {
      const body = preflightRequest(cfg);
      const sig = JSON.stringify(body);
      const known = S.checks.get(cfg.key);
      if (known?.sig === sig) return known;
      const check = { sig, result: null, error: null };
      try {
        check.result = await post("/preflight", body);
      } catch (err) {
        if (!(err instanceof ApiError)) throw err;
        check.error = err;
      }
      S?.checks.set(cfg.key, check);
      return check;
    }),
  );
  return cfgs.filter((_, i) => checks[i].result?.ok === false);
}

async function checkAll() {
  const cfgs = activeKeys().map((k) => S.configs.get(k));
  const problems = inputProblems(cfgs);
  if (!cfgs.length) throw new Error("Choose at least one discovery method.");
  if (problems.length) throw new Error(problems[0]);
  const refused = await preflightAll(cfgs);
  if (!S) return;
  update();
  toast(refused.length ? `KD refuses ${refused.length} of ${cfgs.length} configurations; see "Runs to queue".` : `KD accepts ${cfgs.length === 1 ? "the configuration" : `all ${cfgs.length} configurations`}.`, refused.length ? "error" : null);
}

async function submitAll() {
  const cfgs = activeKeys().map((k) => S.configs.get(k));
  if (!cfgs.length) throw new Error("Choose at least one discovery method.");
  const problems = inputProblems(cfgs);
  if (problems.length) throw new Error(problems[0]);
  // The runs take the settings of the click: the check lasts seconds, and meanwhile
  // the form can change or another page be opened.
  const seedList = seeds().seeds;
  const requests = cfgs.map((cfg) => {
    const path = cfg.isClone ? `/runs/${encodeURIComponent(S.clone.run_id)}/clone` : "/jobs";
    const bodies = [fitRequest(cfg, seedList)];
    if (alsoRaw(cfg)) bodies.push(rawRequest(bodies[0], cfg.mode));
    return { cfg, path, bodies };
  });
  const refused = await preflightAll(cfgs);
  if (S) update();
  if (refused.length) throw new Error(`KD refuses ${refused.map(labelOf).join("; ")}. Nothing was queued.`);
  const accepted = [];
  const failed = [];
  for (const { cfg, path, bodies } of requests) {
    for (const body of bodies) {
      try {
        const answer = await post(path, body);
        accepted.push(...answer.jobs);
      } catch (err) {
        if (!(err instanceof ApiError)) throw err;
        failed.push({ cfg, err });
      }
    }
  }
  if (S) renderAccepted(accepted, failed);
  toast(failed.length ? `${accepted.length} runs queued; ${failed.length} configuration${failed.length === 1 ? "" : "s"} not queued.` : `${accepted.length} run${accepted.length === 1 ? "" : "s"} queued.`, failed.length ? "error" : null);
}

function renderAccepted(jobs, failed) {
  const rows = jobs.map((job) => ({ job }));
  fill(S.el.accepted, 
    panel(
      { title: "Queued", meta: `${jobs.length} job${jobs.length === 1 ? "" : "s"}`, actions: [linkButton("All runs", href("jobs"), { small: true })] },
      failed.map(({ cfg, err }) => h("div", { class: "refusal" }, h("b", null, `${labelOf(cfg)} was not queued: `), err.message, err.field ? ` (field ${err.field})` : "")),
      jobs.length
        ? table(
            [
              { label: "Job", render: ({ job }) => h("a", { href: href("run", job.job_id), class: "mono" }, job.job_id) },
              { label: "Method", render: ({ job }) => methodName(job.algorithm) },
              { label: "Seed", num: true, render: ({ job }) => job.seed },
              { label: "Memory cap", num: true, render: ({ job }) => fmtBytes(job.limits.memory_cap_bytes) },
              { label: "State", render: ({ job }) => (job.waiting ? `${job.state}: ${job.waiting.message}` : job.state) },
            ],
            rows,
          )
        : null,
      jobs.flatMap((j) => j.warnings).length ? warningBlock([...new Set(jobs.flatMap((j) => j.warnings))]) : null,
    ),
  );
  S.el.accepted.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------------------
// Runs to queue, check results and the summary bar

function renderQueue() {
  const cfgs = activeKeys().map((k) => S.configs.get(k));
  const { seeds: seedList, error } = seeds();
  const fitQueue = S.system.queues.find((q) => q.queue === "fit") ?? { slots: 1, running: 0, queued: 0 };
  const ahead = fitQueue.running + fitQueue.queued;
  const rows = [];
  for (const cfg of cfgs) {
    for (const seed of seedList) rows.push({ cfg, seed, raw: false });
    if (alsoRaw(cfg)) for (const seed of seedList) rows.push({ cfg, seed, raw: true });
  }
  const starts = (i) => {
    if (i === 0) return ahead < fitQueue.slots ? "now" : fitQueue.queued ? `after ${fitQueue.queued} queued run${fitQueue.queued === 1 ? "" : "s"}` : "after the running run ends";
    return ahead + i < fitQueue.slots ? "now" : `after run ${i}`;
  };
  const defaultCap = S.system.memory.default_fit_cap_bytes;
  fill(S.el.queue, 
    table(
      [
        { label: "#", render: (_, i) => i + 1 },
        { label: "Derivatives", render: (r) => plannedDerivatives(r) },
        { label: "Method", render: (r) => h("span", { title: `${r.cfg.mode.name} mode` }, methodName(r.cfg.info.algorithm)) },
        { label: "Coefficients", render: () => COEFFICIENT_LABEL[S.coefficients] },
        { label: "Seed", num: true, render: (r) => r.seed },
        { label: "Memory cap", num: true, render: (r) => fmtBytes(capBytes(r.cfg) ?? defaultCap) },
        { label: "Starts", render: (_, i) => starts(i) },
      ],
      rows,
      { empty: error ? `Seeds: ${error}` : "Choose a discovery method and give at least one seed." },
    ),
  );
  S.el.seedsNote.textContent = error ? error : "one run each; 0-4 is a range";
  S.el.seedsNote.className = error ? "field-error" : "note";
  renderConfigWarnings(cfgs);
  renderChecks(cfgs);
  renderSummary(rows.length, fitQueue, inputProblems(cfgs));
}

/** The derivatives a planned run will use, as the queue shows them once it is queued. */
function plannedDerivatives({ cfg, raw }) {
  const { savgol_window, derivatives = cfg.mode.provider_kind } = paramsOf(cfg);
  return raw ? `${derivativesLabel(derivatives, null, 0)} (as loaded)` : derivativesLabel(derivatives, S.prep.preprocessing.smoothing, savgol_window);
}

function renderConfigWarnings(cfgs) {
  const mem = S.system.memory;
  for (const cfg of cfgs) {
    const refused = refusedChanges(cfg);
    const texts = refused.length ? [`Mode ${cfg.mode.name} declares that it refuses a changed ${refused.join(", ")}; KD will refuse this configuration unless it keeps the default.`] : [];
    fill(cfg.panel.warn, warningBlock([...cfg.info.warnings, ...texts]));
  }
  const needs = cfgs
    .map((c) => ({ c, need: (capBytes(c) ?? mem.default_fit_cap_bytes) + mem.supervisor_allowance_bytes }))
    .filter(({ need }) => need > mem.admissible_bytes)
    .map(({ c, need }) => `${labelOf(c)}: needs ${fmtBytes(need)} with the supervisor; ${fmtBytes(mem.admissible_bytes)} can start beside the running jobs now. The run waits until memory frees, or starts with a warning when nothing runs ahead of it.`);
  if (S.el.limitsWarn) fill(S.el.limitsWarn, warningBlock(needs));
}

function renderChecks(cfgs) {
  const items = [];
  for (const cfg of cfgs) {
    const check = S.checks.get(cfg.key);
    const label = labelOf(cfg);
    if (!check || check.sig !== JSON.stringify(preflightRequest(cfg))) continue;
    if (check.error) {
      items.push(warningBlock([`${label}: the pre-launch check could not run (${check.error.message}). The run can still be queued; a settings error then appears in the run's status and log.`]));
      continue;
    }
    const r = check.result;
    if (r.ok) items.push(h("p", { class: "ok-line" }, `${label}: accepted by KD`, r.resolved_mode && r.resolved_mode !== cfg.mode.name ? ` (KD selects mode ${r.resolved_mode})` : "", "."));
    for (const refusal of r.refusals) items.push(h("div", { class: "refusal", role: "alert" }, h("b", null, `${label}, refused by KD: `), refusal.message, refusal.field ? h("span", { class: "mono field" }, ` ${refusal.field}`) : null));
    if (r.warnings.length) items.push(warningBlock(r.warnings.map((w) => `${label}: ${w}`)));
  }
  fill(S.el.checksOut, ...items);
}

function renderSummary(n, fitQueue, problems) {
  const label = `Queue ${n} run${n === 1 ? "" : "s"}`;
  for (const b of [S.el.queueTop, S.el.queueBottom]) {
    b.textContent = label;
    b.disabled = n === 0;
  }
  for (const b of [S.el.checkTop, S.el.checkBottom]) b.disabled = n === 0;
  const ahead = [fitQueue.running ? `${fitQueue.running} running` : null, fitQueue.queued ? `${fitQueue.queued} queued` : null].filter(Boolean).join(" and ");
  fill(S.el.summary, 
    h("b", null, `${n} run${n === 1 ? "" : "s"}`),
    ` go to the queue${ahead ? ` after ${ahead} run${fitQueue.running + fitQueue.queued === 1 ? "" : "s"}` : ""}. Fits at a time: ${fitQueue.slots}. Each run can be stopped, resumed or rerun on its own.`,
    problems.length ? h("span", { class: "field-error" }, problems[0]) : null,
  );
}

