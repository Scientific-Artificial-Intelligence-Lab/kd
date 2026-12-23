// Result page: one run. The typeset equation with two of its checks (each its own
// result: value, or kd's reason) beside the observed field, the field integrated
// from the equation and their difference; the table of the three checks, the terms
// and the drop-one-term table;
// the scores of the search, convergence, candidates, the sketch outcome, the
// embedded KD report, the full record, and the resume and edit-and-rerun
// actions. Everything shown is what the API returns; nothing is computed here.

import { get, post, artifactUrl, followJob, TERMINAL_STATES } from "./api.js";
import {
  AS_FITTED, EARLIER_VERSION, h, frag, href, go, replaceRoute, fmtNumber, fmtPercent, fmtBytes, fmtDuration, fmtTime, button, linkButton, tag, pageHead,
  panel, kv, table, warningBlock, loadingState, errorState, toast, statusBadge, stopReasonText, smoothingText, equation,
  methodName, choicesText, dataLabel as labelOfData, noSolutionText, onLoadedData, fromEarlierVersion,
} from "./ui.js";
import { commonRange, disposeWithin, fieldPlot, linePlot, scatterPlot } from "./plots.js";
import { EMPTY_BUDGET, iterationUnit, resumeParameters, segmentBudget } from "./run.js";

let S = null; // page state; null after unmount

const enc = encodeURIComponent;
const mono = (text) => h("span", { class: "mono", style: "font-size:.8rem" }, text);
const tex = (latex) => equation(latex, { size: "inline" });

/** Settle a request: { value } or { error }; a part that fails does not block the page. */
const settle = (promise) => promise.then((value) => ({ value }), (error) => ({ error }));

const CHECKS = [
  { id: "forward_error", title: "Forward error", fn: "kd.forward_error" },
  { id: "ablation", title: "Drop-one-term test", fn: "kd.ablate_terms" },
  { id: "block_dispersion", title: "Subdomain test", fn: "kd.block_dispersion" },
];

/** The checks shown beside the equation. On noisy data the subdomain test is large for
 *  a right equation too, so its value stands in the table, next to what it means. */
const CARD_CHECKS = CHECKS.filter((c) => c.id !== "block_dispersion");

const SECTIONS = [
  ["verify", "Verify"],
  ["fit", "Fit"],
  ["candidates", "Candidates"],
  ["report", "Report"],
  ["record", "Record"],
];

// Captions of KD's report figures, by file stem; other figures show their file name.
const FIGURE_TEXT = {
  parity: ["Parity", "Predicted against observed target values."],
  pde_residual_field: ["PDE residual field", "Fitted target, the equation's prediction, and the residual."],
  field_comparison: ["Field comparison", "The measured field, the field integrated from the discovered equation, and their difference."],
  forward_error: ["Forward error", "The measured field, the field integrated from the discovered equation, and their difference."],
  error_heatmap: ["Error heat map", "Signed error of the integrated field at each grid point."],
  time_slices: ["Time slices", "Measured and integrated field at the labelled times."],
};

const RUN_STATUS = {
  completed: ["completed", "Completed"],
  raised: ["failed", "Raised an error"],
  unsealed: ["interrupted", "Not sealed"],
  no_record: ["interrupted", "No record"],
};

// ---------------------------------------------------------------------------
// Page contract

export async function mount(container, params) {
  S = { container, params, followers: new Map(), jobs: {}, latest: {}, hosts: {} };
  if (!params.id) {
    container.append(
      pageHead({ title: "Result", sub: "The equation of one run, its verification and its report." }),
      h("div", { class: "state empty" }, h("p", null, "No run is chosen. Open a finished run from the run list."), h("div", { class: "actions" }, linkButton("All runs", href("compare")))),
    );
    return;
  }
  await load();
}

export function unmount() {
  if (!S) return;
  for (const handle of S.followers.values()) handle.stop();
  S = null;
}

/** The router asks before it reloads this page: another section of the run
 *  already shown (the header's Verify and Report steps) is a scroll. */
export function revisit(params) {
  if (!S || !S.run || params.id !== S.run.run_id) return false;
  scrollToSection(params.section || "verify");
  return true;
}

// ---------------------------------------------------------------------------
// Loading

async function load() {
  const { container, params } = S;
  container.replaceChildren(loadingState("Loading the run"));
  let run;
  try {
    run = await get(`/runs/${enc(params.id)}`);
  } catch (err) {
    if (!S || S.container !== container) return;
    container.replaceChildren(
      pageHead({ title: "Result", crumbs: [["Runs", href("compare")], [params.id, null]] }),
      errorState(err, { title: "This run could not be loaded.", retry: load }),
    );
    return;
  }
  const side = await loadSide(run);
  if (!S || S.container !== container) return;
  S.run = run;
  S.side = side;
  S.unit = iterationUnit(side.algo); // sga counts generations, pysr rounds, ...
  S.verifications = side.verifications.value ? side.verifications.value.verifications : [];
  render();
  followOpenVerifications(side.jobs.value ? side.jobs.value.jobs : []);
  if (params.section) requestAnimationFrame(() => scrollToSection(params.section));
}

async function loadSide(run) {
  const id = enc(run.run_id);
  const [verifications, checkpoints, runFiles, jobFiles, job, dataset, datasets, jobs, caps] = await Promise.all([
    settle(get(`/runs/${id}/verifications`)),
    settle(get(`/runs/${id}/checkpoints`)),
    settle(get(`/runs/${id}/artifacts`)),
    run.job_id ? settle(get(`/jobs/${enc(run.job_id)}/artifacts`)) : { value: { artifacts: [] } },
    run.job_id ? settle(get(`/jobs/${enc(run.job_id)}`)) : { value: null },
    run.dataset_id ? settle(get(`/datasets/${enc(run.dataset_id)}`)) : { value: null },
    run.dataset_id ? { value: null } : settle(get("/datasets")),
    settle(get("/jobs", { kind: "verify", limit: 100 })),
    settle(get("/capabilities")),
  ]);
  const files = [];
  const seen = new Set();
  for (const part of [runFiles, jobFiles]) {
    for (const a of part.value ? part.value.artifacts : []) {
      if (!seen.has(a.name)) files.push(a);
      seen.add(a.name);
    }
  }
  const failed = [runFiles.error, jobFiles.error].filter(Boolean);
  const filesError = failed.length ? failed[0] : null;
  const algo = caps.value && caps.value.snapshot ? caps.value.snapshot.algorithms.find((a) => a.algorithm === run.algorithm) ?? null : null;
  return { verifications, checkpoints, files, filesError, job, dataset, datasets, jobs, caps, algo };
}

// ---------------------------------------------------------------------------
// Rendering

function render() {
  const { run, container } = S;
  S.hosts.resume = h("div", { class: "r-resume", hidden: true });
  container.replaceChildren(frag(
    head(run),
    S.hosts.resume,
    notices(run),
    topRow(run),
    jumpBar(),
    verifySection(run),
    fitSection(run),
    candidatesSection(run),
    reportSection(run),
    recordSection(run),
  ));
  renderVerification();
}

/** The dataset as this page's user named it ("burgers, 5% noise"), else kd's name. */
const dataLabel = (run) => S.side.dataset.value?.label ?? labelOfData(run, S.side.datasets.value?.registered ?? []);

/** Why the run ended, in the words the run list uses: the job's reason when the
 *  UI ran it (kd's "callback" is the stop control), else the record's. */
function endReason(run) {
  const job = S.side.job.value;
  return (job && job.stop_reason) || run.stop_reason;
}

function head(run) {
  const title = run.algorithm ? `${methodName(run.algorithm)} on ${dataLabel(run)}${run.seed !== null ? `, seed ${run.seed}` : ""}` : `Run ${run.run_id}`;
  const [cls, label] = RUN_STATUS[run.status] || ["queued", run.status];
  const cost = run.cost;
  const facts = [
    endReason(run) && stopReasonText(endReason(run)),
    cost && cost.wallclock_seconds !== null && fmtDuration(cost.wallclock_seconds),
    cost && cost.peak_rss_bytes !== null && `peak memory ${fmtBytes(cost.peak_rss_bytes)}`,
  ].filter(Boolean);
  const sub = h(
    "span",
    null,
    h("span", { class: `st ${cls}` }, label),
    facts.length ? `  ${facts.join(", ")}. ` : " ",
    run.origin === "imported" ? tag(run.source_label ?? "imported run", run.source_label ? "source" : null) : null,
    run.prior_knowledge && run.prior_knowledge.sketch ? [" ", tag("with sketch")] : null,
    lineageText(run.lineage),
  );
  return pageHead({ title, sub, crumbs: [["Runs", href("compare")], [run.run_id, null]], actions: headActions(run) });
}

function lineageText(lineage) {
  if (!lineage) return null;
  if (lineage.resumed_from_run_id) {
    const at = lineage.resume_iteration !== null ? ` at ${S.unit.singular} ${lineage.resume_iteration}` : "";
    return [" Resumed from ", h("a", { href: href("result", lineage.resumed_from_run_id) }, lineage.resumed_from_run_id), at, lineage.reseed ? " with a new seed." : "."];
  }
  if (lineage.cloned_from_run_id) return [" Edited copy of ", h("a", { href: href("result", lineage.cloned_from_run_id) }, lineage.cloned_from_run_id), "."];
  return null;
}

function headActions(run) {
  const ck = S.side.checkpoints;
  const resumable = Boolean(ck.value && ck.value.resumable);
  const resumeWhy = ck.error ? `Checkpoints could not be read: ${ck.error.message}` : ck.value && ck.value.reason;
  const canRerun = Boolean(run.request || run.config);
  return [
    run.equation ? linkButton("Add to comparison", href("compare", null, { runs: run.run_id })) : null,
    button("Edit and rerun", { disabled: !canRerun, title: canRerun ? "Open the search form filled with this run's settings" : "This run has neither a request nor a recorded configuration.", onClick: () => go("search", null, { clone: run.run_id }) }),
    button("Resume", { disabled: !resumable, title: resumable ? "Continue this run from a checkpoint" : resumeWhy, onClick: toggleResume }),
  ];
}

function notices(run) {
  const job = S.side.job.value;
  const parts = [];
  if (run.status === "raised") {
    const text = job && job.error ? `${job.error.error_type}: ${job.error.message}` : "The run raised an error before its seal; kd wrote no equation.";
    parts.push(h("div", { class: "warning", role: "note" }, h("b", null, "kd raised an error. "), text));
  }
  if (run.status === "unsealed") {
    parts.push(
      h(
        "div",
        { class: "warning r-row", role: "note" },
        h("span", null, "This run has not sealed: it is still running, or it ended before kd wrote its record."),
        run.job_id ? linkButton("Follow the run", href("run", run.job_id), { small: true }) : null,
      ),
    );
  }
  if (run.status !== "completed" && job && job.warnings && job.warnings.length) parts.push(warningBlock(job.warnings));
  return parts.length ? h("div", { class: "stack r-notices" }, parts) : null;
}

// ---------------------------------------------------------------------------
// Equation card

function topRow(run) {
  if (!run.equation) {
    const why = run.status === "completed" ? "The record holds no equation." : "There is no sealed equation for this run.";
    return panel({}, h("p", { class: "note" }, why), referenceRow(run));
  }
  S.hosts.field = h("div");
  return h("div", { class: "r-top" }, lawCard(run), panel({ title: "Fit" }, S.hosts.field));
}

function lawCard(run) {
  for (const c of CARD_CHECKS) S.hosts[c.id] = h("section", { class: "check", "aria-label": c.title });
  return h(
    "section",
    { class: "panel lawcard", "aria-label": "Discovered equation" },
    h("header", null, h("h2", null, `${methodName(run.algorithm)}${run.seed !== null ? `, seed ${run.seed}` : ""}`), h("span", { class: "meta" }, choicesText(run))),
    equation(run.equation.latex, { size: "large" }),
    h("div", { class: "r-ref" }, h("span", null, "terms ", h("b", null, String(run.equation.terms.length))), referenceRow(run)),
    coefficientNote(run),
    h("div", { class: "checks" }, CARD_CHECKS.map((c) => S.hosts[c.id])),
  );
}

/** What the coefficient stage did, when the run asked for the weak form. */
function coefficientNote(run) {
  if (run.coefficients_refused) {
    return h("div", { class: "warning", role: "note" }, h("b", null, "Weak form unavailable. "), `The equation keeps the coefficients of the search. KD's reason: ${run.coefficients_refused}`);
  }
  if (!run.searched_equation) return null;
  return h("p", { class: "note" }, "Coefficients refitted by the weak form on the data as loaded. The search reported ", tex(run.searched_equation.latex), ".");
}

/** The scores of the search, which belong to the equation as it reported it. */
function reads(run) {
  const score = run.native_score;
  const m = run.metrics || {};
  const read = (label, value, w = null) => value !== null && value !== undefined && h("div", { class: "r" }, h("span", { class: "l" }, label), h("span", { class: "v" }, value), w && h("span", { class: "w" }, w));
  const better = (s) => (s.direction === "min" ? "lower is better" : "higher is better");
  const name = methodName(run.algorithm);
  const fitted = run.fitted_terms;
  const ofWhat = run.searched_equation ? "of the equation before the weak form" : fitted.length ? "of the terms the search fitted" : "of the reported equation, as the search measured it";
  const values = h(
    "div",
    { class: "reads" },
    score && read(`${score.kind}, ${name}'s native score`, fmtNumber(score.value), `${better(score)}; compare only with other ${name} runs`),
    read("nmse", m.nmse === null || m.nmse === undefined ? null : fmtNumber(m.nmse), ofWhat),
    read(["R² on ", tex(run.equation.lhs_latex)], m.r2 === null || m.r2 === undefined ? null : fmtNumber(m.r2, 6)),
    read("MSE", m.mse === null || m.mse === undefined ? null : fmtNumber(m.mse)),
    read("Complexity", m.complexity ?? null, "as the search counts it"),
  );
  if (!fitted.length) return values;
  const shown = (run.searched_equation ?? run.equation).terms;
  const list = (terms, one) => terms.map((t, i) => [i ? ", " : "", one(t)]);
  const added = fitted.length > shown.length ? ". Some of them are one term written in two ways, as diff_x(u_x) and diff2_x(u) are both u_xx; the equation adds these and shows " : ". The equation shows ";
  return [values, h("p", { class: "note", style: "margin-top:.6rem" }, `The search fitted ${fitted.length === 1 ? "one term" : `${fitted.length} terms`}: `, list(fitted, (t) => h("span", { class: "mono" }, t)), added, list(shown, (t) => tex(t.latex)), ". These scores belong to the search's fit; a refit of the terms shown can give another nmse.")];
}

/** The drop-one-term test in a VerifyResult if it dropped the terms shown; null if it
 *  dropped the terms as the search wrote them. */
export function ablationOfTerms(run, verification) {
  const ablation = verification?.ablation;
  if (!ablation || verification.terms_as_fitted || fromEarlierVersion(run, verification)) return null;
  const { terms } = run.equation;
  const shown = new Set(terms.map((t) => t.latex));
  return ablation.rows.length === terms.length && ablation.rows.every((r) => shown.has(r.dropped_latex)) ? ablation : null;
}

/** The term ledger: one column per term; the ablation row when the check exists. */
function renderLedger() {
  const host = S.hosts.ledger;
  if (!host) return;
  const terms = S.run.equation.terms;
  const ablation = ablationOfTerms(S.run, S.latest.ablation?.split);
  const row = (label, cells, head = false) => h("div", { class: head ? "row head" : "row" }, h("span", null, label), cells);
  const rows = [
    row("Term", terms.map((t) => h("span", null, tex(t.latex))), true),
    row("Coefficient", terms.map((t) => h("span", { class: "num" }, fmtNumber(t.coefficient)))),
  ];
  if (ablation) {
    const byTerm = new Map(ablation.rows.map((r) => [r.dropped_latex, r]));
    rows.push(
      row(
        "nmse without this term",
        terms.map((t) => {
          const r = byTerm.get(t.latex);
          return h("span", { class: "num" }, r ? fmtNumber(r.nmse) : "n/a", r && r.relative_rise !== null ? h("span", { class: "src" }, `${errorName(ablation)} rise ${fmtNumber(r.relative_rise)} times the ${errorName(ablation)} with all terms refitted`) : null);
        }),
      ),
    );
  }
  host.replaceChildren(h("div", { class: "ledger", style: `--terms:${terms.length}` }, rows));
}

function referenceRow(run) {
  const detail = S.side.dataset.value;
  if (!detail || !detail.reference_available) return null;
  const host = h("span", { class: "r-inline" });
  const draw = (d) => {
    const shown = d.reference_shown && d.reference_equation;
    const toggle = button(shown ? "Hide" : "Show", {
      small: true,
      title: `Shows or hides the reference equation of ${d.label} on every page. Reports of runs started while it is shown include it.`,
      onClick: async () => draw(await post(`/datasets/${enc(d.dataset_id)}/reference`, { shown: !d.reference_shown })),
    });
    host.replaceChildren(h("span", null, "reference equation: ", shown ? tex(d.reference_equation.latex) : "hidden"), toggle);
  };
  draw(detail);
  return host;
}

// ---------------------------------------------------------------------------
// Section navigation

function jumpBar() {
  const buttons = SECTIONS.map(([id, label]) => h("button", { type: "button", "data-section": id, onClick: () => scrollToSection(id) }, label));
  S.hosts.jump = h("nav", { class: "r-jump", "aria-label": "Sections" }, buttons);
  return S.hosts.jump;
}

function scrollToSection(id) {
  if (!S) return;
  const target = S.container.querySelector(`#r-${id}`);
  if (!target) return;
  target.scrollIntoView({ block: "start" });
  for (const b of S.hosts.jump.querySelectorAll("button")) b.classList.toggle("on", b.dataset.section === id);
  replaceRoute("result", S.run.run_id, id === "verify" ? null : { section: id });
}

const sectionTitle = (id, title, meta = null, actions = null) =>
  h("div", { class: "section-title", id: id ? `r-${id}` : null }, h(id ? "h2" : "h3", null, title), meta && h("span", { class: "meta" }, meta), actions && h("span", { class: "actions" }, actions));

// ---------------------------------------------------------------------------
// Verification

function verifySection(run) {
  const hasEquation = Boolean(run.equation);
  const all = button("Run all three checks", { small: true, disabled: !hasEquation, title: hasEquation ? null : "There is no sealed equation to check.", onClick: () => startVerify(CHECKS.map((c) => c.id)) });
  S.hosts.checkTable = h("div");
  S.hosts.ablationTable = h("div");
  S.hosts.ledger = h("div");
  const listError = S.side.verifications.error;
  return h(
    "div",
    null,
    sectionTitle("verify", "Verification", "Three measurements, each reported under its own name; there is no combined score and no pass threshold.", all),
    listError ? h("p", { class: "note", style: "margin-bottom:.6rem" }, `The recorded checks could not be read: ${listError.message}`) : null,
    S.hosts.checkTable,
    h("p", { class: "note", style: "margin-top:.6rem" }, "The drop-one-term and subdomain tests are computed when a fit seals. The forward solve follows as a background job, under the memory cap and queue of this machine; it can take minutes on large grids."),
    hasEquation ? sectionTitle(null, "Terms") : null,
    S.hosts.ledger,
    sectionTitle(null, "Drop-one-term test", "each term dropped once; the rest refitted"),
    S.hosts.ablationTable,
  );
}

/** The newest recorded result (or kd's refusal) of each check. */
function computeLatest() {
  S.latest = {};
  for (const c of CHECKS) {
    for (const v of S.verifications) {
      if (v[c.id] !== null && v[c.id] !== undefined) {
        S.latest[c.id] = { result: v[c.id], split: v };
        break;
      }
      if (v.unavailable && v.unavailable[c.id]) {
        S.latest[c.id] = { unavailable: v.unavailable[c.id], split: v };
        break;
      }
    }
  }
}

function renderVerification() {
  if (!S) return;
  computeLatest();
  if (S.run.equation) {
    for (const c of CARD_CHECKS) S.hosts[c.id].replaceChildren(frag(checkCard(c)));
    renderField();
    renderLedger();
  }
  renderCheckTable();
  renderAblationTable();
}

const isOpen = (job) => Boolean(job) && !TERMINAL_STATES.has(job.state);

/** One check in the equation card: its value and, in a line, what was measured. */
function checkCard(check) {
  const latest = S.latest[check.id];
  const job = S.jobs[check.id];
  const [value, ...text] = latest ? checkReading(check.id, latest) : ["not computed"];
  return [
    h("h3", null, check.title),
    h("span", { class: latest?.result && !isEarlier(check.id, latest) ? "val" : "val none" }, value),
    h("span", { class: "def" }, text),
    isOpen(job) ? jobLine(job) : null,
    (!latest || isEarlier(check.id, latest)) && !isOpen(job) ? computeButton(check.id) : null,
  ];
}

/** Whether the numbers of a check belong to other terms than the equation shows,
 *  without saying so. The forward error is of the law, however its terms are written. */
const isEarlier = (id, latest) => id !== "forward_error" && Boolean(latest?.result) && fromEarlierVersion(S.run, latest.split);

/** A repeated subdomain test keeps its axis. */
function computeButton(id) {
  const axis = id === "block_dispersion" ? (S.latest[id]?.split.split_axis ?? null) : null;
  return button(S.latest[id] ? "Recompute" : "Compute", { small: true, disabled: isOpen(S.jobs[id]) || !S.run.equation, onClick: () => startVerify([id], { axis }) });
}

/** [value, line of text] of a check beside the equation. */
function checkReading(id, latest) {
  if (latest.unavailable) return ["not available", latest.unavailable];
  const r = latest.result;
  if (id === "forward_error") {
    if (r.value === null) return ["no solution", noSolutionText(r)];
    return [h("span", { title: r.definition }, fmtPercent(r.value)), `integrated from the first time slice, against the ${onLoadedData(r, S.run.preprocessing) ? "data as loaded" : "smoothed copy the fit saw (measured by an earlier version)"}`];
  }
  return [ablationText(r), ablationDefinition(r), otherTerms(id, latest)];
}

/** Said when the refits took other terms than the equation shows. */
function otherTerms(id, latest) {
  if (isEarlier(id, latest)) return `. ${EARLIER_VERSION} Press Recompute.`;
  return latest.split.terms_as_fitted ? `. These are the terms ${AS_FITTED}` : null;
}

const times = (rise) => `${rise >= 1e5 ? rise.toExponential(1) : rise >= 10 ? Math.round(rise) : fmtNumber(rise, 2)}×`;

/** What the drop-one-term test measures: the weak form has a residual, a fit of
 *  derivatives an MSE. */
const errorName = (r) => (r.method === "weak" ? "residual" : "MSE");

/** The refit that a drop-one-term test compares with. */
const refitName = (r) => (r.rows.length === 1 ? "Refit of the term" : `Refit of the ${r.rows.length} terms`);

const byRise = (r) => [...r.rows].sort((a, b) => b.relative_rise - a.relative_rise);

/** "70×, 26×", the largest rise first; the range for more than three terms. */
function ablationText(r) {
  const rises = byRise(r).map((row) => row.relative_rise);
  if (rises.includes(null)) return "undefined";
  if (rises.length <= 3) return rises.map(times).join(", ");
  return `${times(rises.at(-1))} to ${times(rises[0])}`;
}

/** The line under those values: the dropped terms, in the same order. */
function ablationDefinition(r) {
  if (r.rows.some((row) => row.relative_rise === null)) return `the full equation has no ${errorName(r)} to compare with`;
  if (r.rows.length > 3) return `rise of the ${errorName(r)} when one term is dropped`;
  const terms = byRise(r).map((row, i) => [i ? " or " : "", tex(row.dropped_latex)]);
  return [`rise of the ${errorName(r)} when `, terms, " is dropped"];
}

/** The axis the grid is split along; another choice measures again. */
function axisSelect({ split_axis: current, split_axes: axes }) {
  if (axes.length < 2) return null;
  return h(
    "select",
    { "aria-label": "Split along", disabled: isOpen(S.jobs.block_dispersion), onChange: (e) => startVerify(["block_dispersion"], { axis: e.target.value }).catch((err) => toast(err.message, "error")) },
    axes.map((a) => h("option", { value: a, selected: a === current }, a)),
  );
}

const METHOD_TEXT = { least_squares: "finite differences and least squares, on the data the fit saw", weak: "weak form, on the data as loaded" };

/** The three checks with how each was measured, and the button that repeats it. */
function renderCheckTable() {
  const how = (id, latest) => {
    if (!latest) return "Not computed.";
    const axis = id === "block_dispersion" ? axisSelect(latest.split) : null;
    if (latest.unavailable) return [latest.unavailable, axis && [" Split along ", axis]];
    const r = latest.result;
    if (id === "forward_error") return [r.definition, r.value === null ? ` No value: ${noSolutionText(r)}` : [` Took ${fmtDuration(r.seconds)}.`, warningBlock(r.warning ? [r.warning] : [])]];
    if (isEarlier(id, latest)) return `${EARLIER_VERSION} Press Recompute.`;
    if (id === "ablation") return `The rest refitted after dropping each term: ${METHOD_TEXT[r.method]}. ${refitName(r)}: nmse ${fmtNumber(r.baseline_nmse)}.`;
    return [
      `The terms refitted on ${r.n_blocks} separate parts`, (axis ?? r.axis) && [" along ", axis ?? r.axis], `: ${METHOD_TEXT[r.method]}. Mean over the terms of the coefficients' relative standard deviation: near 0%, every part gives the same coefficients. `,
      "Noise raises it, most where the field hardly changes, so a large value on noisy data does not mean that the terms are wrong.",
      latest.split.terms_as_fitted ? ` These are the terms ${AS_FITTED}.` : null,
    ];
  };
  const value = (id, latest) => {
    if (!latest || latest.unavailable) return h("span", { class: "note" }, latest ? "not available" : "none");
    const text = id === "ablation" ? ablationText(latest.result) : latest.result.value === null ? "no solution" : h("span", { title: fmtNumber(latest.result.value) }, fmtPercent(latest.result.value));
    return isEarlier(id, latest) ? h("span", { class: "note" }, text) : text;
  };
  S.hosts.checkTable.replaceChildren(
    table(
      [
        { label: "Check", render: (c) => [h("b", null, c.title), h("span", { class: "sub mono" }, c.fn)] },
        { label: "Value", render: (c) => value(c.id, S.latest[c.id]) },
        { label: "Measured", render: (c) => how(c.id, S.latest[c.id]) },
        { label: "", render: (c) => [computeButton(c.id), S.jobs[c.id] ? jobLine(S.jobs[c.id]) : null] },
      ],
      CHECKS,
    ),
  );
}

function jobLine(job) {
  const parts = [statusBadge(job.state, job.phase)];
  if (job.state === "queued" && job.waiting) parts.push(h("span", null, job.waiting.message));
  else if (job.state === "running" && job.started_at) parts.push(h("span", null, `started ${fmtTime(job.started_at)}`));
  else if (job.error) parts.push(h("span", null, `${job.error.error_type}: ${job.error.message}`));
  parts.push(h("a", { href: href("run", job.job_id) }, "job"));
  return h("div", { class: "r-job" }, parts, warningBlock(job.warnings));
}

/** The observed field, the field integrated from the equation, their difference. */
function renderField() {
  const host = S.hosts.field;
  const latest = S.latest.forward_error;
  const id = latest && latest.result && latest.result.figure_artifact_id;
  if (id && S.fieldShown === id) return;
  S.fieldShown = id;
  if (!id) {
    disposeWithin(host);
    const why = isOpen(S.jobs.forward_error) ? "The equation is being integrated from the first time slice." : latest ? `No integrated field: ${latest.unavailable ?? noSolutionText(latest.result)}` : "The observed and the integrated field appear here when the forward solve has run.";
    host.replaceChildren(h("p", { class: "note" }, why));
    return;
  }
  const file = S.side.files.find((a) => a.artifact_id === id);
  if (file && file.kind === "figure") {
    host.replaceChildren(figure(artifactUrl(id), "forward_error")); // written by kd-ui 0.10.0
    return;
  }
  drawField(host, id).catch((err) => host.replaceChildren(errorState(err, { title: "The integrated field could not be read." })));
}

async function drawField(host, id) {
  const { observed, solved, difference } = await get(`/artifacts/${enc(id)}`);
  if (!host.isConnected) return;
  const noise = S.side.dataset.value && S.side.dataset.value.noise;
  const range = commonRange(observed, solved);
  const strips = [
    [`observed${noise ? `, ${fmtNumber(100 * noise.level, 3)}% noise` : ""}`, observed, { range }],
    ["discovered equation, integrated", solved, { range }],
    ["difference", difference, { diverging: true, columnAxis: true }],
  ];
  const plots = strips.map(([title, slice, options]) => {
    const el = h("div", { class: options.columnAxis ? "plot strip last" : "plot strip" });
    return { el, slice, options, node: h("div", null, h("div", { class: "strip-title" }, title), el) };
  });
  disposeWithin(host);
  const fixed = Object.keys(observed.fixed);
  const where = fixed.length ? `${observed.field}(${observed.axes.join(", ")}) at the last ${fixed[0]}` : `${observed.field}(${observed.axes.join(", ")})`;
  host.replaceChildren(h("p", { class: "strip-meta" }, where), ...plots.map((p) => p.node));
  for (const { el, slice, options } of plots) fieldPlot(el, slice, { strip: true, ...options });
}

function renderAblationTable() {
  const latest = S.latest.ablation;
  if (!latest || !latest.result) {
    S.hosts.ablationTable.replaceChildren(h("p", { class: "note" }, latest ? `kd cannot run this check here: ${latest.unavailable}` : "No drop-one-term test recorded for this run."));
    return;
  }
  const r = latest.result;
  const name = r.method === "weak" ? "Residual" : "MSE";
  const columns = [
    { label: "Dropped term", render: (row) => tex(row.dropped_latex) },
    { label: "nmse", num: true, render: (row) => fmtNumber(row.nmse) },
    { label: name, num: true, render: (row) => fmtNumber(row.mse) },
    { label: `${name} rise`, num: true, render: (row) => fmtNumber(row.delta_mse) },
    { label: "Relative rise", num: true, render: (row) => fmtNumber(row.relative_rise) },
  ];
  S.hosts.ablationTable.replaceChildren(frag(
    isEarlier("ablation", latest) ? h("p", { class: "note", style: "margin-bottom:.5rem" }, EARLIER_VERSION) : null,
    table(columns, r.rows, { empty: "The equation has no terms to drop." }),
    h("p", { class: "note", style: "margin-top:.5rem" }, `${refitName(r)}: nmse ${fmtNumber(r.baseline_nmse)}, ${errorName(r)} ${fmtNumber(r.baseline_mse)}. ${name} rise is the ${errorName(r)} without the term minus this ${errorName(r)}; relative rise divides it by this ${errorName(r)}. kd sets no threshold on either.`),
  ));
}

async function startVerify(checks, { axis = null } = {}) {
  const run = S.run;
  const accepted = await post("/jobs", { kind: "verify", run_id: run.run_id, checks, axis });
  if (!S || S.run !== run) return;
  for (const job of accepted.jobs) {
    for (const check of checks) S.jobs[check] = job;
    trackVerify(job.job_id, checks);
    for (const w of job.warnings) toast(w, "warn");
  }
  renderVerification();
  toast(checks.length === 1 ? "Check queued." : "Checks queued.");
}

/** Verify jobs on this run that were still open when the page loaded. */
function followOpenVerifications(jobs) {
  for (const job of jobs) {
    if (job.kind === "verify" && job.run_id === S.run.run_id && !TERMINAL_STATES.has(job.state)) trackVerify(job.job_id, null);
  }
}

function trackVerify(jobId, submitted) {
  if (S.followers.has(jobId)) return;
  const run = S.run;
  const handle = followJob(jobId, {
    interval: 2000,
    onJob: (job) => {
      if (!S || S.run !== run) return;
      const checks = (job.request && job.request.checks) || submitted || [];
      for (const check of checks) S.jobs[check] = job;
      if (TERMINAL_STATES.has(job.state)) verifyEnded(job);
      else renderVerification();
    },
    onError: (err) => toast(`Following the check failed: ${err.message}`, "warn"),
  });
  S.followers.set(jobId, handle);
}

async function verifyEnded(job) {
  const run = S.run;
  S.followers.delete(job.job_id);
  if (job.state === "completed" && job.result_available) {
    try {
      const result = await get(`/jobs/${enc(job.job_id)}/result`);
      if (!S || S.run !== run) return;
      S.verifications = [result, ...S.verifications];
      toast("Check finished.");
    } catch (err) {
      toast(`The check's result could not be read: ${err.message}`, "error");
    }
  }
  if (S && S.run === run) renderVerification();
}

// ---------------------------------------------------------------------------
// Fit: convergence and KD's figures

function figure(src, stem, alt) {
  const plain = stem.replace(/_/g, " ").replace(/^plugin /, "");
  const [title, text] = stem === "convergence" ? ["Convergence", `Best score per ${S.unit.singular}.`] : FIGURE_TEXT[stem] || [plain.charAt(0).toUpperCase() + plain.slice(1), ""];
  return h("figure", { class: "fig" }, h("img", { src, alt: alt || title, loading: "lazy" }), h("figcaption", null, h("b", null, text ? `${title}.` : title), text ? " " : null, text));
}

/** "report/coefficient_bar.svg" -> "coefficient_bar": kd's report writes its figures in report/. */
const stemOf = (name) => name.replace(/^.*\//, "").replace(/\.[^.]+$/, "");

function fitSection(run) {
  const verifyFigures = new Set(S.verifications.map((v) => v.forward_error && v.forward_error.figure_artifact_id).filter(Boolean));
  const figures = S.side.files.filter((a) => a.kind === "figure" && !verifyFigures.has(a.artifact_id));
  return h(
    "div",
    null,
    sectionTitle("fit", "Fit", "scores of the search, convergence and the figures of kd's report"),
    run.equation ? panel({ title: "Scores of the search" }, reads(run)) : null,
    convergencePanel(run),
    figures.length
      ? h("div", { class: "figrow" }, figures.map((a) => figure(artifactUrl(a.artifact_id), stemOf(a.name))))
      : h("p", { class: "note", style: "margin-top:.8rem" }, S.side.filesError ? `The run's files could not be listed: ${S.side.filesError.message}` : "No figures were written for this run."),
  );
}

function convergencePanel(run) {
  const c = run.convergence;
  if (!c) return panel({ title: "Convergence" }, h("p", { class: "note" }, "The run has no recorded convergence."));
  const better = c.score_direction === "min" ? "lower is better" : "higher is better";
  const unit = S.unit;
  const meta = `best ${c.score_kind} per ${unit.singular} (${better})`;
  if (c.iterations.length < 2) {
    return panel({ title: "Convergence", meta }, h("p", { class: "note" }, `One ${unit.singular}: best ${c.score_kind} ${fmtNumber(c.best_score[0])}.`));
  }
  const el = h("div", { class: "plot" });
  const finite = c.best_score.filter((v) => v !== null);
  const logY = finite.length > 0 && finite.every((v) => v > 0) && Math.max(...finite) / Math.min(...finite) > 100;
  requestAnimationFrame(() => {
    if (el.isConnected) linePlot(el, { series: [{ name: c.score_kind, x: c.iterations, y: c.best_score, step: true }], xLabel: unit.singular, yLabel: `best ${c.score_kind}`, logY });
  });
  return panel({ title: "Convergence", meta }, el);
}

// ---------------------------------------------------------------------------
// Candidates and sketch

function candidatesSection(run) {
  S.hosts.candidates = h("div");
  if (run.candidates) drawCandidates(run.candidates);
  else S.hosts.candidates.append(h("p", { class: "note" }, `${run.algorithm || "This run"} kept no candidate list. A one-shot fit (pysindy) has none; searches list the best equations of each generation or iteration, and pysr its Pareto front.`));
  return h("div", null, sectionTitle("candidates", "Candidates", "what the algorithm considered"), panel({}, S.hosts.candidates), sketchPanel(run));
}

/** One group per equation: a search can keep one equation in several spellings, each
 *  with its own rank and score. */
function byEquation(rows) {
  const groups = new Map();
  for (const c of rows) groups.set(c.equation_latex, [...(groups.get(c.equation_latex) ?? []), c]);
  return [...groups.values()];
}

function drawCandidates(list) {
  const groups = byEquation(list.rows);
  // One value where all are equal, else one for each rank.
  const each = (read) => (group) => {
    const values = group.map(read);
    return new Set(values).size === 1 ? values[0] : values.join(", ");
  };
  const better = list.score_direction === "min" ? "lower is better" : "higher is better";
  const columns = [
    { label: "Rank", num: true, render: each((c) => c.rank) },
    { label: "Equation", render: ([c]) => tex(c.equation_latex) },
    { label: `${list.score_kind} (${better})`, num: true, render: each((c) => fmtNumber(c.score)) },
    { label: list.form === "top_k" ? "Terms" : "Complexity", num: true, render: each((c) => c.complexity ?? "n/a") },
  ];
  const parts = [];
  if (list.form === "top_k") {
    const unit = S.unit.singular;
    const select = h("select", { "aria-label": unit[0].toUpperCase() + unit.slice(1), onChange: (e) => loadCandidates(Number(e.target.value)) }, list.iterations.map((i) => h("option", { value: i, selected: i === list.iteration }, `${unit} ${i}`)));
    parts.push(h("div", { class: "r-row", style: "margin-bottom:.6rem" }, h("span", { class: "note" }, `The best equations of one ${unit} (${list.iterations.length} recorded).`), select));
  } else {
    const el = h("div", { class: "plot short" });
    requestAnimationFrame(() => {
      if (el.isConnected) scatterPlot(el, { series: [{ name: "Pareto front", x: list.rows.map((c) => c.complexity), y: list.rows.map((c) => c.score), labels: list.rows.map((c) => c.equation_latex) }], xLabel: "complexity", yLabel: list.score_kind });
    });
    parts.push(h("p", { class: "note" }, "The Pareto front of the search: the best score at each complexity."), el);
  }
  if (groups.length < list.rows.length) parts.push(h("p", { class: "note", style: "margin-bottom:.5rem" }, "An equation the search kept in several spellings is one row, with the rank and the score of each."));
  parts.push(table(columns, groups, { empty: `No candidates in this ${S.unit.singular}.` }));
  S.hosts.candidates.replaceChildren(frag(parts));
}

async function loadCandidates(iteration) {
  const run = S.run;
  try {
    const list = await get(`/runs/${enc(run.run_id)}/candidates`, { iteration });
    if (S && S.run === run) drawCandidates(list);
  } catch (err) {
    toast(`Candidates of ${S.unit.singular} ${iteration} could not be read: ${err.message}`, "error");
  }
}

function sketchPanel(run) {
  const o = run.sketch_outcome;
  if (!o) {
    const meta = run.prior_knowledge ? (run.prior_knowledge.sketch ? "a sketch was set; the record holds no outcome" : "none set for this run") : "not known for an imported run";
    return h("section", { class: "panel", style: "margin-top:1rem" }, h("header", null, h("h3", null, "Sketch"), h("span", { class: "meta" }, meta)));
  }
  const columns = [
    { label: "Clause", render: (c) => c.clause },
    { label: "Enforced as", render: (c) => c.level },
    { label: "Satisfied", render: (c) => (c.satisfied === null ? "not decided" : c.satisfied ? tag("yes", "ok") : tag("no", "no")) },
    { label: "Detail", render: (c) => c.detail || "" },
  ];
  return h(
    "section",
    { class: "panel", style: "margin-top:1rem" },
    h("header", null, h("h3", null, "Sketch"), h("span", { class: "meta" }, "kd's verdict on each clause")),
    kv([
      ["Best solution that satisfies the sketch", o.solution ? tex(o.solution.latex) : "none"],
      ["Best candidate overall", o.best_candidate ? tex(o.best_candidate.latex) : "none"],
    ]),
    o.failure ? h("div", { class: "warning", style: "margin-top:.6rem" }, o.failure) : null,
    h("div", { style: "margin-top:.7rem" }, table(columns, o.clauses, { empty: "The sketch has no clauses." })),
  );
}

// ---------------------------------------------------------------------------
// Report

function reportSection(run) {
  const report = S.side.files.find((a) => a.kind === "report");
  if (!report) {
    return h("div", null, sectionTitle("report", "Report"), h("p", { class: "note" }, noReportText(run)));
  }
  const url = artifactUrl(report.artifact_id);
  const actions = [
    h("a", { class: "btn small", href: url, target: "_blank", rel: "noopener" }, "Open in a new tab"),
    h("a", { class: "btn small", href: url, download: report.name }, `Download HTML (${fmtBytes(report.size_bytes)})`),
  ];
  return h(
    "div",
    null,
    sectionTitle("report", "Report", null, actions),
    h("iframe", { class: "r-report", src: url, sandbox: "allow-scripts", title: "KD report for this run" }),
    h("p", { class: "note", style: "margin-top:.5rem" }, "Written by Model.report when the run sealed, in the run's own process, and shown as kd wrote it."),
  );
}

function noReportText(run) {
  if (S.side.filesError) return `The run's files could not be listed: ${S.side.filesError.message}`;
  if (run.status === "raised") return "This run has no report: it raised an error before its seal, and kd writes the report after the seal.";
  if (run.status === "unsealed") return "This run has no report yet: kd writes the report after the seal.";
  if (run.origin === "imported") return "This run directory holds no report. Runs started outside the UI have one only when Model.report was called.";
  return "This run has no report file.";
}

// ---------------------------------------------------------------------------
// Record

function recordSection(run) {
  const rerun = button("Edit and rerun", { small: true, disabled: !(run.request || run.config), onClick: () => go("search", null, { clone: run.run_id }) });
  return h(
    "div",
    null,
    sectionTitle("record", "Record", "read from the run folder"),
    h(
      "div",
      { class: "grid-2" },
      h("section", { class: "panel" }, h("header", null, h("h3", null, "Run and cost")), kv(costRows(run))),
      h("section", { class: "panel" }, h("header", null, h("h3", null, "Configuration"), rerun), configList(run.config)),
    ),
    h("section", { class: "panel", style: "margin-top:1rem" }, h("header", null, h("h3", null, "Provenance")), kv(provenanceRows(run))),
    filesPanel(),
  );
}

function costRows(run) {
  const c = run.cost || {};
  const sec = (v) => (v === null || v === undefined ? null : fmtDuration(v));
  const split = [c.search_seconds != null && `search ${sec(c.search_seconds)}`, c.preprocessing_seconds != null && `preprocessing ${sec(c.preprocessing_seconds)}`, c.surrogate_train_seconds != null && `surrogate training ${sec(c.surrogate_train_seconds)}`].filter(Boolean);
  return [
    ["Run id", mono(run.run_id)],
    run.kd_run_id && ["kd run id", mono(run.kd_run_id)],
    ["Status", `${run.status}${endReason(run) ? `, ${stopReasonText(endReason(run))}` : ""}${run.stop_reason ? ` (kd: ${run.stop_reason})` : ""}`],
    run.created_at && ["Started", fmtTime(run.created_at)],
    c.wallclock_seconds != null && ["Wall clock", `${sec(c.wallclock_seconds)}${split.length ? ` (${split.join(", ")})` : ""}`],
    c.cpu_seconds != null && ["CPU time", sec(c.cpu_seconds)],
    c.peak_rss_bytes != null && ["Peak memory", fmtBytes(c.peak_rss_bytes)],
    c.device && ["Device", c.device],
    (c.iterations != null || c.max_iterations != null) && ["Iterations run / budget", `${c.iterations ?? "n/a"} / ${c.max_iterations ?? "n/a"}`],
    (c.tokens_in != null || c.tokens_out != null) && ["LLM tokens", `${c.tokens_in ?? "n/a"} in, ${c.tokens_out ?? "n/a"} out`],
    ["Run folder", mono(run.provenance.run_dir)],
    !run.cost && ["Cost", "not in the record"],
  ];
}

const showValue = (v) => (v === null ? "none" : Array.isArray(v) ? v.map((x) => (typeof x === "object" ? JSON.stringify(x) : String(x))).join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v));

function configList(config) {
  if (!config) return h("p", { class: "note" }, "The record holds no resolved configuration.");
  return h(
    "dl",
    { class: "kv" },
    Object.entries(config).map(([k, v]) => [h("dt", { class: "mono", style: "font-size:.82rem" }, k), h("dd", null, showValue(v))]),
  );
}

function provenanceRows(run) {
  const p = run.provenance;
  const env = p.environment ? Object.entries(p.environment).map(([k, v]) => `${k} ${v}`).join(", ") : null;
  const smoothing = run.preprocessing ? smoothingText(run.preprocessing.smoothing, run.savgol_window, run.denoised) ?? "none" : null;
  return [
    ["KD version", p.kd_version || "n/a"],
    run.dataset_name && ["Dataset", run.dataset_id ? h("a", { href: href("data", run.dataset_id) }, run.dataset_name) : run.dataset_name],
    run.dataset_fingerprint && ["Data fingerprint", mono(run.dataset_fingerprint)],
    run.loaded_fingerprint && run.loaded_fingerprint !== run.dataset_fingerprint && ["Fingerprint as loaded", mono(run.loaded_fingerprint)],
    smoothing && ["Smoothing", smoothing],
    ["Configuration hash", p.config_hash ? mono(p.config_hash) : "n/a"],
    ["Record hash", p.record_hash ? mono(p.record_hash) : "n/a"],
    ["Machine", p.hostname || "n/a"],
    env && ["Environment", env],
    ["Origin", run.origin === "ui" ? "started in kd-ui" : `imported from history source ${run.source_id}`],
    ["Prior", run.prior_knowledge ? (run.prior_knowledge.sketch ? "a sketch was supplied" : "none") : "not known for an imported run"],
    run.lineage && ["Lineage", lineageText(run.lineage)],
  ];
}

function filesPanel() {
  const columns = [
    { label: "File", render: (a) => h("a", { href: artifactUrl(a.artifact_id), target: "_blank", rel: "noopener" }, a.name) },
    { label: "Kind", key: "kind" },
    { label: "Size", num: true, render: (a) => fmtBytes(a.size_bytes) },
  ];
  return h("section", { class: "panel", style: "margin-top:1rem" }, h("header", null, h("h3", null, "Files")), S.side.filesError ? h("p", { class: "note", style: "margin-bottom:.5rem" }, `A file listing could not be read: ${S.side.filesError.message}`) : null, table(columns, S.side.files, { empty: "No files listed." }));
}

// ---------------------------------------------------------------------------
// Resume

function toggleResume() {
  const host = S.hosts.resume;
  if (!host.hidden) {
    host.hidden = true;
    return;
  }
  host.hidden = false;
  host.replaceChildren(resumePanel(S.side.checkpoints.value, S.side.algo, S.side.caps.error));
}

function resumePanel(ck, algo, capsError) {
  const run = S.run;
  const unit = ck.unit || "iterations";
  const pick = h("select", { "aria-label": "Checkpoint" }, ck.checkpoints.map((c, i) => h("option", { value: c.iteration, selected: i === ck.checkpoints.length - 1 }, `after ${c.iteration} ${unit}${c.size_bytes !== null ? ` (${fmtBytes(c.size_bytes)})` : ""}`)));
  const budget = algo && algo.facade_params.find((f) => f.effect === "max_iterations");
  const budgetInput = budget && h("input", { type: "text", class: "num", "aria-label": budget.name, value: segmentBudget(run, algo) ?? "", placeholder: EMPTY_BUDGET });
  const reseed = h("input", { type: "checkbox" });
  const seed = h("input", { type: "text", class: "num", "aria-label": "New seed", placeholder: "seed" });
  const seconds = h("input", { type: "text", class: "num", "aria-label": "Time budget in seconds", placeholder: "none" });
  const hardSeconds = h("input", { type: "text", class: "num", "aria-label": "Hard time limit in seconds", placeholder: "auto" });
  const form = algo ? resumeParameters(run, algo, ck.kept_params, { resumeColumn: false }) : null;
  const submit = button("Resume", {
    kind: "primary",
    onClick: () => submitResume({ pick, budget, budgetInput, reseed, seed, seconds, hardSeconds, form }),
  });
  return panel(
    { title: "Resume from a checkpoint", meta: `a new run continues this one; ${unit} count from zero in it`, actions: [button("Close", { small: true, onClick: () => { S.hosts.resume.hidden = true; } })] },
    capsError ? warningBlock([`The parameter schema could not be read (${capsError.message}); only the checkpoint and the seed can be set.`]) : null,
    algo ? null : !capsError && warningBlock([`No parameter schema for ${run.algorithm}; only the checkpoint and the seed can be set.`]),
    kv([
      ["Checkpoint", pick],
      budget && [`${unit} in the new run (${budget.name})`, budgetInput],
      (!algo || algo.segmentation.reseed) && ["New seed", h("span", { class: "r-inline" }, h("label", { class: "check" }, reseed, "branch with a new seed"), seed)],
      ["Time budget (s)", seconds],
      ["Hard time limit (s)", h("span", { class: "r-inline" }, hardSeconds, h("span", { class: "note" }, "the run is ended when this has passed; empty: the time budget plus 2 min, or none"))],
    ]),
    form ? h("details", { style: "margin-top:.8rem" }, h("summary", null, `Parameters (only those safe to change on resume are editable: ${ck.resume_safe_params.join(", ") || "none"})`), form.element) : null,
    h("div", { class: "actions", style: "margin-top:.8rem" }, submit),
  );
}

async function submitResume({ pick, budget, budgetInput, reseed, seed, seconds, hardSeconds, form }) {
  const errors = form ? form.errors() : [];
  if (errors.length) throw new Error(`${errors[0].key}: ${errors[0].message}`);
  const params = form ? form.changes() : {};
  if (budget && budgetInput.value.trim() !== "") params[budget.name] = Number(budgetInput.value);
  const body = { iteration: Number(pick.value), params, reseed: reseed.checked };
  if (reseed.checked && seed.value.trim() !== "") body.seed = Number(seed.value);
  if (seconds.value.trim() !== "") body.max_seconds = Number(seconds.value);
  if (hardSeconds.value.trim() !== "") body.hard_seconds = Number(hardSeconds.value);
  const accepted = await post(`/runs/${enc(S.run.run_id)}/resume`, body);
  const job = accepted.jobs[0];
  for (const w of job.warnings) toast(w, "warn");
  toast("Resume queued.");
  go("run", job.job_id);
}
