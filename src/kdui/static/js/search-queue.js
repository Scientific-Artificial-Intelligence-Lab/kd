// The "Search queue" panel of the Search page: the fits of one dataset with the
// three choices of each, its state, and the forward error the server measures
// after a fit has sealed (a verify job per fit). It shows the job list the shell
// reads every two seconds; nothing is computed here.

import { TERMINAL_STATES, get } from "./api.js";
import { COEFFICIENT_LABEL, derivativesLabel, fmtPercent, h, href, methodName, noSolutionText, onLoadedData, panel, progressBar, statusBadge, stopReasonText, table } from "./ui.js";
import { iterationBudget, iterationUnit } from "./run.js";

const SHOWN = 12;
const UNIT = { generation: "gen", iteration: "iter" };

export function searchQueue({ datasetId, snapshot }) {
  const body = h("div");
  const element = panel({ title: "Search queue", meta: "one job per combination and seed" }, body);
  const refused = new Map(); // run_id -> why the weak form was not available, or null
  let shown = null;

  /** Runs whose coefficients the weak form gave, or did not: read once each. */
  async function readRefusals(jobs) {
    const wanted = jobs.filter((j) => j.run_id && TERMINAL_STATES.has(j.state) && j.settings.coefficients === "weak" && !refused.has(j.run_id));
    for (const job of wanted) refused.set(job.run_id, null);
    for (const { run_id: id } of wanted) {
      try {
        refused.set(id, (await get(`/runs/${encodeURIComponent(id)}`)).coefficients_refused);
      } catch (err) {
        if (err.status !== 404) refused.delete(id); // read again later; a job stopped before its search has no run
      }
    }
    return wanted.some((j) => refused.get(j.run_id));
  }

  function update(jobs) {
    const fits = jobs.filter((j) => j.kind === "fit" && j.dataset_id === datasetId).sort((a, b) => a.created_at.localeCompare(b.created_at));
    const checks = jobs.filter((j) => j.kind === "verify");
    const signature = JSON.stringify([fits, checks.map((j) => [j.job_id, j.state]), [...refused]]);
    if (signature === shown) return;
    shown = signature;
    const rows = groupQueued(fits).slice(-SHOWN);
    const earlier = groupQueued(fits).length - rows.length;
    body.replaceChildren(
      table(
        [
          { label: "Derivatives", render: (r) => derivatives(r.job, snapshot) },
          { label: "Method", render: (r) => h("a", { href: jobHref(r.job) }, methodName(r.job.algorithm)) },
          { label: "Coefficients", render: (r) => coefficients(r.job, refused.get(r.job.run_id)) },
          { label: "Seed", num: true, render: (r) => seedText(r.seeds) },
          { label: "State", render: (r) => state(r.job, snapshot) },
          { label: "Forward error", render: (r) => forwardError(r.job, checks) },
        ],
        rows,
        { empty: "No fit of this dataset yet.", className: "queue-table" },
      ),
      ...(earlier > 0 ? [h("p", { class: "note", style: "margin-top:.4rem" }, h("a", { href: href("jobs") }, `${earlier} earlier on the Runs page`))] : []),
    );
    readRefusals(fits)
      .then((found) => found && element.isConnected && update(jobs))
      .catch((err) => console.error(err));
  }

  return { element, update };
}

/** Queued fits that differ only in their seed share a row. */
function groupQueued(fits) {
  const rows = [];
  for (const job of fits) {
    const key = job.state === "queued" ? JSON.stringify([job.algorithm, job.settings]) : null;
    const same = key && rows.find((r) => r.key === key);
    if (same) same.seeds.push(job.seed);
    else rows.push({ key, job, seeds: [job.seed] });
  }
  return rows;
}

/** 1, 2, 3, 7 -> "1–3, 7". */
function seedText(seeds) {
  const runs = [];
  for (const s of [...seeds].sort((a, b) => a - b)) {
    const last = runs.at(-1);
    if (last && s === last[1] + 1) last[1] = s;
    else runs.push([s, s]);
  }
  return runs.map(([a, b]) => (a === b ? a : `${a}–${b}`)).join(", ");
}

const jobHref = (job) => (job.run_id && TERMINAL_STATES.has(job.state) ? href("result", job.run_id) : href("run", job.job_id));

const algorithmOf = (job, snapshot) => snapshot.algorithms.find((a) => a.algorithm === job.algorithm);

function derivatives(job, snapshot) {
  const { mode, params, preprocessing } = job.settings;
  const declared = algorithmOf(job, snapshot)?.modes.find((m) => m.name === mode);
  return derivativesLabel(params.derivatives ?? declared?.provider_kind, preprocessing.smoothing, params.savgol_window);
}

function coefficients(job, refusal) {
  const label = COEFFICIENT_LABEL[job.settings.coefficients];
  return refusal ? h("span", { title: refusal }, label, h("span", { class: "sub" }, "not available")) : label;
}

function state(job, snapshot) {
  const algo = algorithmOf(job, snapshot);
  const iteration = job.progress && job.progress.iteration;
  if (job.state !== "running" || !algo || iteration === null || iteration === undefined) {
    const why = job.waiting ? job.waiting.message : stopReasonText(job.stop_reason);
    return h("span", { title: why || null }, job.state === "completed" ? h("span", { class: "st completed" }, "Done") : statusBadge(job.state, job.phase));
  }
  const budget = iterationBudget({ kind: "fit", ...job.settings }, algo);
  const { singular } = iterationUnit(algo);
  const text = `${UNIT[singular] ?? singular} ${iteration + 1}${budget === null ? "" : `/${budget}`}`;
  return h("span", { class: "going" }, h("span", { class: "st running" }, text), budget === null ? null : progressBar((iteration + 1) / budget));
}

function forwardError(job, checks) {
  if (!job.run_id || !TERMINAL_STATES.has(job.state)) return null;
  const own = checks.filter((c) => c.run_id === job.run_id).sort((a, b) => b.created_at.localeCompare(a.created_at));
  const measured = own.find((c) => c.forward_error);
  if (measured && onLoadedData(measured.forward_error, job.settings.preprocessing)) {
    const { value, definition } = measured.forward_error;
    return value === null ? h("span", { class: "note", title: noSolutionText(measured.forward_error) }, "no solution") : h("span", { class: "measured", title: `${definition} ${value}` }, fmtPercent(value));
  }
  const open = own.find((c) => !TERMINAL_STATES.has(c.state));
  if (open) return h("span", { class: "note" }, open.state === "queued" ? "queued" : "running");
  return own.length ? h("span", { class: "note", title: "No forward error on the data as loaded; the result page says why or measures it." }, "not available") : null;
}
