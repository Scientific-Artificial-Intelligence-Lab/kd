// The "Derivative preview" panel of the Search page: the left-hand-side derivative
// over space at one time, of the data as loaded, after the smoothing chosen in
// stage 1, and of the data before the noise when the dataset has added noise.
// KD computes it (POST /preprocess-preview); the page draws it.

import { post } from "./api.js";
import { errorState, fmtNumber, fmtPercent, h, loadingState, panel, warningBlock } from "./ui.js";
import { disposeWithin, linePlot, niceRange } from "./plots.js";
import { runDenoises } from "./workflow.js";

const SMOOTH_NAME = { lowpass: "low-pass" };

export function derivativePreview({ datasetId, report }) {
  const meta = h("span");
  const body = h("div", { class: "preview-body" });
  const element = panel({ title: "Derivative preview", meta }, body);
  let abort = null;
  let asked = null;

  async function update(choice) {
    const request = previewRequest(datasetId, report, choice);
    const signature = JSON.stringify([request, choice.derivatives]);
    if (signature === asked) return;
    asked = signature;
    if (abort) abort.abort();
    abort = new AbortController();
    if (!body.childElementCount) body.replaceChildren(loadingState("Computing the derivative"));
    body.classList.add("stale");
    let answer;
    try {
      answer = await post("/preprocess-preview", request, { signal: abort.signal });
    } catch (err) {
      if (err.name === "AbortError") return;
      show([errorState(err, { title: "KD could not compute the preview.", retry: () => { asked = null; return update(choice); } })]);
      return;
    }
    meta.textContent = noiseText(answer);
    if (!answer.lhs_before) {
      show([warningBlock(answer.warnings)]);
      return;
    }
    const plot = h("div", { class: "plot profile" });
    show([plot, note(answer, choice)]);
    linePlot(plot, chart(answer, choice, report));
  }

  function show(children) {
    disposeWithin(body);
    body.classList.remove("stale");
    body.replaceChildren(...children.filter(Boolean));
  }

  return { element, update, dispose: () => abort && abort.abort() };
}

/** The derivative is taken by finite differences: a trained surrogate exists only inside a run. */
function previewRequest(datasetId, report, choice) {
  const space = report.axes.find((a) => a.name !== report.lhs_axis);
  const time = report.axes.find((a) => a.name === report.lhs_axis);
  return {
    dataset_id: datasetId,
    preprocessing: choice.preprocessing,
    savgol_window: choice.savgol,
    denoise: runDenoises(choice.denoise, choice.derivatives),
    derivatives: "finite_diff",
    region: { field: report.lhs_field, axes: [space.name], fixed: { [time.name]: Math.floor(time.n / 2) } },
  };
}

/** "noise 5.0% → 0.07%": KD's estimate, the largest over the axes. */
function noiseText({ noise_estimate: before, noise_estimate_after: after }) {
  const largest = (estimate) => Math.max(...Object.values(estimate).filter((v) => v !== null));
  if (!Number.isFinite(largest(before))) return "";
  return `noise ${fmtPercent(largest(before))}${after ? ` → ${fmtPercent(largest(after))}` : ""}`;
}

function note(answer, choice) {
  const texts = [];
  if (choice.derivatives === "autograd") texts.push("The network surrogate is trained inside each run, so its derivative has no preview; the curve is finite differences.");
  if (choice.preprocessing.smoothing?.method === "network") texts.push("The smoothing network is trained inside each run, so the smoothed curve has no preview.");
  return texts.length ? h("p", { class: "note" }, texts.join(" ")) : null;
}

function chart(answer, choice, report) {
  const { lhs_before: observed, lhs_after: smoothed, lhs_reference: reference } = answer;
  const [axis] = observed.axes;
  const curve = (slice, name, style) => ({ name, x: slice.coordinates[axis], y: slice.values, style });
  const calm = [smoothed, reference].filter(Boolean).flatMap((s) => s.values).filter((v) => v !== null);
  const label = `${report.lhs_field}_${report.lhs_axis.repeat(report.lhs_order)}`;
  return {
    series: [
      curve(observed, "observed", calm.length ? { color: "#898781", width: 0.7, opacity: 0.6 } : { color: "#898781", width: 1.2 }),
      smoothed ? curve(smoothed, SMOOTH_NAME[choice.preprocessing.smoothing?.method] ?? (choice.savgol ? "Savitzky-Golay" : "denoised"), { color: "#c9583f", width: 2 }) : null,
      reference ? curve(reference, "reference", { color: "#1a1a18", width: 1.6, dashed: true }) : null,
    ].filter(Boolean),
    xLabel: axis,
    yLabel: `${label}${timeText(observed, report)}`,
    // The noise of the observed derivative is many times the derivative: cut it off.
    yRange: calm.length ? niceRange(Math.min(...calm), Math.max(...calm)) : null,
    endLabels: false,
  };
}

function timeText(slice, report) {
  const time = report.axes.find((a) => a.name === report.lhs_axis);
  if (time.spacing !== "uniform" || time.step_mean === null) return "";
  return ` at ${time.name} = ${fmtNumber(time.min + slice.fixed[time.name] * time.step_mean, 3)}`;
}
