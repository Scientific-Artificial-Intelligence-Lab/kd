// The choices the Prepare and Search pages share: how derivatives are taken and
// whether the field is smoothed first. Both pages edit one form, kept in store
// key "preprocessing" for the dataset it was made for.

import { store } from "./api.js";

const KEY = "preprocessing";

/** The axes a low-pass may act on: every axis but that of the left-hand side. */
export const lowpassAxes = (report) => (report.axes || []).filter((a) => a.name !== report.lhs_axis);

/** The form of one dataset: the stored one, or finite differences with kd's automatic
 *  denoising (kind "auto"). Kind "none" is the data as loaded. */
export function preparedForm(datasetId, report) {
  const saved = store.get(KEY);
  const form = saved && saved.dataset_id === datasetId ? saved.form : null;
  const modes = Object.fromEntries(lowpassAxes(report).map((a) => [a.name, Math.min(32, a.n)]));
  return {
    kind: "auto",
    savgol: 0,
    timeWindow: 0,
    seed: 0,
    alsoRaw: false,
    ...form,
    derivatives: form && form.derivatives === "autograd" ? "autograd" : "finite_diff",
    modes: { ...modes, ...(form && form.modes) },
  };
}

/** The form that gives the low-pass of a run back, to edit it. */
export function formOfRun(report, { smoothing }, derivatives, denoise) {
  const own = smoothing && smoothing.method === "lowpass" ? smoothing : null;
  const same = own && typeof own.modes === "number";
  const chosen = own && (own.axes ?? (same ? null : Object.keys(own.modes)));
  const axes = lowpassAxes(report).filter((a) => !chosen || chosen.includes(a.name));
  return {
    kind: own ? "lowpass" : denoise ? "auto" : "none",
    savgol: 0,
    timeWindow: own ? own.time_window : 0,
    seed: 0,
    alsoRaw: false,
    derivatives: derivatives === "autograd" ? "autograd" : "finite_diff",
    modes: Object.fromEntries(axes.map((a) => [a.name, !own ? Math.min(32, a.n) : same ? own.modes : own.modes[a.name]])),
    fixed: own ? { axes: own.axes, polyorder: own.polyorder } : null, // no page edits these
  };
}

/** The Preprocessing model of a fit request for a form. */
export function preprocessingOf(form) {
  if (form.kind === "lowpass") return { smoothing: { method: "lowpass", ...form.fixed, modes: { ...form.modes }, time_window: form.timeWindow } };
  if (form.kind === "network") return { smoothing: { method: "network", seed: form.seed } };
  return { smoothing: null };
}

export const savgolOf = (form) => (form.kind === "savgol" ? form.savgol : 0);

/** kd.Model's denoise. It is false only for "none": kd does not smooth twice, so
 *  a chosen smoothing needs no switch. */
export const denoiseOf = (form) => form.kind !== "none";

/** Whether a run with these choices looks for noise. The previews ask for finite
 *  differences whatever the run takes, so they decide this here. */
export const runDenoises = (denoise, derivatives) => denoise && derivatives === "finite_diff";

export function saveForm(datasetId, form) {
  store.set(KEY, {
    dataset_id: datasetId,
    preprocessing: preprocessingOf(form),
    savgol_window: savgolOf(form),
    derivatives: form.derivatives,
    also_raw: form.kind !== "none" && form.alsoRaw,
    form,
  });
}

/** Why a smoothing cannot be applied to this data, or null. */
export function smoothingRefusals(report, label) {
  const grid = report.topology === "grid";
  const fields = (report.fields || []).length;
  return {
    lowpass: grid ? null : `kd.lowpass_smooth takes grid data only; ${label} is ${report.topology} data.`,
    network: !grid ? `kd.network_smooth takes grid data only; ${label} is ${report.topology} data.` : fields > 1 ? `kd.network_smooth takes a single field; ${label} has ${fields}.` : null,
  };
}

/** Why kd's weak form refuses every equation on this data, or null. */
export function weakFormRefusal(report) {
  if (report.topology !== "grid") return "The weak form needs data on a grid.";
  const spatial = report.axes.filter((a) => a.name !== report.lhs_axis);
  return spatial.length > 1 ? `The weak form takes data with one spatial axis; this has ${spatial.map((a) => a.name).join(", ")}.` : null;
}
