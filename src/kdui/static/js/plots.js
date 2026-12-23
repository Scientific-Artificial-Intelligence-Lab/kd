// Charts drawn in the browser (live progress, previews, comparison summaries),
// on the vendored ECharts. Every function takes scientific data (arrays,
// FieldSlice), never a chart configuration, and returns a handle
// { chart, update(data), dispose() }. Colours follow src/kd/viz/style.py.
// Figures of a finished run are KD's own report figures, not redrawn here.

import * as echarts from "../vendor/echarts/echarts.esm.min.js";
import { fmtNumber } from "./ui.js";

/** style.py SERIES, assigned in order, never by rank. */
export const SERIES = ["#139d96", "#c9583f", "#6a45c0", "#b58a00"];
/** style.py CMAP_SEQ (viridis) as stops. */
export const VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
/** style.py CMAP_DIV (kd_div), for signed differences on a symmetric scale. */
export const KD_DIV = ["#0b4f4b", "#139d96", "#8fd0cb", "#f0efec", "#e8a08e", "#c9583f", "#6e2415"];

const INK = "#1a1a18";
const INK_2 = "#52514e";
const GRID = "#e1e0d9";
const AXIS = "#c3c2b7";
const FONT = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif';

const TOOLTIP = {
  backgroundColor: "#ffffff",
  borderColor: "#d6d5cd",
  borderWidth: 1,
  textStyle: { color: INK, fontFamily: FONT, fontSize: 12 },
  extraCssText: "box-shadow:0 2px 8px #1a1a1814;border-radius:4px;",
};

/** Log-axis tick: "1e-7" for powers of ten, else two significant digits. */
const logLabel = (v) => (Number.isInteger(Math.log10(v)) ? `1e${Math.log10(v)}` : fmtNumber(v, 2));

function axis(name, { type = "value", log = false, data = null } = {}) {
  return {
    type: log ? "log" : type,
    data,
    name,
    nameLocation: "middle",
    nameGap: type === "category" ? 40 : 32,
    nameTextStyle: { color: INK_2, fontFamily: FONT, fontSize: 12 },
    axisLine: { lineStyle: { color: AXIS } },
    axisTick: { lineStyle: { color: AXIS } },
    axisLabel: { color: INK_2, fontFamily: FONT, fontSize: 11, hideOverlap: true, formatter: type === "category" ? undefined : log ? logLabel : (v) => fmtNumber(v, 3) },
    splitLine: { lineStyle: { color: GRID } },
    scale: !log,
  };
}

const base = (grid = {}) => ({
  animation: false,
  textStyle: { fontFamily: FONT, color: INK },
  grid: { left: 64, right: 24, top: 18, bottom: 46, ...grid },
});

/**
 * Dispose a chart that may still be painting. zrender paints a large scene
 * (a 256 by 201 heatmap) over several animation frames and continues while its
 * redraw id is unchanged; dispose() alone leaves that frame callback reading a
 * removed layer ("Cannot read properties of null (reading 'layerStack')") when
 * the user leaves the page mid-paint. Painting the cleared chart at once gives
 * a new redraw id, so the pending frame stops.
 */
function disposeChart(chart) {
  chart.clear();
  chart.getZr().refreshImmediately();
  chart.dispose();
}

function mount(el, makeOption, data, initOpts = {}) {
  const chart = echarts.init(el, null, { renderer: "canvas", ...initOpts });
  chart.setOption(makeOption(data));
  const observer = new ResizeObserver(() => {
    if (chart.isDisposed()) observer.disconnect();
    else chart.resize();
  });
  observer.observe(el);
  return {
    chart,
    update(next) {
      chart.setOption(makeOption(next), { notMerge: true });
    },
    dispose() {
      observer.disconnect();
      disposeChart(chart);
    },
  };
}

const pairs = (x, y) => x.map((v, i) => [v, y[i]]);

/** A step of 1, 2, 2.5 or 5 times a power of ten that cuts `span` into about n parts. */
function niceStep(span, n) {
  const raw = span / n;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999);
}

/** Axis limits around [lo, hi] at whole steps, for a chart that cuts off a noisy curve. */
export function niceRange(lo, hi) {
  if (lo === hi) return [lo - 1, hi + 1];
  const pad = 0.1 * (hi - lo);
  const step = niceStep(hi - lo + 2 * pad, 4);
  return [Math.floor((lo - pad) / step) * step, Math.ceil((hi + pad) / step) * step];
}

/**
 * Line chart. data: {
 *   series: [{ name, x: number[], y: number[], step: false, style }],
 *       style: { color, width, opacity, dashed } replaces the series colour,
 *   xLabel, yLabel, logY: false,
 *   yRange: [lo, hi]              limits of the y axis; curves are cut off at them,
 *   endLabels: true               each name again at the end of its line,
 *   marks: [{ x, y, label }]      points drawn on top (e.g. where the best equation changed),
 *   remainingFrom: x             shade from x to xMax as "remaining budget",
 *   xMax                          end of the x axis (default: data end)
 * }
 * One y axis only. Several series get a legend and a label at the line end.
 */
export function linePlot(el, data) {
  return mount(el, lineOption, data);
}

function lineOption(d) {
  const many = d.series.length > 1;
  const named = many && d.endLabels !== false;
  const color = (s, i) => (s.style && s.style.color) || SERIES[i % SERIES.length];
  const series = d.series.map((s, i) => ({
    type: "line",
    name: s.name,
    data: pairs(s.x, s.y),
    step: s.step ? "end" : false,
    showSymbol: false,
    lineStyle: { width: 2, ...s.style, color: color(s, i), type: s.style && s.style.dashed ? "dashed" : "solid" },
    itemStyle: { color: color(s, i) },
    endLabel: named ? { show: true, formatter: s.name, color: INK, fontFamily: FONT } : undefined,
    // Lines that end at the same value (a periodic field at its boundary) would
    // print their names on top of each other.
    labelLayout: named ? { moveOverlap: "shiftY" } : undefined,
    markArea:
      i === 0 && d.remainingFrom !== undefined && d.remainingFrom !== null
        ? { silent: true, itemStyle: { color: "#f5f4f0" }, label: { color: INK_2, fontFamily: FONT }, data: [[{ name: "remaining budget", xAxis: d.remainingFrom }, { xAxis: d.xMax ?? "max" }]] }
        : undefined,
  }));
  if (d.marks && d.marks.length) {
    series.push({
      type: "scatter",
      name: "marks",
      data: d.marks.map((m) => ({ value: [m.x, m.y], label: m.label })),
      symbolSize: 9,
      itemStyle: { color: SERIES[1], borderColor: "#ffffff", borderWidth: 2 },
      tooltip: { show: false },
      z: 5,
    });
  }
  return {
    ...base({ right: named ? 96 : 24, top: many ? 34 : 18, ...(d.yRange ? { left: 52, bottom: 40 } : {}) }),
    legend: many ? { type: "scroll", top: 0, right: named ? "center" : 12, icon: named ? undefined : "path://M0,0H14V2H0Z", textStyle: { color: INK_2, fontFamily: FONT }, data: d.series.map((s) => s.name) } : undefined,
    tooltip: {
      ...TOOLTIP,
      trigger: "axis",
      axisPointer: { type: "cross", lineStyle: { color: INK_2, type: "dashed" }, label: { formatter: (p) => fmtNumber(p.value) } },
      valueFormatter: (v) => fmtNumber(v),
    },
    xAxis: { ...axis(d.xLabel), max: d.xMax ?? undefined },
    yAxis: { ...axis(d.yLabel, { log: d.logY }), ...(d.yRange ? { min: d.yRange[0], max: d.yRange[1], splitNumber: 3 } : {}) },
    series,
  };
}

/**
 * Scatter chart. data: { series: [{ name, x, y, labels? }], xLabel, yLabel,
 * logX: false, logY: false }. labels[i] is shown in the tooltip of point i.
 */
export function scatterPlot(el, data) {
  return mount(el, scatterOption, data);
}

function scatterOption(d) {
  const many = d.series.length > 1;
  return {
    ...base({ top: many ? 34 : 18 }),
    legend: many ? { top: 0, textStyle: { color: INK_2, fontFamily: FONT } } : undefined,
    tooltip: {
      ...TOOLTIP,
      trigger: "item",
      formatter: (p) => {
        const s = d.series[p.seriesIndex];
        const label = s.labels ? `${s.labels[p.dataIndex]}<br>` : "";
        return `${label}${d.xLabel} ${fmtNumber(p.value[0])}<br>${d.yLabel} ${fmtNumber(p.value[1])}`;
      },
    },
    xAxis: axis(d.xLabel, { log: d.logX }),
    yAxis: axis(d.yLabel, { log: d.logY }),
    series: d.series.map((s, i) => ({
      type: "scatter",
      name: s.name,
      data: pairs(s.x, s.y),
      symbolSize: 8,
      itemStyle: { color: SERIES[i % SERIES.length], opacity: 0.75 },
      large: s.x.length > 2000,
    })),
  };
}

/**
 * One value per labelled row on a shared axis (log by default), e.g. the
 * re-measured nmse of several runs. data: { rows: [{ label, value, note }],
 * xLabel, logX: true }. A row with value null is listed as "not measured".
 */
export function dotPlot(el, data) {
  el.style.height = `${Math.max(120, 60 + 34 * data.rows.length)}px`;
  return mount(el, dotOption, data);
}

function dotOption(d) {
  const labels = d.rows.map((r) => (r.value === null ? `${r.label} (not measured)` : r.label));
  return {
    ...base({ left: 16, right: 80, containLabel: true }),
    tooltip: {
      ...TOOLTIP,
      trigger: "item",
      formatter: (p) => {
        const r = d.rows[p.dataIndex];
        return `${r.label}<br>${d.xLabel} ${fmtNumber(r.value)}${r.note ? `<br>${r.note}` : ""}`;
      },
    },
    xAxis: axis(d.xLabel, { log: d.logX !== false }),
    yAxis: { ...axis("", { type: "category", data: labels }), inverse: true, axisLabel: { color: INK, fontFamily: FONT, fontSize: 12 }, splitLine: { show: true, lineStyle: { color: GRID } } },
    series: [
      {
        type: "scatter",
        data: d.rows.map((r, i) => (r.value === null ? null : [r.value, i])),
        symbolSize: 10,
        itemStyle: { color: INK, borderColor: "#ffffff", borderWidth: 2 },
        label: { show: true, position: "right", formatter: (p) => fmtNumber(p.value[0]), color: INK_2, fontFamily: FONT },
      },
    ],
  };
}

const coordLabel = (v) => fmtNumber(v, 3);

/**
 * Heatmap of a grid FieldSlice over two axes (rows follow axes[0], drawn
 * upward; columns follow axes[1], drawn to the right, as kd's plot_field draws
 * u(x, t)). opts:
 *   diverging: false   kd_div on a scale symmetric about zero (signed differences);
 *                      otherwise viridis
 *   range: [lo, hi]    the colour scale; default: the shown values
 *   strip: false       a low panel of a stack: a short colour bar beside it, and
 *                      the column axis is labelled only with columnAxis: true
 * null values (non-finite) are left blank.
 */
export function fieldHeatmap(el, slice, opts = {}) {
  // Twice the pixel density hides the hairline seams between narrow cells.
  return mount(el, (s) => heatmapOption(s, opts), slice, { devicePixelRatio: Math.max(2, window.devicePixelRatio || 1) });
}

function valueRange(values, diverging) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v === null) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo === Infinity) return [0, 1];
  if (diverging) {
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    return [-m, m];
  }
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}

/** The smallest and largest finite value of some FieldSlices, for one colour scale. */
export const commonRange = (...slices) => valueRange(slices.flatMap((s) => s.values.flat()), false);

/** Category labels at round values: index of the nearest grid point -> its text. */
function roundTicks(coords, n) {
  const lo = Math.min(...coords);
  const hi = Math.max(...coords);
  const spacing = (hi - lo) / (coords.length - 1);
  // Cells of one size: a round value is written on the cell that holds it. On an
  // uneven grid the cells are not to scale, and each label is its own coordinate.
  const even = coords.every((c, i) => i === 0 || Math.abs(Math.abs(c - coords[i - 1]) - spacing) < 1e-3 * spacing);
  const ticks = new Map();
  if (lo === hi) return ticks.set(0, coordLabel(lo));
  const step = niceStep(hi - lo, n);
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; k += 1) {
    const value = k * step;
    let nearest = 0;
    coords.forEach((c, i) => {
      if (Math.abs(c - value) < Math.abs(coords[nearest] - value)) nearest = i;
    });
    ticks.set(nearest, coordLabel(even ? value : coords[nearest]));
  }
  return ticks;
}

/** A category axis of grid coordinates labelled at round values. */
function gridAxis(name, coords, n, extra = {}) {
  const ticks = roundTicks(coords, n);
  return {
    ...axis(name, { type: "category", data: coords.map(coordLabel) }),
    splitLine: { show: false },
    axisTick: { show: false },
    axisLabel: { color: INK_2, fontFamily: FONT, fontSize: 12, interval: (i) => ticks.has(i), formatter: (_, i) => ticks.get(i), hideOverlap: true },
    ...extra,
  };
}

function heatmapOption(s, { diverging = false, range = null, strip = false, columnAxis = !strip } = {}) {
  const [rowAxis, colAxis] = s.axes;
  const rows = s.coordinates[rowAxis];
  const cols = s.coordinates[colAxis];
  const cells = [];
  const flat = [];
  s.values.forEach((row, i) =>
    row.forEach((v, j) => {
      cells.push([j, i, v === null ? "-" : v]);
      flat.push(v);
    }),
  );
  const [lo, hi] = range ?? valueRange(flat, diverging);
  const scale = [fmtNumber(hi, strip ? 2 : 3), fmtNumber(lo, strip ? 2 : 3)];
  return {
    ...base(strip ? { left: 44, right: 64, top: 4, bottom: columnAxis ? 38 : 6 } : { right: 86, left: 70 }),
    tooltip: {
      ...TOOLTIP,
      trigger: "item",
      formatter: (p) => `${rowAxis} ${coordLabel(rows[p.value[1]])}, ${colAxis} ${coordLabel(cols[p.value[0]])}<br>${s.field} ${p.value[2] === "-" ? "not finite" : fmtNumber(p.value[2])}`,
    },
    xAxis: gridAxis(columnAxis ? colAxis : "", cols, strip ? 5 : 6, columnAxis ? { nameGap: strip ? 22 : 28 } : { axisLabel: { show: false } }),
    yAxis: gridAxis(rowAxis, rows, strip ? 4 : 5, strip ? { nameGap: 26 } : {}),
    visualMap: {
      min: lo,
      max: hi,
      calculable: false,
      orient: "vertical",
      right: strip ? 0 : 8,
      top: strip ? 0 : "middle",
      itemHeight: strip ? 44 : 180,
      itemWidth: strip ? 9 : 12,
      textGap: strip ? 2 : 10,
      text: scale,
      textStyle: { color: INK_2, fontFamily: FONT, fontSize: 12 },
      inRange: { color: diverging ? KD_DIV : VIRIDIS },
    },
    series: [{ type: "heatmap", data: cells, progressive: 0, emphasis: { disabled: true } }],
  };
}

/**
 * Draw any FieldSlice the way its shape asks: one axis gives a line of the
 * values, a grid over two axes a heatmap, scattered points a scatter coloured
 * by value. opts are passed to fieldHeatmap.
 */
export function fieldPlot(el, slice, opts = {}) {
  if (slice.axes.length === 1) {
    const axisName = slice.axes[0];
    return linePlot(el, { series: [{ name: slice.field, x: slice.coordinates[axisName], y: slice.values }], xLabel: axisName, yLabel: slice.field });
  }
  if (slice.topology === "grid") return fieldHeatmap(el, slice, opts);
  return mount(el, scatterFieldOption, slice);
}

function scatterFieldOption(s) {
  const [a, b] = s.axes;
  const xs = s.coordinates[a];
  const ys = s.coordinates[b];
  const [lo, hi] = valueRange(s.values, false);
  return {
    ...base({ right: 86 }),
    tooltip: { ...TOOLTIP, trigger: "item", formatter: (p) => `${a} ${coordLabel(p.value[0])}, ${b} ${coordLabel(p.value[1])}<br>${s.field} ${fmtNumber(p.value[2])}` },
    xAxis: axis(a),
    yAxis: axis(b),
    visualMap: { min: lo, max: hi, dimension: 2, right: 8, top: "middle", itemHeight: 180, itemWidth: 12, text: [fmtNumber(hi, 3), fmtNumber(lo, 3)], textStyle: { color: INK_2, fontFamily: FONT, fontSize: 11 }, inRange: { color: VIRIDIS } },
    series: [{ type: "scatter", symbolSize: 6, data: s.values.map((v, i) => (v === null ? null : [xs[i], ys[i], v])).filter(Boolean), large: s.values.length > 2000 }],
  };
}

/** Dispose every chart drawn inside `root` (the shell calls this on unmount). */
export function disposeWithin(root) {
  for (const el of root.querySelectorAll("[_echarts_instance_]")) {
    const chart = echarts.getInstanceByDom(el);
    if (chart) disposeChart(chart);
  }
}
