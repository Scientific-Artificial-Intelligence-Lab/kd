// The adjustable equation: two coefficients, the solution they give and its difference
// from the data. The coefficients are set in the equation itself, on the scale under
// each number, or by the point in the error map; all three change the same two values.
import { observedField } from "./data.js";

const TEXT = {
  kdv: {
    name: "KdV",
    terms: ["u\\,u_x", "u_{xxx}"],
    spoken: ["Coefficient of u u_x", "Coefficient of u_xxx"],
    digits: [2, 4],
    ticks: [[-2, -1.5, -1, -0.5, 0], [-0.005, -0.004, -0.003, -0.002, -0.001]],
    range: [-1.45, 2.85],
    tries: [
      ["Recovered", null, "With the recovered coefficients, the solution coincides with the data."],
      ["Less dispersion", [-1, -0.0008], "With a third of the dispersion, the cosine breaks up into more and narrower solitary waves."],
      ["Slower steepening", [-0.5, -0.0025], "With half the coefficient of $u\\,u_x$, the cosine steepens later and develops fewer solitary waves."],
      ["Linear equation", [0, -0.0025], "Without the term $u\\,u_x$, the cosine keeps its shape. The solitary waves need both terms."],
    ],
  },
  burgers: {
    name: "Burgers",
    terms: ["u\\,u_x", "u_{xx}"],
    spoken: ["Coefficient of u u_x", "Coefficient of u_xx"],
    digits: [2, 3],
    ticks: [[-2, -1.5, -1, -0.5, 0], [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]],
    range: [-1.12, 1.12],
    tries: [
      ["Recovered", null, "With the recovered coefficients, the solution coincides with the data."],
      ["Less viscosity", [-1, 0.03], "With a third of the viscosity, the front at $x = 0$ is steeper. Away from it, the solution stays close to the data."],
      ["More viscosity", [-1, 0.3], "With three times the viscosity, the front is wider and the wave decays faster."],
      ["Diffusion only", [0, 0.1], "Without the term $u\\,u_x$, no front forms. The sine wave keeps its shape and decays."],
    ],
  },
};
const HINT = "Drag a number, a scale or the point in the error map.";
const LEVELS = [0.1, 0.2, 0.4, 0.6, 0.8, 1];
const MAP_LIMIT = 1.3; // the error at the dark end of the map colours
const GLIDE_MS = 900;
const PLAY_MS = 5000;

const still = matchMedia("(prefers-reduced-motion: reduce)");
const minus = (text) => text.replace("-", "−");
const element = (tag, name, parent, text) => {
  const node = document.createElement(tag);
  if (name) node.className = `kd-adjust__${name}`;
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
};
const math = (source, parent) => {
  const node = element("span", "", parent);
  katex.render(source, node, { throwOnError: false });
  return node;
};

/** Text in which $...$ is an equation. */
const prose = (text, node) => {
  node.replaceChildren();
  text.split("$").forEach((part, i) => (i % 2 ? math(part, node) : node.append(part)));
};

/** 256 colours between evenly spaced stops, as packed pixels. */
function table(stops) {
  const rgb = stops.map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)));
  return Uint32Array.from({ length: 256 }, (_, i) => {
    const place = (i / 255) * (rgb.length - 1);
    const low = Math.min(Math.floor(place), rgb.length - 2);
    const [r, g, b] = rgb[low].map((v, c) => Math.round(v + (rgb[low + 1][c] - v) * (place - low)));
    return (255 << 24) | (b << 16) | (g << 8) | r;
  });
}

/** A picture whose pixels are values; `cell(column, row)` counts rows from the top. */
class Raster {
  constructor(width, height) {
    this.canvas = Object.assign(document.createElement("canvas"), { width, height });
    this.context = this.canvas.getContext("2d");
    this.image = this.context.createImageData(width, height);
    this.pixels = new Uint32Array(this.image.data.buffer);
  }

  fill(cell, low, high, colors) {
    const { width, height } = this.canvas;
    for (let row = 0, i = 0; row < height; row++) {
      for (let column = 0; column < width; column++, i++) {
        const share = (cell(column, row) - low) / (high - low);
        this.pixels[i] = colors[Math.max(0, Math.min(255, Math.round(share * 255)))];
      }
    }
    this.context.putImageData(this.image, 0, 0);
  }
}

/** Line segments of the level lines of a grid of values (marching squares). */
function levelLines(values, columns, rows, level) {
  const at = (i, j) => values[i * rows + j];
  const segments = [];
  for (let i = 0; i < columns - 1; i++) {
    for (let j = 0; j < rows - 1; j++) {
      const corners = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
      const points = [];
      corners.forEach(([p, q], side) => {
        const [r, s] = corners[(side + 1) % 4];
        const from = at(p, q);
        const to = at(r, s);
        if (from < level !== to < level) {
          const f = (level - from) / (to - from);
          points.push([p + (r - p) * f, q + (s - q) * f]);
        }
      });
      for (let k = 0; k + 1 < points.length; k += 2) segments.push([points[k], points[k + 1]]);
    }
  }
  return segments;
}

/** Three points between every two values, on the cubic through their neighbours. */
function smooth(values) {
  const last = values.length - 1;
  const fine = new Float32Array(4 * last + 1);
  for (let i = 0; i < last; i++) {
    const [p, q, r, s] = [Math.max(i - 1, 0), i, i + 1, Math.min(i + 2, last)].map((k) => values[k]);
    for (let j = 0; j < 4; j++) {
      const f = j / 4;
      fine[4 * i + j] = q + (f * (r - p + f * (2 * p - 5 * q + 4 * r - s + f * (3 * (q - r) + s - p)))) / 2;
    }
  }
  fine[4 * last] = values[last];
  return fine;
}

class Page {
  constructor(root) {
    this.root = root;
    this.files = new Map();
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => this.receive(data);
    this.worker.onerror = () => this.fail();
    this.build();
    this.readColors();
    new MutationObserver(() => {
      this.readColors();
      this.draw();
    }).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    new ResizeObserver(() => this.draw()).observe(root);
    const asked = location.hash.slice(1);
    this.open(asked in TEXT ? asked : "kdv");
  }

  build() {
    this.root.replaceChildren();
    const root = element("div", "body", this.root);

    const top = element("div", "top", root);
    this.choice = element("div", "choice", top);
    this.choice.setAttribute("role", "group");
    this.choice.setAttribute("aria-label", "Equation");
    for (const [name, text] of Object.entries(TEXT)) {
      const button = element("button", "", this.choice, text.name);
      button.type = "button";
      button.dataset.name = name;
      button.onclick = () => this.open(name);
    }

    const law = element("div", "law", root);
    math("u_t =", element("div", "lhs", law));
    this.terms = [0, 1].map((index) => this.buildTerm(law, index));

    const tries = element("div", "tries", root);
    this.tries = element("div", "buttons", tries);
    this.note = element("p", "note", tries, HINT);
    this.note.setAttribute("aria-live", "polite");

    const fields = element("div", "fields", root);
    this.fields = [
      this.buildField(fields, "observed", "Data", "ramp"),
      this.buildField(fields, "discovered", "Equation", "ramp"),
      this.buildField(fields, "difference", "Difference", "difference-ramp"),
    ];
    this.error = element("output", "error", this.fields[2].title);
    this.error.setAttribute("aria-label", "Relative error");

    const lower = element("div", "lower", root);
    const profile = element("figure", "profile", lower);
    const head = element("div", "head", profile);
    this.time = element("figcaption", "title", head);
    const control = element("div", "time", head);
    this.play = element("button", "", control, "Play");
    this.play.type = "button";
    this.play.onclick = () => (this.playing ? this.stop() : this.start());
    this.slider = element("input", "", control);
    Object.assign(this.slider, { type: "range", min: 0, step: 1 });
    this.slider.setAttribute("aria-label", "Time");
    this.slider.oninput = () => {
      this.stop();
      this.setRow(Number(this.slider.value));
    };
    this.profile = element("canvas", "", profile);
    this.profile.setAttribute("role", "img");

    const map = element("figure", "map", lower);
    element("figcaption", "title", element("div", "head", map), "Error map");
    this.map = element("canvas", "", map);
    this.map.setAttribute("role", "img");
    this.names = [element("span", "across", map), element("span", "up", map)];
    this.dragMap();
  }

  /** One term: its number, which can be dragged, its derivative, and a scale. */
  buildTerm(law, index) {
    const term = element("div", "term", law);
    const line = element("div", "line", term);
    const number = element("span", "number", line);
    const symbol = element("span", "symbol", line);
    const scale = element("div", "scale", term);
    const input = element("input", "", scale);
    input.type = "range";
    const ticks = element("div", "ticks", scale);
    input.oninput = () => this.choose(index, Number(input.value));
    // A drag on the number moves it by as much as the same drag on the scale.
    let from = null;
    number.onpointerdown = (event) => {
      from = { x: event.clientX, value: this.values[index] };
      number.setPointerCapture(event.pointerId);
      event.preventDefault();
      input.focus({ preventScroll: true });
    };
    number.onpointermove = (event) => {
      if (!from) return;
      const [first, last] = this.limits(index);
      const width = scale.clientWidth - 16;
      this.choose(index, from.value + ((event.clientX - from.x) / width) * (last - first));
    };
    number.onpointerup = number.onpointercancel = () => (from = null);
    return { number, symbol, input, ticks };
  }

  buildField(parent, role, title, ramp) {
    const figure = element("figure", "field", parent);
    figure.dataset.role = role;
    const head = element("div", "head", figure);
    const caption = element("figcaption", "title", head, title);
    const key = element("span", "key", head);
    const low = element("span", "", key);
    element("span", ramp, key);
    const high = element("span", "", key);
    const canvas = element("canvas", "", figure);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `${title} over time and space`);
    const move = (event) => {
      if (!this.data) return;
      const box = canvas.getBoundingClientRect();
      const share = (event.clientX - box.left - canvas.plot.left) / canvas.plot.width;
      this.stop();
      this.setRow(Math.round(share * (this.data.t.n - 1)));
    };
    canvas.onpointerdown = (event) => {
      canvas.setPointerCapture(event.pointerId);
      move(event);
    };
    canvas.onpointermove = (event) => {
      if (canvas.hasPointerCapture(event.pointerId)) move(event);
    };
    return { figure, title: caption, low, high, canvas };
  }

  dragMap() {
    const { map } = this;
    const move = (event) => {
      const box = map.getBoundingClientRect();
      const { left, top, width, height } = map.plot;
      const [a0, a1] = this.limits(0);
      const [b0, b1] = this.limits(1);
      this.choose(0, a0 + ((event.clientX - box.left - left) / width) * (a1 - a0));
      this.choose(1, b1 - ((event.clientY - box.top - top) / height) * (b1 - b0));
    };
    map.onpointerdown = (event) => {
      if (!this.data) return;
      map.setPointerCapture(event.pointerId);
      move(event);
    };
    map.onpointermove = (event) => {
      if (map.hasPointerCapture(event.pointerId)) move(event);
    };
  }

  limits(index) {
    return this.data[index ? "b" : "a"];
  }

  readColors() {
    const style = getComputedStyle(this.root);
    const read = (name) => style.getPropertyValue(`--kd-adjust-${name}`).trim();
    const stops = (name) => read(name).match(/#[0-9a-f]{6}/gi);
    this.colors = Object.fromEntries(
      ["observed", "discovered", "point", "ink", "ink-2", "axis", "grid", "ground", "above", "below"].map(
        (name) => [name, read(name)],
      ),
    );
    this.tables = {
      field: table(stops("ramp")),
      difference: table(stops("difference-ramp")),
      map: table(stops("map-ramp")),
    };
    this.font = `13px ${style.fontFamily}`;
    this.stale = true;
  }

  async open(name) {
    this.asked = name;
    for (const button of this.choice.children)
      button.setAttribute("aria-pressed", String(button.dataset.name === name));
    try {
      if (!this.files.has(name)) {
        const answer = await fetch(new URL(`./${name}.json`, import.meta.url));
        if (!answer.ok) throw new Error(answer.statusText);
        const data = await answer.json();
        data.observed = observedField(data);
        this.files.set(name, data);
      }
    } catch {
      this.fail();
      return;
    }
    if (this.asked !== name) return;
    this.stop();
    this.glide = null;
    this.name = name;
    this.data = this.files.get(name);
    this.solution = null;
    this.busy = false;
    this.fresh = true;
    this.stale = true;
    this.describe();
    this.values = [...this.data.found];
    this.setRow(Math.round(0.8 * (this.data.t.n - 1)));
    this.choose(0, this.values[0]);
  }

  /** The parts of the page that depend on the equation and not on the coefficients. */
  describe() {
    const text = TEXT[this.name];
    this.terms.forEach(({ symbol, input, ticks }, index) => {
      for (const node of [symbol, this.names[index]]) {
        node.replaceChildren();
        math(text.terms[index], node);
      }
      const [min, max, step] = this.limits(index);
      Object.assign(input, { min, max, step });
      input.setAttribute("aria-label", text.spoken[index]);
      ticks.replaceChildren();
      const place = (node, value) => node.style.setProperty("--at", (value - min) / (max - min));
      for (const value of text.ticks[index]) {
        const tick = element("span", "tick", ticks, minus(String(value)));
        place(tick, value);
      }
      const found = element("button", "found", ticks, "recovered");
      found.type = "button";
      found.title = "Return to the recovered value";
      found.setAttribute("aria-label", `Return to the recovered value ${this.format(index, this.data.found[index])}`);
      place(found, this.data.found[index]);
      found.onclick = () => this.glideTo(this.values.map((v, i) => (i === index ? this.data.found[i] : v)));
    });
    this.tries.replaceChildren(
      ...text.tries.map(([label, values, note]) => {
        const button = element("button", "", null, label);
        button.type = "button";
        button.onclick = () => {
          this.glideTo(values ?? this.data.found);
          prose(note, this.note);
        };
        return button;
      }),
    );
    this.note.textContent = HINT;
    const end = this.limit().toFixed(1);
    for (const { low, high } of this.fields) {
      low.textContent = `−${end}`;
      high.textContent = end;
    }
    this.slider.max = this.data.t.n - 1;
  }

  /** The ends of the field colours: the largest |u| of the data. */
  limit() {
    this.data.limit ??= this.data.observed.reduce((most, v) => Math.max(most, Math.abs(v)), 0);
    return this.data.limit;
  }

  format(index, value) {
    return minus(value.toFixed(TEXT[this.name].digits[index]));
  }

  /** A value chosen by hand: kept on the steps of the scale. */
  choose(index, value) {
    this.glide = null;
    this.note.textContent = HINT;
    const [first, last, step] = this.limits(index);
    const steps = Math.round((Math.max(first, Math.min(last, value)) - first) / step);
    const values = [...this.values];
    values[index] = Number((first + steps * step).toFixed(6));
    this.set(values);
  }

  /** Move to other values within a second, so that the change of the solution is seen. */
  glideTo(target) {
    const from = [...this.values];
    if (still.matches) {
      this.set([...target]);
      return;
    }
    const start = performance.now();
    const token = (this.glide = {});
    const step = (now) => {
      if (this.glide !== token) return;
      const share = Math.min(1, (now - start) / GLIDE_MS);
      const eased = share < 0.5 ? 2 * share * share : 1 - 2 * (1 - share) ** 2;
      this.set(share === 1 ? [...target] : from.map((v, i) => v + (target[i] - v) * eased));
      if (share < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  set(values) {
    this.values = values;
    this.terms.forEach(({ number, input }, index) => {
      const text = this.format(index, values[index]);
      // The second number carries its sign as the operator between the two terms.
      number.textContent = index === 1 ? text.replace(/^−?/, (sign) => `${sign || "+"}\u2009`) : text;
      input.value = values[index];
      input.setAttribute("aria-valuetext", text);
    });
    this.request();
    this.drawMap();
  }

  request() {
    if (this.busy) return;
    this.busy = true;
    const [a, b] = this.values;
    this.worker.postMessage({ name: this.name, a, b, data: this.fresh ? this.data : undefined });
    this.fresh = false;
  }

  receive({ name, a, b, solution, error }) {
    if (name !== this.name || !this.data) return;
    this.busy = false;
    this.solution = solution;
    this.error.textContent = `error ${(100 * error).toFixed(1)} %`;
    this.root.dataset.ready = "";
    this.draw();
    if (a !== this.values[0] || b !== this.values[1]) this.request();
  }

  setRow(row) {
    this.row = Math.max(0, Math.min(this.data.t.n - 1, row));
    this.slider.value = this.row;
    const { first, last, n } = this.data.t;
    const t = first + ((last - first) * this.row) / (n - 1);
    this.time.textContent = `Profile at t = ${t.toFixed(2)}`;
    this.slider.setAttribute("aria-valuetext", `t = ${t.toFixed(2)}`);
    this.draw();
  }

  start() {
    const end = this.data.t.n - 1;
    const from = this.row === end ? 0 : this.row;
    const began = performance.now();
    this.playing = true;
    this.play.textContent = "Pause";
    const step = (now) => {
      if (!this.playing) return;
      this.setRow(from + Math.floor(((now - began) / PLAY_MS) * end));
      if (this.row === end) this.stop();
      else requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  stop() {
    this.playing = false;
    this.play.textContent = "Play";
  }

  fail() {
    this.root.replaceChildren(
      element("p", "", null, "The data of this figure could not be loaded. Reload the page to try again."),
    );
  }

  /** At most one drawing per frame. */
  draw() {
    if (this.waiting) return;
    this.waiting = true;
    requestAnimationFrame(() => {
      this.waiting = false;
      if (!this.data || !this.solution) return;
      this.drawFields();
      this.drawProfile();
      this.drawMap();
    });
  }

  /** The context of a canvas at the pixels of the screen, cleared, and its plot area. */
  prepare(canvas, { left, right, top, bottom }) {
    const ratio = devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = this.font;
    context.fillStyle = this.colors["ink-2"];
    canvas.plot = { left, top, width: width - left - right, height: height - top - bottom };
    return context;
  }

  drawFields() {
    const { data, solution, tables, colors } = this;
    const nx = data.x.n;
    const nt = data.t.n;
    const limit = this.limit();
    this.rasters ??= [0, 1, 2].map(() => new Raster(nt, nx));
    const value = (field) => (column, row) => field[column * nx + nx - 1 - row];
    const seen = value(data.observed);
    const solved = value(solution);
    if (this.stale) this.rasters[0].fill(seen, -limit, limit, tables.field);
    this.stale = false;
    this.rasters[1].fill(solved, -limit, limit, tables.field);
    this.rasters[2].fill((c, r) => solved(c, r) - seen(c, r), -limit, limit, tables.difference);
    this.fields.forEach(({ figure, canvas }, index) => {
      const gutter = parseFloat(getComputedStyle(figure).getPropertyValue("--gutter"));
      const context = this.prepare(canvas, { left: gutter, right: 0, top: 0, bottom: 22 });
      const { left, top, width, height } = canvas.plot;
      context.imageSmoothingQuality = "high";
      context.drawImage(this.rasters[index].canvas, left, top, width, height);
      const at = left + (this.row / (nt - 1)) * width;
      context.fillStyle = colors.ink;
      context.fillRect(Math.min(at, left + width - 1.5) - 0.5, top, 1.5, height);
      context.fillStyle = colors["ink-2"];
      this.axis(context, canvas.plot, data.t, "t", false);
      if (gutter) this.axis(context, canvas.plot, data.x, "x", true);
    });
  }

  /** The two ends of an axis, and its name between them. */
  axis(context, { left, top, width, height }, { first, last, n }, name, vertical) {
    // A periodic x ends one step before the end of its interval.
    const end = vertical || name === "x" ? last + (last - first) / (n - 1) : last;
    const ends = [first, end].map((v) => minus(String(Number(v.toFixed(2)))));
    ends.forEach((text, i) => {
      if (vertical) {
        context.textAlign = "right";
        context.textBaseline = i ? "top" : "bottom";
        context.fillText(text, left - 6, top + height * (1 - i) + (i ? -1 : 2));
      } else {
        context.textAlign = i ? "right" : "left";
        context.textBaseline = "top";
        context.fillText(text, left + width * i, top + height + 6);
      }
    });
    context.font = "italic 17px KaTeX_Math, serif";
    context.textAlign = vertical ? "right" : "center";
    context.textBaseline = vertical ? "middle" : "top";
    if (vertical) context.fillText(name, left - 8, top + height / 2);
    else context.fillText(name, left + width / 2, top + height + 3);
    context.font = this.font;
  }

  drawProfile() {
    const { data, solution, colors, row, profile } = this;
    const nx = data.x.n;
    const slice = (field) => smooth(field.subarray(row * nx, (row + 1) * nx));
    const seen = slice(data.observed);
    const solved = slice(solution);
    const points = seen.length;
    const context = this.prepare(profile, { left: 34, right: 0, top: 6, bottom: 22 });
    const { left, top, width, height } = profile.plot;
    const [low, high] = TEXT[this.name].range;
    const x = (i) => left + (i / (points - 1)) * width;
    const y = (u) => top + (1 - (u - low) / (high - low)) * height;

    context.lineWidth = 1;
    for (let u = Math.ceil(low); u <= high; u++) {
      context.strokeStyle = u === 0 ? colors.axis : colors.grid;
      context.beginPath();
      context.moveTo(left, Math.round(y(u)) + 0.5);
      context.lineTo(left + width, Math.round(y(u)) + 0.5);
      context.stroke();
      context.textAlign = "right";
      context.textBaseline = "middle";
      context.fillText(minus(String(u)), left - 8, y(u));
    }

    context.save();
    context.beginPath();
    context.rect(left, 0, width, top + height);
    context.clip();
    // The area between the curves, in the two colours of the difference picture.
    for (const [color, sign] of [[colors.above, 1], [colors.below, -1]]) {
      context.fillStyle = color;
      context.beginPath();
      for (let i = 0; i < points; i++) context.lineTo(x(i), y(seen[i] + sign * Math.max(0, sign * (solved[i] - seen[i]))));
      for (let i = points - 1; i >= 0; i--) context.lineTo(x(i), y(seen[i]));
      context.fill();
    }
    const curve = (values, color, thickness) => {
      context.strokeStyle = color;
      context.lineWidth = thickness;
      context.lineJoin = "round";
      context.beginPath();
      values.forEach((u, i) => context.lineTo(x(i), y(u)));
      context.stroke();
    };
    curve(seen, colors.observed, 4.5);
    curve(solved, colors.discovered, 1.75);
    context.restore();
    context.fillStyle = colors["ink-2"];
    this.axis(context, profile.plot, data.x, "x", false);
    profile.setAttribute("aria-label", `${this.time.textContent}: data and solution over x`);
  }

  drawMap() {
    const { data, colors, map } = this;
    if (!map.clientWidth || !this.solution) return;
    const context = this.prepare(map, { left: 58, right: 10, top: 10, bottom: 22 });
    const { left, top, width, height } = map.plot;
    const [columns, rows] = data.map.steps.map((n) => n + 1);
    const error = data.map.error;
    if (this.mapped !== this.name || this.mapTable !== this.tables.map) {
      this.mapRaster = new Raster(columns, rows);
      this.mapRaster.fill((c, r) => error[c * rows + rows - 1 - r] / 1000, 0, MAP_LIMIT, this.tables.map);
      this.mapped = this.name;
      this.mapTable = this.tables.map;
      data.lines ??= LEVELS.map((level) => levelLines(error, columns, rows, 1000 * level));
    }
    // Values are at the grid points: the outer half cells lie outside of the frame.
    context.imageSmoothingQuality = "high";
    context.drawImage(this.mapRaster.canvas, 0.5, 0.5, columns - 1, rows - 1, left, top, width, height);
    const place = ([i, j]) => [left + (i / (columns - 1)) * width, top + (1 - j / (rows - 1)) * height];
    context.strokeStyle = colors.ink;
    context.lineWidth = 0.75;
    context.globalAlpha = 0.55;
    context.beginPath();
    for (const [from, to] of data.lines.flat()) {
      context.moveTo(...place(from));
      context.lineTo(...place(to));
    }
    context.stroke();
    context.globalAlpha = 1;
    this.levelNames(context, place);

    const spot = (values) =>
      place(values.map((v, i) => ((v - this.limits(i)[0]) / (this.limits(i)[1] - this.limits(i)[0])) * data.map.steps[i]));
    const [fx, fy] = spot(data.found);
    context.strokeStyle = colors.ink;
    context.lineWidth = 1.5;
    context.beginPath();
    context.moveTo(fx - 6, fy);
    context.lineTo(fx + 6, fy);
    context.moveTo(fx, fy - 6);
    context.lineTo(fx, fy + 6);
    context.stroke();
    const [px, py] = spot(this.values);
    context.beginPath();
    context.arc(px, py, 8, 0, 2 * Math.PI);
    context.lineWidth = 5;
    context.strokeStyle = "#ffffff";
    context.stroke();
    context.lineWidth = 2.5;
    context.strokeStyle = colors.point;
    context.stroke();

    context.fillStyle = colors["ink-2"];
    context.textBaseline = "top";
    this.limits(0).slice(0, 2).forEach((value, i) => {
      context.textAlign = i ? "right" : "left";
      context.fillText(minus(String(value)), left + i * width, top + height + 6);
    });
    this.limits(1).slice(0, 2).forEach((value, i) => {
      context.textBaseline = i ? "top" : "bottom";
      context.textAlign = "right";
      context.fillText(minus(String(value)), left - 6, top + (1 - i) * height + (i ? -1 : 2));
    });
    map.setAttribute("aria-label", "Relative error over the two coefficients");
  }

  /** The value of each level line, where it crosses the row of the found pair. */
  levelNames(context, place) {
    const { map, found, a, b } = this.data;
    const [columns, rows] = map.steps.map((n) => n + 1);
    const row = Math.round(((found[1] - b[0]) / (b[1] - b[0])) * map.steps[1]);
    const middle = Math.round(((found[0] - a[0]) / (a[1] - a[0])) * map.steps[0]);
    context.save();
    context.font = this.font.replace("13px", "12px");
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.lineWidth = 3;
    context.lineJoin = "round";
    // A name takes about four steps of the grid; the found pair keeps its cross free.
    const taken = [middle];
    for (const level of LEVELS) {
      for (const side of [1, -1]) {
        let i = middle;
        while (i > 0 && i < columns - 1 && map.error[(i + side) * rows + row] < 1000 * level) i += side;
        if (i < 2 || i > columns - 3 || taken.some((other) => Math.abs(other - i) < 4)) continue;
        taken.push(i);
        const [x, y] = place([i + side / 2, row]);
        context.strokeStyle = "#ffffffb0";
        context.strokeText(`${100 * level} %`, x, y);
        context.fillStyle = "#0b0b0b";
        context.fillText(`${100 * level} %`, x, y);
        break;
      }
    }
    context.restore();
  }
}

for (const root of document.querySelectorAll("[data-kd-adjust]")) new Page(root);
