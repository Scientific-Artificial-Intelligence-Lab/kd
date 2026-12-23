// The part that the 3-D figures share: when a figure starts, the axes, turning,
// the time control and drawing on demand. A figure module (kdv.js, lorenz.js) says
// what is inside the box. The still picture stays in the page and is only covered
// by the canvas, so a missing WebGL, a failed download or an error leaves it there.

const THREE_URL = new URL("./three-0.188.0.min.js", import.meta.url);
const NEAR = "300px"; // how far outside the window a figure starts to load
const REWIND_SECONDS = 0.7;
const EDGE = 12; // CSS pixels kept free at the top and the bottom of the stage
const RADIANS = Math.PI / 180;
const ELEVATION = { min: 4, max: 90 };
// Drawn marks of the small play button; its name for a screen reader is the text.
const MARKS = {
  Pause: "M3 2h3v10H3zM8 2h3v10H8z",
  Play: "M3 1.5v11L12 7z",
  "Play again": "M7 2.2A4.8 4.8 0 1 0 11.8 7h-1.6A3.2 3.2 0 1 1 7 3.8V6l4-3.1L7 0z",
};
const KEYS = {
  ArrowLeft: [-5, 0],
  ArrowRight: [5, 0],
  ArrowUp: [0, 5],
  ArrowDown: [0, -5],
};
// Which end of the box each edge touches: [first axis, second axis, vertical axis].
const CORNERS = [0, 1].flatMap((a) => [0, 1].flatMap((b) => [0, 1].map((c) => [a, b, c])));

// A figure starts after the page itself has loaded, so it never delays the text.
const pageLoaded = new Promise((resolve) => {
  if (document.readyState === "complete") resolve();
  else addEventListener("load", resolve, { once: true });
});

/**
 * Attach a figure module to its mounts, `<figure data-kd-view="name">`.
 *
 * spec: { data, camera: { azimuth, elevation },
 *         box(shape) -> [width, depth, height] for a stage of that width / height,
 *         axes(data) -> [{ name, min, max, ticks }] for the three box directions,
 *         build(three, stage, data) -> { steps, seconds, time(step), show(step), recolor() } }
 */
export function register(name, spec) {
  if (navigator.connection?.saveData) return;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  for (const figure of document.querySelectorAll(`[data-kd-view="${name}"]`)) {
    let view = null;
    const near = new IntersectionObserver(
      (entries) => {
        if (still.matches || !entries.some((entry) => entry.isIntersecting)) return;
        near.disconnect();
        pageLoaded.then(() => start(figure, spec)).then((started) => {
          view = started;
          if (view) view.setLive(!still.matches);
        });
      },
      { rootMargin: NEAR },
    );
    near.observe(figure);
    still.addEventListener("change", () => {
      if (view) view.setLive(!still.matches);
      else if (!still.matches) {
        near.unobserve(figure);
        near.observe(figure);
      }
    });
  }
}

async function start(figure, spec) {
  const canvas = document.createElement("canvas");
  canvas.className = "kd-view__canvas";
  canvas.setAttribute("aria-hidden", "true");
  // The ground is opaque, but a canvas without alpha loses a strip in browsers that
  // compose the page without a graphics card, when the site header covers a part of it.
  const context = canvas.getContext("webgl2", { antialias: true, alpha: true });
  if (!context) return null;
  const [three, data] = await Promise.all([
    import(THREE_URL),
    fetch(spec.data).then((response) => {
      if (!response.ok) throw new Error(`${spec.data}: ${response.status}`);
      return response.json();
    }),
  ]);
  return new View(figure, canvas, context, spec, three, data);
}

class View {
  constructor(figure, canvas, context, spec, three, data) {
    this.figure = figure;
    this.stage = figure.querySelector(".kd-view__stage");
    this.canvas = canvas;
    this.spec = spec;
    this.three = three;
    this.home = spec.camera;
    this.angles = { ...spec.camera };
    this.live = false;
    this.visible = false;
    this.playing = false;
    this.frame = 0;

    // The colours of view3d.css are sRGB values and are drawn as they are.
    three.ColorManagement.enabled = false;
    this.renderer = new three.WebGLRenderer({ canvas, context });
    this.renderer.outputColorSpace = three.LinearSRGBColorSpace;
    this.scene = new three.Scene();
    this.box = spec.box(this.stage.clientWidth / this.stage.clientHeight);
    this.camera = new three.PerspectiveCamera(20, 1, 0.1, 100);
    this.stage.append(canvas);
    this.readColors();

    this.axes = new Axes(this, spec.axes(data));
    this.content = spec.build(three, this, data);
    this.step = this.content.steps - 1;
    this.addControls();
    this.content.show(this.step);

    this.stage.tabIndex = 0;
    this.stage.setAttribute("role", "group");
    this.stage.setAttribute("aria-label", `${figure.dataset.kdLabel}. Arrow keys turn it, Home resets it.`);
    this.addTurning();
    new ResizeObserver(() => this.resize()).observe(this.stage);
    new MutationObserver(() => {
      this.readColors();
      this.axes.recolor();
      this.content.recolor();
      this.request();
    }).observe(document.body, { attributeFilter: ["data-md-color-scheme"] });
    new IntersectionObserver((entries) => this.setVisible(entries.at(-1)), {
      threshold: [0, 0.6],
    }).observe(this.stage);
    document.fonts.ready.then(() => this.resize());
    canvas.addEventListener("webglcontextlost", () => this.setLive(false));
    this.resize();
  }

  /** Show the canvas, or go back to the still picture. */
  setLive(live) {
    this.live = live;
    if (!live) this.pause();
    this.figure.classList.toggle("is-live", live);
    if (live) this.request();
  }

  /** A position in the box, given as fractions of its three sides. */
  place(a, b, c) {
    const [width, depth, height] = this.box;
    return [(a - 0.5) * width, (c - 0.5) * height, (0.5 - b) * depth];
  }

  readColors() {
    const style = getComputedStyle(this.figure);
    const read = (name) => new this.three.Color(style.getPropertyValue(name).trim());
    this.colors = {};
    for (const name of ["ground", "ink", "axis", "grid", "observed", "discovered", "context"]) {
      this.colors[name] = read(`--kd-view-${name}`);
    }
    // Evenly spaced colours of the surface, and the values at the two ends.
    this.ramp = {
      colors: style.getPropertyValue("--kd-view-ramp").match(/#[0-9a-f]{6}/gi),
      range: style.getPropertyValue("--kd-view-range").trim().split(/\s+/).map(Number),
    };
    this.renderer.setClearColor(this.colors.ground, 1);
  }

  // ---- drawing -----------------------------------------------------------

  /** Draw one frame at the next opportunity; nothing runs between requests. */
  request() {
    if (!this.frame && this.live && this.visible) {
      this.frame = requestAnimationFrame((now) => this.draw(now));
    }
  }

  draw(now) {
    this.frame = 0;
    if (this.playing) this.advance(now);
    if (!this.aimed) {
      this.axes.update();
      this.aim();
      this.aimed = true;
    }
    this.renderer.render(this.scene, this.camera);
    if (this.playing) this.request();
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.stage;
    if (!width || !height) return;
    this.size = [width, height];
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    this.axes.measure();
    this.aimed = false;
    this.request();
  }

  /**
   * Point the camera, and set its distance and centre so that the box and the text
   * around it fill the stage. The side margins are equal and fixed: the text of an
   * axis changes sides as the box turns, and the box must not jump when it does.
   */
  aim() {
    const { camera, size } = this;
    const [width, height] = size;
    const [azimuth, elevation] = [this.angles.azimuth * RADIANS, this.angles.elevation * RADIANS];
    const direction = new this.three.Vector3(
      Math.sin(azimuth) * Math.cos(elevation),
      Math.sin(elevation),
      Math.cos(azimuth) * Math.cos(elevation),
    );
    camera.up.set(
      -Math.sin(azimuth) * Math.sin(elevation),
      Math.cos(elevation),
      -Math.cos(azimuth) * Math.sin(elevation),
    );
    camera.aspect = width / height;
    const radius = Math.hypot(...this.box) / 2;
    const side = this.axes.sideMargin();
    let distance = radius * 6;
    let extent;
    for (let round = 0; round < 9; round += 1) {
      camera.near = Math.max(distance - 1.2 * radius, 0.01);
      camera.far = distance + 1.2 * radius;
      camera.position.copy(direction).multiplyScalar(distance);
      camera.lookAt(0, 0, 0);
      camera.updateMatrixWorld();
      camera.updateProjectionMatrix();
      extent = this.extent(side);
      distance *= Math.max(
        (extent.right - extent.left) / width,
        (extent.bottom - extent.top) / (height - 2 * EDGE),
      );
    }
    const shift = [
      (width - extent.left - extent.right) / 2,
      (height - extent.top - extent.bottom) / 2,
    ];
    camera.projectionMatrix.elements[8] = (-2 * shift[0]) / width;
    camera.projectionMatrix.elements[9] = (2 * shift[1]) / height;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    this.axes.place();
  }

  /** The part of the stage, in CSS pixels, that the box and its text need. */
  extent(side) {
    const corners = CORNERS.map((corner) => this.project(this.place(...corner)));
    const [xs, ys] = [corners.map((c) => c[0]), corners.map((c) => c[1])];
    const text = this.axes.arrange();
    return {
      left: Math.min(...xs) - side,
      right: Math.max(...xs) + side,
      top: Math.min(...ys, text.top),
      bottom: Math.max(...ys, text.bottom),
    };
  }

  /** Screen position, in CSS pixels, of a point of the box. */
  project(position) {
    const point = new this.three.Vector3(...position).project(this.camera);
    return [((point.x + 1) / 2) * this.size[0], ((1 - point.y) / 2) * this.size[1]];
  }

  // ---- time --------------------------------------------------------------

  setVisible(entry) {
    this.visible = entry.isIntersecting;
    if (!this.visible) {
      cancelAnimationFrame(this.frame);
      this.frame = 0;
      this.last = null;
      return;
    }
    if (!this.started && this.live && entry.intersectionRatio >= 0.6) {
      this.started = true;
      this.play();
    }
    this.request();
  }

  /** Run to the end; from the end, first go back to the start. */
  play() {
    this.rewinding = this.step === this.content.steps - 1;
    this.position = this.step;
    this.last = null;
    this.playing = true;
    this.labelButton();
    this.request();
  }

  pause() {
    this.playing = false;
    this.labelButton();
  }

  advance(now) {
    const last = this.content.steps - 1;
    const elapsed = this.last === null ? 0 : (now - this.last) / 1000;
    this.last = now;
    if (this.rewinding) {
      this.position -= (elapsed / REWIND_SECONDS) * last;
      if (this.position <= 0) {
        this.position = 0;
        this.rewinding = false;
      }
    } else {
      this.position = Math.min(last, this.position + (elapsed / this.content.seconds) * last);
    }
    this.show(Math.floor(this.position));
    if (!this.rewinding && this.step === last) this.pause();
  }

  show(step) {
    if (step === this.step) return;
    this.step = step;
    this.content.show(step);
    this.slider.value = step;
    this.labelTime();
  }

  // ---- controls ----------------------------------------------------------

  addControls() {
    const controls = this.figure.querySelector(".kd-view__controls");
    this.button = document.createElement("button");
    this.button.type = "button";
    this.button.addEventListener("click", () => (this.playing ? this.pause() : this.play()));
    this.slider = document.createElement("input");
    Object.assign(this.slider, { type: "range", min: 0, max: this.content.steps - 1, step: 1 });
    this.slider.value = this.step;
    this.slider.setAttribute("aria-label", "Time");
    this.slider.addEventListener("input", () => {
      this.pause();
      this.show(Number(this.slider.value));
      this.labelButton();
      this.request();
    });
    this.time = document.createElement("output");
    // The small figure of the home page has a button only.
    this.small = this.figure.classList.contains("kd-view--small");
    controls.replaceChildren(this.button, ...(this.small ? [] : [this.slider, this.time]));

    this.hint = document.createElement("span");
    this.hint.className = "kd-view__hint";
    this.hint.textContent = "Drag to turn";
    this.reset = document.createElement("button");
    this.reset.type = "button";
    this.reset.className = "kd-view__hint";
    this.reset.textContent = "Reset the view";
    this.reset.hidden = true;
    this.reset.addEventListener("click", (event) => {
      this.turn(this.home.azimuth - this.angles.azimuth, this.home.elevation - this.angles.elevation);
      // The button goes away; a reader who pressed it with a key stays at the figure.
      if (event.detail === 0) this.stage.focus();
      this.reset.hidden = true;
    });
    this.stage.append(this.hint, this.reset);
    this.labelButton();
    this.labelTime();
  }

  labelButton() {
    const atEnd = this.step === this.content.steps - 1;
    const text = this.playing ? "Pause" : atEnd ? "Play again" : "Play";
    if (!this.small) this.button.textContent = text;
    else {
      this.button.setAttribute("aria-label", text);
      this.button.title = text;
      this.button.innerHTML = `<svg viewBox="0 0 14 14" width="14" height="14" aria-hidden="true"><path d="${MARKS[text]}"/></svg>`;
    }
  }

  labelTime() {
    const text = this.content.time(this.step);
    this.time.innerHTML = `<i>t</i> = ${text}`;
    this.slider.setAttribute("aria-valuetext", `t = ${text}`);
  }

  // ---- turning -----------------------------------------------------------

  turn(azimuth, elevation) {
    this.angles.azimuth = (((this.angles.azimuth + azimuth + 180) % 360) + 360) % 360 - 180;
    this.angles.elevation = Math.min(
      ELEVATION.max,
      Math.max(ELEVATION.min, this.angles.elevation + elevation),
    );
    this.hint.hidden = true;
    this.reset.hidden = false;
    this.aimed = false;
    this.request();
  }

  addTurning() {
    const { canvas, stage } = this;
    let from = null;
    // The mouse must not take the keyboard focus: the arrow keys go on scrolling
    // the page unless the reader has moved to the figure with the Tab key.
    canvas.addEventListener("mousedown", (event) => event.preventDefault());
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      from = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!from) return;
      const by = [event.clientX - from[0], event.clientY - from[1]];
      from = [event.clientX, event.clientY];
      // A finger that moves up or down scrolls the page (touch-action: pan-y).
      this.turn(-0.4 * by[0], event.pointerType === "touch" ? 0 : 0.3 * by[1]);
    });
    const release = () => (from = null);
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    stage.addEventListener("keydown", (event) => {
      if (event.target !== stage || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === "Home") this.reset.click();
      else if (KEYS[event.key]) this.turn(...KEYS[event.key]);
      else return;
      event.preventDefault();
    });
  }
}

/**
 * Axis lines, ticks and light grid lines on the floor and the two far walls.
 *
 * The two horizontal axes run along the floor edges nearest to the reader and the
 * vertical axis along the left edge of the drawn box, for every turn of the box.
 * Names and values are page text, so they keep the page's font and size.
 */
class Axes {
  constructor(view, axes) {
    this.view = view;
    this.axes = axes.map((axis) => ({
      ...axis,
      fraction: (value) => (value - axis.min) / (axis.max - axis.min),
      name: this.label(axis.name, "kd-view__name"),
      labels: axis.ticks.map((tick) => this.label(String(tick).replace("-", "−"), "kd-view__tick")),
    }));
    // The grid and the axes lie on the sides of the box, so they are drawn first
    // and never hide the data that touch the same side.
    this.grid = this.segments(1);
    this.lines = this.segments(1.1);
    [this.grid, this.lines].forEach((lines, index) => {
      lines.renderOrder = index - 2;
      lines.material.depthWrite = false;
    });
    this.recolor();
  }

  label(text, className) {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    span.setAttribute("aria-hidden", "true");
    this.view.stage.append(span);
    return span;
  }

  segments(width) {
    const { three, scene } = this.view;
    const material = new three.LineMaterial({ linewidth: width });
    const lines = new three.LineSegments2(new three.LineSegmentsGeometry(), material);
    lines.frustumCulled = false;
    scene.add(lines);
    return lines;
  }

  recolor() {
    this.lines.material.color.copy(this.view.colors.axis);
    this.grid.material.color.copy(this.view.colors.grid);
  }

  measure() {
    for (const axis of this.axes) {
      for (const span of [axis.name, ...axis.labels]) {
        span.halfSize = [span.offsetWidth / 2, span.offsetHeight / 2];
      }
    }
  }

  /** Room to the left and right of the box for values and names, in CSS pixels. */
  sideMargin() {
    const widest = Math.max(...this.axes.flatMap((axis) => axis.labels.map((l) => l.halfSize[0])));
    return 2 * widest + 2 * this.axes[0].name.halfSize[1] + 12;
  }

  update() {
    const azimuth = this.view.angles.azimuth * RADIANS;
    // The side of the box nearest to the reader along each horizontal direction.
    const near = [Math.sin(azimuth) > 0 ? 1 : 0, Math.cos(azimuth) > 0 ? 0 : 1];
    const key = near.join();
    if (key !== this.key) {
      this.key = key;
      this.layout(near);
    }
  }

  layout(near) {
    const far = near.map((side) => 1 - side);
    const outward = near.map((side) => (side ? 1 : -1));
    // The left edge of the drawn box is next to the near corner, clockwise.
    const left = near[0] === near[1] ? [near[0], far[1]] : [far[0], near[1]];
    const leftward = near[0] === near[1] ? [0, -outward[1]] : [-outward[0], 0];
    this.edges = [
      { at: (f) => [f, near[1], 0], out: [0, outward[1], 0] },
      { at: (f) => [near[0], f, 0], out: [outward[0], 0, 0] },
      { at: (f) => [...left, f], out: [...leftward, 0] },
    ];
    const lines = [];
    const grid = [];
    this.axes.forEach((axis, index) => {
      const { at } = this.edges[index];
      lines.push(at(0), at(1));
      for (const tick of axis.ticks) {
        const f = axis.fraction(tick);
        lines.push(at(f), this.tickEnd(index, f));
        if (index === 0) grid.push([f, 0, 0], [f, 1, 0], [f, far[1], 0], [f, far[1], 1]);
        if (index === 1) grid.push([0, f, 0], [1, f, 0], [far[0], f, 0], [far[0], f, 1]);
        if (index === 2) grid.push([0, far[1], f], [1, far[1], f], [far[0], 0, f], [far[0], 1, f]);
      }
    });
    this.set(this.lines, lines);
    this.set(this.grid, grid);
  }

  /** End of a tick mark, as fractions of the box; ticks have one length in space. */
  tickEnd(index, fraction) {
    const { at, out } = this.edges[index];
    const { box } = this.view;
    const length = 0.009 * Math.max(...box);
    return at(fraction).map((value, side) => value + (out[side] * length) / box[side]);
  }

  set(lines, points) {
    lines.geometry.dispose();
    lines.geometry = new this.view.three.LineSegmentsGeometry();
    lines.geometry.setPositions(points.flatMap((point) => this.view.place(...point)));
  }

  /** Find a place for every name and value; returns the height that they take up. */
  arrange() {
    const { view } = this;
    const screen = (point) => view.project(view.place(...point));
    const extent = { top: Infinity, bottom: -Infinity };
    const put = (span, at, shown) => {
      span.at = at;
      span.shown = shown;
      if (!shown) return;
      extent.top = Math.min(extent.top, at[1] - span.halfSize[1]);
      extent.bottom = Math.max(extent.bottom, at[1] + span.halfSize[1]);
    };
    this.axes.forEach((axis, index) => {
      const { at } = this.edges[index];
      const [start, end, middle] = [at(0), at(1), at(0.5)].map(screen);
      const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
      const shown = length > 48;
      // Away from the box, at a right angle to the drawn axis.
      const outside = screen(this.tickEnd(index, 0.5));
      let normal = [end[1] - start[1], start[0] - end[0]].map((v) => v / length);
      const side = normal[0] * (outside[0] - middle[0]) + normal[1] * (outside[1] - middle[1]);
      if (side < 0) normal = normal.map((v) => -v);
      const reach = (span) =>
        Math.abs(normal[0]) * span.halfSize[0] + Math.abs(normal[1]) * span.halfSize[1];
      const away = (base, by) => base.map((v, k) => v + normal[k] * by);
      let previous = null;
      axis.labels.forEach((span, i) => {
        const tick = screen(this.tickEnd(index, axis.fraction(axis.ticks[i])));
        const place = away(tick, reach(span) + 4);
        const clear =
          !previous ||
          Math.abs(place[0] - previous.at[0]) > span.halfSize[0] + previous.halfSize[0] + 4 ||
          Math.abs(place[1] - previous.at[1]) > 1.6 * span.halfSize[1];
        put(span, place, shown && clear);
        if (span.shown) previous = span;
      });
      const widest = Math.max(...axis.labels.map(reach));
      put(axis.name, away(outside, 2 * widest + reach(axis.name) + 8), shown);
    });
    return extent;
  }

  /** Move the text to its places, once the camera is final. */
  place() {
    this.arrange();
    for (const axis of this.axes) {
      for (const span of [axis.name, ...axis.labels]) {
        const [left, top] = span.at.map((v, k) => (v - span.halfSize[k]).toFixed(1));
        span.style.visibility = span.shown ? "" : "hidden";
        span.style.transform = `translate(${left}px, ${top}px)`;
      }
    }
  }
}

/** Undo the differences that keep a data file small; one array per row. */
export function decode(values, rows, quantum, order) {
  const length = values.length / rows;
  return Array.from({ length: rows }, (_, row) => {
    const line = Float64Array.from(values.slice(row * length, (row + 1) * length));
    for (let pass = 0; pass < order; pass += 1) {
      for (let i = 1; i < length; i += 1) line[i] += line[i - 1];
    }
    return line.map((value) => value * quantum);
  });
}
