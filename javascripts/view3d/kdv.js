// The KdV field as a surface that grows with time. On it lie the profiles of the
// recovered equation, integrated from the first profile of the data.
import { decode, register } from "./stage.js";

const LAW_TIMES = 10; // equal intervals between the profiles that stay drawn

register("kdv", {
  data: new URL("./kdv.json", import.meta.url),
  // The three axes have separate scales; x takes the width that the stage has.
  box: (shape) => [Math.min(3.6, Math.max(2, 1.6 * shape)), 1.7, shape < 1.3 ? 1 : 0.8],
  camera: { azimuth: 22, elevation: 27 },

  axes: () => [
    { name: "x", min: -1, max: 1, ticks: [-1, -0.5, 0, 0.5, 1] },
    { name: "t", min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] },
    { name: "u", min: -1, max: 2.4, ticks: [-1, 0, 1, 2] },
  ],

  build(three, stage, data) {
    const [width, steps] = [data.x.n, data.t.n];
    const quads = (width - 1) * (steps - 1);
    const observed = decode(data.observed, width, data.quantum, 2);
    const excess = decode(data.discovered_minus_observed, width, data.quantum, 1);
    const [xAxis, tAxis, uAxis] = this.axes();
    const fraction = (axis, value) => (value - axis.min) / (axis.max - axis.min);
    const coordinate = (axis, i) => axis.first + ((axis.last - axis.first) * i) / (axis.n - 1);
    const at = (i, step, u) =>
      stage.place(
        fraction(xAxis, coordinate(data.x, i)),
        fraction(tAxis, coordinate(data.t, step)),
        fraction(uAxis, u),
      );

    // One vertex per recorded value, coloured by that value (see recolor).
    const positions = new Float32Array(3 * width * steps);
    const colors = new Uint8Array(3 * width * steps);
    for (let step = 0; step < steps; step += 1) {
      for (let i = 0; i < width; i += 1) {
        positions.set(at(i, step, observed[i][step]), 3 * (step * width + i));
      }
    }
    const index = new Uint32Array(6 * quads);
    for (let quad = 0; quad < quads; quad += 1) {
      const a = Math.floor(quad / (width - 1)) * width + (quad % (width - 1));
      const b = a + width;
      index.set([a, a + 1, b, a + 1, b + 1, b], 6 * quad);
    }
    const geometry = new three.BufferGeometry();
    geometry.setAttribute("position", new three.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new three.BufferAttribute(colors, 3, true));
    geometry.setIndex(new three.BufferAttribute(index, 1));
    const surface = new three.Mesh(
      geometry,
      new three.MeshBasicMaterial({
        vertexColors: true,
        side: three.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 4,
      }),
    );
    surface.frustumCulled = false;

    // Profiles of the recovered equation, as line pieces between neighbours in x.
    const profile = (step) => {
      const pieces = [];
      for (let i = 1; i < width; i += 1) {
        for (const k of [i - 1, i]) pieces.push(...at(k, step, observed[k][step] + excess[k][step]));
      }
      return pieces;
    };
    const line = (pieces, linewidth) => {
      const lines = new three.LineSegments2(
        new three.LineSegmentsGeometry().setPositions(pieces),
        new three.LineMaterial({ linewidth }),
      );
      lines.frustumCulled = false;
      stage.scene.add(lines);
      return lines;
    };
    const every = (steps - 1) / LAW_TIMES;
    const kept = line(
      Array.from({ length: LAW_TIMES + 1 }, (_, k) => profile(k * every)).flat(),
      1.4,
    );
    const front = line(profile(steps - 1), 2.4);
    stage.scene.add(surface);

    const content = {
      steps,
      seconds: 8,
      time: (step) => coordinate(data.t, step).toFixed(2),
      show(step) {
        geometry.setDrawRange(0, 6 * (width - 1) * step);
        kept.geometry.instanceCount = (width - 1) * (Math.floor(step / every) + 1);
        const buffer = front.geometry.attributes.instanceStart.data;
        buffer.array.set(profile(step));
        buffer.needsUpdate = true;
      },
      recolor() {
        for (const lines of [kept, front]) lines.material.color.copy(stage.colors.discovered);
        const [low, high] = stage.ramp.range;
        const stops = stage.ramp.colors.map((color) =>
          [1, 3, 5].map((k) => parseInt(color.slice(k, k + 2), 16)),
        );
        // 1024 shades between the stops, then one of them for every value.
        const shades = Array.from({ length: 1024 }, (_, shade) => {
          const place = (shade / 1023) * (stops.length - 1);
          const below = Math.min(stops.length - 2, Math.floor(place));
          return stops[below].map((v, k) =>
            Math.round(v + (place - below) * (stops[below + 1][k] - v)),
          );
        });
        for (let step = 0; step < steps; step += 1) {
          for (let i = 0; i < width; i += 1) {
            const part = (observed[i][step] - low) / (high - low);
            const shade = Math.min(1023, Math.max(0, Math.round(1023 * part)));
            colors.set(shades[shade], 3 * (step * width + i));
          }
        }
        geometry.attributes.color.needsUpdate = true;
      },
    };
    content.recolor();
    return content;
  },
});
