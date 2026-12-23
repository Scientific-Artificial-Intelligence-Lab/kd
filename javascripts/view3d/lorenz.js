// The noisy Lorenz trajectories as dots, and the trajectory of the recovered
// equations, integrated from the first noisy sample of one of them.
import { decode, register } from "./stage.js";

const AXES = [
  { name: "x", min: -20, max: 20, ticks: [-20, -10, 0, 10, 20] },
  { name: "y", min: -25, max: 25, ticks: [-20, -10, 0, 10, 20] },
  { name: "z", min: 4, max: 46, ticks: [10, 20, 30, 40] },
];

// Round dots with a size in CSS pixels.
const DOT_VERTEX = `
  uniform float size, ratio;
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = size * ratio;
  }`;
const DOT_FRAGMENT = `
  uniform vec3 color;
  uniform float size, ratio;
  void main() {
    float edge = (0.5 - length(gl_PointCoord - 0.5)) * size * ratio;
    if (edge <= 0.0) discard;
    gl_FragColor = vec4(color, min(edge, 1.0));
  }`;

register("lorenz", {
  data: new URL("./lorenz.json", import.meta.url),
  // The three states share one scale.
  box: () => AXES.map((axis) => (axis.max - axis.min) / 20),
  camera: { azimuth: 40, elevation: 16 },
  axes: () => AXES,

  build(three, stage, data) {
    const states = decode(data.observed, 3 * data.trajectories, data.quantum, 1);
    const law = decode(data.discovered, 3, data.quantum, 2);
    const at = (rows, i) =>
      stage.place(...AXES.map((axis, k) => (rows[k][i] - axis.min) / (axis.max - axis.min)));
    const all = (rows) => Array.from(rows[0], (_, i) => at(rows, i));
    const trajectory = (k) => states.slice(3 * k, 3 * k + 3);
    const samples = all(trajectory(data.shown));
    const path = all(law);

    const dots = (positions, size) => {
      const geometry = new three.BufferGeometry();
      const values = new Float32Array(positions.flat());
      geometry.setAttribute("position", new three.BufferAttribute(values, 3));
      const uniforms = {
        color: { value: new three.Color() },
        size: { value: size },
        ratio: { value: 1 },
      };
      const points = new three.Points(
        geometry,
        new three.ShaderMaterial({
          uniforms,
          vertexShader: DOT_VERTEX,
          fragmentShader: DOT_FRAGMENT,
          alphaToCoverage: true,
        }),
      );
      points.frustumCulled = false;
      points.onBeforeRender = (renderer) => (uniforms.ratio.value = renderer.getPixelRatio());
      stage.scene.add(points);
      return points;
    };
    const move = (points, position) => {
      points.geometry.attributes.position.array.set(position);
      points.geometry.attributes.position.needsUpdate = true;
    };

    const polyline = (points) => points.slice(1).flatMap((point, i) => [...points[i], ...point]);
    const lines = (pieces, linewidth) => {
      const segments = new three.LineSegments2(
        new three.LineSegmentsGeometry().setPositions(pieces),
        new three.LineMaterial({ linewidth }),
      );
      segments.frustumCulled = false;
      stage.scene.add(segments);
      return segments;
    };
    const everything = Array.from({ length: data.trajectories }, (_, k) => all(trajectory(k)));
    const context = lines(everything.flatMap(polyline), 0.7);
    const drawn = dots(samples.slice(0, data.steps), 4.4);
    const line = lines(polyline(path), 1.6);
    // The first sample and the present end of the line are never hidden.
    const [start, head] = [dots([path[0]], 7), dots([path[0]], 9)];
    for (const mark of [start, head]) {
      mark.material.depthTest = false;
      mark.renderOrder = 1;
    }

    const content = {
      steps: data.steps,
      seconds: 13,
      time(step) {
        const { first, last } = data.t;
        return (first + ((last - first) * step) / (data.steps - 1)).toFixed(2);
      },
      show(step) {
        drawn.geometry.setDrawRange(0, step + 1);
        line.geometry.instanceCount = step * data.refinement;
        move(head, path[step * data.refinement]);
      },
      recolor() {
        const { ink, observed, discovered } = stage.colors;
        context.material.color.copy(stage.colors.context);
        line.material.color.copy(discovered);
        for (const [points, color] of [[start, ink], [drawn, observed], [head, discovered]]) {
          points.material.uniforms.color.value.copy(color);
        }
      },
    };
    content.recolor();
    return content;
  },
});
