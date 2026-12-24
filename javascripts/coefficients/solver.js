// The equation u_t = a u u_x + b (d/dx)^p u on a periodic interval, from a given first
// profile. Fourier modes in space; in time the exponential Runge-Kutta scheme of order
// four (Cox and Matthews 2002, coefficients after Kassam and Trefethen 2005), which
// treats the linear term exactly, so its size does not limit the step.

/** Transforms of a real signal of n values (a power of two), modes 0 to n / 2. */
class RealFourier {
  constructor(n) {
    const m = n / 2;
    this.n = n;
    this.m = m;
    this.reversed = new Uint16Array(m);
    for (let i = 1; i < m; i++) this.reversed[i] = (this.reversed[i >> 1] >> 1) | (i & 1 ? m >> 1 : 0);
    this.cos = new Float64Array(m + 1);
    this.sin = new Float64Array(m + 1);
    for (let i = 0; i <= m; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    this.re = new Float64Array(m);
    this.im = new Float64Array(m);
  }

  /** In-place transform of the m complex values in re, im; no scaling. */
  complex(inverse) {
    const { m, n, re, im, cos, sin } = this;
    for (let size = 2; size <= m; size *= 2) {
      const half = size / 2;
      const stride = n / size;
      for (let j = 0; j < half; j++) {
        const c = cos[j * stride];
        const s = inverse ? sin[j * stride] : -sin[j * stride];
        for (let i = j; i < m; i += size) {
          const k = i + half;
          const r = re[k] * c - im[k] * s;
          const q = re[k] * s + im[k] * c;
          re[k] = re[i] - r;
          im[k] = im[i] - q;
          re[i] += r;
          im[i] += q;
        }
      }
    }
  }

  forward(values, outRe, outIm) {
    const { m, re, im, reversed, cos, sin } = this;
    for (let i = 0; i < m; i++) {
      re[reversed[i]] = values[2 * i];
      im[reversed[i]] = values[2 * i + 1];
    }
    this.complex(false);
    for (let k = 0; k <= m; k++) {
      const p = k % m;
      const q = (m - k) % m;
      const evenRe = (re[p] + re[q]) / 2;
      const evenIm = (im[p] - im[q]) / 2;
      const oddRe = (im[p] + im[q]) / 2;
      const oddIm = (re[q] - re[p]) / 2;
      outRe[k] = evenRe + cos[k] * oddRe + sin[k] * oddIm;
      outIm[k] = evenIm + cos[k] * oddIm - sin[k] * oddRe;
    }
  }

  backward(inRe, inIm, values) {
    const { m, re, im, reversed, cos, sin } = this;
    for (let k = 0; k < m; k++) {
      const q = m - k;
      const evenRe = inRe[k] + inRe[q];
      const evenIm = inIm[k] - inIm[q];
      const difRe = inRe[k] - inRe[q];
      const difIm = inIm[k] + inIm[q];
      const oddRe = difRe * cos[k] - difIm * sin[k];
      const oddIm = difRe * sin[k] + difIm * cos[k];
      re[reversed[k]] = evenRe - oddIm;
      im[reversed[k]] = evenIm + oddRe;
    }
    this.complex(true);
    const scale = 1 / (2 * m);
    for (let i = 0; i < m; i++) {
      values[2 * i] = re[i] * scale;
      values[2 * i + 1] = im[i] * scale;
    }
  }
}

export class Solver {
  /**
   * first: the first profile, one value per grid point of the periodic interval.
   * length: the length of the interval. order: 2 or 3, the derivative of the linear term.
   * dt: time between two stored profiles. count: how many profiles, the first included.
   * refine: grid points used per given point; the stored profiles have the given points.
   */
  constructor({ first, length, order, dt, count, refine = 1 }) {
    this.points = first.length;
    this.refine = refine;
    const n = first.length * refine;
    this.n = n;
    this.order = order;
    this.dt = dt;
    this.count = count;
    this.modes = n / 2 + 1;
    this.fourier = new RealFourier(n);
    this.k = Float64Array.from({ length: this.modes }, (_, i) => (2 * Math.PI * i) / length);
    // Products of two resolved modes stay clear of the modes that are kept.
    this.kept = Math.floor(n / 3);
    const coarse = new RealFourier(first.length);
    const re = new Float64Array(this.modes);
    const im = new Float64Array(this.modes);
    coarse.forward(first, re, im);
    if (refine > 1) re[first.length / 2] = im[first.length / 2] = 0;
    for (let i = 0; i < this.modes; i++) {
      re[i] *= refine;
      im[i] *= refine;
    }
    this.start = { re, im };
    this.work = new Float64Array(n);
    const pair = () => ({ re: new Float64Array(this.modes), im: new Float64Array(this.modes) });
    this.v = pair();
    this.stage = [pair(), pair(), pair()];
    this.slope = [pair(), pair(), pair(), pair()];
  }

  /** Coefficients of one step of size h: exp(hL), exp(hL/2), Q and the three weights. */
  weights(b, h) {
    const rows = Array.from({ length: 6 }, () => ({
      re: new Float64Array(this.modes),
      im: new Float64Array(this.modes),
    }));
    const samples = 32;
    for (let i = 0; i < this.modes; i++) {
      const k = this.k[i];
      // b (ik)^2 = -b k^2 is real; b (ik)^3 = -i b k^3 is imaginary.
      const lr = this.order === 2 ? -b * k * k * h : 0;
      const li = this.order === 3 ? -b * k * k * k * h : 0;
      rows[0].re[i] = Math.exp(lr) * Math.cos(li);
      rows[0].im[i] = Math.exp(lr) * Math.sin(li);
      rows[1].re[i] = Math.exp(lr / 2) * Math.cos(li / 2);
      rows[1].im[i] = Math.exp(lr / 2) * Math.sin(li / 2);
      const sum = new Float64Array(8);
      for (let j = 0; j < samples; j++) {
        // Mean over a circle around hL, where the formulas have no cancellation.
        const angle = (2 * Math.PI * (j + 0.5)) / samples;
        const zr = lr + Math.cos(angle);
        const zi = li + Math.sin(angle);
        const er = Math.exp(zr) * Math.cos(zi);
        const ei = Math.exp(zr) * Math.sin(zi);
        const hr = Math.exp(zr / 2) * Math.cos(zi / 2) - 1;
        const hi = Math.exp(zr / 2) * Math.sin(zi / 2);
        const z2r = zr * zr - zi * zi;
        const z2i = 2 * zr * zi;
        const z3r = z2r * zr - z2i * zi;
        const z3i = z2r * zi + z2i * zr;
        const d1 = zr * zr + zi * zi;
        const d3 = z3r * z3r + z3i * z3i;
        sum[0] += (hr * zr + hi * zi) / d1;
        sum[1] += (hi * zr - hr * zi) / d1;
        const add = (slot, nr, ni) => {
          sum[slot] += (nr * z3r + ni * z3i) / d3;
          sum[slot + 1] += (ni * z3r - nr * z3i) / d3;
        };
        const times = (ar, ai) => [er * ar - ei * ai, er * ai + ei * ar];
        const [f1r, f1i] = times(4 - 3 * zr + z2r, -3 * zi + z2i);
        add(2, -4 - zr + f1r, -zi + f1i);
        const [f2r, f2i] = times(zr - 2, zi);
        add(4, 2 + zr + f2r, zi + f2i);
        const [f3r, f3i] = times(4 - zr, -zi);
        add(6, -4 - 3 * zr - z2r + f3r, -3 * zi - z2i + f3i);
      }
      for (let row = 0; row < 4; row++) {
        rows[row + 2].re[i] = (h * sum[2 * row]) / samples;
        rows[row + 2].im[i] = (h * sum[2 * row + 1]) / samples;
      }
    }
    return rows;
  }

  /** The nonlinear term a u u_x = (a / 2) (u^2)_x of the modes in state. */
  nonlinear(state, a, out) {
    const { work, k, kept } = this;
    this.fourier.backward(state.re, state.im, work);
    for (let i = 0; i < work.length; i++) work[i] *= work[i];
    this.fourier.forward(work, out.re, out.im);
    for (let i = 0; i < this.modes; i++) {
      const factor = i <= kept ? (a / 2) * k[i] : 0;
      const re = out.re[i];
      out.re[i] = -factor * out.im[i];
      out.im[i] = factor * re;
    }
  }

  /** The profiles one after another; values past a solution that grows out of bounds are NaN. */
  solve(a, b, speed) {
    const { v, points, refine, work, count, modes } = this;
    const [s1, s2, s3] = this.stage;
    const [n1, n2, n3, n4] = this.slope;
    const out = new Float32Array(points * count).fill(NaN);
    v.re.set(this.start.re);
    v.im.set(this.start.im);
    // The product of step, wave number and speed stays inside the stability region.
    const fastest = Math.abs(a) * speed * this.k[this.kept];
    const steps = Math.max(1, Math.ceil((this.dt * fastest) / 1.6));
    const [e, half, q, f1, f2, f3] = this.weights(b, this.dt / steps);
    const store = (row) => {
      this.fourier.backward(v.re, v.im, work);
      for (let i = 0; i < points; i++) out[row * points + i] = work[i * refine];
      return Number.isFinite(work[0]) && Math.abs(work[0]) < 1e3;
    };
    store(0);
    for (let row = 1; row < count; row++) {
      for (let step = 0; step < steps; step++) {
        this.nonlinear(v, a, n1);
        for (let i = 0; i < modes; i++) {
          const r = half.re[i] * v.re[i] - half.im[i] * v.im[i];
          const s = half.re[i] * v.im[i] + half.im[i] * v.re[i];
          s1.re[i] = r + q.re[i] * n1.re[i] - q.im[i] * n1.im[i];
          s1.im[i] = s + q.re[i] * n1.im[i] + q.im[i] * n1.re[i];
        }
        this.nonlinear(s1, a, n2);
        for (let i = 0; i < modes; i++) {
          const r = half.re[i] * v.re[i] - half.im[i] * v.im[i];
          const s = half.re[i] * v.im[i] + half.im[i] * v.re[i];
          s2.re[i] = r + q.re[i] * n2.re[i] - q.im[i] * n2.im[i];
          s2.im[i] = s + q.re[i] * n2.im[i] + q.im[i] * n2.re[i];
        }
        this.nonlinear(s2, a, n3);
        for (let i = 0; i < modes; i++) {
          const r = half.re[i] * s1.re[i] - half.im[i] * s1.im[i];
          const s = half.re[i] * s1.im[i] + half.im[i] * s1.re[i];
          const nr = 2 * n3.re[i] - n1.re[i];
          const ni = 2 * n3.im[i] - n1.im[i];
          s3.re[i] = r + q.re[i] * nr - q.im[i] * ni;
          s3.im[i] = s + q.re[i] * ni + q.im[i] * nr;
        }
        this.nonlinear(s3, a, n4);
        for (let i = 0; i < modes; i++) {
          const mr = 2 * (n2.re[i] + n3.re[i]);
          const mi = 2 * (n2.im[i] + n3.im[i]);
          const r = e.re[i] * v.re[i] - e.im[i] * v.im[i];
          const s = e.re[i] * v.im[i] + e.im[i] * v.re[i];
          v.re[i] =
            r + f1.re[i] * n1.re[i] - f1.im[i] * n1.im[i] + f2.re[i] * mr - f2.im[i] * mi +
            f3.re[i] * n4.re[i] - f3.im[i] * n4.im[i];
          v.im[i] =
            s + f1.re[i] * n1.im[i] + f1.im[i] * n1.re[i] + f2.re[i] * mi + f2.im[i] * mr +
            f3.re[i] * n4.im[i] + f3.im[i] * n4.re[i];
        }
      }
      if (!store(row)) {
        out.fill(NaN, row * points);
        break;
      }
    }
    return out;
  }
}

/** ||solution - data|| / ||data|| over all points, the measure of kd.forward_error. */
export function relativeError(solution, data) {
  let difference = 0;
  let size = 0;
  for (let i = 0; i < data.length; i++) {
    difference += (solution[i] - data[i]) ** 2;
    size += data[i] ** 2;
  }
  return Math.sqrt(difference / size);
}
