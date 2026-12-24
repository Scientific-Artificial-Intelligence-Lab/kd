// The data file of one equation: the field, and the solver that starts from it.
import { Solver } from "./solver.js";

/** The field of the dataset, one row of x values per time. */
export function observedField(data) {
  const field = new Float32Array(data.field.length);
  let steps = 0;
  for (let i = 0; i < field.length; i++) {
    steps = (i % data.x.n === 0 ? 0 : steps) + data.field[i];
    field[i] = steps * data.quantum;
  }
  return field;
}

export function makeSolver(data, observed) {
  return new Solver({
    first: observed.slice(0, data.x.n),
    length: data.length,
    order: data.order,
    dt: (data.t.last - data.t.first) / (data.t.n - 1),
    count: data.t.n,
    refine: data.refine,
  });
}
