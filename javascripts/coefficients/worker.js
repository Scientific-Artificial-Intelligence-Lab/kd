// Solves away from the page's own thread, so a slider follows the pointer while a
// solution is computed. The page sends the next request after the previous answer.
import { makeSolver, observedField } from "./data.js";
import { relativeError } from "./solver.js";

let data;
let observed;
let solver;

onmessage = ({ data: message }) => {
  if (message.data) {
    data = message.data;
    observed = observedField(data);
    solver = makeSolver(data, observed);
  }
  const { name, a, b } = message;
  const solution = solver.solve(a, b, data.speed);
  const error = relativeError(solution, observed);
  postMessage({ name, a, b, solution, error }, [solution.buffer]);
};
