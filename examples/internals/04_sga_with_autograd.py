#!/usr/bin/env python3
"""Example 04: SGA with derivatives from a neural surrogate.

What this demonstrates
----------------------
1. Run SGA twice on the same 1D Burgers data:
   - with finite-difference derivatives, the default;
   - with ``use_autograd=True``: kd trains a ``FieldModel`` network on the
     field and takes the terminal derivatives (``u_x``, ``u_t``) from it
     through ``AutogradProvider``.
2. Print the equation and the scores of both runs.

Where the switch applies
------------------------
SGA touches derivatives in three places:

- raw ``u`` leaf: always raw dataset values
- terminal ``u_x``/``u_t``: FD provider OR AutogradProvider (this switch)
- tree-internal ``d``/``d^2``: always SGA-internal finite-difference kernel

So ``use_autograd=True`` swaps the terminal layer only; the ``d`` operators
inside a candidate tree stay finite differences.

``autograd_train_epochs`` is a fixed number of training steps, so the time of
the second run grows linearly with it. To stop once the network no longer
improves, set ``autograd_train_patience`` and ``autograd_train_val_ratio``.

Usage
-----
    python examples/internals/04_sga_with_autograd.py
"""

from __future__ import annotations

import logging
import time

from kd.core.evaluator import Evaluator
from kd.core.executor.context import ExecutionContext
from kd.core.expr import FunctionRegistry, PythonExecutor
from kd.core.linear_solve.least_squares import LeastSquaresSolver
from kd.data.derivatives.finite_diff import FiniteDiffProvider
from kd.data.synthetic import generate_burgers_data
from kd.search.protocol import PlatformComponents
from kd.search.runner import ExperimentRunner
from kd.search.sga import SGAConfig, SGAPlugin

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("examples.04")
logger.setLevel(logging.INFO)

NX, NT = 96, 48
NU = 0.1
SEED = 42
GENERATIONS = 50
POPULATION = 40
TRAIN_EPOCHS = 3000


def build_components(dataset) -> PlatformComponents:
    provider = FiniteDiffProvider(dataset, max_order=2)
    context = ExecutionContext(dataset=dataset, derivative_provider=provider)
    registry = FunctionRegistry.create_default()
    executor = PythonExecutor(registry)
    solver = LeastSquaresSolver()
    u_t = provider.get_derivative("u", "t", 1).flatten()
    evaluator = Evaluator(executor=executor, solver=solver, context=context, lhs=u_t)
    return PlatformComponents(
        dataset=dataset,
        executor=executor,
        evaluator=evaluator,
        context=context,
        registry=registry,
    )


def run_one(label: str, use_autograd: bool, dataset) -> None:
    """Run one SGA pass and print its equation and scores."""
    plugin = SGAPlugin(
        SGAConfig(
            num=POPULATION,
            seed=SEED,
            use_autograd=use_autograd,
            autograd_train_epochs=TRAIN_EPOCHS,
        )
    )
    runner = ExperimentRunner(
        algorithm=plugin, max_iterations=GENERATIONS, batch_size=POPULATION
    )
    start = time.perf_counter()
    result = runner.run(build_components(dataset))
    logger.info("--- %s ---", label)
    logger.info("Discovered: %s", result.equation)
    logger.info(
        "AIC %.4f | NMSE %.3e | %.1f s",
        result.best_score,
        result.final_eval.nmse,
        time.perf_counter() - start,
    )


def main() -> None:
    dataset = generate_burgers_data(nx=NX, nt=NT, nu=NU, seed=SEED)
    logger.info("Ground truth: %s", dataset.ground_truth)
    run_one("Finite differences", use_autograd=False, dataset=dataset)
    run_one("Neural surrogate", use_autograd=True, dataset=dataset)


if __name__ == "__main__":
    main()
