"""Example 08 - DLGA: gene-expression GA + neural-network surrogate for Burgers.

DLGA (Xu et al. 2020) discovers PDEs in two stages: it first trains a neural
network on the field and differentiates the network instead of the samples,
then evolves gene-encoded operator combinations with a genetic algorithm,
scoring each candidate by a GA fitness (NMSE + epsilon*length; lower is
better, not an AIC). The kd facade plugs it into the same one-line API as
SGA and DISCOVER.

Burgers: u_t + u * u_x - 0.1 * u_xx = 0 (i.e., u_t = -u * u_x + 0.1 * u_xx)

Most of the run is the training of the network. This 64 x 32 field needs less
than the defaults: 10,000 training epochs instead of 50,000, and a population of
100 instead of 400.

Run: python examples/08_dlga.py
"""

from pathlib import Path

import kd

# 1. Generate synthetic data with a known ground truth.
dataset = kd.generate_burgers_data(nx=64, nt=32, nu=0.1, seed=0)
print(f"Ground truth: {dataset.ground_truth}")

# 2. Configure the model. The length penalty ``epsilon`` depends on the
# equation: Burgers uses the default 1e-3, and ``kd.DLGAConfig`` has presets
# with the values for other equations (kdv_preset, wave_preset, kg_preset,
# chafee_preset).
model = kd.Model(
    algorithm="dlga",
    pop_size=100,
    surrogate_max_epochs=10_000,
    seed=0,
)

# 3. Fit. Trains the network, then runs the GA. Progress prints to stdout.
model.fit(dataset)

# 4. Inspect the result.
print()
print(f"Discovered: {model.result_.equation}")
print(f"Best fitness: {model.best_score_:.4f}")

# 5. Visualize. ``model.report`` adds DLGA's own diagnostics (fitness spread,
# population diversity, complexity, and the training curve of the network)
# to the figures every algorithm gets.
out_dir = Path(__file__).parent / "out" / "08_dlga"
report = model.report(out_dir)
print(f"Report: {report.report}")
