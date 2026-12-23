"""Example 01 - Quickstart: discover the Burgers equation from its field.

The data are generated here, so the equation behind them is known and the
answer can be checked. For your own data, see ``02_your_data.py``.

Burgers: u_t + u * u_x - 0.1 * u_xx = 0 (i.e., u_t = -u * u_x + 0.1 * u_xx)

Run: python examples/01_quickstart.py
"""

import kd

# 1. Generate synthetic data with a known ground truth.
dataset = kd.generate_burgers_data(nx=64, nt=32, nu=0.1, seed=0)
print(f"Ground truth: {dataset.ground_truth}")

# 2. Choose the algorithm. The search settings are its defaults; the seed
# makes the run repeatable.
model = kd.Model(algorithm="sga", seed=0)

# 3. Fit. Progress prints to stdout because verbose=True (default).
model.fit(dataset)

# 4. Inspect the result.
print()
print(f"Discovered: {model.result_.equation}")
print(f"Best AIC: {model.best_score_:.4f}")
