"""Example 12 - Scalar symbolic regression on tabular data with kd.Model.

Tabular mode: fit ``y = f(X)`` on a plain feature table -- no PDE fields, no
derivatives, no Theta matrix. ``Model.fit`` accepts a ``TabularDataset``
directly and derives the term catalog from the feature columns.

The example uses the bundled TLC-CC dataset: real-world column chromatography
measurements (Xu et al., Nat Commun 16, 832, 2025), where the start retention
volume V_S is predicted from the TLC retardation factor R_F and the eluent
composition r.

Two engines run on the same 74-row table:

- PySR: genetic-programming symbolic regression with a Pareto front.
- DISCOVER: RL-guided expression search with a Pareto front over accuracy
  and expression size.

Run: python examples/12_symbolic_regression.py
"""

from kd import Model, load_tlc_cc
from kd.core.expr import to_sympy

dataset = load_tlc_cc(target="start")

print(f"Dataset: {dataset.name} ({dataset.description})")
print(f"Source: {dataset.source}")
print(f"Samples: {dataset.X.shape[0]}")
print(f"Features: {list(dataset.var_names)} -> {dataset.target_name}")

# --- PySR -------------------------------------------------------------------
# Default settings: +, -, *, / and sin, cos, exp, log, expressions of up to 20
# nodes, 50 iterations.
pysr_model = Model("pysr", seed=0, verbose=False).fit(dataset)

# --- DISCOVER ---------------------------------------------------------------
# RL-guided expression search with per-candidate constant fitting: 200
# generations of 1000 candidates, about 9 minutes on a laptop processor.
discover_model = Model(
    "discover",
    generations=200,
    seed=0,
    batch_size=1000,
    reward_alpha=0.005,
    max_length=15,
    verbose=False,
).fit(dataset)

# --- The two Pareto fronts --------------------------------------------------
# Each entry is one trade-off between size and accuracy. Scoring is
# scale-free: an entry's law is ``entry.scale`` times its expression. The
# published law
#
# V_S = r / (0.147*R_F + 0.0114)
#
# is on both fronts. DISCOVER writes it as ``r/(R_F + 0.0737)`` with scale
# 6.634, which is r/(0.151*R_F + 0.0111). Three of the 74 rows were measured at
# r = 0, where this law gives 0 and the measured volumes are 4 to 6 mL, so
# each algorithm's selected answer is another entry of its front.
for label, model, loss in (
    ("pysr", pysr_model, "mean squared error"),
    ("discover", discover_model, "NMSE"),
):
    print()
    print(f"[{label}]")
    print(f"Discovered: {model.result_.equation}")
    print(f"Pareto front (loss = {loss}):")
    for entry in model.result_.pareto_front():
        scale = "-" if entry.scale is None else f"{entry.scale:.4g}"
        print(
            f" complexity={entry.complexity:2d} loss={entry.loss:.4g} "
            f"scale={scale} {to_sympy(entry.expression)}"
        )
