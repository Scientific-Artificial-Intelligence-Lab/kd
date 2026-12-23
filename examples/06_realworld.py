"""Example 06 - Four benchmark equations with the default settings.

SGA runs with its default settings on four fields bundled with kd (no
internet required), and every fit writes a full HTML report:

  - burgers: u_t = -u * u_x + 0.1 * u_xx
  - kdv: u_t = -u * u_x - 0.0025 * u_xxx
  - chafee-infante: u_t = u_xx - u + u^3
  - allen-cahn: u_t = 0.003 * u_xx + u - u^3

Each dataset gets its own output directory:
  examples/out/realworld/<dataset>/report.html

The search takes its derivatives by finite differences, which suits clean
fields like these. ``04_noisy_data.py`` covers noisy fields.

Run: python examples/06_realworld.py
      open examples/out/realworld/kdv/report.html
"""

from pathlib import Path

import kd

OUT_BASE = Path(__file__).parent / "out" / "realworld"

DATASETS = [
    kd.load_burgers,
    kd.load_kdv,
    kd.load_chafee_infante,
    kd.load_allen_cahn,
]

results: list[tuple[kd.PDEDataset, kd.Model]] = []

for loader in DATASETS:
    dataset = loader()
    print()
    print(f"=== {dataset.name} ===")
    kd.preview(dataset)

    model = kd.Model(algorithm="sga", seed=0, verbose=False).fit(dataset)
    print(f"Discovered: {model.result_.equation}")
    print(f"Ground truth: {dataset.ground_truth}")

    report = model.report(OUT_BASE / dataset.name.replace("-", "_"))
    print(f"Report: {report.report}")
    results.append((dataset, model))

print()
print("=== Summary (lower AIC = better fit) ===")
for dataset, model in results:
    print()
    print(f"{dataset.name} (AIC {model.best_score_:.4f})")
    print(f" Ground truth: {dataset.ground_truth}")
    print(f" Discovered: {model.result_.equation}")
print()
print(f"All reports saved under: {OUT_BASE}")
