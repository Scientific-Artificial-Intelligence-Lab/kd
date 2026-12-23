"""Example 04 - 2D diffusion through the ``kd.Model`` facade.

Discover u_t = 0.1 * (u_xx + u_yy) from a field on an (x, y, t) grid.

The field is the exact solution for a sum of Fourier modes. With a single mode
``sin(x) * sin(y) * exp(-0.2 * t)``, u_t is proportional to u itself, so
``u_t = -0.2 * u`` fits the data as well as the diffusion equation and no
search can tell the two apart. Several modes that decay at different rates
remove that ambiguity. ``03_sga_2d_diffusion.py`` wires the components of a
2D fit by hand.

Run: python examples/internals/04_2d_diffusion.py
"""

import math

import torch

import kd

# 1. Modes (kx, ky, amplitude) of the 2D heat equation.
alpha = 0.1
modes = [(1, 1, 1.0), (1, 2, 1.0), (3, 1, 1.0), (2, 2, 0.8), (2, 3, 0.8), (3, 3, 0.5)]

x = torch.linspace(0.0, 2 * math.pi, 33, dtype=torch.float64)[:-1] # periodic
y = torch.linspace(0.0, 2 * math.pi, 33, dtype=torch.float64)[:-1]
t = torch.linspace(0.0, 1.0, 16, dtype=torch.float64)
xx, yy, tt = torch.meshgrid(x, y, t, indexing="ij")
u = torch.zeros_like(xx)
for kx, ky, amplitude in modes:
    decay = torch.exp(-alpha * (kx**2 + ky**2) * tt)
    u = u + amplitude * decay * torch.sin(kx * xx) * torch.sin(ky * yy)

# 2. A second spatial axis is one more entry in ``coords``.
dataset = kd.PDEDataset.from_arrays(
    coords={"x": x, "y": y, "t": t},
    fields={"u": u},
    lhs="u_t",
    periodic={"x", "y"},
    name="diffusion_2d",
    ground_truth="u_t = 0.1 * u_xx + 0.1 * u_yy",
)
print(f"Ground truth: {dataset.ground_truth}")
print(f"Shape: {dataset.get_shape()}")

# 3. Fit with SGA's default settings.
model = kd.Model(algorithm="sga", seed=0, verbose=False).fit(dataset)

print()
print(f"Discovered: {model.result_.equation}")
print(f"Best AIC: {model.best_score_:.4f}")
