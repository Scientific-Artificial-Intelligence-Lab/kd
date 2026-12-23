"""Example 04 - Noisy real-world data: what KD does with the noise.

Finite differences amplify noise: on this field with 5% noise, u_x and u_xx
are dominated by it, and a search on the data as given settles on a term with
no derivative in it at all. ``kd.Model.fit`` therefore looks for noise first.
When it finds some, it searches a denoised copy of the field, says so in a
``NoisyDataWarning``, keeps the copy as ``model.denoising_`` and records the
strength in the result. ``denoise=False`` turns this off.

``kd.network_smooth`` is another way: it fits a neural network to the samples
and returns the values of the network on the same grid. The search then takes
finite differences of those values.

This example takes clean Burgers data, adds Gaussian noise of 5% of the
largest value (11% of the standard deviation), then runs the same SGA search
three times: on finite differences of the data as given (``denoise=False``), of
the denoised copy (the defaults), and of the values of a fitted network.

What it prints (seed 1):

  data as given u_t = -1.102*u
  denoised copy u_t = 0.101*u_xx - 0.4878*(u**2)_x
  network u_t = -0.9558*u*u_x + 0.09728*u_xx

against the ground truth ``u_t = -u*u_x + 0.1*u_xx`` (``(u**2)_x`` is
``2*u*u_x``).

Measured with search seeds 0 to 19 on this dataset, and with 20 draws of the
noise. A run counts when it returns the two true terms and nothing else, with
coefficients within 8% of the truth:

  - Denoised copy: 18 of 20 seeds and 19 of 20 draws.
  - Network: 20 of 20 seeds and 20 of 20 draws. The result depends on the number
    of training epochs; the default denoising needs no such choice.
  - Data as given: none of the 20 seeds.
  - How much noise can be removed depends on the data: a field with steep
    fronts loses its true law at a lower noise level than this one.

Run: python examples/04_noisy_data.py
"""

from dataclasses import replace

import torch

import kd
from kd.models import DLGA_NN_1

# 1. Generate clean Burgers data and add 5% noise.
torch.manual_seed(0)
clean = kd.generate_burgers_data(nx=128, nt=64, nu=0.1, seed=0)

# Re-wrap with noisy field (kd.preview will warn if anything goes wrong).
clean_u = clean.fields["u"].values
noise_scale = 0.05 * clean_u.abs().max()
noisy_u = clean_u + noise_scale * torch.randn_like(clean_u)

dataset = kd.PDEDataset.from_arrays(
    coords={"x": clean.axes["x"].values, "t": clean.axes["t"].values},
    fields={"u": noisy_u},
    lhs="u_t",
    periodic={"x"},
    name="burgers_5pct_noise",
    ground_truth=clean.ground_truth,
)
kd.preview(dataset)

# 2. Fit three times: the data as given, the denoised copy, a fitted network.
print("\n--- Finite differences of the data as given (denoise=False) ---")
raw = kd.Model(algorithm="sga", denoise=False, seed=1, verbose=False).fit(dataset)
print(f"Discovered: {raw.result_.equation}")

print("\n--- Finite differences of the denoised copy (defaults) ---")
auto = kd.Model(algorithm="sga", seed=1, verbose=False).fit(dataset)
removed = auto.denoising_.fields["u"]
print(f"Noise: {removed.noise_level:.1%} of the standard deviation of u")
print(f"Discovered: {auto.result_.equation}")

print("\n--- Finite differences of the values of a fitted neural network ---")
# ``DLGA_NN_1`` is the network DLGA trains before its search, for 50,000 epochs
# there and 3000 here. More noise or a finer grid needs more epochs.
recipe = replace(DLGA_NN_1, max_epochs=3000)
network = kd.network_smooth(dataset, recipe=recipe, seed=1)
net = kd.Model(algorithm="sga", seed=1, verbose=False).fit(network.dataset)
print(f"Discovered: {net.result_.equation}")

print(f"\nGround truth: {dataset.ground_truth}")
