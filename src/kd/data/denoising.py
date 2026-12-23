
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import reduce
from itertools import combinations_with_replacement
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from kd.data.derivatives.finite_diff import is_uniform_grid
from kd.data.schema import AxisInfo, FieldData, PDEDataset
from kd.data.subsample import _require_grid

DENOISE_METHOD: Final = "kd-denoise-v1"

DENOISE_CONFIG_KEY: Final = "denoise"

_NOISE_FLOOR: Final = 1e-5
_NOISE_RATIO: Final = 2.0
_MIN_POINTS: Final = 13
_PENALTY_ORDER: Final = 4
_SHORTEST_WAVE: Final = 2.0
_COARSE_STRENGTHS: Final = np.arange(-6.0, 15.0)
_FINE_STEPS: Final = np.arange(-10, 11) / 10
_EQUAL_SCORES: Final = 1e-10

FloatArray = NDArray[np.float64]


class NoisyDataWarning(UserWarning):
    pass


@dataclass(frozen=True)
class FieldDenoising:

    noise_level: float
    strength: Mapping[str, float]

    @property
    def cutoff(self) -> dict[str, float]:
        return {
            axis: 2 * math.pi * 10 ** (value / (2 * _PENALTY_ORDER))
            for axis, value in self.strength.items()
        }


@dataclass(frozen=True)
class Denoising:

    dataset: PDEDataset
    fields: Mapping[str, FieldDenoising]
    method: str = DENOISE_METHOD

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "fields": {
                name: {
                    "noise_level": field.noise_level,
                    "strength": dict(field.strength),
                }
                for name, field in self.fields.items()
            },
        }


def denoise(
    dataset: PDEDataset, *, recorded: Mapping[str, Any] | None = None
) -> Denoising:
    _require_grid(dataset, "denoise")
    assert dataset.axes is not None and dataset.axis_order is not None
    assert dataset.fields is not None
    axes = [dataset.axes[name] for name in dataset.axis_order]
    found = (
        _find_noise(dataset.fields, axes, dataset.smoothed_by)
        if recorded is None
        else _repeat(recorded, dataset.fields, axes)
    )
    if not found:
        return Denoising(dataset, {})
    fields = dict(dataset.fields)
    for name, (smooth, _) in found.items():
        given = fields[name].values
        fields[name] = replace(
            fields[name],
            values=torch.tensor(smooth, dtype=given.dtype, device=given.device),
        )
    return Denoising(
        replace(dataset, fields=fields, smoothed_by="denoise"),
        {name: removed for name, (_, removed) in found.items()},
    )


def _find_noise(
    fields: Mapping[str, FieldData], axes: list[AxisInfo], smoothed_by: str | None
) -> dict[str, tuple[FloatArray, FieldDenoising]]:
    found: dict[str, tuple[FloatArray, FieldDenoising]] = {}
    if smoothed_by is not None or not all(is_uniform_grid(a.values) for a in axes):
        return found
    for name, field in fields.items():
        values = _as_array(field)
        level = _noise_level(values)
        if level is None:
            continue
        smooth, strengths = _smooth(values, axes)
        removed = FieldDenoising(
            noise_level=float(f"{level:.3g}"),
            strength={
                axis.name: strength
                for axis, strength in zip(axes, strengths, strict=True)
            },
        )



        if max(removed.cutoff.values()) >= _SHORTEST_WAVE:
            found[name] = smooth, removed
    return found


def _repeat(
    recorded: Mapping[str, Any], fields: Mapping[str, FieldData], axes: list[AxisInfo]
) -> dict[str, tuple[FloatArray, FieldDenoising]]:
    if recorded["method"] != DENOISE_METHOD:
        raise ValueError(
            f"the denoised copy was made by {recorded['method']!r}; this kd "
            f"denoises by {DENOISE_METHOD!r} and cannot rebuild it"
        )
    found: dict[str, tuple[FloatArray, FieldDenoising]] = {}
    for name, entry in recorded["fields"].items():
        removed = FieldDenoising(entry["noise_level"], dict(entry["strength"]))
        strengths = [removed.strength[axis.name] for axis in axes]
        smooth, _ = _smooth(_as_array(fields[name]), axes, strengths)
        found[name] = smooth, removed
    return found


def _as_array(field: FieldData) -> FloatArray:
    return field.values.detach().cpu().numpy().astype(np.float64)


def _noise_level(values: FloatArray) -> float | None:
    axes = [axis for axis, size in enumerate(values.shape) if size >= _MIN_POINTS]
    std = float(np.std(values))
    if not axes or not math.isfinite(std) or std == 0.0:
        return None
    fourth, sixth = (
        min(_difference_scale(values, order, axis) for axis in axes) / std
        for order in (4, 6)
    )
    if sixth >= _NOISE_FLOOR and fourth <= _NOISE_RATIO * sixth:
        return sixth
    return None


def _difference_scale(values: FloatArray, order: int, axis: int) -> float:
    difference = np.diff(values, n=order, axis=axis)
    spread = np.median(np.abs(difference - np.median(difference)))
    return 1.4826 * float(spread) / math.sqrt(math.comb(2 * order, order))


def _smooth(
    values: FloatArray, axes: list[AxisInfo], strengths: list[float] | None = None
) -> tuple[FloatArray, list[float]]:
    mean = float(values.mean())
    bases = [
        _penalty_basis(size, axis.is_periodic)
        for size, axis in zip(values.shape, axes, strict=True)
    ]
    modes = _apply(values - mean, [vectors.T for _, vectors in bases])
    weights = [weight for weight, _ in bases]
    if strengths is None:
        strengths = _choose_strengths(modes**2, weights)
    for axis, (weight, strength) in enumerate(zip(weights, strengths, strict=True)):
        shape = [-1 if index == axis else 1 for index in range(values.ndim)]
        modes = modes / (1.0 + 10.0**strength * weight).reshape(shape)
    return mean + _apply(modes, [vectors for _, vectors in bases]), strengths


def _penalty_basis(size: int, periodic: bool) -> tuple[FloatArray, FloatArray]:
    if periodic:
        waves = np.arange(size)
        angles = 2.0 * np.pi * (np.outer(waves, waves) % size) / size
        weights = (2.0 * np.sin(np.pi * waves / size)) ** (2 * _PENALTY_ORDER)
        return weights, (np.cos(angles) + np.sin(angles)) / math.sqrt(size)
    difference = np.diff(np.eye(size), n=_PENALTY_ORDER, axis=0)
    _, values, rows = np.linalg.svd(difference)

    weights = np.zeros(size)
    weights[: len(values)] = values**2
    return weights, rows.T


def _apply(values: FloatArray, matrices: list[FloatArray]) -> FloatArray:
    for matrix in matrices:


        values = np.tensordot(values, matrix, axes=(0, 1))
    return values


def _choose_strengths(power: FloatArray, weights: list[FloatArray]) -> list[float]:
    grids = [_COARSE_STRENGTHS] * power.ndim
    for refine in (False, True):
        penalties = [
            np.outer(10.0**grid, weight)
            for grid, weight in zip(grids, weights, strict=True)
        ]
        score = _cross_validation(power, penalties)
        equal = score <= (1.0 + _EQUAL_SCORES) * score.min()
        best = np.unravel_index(int(np.argmax(equal)), score.shape)
        chosen = [float(grid[index]) for grid, index in zip(grids, best, strict=True)]
        if not refine:
            grids = [value + _FINE_STEPS for value in chosen]
    return [round(value, 1) for value in chosen]


def _cross_validation(power: FloatArray, penalties: list[FloatArray]) -> FloatArray:
    kept = [1.0 / (1.0 + penalty) for penalty in penalties]
    lost = [penalty * share for penalty, share in zip(penalties, kept, strict=True)]
    terms = [
        [*kept[:axis], lost[axis], *(np.ones_like(share) for share in kept[axis + 1:])]
        for axis in range(power.ndim)
    ]
    shape = [len(share) for share in kept]
    residual, removed = np.zeros(shape), np.zeros(shape)
    for first, second in combinations_with_replacement(range(power.ndim), 2):
        pair = [a * b for a, b in zip(terms[first], terms[second], strict=True)]
        residual += (1.0 if first == second else 2.0) * _apply(power, pair)
    for term in terms:
        removed += reduce(np.multiply.outer, [factor.sum(axis=1) for factor in term])
    return np.asarray(residual / removed**2)
