
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace

import torch
from torch import Tensor

from kd.core.executor.context import ExecutionContext
from kd.core.expr.executor import PythonExecutor
from kd.core.expr.registry import FunctionRegistry
from kd.core.expr.stencil_margins import by_order_margins
from kd.core.expr.sympy_bridge import (
    PrintedAddend,
    fitted_addends,
    law_coordinates,
    printed_addends,
    printed_law_addends,
)
from kd.core.oom import is_cpu_alloc_failure
from kd.data.derivatives.finite_diff import (
    MAX_SUPPORTED_ORDER,
    FiniteDiffProvider,
    is_uniform_grid,
)
from kd.data.schema import PDEDataset
from kd.data.selection import interface_mask

Addends = list[tuple[str, float]]






_AGREEMENT_RTOL = 1e-6




_LIKE_TERMS_RTOL = 0.05


def printed_law(
    dataset: PDEDataset,
    terms: Sequence[str],
    coefficients: Sequence[float],
    *,
    max_order: int = MAX_SUPPORTED_ORDER,
    plain_powers: bool = False,
    refit: bool = False,
) -> list[Addends]:
    given = [[pair] for pair in zip(terms, coefficients, strict=True)]
    axes = law_coordinates(terms, dataset.axis_order or ())
    printed = [
        [(part, value * weight) for part, weight in printed_addends(term, axes)]
        for term, value in zip(terms, coefficients, strict=True)
    ]
    if printed == given:
        return given
    registry = FunctionRegistry.create_default(plain_powers=plain_powers)
    try:
        context = _grid_context(dataset, max_order)
        same = _same_values(
            given, printed, PythonExecutor(registry), context, refit=refit
        )
    except (KeyError, RuntimeError, ValueError) as error:
        if is_cpu_alloc_failure(error):
            raise
        return given
    return [p if ok else g for g, p, ok in zip(given, printed, same, strict=True)]


def printed_terms(
    terms: Sequence[str],
    coefficients: Sequence[float],
    *,
    lhs: str = "u_t",
    coordinates: Collection[str] = (),
    dataset: PDEDataset | None = None,
) -> list[tuple[str, float]]:
    addends = shown_addends(
        terms, coefficients, lhs=lhs, coordinates=coordinates, dataset=dataset
    )
    return [(addend.code, addend.weight) for addend in addends]


def shown_addends(
    terms: Sequence[str],
    coefficients: Sequence[float],
    *,
    lhs: str,
    coordinates: Collection[str],
    dataset: PDEDataset | None = None,
) -> list[PrintedAddend]:
    if len(terms) != len(coefficients):
        raise ValueError("terms and coefficients must have the same length")
    printed = printed_law_addends(terms, coefficients, lhs=lhs, coordinates=coordinates)
    if dataset is None:
        return printed
    fitted = fitted_addends(
        terms,
        coefficients,
        coordinates=law_coordinates(terms, coordinates),
        positions=[i for i, value in enumerate(coefficients) if value != 0.0],
    )
    return printed if _adds_up(fitted, printed, dataset) else fitted


def _adds_up(
    fitted: list[PrintedAddend], printed: list[PrintedAddend], dataset: PDEDataset
) -> bool:
    before, after = (
        [(addend.code, addend.weight) for addend in addends]
        for addends in (fitted, printed)
    )
    if sorted(before) == sorted(after):
        return True
    executor = PythonExecutor(FunctionRegistry.create_default())
    try:
        context = _grid_context(dataset, MAX_SUPPORTED_ORDER)
        with torch.no_grad():
            change = _values(before, executor, context) - _values(
                after, executor, context
            )
            columns = [_values([pair], executor, context) for pair in after]
    except (KeyError, RuntimeError, ValueError) as error:
        if is_cpu_alloc_failure(error):
            raise
        return True
    rows = _rows_off_the_ends(
        context, [term for term, _ in (*before, *after)], dataset.axis_order or ()
    )
    largest = max((float(column[rows].norm()) for column in columns), default=0.0)
    return float(change[rows].norm()) <= _LIKE_TERMS_RTOL * largest


def _grid_context(dataset: PDEDataset, max_order: int) -> ExecutionContext:
    data = _without_rounded_nodes(dataset)
    return ExecutionContext(
        dataset=data, derivative_provider=FiniteDiffProvider(data, max_order=max_order)
    )


def _same_values(
    given: list[Addends],
    printed: list[Addends],
    executor: PythonExecutor,
    context: ExecutionContext,
    *,
    refit: bool,
) -> list[bool]:
    with torch.no_grad():
        before = [_values(addends, executor, context) for addends in given]
        after = [_values(addends, executor, context) for addends in printed]
    law = torch.stack(before).sum(dim=0)
    axes = context.dataset.axes or {}
    periodic = [name for name, axis in axes.items() if axis.is_periodic]
    same = []
    for old, new, parts in zip(
        before, after, zip(given, printed, strict=True), strict=True
    ):
        rows = _rows_off_the_ends(
            context, [term for part in parts for term, _ in part], periodic
        )
        limit = _AGREEMENT_RTOL * float((old if refit else law)[rows].norm())
        same.append(float((new - old)[rows].norm()) < limit)
    return same


def _rows_off_the_ends(
    context: ExecutionContext, terms: Sequence[str], axes: Collection[str]
) -> Tensor:
    dataset = context.dataset
    margins = by_order_margins(context, terms, lhs_order=dataset.lhs_order)
    return interface_mask(
        dataset.get_field(dataset.lhs_field),
        axis=0,
        width=0,
        trim={
            index: margins[name]
            for index, name in enumerate(dataset.axis_order or ())
            if name in axes
        },
    )


def _without_rounded_nodes(dataset: PDEDataset) -> PDEDataset:
    axes = {}
    for name, axis in (dataset.axes or {}).items():
        nodes = axis.values.detach().to("cpu", torch.float64)
        if name == dataset.lhs_axis or is_uniform_grid(nodes):
            nodes = torch.linspace(
                float(nodes[0]), float(nodes[-1]), len(nodes), dtype=torch.float64
            )
        axes[name] = replace(axis, values=nodes)
    fields = {
        name: replace(field, values=field.values.detach().to("cpu", torch.float64))
        for name, field in (dataset.fields or {}).items()
    }
    return replace(dataset, axes=axes, fields=fields)


def _values(
    addends: Addends, executor: PythonExecutor, context: ExecutionContext
) -> Tensor:
    total = torch.zeros_like(context.get_variable(context.dataset.lhs_field))
    for part, value in addends:
        total = total + value * executor.execute(part, context).value.detach()
    return total


__all__ = ["printed_law", "printed_terms", "shown_addends"]
