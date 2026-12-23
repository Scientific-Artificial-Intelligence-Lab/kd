
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

from kd.core.expr.executor import (
    UNITY_TOKEN,
    _is_diff_operator,
    _parse_diff_name,
    _stencil_override,
)
from kd.core.expr.naming import parse_compound_derivative
from kd.data.selection import interface_mask

if TYPE_CHECKING:
    from torch import Tensor

    from kd.core.executor.context import ExecutionContext
    from kd.data.derivatives.finite_diff import FiniteDiffProvider
    from kd.data.schema import AxisInfo, PDEDataset

__all__ = ["by_order_margins", "trimmed_rows"]


def trimmed_rows(dataset: PDEDataset, margins: Mapping[str, int]) -> Tensor | None:
    if not any(margins.values()):
        return None
    axes = cast(list[str], dataset.axis_order)
    return interface_mask(
        dataset.get_field(dataset.lhs_field),
        axis=0,
        width=0,
        trim={axes.index(axis): count for axis, count in margins.items()},
    )


def by_order_margins(
    context: ExecutionContext, terms: Sequence[str], *, lhs_order: int
) -> dict[str, int]:
    dataset = context.dataset
    axes = _axes(dataset)
    margins = dict.fromkeys(cast(list[str], dataset.axis_order), 0)
    margins.update(
        _apply_pass(
            {},
            dataset.lhs_axis,
            axes[dataset.lhs_axis].is_periodic,
            _reach(context, lhs_order),
        )
    )
    for term in terms:
        node = ast.parse(term.strip(), mode="eval").body
        for axis, margin in _node_margins(node, context).items():
            margins[axis] = max(margins[axis], margin)
    return margins


def _axes(dataset: PDEDataset) -> dict[str, AxisInfo]:
    assert dataset.axes is not None
    return dataset.axes


def _reach(context: ExecutionContext, order: int) -> int:
    provider = cast("FiniteDiffProvider", context.derivative_provider)
    return provider.stencil_reach(order)


def _apply_pass(
    inner: dict[str, int], axis: str, periodic: bool, reach: int
) -> dict[str, int]:
    margin = inner.get(axis, 0)
    if periodic and margin == 0:
        return inner
    return {**inner, axis: margin + reach}


def _merge(parts: Sequence[dict[str, int]]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for part in parts:
        for axis, margin in part.items():
            merged[axis] = max(merged.get(axis, 0), margin)
    return merged


def _diff_pass(
    argument: ast.expr, axis: str, order: int, context: ExecutionContext
) -> dict[str, int]:
    override = _stencil_override(argument, axis, context)
    periodic = (
        _axes(context.dataset)[axis].is_periodic if override is None else override
    )
    return _apply_pass(
        _node_margins(argument, context), axis, periodic, _reach(context, order)
    )


def _node_margins(node: ast.expr, context: ExecutionContext) -> dict[str, int]:
    if isinstance(node, ast.Name):
        return _name_margins(node.id, context)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        head = node.func.id
        if _is_diff_operator(head):
            axis, order = _parse_diff_name(head)
            return _diff_pass(node.args[0], axis, order, context)
        if head == "lap":
            spatial = context.dataset.spatial_axes
            return _merge(
                [_diff_pass(node.args[0], axis, 2, context) for axis in spatial]
            )
        return _merge([_node_margins(argument, context) for argument in node.args])
    children = [
        child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)
    ]
    return _merge([_node_margins(child, context) for child in children])


def _name_margins(name: str, context: ExecutionContext) -> dict[str, int]:
    dataset = context.dataset
    fields = set(dataset.fields or {})
    axes = _axes(dataset)
    if name == UNITY_TOKEN or name in fields or name in axes:
        return {}
    parsed = parse_compound_derivative(name, known_fields=fields, known_axes=set(axes))
    if parsed is None:
        return {}
    margins: dict[str, int] = {}
    for axis, order in parsed[1]:
        margins = _apply_pass(
            margins, axis, axes[axis].is_periodic, _reach(context, order)
        )
    return margins
