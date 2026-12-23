
from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import sympy

from kd.core.expr.sympy_bridge import law_coordinates, to_sympy
from kd.viz._result_data import (
    _NO_SKETCH_SOLUTION,
    _equation_axes,
    _equation_data,
    _shown_terms,
)
from kd.viz.axes import _get_axes
from kd.viz.equation_display import RENDER_ERRORS
from kd.viz.style import style_context
from kd.viz.tree_layout import RenderNode, draw_tree, forest_to_render

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from kd.data.schema import PDEDataset
    from kd.search.result import ExperimentResult

logger = logging.getLogger(__name__)

_DERIV_PREFIXES = ("diff", "lap")


def _format_number(expr: sympy.Basic) -> str:
    try:
        value = float(expr)
    except (TypeError, ValueError):
        return str(expr)
    if not math.isfinite(value):
        return str(expr)
    if value == int(value):
        return str(int(value))
    return f"{value:.3g}"


def _function_label(expr: sympy.Basic) -> str:
    return type(expr).__name__


def sympy_to_render(expr: sympy.Basic) -> RenderNode:
    if isinstance(expr, sympy.UnevaluatedExpr):
        return sympy_to_render(expr.args[0])
    if isinstance(expr, sympy.Mul) and not expr.is_number:
        return _product([arg for arg in expr.args if not arg.is_number])
    return _render_whole(expr)


def _product(factors: list[sympy.Basic]) -> RenderNode:
    children = tuple(_render_whole(factor) for factor in factors)
    return children[0] if len(children) == 1 else RenderNode("*", children, kind="op")


def _render_whole(expr: sympy.Basic) -> RenderNode:
    if expr.is_number:
        return RenderNode(_format_number(expr), kind="const")
    if isinstance(expr, sympy.Symbol):
        return RenderNode(str(expr), kind="var")
    if isinstance(expr, sympy.UnevaluatedExpr):
        return _render_whole(expr.args[0])
    if isinstance(expr, sympy.Mul):
        number = sympy.Mul(*[arg for arg in expr.args if arg.is_number])
        factors = [arg for arg in expr.args if not arg.is_number]

        if (number - 1).is_zero:
            return _product(factors)
        if (number + 1).is_zero:
            return RenderNode("-", (_product(factors),), kind="op")
        return _product([number, *factors])
    if isinstance(expr, sympy.Add):
        return RenderNode("+", tuple(_summand(arg) for arg in expr.args), kind="op")
    if isinstance(expr, sympy.Pow):
        return RenderNode(
            "^", tuple(_render_whole(arg) for arg in expr.args), kind="op"
        )
    label = _function_label(expr)
    kind = "deriv" if label.startswith(_DERIV_PREFIXES) else "op"
    return RenderNode(label, tuple(_render_whole(arg) for arg in expr.args), kind=kind)


def _summand(expr: sympy.Expr) -> RenderNode:
    number, _ = expr.as_coeff_Mul()
    if number.is_negative:
        return RenderNode("-", (_render_whole(-expr),), kind="op")
    return _render_whole(expr)


def _build_render(
    result: ExperimentResult, dataset: PDEDataset | None
) -> tuple[RenderNode | None, list[str]]:
    warnings: list[str] = []
    final_eval = result.final_eval
    if result.equation is None and result.config.get("sketch") is not None:
        return None, [_NO_SKETCH_SOLUTION]
    terms, coefficients, selected = _equation_data(result)







    if terms is not None:
        if selected is not None:
            indices = [i for i in selected if 0 <= i < len(terms)]


            dropped = len(selected) - len(indices)
            if dropped:
                warnings.append(
                    f"{dropped} selected term index(es) out of range for "
                    f"{len(terms)} term(s); equation tree shows the in-range subset."
                )
        else:
            indices = list(range(len(terms)))
        weights = None if coefficients is None else [coefficients[i] for i in indices]
        shown = _shown_expressions(
            result, [terms[i] for i in indices], weights, dataset
        )
        if shown:
            forest = [sympy_to_render(expression) for expression in shown]
            return forest_to_render(forest, op="+"), warnings
        return None, warnings
    if not final_eval.is_valid:




        return None, warnings
    expr_str = result.best_expression
    if not expr_str:
        return None, warnings
    return sympy_to_render(to_sympy(expr_str, strict=False, as_computed=True)), warnings


def _shown_expressions(
    result: ExperimentResult,
    terms: list[str],
    coefficients: list[float] | None,
    dataset: PDEDataset | None,
) -> list[sympy.Basic]:
    if coefficients is not None:
        try:
            addends = _shown_terms(result, terms, coefficients, dataset)
            return [addend.expression for addend in addends]
        except RENDER_ERRORS:

            logger.debug("Drawing the fitted terms", exc_info=True)
    axes = law_coordinates(terms, _equation_axes(result))
    return [
        to_sympy(term, strict=False, as_computed=True, coordinates=axes)
        for term in terms
    ]


def _draw_placeholder(ax: Axes, message: str) -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")


def plot_equation_tree(
    result: ExperimentResult,
    ax: Axes | None = None,
    *,
    dataset: PDEDataset | None = None,
    style: dict[str, Any] | None = None,
) -> list[str]:
    ax = _get_axes(ax, style)
    root, warnings = _build_render(result, dataset)
    if root is None:
        warnings.append("Empty expression; skipping equation tree")
        with style_context(style):
            _draw_placeholder(ax, "No expression")
            ax.set_title("Equation Tree")
        return warnings

    with style_context(style):
        warnings.extend(draw_tree(root, ax))
        ax.set_title("Equation Tree")
    return warnings
