
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kd.core.expr import FunctionRegistry, split_terms
from kd.viz.axes import _get_axes
from kd.viz.equation_display import expression_display
from kd.viz.style import (
    FIGSIZE_SINGLE,
    INK_MUTED,
    draw_table,
    style_context,
    table_height,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from kd.search.result import ExperimentResult


def plot_pareto_table(
    result: ExperimentResult,
    ax: Axes | None = None,
    *,
    style: dict[str, Any] | None = None,
) -> list[str]:
    columns, rows, notes = _table(result)
    ax = _get_axes(ax, style, figsize=pareto_table_figsize(result), fill=True)
    with style_context(style):
        ax.axis("off")
        if not rows:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", color=INK_MUTED)
            return ["Pareto front table has no data"]
        draw_table(ax, rows, columns, text_columns=(len(columns) - 1,))
        ax.set_title("Pareto Front")
    return notes


def _table(result: ExperimentResult) -> tuple[list[str], list[list[str]], list[str]]:
    entries = result.pareto_front()
    if any(entry.scale is not None for entry in entries):
        displays = [expression_display(entry.expression) for entry in entries]
        rows = [
            [
                str(entry.complexity),
                f"{entry.loss:.6g}",
                "" if entry.scale is None else f"{entry.scale:.6g}",
                display.text,
            ]
            for entry, display in zip(entries, displays, strict=True)
        ]
        notes = [display.note for display in displays if display.note is not None]
        return ["Complexity", "Loss", "Scale", "Expression"], rows, notes
    by_terms: dict[str, list[str]] = {}
    notes = []
    for entry in sorted(entries, key=lambda entry: entry.complexity):
        displays = [
            expression_display(term)
            for term in split_terms(entry.expression, FunctionRegistry.create_default())
        ]
        notes += [display.note for display in displays if display.note is not None]
        terms = ", ".join(display.text for display in displays)
        by_terms.setdefault(terms, [str(entry.complexity), f"{entry.loss:.6g}", terms])
    return ["Complexity", "Loss", "Terms"], list(by_terms.values()), notes


def pareto_table_figsize(result: ExperimentResult) -> tuple[float, float]:
    _columns, rows, _notes = _table(result)
    return FIGSIZE_SINGLE[0], table_height(max(len(rows), 1))


__all__ = ["plot_pareto_table"]
