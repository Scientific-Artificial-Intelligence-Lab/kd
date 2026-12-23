
from __future__ import annotations

import logging
import textwrap
from collections import Counter
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import sympy
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

from kd.core.expr import structure_term_key
from kd.core.expr.expansion import expansion_size
from kd.core.expr.sympy_bridge import (
    _derivative_merger,
    law_coordinates,
    printed_law_addends,
    term_basis,
    to_latex,
    to_sympy,
)
from kd.viz._result_data import _equation_axes, _sketch_fit_note
from kd.viz.axes import integer_ticks
from kd.viz.equation_display import RENDER_ERRORS, UNRENDERABLE_NOTE
from kd.viz.style import (
    AXIS,
    INK_2,
    INK_MUTED,
    NO_DATA,
    PANEL_W,
    SERIES,
    SMALL_FONTSIZE,
    SURFACE,
    isolated_point_marks,
    style_context,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from kd.search import SearchTrajectoryCandidate
    from kd.search.result import ExperimentResult

logger = logging.getLogger(__name__)

_TermKey = tuple[str, str]
_PRESENT = SERIES[0]
_EMPTY = NO_DATA
_WIDTH = 3 * PANEL_W
_NOTE_WRAP = 95

_LEGEND_DROP = 0.62
_ROW_GAP = 1.5


_MAX_WRITTEN_OUT = 30


def _figure(height: float, notes: list[str]) -> tuple[Figure, Axes]:
    if not notes:
        return plt.subplots(figsize=(_WIDTH, height), layout="constrained")
    wrapped = "\n".join(textwrap.fill(note, width=_NOTE_WRAP) for note in notes)
    note_height = 0.2 * (wrapped.count("\n") + 1)
    figure = plt.figure(figsize=(_WIDTH, height + note_height), layout="constrained")
    grid = figure.add_gridspec(2, 1, height_ratios=[height, note_height])
    ax = figure.add_subplot(grid[0])
    text_ax = figure.add_subplot(grid[1])
    text_ax.axis("off")
    text_ax.text(
        0,
        1.0,
        wrapped,
        va="top",
        fontsize=SMALL_FONTSIZE,
        color=INK_2,
        transform=text_ax.transAxes,
    )
    return figure, ax


def _term_rows(
    history: list[list[SearchTrajectoryCandidate]], axes: tuple[str, ...]
) -> tuple[list[set[_TermKey]], dict[_TermKey, _TermKey]]:
    candidates = [candidate for generation in history for candidate in generation]
    terms = {term for candidate in candidates for term in candidate.terms}
    known = law_coordinates([*terms], axes)
    mergers = {
        lhs: _derivative_merger([*terms], lhs.rpartition("_")[0], known)
        for lhs in {candidate.lhs for candidate in candidates}
    }
    sources: dict[_TermKey, _TermKey] = {}
    rows: dict[_TermKey, set[_TermKey]] = {}
    present: list[set[_TermKey]] = []
    for generation in history:
        shown: set[_TermKey] = set()
        for candidate in generation:
            for term in candidate.terms:
                source = (candidate.lhs, structure_term_key(term))
                if source not in rows:
                    rows[source] = _rows_of(source, known, mergers[candidate.lhs])
                for row in rows[source]:
                    sources[row] = min(source, sources.get(row, source))
                shown |= rows[source]
        present.append(shown)
    return present, sources


def _rows_of(
    source: _TermKey, known: frozenset[str], merge: Callable[[Any], Any]
) -> set[_TermKey]:
    lhs, term = source
    try:
        parts = [term]
        expression = to_sympy(term, as_computed=True, coordinates=known)
        if expansion_size(expression)[1] <= _MAX_WRITTEN_OUT:
            printed = printed_law_addends(parts, [1.0], lhs=lhs, coordinates=known)
            parts = [addend.code for addend in printed]
        names = {
            "constant" if basis == 1 else f"${sympy.latex(basis)}$"
            for basis in (merge(term_basis(part, lhs, known)) for part in parts)
            if basis != 0
        }
        return {(lhs, f"${to_latex(lhs)}$: {name}") for name in names}
    except RENDER_ERRORS:
        logger.exception("Unrenderable trajectory term %s for target %s", term, lhs)
        return {source}


def _term_labels(
    rows: list[_TermKey], sources: dict[_TermKey, _TermKey]
) -> tuple[list[str], list[str]]:
    labels, notes = [], []
    for index, row in enumerate(rows, start=1):
        if row == sources[row]:
            labels.append(f"unrenderable term {index}")
            notes.append(f"Term {index}: {UNRENDERABLE_NOTE}.")
        else:
            labels.append(row[1])
    return labels, notes


def _draw_presence(
    ax: Axes,
    present: list[set[_TermKey]],
    keys: list[_TermKey],
    labels: list[str],
    empty: list[bool],
) -> None:
    values = np.array([[key in generation for generation in present] for key in keys])
    if not keys:
        values = np.zeros((1, len(present)), dtype=bool)
        labels = ["No active fitted terms"]
    mask = np.broadcast_to(empty, values.shape)
    cmap = ListedColormap([SURFACE, _PRESENT])
    cmap.set_bad(_EMPTY)
    ax.imshow(
        np.ma.array(values, mask=mask),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylabel("Term by target")
    ax.grid(False)
    ax.tick_params(axis="y", length=0)

    ax.hlines(
        np.arange(len(labels) - 1) + 0.5,
        -0.5,
        len(present) - 0.5,
        color=SURFACE,
        linewidth=_ROW_GAP,
    )


    below = ScaledTranslation(0.0, -_LEGEND_DROP, ax.figure.dpi_scale_trans)
    ax.legend(
        handles=[
            Patch(facecolor=SURFACE, edgecolor=AXIS, label="Absent"),
            Patch(facecolor=_PRESENT, label="Present"),
            Patch(facecolor=_EMPTY, label="No valid equation"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=ax.transAxes + below,
        ncols=3,
    )


def _selected_rows(
    present: list[set[_TermKey]],
    sources: dict[_TermKey, _TermKey],
    max_terms: int | None,
) -> tuple[list[_TermKey], list[str], list[str]]:
    counts = Counter(row for generation in present for row in generation)
    rows = sorted(counts, key=lambda row: (-counts[row], sources[row], row))
    shown = rows if max_terms is None else rows[:max_terms]
    labels, notes = _term_labels(shown, sources)
    if len(shown) < len(rows):
        notes.append(
            f"Showing {len(shown)} of {len(rows)} terms; "
            f"{len(rows) - len(shown)} omitted from this figure."
        )
    return shown, labels, notes


def plot_term_presence(
    result: ExperimentResult,
    *,
    max_terms: int | None = 40,
    style: dict[str, Any] | None = None,
) -> tuple[Figure, list[str]]:
    if max_terms is not None and (
        isinstance(max_terms, bool) or not isinstance(max_terms, int) or max_terms < 1
    ):
        raise ValueError("max_terms must be a positive integer or None")
    history = result.search_trajectory()
    present, sources = _term_rows(history, _equation_axes(result))
    shown, labels, notes = _selected_rows(present, sources, max_terms)
    if not shown:
        notes.append(
            "No recorded search trajectory"
            if not history
            else "No eligible candidates"
            if not any(history)
            else "No active fitted terms"
        )
    sketch_note = _sketch_fit_note(result)
    if sketch_note is not None:
        notes.append(sketch_note)
    with style_context(style):
        figure, ax = _figure(max(4.0, 0.27 * len(shown) + 1.8), notes)
        if history:
            _draw_presence(ax, present, shown, labels, [not rows for rows in history])
        else:
            ax.text(
                0.5,
                0.5,
                "No recorded search trajectory",
                ha="center",
                color=INK_MUTED,
                transform=ax.transAxes,
            )
        ax.set_xlabel("Recorded iteration")
        integer_ticks(ax, min_ticks=1)
        ax.set_title("Terms in the best distinct equations")
    return figure, notes


def _draw_score_quantiles(
    ax: Axes, history: list[list[SearchTrajectoryCandidate]]
) -> None:
    quantiles = np.full((5, len(history)), np.nan)
    for iteration, generation in enumerate(history):
        if generation:
            quantiles[:, iteration] = np.quantile(
                [candidate.score for candidate in generation], [0, 0.25, 0.5, 0.75, 1]
            )
    iterations = np.arange(len(history))
    for low, high, label, alpha in [(0, 4, "Min–max", 0.12), (1, 3, "IQR", 0.3)]:
        ax.fill_between(
            iterations,
            quantiles[low],
            quantiles[high],
            color=_PRESENT,
            alpha=alpha,
            linewidth=0,
            label=label,
        )
    ax.plot(
        iterations,
        quantiles[2],
        color=_PRESENT,
        label="Median",
        **isolated_point_marks(quantiles[2]),
    )

    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))


def plot_search_score_distribution(
    result: ExperimentResult,
    *,
    style: dict[str, Any] | None = None,
) -> tuple[Figure, list[str]]:
    history = result.search_trajectory()
    notes = []
    if not any(history):
        notes.append(
            "No recorded search trajectory" if not history else "No eligible candidates"
        )
    sketch_note = _sketch_fit_note(result)
    if sketch_note is not None:
        notes.append(sketch_note)
    with style_context(style):
        figure, ax = _figure(4.5, notes)
        if any(history):
            _draw_score_quantiles(ax, history)
        else:
            ax.text(
                0.5,
                0.5,
                notes[0],
                ha="center",
                color=INK_MUTED,
                transform=ax.transAxes,
            )
        better = "lower" if result.score_direction == "min" else "higher"
        ax.set_ylabel(f"{result.score_kind} ({better} is better)")
        ax.set_xlabel("Recorded iteration")
        integer_ticks(ax, min_ticks=1)
        ax.set_title("Scores of the best distinct equations")
    return figure, notes


__all__ = ["plot_term_presence", "plot_search_score_distribution"]
