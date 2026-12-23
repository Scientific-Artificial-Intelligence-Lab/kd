
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from kd.core.expr.stencil_margins import by_order_margins, trimmed_rows

if TYPE_CHECKING:
    from torch import Tensor

    from kd.core.evaluator import Evaluator

NEGLIGIBLE_RISE_PER_NMSE: Final = 0.2
NEGLIGIBLE_RISE: Final = 2e-3


def is_negligible(nmse: float, nmse_without: float) -> bool:
    rise = nmse_without - nmse
    return rise < NEGLIGIBLE_RISE_PER_NMSE * nmse and rise < NEGLIGIBLE_RISE


def contributing_terms(
    evaluator: Evaluator, terms: Sequence[str], *, lhs_order: int
) -> list[int]:
    kept = list(range(len(terms)))
    while len(kept) > 1:
        names = [terms[i] for i in kept]
        rows = _interior_rows(evaluator, names, lhs_order)
        if rows is not None and int(rows.sum()) <= len(names):
            break
        nmse = evaluator.evaluate_terms(names, rows=rows).nmse
        without = [
            evaluator.evaluate_terms(names[:i] + names[i + 1:], rows=rows).nmse
            for i in range(len(names))
        ]
        weakest = min(range(len(names)), key=without.__getitem__)
        if not is_negligible(nmse, without[weakest]):
            break
        del kept[weakest]
    return kept


def _interior_rows(
    evaluator: Evaluator, terms: Sequence[str], lhs_order: int
) -> Tensor | None:
    context = evaluator.context
    margins = by_order_margins(context, terms, lhs_order=lhs_order)
    return trimmed_rows(context.dataset, margins)
