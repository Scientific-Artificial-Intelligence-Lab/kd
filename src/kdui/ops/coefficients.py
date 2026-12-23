
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import kd
from kd import PDEDataset
from kdui.models import CoefficientMethod, CoefficientRecord, FitRequest
from kdui.ops.result import refitted_equation

if TYPE_CHECKING:
    from kd import TabularDataset
    from kd.search import RunRecord

KD_REFUSALS = (
    ValueError,
    TypeError,
    NotImplementedError,
    kd.InvalidTermsError,
    kd.EvaluationFailedError,
)

GRID_ONLY = "this run was fitted on a table; it needs a field on a grid"

WEAK_MAX_ORDER = 4

MIN_HALF_WIDTH = 12


def refit_weak(
    record: RunRecord, loaded: PDEDataset | TabularDataset, request: FitRequest
) -> CoefficientRecord:
    support = record.evidence.support
    if not support:
        return _refused("the search found no equation")
    if not isinstance(loaded, PDEDataset):
        return _refused(GRID_ONLY)
    try:
        refit, degree = _refit(loaded, support, request, lhs_order_of(record))
    except KD_REFUSALS as error:
        return _refused(str(error))
    return CoefficientRecord(
        method=CoefficientMethod.WEAK,
        terms=list(refit.terms),
        coefficients=list(refit.coefficients),
        bump_degree=degree,
        equation=refitted_equation(record, refit.terms, refit.coefficients),
        refused=None,
    )


def _refit(
    loaded: PDEDataset, support: list[str], request: FitRequest, lhs_order: int | None
) -> tuple[kd.RefitResult, Literal[4, 6]]:
    sketch = (
        None
        if request.sketch is None
        else kd.load_sketch(request.sketch, dataset=loaded)
    )

    def fit(degree: Literal[4, 6]) -> kd.RefitResult:
        return kd.refit_terms(
            loaded,
            support,
            method="weak",
            lhs_order=lhs_order,
            max_order=WEAK_MAX_ORDER,
            weak=kd.WeakFormOptions(bump_degree=degree),
            sketch=sketch,
        )

    refit = fit(4)
    assert refit.weak is not None
    if refit.weak.half_widths[loaded.spatial_axes[0]] >= MIN_HALF_WIDTH:
        return refit, 4
    return fit(6), 6


def lhs_order_of(record: RunRecord) -> int | None:
    fit = record.evidence.catalog_fit
    return int(fit["lhs_spec"]["order"]) if fit and fit.get("lhs_spec") else None


def _refused(reason: str) -> CoefficientRecord:
    return CoefficientRecord(
        method=CoefficientMethod.WEAK,
        terms=[],
        coefficients=[],
        bump_degree=None,
        equation=None,
        refused=reason,
    )
