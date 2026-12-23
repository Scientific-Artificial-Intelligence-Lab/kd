
from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from kd.core.equation import Evolution, LhsSpec, render_lhs_label
from kd.core.expr.registry import PROTECTED_OPERATORS
from kd.core.expr.sympy_bridge import law_coordinates, zero_division_weight
from kd.core.printed_law import printed_law
from kd.core.small_terms import small_term_indices
from kd.viz._result_data import _NO_SKETCH_SOLUTION, _equation_data
from kd.viz.equation_display import expression_display

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kd.core.integrator import IntegrationResult
    from kd.data.schema import PDEDataset
    from kd.search.result import ExperimentResult

__all__ = ["build_integration_result"]









_PROTECTED_WORDS = {
    "div": "a division",
    "exp": "an exponential",
    "log": "a logarithm",
    "n2": "a square",
    "n3": "a cube",
    "recip": "a division",
}
_PROTECTED_SEMANTICS_NOTE_TEMPLATE = (
    "The integrated equation contains {operators}, computed in KD's protected form, "
    "which avoids division by zero and overflow. The search used the same form. A "
    "solution that would diverge without this protection can stay bounded."
)









_INTEGRATION_PRUNE_RTOL = 1e-12


def _term_weight(
    term: str, coefficient: float, coordinates: Sequence[str], *, plain_powers: bool
) -> float:
    try:
        weight = zero_division_weight(
            term,
            coefficient,
            law_coordinates([term], coordinates),
            clamped_powers=not plain_powers,
        )
    except ValueError:
        return coefficient
    return coefficient if weight is None else weight


def _prune_near_zero_terms(
    terms: Sequence[str],
    weights: Sequence[float],
    active: list[int],
) -> tuple[list[int], list[str]]:
    keep = small_term_indices(weights, active, _INTEGRATION_PRUNE_RTOL)
    kept_indices = set(keep)
    dropped = [i for i in active if i not in kept_indices]
    if not dropped:
        return active, []
    detail = ", ".join(
        f"'{expression_display(terms[i]).text}' (coeff {weights[i]:.3g})"
        for i in dropped
    )
    note = (
        f"Near-zero term(s) excluded from time integration: {detail} "
        f"(|coeff| < {_INTEGRATION_PRUNE_RTOL:g} * max|coeff|); "
        "reported equation and metrics keep the full term list."
    )
    return keep, [note]


def _protected_semantics_note(rhs: str, *, plain_powers: bool) -> str | None:
    try:
        tree = ast.parse(rhs, mode="eval")
    except (SyntaxError, ValueError):
        return None
    found = {
        _PROTECTED_WORDS[node.func.id]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in PROTECTED_OPERATORS
        and not (plain_powers and node.func.id in {"n2", "n3"})
    }
    if not found:
        return None
    return _PROTECTED_SEMANTICS_NOTE_TEMPLATE.format(operators=", ".join(sorted(found)))


def _integration_lhs_warning(
    result: ExperimentResult,
    dataset: PDEDataset,
) -> str | None:
    equation = result.equation
    expected = LhsSpec(dataset.lhs_field, dataset.lhs_axis, 1)
    if equation is not None:
        if not isinstance(equation, Evolution):
            return (
                "Time integration requires an EVOLUTION equation, "
                f"got {equation.form.value}"
            )
        if equation.lhs_spec == expected:
            return None
        actual_label = render_lhs_label(equation.lhs_spec)
    else:
        actual_label = result.lhs_label
        if actual_label == render_lhs_label(expected):
            return None
    return (
        "Time integration supports only first-order evolution with the "
        f"dataset's field and axis ({render_lhs_label(expected)}); "
        f"the result LHS is {actual_label}."
    )


def _boundary_notes(dataset: PDEDataset) -> list[str]:
    assert dataset.axes is not None
    notes = []
    for name in dataset.spatial_axes:
        if dataset.axes[name].is_periodic:
            notes.append(f"Integration boundary on '{name}': periodic.")
        else:
            notes.append(
                f"Integration boundary on '{name}': both endpoints are fixed "
                "at their initial values. Time-dependent observed boundary "
                "values are not used; Neumann and Robin boundaries are not supported."
            )
    return notes


def build_integration_result(
    result: ExperimentResult,
    dataset: PDEDataset,
    *,
    deadline: float | None = None,
) -> tuple[IntegrationResult, list[str]]:
    from kd.core.integrator import IntegrationResult, assemble_rhs, integrate_pde

    if result.equation is None and result.config.get("sketch") is not None:
        return IntegrationResult(success=False, warning=_NO_SKETCH_SOLUTION), []
    terms, coeffs, selected = _equation_data(result)
    if terms is None or coeffs is None:
        return (
            IntegrationResult(
                success=False,
                warning="Missing terms or coefficients in final_eval",
            ),
            [],
        )
    active = list(selected) if selected is not None else list(range(len(terms)))

    plain_powers = result.config.get("algorithm") == "sga"
    printed = printed_law(
        dataset,
        [terms[i] for i in active],
        [float(coeffs[i]) for i in active],
        plain_powers=plain_powers,
    )
    terms = [part for addends in printed for part, _ in addends]
    values = [value for addends in printed for _, value in addends]
    weights = [
        _term_weight(term, value, dataset.axis_order or (), plain_powers=plain_powers)
        for term, value in zip(terms, values, strict=True)
    ]
    keep, notes = _prune_near_zero_terms(terms, weights, list(range(len(terms))))
    rhs = assemble_rhs(terms, values, keep)
    protected_note = _protected_semantics_note(rhs, plain_powers=plain_powers)
    if protected_note is not None:
        notes = [*notes, protected_note]
    try:
        lhs_warning = _integration_lhs_warning(result, dataset)
        if lhs_warning is not None:
            return IntegrationResult(success=False, warning=lhs_warning), notes
        integrated = integrate_pde(
            rhs, dataset, plain_powers=plain_powers, deadline=deadline
        )
        if integrated.predicted_field is not None:
            notes.extend(_boundary_notes(dataset))
        return integrated, notes
    except Exception as exc:
        return (
            IntegrationResult(
                success=False,
                warning=f"Integration failed: {exc}",
            ),
            notes,
        )
