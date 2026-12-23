
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Final, assert_never

from kd.core.equation.projection import active_law
from kd.core.equation.types import (
    Coefficient,
    Equation,
    Evolution,
    Homogeneous,
    LhsSpec,
    Regression,
    Scalar,
)
from kd.core.expr.naming import build_derivative_name
from kd.core.expr.sympy_bridge import (
    FormattedEquation,
    expression_text,
    format_pde,
    law_coordinates,
    variable_names,
    zero_division_weight,
)

HOMOGENEOUS_LHS_LABEL: Final[str] = "0"







DEFAULT_LHS_LABEL: Final[str] = "u_t"




_PRINTED_WEIGHT_RTOL: Final[float] = 1e-4


def render_homogeneous_label(eq: Homogeneous) -> str:
    return " + ".join(term_ir for term_ir, _coefficient in eq.terms) + " = 0"


def render_lhs_label(lhs_spec: LhsSpec) -> str:
    if lhs_spec.order == 1:
        return f"{lhs_spec.field}_{lhs_spec.axis}"
    return build_derivative_name(lhs_spec.field, lhs_spec.axis, lhs_spec.order)


def _lhs_text(equation: Equation) -> str:
    match equation:
        case Evolution():
            return render_lhs_label(equation.lhs_spec)
        case Regression():
            return equation.lhs_spec.field
        case Homogeneous():
            return HOMOGENEOUS_LHS_LABEL
    assert_never(equation)


def _scalar_value(coefficient: Coefficient) -> float:
    if not isinstance(coefficient, Scalar):
        raise NotImplementedError("Visualization requires scalar coefficients")
    return coefficient.value


def equation_coordinates(equation: Equation) -> tuple[str, ...]:
    axes = equation.attrs.coordinates
    return (*axes, equation.lhs_spec.axis) if isinstance(equation, Evolution) else axes


def published_term_indices(
    terms: Sequence[str],
    weights: Sequence[float],
    active: Sequence[int],
    coordinates: Collection[str],
) -> tuple[int, ...]:
    coordinates = law_coordinates(terms, coordinates)
    zero_division = {
        index: zero_division_weight(term, weight, coordinates)
        for index, (term, weight) in enumerate(zip(terms, weights, strict=True))
        if weight != 0.0
    }
    largest = max(
        (zero_division.get(index) or abs(weights[index]) for index in active),
        default=0.0,
    )
    hidden = [
        index
        for index, weight in zero_division.items()
        if index not in active
        and weight is not None
        and weight >= _PRINTED_WEIGHT_RTOL * largest
    ]
    return tuple(sorted((*active, *hidden)))


def published_indices(equation: Equation) -> tuple[int, ...]:
    if equation.active_indices is None:
        return tuple(range(len(equation.terms)))
    return published_term_indices(
        [term for term, _coefficient in equation.terms],
        [_scalar_value(coefficient) for _term, coefficient in equation.terms],
        equation.active_indices,
        equation_coordinates(equation),
    )


def scalar_equation_terms(equation: Equation) -> tuple[list[str], list[float]]:
    published = published_indices(equation)


    if published == ():
        return [], []
    law = active_law(replace(equation, active_indices=published))
    return (
        [term for term, _coefficient in law.terms],
        [_scalar_value(coefficient) for _term, coefficient in law.terms],
    )


def format_equation(equation: Equation) -> FormattedEquation:
    terms, coefficients = scalar_equation_terms(equation)
    variables: set[str] | None = None
    if isinstance(equation, Regression):
        variables = {
            name
            for term, _coefficient in equation.terms
            for name in variable_names(term)
        }
    return format_pde(
        terms,
        coefficients,
        lhs=_lhs_text(equation),
        variables=variables,
        as_computed=True,
        coordinates=equation_coordinates(equation),
    )


def equation_text(equation: Equation) -> str:
    formatted = format_equation(equation)
    return f"{formatted.lhs} = {expression_text(formatted.rhs)}"
