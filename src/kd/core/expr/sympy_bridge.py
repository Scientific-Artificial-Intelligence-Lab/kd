
from __future__ import annotations

import ast
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from typing import Any, cast

import sympy
from sympy import Expr
from sympy.core.relational import Equality
from torch import Tensor

from kd.core.expr.display_spelling import (
    SCALAR_DISPLAY_CLASSES,
    diff_display_class,
    lap_display_class,
    scalar_display,
    scalar_value,
)
from kd.core.expr.executor import DIFF_OPERATOR_PATTERN
from kd.core.expr.expansion import (
    ExpansionTooLongError,
    bounded_expand,
    bounded_power,
    expansion_size,
)
from kd.core.expr.naming import build_derivative_name, parse_compound_derivative
from kd.core.expr.registry import POWER_CLAMP, PROTECTED_OPERATORS

logger = logging.getLogger(__name__)

_DEFAULT_LHS_LABEL = "u_t"



_LAP_FUNC = lap_display_class()

_KD_OPS: dict[str, Callable[..., Any]] = {
    "add": lambda left, right: left + right,
    "mul": lambda left, right: left * right,
    "sub": lambda left, right: left - right,
    "div": lambda left, right: left / right,
    "neg": lambda value: -value,
    "n2": lambda value: bounded_power(sympy.sympify(value), 2),
    "n3": lambda value: bounded_power(sympy.sympify(value), 3),
    "recip": lambda value: 1 / value,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "exp": sympy.exp,
    "log": sympy.log,

    "sqrt": sympy.sqrt,



    "lap": lambda value: _LAP_FUNC(value),
}


_SYMPY_FUNC_TO_IR: dict[type, str] = {
    sympy.sin: "sin",
    sympy.cos: "cos",
    sympy.exp: "exp",
    sympy.log: "log",
    _LAP_FUNC: "lap",
    **{function: name for name, function in SCALAR_DISPLAY_CLASSES.items()},
}





_ZERO = sympy.Symbol("0", positive=True)
_EPS = sympy.Rational(1, 10**10)

_PRINTED_ZERO = sympy.Symbol("0")


_WEIGHT_DIGITS = 40

_IDENTIFIER = re.compile(r"[^\W\d]\w*")
_VARIABLE = re.compile(r"\b[^\W\d]\w*\b(?!\()")






_MAX_EXPANSION = 200
_MAX_EXPANSION_NAMES = 2000


_MAX_FACTORS = 200


_MAX_EXACT_BITS = 128

_MAX_LOG = 50


def display_expand(expression: Expr) -> Expr:
    products, names = expansion_size(expression)
    if products > _MAX_EXPANSION or names > _MAX_EXPANSION_NAMES:
        return expression
    return cast(Expr, sympy.expand(expression))


def _largest_factor(expression: Expr, clamp: float | None) -> Expr:
    if expression in (_ZERO, _PRINTED_ZERO):
        return cast(Expr, sympy.Float(_EPS, _WEIGHT_DIGITS))
    if expression.is_number:
        return cast(Expr, abs(expression.n(_WEIGHT_DIGITS)))
    parts = [_largest_factor(argument, clamp) for argument in expression.args]
    if expression.is_Add:
        return max(parts)
    if expression.is_Mul:
        return cast(Expr, sympy.Mul(*parts))
    if isinstance(expression, sympy.UnevaluatedExpr):
        return parts[0] if clamp is None else cast(Expr, sympy.Float(clamp))
    if isinstance(expression, SCALAR_DISPLAY_CLASSES["sqrt"]):
        return cast(Expr, parts[0] ** sympy.Rational(1, 2))
    power = expression.exp if expression.is_Pow else sympy.nan
    if power.is_Rational and (power > 0 or not expression.base.is_Add):
        return cast(Expr, parts[0] ** power)
    if isinstance(expression, sympy.log):
        return cast(Expr, max(sympy.Integer(1), abs(sympy.log(parts[0]))))
    return cast(Expr, sympy.Integer(1))


def _is_zero(value: Any) -> bool:



    expanded = display_expand(sympy.sympify(value))
    return bool(expanded.is_Number and expanded.is_zero)


def _protected_recip(value: Any) -> Expr:
    return cast(Expr, 1 / (_ZERO if _is_zero(value) else value))


def _protected_power(value: Any, exponent: int) -> Expr:
    value = sympy.sympify(value)
    if value.has(_ZERO, _PRINTED_ZERO):
        value = sympy.UnevaluatedExpr(value.subs(_ZERO, _PRINTED_ZERO))
    factor, rest = value.as_coeff_Mul()
    if factor.is_Rational and factor.p.bit_length() + factor.q.bit_length() > (
        _MAX_EXACT_BITS
    ):
        value = sympy.Float(factor) * rest
    return cast(Expr, value**exponent)


def _computed_scalar(name: str, value: Any) -> Expr:
    value = sympy.sympify(value)
    unit = sympy.Integer(1)
    if value.free_symbols == {_ZERO}:

        value, unit = value.subs(_ZERO, _EPS), _EPS / _ZERO
    number = scalar_value(name, value) if value.is_Number else None
    if number is not None:
        return cast(Expr, number * unit)
    if value.free_symbols <= {_PRINTED_ZERO}:
        return cast(Expr, SCALAR_DISPLAY_CLASSES[name](value))
    if name == "sqrt" and any(map(_is_deep_power, sympy.Mul.make_args(value))):
        return _spelled_root(value)
    if name == "exp" and any(map(_is_large_log, sympy.Add.make_args(value))):
        return cast(Expr, SCALAR_DISPLAY_CLASSES[name](value))
    return cast(Expr, _KD_OPS[name](value))


def _is_deep_power(factor: Expr) -> bool:
    return bool(factor.is_Pow and factor.has(sympy.Function))


def _is_large_log(addend: Expr) -> bool:
    factor = addend.subs(_ZERO, _EPS).as_coeff_Mul()[0]
    return bool(addend.has(sympy.log) and abs(factor) > _MAX_LOG)


def _spelled_root(value: Expr) -> Expr:
    variables = value.free_symbols - {_ZERO}
    constant, rest = value.as_independent(*variables, as_Add=False)
    if not constant.is_positive:
        constant, rest = sympy.Integer(1), value
    return cast(Expr, sympy.sqrt(constant) * SCALAR_DISPLAY_CLASSES["sqrt"](rest))


def _protected_log(value: Any) -> Expr:
    return _computed_scalar("log", 0 if _is_zero(value) else value)


_POWERS: dict[str, Callable[..., Any]] = {
    "n2": lambda value: _protected_power(value, 2),
    "n3": lambda value: _protected_power(value, 3),
}
_SCALARS = ("sin", "cos", "exp", "log", "sqrt")

_DISPLAYED: dict[str, Callable[..., Any]] = {
    **_POWERS,
    **{name: partial(scalar_display, name) for name in _SCALARS},
}


_PROTECTED: dict[str, Callable[..., Any]] = {
    **_POWERS,
    **{name: partial(_computed_scalar, name) for name in _SCALARS},
    "log": _protected_log,
    "div": lambda left, right: left * _protected_recip(right),
    "recip": _protected_recip,
}


@dataclass
class FormattedEquation:

    latex: str
    unicode: str
    sympy_expr: Equality
    lhs: str
    rhs: Expr


def _fallback_symbol(code: str) -> Expr:
    return cast(Expr, sympy.Symbol(code))


def _parse_expression(code: str) -> ast.Expression:
    if not code.strip():
        raise ValueError("Expression cannot be empty")
    try:
        return ast.parse(code.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {code!r}") from exc


def _extract_names(tree: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def variable_names(code: str) -> set[str]:
    tree = _parse_expression(code)
    heads = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and id(node) not in heads
    }


def _derivative_symbol_name(expr: Expr, axis: str, order: int) -> str:
    if isinstance(expr, sympy.Symbol):
        return build_derivative_name(expr.name, axis, order)

    if isinstance(expr, sympy.Function):
        base_str = str(expr)
        axis_suffix = axis * order
        return f"{base_str}_{axis_suffix}"
    return f"d{order}_{axis}"


def _split_constant(
    expr: Expr, axis: str, coordinates: Collection[str]
) -> tuple[Expr, Expr]:
    constants = {_ZERO, *(sympy.Symbol(n) for n in coordinates if n != axis)}
    constant, varying = expr.as_independent(
        *(expr.free_symbols - constants), as_Add=False
    )
    return cast(Expr, constant), cast(Expr, varying)


def _coordinate_derivative(expr: Expr, variable: Expr, order: int) -> Expr | None:
    for _ in range(order):
        expr = expr.diff(variable)
        nodes = islice(sympy.preorder_traversal(expr), _MAX_EXPANSION + 1)
        if sum(1 for _node in nodes) > _MAX_EXPANSION:
            return None
    return expr


def _make_diff_callable(
    name: str, *, fold_derivatives: bool, coordinates: Collection[str] | None
) -> Callable[[Expr], Expr] | None:
    match = DIFF_OPERATOR_PATTERN.match(name)
    if match is None:
        return None
    order_str, axis = match.groups()
    order = int(order_str) if order_str else 1
    diff_func = diff_display_class(name, axis, order)
    if not fold_derivatives:
        return lambda expr: cast(Expr, diff_func(expr))

    def _diff(expr: Expr) -> Expr:


        expr = cast(Expr, sympy.sympify(expr))
        if expr.is_number:
            return cast(Expr, sympy.Integer(0))
        if coordinates is not None:
            variable = sympy.Symbol(axis)
            constant, varying = _split_constant(expr, axis, coordinates)
            if varying.free_symbols <= {variable}:
                derivative = _coordinate_derivative(varying, variable, order)
                if derivative is not None:
                    return cast(Expr, constant * derivative)
            if constant != 1:
                return cast(Expr, constant * _diff(varying))
        if isinstance(expr, sympy.Symbol):
            return cast(Expr, sympy.Symbol(_derivative_symbol_name(expr, axis, order)))
        if isinstance(expr, sympy.Add):
            return cast(Expr, sympy.Add(*(_diff(arg) for arg in expr.args)))
        if isinstance(expr, sympy.Mul):
            numeric = [arg for arg in expr.args if arg.is_number]
            symbolic = [arg for arg in expr.args if not arg.is_number]
            if len(symbolic) == 1:
                return cast(Expr, sympy.Mul(*numeric) * _diff(symbolic[0]))
        return cast(Expr, diff_func(expr))

    return _diff


def _build_namespace(
    names: set[str],
    *,
    fold_derivatives: bool,
    coordinates: Collection[str] | None,
    displayed: bool,
) -> dict[str, Any]:
    namespace: dict[str, Any] = dict(_KD_OPS)
    if displayed:
        namespace.update(_DISPLAYED)
    elif coordinates is not None:
        namespace.update(_PROTECTED)
    for name in names:
        if name in namespace:
            continue
        if name == "one":




            namespace[name] = sympy.Integer(1)
            continue
        diff_callable = _make_diff_callable(
            name, fold_derivatives=fold_derivatives, coordinates=coordinates
        )
        if diff_callable is not None:
            namespace[name] = diff_callable
            continue
        namespace[name] = sympy.Symbol(name)
    return namespace


def _convert(
    code: str,
    *,
    fold_derivatives: bool = True,
    coordinates: Collection[str] | None = None,
    displayed: bool = False,
) -> Expr:
    try:
        tree = _parse_expression(code)
        compiled = compile(tree, "<kd-sympy>", "eval")
        namespace = _build_namespace(
            _extract_names(tree),
            fold_derivatives=fold_derivatives,
            coordinates=coordinates,
            displayed=displayed,
        )
        result = eval(compiled, {"__builtins__": {}}, namespace)
        return cast(Expr, sympy.sympify(result))
    except Exception as exc:
        message = f"Failed to convert expression to SymPy: {code!r}"
        raise ValueError(message) from exc


def to_sympy(
    code: str,
    *,
    strict: bool = True,
    fold_derivatives: bool = True,
    as_computed: bool = False,
    coordinates: Collection[str] = (),
) -> Expr:
    axes = law_coordinates([code], coordinates) if as_computed else None
    try:
        return cast(
            Expr,
            _convert(code, fold_derivatives=fold_derivatives, coordinates=axes).subs(
                _ZERO, _EPS
            ),
        )
    except ValueError:
        if strict:
            raise
        logger.debug("Falling back to Symbol(%r) after SymPy conversion failure", code)
        return _fallback_symbol(code)


def _spelled(code: str, *, strict: bool) -> Expr:
    try:
        return _convert(code, displayed=True)
    except ValueError:
        if strict:
            raise
        logger.debug("Falling back to Symbol(%r) after SymPy conversion failure", code)
        return _fallback_symbol(code)


def to_latex(code: str, *, strict: bool = True) -> str:
    return str(sympy.latex(_spelled(code, strict=strict)))


def expression_text(expression: Expr) -> str:
    return str(sympy.sstr(expression, full_prec=False))


def to_unicode(code: str, *, strict: bool = True) -> str:
    return str(
        sympy.pretty(_spelled(code, strict=strict), use_unicode=True, wrap_line=False)
    )


def _coefficients_to_list(coefficients: Tensor | Sequence[float]) -> list[float]:
    if isinstance(coefficients, Tensor):
        values = coefficients.detach().cpu().flatten().tolist()
        return [float(value) for value in values]
    return [float(value) for value in coefficients]


def _selected_indices(
    n_terms: int,
    selected_indices: Sequence[int] | None,
) -> list[int]:
    if selected_indices is None:
        return list(range(n_terms))
    resolved = list(selected_indices)
    invalid = [i for i in resolved if not 0 <= i < n_terms]
    if invalid:
        raise ValueError(
            f"selected_indices out of range for {n_terms} terms: {invalid}"
        )
    return resolved


def _round_sig(value: float, sig_figs: int) -> float:
    if value == 0.0:
        return 0.0
    magnitude = math.floor(math.log10(abs(value)))
    return round(value, sig_figs - 1 - magnitude)


def _coefficient_number(coefficient: float, sig_figs: int) -> Expr:
    c = _round_sig(coefficient, sig_figs) if sig_figs > 0 else coefficient
    if c == int(c) and abs(c) < 1e12:
        return cast(Expr, sympy.Integer(int(c)))
    return cast(Expr, sympy.Float(c))


def law_coordinates(
    terms: Sequence[str], known: Collection[str] = ()
) -> frozenset[str]:
    heads = map(DIFF_OPERATOR_PATTERN.fullmatch, _IDENTIFIER.findall(" ".join(terms)))
    return frozenset({*known, *(head.group(2) for head in heads if head)})


def zero_division_weight(
    term: str,
    coefficient: float,
    coordinates: Collection[str],
    *,
    clamped_powers: bool = False,
) -> float | None:
    expression = _convert(term, coordinates=coordinates)
    if not expression.has(_ZERO, _PRINTED_ZERO):
        return None
    clamp = POWER_CLAMP if clamped_powers else None
    return abs(coefficient) * float(_largest_factor(display_expand(expression), clamp))


def computed_term(
    term: str, coefficient: float, coordinates: Collection[str]
) -> tuple[Expr, float]:
    expression = _convert(term, coordinates=coordinates)
    if not expression.has(_ZERO):
        return expression, coefficient

    size, signed = expression.subs(_ZERO, _EPS).primitive()
    sign, basis = signed.as_coeff_Mul()
    return basis, coefficient * float(size * sign)


def _finite_coefficient(coefficient: float) -> float:
    if not math.isfinite(coefficient):
        raise ValueError("Coefficients must be finite")
    return coefficient


def _build_rhs(
    terms: Sequence[str],
    coefficient_values: Sequence[float],
    indices: Sequence[int],
    *,
    sig_figs: int = 0,
) -> Expr:
    rhs = cast(Expr, sympy.Integer(0))
    for index in indices:
        coefficient = _finite_coefficient(coefficient_values[index])
        if coefficient != 0.0:
            rhs += _coefficient_number(coefficient, sig_figs) * _convert(terms[index])
    try:
        return bounded_expand(rhs)
    except ExpansionTooLongError:
        return rhs


def _derivative_merger(
    terms: Sequence[str], field: str, coordinates: Collection[str]
) -> Callable[[Expr], Expr]:
    axes = set(coordinates)
    fields = {field}
    fields.update(n for n in _IDENTIFIER.findall(" ".join(terms)) if "_" not in n)

    def total_order(symbol: Expr) -> Expr:
        parsed = parse_compound_derivative(
            symbol.name, known_fields=fields, known_axes=axes
        )
        if parsed is None:
            return symbol
        name, segments = parsed
        for axis in sorted({axis for axis, _order in segments}):
            order = sum(order for other, order in segments if other == axis)
            name = build_derivative_name(name, axis, order)
        return cast(Expr, sympy.Symbol(name))

    def merge(basis: Expr) -> Expr:
        powers = basis.as_powers_dict()
        if not all(name.is_Symbol and power > 0 for name, power in powers.items()):
            return basis
        return cast(Expr, basis.xreplace({name: total_order(name) for name in powers}))


    return merge if axes else lambda basis: basis


def term_basis(term: str, lhs: str, coordinates: Collection[str]) -> Expr:
    basis, _weight = computed_term(term, 1.0, coordinates)
    merge = _derivative_merger([term], lhs.rpartition("_")[0], coordinates)
    addends = (addend.as_coeff_Mul() for addend in sympy.Add.make_args(basis))
    merged = sympy.Add(*(weight * merge(part) for weight, part in addends))
    if not merged.free_symbols:
        return cast(Expr, sympy.Integer(0 if _is_zero(merged) else 1))
    _factor, part = merged.primitive()
    return cast(
        Expr,
        sympy.Mul(
            *(
                (
                    -base
                    if power.is_integer and base.could_extract_minus_sign()
                    else base
                )
                ** power
                for base, power in part.as_powers_dict().items()
            )
        ),
    )


def _sum_like_terms(
    addends: Iterable[Expr],
    merge: Callable[[Expr], Expr],
    *,
    sig_figs: int,
    exact: bool = True,
) -> Expr:
    like: dict[Expr, dict[Expr, float]] = {}
    for addend in addends:
        weight, basis = addend.as_coeff_Mul()
        parts = like.setdefault(merge(basis), {})

        value = _finite_coefficient(float(sympy.Float(weight)))
        parts[basis] = parts.get(basis, 0.0) + value
    weights: dict[Expr, float] = {}
    for basis, parts in like.items():
        if exact or min(parts.values()) > 0 or max(parts.values()) < 0:
            weights[basis] = sum(parts.values())
        else:
            weights.update(parts)
    rounded = (_coefficient_number(w, sig_figs) * b for b, w in weights.items())
    printed = sympy.Add(*map(display_expand, rounded))
    if not exact:
        return cast(Expr, printed)
    pairs = (addend.as_coeff_Mul() for addend in sympy.Add.make_args(printed))
    return cast(Expr, sympy.Add(*(weight * merge(basis) for weight, basis in pairs)))


@dataclass(frozen=True)
class PrintedAddend:

    expression: Expr
    code: str
    weight: float
    factors: dict[int, float]


@dataclass
class _LikeTerms:

    columns: list[Expr] = field(default_factory=list)
    factors: defaultdict[int, float] = field(default_factory=lambda: defaultdict(float))


def _addend(
    expression: Expr,
    code: str,
    factors: Mapping[int, float],
    coefficients: Sequence[float],
) -> PrintedAddend:
    weight = sum(factor * coefficients[index] for index, factor in factors.items())
    return PrintedAddend(expression, code, weight, dict(factors))


def fitted_addends(
    terms: Sequence[str],
    coefficients: Sequence[float],
    *,
    coordinates: Collection[str],
    positions: Iterable[int],
) -> list[PrintedAddend]:
    same: defaultdict[str, dict[int, float]] = defaultdict(dict)
    for index in positions:
        same[terms[index]][index] = 1.0
    return [
        _addend(computed_term(term, 1.0, coordinates)[0], term, factors, coefficients)
        for term, factors in same.items()
    ]


def printed_law_addends(
    terms: Sequence[str],
    coefficients: Sequence[float],
    *,
    lhs: str,
    coordinates: Collection[str],
) -> list[PrintedAddend]:
    axes = law_coordinates(terms, coordinates)
    merge = _derivative_merger(terms, lhs.rpartition("_")[0], axes)
    read = {
        index: to_sympy(terms[index], as_computed=True, coordinates=axes)
        for index, value in enumerate(coefficients)
        if _finite_coefficient(value) != 0.0
    }
    codes = _addend_columns(like := _like_terms(read, merge), terms)
    unread = {i for basis in like if codes[basis] is None for i in like[basis].factors}
    if unread:
        read = {i: expression for i, expression in read.items() if i not in unread}
        codes = _addend_columns(like := _like_terms(read, merge), terms)
    addends = [
        _addend(basis, code, like[basis].factors, coefficients)
        for basis, code in codes.items()
        if code is not None
    ]
    addends += fitted_addends(
        terms, coefficients, coordinates=axes, positions=sorted(unread)
    )
    return _in_printed_order([addend for addend in addends if addend.weight != 0.0])


def _in_printed_order(addends: list[PrintedAddend]) -> list[PrintedAddend]:

    law = sympy.Add(*(sympy.Float(a.weight) * a.expression for a in addends))
    place = {
        term.as_coeff_Mul()[1]: index
        for index, term in enumerate(law.as_ordered_terms())
    }
    return sorted(addends, key=lambda a: place.get(a.expression, len(place)))


def _like_terms(
    read: Mapping[int, Expr], merge: Callable[[Expr], Expr]
) -> dict[Expr, _LikeTerms]:
    whole: defaultdict[Expr, _LikeTerms] = defaultdict(_LikeTerms)
    for index, expression in read.items():
        for addend in sympy.Add.make_args(expression):
            factor, basis = addend.as_coeff_Mul()
            if factor != 0:
                like = whole[merge(basis)]
                like.columns.append(basis)
                like.factors[index] += float(sympy.Float(factor))
    printed: defaultdict[Expr, _LikeTerms] = defaultdict(_LikeTerms)
    for expression, like in whole.items():
        for addend in sympy.Add.make_args(display_expand(expression)):
            factor, basis = addend.as_coeff_Mul()
            part = printed[merge(basis)]
            part.columns += like.columns if basis == expression else [basis]
            for index, value in like.factors.items():
                part.factors[index] += value * float(sympy.Float(factor))
    return printed


def _addend_columns(
    like: Mapping[Expr, _LikeTerms], terms: Sequence[str]
) -> dict[Expr, str | None]:
    uses = Counter(index for part in like.values() for index in part.factors)
    codes: dict[Expr, str | None] = {}
    for basis, part in like.items():
        (index, factor), *others = part.factors.items()
        if basis == 1:
            codes[basis] = "one"
        elif not others and factor == 1.0 and uses[index] == 1:
            codes[basis] = terms[index]
        else:
            codes[basis] = _column(basis if basis in part.columns else part.columns[0])
    return codes


def _column(expression: Expr) -> str | None:
    if any(not call.free_symbols for call in expression.atoms(sympy.Function)):
        return None
    try:
        code = from_sympy(expression)
        _parse_expression(code)
    except ValueError:
        return None
    return code


def law_text(code: str, *, sig_figs: int) -> str:
    lhs, rhs = (part.strip() for part in code.split("=", maxsplit=1))
    coordinates = law_coordinates([code])
    merge = _derivative_merger([rhs], lhs.rpartition("_")[0], coordinates)
    left, right = (
        to_sympy(side, as_computed=True, coordinates=coordinates) for side in (lhs, rhs)
    )
    addends = sympy.Add.make_args(right)
    printed = _sum_like_terms(addends, merge, sig_figs=sig_figs, exact=False)
    return f"{expression_text(left)} = {expression_text(printed)}"


_DEFAULT_SIG_FIGS = 4




_TIME_DERIVATIVE_TARGET = re.compile(r"d(?P<state>[^\W\d]\w*)_dt")


class _TimeDerivativeTarget(sympy.Symbol):

    def _latex(self, printer: Any) -> str:
        match = _TIME_DERIVATIVE_TARGET.fullmatch(self.name)
        assert match is not None
        return rf"\dot{{{printer._print(sympy.Symbol(match['state']))}}}"


def _lhs_symbol(lhs: str, variables: Collection[str] | None) -> Expr:
    match = _TIME_DERIVATIVE_TARGET.fullmatch(lhs)
    if match is not None and (variables is None or match["state"] in variables):
        return cast(Expr, _TimeDerivativeTarget(lhs))
    return cast(Expr, sympy.Symbol(lhs))


def format_pde(
    terms: Sequence[str],
    coefficients: Tensor | Sequence[float],
    *,
    lhs: str = _DEFAULT_LHS_LABEL,
    selected_indices: Sequence[int] | None = None,
    sig_figs: int = _DEFAULT_SIG_FIGS,
    variables: Collection[str] | None = None,
    as_computed: bool = False,
    coordinates: Collection[str] = (),
    merge_orders: bool = True,
) -> FormattedEquation:
    coefficient_values = _coefficients_to_list(coefficients)
    if len(terms) != len(coefficient_values):
        raise ValueError("terms and coefficients must have the same length")
    indices = _selected_indices(len(terms), selected_indices)
    if as_computed:
        axes = law_coordinates(terms, coordinates)
        addends = (
            sympy.Float(_finite_coefficient(coefficient_values[index])) * addend
            for index in indices
            if coefficient_values[index] != 0.0
            for addend in sympy.Add.make_args(
                to_sympy(terms[index], as_computed=True, coordinates=axes)
            )
        )
        merge = _derivative_merger(
            terms, lhs.rpartition("_")[0], axes if merge_orders else ()
        )
        rhs = _sum_like_terms(addends, merge, sig_figs=sig_figs)
    else:
        rhs = _build_rhs(terms, coefficient_values, indices, sig_figs=sig_figs)
    equation = sympy.Eq(_lhs_symbol(lhs, variables), rhs, evaluate=False)
    return FormattedEquation(
        latex=str(sympy.latex(equation)),
        unicode=str(sympy.pretty(equation, use_unicode=True, wrap_line=False)),
        sympy_expr=equation,
        lhs=lhs,
        rhs=rhs,
    )


def are_equivalent(expr_a: str, expr_b: str) -> bool:
    return bool(sympy.expand(to_sympy(expr_a) - to_sympy(expr_b)) == 0)


def _fold_funcall(name: str, args: Sequence[str]) -> str:
    if not args:
        raise ValueError(f"Cannot fold empty argument list for {name}")
    if len(args) == 1:
        return args[0]
    result = args[-1]
    for arg in reversed(args[:-1]):
        result = f"{name}({arg}, {result})"
    return result


def _serialize_rational(expr: sympy.Rational) -> str:
    if expr.q == 1:
        return str(expr.p)
    return str(float(expr))


def _repeat_mul(base: str, exponent: int) -> str:
    if exponent > _MAX_FACTORS:
        raise ValueError(f"A product of {exponent} equal factors is too long for kd IR")
    return _fold_funcall("mul", [base] * exponent)


def _serialize_pow(base_ir: str, exponent: int) -> str:
    if exponent == 2:
        return f"n2({base_ir})"
    if exponent == 3:
        return f"n3({base_ir})"
    if exponent > 0:
        return _repeat_mul(base_ir, exponent)
    if exponent == -1:
        return f"recip({base_ir})"




    return f"recip({_serialize_pow(base_ir, -exponent)})"


def _serialize_power(expr: sympy.Pow) -> str:
    exponent = expr.exp
    if exponent.is_Float:
        exact = sympy.Rational(exponent)
        if exact.q in (1, 2):
            return _sympy_to_ir(sympy.Pow(expr.base, exact))
    elif exponent.is_Rational and exponent.q in (1, 2):
        base_ir = _sympy_to_ir(expr.base)
        if exponent.q == 2:
            base_ir = f"sqrt({base_ir})"
        return _serialize_pow(base_ir, int(exponent.p))
    raise ValueError(
        f"Unsupported power for kd IR: {expr!r}; supported exponents are "
        "integers and half-integers p/2 (spelled with sqrt)"
    )


def _sympy_to_ir(expr: Expr) -> str:
    if isinstance(expr, sympy.Symbol):
        return cast(str, expr.name)
    if isinstance(expr, sympy.Integer):
        return str(int(expr))
    if isinstance(expr, sympy.Float):
        return str(float(expr))
    if isinstance(expr, sympy.Rational):
        return _serialize_rational(expr)
    if isinstance(expr, sympy.Add):
        terms = [_sympy_to_ir(arg) for arg in expr.as_ordered_terms()]
        return _fold_funcall("add", terms)
    if isinstance(expr, sympy.Mul):
        return _fold_funcall(
            "mul",
            [_sympy_to_ir(arg) for arg in expr.as_ordered_factors()],
        )
    if isinstance(expr, sympy.Pow):
        return _serialize_power(expr)
    if isinstance(expr, sympy.Function) and DIFF_OPERATOR_PATTERN.match(
        type(expr).__name__
    ):
        if len(expr.args) != 1:
            raise ValueError(
                f"{type(expr).__name__}() expects 1 argument, got {len(expr.args)}"
            )
        return f"{type(expr).__name__}({_sympy_to_ir(expr.args[0])})"

    func_name = _SYMPY_FUNC_TO_IR.get(type(expr))
    if func_name is not None:
        if len(expr.args) != 1:
            raise ValueError(f"{func_name}() expects 1 argument, got {len(expr.args)}")
        return f"{func_name}({_sympy_to_ir(expr.args[0])})"
    raise ValueError(f"Unsupported SymPy expression for kd IR: {expr!r}")


def symbolic_diff(code: str, var: str) -> str:
    if not var:
        raise ValueError("var must be a non-empty symbol name")
    derivative = cast(
        Expr,
        sympy.expand(sympy.diff(to_sympy(code), sympy.Symbol(var))),
    )
    return _sympy_to_ir(derivative)


def from_sympy(expr: Expr) -> str:
    return _sympy_to_ir(expr)


def printed_addends(term: str, coordinates: Collection[str]) -> list[tuple[str, float]]:
    try:
        expression = to_sympy(term, as_computed=True, coordinates=coordinates)
        pairs = [part.as_coeff_Mul() for part in sympy.Add.make_args(expression)]
        addends = [
            ("one" if basis == 1 else from_sympy(basis), float(value))
            for value, basis in pairs
            if value
        ]
    except ValueError:
        return [(term, 1.0)]
    shown = " ".join(part for part, _ in addends if part != "one")
    cancelled = len(_VARIABLE.findall(shown)) < len(_VARIABLE.findall(term))
    guards, given = (
        sum(name in PROTECTED_OPERATORS for name in _IDENTIFIER.findall(text))
        for text in (shown, term)
    )
    constant = any(not call.free_symbols for call in expression.atoms(sympy.Function))
    if cancelled and not constant and guards <= given:
        return addends
    return [(term, 1.0)]


__all__ = [
    "FormattedEquation",
    "PrintedAddend",
    "are_equivalent",
    "fitted_addends",
    "format_pde",
    "from_sympy",
    "printed_addends",
    "printed_law_addends",
    "symbolic_diff",
    "to_latex",
    "to_sympy",
    "to_unicode",
]
