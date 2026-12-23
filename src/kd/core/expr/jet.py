
from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple, TypeAlias

import sympy
from sympy import Expr

from kd.core.expr.executor import DIFF_OPERATOR_PATTERN, UNITY_TOKEN
from kd.core.expr.expansion import bounded_derivative, bounded_expand, bounded_power
from kd.core.expr.naming import build_derivative_name, parse_compound_derivative
from kd.core.expr.term_features import TermVocabulary

Monomial: TypeAlias = Expr

JetExpansion: TypeAlias = frozenset[tuple[Monomial, Expr]]


_EPS = sympy.Rational(1, 10**10)



_CACHE_SIZE = 65536

_Multiindex = tuple[tuple[str, int], ...]


def _recip(denominator: Expr) -> Expr:
    if bounded_expand(denominator) == 0:
        return 1 / _EPS
    return 1 / denominator


def _log(argument: Expr) -> Expr:
    if bounded_expand(argument) == 0:
        return sympy.log(_EPS)
    return sympy.log(argument)


def _divide(numerator: Expr, denominator: Expr) -> Expr:
    return numerator * _recip(denominator)


class _Degrees(NamedTuple):

    low: Fraction | float
    high: Fraction | float



_OPAQUE = _Degrees(Fraction(0), Fraction(0))
_ANY = _Degrees(-math.inf, math.inf)


def _degrees_of_sum(*parts: _Degrees) -> _Degrees:
    return _Degrees(min(part.low for part in parts), max(part.high for part in parts))


def _degrees_of_product(*parts: _Degrees) -> _Degrees:
    return _Degrees(sum(part.low for part in parts), sum(part.high for part in parts))


def _degrees_of_power(base: _Degrees, exponent: Fraction) -> _Degrees:
    ends = [exponent * end for end in base]
    return _Degrees(min(ends), max(ends))


def _degrees_of_recip(base: _Degrees) -> _Degrees:

    return _degrees_of_sum(_degrees_of_power(base, Fraction(-1)), _OPAQUE)


class _Operation(NamedTuple):

    apply: Callable[..., Expr]
    degrees: Callable[..., _Degrees]




_OPERATIONS: dict[tuple[str, int], _Operation] = {
    ("add", 2): _Operation(operator.add, _degrees_of_sum),
    ("sub", 2): _Operation(operator.sub, _degrees_of_sum),
    ("mul", 2): _Operation(operator.mul, _degrees_of_product),
    ("div", 2): _Operation(
        _divide, lambda a, b: _degrees_of_product(a, _degrees_of_recip(b))
    ),
    ("neg", 1): _Operation(operator.neg, _degrees_of_sum),
    ("n2", 1): _Operation(
        lambda base: bounded_power(base, 2),
        lambda base: _degrees_of_power(base, Fraction(2)),
    ),
    ("n3", 1): _Operation(
        lambda base: bounded_power(base, 3),
        lambda base: _degrees_of_power(base, Fraction(3)),
    ),
    ("recip", 1): _Operation(_recip, _degrees_of_recip),
    ("sin", 1): _Operation(sympy.sin, lambda _: _OPAQUE),
    ("cos", 1): _Operation(sympy.cos, lambda _: _OPAQUE),
    ("exp", 1): _Operation(sympy.exp, lambda _: _ANY),
    ("log", 1): _Operation(_log, lambda _: _OPAQUE),
    ("sqrt", 1): _Operation(
        sympy.sqrt, lambda base: _degrees_of_power(base, Fraction(1, 2))
    ),
}



_BINARY: dict[type[ast.operator], Callable[[Expr, Expr], Expr]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _divide,
}


def _multiindex(orders: dict[str, int]) -> _Multiindex:
    return tuple(sorted((axis, order) for axis, order in orders.items() if order))


def _jet_name(field: str, multiindex: _Multiindex) -> str:


    return ",".join([field, *(f"{axis}:{order}" for axis, order in multiindex)])


def _kd_name(jet_name: str) -> str:
    field, *segments = jet_name.split(",")
    name = field
    for segment in segments:
        axis, order = segment.split(":")
        name = build_derivative_name(name, axis, int(order))
    return name


class _Jet:

    def __init__(self, vocabulary: TermVocabulary) -> None:
        self.vocabulary = vocabulary
        self.coordinates = {name: sympy.Symbol(name) for name in vocabulary.coordinates}
        self.index: dict[Expr, tuple[str, _Multiindex]] = {}

    def symbol(self, field: str, multiindex: _Multiindex) -> Expr:
        symbol = sympy.Symbol(_jet_name(field, multiindex))
        self.index[symbol] = (field, multiindex)
        return symbol

    def name(self, name: str) -> Expr:
        if name == UNITY_TOKEN:
            return sympy.Integer(1)
        if name == self.vocabulary.gauge_constant:


            return sympy.Symbol(name)
        if name in self.coordinates:
            return self.coordinates[name]
        if name in self.vocabulary.fields:
            return self.symbol(name, ())
        parsed = parse_compound_derivative(
            name,
            known_fields=set(self.vocabulary.fields),
            known_axes=set(self.vocabulary.coordinates),
        )
        if parsed is None:
            raise ValueError(f"Unresolvable term symbol {name!r}")
        field, segments = parsed
        orders: dict[str, int] = {}
        for axis, order in segments:
            orders[axis] = orders.get(axis, 0) + order
        return self.symbol(field, _multiindex(orders))

    def total_derivative(self, expression: Expr, axis: str) -> Expr:
        if expression in self.index:
            return self._raised(expression, axis)
        result = sympy.diff(expression, self.coordinates[axis])
        for symbol in list(expression.free_symbols & self.index.keys()):
            result += sympy.diff(expression, symbol) * self._raised(symbol, axis)
        return result

    def derivative(self, expression: Expr, axis: str, order: int) -> Expr:
        for _ in range(order):
            expression = bounded_derivative(self.total_derivative(expression, axis))
        return expression

    def _raised(self, symbol: Expr, axis: str) -> Expr:
        field, multiindex = self.index[symbol]
        orders = dict(multiindex)
        orders[axis] = orders.get(axis, 0) + 1
        return self.symbol(field, _multiindex(orders))


def _derivative(
    head: str, match: re.Match[str], arguments: list[Expr], jet: _Jet
) -> Expr:
    if len(arguments) != 1:
        raise ValueError(f"Open-form derivative {head} requires exactly one argument")
    axis = match.group(2)
    if axis not in jet.coordinates:
        raise ValueError(
            f"Derivative axis {axis!r} of {head!r} is outside the vocabulary"
        )
    order = int(match.group(1) or "1")
    if order < 1:
        raise ValueError(f"Diff order must be >= 1, got {order} in {head!r}")
    return jet.derivative(arguments[0], axis, order)


def _bracket_derivative(node: ast.Attribute, jet: _Jet) -> Expr:
    parsed = parse_compound_derivative(
        f"u{node.attr}", known_fields={"u"}, known_axes=set(jet.coordinates)
    )
    if parsed is None or not jet.coordinates:
        raise ValueError(
            f"{node.attr!r} after a bracket is not a derivative along the axes "
            f"{sorted(jet.coordinates)}"
        )
    expression = _expression(node.value, jet)
    for axis, order in parsed[1]:
        expression = jet.derivative(expression, axis, order)
    return expression


def _exponent(node: ast.expr) -> Expr:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sympy.Integer(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_exponent(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return sympy.Rational(_exponent(node.left), _exponent(node.right))
    raise ValueError(
        f"Exponent {ast.unparse(node)!r} is not an integer or a ratio of "
        "integer literals"
    )


def _infix(node: ast.expr, jet: _Jet) -> Expr:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if node.value == math.inf:
            raise ValueError("A number is larger than a float can hold (inf)")

        return sympy.Rational(repr(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        operand = _expression(node.operand, jet)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exponent = _expression(node.left, jet), _exponent(node.right)

        power = bounded_power(base, abs(exponent))
        return _recip(power) if exponent < 0 else power
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _expression(node.left, jet)
        return _BINARY[type(node.op)](left, _expression(node.right, jet))
    raise ValueError(
        f"Unsupported term syntax {type(node).__name__} in {ast.unparse(node)!r}"
    )


def _operation(head: str, arity: int) -> _Operation:
    operation = _OPERATIONS.get((head, arity))
    if operation is None:
        raise ValueError(
            f"Term head {head!r} with {arity} argument(s) has no jet expansion"
        )
    return operation


def _expression(node: ast.expr, jet: _Jet) -> Expr:
    if isinstance(node, ast.Name):
        return jet.name(node.id)
    if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
        return _bracket_derivative(node, jet)
    if not isinstance(node, ast.Call):
        return _infix(node, jet)
    if not isinstance(node.func, ast.Name):
        raise ValueError(f"Unsupported term syntax: {type(node).__name__}")
    head = node.func.id
    arguments = [_expression(argument, jet) for argument in node.args]
    match = DIFF_OPERATOR_PATTERN.fullmatch(head)
    if match is not None:
        return _derivative(head, match, arguments, jet)
    return _operation(head, len(arguments)).apply(*arguments)


def _addends(expression: Expr) -> Iterator[tuple[Expr, Monomial]]:
    for addend in sympy.Add.make_args(bounded_expand(expression)):
        if addend == 0:
            continue
        symbols = addend.free_symbols
        if not symbols:
            yield addend, sympy.Integer(1)
            continue
        yield addend.as_independent(*symbols, as_Add=False)


def _degrees(expression: Expr, symbol: Expr | None) -> _Degrees:
    if expression.is_Symbol:
        degree = Fraction(symbol is None or symbol == expression)
        return _Degrees(degree, degree)
    if expression.is_Add or expression.is_Mul:
        parts = [_degrees(part, symbol) for part in expression.args]
        return (_degrees_of_sum if expression.is_Add else _degrees_of_product)(*parts)
    if expression.is_Pow and expression.exp.is_Rational:
        exponent = Fraction(int(expression.exp.p), int(expression.exp.q))
        return _degrees_of_power(_degrees(expression.base, symbol), exponent)
    return _ANY if isinstance(expression, sympy.exp | sympy.Pow) else _OPAQUE


def _term_degrees(node: ast.expr, jet: _Jet, symbol: Expr | None) -> _Degrees:
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or DIFF_OPERATOR_PATTERN.fullmatch(node.func.id)
    ):
        return _degrees(_expression(node, jet), symbol)
    parts = [_term_degrees(argument, jet, symbol) for argument in node.args]
    return _operation(node.func.id, len(parts)).degrees(*parts)


def _may_hold(node: ast.expr, jet: _Jet, monomial: Monomial) -> bool:
    for symbol in (None, *monomial.free_symbols):
        low, high = _term_degrees(node, jet, symbol)
        least, greatest = _degrees(monomial, symbol)
        if least < low or greatest > high:
            return False
    return True


def _law_tree(term_ir: str) -> ast.expr:

    from kd.core.equation.signature import law_term_key

    return ast.parse(law_term_key(term_ir), mode="eval").body


@lru_cache(maxsize=_CACHE_SIZE)
def jet_expansion(term_ir: str, vocabulary: TermVocabulary) -> JetExpansion:
    expression = _expression(_law_tree(term_ir), _Jet(vocabulary))
    summed: dict[Monomial, Expr] = {}
    for coefficient, monomial in _addends(expression):
        summed[monomial] = summed.get(monomial, sympy.Integer(0)) + coefficient
    return frozenset(
        (monomial, coefficient)
        for monomial, coefficient in summed.items()
        if coefficient != 0
    )


@lru_cache(maxsize=_CACHE_SIZE)
def jet_monomials(term_ir: str, vocabulary: TermVocabulary) -> frozenset[Monomial]:
    return frozenset(monomial for monomial, _ in jet_expansion(term_ir, vocabulary))


@lru_cache(maxsize=_CACHE_SIZE)
def jet_shares(
    term_ir: str, vocabulary: TermVocabulary, monomials: frozenset[Monomial]
) -> bool:
    tree, jet = _law_tree(term_ir), _Jet(vocabulary)
    if not any(_may_hold(tree, jet, monomial) for monomial in monomials):
        return False
    return not monomials.isdisjoint(jet_monomials(term_ir, vocabulary))


def jet_polynomial(
    expression: str, vocabulary: TermVocabulary
) -> dict[Monomial, float]:


    code = expression.replace(")_", ")._")
    try:
        parsed = ast.parse(code, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Cannot read {expression!r}: {exc.msg}") from exc
    polynomial: dict[Monomial, float] = {}
    for coefficient, monomial in _addends(_expression(parsed, _Jet(vocabulary))):
        try:
            value = float(coefficient)
        except TypeError as exc:
            raise ValueError(
                f"The number {coefficient} in {expression!r} is not real"
            ) from exc
        polynomial[monomial] = polynomial.get(monomial, 0.0) + value
    return polynomial


def monomial_label(monomial: Monomial) -> str:
    names = {
        symbol: sympy.Symbol(_kd_name(symbol.name))
        for symbol in monomial.free_symbols
        if "," in symbol.name
    }
    return str(monomial.xreplace(names))


__all__ = [
    "JetExpansion",
    "Monomial",
    "jet_expansion",
    "jet_monomials",
    "jet_polynomial",
    "jet_shares",
    "monomial_label",
]
