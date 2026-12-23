
from __future__ import annotations

import math
from itertools import islice
from typing import NamedTuple, cast

import sympy
from sympy import Expr

MAX_NAMES = 5_000



_MAX_BITS = 100_000

_BITS_OF_A_NAME = 4096

_MAX_COUNT = 1_000_000

_LARGE = 12


class ExpansionTooLongError(ValueError):
    pass


class _Size(NamedTuple):

    products: int
    names: int = 0
    below: int = 1
    names_below: int = 0

    @property
    def each(self) -> int:
        return self.names + self.below * self.names_below


def _bits(number: Expr) -> int:
    return max(int(number.p).bit_length(), int(number.q).bit_length())


def _sum_products(addends: int, power: int) -> int:
    if min(addends - 1, power) >= _LARGE:
        return _MAX_COUNT
    return math.comb(addends + power - 1, power)


class _Sizes:

    def __init__(self) -> None:
        self._known: dict[tuple[Expr, int], _Size] = {}

    def of(self, expression: Expr, power: int = 1) -> _Size:
        key = (expression, power)
        if key not in self._known:
            size = self._size(expression, power)
            self._known[key] = _Size(*(min(count, _MAX_COUNT) for count in size))
        return self._known[key]

    def total(self, expression: Expr) -> tuple[int, int]:
        sizes = [self.of(addend) for addend in sympy.Add.make_args(expression)]
        products = sum(size.products for size in sizes)
        return products, sum(size.products * size.each for size in sizes)

    def _size(self, expression: Expr, power: int) -> _Size:
        if expression.is_Rational:
            return _Size(1, power * _bits(expression) // _BITS_OF_A_NAME)
        if not expression.args:
            return _Size(1, int(not expression.is_number))
        if expression.is_Add:
            return self._sum(expression, power)
        if expression.is_Mul:
            return self._product([self.of(part, power) for part in expression.args])
        if expression.is_Pow and expression.exp.is_Rational:
            size = self._power(expression.base, expression.exp * power)
            if power == 1:
                return size

            once = self.of(expression)
            return size._replace(
                products=max(size.products, _sum_products(once.products, power)),
                below=max(size.below, _sum_products(once.below, power)),
            )
        return _Size(1, 1 + sum(self.total(part)[1] for part in expression.args))

    def _product(self, factors: list[_Size]) -> _Size:
        return _Size(
            products=math.prod(factor.products for factor in factors),
            names=sum(factor.names for factor in factors),
            below=math.prod(factor.below for factor in factors),
            names_below=sum(factor.names_below for factor in factors),
        )

    def _sum(self, expression: Expr, power: int) -> _Size:
        addends = expression.args
        sizes = [self.of(addend) for addend in addends]
        products = sum(size.products for size in sizes)
        if power == 1:
            return _Size(products, *map(max, list(zip(*sizes, strict=True))[1:]))


        full = [self.of(addend, power) for addend in addends]
        quotients = [a for a, size in zip(addends, full, strict=True) if size.below > 1]
        share = -(-power // max(len(quotients), 1))

        roots = math.prod(
            -(-raised.products // _sum_products(size.products, power))
            for size, raised in zip(sizes, full, strict=True)
        )
        return _Size(
            products=_sum_products(products, power) * roots,
            names=sum(sorted((s.names for s in full), reverse=True)[:power])
            + power * (products - 1).bit_length() // _BITS_OF_A_NAME,
            below=math.prod(self.of(a, share).below for a in quotients[:power]),
            names_below=sum(
                sorted((s.names_below for s in full), reverse=True)[:power]
            ),
        )

    def _power(self, base: Expr, exponent: Expr) -> _Size:
        whole, root = divmod(abs(exponent), 1)
        size = self.of(base, int(whole)) if whole else _Size(1)
        if root:
            size = size._replace(names=size.names + self.total(base)[1])
        if exponent < 0:
            return _Size(1, below=size.products, names_below=size.each)
        return size


def expansion_size(expression: Expr) -> tuple[int, int]:
    return _Sizes().total(expression)


def bounded_expand(expression: Expr) -> Expr:
    if expansion_size(expression)[1] > MAX_NAMES:
        raise ExpansionTooLongError(
            f"a term has more than {MAX_NAMES} names once it is written out"
        )
    return cast(Expr, sympy.expand(expression))


def bounded_derivative(derivative: Expr) -> Expr:
    nodes = islice(sympy.preorder_traversal(derivative), MAX_NAMES + 1)
    if sum(1 for _node in nodes) > MAX_NAMES:
        raise ExpansionTooLongError(
            f"a derivative in a term has more than {MAX_NAMES} operations"
        )
    return derivative


def bounded_power(base: Expr, exponent: Expr | int) -> Expr:
    number = base.as_coeff_Mul()[0]
    if number.is_Rational and _bits(number) * exponent > _MAX_BITS:
        raise ExpansionTooLongError(
            f"a number in a term has more than {_MAX_BITS} binary digits"
        )
    return cast(Expr, base**exponent)
