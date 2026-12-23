
from __future__ import annotations

import math
from typing import Any

import sympy
from sympy.printing.pretty.pretty_symbology import (
    pretty_symbol,
)
from sympy.printing.pretty.stringpict import (
    prettyForm,
)

_DISPLAY_CLASS_CACHE: dict[str, Any] = {}


def _pow_wrapped(body: str, exp: str | None) -> str:
    return body if exp is None else rf"\left({body} \right)^{{{exp}}}"


def diff_display_class(name: str, axis: str, order: int) -> Any:
    cached = _DISPLAY_CLASS_CACHE.get(name)
    if cached is not None:
        return cached
    suffix = axis * order
    cls = sympy.Function(name)

    def _latex(self: Any, printer: Any, exp: str | None = None) -> str:
        inner = printer._print(self.args[0])
        return _pow_wrapped(rf"\left({inner} \right)_{{{suffix}}}", exp)

    def _sympystr(self: Any, printer: Any) -> str:

        return f"({printer._print(self.args[0])})_{suffix}"

    def _pretty(self: Any, printer: Any) -> Any:


        pform = prettyForm(*printer._print(self.args[0]).parens())
        pform = prettyForm(*pform.right(pretty_symbol(f"Z_{suffix}")[1:]))

        pform.binding = prettyForm.POW
        return pform

    cls._latex = _latex
    cls._sympystr = _sympystr
    cls._pretty = _pretty
    _DISPLAY_CLASS_CACHE[name] = cls
    return cls


def lap_display_class() -> Any:
    cls = sympy.Function("lap")

    def _latex(self: Any, printer: Any, exp: str | None = None) -> str:
        inner = printer._print(self.args[0])
        return _pow_wrapped(rf"\nabla^{{2}}\left({inner} \right)", exp)

    def _sympystr(self: Any, printer: Any) -> str:

        return f"∇²({printer._print(self.args[0])})"

    def _pretty(self: Any, printer: Any) -> Any:
        pform = prettyForm(*printer._print(self.args[0]).parens())
        pform = prettyForm(*pform.left("∇²"))
        pform.binding = prettyForm.POW
        return pform

    cls._latex = _latex
    cls._sympystr = _sympystr
    cls._pretty = _pretty
    return cls


class _ScalarDisplay(sympy.Function):

    nargs = 1
    is_number = False

    @classmethod
    def _should_evalf(cls, arg: Any) -> int:
        return -1

    def _eval_evalf(self, prec: int) -> Any | None:
        value = self.args[0].evalf()
        return scalar_value(type(self).__name__, value) if value.is_Number else None

    def __reduce_ex__(self, protocol: Any) -> Any:
        return _spelled_scalar, (type(self).__name__, self.args[0])


def _spelled_scalar(name: str, value: Any) -> Any:
    return SCALAR_DISPLAY_CLASSES[name](value)


def _exp_latex(self: Any, printer: Any, exp: str | None = None) -> str:
    return str(printer._print_ExpBase(self, exp))


def _exp_pretty(self: Any, printer: Any) -> Any:
    return printer._print_ExpBase(self)


def _exp_power(self: Any, power: Any) -> Any:
    return scalar_display("exp", power * self.args[0]) if power.is_Integer else None


def _sqrt_latex(self: Any, printer: Any, exp: str | None = None) -> str:
    return _pow_wrapped(rf"\sqrt{{{printer._print(self.args[0])}}}", exp)


def _sqrt_pretty(self: Any, printer: Any) -> Any:
    return printer._print_nth_root(self.args[0], 2)




SCALAR_DISPLAY_CLASSES: dict[str, Any] = {
    name: type(name, (_ScalarDisplay,), members)
    for name, members in {
        "sin": {},
        "cos": {},
        "log": {},
        "exp": {
            "_latex": _exp_latex,
            "_pretty": _exp_pretty,
            "_eval_power": _exp_power,
        },
        "sqrt": {"_latex": _sqrt_latex, "_pretty": _sqrt_pretty},
    }.items()
}

_EXACT_VALUES = {
    ("sin", 0): 0,
    ("cos", 0): 1,
    ("exp", 0): 1,
    ("log", 1): 0,
}


_EXP_CLAMP = 50.0
_FLOAT_RANGE = (1e-300, 1e300)


def scalar_value(name: str, value: Any) -> Any | None:
    if not value.is_finite:
        return None
    if value.is_Integer and (name, value) in _EXACT_VALUES:
        return sympy.Integer(_EXACT_VALUES[name, value])
    if name == "sqrt" and value.is_Rational and value >= 0:
        root = sympy.Rational(math.isqrt(value.p), math.isqrt(value.q))
        if root**2 == value:
            return root
    low, high = _FLOAT_RANGE
    in_range = {
        "exp": abs(value) <= _EXP_CLAMP,
        "log": value > low,
        "sqrt": value >= 0,
    }.get(name, True)
    if not in_range or abs(value) > high:
        return None
    return sympy.Float(getattr(math, name)(float(value)))


def scalar_display(name: str, value: Any) -> Any:
    value = sympy.sympify(value)
    if value.is_Number:
        number = scalar_value(name, value)
        spelled = number is None or (value.is_Rational and number.is_Float)
        return SCALAR_DISPLAY_CLASSES[name](value) if spelled else number
    if name in ("sin", "cos") and value.could_extract_minus_sign():
        mirrored = SCALAR_DISPLAY_CLASSES[name](-value)
        return mirrored if name == "cos" else -mirrored
    if name == "sqrt" and not (value.is_Mul or value.is_Pow):


        return sympy.sqrt(value)
    return SCALAR_DISPLAY_CLASSES[name](value)


__all__ = [
    "SCALAR_DISPLAY_CLASSES",
    "diff_display_class",
    "lap_display_class",
    "scalar_display",
    "scalar_value",
]
