"""Configuration for the PySR plugin.

``PySRConfig`` mirrors the project ``DiscoverConfig`` / ``DLGAConfig`` idiom:
a frozen, fully typed dataclass whose sequence fields are tuples (so an
instance stays hashable / immutable) and whose scalar knobs are JSON-safe
(``asdict`` round-trips through ``json.dumps`` when ``extra_pysr_kwargs`` is
``None``). ``__post_init__`` rejects illegal values with ``ValueError``; the
only field it rewrites is ``terms``, whose product-notation entries it lowers
to funcall IR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kd.core.equation._sketch_terms import lower_term




_DEFAULT_TERMS: tuple[str, ...] = ("u", "u_x", "u_xx", "u_xxx", "mul(u, u_x)")




_DEFAULT_BINARY_OPERATORS: tuple[str, ...] = ("+", "-", "*", "/")
_DEFAULT_UNARY_OPERATORS: tuple[str, ...] = ()











_TYPED_PYSR_FIELDS: tuple[str, ...] = (
    "niterations",
    "population_size",
    "populations",
    "maxsize",
    "binary_operators",
    "unary_operators",
    "random_state",
    "warm_start",
)









_KD_ONLY_OPERATORS: dict[str, str] = {
    "add": "'+' or 'plus'",
    "mul": "'*' or 'mult'",
    "n2": "'square'",
    "n3": "'cube'",
    "recip": "'inv'",
}


def _refuse_kd_operator_names(field: str, operators: tuple[str, ...]) -> None:
    """Raise ``ValueError`` when ``operators`` holds a kd-only funcall name."""
    refused = [
        f"{name!r} (use {_KD_ONLY_OPERATORS[name]})"
        for name in operators
        if name in _KD_ONLY_OPERATORS
    ]
    if refused:
        raise ValueError(
            f"{field} names kd term functions that PySR does not define: "
            f"{', '.join(refused)}. PySR operators are symbols or Julia "
            "function names; kd funcall names such as add and mul are for "
            "terms"
        )


@dataclass(frozen=True)
class PySRConfig:
    """Frozen configuration for a PySR symbolic-regression run.

    Fields:
    - ``terms``: the Theta library -- the candidate term columns (kd funcall
      IR) PySR regresses over. Must be non-empty.
    - ``seed``: random seed forwarded to PySR's ``random_state``. Weak
      reproducibility only: PySR upstream warns that ``random_state``
      without ``deterministic=True`` and serial execution does not pin
      run-to-run results (observed in smoke), so under kd defaults the
      seed makes runs statistically similar, not bit-identical -- and the
      run manifest's ``seed`` inherits this weaker meaning for PySR runs.
      For full determinism pass ``extra_pysr_kwargs={"deterministic":
      True, "parallelism": "serial"}``, at a significant speed cost.
    - ``niterations``: number of PySR *internal* GP iterations (algebraic
      generations inside PySR); the facade ``generations`` parameter maps
      here. It controls only PySR's own evolutionary loop, never the kd runner
      loop. On a resume it is the number of FURTHER iterations the new segment
      runs from the archived populations (an increment, not a total).
    - ``population_size`` / ``populations`` / ``maxsize``: PySR GP knobs
      (per-population members, number of populations, max expression size).
    - ``binary_operators`` / ``unary_operators``: operator sets exposed to
      PySR. PDE defaults omit unary operators to avoid fitted constants
      nested inside structural terms; tabular defaults retain sin/cos/exp/log.
      Explicit operator sets are preserved. Adding ``"^"`` or a
      custom operator may cause the downstream ``from_sympy`` conversion to
      fail hard. The names are PySR's (symbols, Julia function names, or a
      Julia definition); kd's funcall names ``add``, ``mul``, ``n2``, ``n3``
      and ``recip`` are refused with the PySR spelling to use.
    - ``extra_pysr_kwargs``: a pass-through seam splatted into the underlying
      ``PySRRegressor`` constructor. The caller owns the JSON-safe (and
      PySR-valid) responsibility for whatever it puts here; defaults to
      ``None`` (never a shared mutable ``{}``). A ``timeout_in_seconds`` here
      is the upper bound of every fit's time limit, re-applied to each
      segment: a wall-clock deadline announced to the plugin can shorten a
      fit below it, never lengthen it.
    """

    terms: tuple[str, ...] = _DEFAULT_TERMS
    """Ordered catalog of candidate columns for PDE regression. On a grid whose
    spatial axes are ``x`` and ``y``, ``kd.Model`` builds the default over both
    axes, ``u, u_x, u_xx, u_xxx, mul(u, u_x), u_y, u_yy, u_yyy, mul(u, u_y)``.
    """
    seed: int = 0
    niterations: int = 40
    population_size: int = 33
    populations: int = 15
    maxsize: int = 20
    binary_operators: tuple[str, ...] = _DEFAULT_BINARY_OPERATORS
    """Binary operators allowed in the PySR expression grammar."""
    unary_operators: tuple[str, ...] = _DEFAULT_UNARY_OPERATORS
    """Unary operators allowed in the PySR expression grammar."""
    extra_pysr_kwargs: dict[str, Any] | None = None
    """Additional PySR backend options; typed configuration keys are refused."""
    target_lhs_order: int = field(default=1, metadata={"legacy": 1})
    """Order of the PDE left-hand derivative: 1 for u_t, 2 for u_tt.

    Must match the dataset's left-hand order. The target is fixed throughout
    the search. Tabular data uses its target column and refuses a nondefault
    value of this PDE-only setting.
    """

    def __post_init__(self) -> None:
        """Validate the configuration, raising ``ValueError`` on illegal input.

        Guards reject only genuinely illegal values; legitimate small ones
        (e.g. a single term, size knobs == 1) are accepted. The only field
        rewritten is ``terms``: an entry in product notation is stored as its
        funcall IR.
        """
        if type(self.target_lhs_order) is not int or self.target_lhs_order not in (
            1,
            2,
        ):
            raise ValueError("target_lhs_order must be the integer 1 or 2")
        if not self.terms:
            raise ValueError("terms must be a non-empty tuple of candidate terms")


        object.__setattr__(self, "terms", tuple(map(lower_term, self.terms)))
        if self.niterations <= 0:
            raise ValueError(f"niterations must be > 0, got {self.niterations}")
        if self.maxsize <= 0:
            raise ValueError(f"maxsize must be > 0, got {self.maxsize}")
        if self.population_size <= 0:
            raise ValueError(f"population_size must be > 0, got {self.population_size}")
        _refuse_kd_operator_names("binary_operators", self.binary_operators)
        _refuse_kd_operator_names("unary_operators", self.unary_operators)
        if self.extra_pysr_kwargs:
            collisions = sorted(set(self.extra_pysr_kwargs) & set(_TYPED_PYSR_FIELDS))
            if collisions:
                raise ValueError(
                    "extra_pysr_kwargs must not override typed fields "
                    f"{collisions}; set the typed field instead "
                    "(niterations is facade-owned: use Model(generations=...), "
                    "and random_state is Model(seed=...); warm_start is decided "
                    "by the resume state and cannot be set here)"
                )
