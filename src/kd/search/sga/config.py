"""SGAConfig and operator pool constants for the SGA search algorithm."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, get_args







from kd.models._training_precision import TrainingDtype, validate_training_dtype
from kd.models.field_model import FieldModel

DedupMode = Literal["none", "pre_prune", "post_prune", "dual"]
"""Allowed values for ``SGAConfig.dedup_mode``."""




DEDUP_MODES: tuple[str, ...] = get_args(DedupMode)

OperatorPool = tuple[tuple[str, int], ...]
"""Convenience alias for name/arity operator pools."""






OPS: OperatorPool = (
    ("+", 2),
    ("-", 2),
    ("*", 2),
    ("/", 2),
    ("^2", 1),
    ("^3", 1),
    ("d", 2),
    ("d^2", 2),
)
"""All operators: arithmetic, powers, and derivative operators."""

ROOT: OperatorPool = (
    ("*", 2),
    ("/", 2),
    ("^2", 1),
    ("^3", 1),
    ("d", 2),
    ("d^2", 2),
)
"""Root-eligible operators: NO +/- (addition semantics handled by PDE terms)."""

OP1: OperatorPool = (
    ("^2", 1),
    ("^3", 1),
)
"""Unary operators for mutation."""

OP2: OperatorPool = (
    ("+", 2),
    ("-", 2),
    ("*", 2),
    ("/", 2),
    ("d", 2),
    ("d^2", 2),
)
"""Binary operators for mutation."""



TABULAR_OPS: OperatorPool = tuple(item for item in OPS if item[0] not in ("d", "d^2"))
TABULAR_ROOT: OperatorPool = tuple(item for item in ROOT if item[0] not in ("d", "d^2"))
TABULAR_OP1: OperatorPool = OP1
TABULAR_OP2: OperatorPool = tuple(item for item in OP2 if item[0] not in ("d", "d^2"))

TABULAR_FUNCTIONS: tuple[str, ...] = ("sin", "cos", "exp", "log", "sqrt")
"""Unary functions ``SGAConfig.functions`` may name (tabular mode only)."""


def build_den(axes: list[str], lhs_axis: str) -> tuple[tuple[str, int], ...]:
    """Build the allowed derivative denominator pool from dataset axes."""
    den = tuple((axis, 0) for axis in axes if axis != lhs_axis)
    if not den:
        raise ValueError("No RHS derivative axes available after filtering lhs_axis.")
    return den


@dataclass
class SGAConfig:
    """Configuration for the SGA search algorithm.

    This config covers GA parameters and tree structure constraints.
    It does NOT contain ``generations`` or ``sga_run`` -- the Runner
    is the sole loop owner; ``restart_interval`` only decides when, inside
    that loop, the population is re-drawn.
    """


    num: int = 40
    """Population size (number of PDE candidates). ``kd.Model`` uses 20 on tabular
    data when the caller passes neither ``population`` nor ``config``."""

    p_var: float = 0.5
    """Probability that a node is a variable (vs. operator)."""

    p_mute: float = 0.3
    """Mutation probability per node."""

    p_cro: float = 0.5
    """Crossover probability between PDEs."""

    p_rep: float = 1.0
    """Replace probability (chance of replacing a term)."""

    seed: int = 0
    """Random seed for reproducibility."""


    depth: int = 4
    """Maximum tree depth for each term."""

    width: int = 5
    """Maximum number of terms per PDE."""


    aic_ratio: float = 1.0
    """AIC penalty ratio."""

    lam: float = 0.0
    """Ridge lambda (0 = OLS)."""

    d_tol: float = 1.0
    """Tolerance step size for STRidge sweep."""

    maxit: int = 10
    """Max steps of the inner per-candidate STRidge tolerance sweep
    (``train_sweep`` in ``sga/train.py``).

    NOT a search-budget knob (F21): it bounds how many ``d_tol`` steps the
    adaptive sweep tries while fitting ONE candidate PDE's coefficients, and
    is unrelated to the generation/population search length. That budget is
    the facade's ``generations=`` (mapped to the runner's
    ``max_iterations``, which ``SGAConfig`` never carries): raising
    ``maxit`` does not lengthen the search or widen the population. See
    ``str_iters`` for the STRidge solver's own iteration cap at each
    tolerance level this sweep visits.
    """

    str_iters: int = 10
    """STRidge internal iterations per tolerance level."""

    normalize: int = 2
    """Column norm order for STRidge normalization."""


    dedup_mode: DedupMode = "pre_prune"
    """Deduplication strategy for genetic offspring.

    Controls how ``_pde_lib`` keys are computed in
    ``SGAPlugin._apply_genetic_ops``:

    - ``"none"``: no dedup (accept duplicate offspring; ``_pde_lib`` stays
      empty, counters stay 0).
    - ``"pre_prune"``: dedup using ``pde_to_kd_expr`` of the **raw** offspring
      genotype (current default; matches the predecessor / paper SGA-PDE behavior).
    - ``"post_prune"``: dedup using ``pde_to_kd_expr`` of the **pruned** PDE
      after ``evaluate_candidate``. Closes the pre-prune-key/post-prune-storage
      gap.
    - ``"dual"``: pre-prune cheap filter + post-prune strict check. Most
      expensive, strictest dedup.

    Default ``"pre_prune"`` is conservative; the optimal mode is decided by
    a dedicated dedup-mode ablation experiment.
    """


    use_autograd: bool = False
    """Derivative source for the Layer 2 terminals (u_x, u_t): with autograd, SGA
    trains (or reuses) a FieldModel surrogate and reads them through
    AutogradProvider; otherwise they come from finite differences. The facade
    spells the two settings ``derivatives="autograd"`` and
    ``derivatives="finite_diff"``. Layer 1 (raw u leaf) and Layer 3 (tree
    d / d^2 operators) are unchanged.

    Note: enabling this triggers FieldModel training in ``prepare()`` unless a
    pre-trained ``field_model`` is provided, which can take seconds to minutes.
    Does NOT replace ``components.context.derivative_provider`` — the surrogate
    is used only inside SGA's Layer 2 lookups."""

    field_model: FieldModel | None = None
    """Optional pre-trained FieldModel surrogate (skips auto-training when
    ``use_autograd=True``). Must have matching ``coord_names`` /
    ``field_names``. Ignored when ``use_autograd=False``.

    The plugin aligns this model **in place** (``nn.Module.to``) to the
    dataset's device and dtype when they differ — e.g. a CPU float32 model
    passed with cuda float64 data ends up on cuda:0 in float64 after
    ``fit()``. Pass a dedicated copy if the original placement matters."""

    autograd_train_epochs: int = 1000
    """Maximum training epochs for the auto-trained FieldModel. Only used when
    ``use_autograd=True`` and ``field_model is None``."""

    autograd_train_lr: float = 1e-3
    """Learning rate for the auto-trained FieldModel. Only used when
    ``use_autograd=True`` and ``field_model is None``."""

    autograd_train_patience: int | None = None
    """Early-stopping patience for the auto-trained FieldModel (epochs without
    validation improvement). ``None`` (default) disables early stopping, so the
    surrogate trains the full ``autograd_train_epochs`` budget — the v1 / paper
    reference semantics (``sgapde/metann.py`` fixed-step training, no early stop).
    Requires ``autograd_train_val_ratio > 0`` (there is no validation signal to
    monitor otherwise). Only used when ``use_autograd=True`` and
    ``field_model is None``; ignored in finite-diff mode (same handling as
    ``autograd_train_epochs``)."""

    autograd_train_val_ratio: float = 0.0
    """Fraction of data held out for validation while auto-training the
    FieldModel. ``0.0`` (default) trains on ALL data — the v1 / paper reference
    semantics (full-data training, no val split). Set ``> 0`` only when using
    ``autograd_train_patience`` for early stopping. Only used when
    ``use_autograd=True`` and ``field_model is None``; ignored in finite-diff
    mode (same handling as ``autograd_train_epochs``)."""

    training_dtype: TrainingDtype | None = field(
        default=None, metadata={"legacy": None}
    )
    """Floating precision the auto-trained FieldModel is trained in: ``None``
    (default) trains in the dataset's dtype; ``"float32"`` or ``"float64"`` names
    one. The trained surrogate is cast back to the dataset's dtype, so SGA's
    autograd terminals are computed in that dtype whatever the training
    precision. Only used when ``use_autograd=True`` and ``field_model is None``.
    The finite-difference and tabular modes train no surrogate and refuse any
    value other than ``None``."""

    restart_interval: int | None = None
    """Number of committed generations between population re-draws.

    ``None`` keeps the population throughout the search. Restart j
    (j = 1, 2, ...) re-seeds with ``seed + 1000 * j``, empties the dedup
    history and re-draws the population. The reported answer is the best
    population head across segments; ties keep the earlier segment.
    Restart happens at the start of the next generation, so
    ``restart_interval >= generations`` behaves like ``None``. Initial
    population draws are not counted as evaluations.

    With ``use_autograd=True``, the surrogate is trained once (or supplied)
    and shared by every segment, so segments are not equivalent to
    independent fits at those seeds. With finite differences they are.
    """


    functions: tuple[str, ...] = ()
    """Unary functions added to the tabular grammar, in the order given.

    Distinct names from ``TABULAR_FUNCTIONS``. They use ordinary (unprotected)
    semantics; a column that is not finite on the table is dropped. Only the
    tabular mode accepts a non-empty value."""

    constants: tuple[float, ...] = ()
    """Constant leaves added to the tabular grammar, in the order given.

    Finite, distinct and different from 0 and 1 (``one`` is already a leaf).
    A constant is an exact structural choice, not a fitted parameter: AIC
    counts only the selected columns. Only the tabular mode accepts a
    non-empty value."""

    target_lhs_order: int = field(default=1, metadata={"legacy": 1})
    """Time-derivative target order, matching dataset.lhs_order.

    Finite differences and autograd accept 1 or 2.
    Tabular mode refuses a nondefault value.
    """

    def __post_init__(self) -> None:
        """Validate restart intervals, the tabular vocabulary and autograd fields.

        Restart intervals must be positive. Functions must be distinct
        registered tabular functions. Constants become plain Python floats, so
        their leaf names and checkpoint record do not depend on the caller's
        numeric type, and must be finite, distinct and neither 0 nor 1.
        ``training_dtype`` must be ``None``, ``"float32"`` or ``"float64"``.
        Autograd validation rejects patience without a validation signal,
        which the trainer only warns about: a misconfigured budget must not
        reach training. These checks also run when ``use_autograd=False``,
        even though finite differences ignore the training fields, so
        switching to autograd keeps the constraints intact.
        """
        if type(self.target_lhs_order) is not int or self.target_lhs_order not in (
            1,
            2,
        ):
            raise ValueError("target_lhs_order must be the integer 1 or 2")
        if self.restart_interval is not None and self.restart_interval < 1:
            raise ValueError("restart_interval must be None or >= 1")
        validate_training_dtype(self.training_dtype)
        unknown = [name for name in self.functions if name not in TABULAR_FUNCTIONS]
        if unknown or len(set(self.functions)) != len(self.functions):
            raise ValueError(
                f"functions must be distinct names from {TABULAR_FUNCTIONS}, "
                f"got {self.functions}"
            )
        self.constants = tuple(float(value) for value in self.constants)
        if (
            not all(math.isfinite(value) for value in self.constants)
            or len(set(self.constants)) != len(self.constants)
            or 0.0 in self.constants
            or 1.0 in self.constants
        ):
            raise ValueError(
                "constants must be finite, distinct and different from 0 and 1, "
                f"got {self.constants}"
            )
        if (
            self.autograd_train_patience is not None
            and self.autograd_train_val_ratio == 0.0
        ):
            raise ValueError(
                "autograd_train_patience requires autograd_train_val_ratio > 0 "
                "(early stopping needs a validation signal); got patience="
                f"{self.autograd_train_patience}, val_ratio="
                f"{self.autograd_train_val_ratio}."
            )
        if (
            self.autograd_train_patience is not None
            and self.autograd_train_patience < 1
        ):
            raise ValueError(
                "autograd_train_patience must be None or >= 1, got "
                f"{self.autograd_train_patience}."
            )



        if math.isnan(self.autograd_train_val_ratio) or not (
            0.0 <= self.autograd_train_val_ratio < 1.0
        ):
            raise ValueError(
                "autograd_train_val_ratio must be in [0, 1), got "
                f"{self.autograd_train_val_ratio}."
            )
