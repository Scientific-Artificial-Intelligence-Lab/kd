"""Canonical configuration for the DISCOVER search algorithm.

This module provides the shared ``DiscoverConfig`` used by both the
standalone entry point and the kd plugin adapter. It includes the
``n_iterations`` field: the standalone outer-loop length, and in the PINN mode
the generation the first PINN phase follows.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from kd.search.discover.tokens.library import LibraryConfig










DIAGNOSTIC_ENV_VAR = "DISCOVER_ENABLE_DIAGNOSTICS"
DIAGNOSTIC_ENV_ENABLED_VALUE = "1"








DIAGNOSTIC_GATE_RATIONALE = (
    "diagnostic-only prior leaks ground-truth structural "
    "assumptions; dev/audit use only"
)


def _require_diagnostics_enabled() -> None:
    """Gate diagnostic-only features behind an explicit env opt-in.

    Raises ``RuntimeError`` with an actionable message when
    ``DISCOVER_ENABLE_DIAGNOSTICS`` is not exactly ``"1"``. The message
    includes the env var name verbatim (greppable in stderr/logs), the
    activation hint (``=1``), and the diagnostic-intent rationale so
    users understand why the gate exists.
    """
    value = os.environ.get(DIAGNOSTIC_ENV_VAR)
    if value != DIAGNOSTIC_ENV_ENABLED_VALUE:
        raise RuntimeError(
            f"diagnostic_scaffold=True requires "
            f"{DIAGNOSTIC_ENV_VAR}={DIAGNOSTIC_ENV_ENABLED_VALUE} "
            f"({DIAGNOSTIC_GATE_RATIONALE}). Set {DIAGNOSTIC_ENV_VAR}="
            f"{DIAGNOSTIC_ENV_ENABLED_VALUE} to enable."
        )














DEFAULT_BATCH_SIZE = 500
DEFAULT_EPSILON = 0.02

DEFAULT_N_ITERATIONS = 2000
DEFAULT_SEED: int = 0
DEFAULT_MIN_LENGTH = 2
DEFAULT_MAX_LENGTH = 64
DEFAULT_NUM_UNITS = 32
DEFAULT_NUM_LAYERS = 1
DEFAULT_EMBEDDING_DIM = 4
DEFAULT_OBSERVE_PARENT = True
DEFAULT_OBSERVE_SIBLING = True
DEFAULT_OBSERVE_ACTION = False
DEFAULT_OBSERVE_DANGLING = False
DEFAULT_USE_EMBEDDING = False
DEFAULT_ATTENTION = True
DEFAULT_ATTN_LENGTH = 10
DEFAULT_INITIALIZER: Literal["xavier", "zeros"] = "zeros"
DEFAULT_BASELINE = "R_e"
DEFAULT_ENTROPY_WEIGHT = 0.03
DEFAULT_GAMMA = 0.5
DEFAULT_REWARD_ALPHA = 0.01
DEFAULT_LEARNING_RATE = 0.0025
DEFAULT_ENTROPY_GAMMA = 0.7
DEFAULT_MAX_DIFF_ORDER: int | None = 4
DEFAULT_USE_REPEAT_PRIOR = True
DEFAULT_REPEAT_TOKENS = ["add"]
DEFAULT_REPEAT_MAX = 5
DEFAULT_USE_TRIG_PRIOR = True
DEFAULT_USE_INVERSE_PRIOR = True
DEFAULT_USE_DIFF_DESCENDANT_PRIOR = True
DEFAULT_USE_DIFF_CHILD_PRIOR = True
DEFAULT_SOFT_LENGTH_LOC: float | None = 10.0
DEFAULT_SOFT_LENGTH_SCALE = 5.0
DEFAULT_STABILITY_SELECTION = 0
DEFAULT_PINN_N_CYCLES = 2
DEFAULT_STABILITY_QUEUE_CAPACITY = 10





DEFAULT_MAGNITUDE_FILTER: bool = False
DEFAULT_DROP_NEGLIGIBLE_TERMS: bool = True





DEFAULT_DIAGNOSTIC_SCAFFOLD: bool = False
DEFAULT_DIAGNOSTIC_SCAFFOLD_DIFFUSION_TOKENS: tuple[str, ...] = ()
DEFAULT_DIAGNOSTIC_SCAFFOLD_REACTION_TOKENS: tuple[str, ...] = ()
DEFAULT_DIAGNOSTIC_SCAFFOLD_ROOT_TOKENS: tuple[str, ...] = ("add", "sub")



DEFAULT_DIAGNOSTIC_SCAFFOLD_NEUTRAL_TOKENS: tuple[str, ...] = ()


DEFAULT_TOKEN_BIAS_TOKENS: tuple[str, ...] = ()
DEFAULT_TOKEN_BIAS_WEIGHT: float = 0.0

DEFAULT_OPERATORS = ["add", "mul", "div", "diff_x", "diff2_x", "diff3_x", "n2", "n3"]
DEFAULT_STATE_VARS = ["u"]
DEFAULT_COORD_VARS = ["x"]





DEFAULT_SPATIAL_AXES: tuple[str, ...] = ("x", "y")
_DEFAULT_BINARY_OPERATORS = ["add", "mul", "div"]
_DIFF_HEADS = ["diff", "diff2", "diff3"]
_DEFAULT_POWER_OPERATORS = ["n2", "n3"]


@dataclass(frozen=True, slots=True)
class PINNConfig:
    """PINN hyperparameters; a ``DiscoverConfig.pinn`` value selects the PINN mode.

    The network and budget defaults were chosen by measurement on 1-D grid data.
    The upstream reference configuration (``config_pde_pinn.json``) is larger:
    ``number_layer=8``, ``n_hidden=20``, ``pretrain_epoch=200_000``,
    ``pinn_epoch=1_000`` and ``n_collocation=50_000``, with the ``activation``
    and ``lr`` used here; pass these values to run it. The research settings also
    set ``coef_pde``, ``obs_ratio`` and ``local_sample``.

    Two paths read this config. ``kd.Model`` runs the PINN mode inside its own
    loop of ``generations`` search generations. The standalone
    ``PINNCycleRunner`` runs ``n_cycles`` cycles and receives ready-made
    observations and collocation points. A field that only one of the two
    reads says so.
    """

    number_layer: int = 4
    """Number of hidden layers of the network."""
    n_hidden: int = 50
    """Width of every hidden layer of the network."""
    activation: Literal["tanh", "sin", "relu"] = "tanh"
    """Activation function of the hidden layers."""
    pretrain_epoch: int = 10_000
    """Maximum number of full-batch Adam epochs of the pretraining on the observations,
    which runs once before the search. With a validation split
    (``pretrain_val_ratio``) it stops early after ``early_stop_patience`` epochs
    without improvement and keeps the weights of the best validation loss.
    """
    pinn_epoch: int = 500
    """Maximum number of full-batch Adam epochs of one PINN phase, which retrains the
    network on the best equation found so far. The time of a phase grows with this
    number times the number of residual points (collocation points plus local
    samples).
    """
    lr: float = 0.001
    """Adam learning rate of the pretraining and of every PINN phase."""






    coef_pde: float = 1.0
    """Weight of the physics residual in the PINN-phase loss ``data_loss + coef_pde *
    (physics_loss + local_loss)``. The default ``1.0`` couples the network to the
    best equation, the R-DISCOVER cotraining (Du et al. 2024, PoF). The exact value
    used by the original DISCOVER paper is not verified.

    ``0.0`` is the setting without physics-loss coupling between the network
    and the symbolic search (the original DISCOVER architecture, Du et al.
    2024, PRR 6, 013182, and kd1 MODE1). Caveats with ``0.0``:

    - The physics gradient is zeroed, but data-MSE backprop still updates
      ``FieldModel`` in every phase. A true ``fit -> freeze`` pipeline
      (``FieldModel`` frozen after pretraining) requires a deeper refactor.
    - The residual is then not computed at all: the short-circuit guard in
      ``_chunked_backward_residual_loss`` skips it.

    The ``ScaffoldPrior`` hot path is unrelated to this coefficient; it is
    controlled by ``diagnostic_scaffold`` in :class:`DiscoverConfig`.
    """
    n_cycles: int = DEFAULT_PINN_N_CYCLES
    """Number of search-plus-PINN cycles the standalone ``PINNCycleRunner`` runs before
    its final search; ``kd.Model`` does not read it and warns on a non-default value.
    There ``Model(generations=...)`` is the total search length, and
    ``generations = n_iterations + n_cycles * cycle length`` reproduces the
    standalone schedule.
    """
    n_collocation: int = 2_000
    """Number of collocation points sampled over the data's axis ranges, before
    ``collocation_cut_ratio`` trims the ends of every axis. The search evaluates
    its candidates on the points that remain, and every PINN phase computes the
    physics residual on them.
    """
    local_sample: bool = False
    """Whether a PINN phase also computes the residual on points sampled around the
    observations (``local_multiplier`` per observation, plus the observations
    themselves), which adds ``local_multiplier + 1`` residual points per
    observation. The research settings use it with 4 % of the grid points observed
    (``obs_ratio=0.04``).
    """
    local_multiplier: int = 20
    """Number of points sampled around each observation when ``local_sample`` is
    ``True``.
    """
    early_stop_patience: int = 500
    """Number of epochs without improvement after which a training loop stops early,
    once the warmup (``early_stop_warmup``) has passed.
    """

    early_stop_warmup: int | None = None
    """Number of warmup epochs before early stopping may fire. ``None`` auto-computes
    ``max(50, early_stop_patience * 10)`` capped by the loop length.

    Dormancy: at PINN-training defaults this saturates to ``pinn_epoch``
    (``500*10`` capped by ``500``) -> PINN early-stop is a no-op; set an
    explicit value ``< pinn_epoch`` to enable it. Pretrain early-stop works
    normally (``5000 < 10000``).
    """
    pretrain_val_ratio: float = 0.2
    """Share of the observations held out as the validation split of the pretraining,
    in ``[0, 1)``. With no validation rows the pretraining runs all
    ``pretrain_epoch`` epochs and keeps the final weights.
    """
    grad_clip_norm: float | None = 1.0
    """Maximum gradient norm of a PINN-phase step; ``None`` turns clipping off."""
    max_nan_recoveries: int = 3
    """Number of consecutive epochs with a non-finite loss or gradient a PINN phase
    recovers from by restoring its best weights; one more ends the phase.
    """
    cycle_n_iterations: int | None = None
    """Number of search generations between two PINN phases after the first phase;
    ``None`` reuses ``DiscoverConfig.n_iterations``. Both paths read it, and on
    both the first phase follows generation ``n_iterations``.
    """
    colloc_chunk_size: int | None = None
    """Number of residual points a PINN phase evaluates per chunk. ``None`` evaluates
    up to 65,536 points in one batch and switches to chunks of 16,384 above that.
    """
    obs_ratio: float = 0.25
    """Share of the grid points the network is trained on, in ``(0, 1]``; at least
    10 points are kept. Only ``kd.Model`` reads the field, to draw this
    subsample. ``PINNCycleRunner`` receives ready-made observations, and the
    research driver subsamples at its own constant and records that value here.
    """
    collocation_cut_ratio: float = 0.05
    """Share of the collocation points trimmed at each end of every axis, in
    ``[0, 0.5)``. Only ``kd.Model`` reads the field, when it samples the
    collocation points. ``PINNCycleRunner`` receives ready-made points, and the
    research driver trims by its own tier setting and records that value here.
    """

    def __post_init__(self) -> None:
        if not 0.0 < self.obs_ratio <= 1.0:
            raise ValueError(f"obs_ratio must be in (0.0, 1.0], got {self.obs_ratio}")
        if self.cycle_n_iterations is not None and self.cycle_n_iterations <= 0:
            raise ValueError(
                f"cycle_n_iterations must be positive or None, "
                f"got {self.cycle_n_iterations}"
            )
        if self.early_stop_warmup is not None and self.early_stop_warmup < 0:
            raise ValueError(
                f"early_stop_warmup must be >= 0 or None, got {self.early_stop_warmup}"
            )
        if not 0.0 <= self.pretrain_val_ratio < 1.0:
            raise ValueError(
                f"pretrain_val_ratio must be in [0.0, 1.0), "
                f"got {self.pretrain_val_ratio}"
            )
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError(
                f"grad_clip_norm must be positive or None, got {self.grad_clip_norm}"
            )
        if self.local_multiplier < 0:
            raise ValueError(
                f"local_multiplier must be >= 0, got {self.local_multiplier}"
            )
        if self.local_sample and self.local_multiplier == 0:
            raise ValueError(
                "local_sample=True requires local_multiplier > 0; "
                "set local_sample=False to disable local sampling"
            )
        if self.colloc_chunk_size is not None and self.colloc_chunk_size <= 0:
            raise ValueError(
                f"colloc_chunk_size must be positive or None, "
                f"got {self.colloc_chunk_size}"
            )


def default_library_config(
    spatial_axes: Sequence[str], fields: Iterable[str]
) -> LibraryConfig:
    """The default grid vocabulary over ``spatial_axes`` and ``fields``.

    Every field is a leaf, sorted by name, whatever the left-hand side is
    (the target is the dataset's lhs, not a token); the coordinate leaves are
    ``spatial_axes`` in the order given; the operators are ``add``, ``mul``,
    ``div``, then per axis ``a`` the group ``diff_a``, ``diff2_a``, ``diff3_a``,
    then ``n2`` and ``n3``. That is the vocabulary of the upstream reference
    configurations. It has no ``sub``: a fitted coefficient carries its own
    sign, so a difference of terms needs no token. It has no time leaf: an
    equation with an explicit ``t`` needs a library that names it.
    For ``["x"]`` and ``["u"]`` this is the dataclass default
    (``DEFAULT_OPERATORS``, ``DEFAULT_STATE_VARS``, ``DEFAULT_COORD_VARS``),
    list for list and in the same order, which is what fixes the controller's
    token indices. The two orders follow the dataset fingerprint, the resume
    identity of the data: it records the axis order and identifies the fields
    as a sorted set, so a checkpoint resumed on the same fields given in
    another dict order meets the same token indices. An axis outside
    ``DEFAULT_SPATIAL_AXES`` has no derivative operators in the token library
    and is refused.
    """
    unknown = [axis for axis in spatial_axes if axis not in DEFAULT_SPATIAL_AXES]
    if unknown:
        raise ValueError(
            f"the default vocabulary has no derivative operators for axes "
            f"{unknown}; it names {list(DEFAULT_SPATIAL_AXES)}"
        )
    return LibraryConfig(
        operators=[
            *_DEFAULT_BINARY_OPERATORS,
            *(f"{head}_{axis}" for axis in spatial_axes for head in _DIFF_HEADS),
            *_DEFAULT_POWER_OPERATORS,
        ],
        state_vars=sorted(fields),
        coord_vars=list(spatial_axes),
    )


def _default_library_config() -> LibraryConfig:
    """Return the default Burgers vocabulary."""
    return default_library_config(["x"], DEFAULT_STATE_VARS)


@dataclass(frozen=True, slots=True)
class DiscoverConfig:
    """Configuration for a DISCOVER (RL + optional PINN) search run.

    Default values are the settings the upstream reference configurations
    share across equations. ``burgers_preset()`` and ``chafee_preset()`` are
    the per-equation reference configurations; paper-comparison experiments
    MUST go through them. On tabular data, ``kd.Model`` fills a field that is not
    passed from the tabular mode's own defaults (``default_overrides`` in
    ``kd.instrument_schemas()``), so the defaults listed below are those of a grid.

    DISCOVER trains an LSTM controller with risk-seeking policy gradient to
    propose candidate equations, optionally backed by a PINN surrogate for
    derivatives. It has many knobs (controller, reward shaping, structural
    priors, PINN) — the handful you'll actually reach for:

    - ``library``: the token vocabulary to search over. Defines the search
      space — the single most impactful setting.
    - ``batch_size``: equations sampled per iteration. Larger = steadier
      policy-gradient signal, more compute per step.
    - ``learning_rate`` / ``entropy_weight``: controller step size and the
      exploration bonus (raise ``entropy_weight`` if it converges prematurely).
    - ``pinn``: set a ``PINNConfig`` to enable the PINN surrogate (MODE2); its
      ``pretrain_epoch`` is the main speed/accuracy knob there. Leave ``None``
      for MODE1 (finite-diff derivatives). MODE2 runs through ``kd.Model`` and
      on the standalone ``PINNCycleRunner`` path.

    FACADE GOTCHA: via ``kd.Model(algorithm="discover")`` the search length
    comes from ``Model(generations=...)``, NOT from ``n_iterations`` here.
    Under MODE1 that field only drives the standalone runner; under MODE2 it
    places the first PINN phase (see the note below).

    Remaining fields (controller architecture, reward shaping, structural
    priors, diagnostic scaffolds) have validated defaults and rarely change.
    """







    n_iterations: int = DEFAULT_N_ITERATIONS
    """With ``pinn`` set, the number of search generations before the first PINN phase,
    which must be smaller than ``Model(generations=...)`` for any PINN phase to run;
    without ``pinn``, ``kd.Model`` ignores this field and warns on a non-default value.
    When a call passes ``pinn`` and neither this field nor a ``config``, ``kd.Model``
    uses the PINN mode's own default instead of the one here. On the standalone paths,
    where ``Model(generations=...)`` does not exist, this field is the number of search
    iterations the entry point runs, one controller batch per iteration, and the length
    of a ``PINNCycleRunner`` cycle unless ``PINNConfig.cycle_n_iterations`` sets the
    later cycles.
    """
    seed: int = DEFAULT_SEED
    """Random seed of the search: ``torch.manual_seed`` is called with this value when
    the algorithm is constructed and again before the engine is built, so it governs
    both the controller's weight initialization and every token sampled from it. It is
    the only seeding entry and overrides a ``torch.manual_seed`` the caller made
    beforehand.
    """
    library: LibraryConfig = field(default_factory=_default_library_config)
    """Operator/terminal table the controller samples expression trees from. It
    carries three lists: ``operators`` (the function set, default ``["add",
    "mul", "div", "diff_x", "diff2_x", "diff3_x", "n2", "n3"]``), ``state_vars``
    (default ``["u"]``) and ``coord_vars`` (default ``["x"]``). On a grid with other
    spatial axes or more fields, ``kd.Model`` builds the default over them. An
    equation with ``sin``, ``cos``, ``exp`` or ``log``, or with an explicit ``t``,
    needs a library that names them (``t`` in ``coord_vars``). ``Library`` lays the
    tokens out in the order coord_vars, state_vars, operators, and that order fixes
    the token indices the controller's logits and the sampling priors address.
    """
    min_length: int = DEFAULT_MIN_LENGTH
    """Minimum length of a sampled expression, in tokens. The sampler is forbidden from
    ending an expression before this many tokens, and any candidate that still comes
    out shorter is rejected before evaluation.
    """
    max_length: int = DEFAULT_MAX_LENGTH
    """Maximum number of tokens in a sampled expression tree. The
    length prior forbids any operator that could not still finish the tree within
    this budget, so a sample never exceeds it; the same bound also caps the
    complexity of the frontier rows the plugin publishes.
    """
    batch_size: int = DEFAULT_BATCH_SIZE
    """Number of candidate expressions sampled per search iteration, and the batch the
    policy-gradient update is computed from; larger batches give a steadier signal at
    more compute per iteration. Through ``kd.Model`` a search evaluates ``generations``
    times ``batch_size`` expressions. A smaller batch needs a larger ``epsilon`` (see
    that field). On tabular data, ``kd.Model`` defaults to 500 with ``epsilon=0.05`` to
    retain multiple reward-bearing samples after invalid candidates are removed.
    """

    num_units: int = DEFAULT_NUM_UNITS
    """Number of hidden units in each LSTM layer of the controller. It also sets the
    width of the attention projections when ``attention`` is enabled.
    """
    num_layers: int = DEFAULT_NUM_LAYERS
    """Number of stacked LSTM layers in the controller. Layers beyond the first take the
    previous layer's hidden state as their input.
    """
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    """Width of the learned embedding used for each categorical observation channel. It
    has no effect unless ``use_embedding`` is True, which replaces the one-hot inputs
    with embeddings of this size.
    """
    observe_parent: bool = DEFAULT_OBSERVE_PARENT
    """When True, the parent token of the position about to be sampled is added to the
    controller input, as a one-hot vector or as an embedding when ``use_embedding``
    is set. At least one of the four observation channels must be enabled.
    """
    observe_sibling: bool = DEFAULT_OBSERVE_SIBLING
    """When True, the left sibling token of the position about to be sampled is added to
    the controller input, as a one-hot vector or as an embedding when
    ``use_embedding`` is set. At least one of the four observation channels must be
    enabled.
    """
    observe_action: bool = DEFAULT_OBSERVE_ACTION
    """When True, the token sampled at the previous step is added to the controller
    input, as a one-hot vector or as an embedding when ``use_embedding`` is set.
    """
    observe_dangling: bool = DEFAULT_OBSERVE_DANGLING
    """When True, the count of unfilled argument slots in the partial expression tree is
    appended to the controller input as a single numeric value. This channel is
    always a raw count, so ``use_embedding`` does not apply to it.
    """
    use_embedding: bool = DEFAULT_USE_EMBEDDING
    """When True, the categorical observation channels enter the controller as learned
    embeddings of width ``embedding_dim`` instead of one-hot vectors. The dangling-
    slot count is unaffected and stays a single numeric input.
    """
    attention: bool = DEFAULT_ATTENTION
    """When True, the controller applies additive (Bahdanau) attention over a sliding
    window of its own recent outputs before producing token logits. The window length
    is ``attn_length``.
    """
    attn_length: int = DEFAULT_ATTN_LENGTH
    """Length of the attention window, in past controller steps. It has no effect when
    ``attention`` is False.
    """
    initializer: Literal["xavier", "zeros"] = DEFAULT_INITIALIZER
    """Parameter initialization scheme, either ``"xavier"`` or ``"zeros"``. ``"xavier"``
    draws all parameters from a Xavier/uniform baseline; ``"zeros"`` also zeroes the
    LSTM cell parameters and the output bias, making the initial token distribution
    uniform.
    """

    epsilon: float = DEFAULT_EPSILON
    """Risk-seeking quantile: the policy-gradient update keeps the batch rewards at
    or above the ``1 - epsilon`` quantile (``RSPGStrategy``), so a smaller value is a
    greedier update off fewer samples. Ties at the quantile are all kept, so the
    retained share can exceed ``epsilon`` (an all-equal batch keeps everything). Must
    lie in ``(0, 1]``. With the ``R_e`` baseline the advantage is ``reward - quantile``,
    so ``batch_size * epsilon`` must exceed 1 or the quantile is the batch maximum and
    the reward term of the loss is identically zero. The default is sized for the
    default ``batch_size``, where the product is 10; it stays as it is when only
    ``batch_size`` is passed, so a batch small enough to bring the product to 1 or
    less needs an explicit ``epsilon``. On tabular data, ``kd.Model`` defaults to 0.05
    with a batch of 500 so multiple samples can have nonzero advantage after invalid
    candidates are removed.
    The ``batch_size * epsilon > 1`` rule applies to the remaining valid batch.
    """
    baseline: str = DEFAULT_BASELINE
    """Value subtracted from the rewards in the policy-gradient loss. ``"R_e"`` (the
    default) uses the risk-seeking reward quantile itself, ``"ewma_R"`` a moving
    average of the mean kept reward, and ``"combined"`` the quantile plus a moving
    average of the gap between the two.
    """
    entropy_weight: float = DEFAULT_ENTROPY_WEIGHT
    """Weight of the entropy bonus added to the policy-gradient loss, which rewards a
    less peaked sampling distribution. Must be non-negative; raise it when the
    controller commits to one expression family too early, set 0.0 to drop the bonus.
    """
    gamma: float = DEFAULT_GAMMA
    """Decay of the moving-average baseline: the running value keeps weight ``gamma``
    and the new batch contributes ``1 - gamma``. In the range 0 to 1, and only read
    when ``baseline`` is ``"ewma_R"`` or ``"combined"``.
    """
    reward_alpha: float = DEFAULT_REWARD_ALPHA
    """Weight of the complexity penalty in the reward ``(1 - reward_alpha * complexity)
    / (1 + sqrt(nmse))``. Larger values push the search toward shorter equations;
    since the reward is clipped at 0, a large value flattens long candidates to zero
    reward.
    """
    learning_rate: float = DEFAULT_LEARNING_RATE
    """Step size of the Adam optimizer that updates the controller network. A run
    resumed from a checkpoint adopts this value rather than the one saved with the
    checkpoint.
    """
    entropy_gamma: float = DEFAULT_ENTROPY_GAMMA
    """Per-position decay of the entropy bonus: the entropy at position ``t`` of a
    sampled sequence is weighted by ``entropy_gamma ** t``. 1.0 weights every position
    equally; values below 1 concentrate the exploration bonus on the first tokens.
    """
    max_diff_order: int | None = DEFAULT_MAX_DIFF_ORDER
    """Highest cumulative derivative order allowed in a sampled expression; candidates
    above it are rejected before evaluation. Orders accumulate along a chain, so
    ``diff2_x(diff_x(u))`` counts as 3, and ``None`` disables the check.
    """
    use_repeat_prior: bool = DEFAULT_USE_REPEAT_PRIOR
    """If True, stop a token from being sampled again once it has already appeared
    ``repeat_max`` times in the expression being built. The tokens subject to the
    limit are named in ``repeat_tokens``; with the defaults this caps ``add`` at five
    and so bounds the number of additive terms.
    """
    repeat_tokens: list[str] = field(
        default_factory=lambda: list(DEFAULT_REPEAT_TOKENS)
    )
    """Token names counted by the repeat limit, sharing one budget: their occurrences
    are pooled and compared against ``repeat_max``. Read only when
    ``use_repeat_prior`` is true, and every name must exist in the token library.
    """
    repeat_max: int = DEFAULT_REPEAT_MAX
    """Maximum combined number of times the ``repeat_tokens`` may appear in one
    expression; on reaching the count those tokens are removed from the sampling
    distribution for the rest of that expression. Read only when ``use_repeat_prior``
    is true.
    """
    use_trig_prior: bool = DEFAULT_USE_TRIG_PRIOR
    """If True, forbid trigonometric and derivative tokens anywhere inside the subtree
    of another trigonometric or derivative token. This rules out compositions such as
    ``sin(cos(u))`` and, because derivative tokens are included, nested derivatives
    such as ``diff_x(diff_x(u))``.
    """
    use_inverse_prior: bool = DEFAULT_USE_INVERSE_PRIOR
    """If True, forbid a unary token from being the direct child of its own inverse, so
    cancelling pairs such as ``exp(log(u))`` and ``sqrt(n2(u))`` are never sampled.
    Only pairs whose two tokens are both in the library are constrained.
    """
    use_diff_descendant_prior: bool = DEFAULT_USE_DIFF_DESCENDANT_PRIOR
    """If True, forbid ``add`` and ``sub`` anywhere inside the subtree of a derivative
    token, so no sampled candidate differentiates a sum.
    """
    use_diff_child_prior: bool = DEFAULT_USE_DIFF_CHILD_PRIOR
    """If True, restrict the child of a derivative token to a state variable or another
    derivative token; coordinate variables and every other operator are forbidden in
    that position. This keeps constant terms such as ``diff_x(x)`` out of the search.
    """
    soft_length_loc: float | None = DEFAULT_SOFT_LENGTH_LOC
    """Target expression length in tokens: past position ``soft_length_loc`` the
    sampling logits of operator tokens are reduced by ``(t - soft_length_loc)**2 / (2
    * soft_length_scale)``, so sampling tends to terminate near that length.
    ``None`` leaves the prior off.
    """
    soft_length_scale: float = DEFAULT_SOFT_LENGTH_SCALE
    """Width of the length penalty past ``soft_length_loc``, which is ``(t -
    soft_length_loc)**2 / (2 * soft_length_scale)``: larger values make the pull
    toward the target length gentler. Must be positive, and is read only when
    ``soft_length_loc`` is set.
    """
    stability_selection: int = DEFAULT_STABILITY_SELECTION
    """With ``pinn`` set, the number of distinct top-reward candidates from the final
    search cycle that enter bootstrap stability selection, which re-fits each candidate
    on resampled rows and keeps the one that wins the most resamples; without
    ``pinn``, no selection runs and ``kd.Model`` warns on a non-default value. ``0``
    (the default) skips the step and keeps the best-reward candidate.
    """
    stability_queue_capacity: int = DEFAULT_STABILITY_QUEUE_CAPACITY
    """With ``pinn`` set and ``stability_selection`` greater than 0, the maximum number
    of distinct candidates kept in the reward-ordered per-cycle pool that stability
    selection draws from; without ``pinn``, the pool is not read and ``kd.Model`` warns
    on a non-default value. It must be at least as large as ``stability_selection``.
    """





    magnitude_filter: bool = DEFAULT_MAGNITUDE_FILTER
    """When ``True``, a fit whose active coefficients include any magnitude below
    ``5e-5`` or above ``1e4`` is marked invalid, so it scores zero reward and is
    dropped from controller training. Defaults to ``False``, which accepts a fit at
    any coefficient magnitude.
    """
    drop_negligible_terms: bool = DEFAULT_DROP_NEGLIGIBLE_TERMS
    """When ``True`` (the default), the final equation leaves out the terms of the
    best expression that barely contribute to the fit, and the remaining coefficients
    are fitted again. A term goes when removing it raises NMSE by less than a fifth of
    its current value and by less than ``0.002``, measured away from the edges of the
    grid; the size of its coefficient does not matter. A term of the true equation
    that contributes this little is left out as well. The search itself is not
    affected, and the result keeps ``best_expression`` and lists a removed term with
    coefficient 0. ``False`` returns the best expression as fitted. The step applies
    to grid searches on finite differences without ``pinn`` and without a sketch.
    """

    diagnostic_scaffold: bool = DEFAULT_DIAGNOSTIC_SCAFFOLD
    """Attach the diagnostic scaffold prior, which restricts sampling in the first
    search cycle to a root token from ``diagnostic_scaffold_root_tokens`` whose two
    branches draw on disjoint token sets. Off by default; ``True`` also requires
    ``DISCOVER_ENABLE_DIAGNOSTICS=1`` in the environment, because the scaffold builds
    an assumed equation shape into the search.
    """






    diagnostic_scaffold_diffusion_tokens: tuple[str, ...] = (
        DEFAULT_DIAGNOSTIC_SCAFFOLD_DIFFUSION_TOKENS
    )
    """Token names the scaffold keeps to the left branch of the root: each one is
    excluded from sampling while the right branch is filled. Read only when
    ``diagnostic_scaffold`` is ``True``, and a name also listed as neutral is exempt.
    """
    diagnostic_scaffold_reaction_tokens: tuple[str, ...] = (
        DEFAULT_DIAGNOSTIC_SCAFFOLD_REACTION_TOKENS
    )
    """Token names the scaffold keeps to the right branch of the root: each one is
    excluded from sampling while the left branch is filled. Read only when
    ``diagnostic_scaffold`` is ``True``, and a name also listed as neutral is exempt.
    """
    diagnostic_scaffold_root_tokens: tuple[str, ...] = (
        DEFAULT_DIAGNOSTIC_SCAFFOLD_ROOT_TOKENS
    )
    """Token names the scaffold allows at the root of a sampled expression; at the first
    sampling step every other token is excluded, so the tree starts from one of
    these. Defaults to ``("add", "sub")`` and is read only when
    ``diagnostic_scaffold`` is ``True``; a set in which no name exists in the token
    library fails when the search is built.
    """
    diagnostic_scaffold_neutral_tokens: tuple[str, ...] = (
        DEFAULT_DIAGNOSTIC_SCAFFOLD_NEUTRAL_TOKENS
    )
    """Token names the scaffold never excludes, so they stay samplable in both branches
    even when they also appear in the diffusion or reaction list. Read only when
    ``diagnostic_scaffold`` is ``True``; a name shared with
    ``diagnostic_scaffold_root_tokens`` is rejected.
    """
    token_bias_tokens: tuple[str, ...] = DEFAULT_TOKEN_BIAS_TOKENS
    """Token names whose sampling probability is shifted by ``token_bias_weight``,
    identically at every step of every sampled expression. The bias applies only when
    this list is non-empty and ``token_bias_weight`` is not ``0.0``; a name absent
    from the token library is skipped.
    """
    token_bias_weight: float = DEFAULT_TOKEN_BIAS_WEIGHT
    """Amount added to the log-probability of every token in ``token_bias_tokens``, the
    same at each sampling step. Positive values make those tokens more likely and
    negative values less likely; ``0.0`` (the default) leaves the bias off.
    """

    pinn: PINNConfig | None = None
    """Settings for the optional PINN surrogate, which alternates symbolic search with
    training a network on the data and takes derivatives from that trained network.
    ``None`` (the default) searches on finite-difference derivatives. ``kd.Model``
    takes a ``PINNConfig`` or a JSON object of its fields; the network is retrained
    after generation ``n_iterations`` and then every
    ``PINNConfig.cycle_n_iterations`` generations.
    """

    target_lhs_order: int = field(default=1, metadata={"legacy": 1})
    """Time-derivative target order, matching dataset.lhs_order.

    MODE1 and PINN mode accept 1 or 2.
    Tabular mode refuses a nondefault value.
    """

    def __post_init__(self) -> None:
        if type(self.target_lhs_order) is not int or self.target_lhs_order not in (
            1,
            2,
        ):
            raise ValueError("target_lhs_order must be the integer 1 or 2")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if self.stability_selection < 0:
            raise ValueError(
                f"stability_selection must be >= 0, got {self.stability_selection}"
            )
        if self.stability_queue_capacity < 0:
            raise ValueError(
                "stability_queue_capacity must be >= 0, "
                f"got {self.stability_queue_capacity}"
            )
        if (
            self.stability_selection > 0
            and self.stability_queue_capacity < self.stability_selection
        ):
            raise ValueError(
                "stability_queue_capacity must be >= stability_selection, "
                f"got {self.stability_queue_capacity} < "
                f"{self.stability_selection}"
            )




        if self.diagnostic_scaffold:
            _require_diagnostics_enabled()



    @classmethod
    def burgers_preset(cls, **overrides: Any) -> DiscoverConfig:
        """Config matching DISCOVER reference for the Burgers equation.

        All hyperparameters are taken from the upstream DISCOVER
        reference configuration (``config_pde_Burgers.json`` layered on
        ``config_common.json``).

        Operator names use our unary-diff convention:
        ``diff`` -> ``diff_x``, ``diff2`` -> ``diff2_x``, etc.

        The library also offers the time coordinate ``t``, which the reference
        does not: on 1-D data its only coordinate token is ``x``.

        The preset leaves ``pinn`` at ``None``. A ``PINNConfig`` passed with it
        has the defaults of that class, not the network and training budget of
        the reference, which :class:`PINNConfig` lists.

        Pass ``**overrides`` to customize individual fields, e.g.
        ``DiscoverConfig.burgers_preset(batch_size=64, n_iterations=500)``.
        """
        defaults: dict[str, Any] = {

            "n_iterations": 100,
            "library": LibraryConfig(
                operators=[
                    "add",
                    "mul",
                    "div",
                    "diff_x",
                    "diff2_x",
                    "diff3_x",
                    "n2",
                    "n3",
                ],
                state_vars=["u"],
                coord_vars=["x", "t"],
            ),
            "batch_size": 500,
            "epsilon": 0.02,
            "learning_rate": 0.0025,
            "entropy_weight": 0.03,
            "entropy_gamma": 0.7,
            "num_units": 32,
            "attention": True,
            "attn_length": 10,
            "initializer": "zeros",



            "min_length": 2,
            "max_length": 64,
            "soft_length_loc": 10.0,
            "soft_length_scale": 5.0,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def chafee_preset(cls, **overrides: Any) -> DiscoverConfig:
        """Config matching DISCOVER reference for the Chafee-Infante equation.

        Identical to :meth:`burgers_preset` except ``max_length=256``
        (reference: ``config_pde_Chafee.json``), so its library offers ``t``
        too, which the reference does not.
        """
        chafee_overrides: dict[str, Any] = {"max_length": 256}
        chafee_overrides.update(overrides)
        return cls.burgers_preset(**chafee_overrides)


__all__ = [
    "DIAGNOSTIC_ENV_ENABLED_VALUE",
    "DIAGNOSTIC_ENV_VAR",
    "DIAGNOSTIC_GATE_RATIONALE",
    "DiscoverConfig",
    "PINNConfig",
    "default_library_config",
]




