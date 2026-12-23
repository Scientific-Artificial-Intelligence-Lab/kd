"""High-level PySR-style facade for kd.

Single-class entry point that wraps the standard wiring (executor +
evaluator + derivative provider + plugin + runner) into an sklearn-style
``Model`` with ``.fit(dataset)`` and post-fit ``best_expr_`` /
``best_score_`` / ``result_`` attributes.

Example:
    >>> import kd
    >>> m = kd.Model(algorithm="sga", generations=50, population=40)
    >>> m.fit(dataset)
    >>> print(m.result_.equation, m.best_score_)
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import json
import logging
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from kd._registry import extension_source
from kd.core.equation.rendering import format_equation
from kd.core.equation.serialize import from_dict as equation_from_dict
from kd.core.equation.sketch import Sketch
from kd.core.equation.sketch_input import SketchSpec
from kd.core.equation.types import LhsSpec
from kd.core.platform.requirements import resolve_derivative_requirements
from kd.core.platform.sketch_compile import SKETCH_CONFIG_KEY
from kd.core.verify import VerifyPolicy
from kd.data import savgol_smooth
from kd.data.denoising import (
    DENOISE_CONFIG_KEY,
    DENOISE_METHOD,
    Denoising,
    NoisyDataWarning,
    denoise,
)
from kd.data.derivatives import derivative_provider, derivative_providers
from kd.data.regression import TabularDataset
from kd.data.schema import (
    AxisInfo,
    DataTopology,
    FieldData,
    compute_dataset_fingerprint,
)
from kd.data.tabular_bridge import dataset_from_tabular
from kd.data.trajectory import TrajectorySet
from kd.search import tool_schema
from kd.search.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    RunnerCallback,
    WallClockBudgetCallback,
)
from kd.search.checkpoint_manifest import (
    KIND_FINAL,
    MANIFEST_FILENAME,
    CheckpointManifestError,
    load_checkpoint_manifest,
)
from kd.search.config_fields import (
    facade_mapped,
    normalize_config_kwargs,
)
from kd.search.descriptor import (
    InstrumentMode,
    derivative_provider_eligible,
    execution_mode,
)
from kd.search.discover import DiscoverConfig, DISCOVERPlugin
from kd.search.discover.config import (
    DEFAULT_N_ITERATIONS,
    DEFAULT_PINN_N_CYCLES,
    DEFAULT_STABILITY_QUEUE_CAPACITY,
    DEFAULT_STABILITY_SELECTION,
)
from kd.search.discover.tabular import TABULAR_OPERATORS
from kd.search.discover.tokens.library import LibraryConfig
from kd.search.dlga import DLGAConfig, DLGAPlugin, save_dlga_surrogate
from kd.search.eqgpt.config import EqGPTConfig
from kd.search.eqgpt.plugin import EqGPTPlugin
from kd.search.iteration_events import (
    PHASE_FIT_STARTED,
    PHASE_SEARCH_CRASHED,
    PHASE_SEARCH_ENDED,
    PHASE_SEARCH_STARTED,
    IterationEventSinkError,
    PhaseWriter,
)
from kd.search.llm4ed import Llm4edConfig, Llm4edPlugin
from kd.search.protocol import (
    DiscoveryTask,
    FacadeWiringContract,
    PlatformComponents,
    ScoreContract,
)
from kd.search.pysindy.assembly import polynomial_terms
from kd.search.pysindy.config import PySINDyConfig
from kd.search.pysindy.plugin import PySINDyPlugin
from kd.search.pysr.config import PySRConfig
from kd.search.pysr.plugin import PySRPlugin
from kd.search.registry import (
    DerivativeSelectionAlgorithm,
    algorithm_execution_identity,
    algorithm_names,
    bind_derivative_selection,
    plugin_class,
)
from kd.search.resume_policy import check_resume_config
from kd.search.run_dir import CHECKPOINTS_DIRNAME, run_id_of_run_dir
from kd.search.runner import ExperimentRunner
from kd.search.sga import SGAConfig
from kd.viz.equation_display import expression_display, text_display
from kd.viz.report import ReportResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from kd.core.evaluator import EvaluationResult
    from kd.core.expr.sympy_bridge import FormattedEquation
    from kd.core.platform.requirements import DerivativeReqs
    from kd.data.schema import PDEDataset
    from kd.llm import LLMProvider
    from kd.models.serialize import StoredSurrogate
    from kd.models.trainer import TrainingResult
    from kd.search.protocol import (
        SearchAlgorithm,
        StoredSurrogateTrainer,
        SurrogateTrainer,
    )
    from kd.search.records import RunRecord
    from kd.search.result import ExperimentResult

__all__ = [
    "Model",
    "format_record_equation",
    "instrument_schemas",
    "instrument_schema_digest",
]

logger = logging.getLogger(__name__)


_ConfigT = TypeVar("_ConfigT")


_EntryT = TypeVar("_EntryT", AxisInfo, FieldData)























_PROGRESS_PREFIX = "[kd]"
_FIT_REQUIRED_MSG = "Model has not been fit. Call .fit(dataset) first."






_UNSET: Any = object()






_DEFAULT_GENERATIONS = 50


_DEFAULT_GENERATIONS_BY_ALGORITHM: dict[str, int] = {"discover": 100}
_DEFAULT_SMALL_TERM_RTOL = 0.0
_DEFAULT_POPULATION = 40
_DEFAULT_DEPTH = 4
_DEFAULT_WIDTH = 5
_DEFAULT_AIC_RATIO = 1.0
_DEFAULT_DERIVATIVES = "finite_diff"
_DEFAULT_SEED = 0
_DEFAULT_CHECKPOINT_EVERY = 10








_GENERATIONS_INTO_CONFIG = frozenset({"pysr"})










_FACADE_PARAM_DEFAULTS: dict[str, Any] = {
    "generations": _DEFAULT_GENERATIONS,
    "denoise": True,
    "savgol_window": 0,
    "small_term_rtol": _DEFAULT_SMALL_TERM_RTOL,
    "population": _DEFAULT_POPULATION,
    "depth": _DEFAULT_DEPTH,
    "width": _DEFAULT_WIDTH,
    "aic_ratio": _DEFAULT_AIC_RATIO,
    "derivatives": _DEFAULT_DERIVATIVES,
    "seed": _DEFAULT_SEED,
}

_FACADE_PARAM_LEGACY: dict[tuple[str, str], Any] = {
    ("discover", "derivatives"): "finite_diff",
    ("eqgpt", "derivatives"): "finite_diff",
    ("pysindy", "derivatives"): "finite_diff",
    ("pysr", "derivatives"): "finite_diff",
    ("dlga", "derivatives"): "autograd",
}

_PIPELINE_PARAM_LEGACY: dict[str, Any] = {"denoise": False}


_PIPELINE_PARAM_EFFECTS: dict[str, str] = {
    "denoise": "preprocessing",
    "savgol_window": "preprocessing",
    "small_term_rtol": "answer_selection",
}


def _default_budget(
    name: str,
    algorithm: str,
    topology: DataTopology | None = None,
    given: object = None,
) -> int:
    """The ``generations`` or ``population`` an omitted argument stands for.

    ``topology`` is the data layout of a fit and ``given`` holds the config fields
    of the call as attributes: the mode these two select may declare its own
    number. Without a topology, as before a fit, this is the published default.
    """
    if topology is not None:
        key = "num" if name == "population" else name
        for mode in plugin_class(algorithm).descriptor.modes:
            if (
                topology in mode.topologies
                and key in mode.default_overrides
                and all(
                    getattr(given, field, value) == value
                    for field, value in mode.config_values.items()
                )
            ):
                declared: int = mode.default_overrides[key]
                return declared
    if name == "population":
        return _DEFAULT_POPULATION
    return _DEFAULT_GENERATIONS_BY_ALGORITHM.get(algorithm, _DEFAULT_GENERATIONS)


def _facade_param_rows(algorithm: str) -> list[dict[str, Any]]:
    """Describe the facade parameters this algorithm consumes, and where.

    Mapped parameters report ``config_field`` from ``facade_mapped(algorithm)``.
    An unmapped ``generations`` reports ``unused`` on a one-shot plugin and
    ``max_iterations`` otherwise. Every algorithm also exposes ``denoise`` and
    ``savgol_window`` for preprocessing and ``small_term_rtol`` for
    final-answer selection; none maps to a plugin config field.
    """
    into_config = {
        facade_name: field_name
        for field_name, facade_name in facade_mapped(algorithm).items()
    }
    modes = plugin_class(algorithm).descriptor.modes
    platform_modes = [mode for mode in modes if mode.derivative_service == "platform"]
    names = set(into_config) | {"generations"} | set(_PIPELINE_PARAM_EFFECTS)
    if platform_modes:
        names.add("derivatives")
    provider_choices = set()
    for name in derivative_providers():
        entry = derivative_provider(name)
        if any(derivative_provider_eligible(mode, entry) for mode in platform_modes):
            provider_choices.add(name)
    provider_choices.update(
        mode.selected_by["derivatives"]
        for mode in modes
        if "derivatives" in mode.selected_by
    )
    legacy = _FACADE_PARAM_LEGACY | {
        (algorithm, param): value for param, value in _PIPELINE_PARAM_LEGACY.items()
    }
    rows: list[dict[str, Any]] = []
    for name in sorted(names):
        field_name = into_config.get(name)
        if name == "derivatives":
            effect = "derivative_provider"
        elif name in _PIPELINE_PARAM_EFFECTS:
            effect = _PIPELINE_PARAM_EFFECTS[name]
        elif field_name is not None:
            effect = "config_field"
        elif plugin_class(algorithm).one_shot:
            effect = "unused"
        else:
            effect = "max_iterations"
        default: Any
        if name == "derivatives" and platform_modes:
            default = platform_modes[0].provider_kind
        elif name == "generations":
            default = _default_budget(name, algorithm)
        else:
            default = _FACADE_PARAM_DEFAULTS[name]
        rows.append(
            {
                "name": name,
                "kind": type(default).__name__,
                "default": default,
                "legacy": (
                    {"value": legacy[(algorithm, name)]}
                    if (algorithm, name) in legacy
                    else None
                ),
                "literal_values": [
                    provider
                    for provider in derivative_providers()
                    if provider in provider_choices
                ]
                if name == "derivatives"
                else None,
                "config_field": field_name,
                "effect": effect,
            }
        )
    return rows





_NOISE_THAT_CAN_CHANGE_THE_LAW = 0.015


def _noise_to_check(found: Denoising | None) -> float | None:
    """The highest noise level found, if the law can be wrong because of it."""
    if found is None:
        return None
    highest = max(field.noise_level for field in found.fields.values())
    return highest if highest >= _NOISE_THAT_CAN_CHANGE_THE_LAW else None


def _denoising_message(found: Denoising) -> str:
    """The text of the ``NoisyDataWarning`` for a denoised fit."""
    removed = "; ".join(
        f"field {name!r}: noise {100 * field.noise_level:.2g} % of its standard "
        "deviation, variations shorter than "
        + ", ".join(f"{cut:.0f} points in {axis}" for axis, cut in field.cutoff.items())
        + " suppressed"
        for name, field in found.fields.items()
    )
    advice = (
        "At this noise level the equation can have wrong terms or wrong "
        "coefficients. Try a second search that takes its derivatives from a "
        "neural network (about 10 minutes with 4 CPU threads; about 20 seconds on an "
        'A100 with device="cuda"): '
        "from dataclasses import replace; "
        "recipe = replace(kd.models.DLGA_NN_1, max_epochs=5000); "
        "smooth = kd.network_smooth(dataset, recipe=recipe, seed=0); "
        'second = kd.Model(algorithm="sga", seed=0).fit(smooth.dataset). '
        "Or use DISCOVER's network mode (15 to 60 minutes on a 1-D grid): second = "
        'kd.Model(algorithm="discover", pinn={}, seed=0).fit(dataset). '
        "Then compare the two equations with kd.forward_error on "
        "model.denoising_.dataset. All steps, with a refit of the coefficients, and "
        "results by noise level: "
        "https://scientific-artificial-intelligence-lab.github.io/kd/data/noise/. "
        if _noise_to_check(found) is not None
        else ""
    )
    return (
        f"dataset {found.dataset.name!r} is noisy, and this fit searches a "
        f"denoised copy ({removed}). {advice}The copy is model.denoising_.dataset; "
        "scores, metrics and figures refer to it. Pass denoise=False to search "
        "the data as given."
    )


def _check_resume_dataset(
    stored_fingerprint: object,
    *,
    live_fingerprint: str,
    dataset_name: str,
) -> None:
    """Refuse a resume whose checkpoint was searched against other data (K4).

    Bound by ``Model.fit`` into the runner's opaque ``dataset_guard``, mirroring
    the tier-gated ``config_guard`` split: the facade owns the policy and the
    stage, the runner only calls the callable. Both fingerprints are taken at
    the FACADE stage (the fit input before the builder resolves LHS defaults),
    so a same-dataset resume compares equal even when the builder later rewrites
    the dataset's LHS defaults.

    ``stored_fingerprint is None`` is a pre-K4 checkpoint that recorded nothing:
    skipped, the same additive-optional courtesy the ``algorithm`` key gets.
    Anything else that differs raises, and because the runner calls this before
    the state setter, a rejected branch leaves the plugin untouched.
    """
    if stored_fingerprint is None:
        return
    if stored_fingerprint != live_fingerprint:
        raise ValueError(
            "resume dataset mismatch: this checkpoint was written against "
            f"dataset fingerprint {stored_fingerprint!r}, but this fit's "
            f"dataset {dataset_name!r} fingerprints as {live_fingerprint!r}. "
            "Search state (scores, best, population) is priced on the data it "
            "was searched against; resume onto the original dataset, or start "
            "a fresh fit on this one."
        )


def _recorded_denoising(
    payload: Mapping[str, Any], dataset_fingerprint: str
) -> Mapping[str, Any] | None:
    """The denoising to repeat on a resume: what the checkpoint did to these data.

    ``None`` when the checkpoint searched other data, searched the data as given
    or used another method. The fit then looks for noise itself, and the resume
    guards refuse what differs.
    """
    config = payload.get("config") or {}
    recorded: Mapping[str, Any] | None = config.get(DENOISE_CONFIG_KEY)
    if (
        recorded is None
        or recorded["method"] != DENOISE_METHOD
        or payload.get("dataset_fingerprint") != dataset_fingerprint
    ):
        return None
    return recorded


def _require_listed_checkpoint(resume_path: Path) -> None:
    """Refuse a file that the manifest of its directory does not list."""







    manifest_parent = resume_path.parent
    if not (manifest_parent / MANIFEST_FILENAME).exists():
        return
    entries = load_checkpoint_manifest(manifest_parent)
    if resume_path.name not in {entry.filename for entry in entries}:
        raise CheckpointManifestError(
            f"{resume_path.name!r} is not listed in the checkpoint "
            f"manifest at {manifest_parent}; a controller must "
            "select a resumable checkpoint via the manifest "
            "(charter §4.3), not by naming an unlisted file."
        )


def _entries_on_device(
    entries: dict[str, _EntryT] | None, device: str
) -> dict[str, _EntryT] | None:
    """``entries`` with every ``values`` tensor on ``device``.

    The mapping itself comes back when no tensor moved (``Tensor.to`` returns
    the tensor itself when it is already there).
    """
    if entries is None:
        return None
    moved = {name: entry.values.to(device) for name, entry in entries.items()}
    if all(moved[name] is entry.values for name, entry in entries.items()):
        return entries
    return {
        name: dataclasses.replace(entry, values=moved[name])
        for name, entry in entries.items()
    }


def _dataset_on_device(dataset: PDEDataset, device: str | None) -> PDEDataset:
    """``dataset`` with its axis and field tensors on ``device``.

    ``None`` returns the dataset itself, and so does a dataset whose tensors
    already live on ``device`` (a bare ``"cuda"`` is the current card, as for
    ``Tensor.to``). Otherwise the result is a copy that keeps every other
    attribute; the caller's dataset and its tensors are not touched.
    """
    if device is None:
        return dataset
    axes = _entries_on_device(dataset.axes, device)
    fields = _entries_on_device(dataset.fields, device)
    if axes is dataset.axes and fields is dataset.fields:
        return dataset
    return dataclasses.replace(dataset, axes=axes, fields=fields)


_DIGEST_FIELD_KEYS = (
    "name",
    "json_kind",
    "default",
    "required",
    "settable_from",
    "facade_param",
    "resume_tier",
)








_DIGEST_MODE_KEYS = (
    "name",
    "forms",
    "topologies",
    "provider_kind",
    "derivative_service",
    "derivative_providers",
    "requires_surrogate",
    "config_values",
    "component_fields",
    "sketch",
    "lhs_orders",
    "score_frame",
    "selected_by",
    "order_params",
    "required_params",
    "default_overrides",
    "overrides_as_group",
    "refused_fields",
    "field_names",
    "field_counts",
    "spatial_axes",
    "spatial_dims",
    "names_from",
    "selectable_from_data",
    "selector",
    "denoise_input",
)


def _digest_field(row: dict[str, Any]) -> dict[str, Any]:
    """Project a field row and its nested object fields onto the digest keys."""
    nested = row["object_fields"]
    return {
        **{key: row[key] for key in _DIGEST_FIELD_KEYS},
        "object_fields": None if nested is None else [_digest_field(r) for r in nested],
    }


def instrument_schema_digest() -> str:
    """Hash mode and call-configuration declarations, excluding descriptive prose.

    A field row enters with its nested ``object_fields`` at every depth, under
    the same keys; ``legacy`` and descriptions stay out at every level. A mode
    enters under ``_DIGEST_MODE_KEYS`` only, so the operational declarations
    (``requirements``, each mode's ``resources``) stay out.
    """
    rows = [
        {
            "algorithm": schema["algorithm"],
            "modes": [
                {key: mode[key] for key in _DIGEST_MODE_KEYS}
                for mode in schema["modes"]
            ],
            "fields": [_digest_field(row) for row in schema["fields"]],
            "facade_params": [
                {key: value for key, value in row.items() if key != "legacy"}
                for row in schema["facade_params"]
            ],
            "identity_breaking_fields": schema["identity_breaking_fields"],
        }
        for schema in instrument_schemas()
    ]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def instrument_schemas() -> list[dict[str, Any]]:
    """Return agent-facing schemas of the registered algorithms, in their order."""
    return [
        {
            **tool_schema(plugin_class(algorithm)),
            "facade_params": _facade_param_rows(algorithm),
        }
        for algorithm in algorithm_names()
    ]





def _config_fields(algorithm: str) -> frozenset[str]:
    """Field names of the registered ``algorithm``'s config dataclass."""
    config_cls = plugin_class(algorithm).config_cls
    return frozenset(field.name for field in dataclasses.fields(config_cls))


def _config_field_owners(name: str) -> tuple[str, ...]:
    """Registered algorithms whose config declares the field ``name``."""
    return tuple(
        algorithm
        for algorithm in algorithm_names()
        if name in _config_fields(algorithm)
    )


def _facade_param_text(algorithm: str) -> str:
    """Name the ``kd.Model`` parameters ``algorithm`` reads, for a refusal.

    The rows are the published ``facade_params``; one the algorithm never
    reads (``generations`` of a one-shot plugin that does not map it) is left
    out. A ``generations`` row also says what it sets.
    """
    rows = [row for row in _facade_param_rows(algorithm) if row["effect"] != "unused"]
    text = (
        f" kd.Model parameters for this algorithm are {[row['name'] for row in rows]}"
    )
    generations = next((row for row in rows if row["name"] == "generations"), None)
    if generations is None:
        return f"{text}."
    if generations["effect"] == "max_iterations":
        return f"{text}; generations is the number of search iterations."
    return f"{text}; generations sets {generations['config_field']}."


def _mode_condition(mode: InstrumentMode) -> str:
    """When ``mode`` runs: its data layouts and the parameters that select it.

    A required parameter that the selector already says is given is not
    repeated (DISCOVER's ``pinn``).
    """
    layouts = " or ".join(sorted(topology.value for topology in mode.topologies))
    conditions = [
        f"{name}={value!r}" for name, value in sorted(mode.selected_by.items())
    ]
    covered: set[str] = set()
    if mode.selector is not None:
        verb = "is given" if mode.selector.present else "is not given"
        conditions.append(f"{mode.selector.field} {verb}")
        if mode.selector.present:
            covered.add(mode.selector.field)
    text = f"{mode.name} on {layouts} data"
    if conditions:
        text += " when " + " and ".join(conditions)
    required = sorted(mode.required_params - covered)
    if required:
        text += ", requires " + " and ".join(required)
    if not mode.selectable_from_data:
        text += ", not selectable from input data"
    return text


def _mode_selection_text(algorithm: str) -> str:
    """Say how a multi-mode ``algorithm`` picks its mode, from its descriptor."""
    modes = plugin_class(algorithm).descriptor.modes
    if len(modes) < 2:
        return ""
    clauses = "; ".join(_mode_condition(mode) for mode in modes)
    return (
        f" Model(algorithm={algorithm!r}) runs the mode that matches its input "
        f"data and parameters: {clauses}."
    )







class _PhaseRecorder:
    """RunnerCallback writing search start and terminal phase lines.

    The facade writes ``fit_started`` directly at fit entry (before
    preprocessing and ``prepare()``); this callback marks the runner-loop
    boundaries through the existing callback seam. It is placed FIRST in the
    callback list so ``search_started`` lands even when a user callback's
    ``on_experiment_start`` raises. Pure observer: never requests stopping.
    """

    def __init__(self, writer: PhaseWriter) -> None:
        self._writer = writer

    @property
    def should_stop(self) -> bool:
        """A phase recorder never requests stopping."""
        return False

    def on_experiment_start(self, algorithm: Any) -> None:
        """Mark the post-``prepare()`` search-loop start."""
        self._writer.write(PHASE_SEARCH_STARTED)

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        """No-op (phases are lifecycle boundaries, not iterations)."""

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        """No-op (phases are lifecycle boundaries, not iterations)."""

    def on_experiment_end_status(self, algorithm: Any, *, crashed: bool) -> None:
        """Mark the search-loop terminal status."""
        self._writer.write(PHASE_SEARCH_CRASHED if crashed else PHASE_SEARCH_ENDED)







class _ProgressPrinter:
    """RunnerCallback that prints per-iteration progress to stdout.

    Prints ``[kd] Generation N/M | best <metric>=... | expr=...`` with an
    algorithm-aware metric label. ``Model.fit`` ends a completed run with
    ``print_result``, the ``[kd] Done.`` line; a run that raised gets none.
    ``M`` is the run's EFFECTIVE iteration count (1 for a one-shot plugin), not
    the requested ``generations``, which for a one-shot run would advertise
    iterations the runner never drives.

    This is the one DECORATIVE callback in the facade's list, and the only one
    that absorbs a failure of its own: the harness pins ``verbose=False`` on
    every batch path, so a progress line exists only for an interactive fit,
    while ``verbose`` itself defaults to True. A dead stdout (``kd ... | head``,
    a closed terminal, a console that cannot encode the expression) therefore
    mutes the printer for the rest of the run instead of aborting a search that
    is otherwise healthy. Every other callback in the list either writes
    evidence or decides stopping, and keeps propagating.
    """

    def __init__(self, total_generations: int) -> None:
        self._total = total_generations
        self._muted = False

    @property
    def should_stop(self) -> bool:
        """Never requests stopping."""
        return False

    def on_experiment_start(self, algorithm: SearchAlgorithm) -> None:
        """No-op."""

    def on_iteration_start(self, iteration: int, algorithm: SearchAlgorithm) -> None:
        """No-op."""

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: SearchAlgorithm,
        candidates: list[str],
        results: list[EvaluationResult],
    ) -> None:
        """Print one progress line per iteration."""
        gen = iteration + 1





        label = _score_label(algorithm)
        self._emit(
            f"{_PROGRESS_PREFIX} Generation {gen:>3}/{self._total} | "
            f"best {label}={algorithm.best_score:.4g} | "
            f"expr={expression_display(algorithm.best_expression).text}"
        )

    def on_experiment_end(self, algorithm: SearchAlgorithm) -> None:
        """No-op: the final equation does not exist yet, see ``print_result``."""

    def print_result(
        self, result: ExperimentResult, *, noise: float | None = None
    ) -> None:
        """Print the closing line with the final equation.

        The score is the search's and belongs to ``best_expression``, which can
        hold terms the final equation leaves out, so it is named before the
        equation and not beside it. ``noise`` is the level at which the
        ``NoisyDataWarning`` said that the equation can be wrong; the line
        repeats it, because the warning stands far above, before the search.
        """
        if result.equation is None and not result.best_expression:
            self._emit(f"{_PROGRESS_PREFIX} Done. No equation was found.")
            return
        display = text_display(result)
        if not display.degraded:
            answer = f"Equation: {display.text}"
        elif display.is_math:
            answer = f"No equation to show; best expression: {display.text}"
        else:
            answer = f"Equation {display.text}: {display.note}"
        if noise is not None:
            answer += (
                f". The data are noisy ({100 * noise:.2g} %): check this result as "
                "the NoisyDataWarning above describes."
            )
        self._emit(
            f"{_PROGRESS_PREFIX} Done. "
            f"Best {result.score_kind}={result.best_score:.4g}. {answer}"
        )

    def _emit(self, line: str) -> None:
        """Write one ALREADY-RENDERED line, muting the printer if stdout fails.

        The caller renders, so an algorithm property or label lookup that
        raises on the iteration path is still a real failure and aborts the
        run. Only the write itself is inside the ``try``.
        ``flush=True`` is what brings a closed pipe's ``BrokenPipeError`` here
        instead of leaving it to surface at an arbitrary later write or at
        interpreter shutdown; note that a broken pipe still costs the process
        the usual ignored-exception line at shutdown, which a library must not
        try to suppress (that would mean redirecting the application's own
        stdout file descriptor).
        """
        if self._muted:
            return
        try:
            print(line, flush=True)
        except (OSError, ValueError) as exc:



            self._muted = True
            logger.warning(
                "Progress printing disabled after a stdout failure (%s: %s); "
                "the search continues.",
                type(exc).__name__,
                exc,
            )


def _score_label(algorithm: SearchAlgorithm) -> str:
    """Read the user-facing score label of a registered facade algorithm.

    Reads the instance's ``ScoreContract`` ``score_kind`` declaration — the
    single source of truth, declared once on each plugin class: SGA -> "AIC";
    DLGA -> "DLGA fitness" (``nmse + epsilon*length`` — it is NOT an AIC,
    labeling it so would mislead); discover -> "reward"; pysr -> "NMSE";
    eqgpt -> "EqGPT reward" (maximized); llm4ed -> "LLM4ED sparse reward"
    (maximized). Every registered facade algorithm declares this contract.
    """

    return cast(ScoreContract, algorithm).score_kind







class Model:
    """High-level facade for PDE discovery (PySR-style API).

    The facade wraps the ``ExperimentRunner`` + plugin + components stack
    into a single class with sklearn-style ``.fit()`` and trailing-underscore
    post-fit attributes (``best_expr_``, ``best_score_``, ``result_``).

    ``model = kd.Model(algorithm="sga", seed=0).fit(dataset)`` searches, and
    ``model.result_.equation`` is the answer. ``"sga"``, ``"discover"`` and
    ``"pysindy"`` are the first choice for a grid (seconds to a few minutes in 1-D),
    ``"pysindy"`` for two spatial axes. An answer is checked in two ways: another
    algorithm finds the same equation, and the integrated equation reproduces the
    data, which ``model.report("out")`` shows and ``kd.forward_error`` returns as a
    number (0.0002 to 0.018 for the right equations of five clean bundled datasets)::

        law = model.result_.equation.terms
        data = model.denoising_.dataset if model.denoising_ else dataset
        terms, coefficients = [t for t, _ in law], [float(c.value) for _, c in law]
        kd.forward_error(data, terms, coefficients).value

    When the checks fail, change ``seed``, ``generations`` or ``algorithm``, and drop
    very small terms with ``small_term_rtol=1e-3``. A left-hand side ``u_tt`` needs
    ``target_lhs_order=2``. From about 1.5 % noise on, compare the answer with a
    search that takes its derivatives from a neural network: on the values of
    ``kd.network_smooth`` (about 10 minutes with 4 CPU threads), or with
    ``kd.Model(algorithm="discover", pinn={}, seed=0)`` (15 to 60 minutes on a 1-D
    grid). ``help(kd)`` has both calls.

    Limitations:
        Evolution engines default to a **first-order LHS** (e.g.
        ``u_t = f(u, u_x, ...)``). A dataset carries its LHS order via
        ``dataset.lhs_order`` (the single source of truth; e.g.
        ``u_tt`` for the wave equation ``u_tt = c**2 * u_xx``), and an
        unsupported ``(algorithm, lhs_order)`` combination fails loud at
        ``fit`` time rather than silently fitting the wrong target.
        DLGA, PySR, PySINDy, SGA finite differences/autograd and DISCOVER
        MODE1/MODE2 accept ``target_lhs_order=2`` in their configs. DLGA also offers
        ``wave_preset()`` / ``kg_preset()`` constructors, with recovery
        validated on the bundled ``wave`` and ``klein-gordon`` datasets.
        Check the selected mode's ``lhs_orders`` declaration for other engines.
        For first-order-only modes, reduce to a system manually: introduce
        ``v = u_t``, then discover ``u_t = v`` and ``v_t = ...`` separately.

    Args:
        algorithm: Search algorithm name. Supported: ``"sga"`` (default,
            with dedicated facade parameters), ``"dlga"``, ``"discover"``
            (the defaults are the settings the upstream reference
            configurations share across equations;
            ``kd.DiscoverConfig.burgers_preset()`` and ``chafee_preset()`` are
            the per-equation reference configurations, for comparison with the
            paper. On tabular data, and on a grid with ``pinn=``, a parameter
            that is not passed takes the mode's own default, listed in its
            ``default_overrides`` in ``kd.instrument_schemas()``),
            ``"pysr"`` (``generations`` maps to PySR's internal GP
            ``niterations``),
            ``"eqgpt"`` (on a grid ``sparsity_alpha`` takes the default of the
            mode ``single_wave``, listed in its ``default_overrides``; use a
            smaller value when a small term of the law is missing. The steady
            and multi-case modes have no default for it),
            ``"llm4ed"`` (an LLM equation proposer; the real backend needs
            ``base_url=`` + an ``OPENAI_API_KEY`` env var, or inject an offline
            ``provider=`` for deterministic runs), or ``"pysindy"`` (native
            PySINDy STLSQ over the kd term library; ``generations`` does not map to the
            optimizer's ``max_iter``), or the name of an algorithm registered
            with ``kd.register_algorithm`` (directly, or by an installed
            ``kd.extensions`` hook); ``kd.instrument_schemas()`` lists them all.
            Every algorithm's JSON-reachable config fields may be passed by
            their config field names through ``**kwargs``; inspect
            ``kd.instrument_schemas()`` for the exact surface.
            For non-SGA algorithms the individual facade parameters below
            (population/depth/width/aic_ratio) are SGA-only.
        generations: Search-loop length. The default is 50, and for
            ``"discover"`` 100 on a grid and 50 on tabular data; this attribute
            holds the grid number until a fit on tabular data. For ``"eqgpt"`` the
            default is 15 on grid data and 50 in the steady and multi-case modes;
            the attribute shows 50 until the fit starts. Pass the number to the
            constructor: this attribute (or ``population``), set by hand before the
            fit to the default it already shows, counts as not given, and the
            mode's own default runs. The five iterative
            algorithms (sga / dlga / discover / eqgpt / llm4ed) spend it as the
            kd runner's ``max_iterations``. It sets the cost of a search: each
            DISCOVER generation samples and evaluates ``batch_size``
            expressions, so its budget is ``generations * batch_size``
            expressions. ``pysr`` is one-shot: the runner
            loop is pinned to 1 and ``generations`` becomes PySR's internal GP
            ``niterations`` instead; passing an explicit ``generations``
            together with ``config=PySRConfig(...)`` is refused, since that
            would state the same quantity twice. ``pysindy`` consumes it
            NOWHERE (one STLSQ solve, whose ``max_iter`` is a convergence cap
            set through ``config=PySINDyConfig(...)``), so passing it there
            explicitly emits a ``UserWarning`` naming the algorithm rather than
            silently dropping the value.
        population: SGA population size (number of PDE candidates). The default is
            40 on a grid and 20 on tabular data; this attribute holds the grid
            number until a fit on tabular data. SGA-only.
        depth: Maximum tree depth per term. SGA-only.
        width: Maximum number of terms per PDE. SGA-only.
        aic_ratio: AIC penalty ratio. SGA-only.
        derivatives: Registered provider for a mode declaring platform
            derivatives; omission preserves that mode's declared default.
            A provider may be selected alongside ``config=``. SGA's
            ``"autograd"`` selection still activates its private surrogate:
            terminal derivatives change, while tree-internal derivatives keep
            SGA's finite-difference stencil. Plugin-owned and derivative-free
            modes refuse replacement providers; explicit ``"finite_diff"``
            preserves their declared service when replaying default controls.
            With an explicit SGA config, this selection must agree with
            ``SGAConfig.use_autograd``.
        seed: Random seed for reproducibility. It threads into every
            algorithm's default config when ``config=`` is unset; otherwise
            the config's own seed wins. Passing the facade ``seed=`` together
            with ``config=`` is rejected by ``_validate_config_exclusivity``.
        verbose: When True, print per-iteration progress to stdout. The label
            is algorithm-aware (``AIC`` for SGA, ``DLGA fitness`` for DLGA,
            ``reward`` for discover, ``NMSE`` for pysr, ``EqGPT reward`` for
            eqgpt, ``LLM4ED sparse reward`` for llm4ed, and native STLSQ
            ``NMSE`` for pysindy, lower is better).
        config: Optional pre-built ``SGAConfig``, ``DLGAConfig``,
            ``DiscoverConfig``, ``PySRConfig``, ``EqGPTConfig``,
            ``Llm4edConfig``, or ``PySINDyConfig``, or an instance of a
            registered algorithm's config class. When provided, it is the
            single source of plugin settings; passing any algorithm-specific
            config fields or overlapping facade
            parameters (``population``, ``depth``, ``width``, ``aic_ratio``,
            ``seed``) or extra ``kwargs`` raises
            ``ValueError``.
            Only ``algorithm``, ``generations``, ``verbose``, ``callbacks``,
            ``checkpoint_dir``/``checkpoint_every``, ``savgol_window``,
            ``small_term_rtol``, compatible ``derivatives``, (for DLGA)
            ``surrogate_model``, and (for llm4ed) ``provider`` remain effective
            on the facade — except for pysr, where ``generations`` maps into
            the config's own ``niterations`` and passing both raises.
            A DISCOVER preset does not carry a number of generations:
            ``config=DiscoverConfig.burgers_preset()`` runs this class's
            ``generations``, and the preset's ``n_iterations`` is read only
            when ``pinn`` is set and is otherwise ignored with a warning.
            Type must match ``algorithm`` (e.g. ``algorithm='dlga' +
            config=SGAConfig(...)`` raises). The config is deep-copied to
            prevent aliasing.
        callbacks: Optional list of additional ``RunnerCallback`` instances
            to attach to the runner. The verbose progress printer is appended
            automatically when ``verbose=True``. The list is shallow-copied
            so later ``.append()`` on the user's list cannot leak in, but
            the callback instances themselves are NOT deep-copied: reusing
            the same callback across fits will retain state from previous
            fits. This is intentional (some callbacks integrate over runs)
            but means stateful callbacks should be reset between fits if a
            clean slate is desired.
        surrogate_model: Optional pre-trained NN_1 forwarded to
            ``DLGAPlugin(surrogate_model=...)``: a ``torch.nn.Module``,
            injected as given; a ``kd.models.StoredSurrogate``; or the path
            of a stored surrogate file (``train_surrogate(save_to=)`` /
            ``kd.search.save_dlga_surrogate`` write one). An entry or a path
            carries the identity of the dataset and surrogate configuration
            it was trained on, which the plugin verifies against the fit's
            dataset before the search; a module is used unverified.
            DLGA-only — passing this with ``algorithm='sga'`` raises
            ``TypeError`` (silent drop is a bug-attractor; SGA's surrogate
            path is opt-in via ``derivatives='autograd'`` + internal
            ``FieldModel`` training). When ``None`` and ``algorithm='dlga'``,
            the platform builder trains a fresh ``FieldModel`` per the
            DLGAConfig surrogate settings (``surrogate_hidden_sizes``,
            ``surrogate_activation``, etc.).
        provider: Optional pre-built ``kd.llm.LLMProvider`` forwarded to
            ``Llm4edPlugin(provider=...)``. llm4ed-only — passing it with any
            other algorithm raises ``TypeError`` (silent drop is a
            bug-attractor). Accepts a ``TapeReplayProvider`` for deterministic
            offline runs, or a caller-written provider satisfying the
            ``LLMProvider`` protocol. When ``None`` and ``algorithm='llm4ed'``,
            the plugin builds its default chain in ``prepare()`` from the config's
            transport knobs (``base_url`` + an ``OPENAI_API_KEY`` env var).
            The injected instance is REUSED across ``fit`` calls and NOT reset
            (like ``callbacks``, unlike the self-built default chain, which is
            rebuilt with a fresh budget on each fit): a second ``fit`` with a
            stateful provider carries its state over — a ``TapeReplayProvider``
            resumes from its exhausted cursor, an injected ``BudgetedProvider``
            keeps its spent budget. Build a fresh provider per fit if a clean
            slate is desired.
        checkpoint_dir: Optional directory for periodic checkpoints. Writing
            covers all seven algorithms (the payload is the plugin's own
            ``state``, part of the search protocol), but RESUME semantics split
            by plugin: six of them (the five iterative engines sga / dlga /
            discover / eqgpt / llm4ed, plus pysr) restore the search state and
            keep searching, so a larger ``generations`` extends the run. For
            pysr the resumed segment is one warm ``PySRRegressor.fit`` from the
            archived populations and ``generations`` is that segment's PySR
            iteration increment (its runner loop stays pinned to one iteration).
            Only pysindy restores the finished fit without re-running the
            solver (recover-without-rerun). When set, every ``fit``
            attaches a fresh ``CheckpointCallback`` writing
            ``checkpoint_{iteration:06d}.pt``
            every ``checkpoint_every`` iterations plus a
            ``checkpoint_final.pt`` at experiment end, alongside a
            ``manifest.json`` evidence ledger (``kd-ckptman-v1``): the ledger
            is the only entry point a controller uses to select a resumable
            checkpoint. The directory is manifest-managed and refuses
            reuse: pointing ``checkpoint_dir`` at a non-empty directory fails
            loud with a ``CheckpointManifestError`` (a ``ValueError``), so use a
            FRESH directory per run. ``None`` (default) disables checkpointing
            entirely. A user-supplied ``CheckpointCallback`` in ``callbacks=``
            must write to a DIFFERENT directory (a shared directory is now
            rejected, not interleaved).
        checkpoint_every: Save a per-iteration checkpoint every N
            iterations (0-indexed: saves at 0, N, 2N, ...; default 10).
            Requires ``checkpoint_dir`` — passing ``checkpoint_every``
            without it raises ``ValueError`` at construction (a silent
            no-op would be a bug-attractor), as does any value < 1.
        checkpoint_keep_last: Retention bound on PERIODIC checkpoints. ``None``
            (default) keeps every one, so that the evidence trail stays
            complete; an ``int >= 1`` keeps only the N most recent periodic
            checkpoints, pruning older ones from both the manifest and disk.
            The final checkpoint is exempt (never counted,
            never pruned). Requires ``checkpoint_dir``: a value < 1, or passing
            it without ``checkpoint_dir``, raises ``ValueError`` at construction.
        phases_path: Optional ``phases.jsonl`` sink (``kd-runphase-v1``). When
            set, every ``fit`` writes three phase lines — ``fit_started``
            (before preprocessing and ``prepare()``), ``search_started`` (the
            runner loop begins), then ``search_ended`` or ``search_crashed``
            — so the minutes-scale pre-search gap (e.g. a DLGA surrogate
            build) is distinguishable
            from a hung process. A ``fit`` that raises after ``fit_started``
            appends one last line before the exception leaves it:
            ``fit_failed``, or ``fit_interrupted`` for a ``KeyboardInterrupt``
            or a ``kd.SearchInterrupted``, with the stage (``prepare`` /
            ``search`` / ``finalize``) and the error's class name and message
            (no traceback; the value of an environment variable named like a
            credential is replaced by ``[redacted:NAME]``). A ``fit`` refused
            before ``fit_started`` writes no
            file. ``kd.search.read_run_state`` reads the state back from the
            file's directory. The first line of a fit exclusive-creates the
            file: a reused path fails loud instead of interleaving two fits
            (same discipline as the iteration-event sink). Observability only;
            never part of the run's scientific identity.
        denoise: Whether ``fit`` removes detected noise before the search.
            ``True`` (default) applies ``kd.denoise`` to a GRID dataset when
            the search takes finite differences of it: sga, discover without
            ``pinn``, eqgpt on a wave dataset, llm4ed, pysr and pysindy (the
            schema's ``modes[].denoise_input``), each with the default
            ``derivatives``. A search with another provider (``"fd2"``,
            ``"autograd"``) reads the data as given. A dataset without detected
            noise is searched as given, so its result does not depend on this
            parameter. When noise is found, ``fit`` gives a
            ``kd.NoisyDataWarning``, ``denoising_`` holds the denoised copy
            with the noise level and strength per field, and the run config
            records them under ``"denoise"``. Metrics, residuals and figures
            of such a run refer to the denoised copy; the dataset fingerprint
            in the run record is that of the data passed to ``fit``. Data
            already smoothed by kd (``savgol_window``, ``kd.data``'s smoothers,
            a surrogate's prediction) are not smoothed again. ``False``
            searches the data as given.
        savgol_window: Savitzky-Golay smoothing window length. ``0`` (default)
            disables smoothing. A positive value smooths every field along
            every grid axis with that window length and polynomial order 3
            before the search; ``train_surrogate`` smooths its training data
            the same way. Only GRID datasets are supported; other
            topologies raise ``ValueError`` at ``fit``. A negative value raises
            ``ValueError`` at construction. The dataset fingerprint in the run
            record and checkpoints is computed from the smoothed data. In a
            harness plan, each smoothing setting needs its own ``dataset_ref``:
            the evidence store binds one ``dataset_ref`` to one data
            fingerprint, and consensus building compares the supplied data
            with the recorded fingerprint by ``dataset_ref``.
        small_term_rtol: Relative coefficient threshold for the final answer.
            ``0.0`` (default) keeps the algorithm's answer. A value r in (0, 1)
            drops every term whose finite coefficient magnitude is below r
            times the largest finite coefficient magnitude. The largest term
            always survives, and no refit is performed. In a homogeneous
            result the pivot term, whose coefficient is fixed at 1, always
            stays and is not counted in the largest magnitude. Values
            outside [0, 1) or NaN raise ``ValueError`` at construction. This
            option is not applied on sketch fits. ``best_expr_`` remains the
            algorithm's own string; ``result_.equation`` and the record's
            ``support`` and ``coefficients`` reflect the drop. The record's
            ``catalog_fit`` retains dropped terms as inactive with their
            original coefficients. Metrics, score and complexity describe the
            algorithm's own fit. On non-sketch fits, a positive value is
            written into the run config, changing the run's spec and record
            hashes.
        **kwargs: Forwarded to the selected algorithm's config dataclass when
            the field is not already owned by a facade parameter. Unknown,
            cross-algorithm, colliding, or JSON-type-invalid fields raise at
            construction. Python-only fields reject JSON values but still
            accept real Python objects; use ``kd.instrument_schemas()`` to
            inspect each row's ``settable_from`` and declared type.
            Four such fields are agent-tunable training-budget knobs for the
            ``derivatives='autograd'`` surrogate (they only take effect in
            autograd mode, but their validation runs for every SGA config —
            an orphan ``autograd_train_patience`` raises even under
            finite-diff):

            - ``autograd_train_epochs`` (default ``1000``): the HONEST
              fixed-step training budget — the surrogate trains exactly this
              many epochs (no silent early stop), so the value directly trades
              runtime for derivative quality.
            - ``autograd_train_patience`` (default ``None``): early-stopping
              patience (epochs without validation improvement). ``None`` keeps
              the full fixed-step budget (the v1 / paper reference semantics).
              Requires ``autograd_train_val_ratio > 0``; otherwise
              ``ValueError`` is raised when ``fit()`` assembles the
              ``SGAConfig`` (a patience knob with no validation signal would
              silently do nothing).
            - ``autograd_train_val_ratio`` (default ``0.0``): fraction of data
              held out for validation. ``0.0`` trains on ALL data (reference
              semantics); set ``> 0`` only when using
              ``autograd_train_patience``. Must be in ``[0, 1)``.
            - ``training_dtype`` (default ``None``): precision the surrogate is
              trained in, ``"float32"`` or ``"float64"``; the trained surrogate
              is used in the data dtype. Refused under
              ``derivatives="finite_diff"``.

            Honest-failure note: with weak surrogate features SGA now FAILS
            LOUD — degenerate candidates whose STRidge support is empty are
            invalid, so a hopeless search raises ``RuntimeError`` (init
            resample exhaustion) instead of returning a garbage equation.
            Raise ``autograd_train_epochs`` when that happens.
    """

    def __init__(
        self,
        algorithm: str = "sga",
        generations: int = _UNSET,
        population: int = _UNSET,
        depth: int = _UNSET,
        width: int = _UNSET,
        aic_ratio: float = _UNSET,
        derivatives: str = _UNSET,
        seed: int = _UNSET,
        verbose: bool = True,
        config: object | None = None,
        callbacks: list[RunnerCallback] | None = None,
        surrogate_model: torch.nn.Module | StoredSurrogate | str | Path | None = None,
        provider: LLMProvider | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_every: int = _UNSET,
        checkpoint_keep_last: int | None = None,
        device: str | None = None,
        phases_path: str | Path | None = None,
        denoise: bool = True,
        savgol_window: int = 0,
        small_term_rtol: float = _DEFAULT_SMALL_TERM_RTOL,
        **kwargs: Any,
    ) -> None:




        generations_resolved = (
            _default_budget("generations", algorithm)
            if generations is _UNSET
            else generations
        )
        population_resolved = (
            _DEFAULT_POPULATION if population is _UNSET else population
        )
        depth_resolved = _DEFAULT_DEPTH if depth is _UNSET else depth
        width_resolved = _DEFAULT_WIDTH if width is _UNSET else width
        aic_ratio_resolved = _DEFAULT_AIC_RATIO if aic_ratio is _UNSET else aic_ratio
        derivatives_resolved = (
            _DEFAULT_DERIVATIVES if derivatives is _UNSET else derivatives
        )
        seed_resolved = _DEFAULT_SEED if seed is _UNSET else seed
        checkpoint_every_resolved = (
            _DEFAULT_CHECKPOINT_EVERY
            if checkpoint_every is _UNSET
            else checkpoint_every
        )

        self._validate_checkpoint_params(
            checkpoint_dir, checkpoint_every, checkpoint_keep_last
        )
        self._validate_device(device)
        self._validate_derivatives(derivatives_resolved)
        self._validate_pipeline_options(savgol_window, small_term_rtol)
        self._check_kwarg_names(algorithm, kwargs)
        self._validate_field_model(algorithm, kwargs, derivatives_resolved)


        self._validate_config_exclusivity(
            config,
            algorithm,
            generations,
            population,
            depth,
            width,
            aic_ratio,
            derivatives,
            seed,
            kwargs,
        )
        kwargs = self._normalize_kwarg_values(algorithm, kwargs)
        self._validate_callbacks(callbacks)




        self._validate_algorithm_supported(algorithm)
        self._validate_early_stopping_direction(callbacks, algorithm)
        self._reject_early_stopping_with_pinn(algorithm, config, kwargs, callbacks)


        self._validate_algorithm_arg_exclusivity(
            algorithm,
            surrogate_model=surrogate_model,
            provider=provider,
            population=population,
            depth=depth,
            width=width,
            aic_ratio=aic_ratio,
            derivatives=derivatives,
        )




        self._validate_discover_config_facade_compat(
            algorithm, config, generations_resolved
        )



        self._warn_if_generations_unused(algorithm, generations)

        self.algorithm = algorithm
        self.generations = generations_resolved
        self.savgol_window = savgol_window
        self.small_term_rtol = small_term_rtol
        self.denoise = denoise
        self.population = population_resolved

        self._budget_defaults = {
            name: getattr(self, name)
            for name, given in (
                ("generations", generations),
                ("population", population),
            )
            if given is _UNSET
        }
        self.depth = depth_resolved
        self.width = width_resolved
        self.aic_ratio = aic_ratio_resolved
        self.derivatives = derivatives_resolved
        self._derivatives_explicit = derivatives is not _UNSET
        self.seed = seed_resolved
        self.verbose = verbose




        self.device: str | None = device
        self.checkpoint_dir: Path | None = (
            Path(checkpoint_dir) if checkpoint_dir is not None else None
        )
        self.checkpoint_every = checkpoint_every_resolved


        self.checkpoint_keep_last = checkpoint_keep_last
        self.phases_path: Path | None = (
            Path(phases_path) if phases_path is not None else None
        )







        self._config_override: Any = (
            copy.deepcopy(config) if config is not None else None
        )



        self._user_callbacks: list[RunnerCallback] | None = (
            list(callbacks) if callbacks is not None else None
        )
        self._extra_kwargs: dict[str, Any] = kwargs





        self._surrogate_model = surrogate_model








        self._provider = provider


        self._fitted: bool = False
        self._result: ExperimentResult | None = None
        self._resolved_config: dict[str, Any] | None = None
        self._denoising: Denoising | None = None
        self._algorithm: SearchAlgorithm | None = None
        self._dataset: PDEDataset | None = None



        self._tabular_feature_names: tuple[str, ...] | None = None




        self._dataset_spatial_axes: tuple[str, ...] | None = None



    @staticmethod
    def _validate_pipeline_options(
        savgol_window: int,
        small_term_rtol: float,
    ) -> None:
        """Reject pipeline options outside their supported ranges."""
        if savgol_window < 0:
            raise ValueError(
                "savgol_window must be >= 0 (0 disables smoothing), "
                f"got {savgol_window}"
            )
        if not 0.0 <= small_term_rtol < 1.0:
            raise ValueError(
                "small_term_rtol must be in [0.0, 1.0) (0.0 disables the drop), "
                f"got {small_term_rtol}"
            )

    @staticmethod
    def _validate_checkpoint_params(
        checkpoint_dir: str | Path | None,
        checkpoint_every: Any,
        checkpoint_keep_last: int | None = None,
    ) -> None:
        """Validate the checkpoint parameters at construction.

        Receives the SENTINEL-bearing ``checkpoint_every`` so an explicit
        ``checkpoint_every=10`` (the literal default) without
        ``checkpoint_dir`` is also rejected — a silent no-op would be a
        bug-attractor. The ``>= 1`` range check fails here, at
        construction, rather than waiting for ``CheckpointCallback`` to
        re-validate at fit time.

        An empty-string ``checkpoint_dir`` is also rejected: ``""``
        is a common "disabled" sentinel in agent-generated configs, but
        ``Path("") == Path(".")`` would silently checkpoint into the CWD —
        the same silent-attractor the ``checkpoint_every`` orphan check
        guards against.

        ``checkpoint_keep_last`` (G2c retention): ``None`` = keep_all (the
        meaningful default, so NO ``_UNSET`` sentinel is needed). Passing it
        without ``checkpoint_dir`` is rejected (same silent-no-op rule as
        ``checkpoint_every``); a value ``< 1`` is rejected at construction.
        """
        if isinstance(checkpoint_dir, str) and checkpoint_dir == "":
            raise ValueError(
                "checkpoint_dir='' is not a valid directory (it would resolve "
                "to the current working directory). Pass a real path, or None "
                "to disable checkpointing."
            )
        if checkpoint_keep_last is not None and checkpoint_dir is None:
            raise ValueError(
                "checkpoint_keep_last was passed without checkpoint_dir; "
                "checkpointing is enabled by checkpoint_dir=..., so "
                "checkpoint_keep_last alone would be a silent no-op. "
                "Pass checkpoint_dir as well (or drop checkpoint_keep_last)."
            )



        if checkpoint_keep_last is not None and (
            type(checkpoint_keep_last) is not int or checkpoint_keep_last < 1
        ):
            raise ValueError(
                f"checkpoint_keep_last must be an int >= 1 or None, got "
                f"{checkpoint_keep_last!r}"
            )
        if checkpoint_every is _UNSET:
            return
        if checkpoint_dir is None:
            raise ValueError(
                "checkpoint_every was passed without checkpoint_dir; "
                "checkpointing is enabled by checkpoint_dir=..., so "
                "checkpoint_every alone would be a silent no-op. "
                "Pass checkpoint_dir as well (or drop checkpoint_every)."
            )
        if checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be >= 1, got {checkpoint_every}")

    @staticmethod
    def _validate_device(device: str | None) -> None:
        """Syntactically validate the ``device`` knob (None passes through).

        Only the SYNTAX is checked: a non-str is rejected, and a string that
        ``torch.device`` cannot parse raises ``ValueError``. Constructing
        ``"cuda"`` on a CUDA-less host is legal (so a plan can be built /
        validated anywhere); actual unavailability fails loud at fit time when
        a tensor ``.to(device)`` runs (GPU efficacy is validated per instrument).
        """
        if device is None:
            return
        if not isinstance(device, str):
            raise ValueError(
                f"device must be None or a torch device string; got {device!r}"
            )
        try:
            torch.device(device)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError(
                f"device must be None or a torch device string; got {device!r}"
            ) from exc

    @staticmethod
    def _validate_derivatives(derivatives: str) -> None:
        """Reject ``derivatives`` values outside the supported whitelist."""
        if derivatives not in derivative_providers():
            raise ValueError(
                f"Invalid derivatives='{derivatives}'. "
                f"Must be one of {sorted(derivative_providers())}."
            )

    @staticmethod
    def _check_kwarg_names(algorithm: str, kwargs: dict[str, Any]) -> None:
        """Reject kwarg NAMES this algorithm's config does not forward.

        The refusal of an unknown name lists the legal config kwargs and the
        ``kd.Model`` parameters the algorithm reads (``_facade_param_text``).
        When a name is a field of another algorithm's config, it also says how
        this algorithm picks its mode, if it has more than one
        (``_mode_selection_text``).

        Split from the value gate because the two run at different points in
        ``__init__``'s frozen validator order (freeze spec §2): names are
        checked before ``_validate_config_exclusivity`` so a typo outranks the
        config= conflict, values after it so ``config=`` plus a JSON-invalid
        value still reports the config conflict. Running the whole gate twice
        would recompute an invariant already established.

        No-op for an unregistered algorithm: ``_validate_algorithm_supported``
        owns that error, and pre-empting it here would change which exception a
        bad algorithm name raises.
        """
        if algorithm not in algorithm_names():
            return
        plugin_cls = plugin_class(algorithm)
        fields = _config_fields(algorithm)
        mapped = facade_mapped(algorithm)
        forwardable = fields - mapped.keys()
        unknown = set(kwargs) - forwardable - mapped.keys()
        if unknown:
            owners = {name: _config_field_owners(name) for name in sorted(unknown)}
            declared_elsewhere = {
                name: value for name, value in owners.items() if value
            }
            owner_text = (
                f" Declared by registered algorithm configs: {declared_elsewhere}."
                if declared_elsewhere
                else ""
            )
            mode_text = _mode_selection_text(algorithm) if declared_elsewhere else ""
            raise TypeError(
                f"Model(algorithm={algorithm!r}) fields={sorted(unknown)} are not "
                f"fields of {plugin_cls.config_cls.__name__}.{owner_text} Check "
                "kd.instrument_schemas() for legal names. Legal config kwargs "
                f"for this algorithm are {sorted(forwardable)}."
                f"{_facade_param_text(algorithm)}{mode_text}"
            )
        collision = set(kwargs) & mapped.keys()
        if collision:
            hints = ", ".join(
                f"{name} (use {mapped[name]}= instead)" for name in sorted(collision)
            )
            raise TypeError(
                f"Model(algorithm={algorithm!r}) fields={sorted(collision)} collide "
                f"with facade-owned parameters: {hints}."
            )

    @staticmethod
    def _normalize_kwarg_values(
        algorithm: str, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate JSON-native kwarg VALUES and coerce lists to containers.

        Names were already cleared by ``_check_kwarg_names`` earlier in
        ``__init__``.
        """
        if algorithm not in algorithm_names():
            return dict(kwargs)
        return normalize_config_kwargs(plugin_class(algorithm), algorithm, kwargs)

    @staticmethod
    def _validate_field_model(
        algorithm: str, kwargs: dict[str, Any], derivatives: str
    ) -> None:
        """Require ``derivatives='autograd'`` when SGA is given a ``field_model``.

        ``derivatives`` is an SGA parameter, so a field of the same name on
        another registered algorithm's config is an ordinary field.
        """
        if (
            algorithm == "sga"
            and kwargs.get("field_model") is not None
            and derivatives != "autograd"
        ):
            raise ValueError(
                "Pre-trained 'field_model' was provided but "
                "derivatives='finite_diff'. Set derivatives='autograd' to "
                "use the field model."
            )

    @staticmethod
    def _validate_config_exclusivity(
        config: object | None,
        algorithm: str,
        generations: Any,
        population: Any,
        depth: Any,
        width: Any,
        aic_ratio: Any,
        derivatives: Any,
        seed: Any,
        kwargs: dict[str, Any],
    ) -> None:
        """Reject mixing ``config=`` with overlapping algorithm parameters.

        Receives the SENTINEL-bearing values from ``__init__`` so that
        ``Model(config=cfg, population=20)`` (where 20 happens to equal the
        default) is rejected — the user-set check uses ``is _UNSET`` rather
        than equality to the default value.

        ``generations`` is rejected only for the algorithms whose facade
        ``generations`` maps INTO a config field (``_GENERATIONS_INTO_CONFIG``,
        i.e. pysr's ``niterations``): there the same quantity would be stated
        twice and one statement would have to win silently. Everywhere else
        ``generations`` drives the runner loop, reaches no config field, and
        stays legal alongside ``config=``.
        """
        if config is None:
            return
        if (
            algorithm == "sga"
            and isinstance(config, SGAConfig)
            and derivatives is not _UNSET
            and config.use_autograd != (derivatives == "autograd")
        ):
            raise ValueError(
                "derivatives conflicts with SGAConfig.use_autograd; set "
                "use_autograd=True with derivatives='autograd', or "
                "use_autograd=False with a non-surrogate provider"
            )
        overrides: list[str] = []
        if generations is not _UNSET and algorithm in _GENERATIONS_INTO_CONFIG:
            overrides.append("generations")
        if population is not _UNSET:
            overrides.append("population")
        if depth is not _UNSET:
            overrides.append("depth")
        if width is not _UNSET:
            overrides.append("width")
        if aic_ratio is not _UNSET:
            overrides.append("aic_ratio")
        if seed is not _UNSET:
            overrides.append("seed")
        if kwargs:
            overrides.append(f"kwargs={sorted(kwargs)}")
        if overrides:
            raise ValueError(
                f"Cannot pass both 'config=' and algorithm-specific "
                f"parameters: {overrides}. When 'config' is provided, use "
                f"it as the single source of plugin settings; only "
                f"'generations' (refused too for pysr, where it maps into the "
                f"config's own 'niterations'), 'verbose', 'callbacks', "
                f"'checkpoint_dir'/'checkpoint_every' ('surrogate_model' "
                f"for DLGA, 'provider' for llm4ed) remain effective on the "
                f"facade."
            )

    @staticmethod
    def _validate_algorithm_arg_exclusivity(
        algorithm: str,
        *,
        surrogate_model: torch.nn.Module | StoredSurrogate | str | Path | None,
        provider: LLMProvider | None,
        population: Any,
        depth: Any,
        width: Any,
        aic_ratio: Any,
        derivatives: Any,
    ) -> None:
        """Reject algorithm-incompatible parameter combinations at construction.

        - ``surrogate_model`` and ``provider`` reach a plugin only when its
          class declares them in ``constructor_kwargs`` (dlga takes
          ``surrogate_model``, llm4ed an injected LLMProvider as
          ``provider``). On any other algorithm the argument would be
          silently dropped, so raise instead of accepting a no-op argument.

        - non-SGA algorithms still reject the dedicated SGA facade parameters
          (``population``, ``depth``, ``width``, ``aic_ratio``). Algorithm config
          fields travel through the generic kwargs path and are validated separately.
        """
        plugin_cls = plugin_class(algorithm)
        for argument, value in (
            ("surrogate_model", surrogate_model),
            ("provider", provider),
        ):
            if value is None or argument in plugin_cls.constructor_kwargs:
                continue
            takers = [
                name
                for name in algorithm_names()
                if argument in plugin_class(name).constructor_kwargs
            ]
            hint = (
                " For SGA opt-in autograd derivatives use "
                "``derivatives='autograd'`` instead."
                if argument == "surrogate_model"
                else ""
            )
            raise TypeError(
                f"Model(algorithm={algorithm!r}, {argument}=...) is not "
                f"supported: {plugin_cls.__name__} does not declare "
                f"``{argument}`` in its constructor_kwargs, so it would never "
                f"receive it. Algorithms that take it: {takers}.{hint}"
            )
        if derivatives is not _UNSET and not any(
            mode.derivative_service == "platform"
            for mode in plugin_cls.descriptor.modes
        ):
            raise TypeError(
                f"Model(algorithm={algorithm!r}, derivatives=...) is not supported: "
                f"{plugin_cls.config_cls.__name__} has no platform derivative mode"
            )
        Model._reject_sga_only_params_for_non_sga(
            algorithm,
            population=population,
            depth=depth,
            width=width,
            aic_ratio=aic_ratio,
        )

    @staticmethod
    def _reject_sga_only_params_for_non_sga(
        algorithm: str,
        *,
        population: Any,
        depth: Any,
        width: Any,
        aic_ratio: Any,
    ) -> None:
        """Raise if SGA-only facade params ride a non-SGA algorithm path.

        The individual SGA facade knobs
        (``population``/``depth``/``width``/``aic_ratio``)
        would otherwise be silently dropped on other algorithms. The error
        names the offending params and the selected config class. No-op for
        ``sga``, whose knobs they are.
        """


        if algorithm == "sga":
            return
        config_class = plugin_class(algorithm).config_cls.__name__
        sga_only_set: list[str] = []
        if population is not _UNSET:
            sga_only_set.append("population")
        if depth is not _UNSET:
            sga_only_set.append("depth")
        if width is not _UNSET:
            sga_only_set.append("width")
        if aic_ratio is not _UNSET:
            sga_only_set.append("aic_ratio")
        if sga_only_set:
            raise TypeError(
                f"Model(algorithm={algorithm!r}, ...): the following SGA-only "
                f"parameters cannot be passed alongside {algorithm}: "
                f"{sorted(set(sga_only_set))}. Set {algorithm}'s own fields by "
                f"name as kwargs (see kd.instrument_schemas()), or pass "
                f"``config={config_class}(...)`` instead."
            )

    @staticmethod
    def _validate_discover_config_facade_compat(
        algorithm: str,
        config: object | None,
        generations: int,
    ) -> None:
        """Warn about a ``config=DiscoverConfig(...)`` field the facade does not read.

        The facade drives the search loop via ``generations`` and single-steps
        DISCOVER's engine through ExperimentRunner; it never runs the
        standalone loop. Which fields that leaves unread depends on ``pinn``;
        see ``_warn_discover_config_facade_compat``. The kwargs route has no
        effective config until ``fit``, and warns there
        (``_build_discover_config``).
        """
        if algorithm == "discover" and isinstance(config, DiscoverConfig):
            Model._warn_discover_config_facade_compat(config, generations)

    @staticmethod
    def _warn_discover_config_facade_compat(
        config: DiscoverConfig, generations: int
    ) -> None:
        """Warn after a valid effective Discover config has been constructed.

        Without ``pinn`` (MODE1) ``n_iterations`` and the stability fields have
        no effect. With ``pinn`` they do: ``n_iterations`` is the generation
        the first PINN phase follows, and stability selection runs on the
        final cycle. There ``n_cycles`` is the unread field, and a run that
        starts fresh with its first PINN phase placed at or after the last
        generation has none. The warning speaks about a fresh start only: a
        resumed run counts generations across its segments, and ``Model`` does
        not know at construction whether ``fit`` will resume.
        """
        if config.pinn is not None:
            if config.pinn.n_cycles != DEFAULT_PINN_N_CYCLES:
                warnings.warn(
                    f"Model(algorithm='discover'): pinn.n_cycles="
                    f"{config.pinn.n_cycles} is not read under the facade. "
                    "Model(generations=...) is the total number of search "
                    "generations; a PINN phase follows generation n_iterations "
                    "and then every cycle_n_iterations generations.",
                    stacklevel=3,
                )
            if generations <= config.n_iterations:
                warnings.warn(
                    f"Model(algorithm='discover'): a run that starts fresh "
                    f"has no PINN phase, because generations={generations} "
                    f"does not exceed n_iterations={config.n_iterations} and "
                    "the first PINN phase follows generation n_iterations. "
                    "The network is pretrained and the search runs on its "
                    "derivatives without retraining it. Set n_iterations "
                    "below generations to place PINN phases. This does not "
                    "hold for a resumed run, which counts generations across "
                    "its segments.",
                    stacklevel=3,
                )
            return
        ignored: list[str] = []
        if config.n_iterations != DEFAULT_N_ITERATIONS:
            ignored.append(
                f"n_iterations={config.n_iterations} (the facade sets search "
                "length via Model(generations=...))"
            )
        if (
            config.stability_selection != DEFAULT_STABILITY_SELECTION
            or config.stability_queue_capacity != DEFAULT_STABILITY_QUEUE_CAPACITY
        ):
            ignored.append(
                "stability_selection / stability_queue_capacity (stability "
                "selection runs only with pinn set)"
            )
        if ignored:
            warnings.warn(
                "Model(algorithm='discover'): these "
                f"fields have no effect under the facade and are ignored: "
                f"{ignored}.",
                stacklevel=3,
            )

    @staticmethod
    def _validate_callbacks(callbacks: list[RunnerCallback] | None) -> None:
        """Reject callbacks that are not ``RunnerCallback`` instances.

        Catches the misuse early at construction time instead of crashing
        mid-fit with an opaque ``AttributeError`` from inside the runner.
        """
        if callbacks is None:
            return
        for i, cb in enumerate(callbacks):
            if not isinstance(cb, RunnerCallback):
                raise TypeError(
                    f"callbacks[{i}] is not a RunnerCallback (got {type(cb).__name__})"
                )

    @staticmethod
    def _validate_algorithm_supported(algorithm: str) -> None:
        """Reject unsupported algorithm names at construction time.

        The fit-time loop also re-checks ``self.algorithm`` (which can be
        mutated post-construction), so this guard is the fast-fail leg of
        defense-in-depth. The check is case-sensitive against the registered
        names because plugin dispatch, recorder field labelling, and
        score-label lookup are all lowercase-keyed, and we prefer a clear
        "not supported" error over silently coercing ``"DISCOVER"`` to
        ``"discover"`` (silent normalization is the kind of magic that bites
        future readers).
        """
        if algorithm not in algorithm_names():
            raise NotImplementedError(
                f"Algorithm '{algorithm}' is not implemented. "
                f"Supported algorithms: {list(algorithm_names())}"
            )

    @staticmethod
    def _warn_if_generations_unused(algorithm: str, generations: Any) -> None:
        """Warn when an EXPLICIT ``generations`` reaches no knob of ``algorithm``.

        A one-shot plugin runs exactly one runner iteration, so ``generations``
        only means something if the facade routes it into the plugin's own
        config (PySR's GP ``niterations``). For a one-shot plugin outside
        ``_GENERATIONS_INTO_CONFIG`` the value is a pure no-op, which is the
        silent drop every other facade parameter is guarded against. It warns
        rather than raises because the drop is harmless to the science: the run
        is correct, only the user's iteration budget is imaginary.

        Receives the SENTINEL-bearing value: an omitted ``generations`` carries
        no user intent, so only an explicit one is worth a warning.
        """
        if generations is _UNSET or algorithm in _GENERATIONS_INTO_CONFIG:
            return
        plugin_cls = plugin_class(algorithm)
        if not plugin_cls.one_shot:
            return
        config_name = plugin_cls.config_cls.__name__
        warnings.warn(
            f"generations={generations} has no effect for "
            f"algorithm='{algorithm}': it runs a single one-shot solve. "
            f"Set its native iteration cap through config={config_name}(...).",
            UserWarning,
            stacklevel=3,
        )

    @staticmethod
    def _validate_early_stopping_direction(
        callbacks: list[RunnerCallback] | None,
        algorithm: str,
    ) -> None:
        """Reject an EarlyStoppingCallback whose mode opposes the algorithm.

        SGA/DLGA minimize (AIC / GA fitness) -> mode must be ``"min"``;
        DISCOVER maximizes a reward -> mode must be ``"max"``. A mismatched
        mode makes the patience counter treat real improvements as
        regressions, so early stopping fires prematurely (or never resets).
        The original guard only rejected discover+min, letting sga/dlga+max
        pass silently; this checks both directions symmetrically.

        The required mode is the plugin class's ``ScoreContract``
        ``score_direction`` declaration (read from the algorithm registry, as
        no plugin instance exists yet at construction time), replacing the old
        hand-maintained ``_EARLY_STOP_MODE_BY_ALGORITHM`` table.
        """
        if callbacks is None:
            return
        required = plugin_class(algorithm).score_direction
        direction = "minimizes" if required == "min" else "maximizes"
        for cb in callbacks:
            if isinstance(cb, EarlyStoppingCallback) and cb.mode != required:
                raise TypeError(
                    f"EarlyStoppingCallback(mode={cb.mode!r}) is incompatible "
                    f"with algorithm={algorithm!r} which {direction} its score; "
                    f"use mode={required!r}. A mismatched mode treats real "
                    f"improvements as regressions and triggers early stopping "
                    f"prematurely."
                )

    @staticmethod
    def _reject_early_stopping_with_pinn(
        algorithm: str,
        config: object | None,
        kwargs: dict[str, Any],
        callbacks: list[RunnerCallback] | None,
    ) -> None:
        """Reject an EarlyStoppingCallback on a DISCOVER fit with ``pinn`` set.

        Every PINN phase rebuilds the evaluator from the retrained network, so
        rewards before and after a phase are on different scales, while the
        callback takes its reference score once, when the run starts. Checked
        on both input routes: ``config=DiscoverConfig(pinn=...)`` and the
        ``pinn=`` kwarg, which is a ``PINNConfig`` or ``None`` by now.
        """
        if algorithm != "discover" or callbacks is None:
            return
        pinn = config.pinn if isinstance(config, DiscoverConfig) else kwargs.get("pinn")
        if pinn is None:
            return
        if any(isinstance(cb, EarlyStoppingCallback) for cb in callbacks):
            raise TypeError(
                "EarlyStoppingCallback cannot be combined with "
                "Model(algorithm='discover') when pinn is set: each PINN phase "
                "rebuilds the evaluator and changes the reward scale, and the "
                "callback compares scores across phases. Drop the callback, or "
                "drop pinn."
            )



    def train_surrogate(
        self,
        dataset: PDEDataset | TabularDataset,
        *,
        save_to: str | Path | None = None,
    ) -> tuple[torch.nn.Module, TrainingResult]:
        """Train this instrument's derivative surrogate without running a search.

        The plugin is built exactly as ``fit`` builds it (same config
        resolution, same ``device``), and its ``train_surrogate`` face
        (``kd.search.SurrogateTrainer``) does the training, so the returned
        module is the one a ``fit`` under this configuration would have
        trained itself. Which constructor parameters shape the surrogate is
        the schema's ``surrogate_fields`` (plus ``seed``, and
        ``savgol_window``, which smooths the training data as in ``fit``);
        the rest of the configuration does not enter the network.

        For a ``surrogate_model`` artifact channel (including dlga), ``save_to``
        writes the trained network as a stored surrogate
        (``kd.search.save_dlga_surrogate``): a ``kd-surrogate-v1`` file whose
        identity names the (smoothed) dataset and the surrogate configuration,
        which a later ``Model(algorithm="dlga", surrogate_model=<that path>)``
        verifies against its own dataset before it searches. For sga, save
        the module with ``kd.models.save_field_model`` and hand a later
        ``Model(derivatives="autograd", field_model=load_field_model(path))``
        the module; its ``field_model`` takes no stored entry, so ``save_to``
        is refused there rather than writing a file nothing can verify.

        Returns:
            ``(module, training_result)``; the module is not installed on
            this facade.

        Raises:
            NotImplementedError: The instrument accepts no injected surrogate
                (empty ``config_artifact_keys``), so it trains none; or the
                dataset's (topology, lhs_order) is one the instrument cannot
                fit -- the same gate ``fit`` runs before its platform build,
                with the same message.
            TypeError: A tabular dataset (scalar regression has no field
                surrogate).
            ValueError: This facade already holds an injected model
                (``field_model`` / ``surrogate_model``); training here would
                retrain and silently discard it. Also sga under the default
                ``derivatives="finite_diff"``, which never consults a
                surrogate, and ``save_to`` without the stored-surrogate
                artifact channel.
        """
        plugin_cls = plugin_class(self.algorithm)
        if not plugin_cls.descriptor.config_artifact_keys:
            raise NotImplementedError(
                f"Model(algorithm={self.algorithm!r}).train_surrogate: this "
                "instrument accepts no injected surrogate and trains none; "
                "instruments with a non-empty config_artifact_keys do "
                "(see kd.instrument_schemas())."
            )
        if isinstance(dataset, TabularDataset):
            raise TypeError(
                "train_surrogate takes a gridded PDEDataset; a TabularDataset "
                "(scalar regression) has no field surrogate to train."
            )
        stored = "surrogate_model" in plugin_cls.descriptor.config_artifact_keys
        if save_to is not None and not stored:
            raise ValueError(
                f"Model(algorithm={self.algorithm!r}).train_surrogate(save_to=) "
                "requires the surrogate_model artifact channel to take a stored "
                "surrogate back; save this instrument's module with "
                "kd.models.save_field_model."
            )
        self._dataset_spatial_axes = tuple(dataset.spatial_axes)
        plugin, _ = self._build_plugin()






        trainer = cast("SurrogateTrainer", plugin)
        injected = trainer.artifacts
        if injected:
            keys = ", ".join(sorted(injected))
            raise ValueError(
                f"Model(algorithm={self.algorithm!r}) already holds an injected "
                f"surrogate ({keys}); train_surrogate would retrain and discard "
                f"it. Construct a Model without {keys} to train a fresh one."
            )





        self._check_dataset_supported(
            dataset, resolve_derivative_requirements(plugin), plugin
        )
        if self.savgol_window > 0:
            dataset = savgol_smooth(dataset, self.savgol_window)
        if stored:


            return cast("StoredSurrogateTrainer", plugin).train_surrogate(
                dataset, device=self.device, save_to=save_to
            )
        return trainer.train_surrogate(_dataset_on_device(dataset, self.device))

    def save_surrogate(self, path: str | Path) -> TrainingResult | None:
        """Write the DLGA network the last fit trained or restored.

        The file is a ``kd-surrogate-v1`` stored surrogate
        (``kd.search.save_dlga_surrogate``) whose identity is the network's own
        training: the dataset the fit searched (after smoothing), the surrogate
        configuration, and the seed it was trained with. After a
        ``reseed=True`` branch that is the seed of the run that trained the
        network, not the branch's. A network the fit's ``max_seconds`` cut
        short carries ``"stopped_at_deadline": true`` in its identity, so
        ``kd.search.load_dlga_surrogate`` and a ``surrogate_model`` injection
        refuse it as the training of its configuration;
        ``kd.models.load_stored_surrogate`` still reads it. This is the
        sibling of ``train_surrogate(save_to=)``: that one trains a network,
        this one saves the network a fit already has. It works after a fit
        whose search raised once ``prepare()`` had installed the network.

        Returns:
            The ``TrainingResult`` of the fit's own training of the network,
            or None when the fit restored it from its checkpoint
            (``resume_from``).

        Raises:
            ValueError: The instrument is not dlga; the fit was given its
                surrogate (``surrogate_model``), which is stored already; or
                the last fit holds no network it trained or restored (it never
                reached ``prepare()``, or it resumed a checkpoint written
                before kd archived how its network was trained).
        """
        if self.algorithm != "dlga":
            raise ValueError(
                f"Model(algorithm={self.algorithm!r}).save_surrogate is dlga-only: "
                "only dlga's surrogate_model takes a stored surrogate back."
            )
        plugin = cast("DLGAPlugin | None", self._algorithm)
        if plugin is not None and plugin.artifacts:
            raise ValueError(
                "this fit was given its surrogate (surrogate_model); that file "
                "is stored already and is not a network this fit trained."
            )
        trained = None if plugin is None else plugin.trained_surrogate
        if trained is None:
            raise ValueError(
                "the last fit holds no network it trained or restored: it "
                "stopped before prepare(), or it resumed a checkpoint written "
                "before kd archived how its network was trained."
            )

        assert self._dataset is not None
        save_dlga_surrogate(
            trained.module,
            path,
            dataset=self._dataset,
            config=trained.config,
            stopped_at_deadline=trained.stopped_at_deadline,
        )
        return trained.training

    def fit(
        self,
        dataset: PDEDataset | TabularDataset,
        resume_from: str | Path | None = None,
        *,
        sketch: Sketch | SketchSpec | None = None,
        reseed: bool = False,
        verify: VerifyPolicy | None = None,
        max_seconds: float | None = None,
    ) -> Model:
        """Run the search and populate post-fit attributes.

        Recording: a fit writes NO run record and NO catalog row
        (``checkpoint_dir`` persists resume state and ``phases_path`` phase
        lines; neither is a record). The run stays in memory behind
        ``result_``, the public ``ExperimentResult`` accessor. Two public paths
        put it on disk:

        - ``kd.harness.run_episode(entry=..., entry_index=..., dataset=...,
          run_dir=...)`` creates and seals the run directory itself, at the
          cost of building a ``PlanEntry`` first. It appends no catalog row;
          only ``run_plan`` does that automatically.
        - The ``kd.search`` recipe below, wrapped around this facade::

              from datetime import datetime, timezone

              import kd
              from kd.search import (
                  CATALOG_FILENAME,
                  DEFAULT_RUNS_ROOT,
                  append_catalog_row,
                  catalog_row_from_result,
                  create_run_dir,
                  finalize_run_dir,
                  new_run_id,
              )

              run_id = new_run_id("pysindy")
              paths = create_run_dir(DEFAULT_RUNS_ROOT / run_id)
              model = kd.Model(algorithm="pysindy", seed=42)
              model.fit(kd.load_burgers())
              finalize_run_dir(paths, model.result_, run_id=run_id,
                               instrument="pysindy", status="completed")
              append_catalog_row(
                  DEFAULT_RUNS_ROOT / CATALOG_FILENAME,
                  catalog_row_from_result(
                      model.result_, run_id=run_id,
                      created_at=datetime.now(timezone.utc).isoformat(),
                      instrument="pysindy", status="completed",
                      run_dir=run_id, seed=42),
              )

          It leaves ``manifest.json`` / ``record.json`` / ``recorder.json`` in
          the run directory plus one catalog row. Three edges: ``status`` is a
          closed vocabulary (``completed`` / ``no_record`` / ``raised``, any
          other value raises); ``create_run_dir`` takes the run's OWN
          directory (``DEFAULT_RUNS_ROOT / run_id``), not the runs root, and
          refuses a non-empty one; and every path column in a row is stored
          relative to the CATALOG FILE, which is why ``run_dir`` here is the
          bare ``run_id`` and not the path ``create_run_dir`` was handed. That
          keeps the runs tree relocatable as a unit, and a reader resolves a
          row with ``catalog_path.parent / row["run_dir"]``.

          ``new_run_id`` is what mints an id;
          ``run_id_of_run_dir`` only reads one back out of a finalized
          directory, returning ``None`` where there is no manifest.

        Args:
            dataset: A PDE dataset or public ``X -> y`` regression table.
            resume_from: Optional path to a checkpoint file written by a
                previous run (``checkpoint_*.pt``). The checkpoint restores
                **search state** (population / controller weights / best);
                generations, algorithm settings and seed come from THIS Model.
                The checkpoint's algorithm must match this Model's (legacy
                checkpoints without the recorded name load unchecked).

                Resume is tier-gated (G2b) against a ``kd-config-v1`` config
                snapshot the checkpoint now carries. Each config field has a
                resume tier and a changed field is handled by its tier:

                - ``resume_safe`` fields (e.g. SGA ``population`` / DISCOVER
                  ``entropy_weight``) may change and the NEW value takes effect.
                - ``init_only`` fields raise ``ValueError`` naming the field(s):
                  they are only settable on a fresh fit (drop ``resume_from``).
                - ``identity_breaking`` fields (a science-identity change:
                  catalog / derivative semantics) raise ``ValueError`` pointing
                  at a new lineage — a fresh fit in a NEW checkpoint directory;
                  the checkpoint cannot be resumed under the changed config.

                A field left at its default takes THIS version's default, so a
                default that moved since the checkpoint was written is a change
                like any other. The KD version that wrote the checkpoint always
                resumes it with the original arguments; this version does if it
                accepts every stored value when they are passed.

                An injected model (SGA ``field_model`` / DLGA ``surrogate_model``)
                is content-hashed for its resume identity AS SUPPLIED, before any
                in-place data alignment; supply the same dtype as the original run
                (DLGA aligns to the data's float64 by default) or the byte-same
                model is rejected as a new lineage.

                Because ``generations`` maps into ``max_iterations`` (not the
                config) for every iterative plugin, "resume with more
                generations" keeps working. For PySR it maps into
                ``niterations`` instead — a ``resume_safe`` knob, so it may
                change and the resumed segment runs that many further PySR
                iterations from the archived populations. Only PySINDy is the
                exception: ``generations`` reaches no knob at all (accepted but
                inert, warned at construction), so a controller must
                special-case it (no "add more generations" action for
                pysindy).

                A checkpoint written under a DIFFERENT kd config schema (a field
                was added or removed since it was written) is fail-closed: the
                diff sees the field on only one side and raises; the remedy is a
                fresh fit / new lineage, not a field revert (there is no value to
                revert to). If THIS Model's config cannot be canonicalized, the
                guard raises ``ValueError`` (``ConfigCanonicalizationError``)
                before the expensive component build.

                Legacy checkpoints predating the snapshot key carry no config
                and load unchecked (the tier gate is skipped) for a built-in
                algorithm. A checkpoint of an algorithm registered by an
                extension or in the running process that carries no origin
                (no snapshot, or a snapshot without the ``extension`` key) is
                refused as an identity-breaking change of ``extension``.
                Iteration numbering restarts at 0. A ``checkpoint_dir`` is now a
                manifest-managed evidence directory (``manifest.json``,
                ``kd-ckptman-v1``) that refuses reuse: a fit pointing
                ``checkpoint_dir`` at a non-empty directory fails loud with a
                ``CheckpointManifestError`` (a ``ValueError``), so each run uses
                a FRESH directory. Each run's final manifest entry records a
                ``final_status`` (``completed`` vs ``crashed``), so a
                ``checkpoint_final.pt`` written by the runner's finally-block on a
                CRASH is distinguishable from a clean final and cannot
                masquerade as a good resume point; and because reuse is refused
                there is no prior good final in the same directory for a failed
                resume to clobber. ``final_status`` qualifies the CHECKPOINT
                only, not the segment: the flag wraps just the iteration loop, so
                a post-loop raise (result building) can leave ``fit()`` raising
                while the final entry reads ``completed``. Whether ``fit()``
                raised is the segment verdict; ``final_status`` is only the
                checkpoint's own qualifier. When ``resume_from`` lives in a
                manifest-managed directory it must be listed in that manifest (a
                controller selects checkpoints ONLY via the manifest, else
                ``CheckpointManifestError``); a directory with no
                ``manifest.json`` (legacy / pre-G2c) resumes exactly as before.
                A *structural* config change on a LEGACY checkpoint (e.g. a
                DISCOVER controller ``num_layers`` / hidden size differing from
                the checkpoint) still raises ``RuntimeError`` from the state_dict
                load — but for a modern (snapshot-bearing) checkpoint that field
                is ``init_only``, so the tier gate rejects it with a named
                ``ValueError`` first. Cross-DATA resume re-prices the best-score
                gate onto the new data for DISCOVER only; SGA/DLGA keep the
                restored best as their ratchet baseline.
            sketch: Optional semantic search-space contract for this fit,
                built with ``kd.Sketch``: pinned terms are deducted from the
                regression target and restored with their exact coefficients,
                and the run's result carries a sound ``SketchOutcome``
                (``result_.sketch_outcome``) whose ``solution`` is only filled
                when the discovered law satisfies every sketch clause AND fits
                the data within ``verify`` (see below). A shorthand
                ``kd.SketchSpec`` is resolved against this fit's dataset
                (``spec.resolve(dataset)``) before anything else reads it; the
                complete Sketch is part of the run's scientific identity
                (RunSpec / checkpoint / resume), so resuming with the typed
                Sketch a shorthand resolved to is the same question.
            reseed: Turn the resume into a BRANCH (K4). A plain resume keeps
                the checkpoint's random streams and continues one trajectory;
                ``reseed=True`` keeps the restored search state (population /
                controller weights / best) but re-derives the random streams
                from THIS Model's seed the way a cold start would, so two
                branches off one checkpoint explore differently. The new seed
                travels through the ordinary seed channel (``Model(seed=...)``
                / ``config.seed``); this flag only declares the intent, and
                branching to the SAME seed is legal — it re-throws the stream
                from that seed rather than replaying the archived one (how
                tightly a seed pins a run is the instrument's own property;
                PySR's is statistical under its defaults, see ``PySRConfig``).
                Requires ``resume_from``, and only for an algorithm whose
                declaration says it can branch (``segmentation.reseed`` on
                the instrument schema: every instrument except pysindy today,
                whose one-shot fit archives a conclusion rather than search
                progress). Both refusals are ``ValueError`` raised before any
                expensive build. With ``reseed=True`` a changed ``seed`` is the
                one config difference the resume gate accepts; every other field
                keeps its tier.
            verify: Residual gate the sketch exit judges the lifted law with.
                ``None`` resolves to ``kd.SKETCH_EXIT_VERIFY``
                (``nmse_max=0.05``), so a sketch fit certifies only a law that
                also fits the data on the platform's own footing; a law that
                honours every clause and misses the data leaves ``solution``
                empty and publishes the measured report plus the reason.
                Passing ``kd.VerifyPolicy()`` is the auditable opt-out: it
                carries no ``nmse_max``, so the residual threshold alone is
                dropped and the report stays report-only; an unavailable
                verification still withholds the solution. The sketch sidecar
                records the relaxed policy it was certified under. The
                policy is a judgement parameter, not a search one — it stays
                out of the run's identity, so it is not a resume difference.
                Illegal without ``sketch``: a sketch-less fit has no exit to
                gate.
            max_seconds: Optional wall-clock budget for the whole fit, in
                seconds, positive and finite. The clock starts when ``fit``
                is called, so Savitzky-Golay smoothing, the checkpoint
                fingerprint, the plugin and component build (DLGA's surrogate
                training) and ``prepare()`` (SGA's autograd surrogate,
                EqGPT's steady surrogate) all come out of it, not only the
                search. The search stops at the first iteration boundary
                after the budget is spent (``generations`` still caps it,
                whichever comes first), and those three surrogate trainings
                stop at the first epoch or iteration boundary after it (their
                first one always runs). A budget already spent when the search
                starts still runs one iteration, so the fit returns a sealed
                record. The record's cost carries the budget
                (``cost.max_seconds``) and the reason the search stopped
                (``cost.stop_reason``: ``"wall_clock_budget_before_search"``
                or ``"wall_clock_budget"`` when the budget ended it); a cut
                DLGA training also shows as ``stopped_at_deadline`` on the
                ``TrainingResult`` that ``save_surrogate`` returns, and every
                cut is logged. The budget is a run condition, not part of
                the run's identity: it enters neither ``run_spec`` nor the
                resume checks. It is a soft limit: an iteration in flight
                completes, PySR receives it as its own time limit, and these
                stages run to their end regardless: DISCOVER's pretraining,
                the PINN phase a resumed DISCOVER run owes at ``prepare()``,
                an LLM4ED request already sent, and PySINDy's one-shot fit.
                For a hard limit, run the fit in a process supervised by
                ``kd.harness.ProcessSupervisor``.

        Returns:
            ``self`` for sklearn-style chaining.

        Raises:
            NotImplementedError: If ``algorithm`` is not supported.
            TypeError: If ``sketch`` is not a ``Sketch``, a ``SketchSpec`` or
                ``None``.
            ValueError: If ``sketch`` uses a clause the algorithm's capability
                declaration does not support, is an evolution sketch on a
                table or an order-0 (table) sketch on evolution data,
                or declares an LHS differing from the dataset's resolved LHS,
                or if a ``SketchSpec`` does not resolve on the dataset;
                or if the dataset is missing the required LHS field
                or axis; or if ``resume_from`` is not a kd checkpoint payload
                / has a mismatched version or algorithm / is a corrupt or
                truncated file; or if a resumed config changes an
                ``init_only`` / ``identity_breaking`` field, carries a foreign
                config-canon scheme, or THIS Model's config cannot be
                canonicalized (G2b resume guard); or if ``checkpoint_dir`` /
                ``resume_from`` lives in a manifest-managed directory that is
                torn or that does not list the resumed file
                (``CheckpointManifestError``, a ``ValueError``); or if
                ``reseed=True`` without ``resume_from`` / for an algorithm
                declaring no branch support; or if ``resume_from`` records a
                dataset fingerprint differing from this fit's dataset (K4); or
                if ``verify`` is given without a ``sketch``; or if
                ``max_seconds`` is not positive and finite (refused before any
                other stage runs).
            FileNotFoundError: If ``resume_from`` does not exist.
            IsADirectoryError: If ``resume_from`` points at a directory.
            RuntimeError: If a LEGACY ``resume_from`` (no config snapshot) was
                written by a structurally different config (state_dict shape
                mismatch on restore); a snapshot-bearing checkpoint hits the
                ``ValueError`` tier gate first.
        """



        phase_writer = (
            PhaseWriter(self.phases_path) if self.phases_path is not None else None
        )
        try:
            return self._run_fit(
                dataset,
                resume_from,
                sketch=sketch,
                reseed=reseed,
                verify=verify,
                max_seconds=max_seconds,
                phase_writer=phase_writer,
            )
        except BaseException as exc:




            if phase_writer is not None and phase_writer.last_phase is not None:
                try:
                    phase_writer.write_failure(exc)
                except IterationEventSinkError:



                    logger.exception(
                        "could not record the failed fit in %s", self.phases_path
                    )
            raise

    def _run_fit(
        self,
        dataset: PDEDataset | TabularDataset,
        resume_from: str | Path | None,
        *,
        sketch: Sketch | SketchSpec | None,
        reseed: bool,
        verify: VerifyPolicy | None,
        max_seconds: float | None,
        phase_writer: PhaseWriter | None,
    ) -> Model:
        """Run one fit; ``fit`` owns the contract and records a failure."""







        fit_started = time.perf_counter()


        self._fitted = False
        self._result = None
        self._resolved_config = None
        self._denoising = None
        self._algorithm = None
        self._dataset = None
        self._tabular_feature_names = None
        self._dataset_spatial_axes = None


        budget = (
            None
            if max_seconds is None
            else WallClockBudgetCallback(max_seconds, started_at=fit_started)
        )

        if isinstance(dataset, TrajectorySet):
            raise TypeError(
                "Model.fit takes a PDEDataset or a TabularDataset, not a "
                "TrajectorySet: build one target state's regression table with "
                "kd.data.trajectories_to_tabular(trajectories, target_state) "
                "and fit that"
            )
        if isinstance(dataset, TabularDataset):
            dataset = dataset_from_tabular(dataset)
        if dataset.topology is DataTopology.TABULAR:
            fields = dataset.fields or {}
            self._tabular_feature_names = tuple(
                name for name in fields if name != dataset.lhs_field
            )
        else:
            self._dataset_spatial_axes = tuple(dataset.spatial_axes)

        self._validate_algorithm_supported(self.algorithm)
        given = self._config_override
        if given is None:
            given = SimpleNamespace(**self._extra_kwargs)
        for name, shown in self._budget_defaults.items():
            if getattr(self, name) == shown:
                value = _default_budget(name, self.algorithm, dataset.topology, given)
                setattr(self, name, value)
                self._budget_defaults[name] = value





        if reseed:
            if resume_from is None:
                raise ValueError(
                    "reseed=True requires resume_from: a branch re-derives the "
                    "random streams of a RESTORED search, so there is nothing "
                    "to branch from on a fresh fit."
                )
            segmentation = plugin_class(self.algorithm).descriptor.segmentation
            if not segmentation.reseed:
                raise ValueError(
                    f"algorithm {self.algorithm!r} does not support reseed: its "
                    "capability declaration says segmentation.reseed=False "
                    f"(archive={segmentation.archive!r}). Drop reseed=True, or "
                    "run a fresh fit with the new seed."
                )

        if self.savgol_window > 0:
            dataset = savgol_smooth(dataset, self.savgol_window)










        dataset_fingerprint: str | None = None
        dataset_guard: Callable[[object], None] | None = None
        writes_checkpoint = self.checkpoint_dir is not None or any(
            isinstance(cb, CheckpointCallback) for cb in self._user_callbacks or []
        )
        if writes_checkpoint or resume_from is not None:
            dataset_fingerprint = compute_dataset_fingerprint(dataset)
            dataset_guard = functools.partial(
                _check_resume_dataset,
                live_fingerprint=dataset_fingerprint,
                dataset_name=dataset.name,
            )




        if verify is not None and sketch is None:
            raise ValueError(
                "verify requires a sketch: there is no sketch exit to gate"
            )

        task: DiscoveryTask | None = None
        if sketch is not None:
            from kd.core.platform.builder import resolve_lhs_defaults
            from kd.search.descriptor import assert_sketch_supported

            if not isinstance(sketch, Sketch | SketchSpec):
                raise TypeError(
                    "sketch must be a Sketch, a SketchSpec or None, got "
                    f"{type(sketch).__name__}"
                )
            dataset = resolve_lhs_defaults(dataset)



            if isinstance(sketch, SketchSpec):
                sketch = sketch.resolve(dataset)
            if (sketch.lhs_spec.order == 0) != (dataset.lhs_order == 0):
                raise ValueError(
                    "an evolution sketch needs evolution data and an order-0 "
                    "sketch needs a table: sketch LHS order "
                    f"{sketch.lhs_spec.order}, dataset LHS order {dataset.lhs_order}"
                )
            plugin_cls = plugin_class(self.algorithm)






            override = self._config_override
            assert_sketch_supported(
                plugin_cls.descriptor,
                sketch,
                algorithm=self.algorithm,
                sketch_lower_owner=plugin_cls.sketch_lower_owner,
                config=(
                    self._extra_kwargs
                    if override is None
                    else {
                        field.name: getattr(override, field.name)
                        for field in dataclasses.fields(override)
                    }
                ),
            )
            dataset_lhs = LhsSpec(
                dataset.lhs_field,
                dataset.lhs_axis,
                dataset.lhs_order,
            )
            if dataset_lhs != sketch.lhs_spec:
                raise ValueError(
                    "sketch LHS does not match the resolved dataset LHS: "
                    f"sketch={sketch.lhs_spec!r}, dataset={dataset_lhs!r}"
                )
            task = DiscoveryTask.from_sketch(sketch, verify=verify)







        if (
            self.checkpoint_dir is not None
            and self.checkpoint_dir.is_dir()
            and any(self.checkpoint_dir.iterdir())
        ):
            raise CheckpointManifestError(
                "checkpoint directory is not empty (reuse is not supported; "
                f"use a fresh directory per run): {self.checkpoint_dir}"
            )




        if phase_writer is not None:
            phase_writer.write(PHASE_FIT_STARTED)






        resume_lineage = (
            self._build_resume_lineage(Path(resume_from))
            if resume_from is not None
            else None
        )
        if resume_lineage is not None:


            resume_lineage["reseed"] = reseed




        plugin, batch_size = self._build_plugin(task=task)
        self._algorithm = plugin
        self._check_dataset_supported(
            dataset, resolve_derivative_requirements(plugin), plugin
        )
        self._selected_derivative_mode = execution_mode(
            plugin_class(self.algorithm).descriptor,
            dataset.topology,
            plugin.config,
            lhs_order=dataset.lhs_order,
        )
        selected_reqs = self._resolve_selected_derivatives(plugin)
        mode = self._selected_derivative_mode
        platform_derivatives = mode.derivative_service == "platform"
        if platform_derivatives or mode.component_fields:
            bind_derivative_selection(
                cast(DerivativeSelectionAlgorithm, plugin),
                derivative_provider=selected_reqs.provider_kind
                if platform_derivatives
                else None,
                default_derivative_provider=mode.provider_kind
                if platform_derivatives
                else None,
                mode=mode.name,
            )



        checkpoint: dict[str, Any] | None = None
        if resume_from is not None:
            _require_listed_checkpoint(Path(resume_from))
            checkpoint = ExperimentRunner.read_checkpoint(Path(resume_from))




        input_fingerprint: str | None = None
        denoise_record: dict[str, Any] | None = None
        if (
            self.denoise
            and mode.denoise_input
            and selected_reqs.provider_kind == _DEFAULT_DERIVATIVES
        ):
            from kd.core.platform.builder import resolve_lhs_defaults



            given = resolve_lhs_defaults(dataset)
            recorded: Mapping[str, Any] | None = None
            if checkpoint is not None:
                assert dataset_fingerprint is not None
                recorded = _recorded_denoising(checkpoint, dataset_fingerprint)
            found = denoise(given, recorded=recorded)
            if found.fields:
                self._denoising = found
                dataset = found.dataset
                denoise_record = found.to_dict()
                input_fingerprint = compute_dataset_fingerprint(given)
                warnings.warn(_denoising_message(found), NoisyDataWarning, stacklevel=3)

        max_iterations = self._effective_max_iterations()
        callbacks = (
            self._build_callbacks(
                lineage=resume_lineage,
                phase_writer=phase_writer,
                dataset_fingerprint=dataset_fingerprint,
                denoising=denoise_record,
                budget=budget,
            )
            if task is None
            else self._build_callbacks(
                lineage=resume_lineage,
                phase_writer=phase_writer,
                task=task,
                dataset_fingerprint=dataset_fingerprint,
                denoising=denoise_record,
                budget=budget,
            )
        )
        runner = ExperimentRunner(
            algorithm=plugin,
            max_iterations=max_iterations,
            batch_size=batch_size,
            callbacks=callbacks,
            small_term_rtol=self.small_term_rtol,
            denoising=denoise_record,
            input_fingerprint=input_fingerprint,
        )























        if resume_from is not None:
            live_config = {
                **dict(plugin.config),
                **algorithm_execution_identity(plugin, self.algorithm),
            }
            if task is not None:
                live_config[SKETCH_CONFIG_KEY] = task.payload
            if denoise_record is not None:
                live_config[DENOISE_CONFIG_KEY] = denoise_record
            plugin_cls = plugin_class(self.algorithm)
            config_guard = functools.partial(
                check_resume_config,
                algorithm=self.algorithm,
                plugin_cls=plugin_cls,
                live_config=live_config,






                live_artifacts=(
                    cast("SurrogateTrainer", plugin).artifacts
                    if plugin_cls.descriptor.config_artifact_keys
                    else None
                ),

                reseed=reseed,
            )
            runner.load_checkpoint(
                Path(resume_from),
                payload=checkpoint,
                config_guard=config_guard,
                dataset_guard=dataset_guard,
                resume_source=resume_lineage,
                reseed=reseed,
            )
            checkpoint = None
        build_started = time.perf_counter()
        deadline = None if budget is None else budget.deadline
        components = (
            self._build_components(dataset, deadline=deadline)
            if task is None
            else self._build_components(dataset, task=task, deadline=deadline)
        )
        preprocessing_seconds = time.perf_counter() - build_started


        self._dataset = components.dataset



        try:
            self._result = runner.run(
                components,
                preprocessing_seconds=preprocessing_seconds,
            )
        finally:
            self._resolved_config = runner.resolved_config
        self._fitted = True
        for callback in callbacks:
            if isinstance(callback, _ProgressPrinter):
                callback.print_result(
                    self._result, noise=_noise_to_check(self._denoising)
                )
        return self











    _CONFIG_BUILDER_BY_ALGORITHM: dict[str, str] = {
        "sga": "_build_config",
        "dlga": "_build_dlga_config",
        "discover": "_build_discover_config",
        "pysr": "_build_pysr_config",
        "eqgpt": "_build_eqgpt_config",
        "llm4ed": "_build_llm4ed_config",
        "pysindy": "_build_pysindy_config",
    }

    def _build_plugin(
        self, *, task: DiscoveryTask | None = None
    ) -> tuple[SearchAlgorithm, int]:
        """Construct the search plugin for the configured ``algorithm``.

        Generic over the algorithm registry: look up the plugin class, resolve
        its config via the facade-side builder dispatch (the generic builder
        for an algorithm outside it), construct the plugin with exactly the
        keywords its ``constructor_kwargs`` declares, check the run identity
        its config reports, and read the runner batch size from the plugin's
        own ``runner_batch_size`` declaration (FacadeWiringContract).

        Returns:
            ``(plugin, batch_size)`` — the plugin instance and the runner batch
            size (sourced from ``plugin.runner_batch_size``; SGA ``num``, DLGA
            ``pop_size``, DISCOVER ``batch_size``, PySR fixed ``1``, EqGPT
            ``samples_per_epoch``). This two-tuple signature is load-bearing:
            several facade tests call ``_build_plugin()`` directly.
        """
        plugin_cls = plugin_class(self.algorithm)
        builder = self._CONFIG_BUILDER_BY_ALGORITHM.get(self.algorithm)
        cfg = (
            self._build_generic_config(plugin_cls.config_cls)
            if builder is None
            else getattr(self, builder)()
        )





        supplied = {
            "mode": "tabular" if self._tabular_feature_names is not None else "default",
            "task": task,
            "surrogate_model": self._surrogate_model,
            "provider": self._provider,
        }



        plugin_factory = cast("Callable[..., FacadeWiringContract]", plugin_cls)
        plugin = plugin_factory(
            cfg, **{name: supplied[name] for name in plugin_cls.constructor_kwargs}
        )
        self._check_plugin_identity(plugin, cfg.seed)
        return cast("SearchAlgorithm", plugin), plugin.runner_batch_size

    def _check_plugin_identity(self, plugin: FacadeWiringContract, seed: int) -> None:
        """Refuse a plugin whose config misreports the run's name or seed.

        Run records, checkpoints and the checkpoint's cross-algorithm check
        read the algorithm name from ``plugin.config["algorithm"]``, and the
        run manifest reads the seed there; both must be the registered name
        and the seed of the config the facade built.
        """
        config = cast("SearchAlgorithm", plugin).config
        if config.get("algorithm") != self.algorithm:
            raise ValueError(
                f"{type(plugin).__name__}.config['algorithm'] is "
                f"{config.get('algorithm')!r}, but the plugin is registered as "
                f"{self.algorithm!r}; run records and checkpoints read the "
                "algorithm name there"
            )
        if config.get("seed") != seed:
            raise ValueError(
                f"{type(plugin).__name__}.config['seed'] is {config.get('seed')!r}, "
                f"but the config it was built with has seed {seed!r}; the run "
                "manifest reads the seed there"
            )

    def _build_generic_config(self, config_cls: type[Any]) -> Any:
        """The config of an algorithm without a facade builder.

        The user's ``config=`` (deep-copied), else ``config_cls`` built from the
        facade seed and the config fields passed by name. A plugin that needs a
        dataset-dependent default builds it in ``prepare()``.
        """
        return self._resolve_config(
            config_cls, lambda: config_cls(seed=self.seed, **self._extra_kwargs)
        )

    def _resolve_config(
        self,
        config_cls: type[_ConfigT],
        default_factory: Callable[[], _ConfigT],
    ) -> _ConfigT:
        """Shared config-resolution mechanics for every algorithm.

        Three-way policy, identical across algorithms (only the config class
        and the facade-default factory differ, which the wrappers supply):

        - user ``config=`` MATCHES the algorithm's class -> deep-copy it (the
          user config is the single source of truth; the copy prevents later
          mutations of the user's object from leaking into the fit);
        - user ``config=`` is a DIFFERENT config type -> fail fast with a
          ``TypeError`` so e.g. ``Model(algorithm='dlga', config=SGAConfig())``
          does not silently ignore the mismatched config;
        - no ``config=`` -> call ``default_factory`` (the facade default; EqGPT's
          raises for a mode whose required fields the caller left out).

        The ``requires {article} {ConfigName}`` article follows English
        initialism pronunciation: "an SGAConfig"/"an EqGPTConfig" (spoken
        "ess-", "ee-") vs "a DLGAConfig"/"a DiscoverConfig"/"a PySRConfig".
        """
        if isinstance(self._config_override, config_cls):
            return copy.deepcopy(self._config_override)
        if self._config_override is not None:
            name = config_cls.__name__



            article = "an" if name[0] in "AEIOUS" else "a"
            raise TypeError(
                f"Model(algorithm={self.algorithm!r}, config=...) requires "
                f"{article} {name}; got {type(self._config_override).__name__}."
            )
        return default_factory()

    def _default_catalog_axes(self) -> tuple[str, ...]:
        """Spatial axes the default grid catalog of pysindy, pysr or dlga covers.

        The 1-D defaults name the axis ``x``, and ``y`` takes the same per-axis
        terms, so a dataset whose spatial axes are drawn from ``x`` and ``y``
        gets its own axes, in dataset order. Any other axis set gets ``("x",)``:
        the 1-D default stays, and ``_check_dataset_supported`` refuses a
        dataset whose spatial axes that default does not cover.
        """
        axes = self._dataset_spatial_axes
        if axes and set(axes) <= {"x", "y"}:
            return axes
        return ("x",)

    def _catalog_supplied(self, name: str, default: object) -> bool:
        """Whether the caller set the term catalog field ``name``.

        A keyword always counts, even one spelling the default. A ``config=``
        override counts when its field differs from ``default``, the dataclass
        default: a dataclass cannot tell an explicit default from an omitted
        one, so a default-valued catalog is treated as unset, as the tabular
        branches treat it. A supplied catalog is never rebuilt.
        """
        if name in self._extra_kwargs:
            return True
        override = self._config_override
        return override is not None and getattr(override, name) != default

    @staticmethod
    def _grid_terms(axes: tuple[str, ...]) -> tuple[str, ...]:
        """The default pysr ``terms`` over the spatial ``axes``.

        ``u``, then for each axis ``a`` the group ``u_a, u_aa, u_aaa,
        mul(u, u_a)``; for ``("x",)`` this is ``PySRConfig.terms``. PySINDy adds
        ``n3(u)`` (``_build_pysindy_config``): its fit is linear in the columns,
        while PySR multiplies them.
        """
        return (
            "u",
            *(
                term
                for axis in axes
                for term in (
                    *(f"u_{axis * order}" for order in (1, 2, 3)),
                    f"mul(u, u_{axis})",
                )
            ),
        )

    @staticmethod
    def _grid_dlga_library(axes: tuple[str, ...]) -> list[str]:
        """The default DLGA ``library`` over the spatial ``axes``.

        ``u``, then for each axis ``a`` the group ``u_a, u_aa, u_aaa``; for
        ``("x",)`` this is ``DLGAConfig().library``.
        """
        return ["u", *(f"u_{axis * order}" for axis in axes for order in (1, 2, 3))]

    def _build_dlga_config(self) -> DLGAConfig:
        """Resolve the DLGAConfig from an override or normalized field kwargs.

        The default path threads the facade seed into the config, then applies
        every algorithm-owned field admitted by the generic kwargs gate. A
        library the caller did not set is built over the dataset's spatial axes
        (``_default_catalog_axes``, ``_grid_dlga_library``); on the axis ``x``
        alone it stays the dataclass default.
        """
        config = self._resolve_config(
            DLGAConfig,
            lambda: DLGAConfig(seed=self.seed, **self._extra_kwargs),
        )
        axes = self._default_catalog_axes()
        if axes != ("x",) and not self._catalog_supplied(
            "library", DLGAConfig().library
        ):
            config = dataclasses.replace(config, library=self._grid_dlga_library(axes))
        return config

    def _mode_config_defaults(self, mode_name: str) -> dict[str, Any]:
        """The config defaults the mode ``mode_name`` declares, for this call.

        An override group (``overrides_as_group``) is dropped whole when the call
        passes any of its keys. The caller merges the user's keywords over the
        result, so an explicit value always wins. ``generations`` is not a config
        field; ``_default_budget`` reads it.
        """
        mode = next(
            mode
            for mode in plugin_class(self.algorithm).descriptor.modes
            if mode.name == mode_name
        )
        overrides = mode.default_overrides
        if mode.overrides_as_group and overrides.keys() & self._extra_kwargs.keys():
            return {}
        return {key: overrides[key] for key in overrides if key != "generations"}

    def _build_discover_config(self) -> DiscoverConfig:
        """Resolve DiscoverConfig and warn about facade-ignored valid fields.

        ``pinn`` (the PINN mode) trains its network on a grid, so it is refused
        on tabular data.

        Each field the caller leaves out takes the default the mode declares
        (``default_overrides``) where it has one, and the dataclass default,
        which is chosen for a grid search without ``pinn``, otherwise. A supplied
        config is used unchanged.

        On tabular data the mode owns the library: ``TABULAR_OPERATORS`` (add,
        sub, mul, div, sin, cos, exp, log; exp and log protected as in the torch
        registry) over the feature columns and a fitted constant. A
        user-supplied library is refused.

        Warnings are emitted only after the config dataclass has accepted the
        complete input, so a rejected construction never warns first.
        """
        feature_names = self._tabular_feature_names
        if feature_names is not None:
            mode = "tabular"
        elif self._extra_kwargs.get("pinn") is not None:
            mode = "mode2"
        else:
            mode = "mode1"
        defaults = self._mode_config_defaults(mode)
        config = self._resolve_config(
            DiscoverConfig,
            lambda: DiscoverConfig(
                seed=self.seed, **{**defaults, **self._extra_kwargs}
            ),
        )
        if feature_names is not None and config.pinn is not None:
            raise ValueError(
                "Model(algorithm='discover') cannot fit a TabularDataset with "
                "pinn set: the PINN mode trains its network on grid data. Drop "
                "pinn to run tabular regression."
            )
        if self._config_override is None:
            self._warn_discover_config_facade_compat(config, self.generations)
        if feature_names is not None:
            if config.library != DiscoverConfig().library:
                raise ValueError(
                    "DISCOVER tabular mode owns the library; remove the "
                    "explicit library configuration."
                )
            config = dataclasses.replace(
                config,
                library=LibraryConfig(
                    operators=list(TABULAR_OPERATORS),
                    state_vars=list(feature_names),
                    coord_vars=[],
                ),
            )
        return config

    def _build_pysr_config(self) -> PySRConfig:
        """Resolve the PySRConfig: user override (deep-copied) or facade default.

        With a user
        ``config=PySRConfig(...)`` the config is the single source of truth and
        is deep-copied; on PDE data it is used as-is, except that a default
        ``terms`` is built over the dataset's spatial axes
        (``_default_catalog_axes``, ``_grid_terms``), which on the axis ``x``
        alone leaves it unchanged. On tabular data the
        default-valued ``terms`` and ``unary_operators`` are treated as unset:
        ``terms`` becomes the dataset feature names (a non-default ``terms`` is
        refused, because the catalog is dataset-derived) and ``unary_operators``
        takes the mode declaration default, the same tabular default the kwargs
        route and a config-less ``PySRPlugin(mode="tabular")`` use; user-set
        values are kept. A frozen dataclass cannot tell an explicit
        ``unary_operators=()`` from the default ``()``, so on a table that
        spelling also yields the tabular set, while the kwargs route (and a
        ``PySRConfig`` handed straight to ``PySRPlugin``) keeps an explicit
        ``()``. Its
        ``niterations`` is preserved because the
        facade refuses an explicit ``generations`` alongside it
        (``_validate_config_exclusivity``). Without one,
        the facade ``generations`` knob maps to PySR's *internal* GP loop length
        via ``PySRConfig(niterations=self.generations)`` — note this is the GP
        loop, not the kd runner loop (which is pinned to 1 for the one-shot
        plugin; see ``fit``) — and the facade ``seed=`` parameter threads
        through as ``PySRConfig(seed=self.seed)`` (PySR's ``random_state``;
        mirrors SGA/DLGA/DISCOVER builders, and keeps the RunManifest seed
        truthful). Config-field schemas publish the dataclass default
        ``niterations=40``; the facade's effective omitted default remains 50
        because ``generations`` owns this field. Other normalized kwargs are
        forwarded unchanged. See ``_resolve_config`` for the shared mechanics.
        """
        feature_names = self._tabular_feature_names
        if feature_names is None:
            config = self._resolve_config(
                PySRConfig,
                lambda: PySRConfig(
                    niterations=self.generations,
                    seed=self.seed,
                    **self._extra_kwargs,
                ),
            )
            axes = self._default_catalog_axes()
            if axes != ("x",) and not self._catalog_supplied("terms", PySRConfig.terms):
                config = dataclasses.replace(config, terms=self._grid_terms(axes))
            return config

        overrides = normalize_config_kwargs(
            PySRPlugin,
            "pysr",
            dict(
                next(
                    mode.default_overrides
                    for mode in PySRPlugin.descriptor.modes
                    if mode.name == "tabular"
                )
            ),
        )
        if "terms" in self._extra_kwargs:
            raise ValueError(
                "terms are derived from the tabular dataset; do not pass terms"
            )
        if self._config_override is not None:
            config = self._resolve_config(PySRConfig, PySRConfig)
            defaults = PySRConfig()
            if config.terms != defaults.terms:
                raise ValueError(
                    "PySRConfig.terms must stay at its default for tabular data; "
                    "terms are derived from the dataset"
                )
            unary = config.unary_operators
            if unary == defaults.unary_operators:
                unary = tuple(overrides["unary_operators"])
            return dataclasses.replace(
                config, terms=feature_names, unary_operators=unary
            )
        return PySRConfig(
            terms=feature_names,
            niterations=self.generations,
            seed=self.seed,
            **{**overrides, **self._extra_kwargs},
        )

    def _build_pysindy_config(self) -> PySINDyConfig:
        """Resolve PySINDy config without mapping facade generations.

        ``max_iter`` is the native STLSQ convergence cap, not the kd search
        loop length. The default path threads the facade seed into manifest
        bookkeeping and forwards normalized PySINDy config fields. Tabular
        libraries are derived from feature names and ``degree``. On grid data
        a ``terms`` the caller did not set is built over the dataset's spatial
        axes (``_default_catalog_axes``, ``_grid_terms``, then ``n3(u)``),
        supplied terms are kept, and a non-default ``degree`` is refused.

        The grid mode's ``default_overrides`` (threshold, alpha,
        normalize_columns, relative_threshold) apply only when the caller passes
        none of them: ``threshold`` means a coefficient magnitude or a fraction
        of the target norm depending on ``relative_threshold``, so one explicit
        field takes the dataclass defaults for the others. A supplied config is
        unchanged.
        """
        feature_names = self._tabular_feature_names
        if feature_names is None:
            defaults = self._mode_config_defaults("default")
            config = self._resolve_config(
                PySINDyConfig,
                lambda: PySINDyConfig(
                    seed=self.seed, **{**defaults, **self._extra_kwargs}
                ),
            )
            if config.degree != PySINDyConfig.degree:
                raise ValueError("degree applies to tabular data only")
            axes = self._default_catalog_axes()
            if axes != ("x",) and not self._catalog_supplied(
                "terms", PySINDyConfig.terms
            ):
                config = dataclasses.replace(
                    config, terms=(*self._grid_terms(axes), "n3(u)")
                )
            return config

        if "terms" in self._extra_kwargs:
            raise ValueError(
                "terms are derived from the tabular dataset; do not pass terms"
            )
        if self._config_override is not None:
            config = self._resolve_config(PySINDyConfig, PySINDyConfig)
            if config.terms != PySINDyConfig.terms:
                raise ValueError(
                    "PySINDyConfig.terms must stay at its default for tabular data; "
                    "terms are derived from the dataset"
                )
            return dataclasses.replace(
                config, terms=polynomial_terms(feature_names, config.degree)
            )
        degree = self._extra_kwargs.get("degree", PySINDyConfig.degree)
        return PySINDyConfig(
            terms=polynomial_terms(feature_names, degree),
            seed=self.seed,
            **self._extra_kwargs,
        )

    def _build_eqgpt_config(self) -> EqGPTConfig:
        """Resolve EqGPTConfig from an override or normalized field kwargs.

        On a grid (the mode ``single_wave``) ``sparsity_alpha`` takes the default
        the mode declares. The steady and multi-case modes declare none, so a call
        that selects one of them has to give it.
        """
        return self._resolve_config(EqGPTConfig, self._default_eqgpt_config)

    def _default_eqgpt_config(self) -> EqGPTConfig:
        """Build EqGPT from kwargs over the defaults of the mode they select."""
        given = self._extra_kwargs
        if given.get("steady"):
            mode = self._eqgpt_mode("steady")
        elif given.get("case_filter") is not None:
            mode = self._eqgpt_mode("wave_multicase")
        else:
            mode = self._eqgpt_mode("single_wave")
        if mode.required_params - given.keys():
            raise TypeError(self._eqgpt_settings_text(mode.name))
        values = {**self._mode_config_defaults(mode.name), **given}
        return EqGPTConfig(seed=self.seed, **values)

    @staticmethod
    def _eqgpt_mode(name: str) -> InstrumentMode:
        modes = plugin_class("eqgpt").descriptor.modes
        return next(mode for mode in modes if mode.name == name)

    @staticmethod
    def _eqgpt_settings_text(mode_name: str) -> str:
        """What a call has to pass to run the steady or the multi-case mode."""
        if mode_name == "steady":
            return (
                "The steady mode of Model(algorithm='eqgpt') has no default for "
                "sparsity_alpha and steady_activation: pass steady=True, "
                "start_words=['S'], sparsity_alpha=1.0 and steady_activation='sin' "
                "or 'rational', the values of the published cases. "
                "EqGPTConfig.steady_preset(name) also sets the scoring region of the "
                "dataset it is named after; use it for that dataset only."
            )
        return (
            "The wave_multicase mode of Model(algorithm='eqgpt') has no default for "
            "sparsity_alpha: pass sparsity_alpha=0.02 beside case_filter, or "
            "config=EqGPTConfig.wave_preset(), which holds both values of the "
            "published cases."
        )

    def _build_llm4ed_config(self) -> Llm4edConfig:
        """Resolve the Llm4edConfig: user override (deep-copied), else default.

        Unlike EqGPT, every ``Llm4edConfig`` field carries an EDL-faithful (or
        kd-guardrail) default, so a bare ``Model(algorithm='llm4ed')`` resolves
        a runnable default config. The facade ``seed=`` threads through as
        ``Llm4edConfig(seed=self.seed)`` (mirrors the SGA/DLGA/DISCOVER/PySR
        builders, keeping the RunManifest seed truthful). Note the default
        config has ``base_url=None``: a bare ``fit`` with no injected provider
        fails loud in ``prepare()`` (the real backend needs an endpoint); CI
        drives llm4ed through an injected offline provider instead. See
        ``_resolve_config`` for the shared mechanics.
        """
        return self._resolve_config(
            Llm4edConfig,
            lambda: Llm4edConfig(seed=self.seed, **self._extra_kwargs),
        )

    @property
    def best_expr_(self) -> str:
        """Best discovered expression string (post-fit only)."""
        return self._require_result().best_expression

    @property
    def best_score_(self) -> float:
        """Best score from the last fit (post-fit only).

        Algorithm-specific direction:

        - ``"sga"``: AIC, **lower is better**.
        - ``"dlga"``: GA fitness (``nmse + epsilon*length``; not an AIC),
          **lower is better**.
        - ``"discover"``: reward in roughly ``[0, 1]``, **higher is better**.
        - ``"pysr"``: kd re-fit NMSE of the best expression, **lower is better**
          (PySR's own loss is discarded; kd re-scores on the term library).
        - ``"eqgpt"``: EqGPT reward in roughly ``[0, 1]``, **higher is better**.
        - ``"llm4ed"``: LLM4ED sparse reward in roughly ``(0, 1]``, **higher is
          better** (0.0 is the empty-pool sentinel).
        - ``"pysindy"``: native PySINDy STLSQ NMSE on the kd term library,
          coefficients preserved, **lower is better**.

        ``EarlyStoppingCallback(mode="min"|"max")`` should be set accordingly.
        """
        return self._require_result().best_score

    @property
    def result_(self) -> ExperimentResult:
        """Full ``ExperimentResult`` from the last fit (post-fit only)."""
        return self._require_result()

    @property
    def denoising_(self) -> Denoising | None:
        """What the last ``fit`` removed from its data (a ``kd.Denoising``).

        ``dataset`` is the copy the search ran on. ``None`` before ``fit``,
        when no noise was found and when ``denoise`` does not apply. Set as
        soon as the noise is removed, so it is also available after a search
        that raised.

        ``kd.evaluate_terms``, ``refit_terms``, ``ablate_terms``,
        ``block_dispersion`` and ``forward_error`` compute on the dataset they
        are passed. Pass this copy to work on what the search read, and the
        original to compare a law with the measurements.
        """
        return self._denoising

    @property
    def resolved_config_(self) -> dict[str, Any] | None:
        """The configuration the last fit's search ran under, or ``None``.

        A snapshot with the semantics of the sealed config, taken when the
        search starts (the moment ``search_started`` is written to
        ``phases_path``): for a completed fit it equals
        ``result_.run_record.run_spec.config`` without ``searched_vocabulary``,
        including values kd resolved from the dataset, such as a default term
        catalog built over its axes. A fit that raised after that moment keeps
        the configuration its search ran under. It is ``None`` before the
        first fit and after a fit that stopped earlier: a refused argument, a
        refused ``resume_from``, or a failure in preprocessing or the
        algorithm's ``prepare()``. It is the public configuration the seal
        records, not every internal setting an algorithm derives during the
        search. Unlike ``result_``, it does not require a completed fit.
        """
        return self._resolved_config

    @property
    def algorithm_(self) -> SearchAlgorithm:
        """The fitted ``SearchAlgorithm`` plugin instance (post-fit only).

        Exposed for advanced workflows such as ``VizEngine.render_all``,
        which needs the live plugin to render plugin-specific viz.
        """
        self._check_fitted()
        if self._algorithm is None:
            raise RuntimeError(_FIT_REQUIRED_MSG)
        return self._algorithm

    def __repr__(self) -> str:
        """Friendly representation of the model state."""
        if not self._fitted or self._result is None:
            return (
                f"Model(algorithm={self.algorithm!r}, "
                f"generations={self.generations}, fitted=False)"
            )





        algo_label = self._result.config.get("algorithm", self._result.algorithm_name)
        display = (
            str(self._result.equation)
            if self._result.equation is not None
            else expression_display(self._result.best_expression).text
        )
        return (
            f"Model(algorithm={algo_label!r}, fitted=True, "
            f"best_expr={display!r}, "
            f"best_score={self._result.best_score:.4g})"
        )



    def report(
        self,
        output_dir: str | Path,
        *,
        animate: bool = False,
        include_ground_truth: bool = True,
    ) -> ReportResult:
        """Render every figure this fit supports and one HTML page into ``output_dir``.

        The same pass as ``kd.VizEngine(output_dir).render_all(...)`` with the
        result, the algorithm and the dataset of this fit wired in. The
        returned ``ReportResult`` lists the figure paths, the page path and
        the figure families that were skipped; in a notebook it displays the
        page inline. ``include_ground_truth=False`` leaves the dataset's
        reference equation and the term table derived from it off the page
        (forwarded to ``render_all``).
        """
        from kd.viz.engine import VizEngine

        self._check_fitted()
        if self._dataset is None:
            raise RuntimeError(_FIT_REQUIRED_MSG)
        return VizEngine(output_dir=Path(output_dir)).render_all(
            self._require_result(),
            algorithm=self.algorithm_,
            dataset=self._dataset,
            animate=animate,
            include_ground_truth=include_ground_truth,
        )

    def _check_fitted(self) -> None:
        """Raise ``RuntimeError`` if ``.fit()`` has not been called."""
        if not self._fitted:
            raise RuntimeError(_FIT_REQUIRED_MSG)

    def _require_result(self) -> ExperimentResult:
        """Return ``self._result`` after asserting fitted state.

        Used by post-fit properties so mypy can narrow ``Optional`` and so the
        ``None`` check also survives ``python -O`` (unlike a bare ``assert``).
        """
        self._check_fitted()
        if self._result is None:
            raise RuntimeError(_FIT_REQUIRED_MSG)
        return self._result

    def _build_config(self) -> SGAConfig:
        """Construct an ``SGAConfig`` from the constructor arguments.

        If an SGA ``config`` override was provided, return a deep copy so
        that later mutations of the user's config object do not affect the
        fit. Otherwise, map the individual SGA facade parameters onto
        ``SGAConfig`` and forward only kwargs that match real ``SGAConfig``
        fields (validated up-front in ``__init__``). SGA is the one algorithm
        whose config is assembled from facade knobs rather than a single
        default factory call.

        Only invoked from the SGA branch (``algorithm='sga'``); DLGA uses
        ``_build_dlga_config``. A non-SGA config override raises here so
        ``Model(algorithm='sga', config=DLGAConfig(...))`` fails fast. See
        ``_resolve_config`` for the shared override/deep-copy/type-check
        mechanics.
        """
        return self._resolve_config(SGAConfig, self._default_sga_config)

    def _default_sga_config(self) -> SGAConfig:
        """Facade default SGAConfig assembled from the individual SGA knobs.

        All kwargs were validated in ``__init__`` to be valid ``SGAConfig``
        fields and to not collide with explicitly-mapped facade params.
        """
        return SGAConfig(
            num=self.population,
            depth=self.depth,
            width=self.width,
            aic_ratio=self.aic_ratio,
            seed=self.seed,
            use_autograd=(self.derivatives == "autograd"),
            **self._extra_kwargs,
        )

    def _resolve_selected_derivatives(self, plugin: Any) -> DerivativeReqs:
        """Apply the facade choice only to a mode declaring platform derivatives."""
        reqs = resolve_derivative_requirements(plugin)
        if not self._derivatives_explicit:
            return reqs
        mode = self._selected_derivative_mode
        if mode.derivative_service != "platform":
            if self.derivatives == _DEFAULT_DERIVATIVES:
                return reqs
            if (
                self.algorithm == "sga"
                and mode.name == "autograd"
                and self.derivatives == "autograd"
            ):
                return reqs
            raise ValueError(
                f"derivatives cannot replace the {mode.derivative_service} "
                f"service of mode {mode.name!r}; leave derivatives out"
            )
        entry = derivative_provider(self.derivatives)
        if not derivative_provider_eligible(mode, entry):
            accepted = [
                name
                for name in derivative_providers()
                if derivative_provider_eligible(mode, derivative_provider(name))
            ]
            message = (
                f"derivatives={self.derivatives!r} does not work with mode "
                f"{mode.name!r} of algorithm {self.algorithm!r}, which accepts "
                f"{accepted}"
            )
            if self.algorithm == "discover" and entry.surrogate:
                message += (
                    ". To search on the derivatives of a neural network, leave "
                    "derivatives out and pass pinn=PINNConfig() (from kd.search "
                    "import PINNConfig), or set pinn in the DiscoverConfig"
                )
            raise ValueError(message)
        return dataclasses.replace(reqs, provider_kind=self.derivatives)

    def _build_components(
        self,
        dataset: PDEDataset,
        *,
        task: DiscoveryTask | None = None,
        deadline: float | None = None,
    ) -> PlatformComponents:
        """Wire up the platform stack for the given dataset (declarative).

        Resolves plugin-declared ``DerivativeReqs`` (via
        ``resolve_derivative_requirements`` helper — Protocol does not
        support default property implementations, so the helper handles the
        getattr+isinstance check) and delegates assembly to
        ``PlatformBuilder``. The builder preserves the LHS resolve +
        validate + ``dataclasses.replace`` writeback semantics that this
        facade previously hard-coded (see the corresponding tests under
        ``tests/unit/core/platform/test_builder.py``).

        Backward compat: a plugin without a ``derivative_requirements``
        property (or with one returning ``None``) gets the SGA-aligned
        default — identical to the facade's original hard-coded wiring.

        With ``device`` set, the components are built on a copy of the dataset
        placed on that device (``_dataset_on_device``), so everything a plugin
        derives from the data itself -- sga's autograd surrogate is trained on
        the data's device -- lands where the platform context does.

        ``deadline`` is the fit's wall-clock deadline: the builder stops the
        surrogate it trains at it and puts it on the components for a plugin
        that trains one in ``prepare()``.
        """
        from kd.core.platform.builder import PlatformBuilder

        dataset = _dataset_on_device(dataset, self.device)
        reqs = self._resolve_selected_derivatives(self._algorithm)
        self._check_dataset_supported(dataset, reqs, self._algorithm)
        if self.algorithm == "dlga":




            from kd.core.platform.builder import resolve_lhs_defaults

            cast("DLGAPlugin", self._algorithm).refuse_lhs_terms(
                resolve_lhs_defaults(dataset)
            )
        if task is None:
            return PlatformBuilder(
                dataset, reqs, device=self.device, deadline=deadline
            ).build()
        sketch_lower_owner = plugin_class(self.algorithm).sketch_lower_owner
        return PlatformBuilder(
            dataset,
            reqs,
            device=self.device,
            task=task,
            sketch_lower_owner=sketch_lower_owner,
            deadline=deadline,
        ).build()

    def _check_dataset_supported(
        self,
        dataset: PDEDataset,
        reqs: DerivativeReqs,
        plugin: Any,
    ) -> None:
        """Fail loud when the dataset's (topology, LHS order) is unsupported.

        Delegates to ``assert_dataset_supported``: the dataset's ``topology``
        must be in the plugin's ``supported_topologies``, and its
        ``lhs_order`` (the science target) must equal the plugin's
        selected ``reqs.lhs_order``. A mismatch means the chosen algorithm cannot
        honestly fit the dataset, so raise HERE — before the (expensive)
        ``PlatformBuilder.build()`` / surrogate training — rather than silently
        fitting the wrong target ("trusted but wrong", the exact failure this
        seam exists to kill).

        This gate is the facade's FAST-FAIL leg (it raises before the expensive
        build); ``ExperimentRunner.run`` carries the same check as an
        execution-layer backstop so direct ``PlatformBuilder + ExperimentRunner``
        callers fail loud too. The narrow agent entry (``kd.evaluate_terms`` /
        ``validate_terms``) intentionally allows an explicit ``lhs_order``
        override against any dataset and routes through neither.
        """
        from kd.core.platform.requirements import assert_dataset_supported

        if (
            self.algorithm == "eqgpt"
            and dataset.topology is DataTopology.SCATTERED
            and dataset.lhs_order == 0
            and dataset.topology not in reqs.supported_topologies
        ):
            raise NotImplementedError(
                "EqGPT fits scattered steady data in its steady mode only. "
                + self._eqgpt_settings_text("steady")
            )
        assert_dataset_supported(
            dataset.lhs_order, dataset.topology, reqs, self.algorithm
        )
        from kd.core.platform.builder import resolve_lhs_defaults

        resolved = resolve_lhs_defaults(dataset)
        if (
            self.algorithm in {"pysr", "pysindy"}
            and dataset.topology is DataTopology.GRID
        ):
            defaults = plugin_class(self.algorithm).config_cls
            if not self._catalog_supplied("terms", defaults.terms) and (
                set(resolved.fields or {}) != {"u"}
                or resolved.spatial_axes != list(self._default_catalog_axes())
            ):
                raise ValueError(
                    f"{self.algorithm} dataset fields={list(resolved.fields or {})}, "
                    f"axes={resolved.spatial_axes} require explicit terms; "
                    "set terms from this input's fields and axes."
                )
        if self.algorithm == "discover":
            cast("DISCOVERPlugin", plugin).refuse_unsupported_names(resolved)
        elif self.algorithm == "eqgpt":
            cast("EqGPTPlugin", plugin).refuse_unsupported_names(resolved)
        elif self.algorithm == "llm4ed":
            cast("Llm4edPlugin", plugin).refuse_unsupported_names(resolved)
        elif self.algorithm in ("pysindy", "pysr"):
            cast("PySINDyPlugin | PySRPlugin", plugin).refuse_lhs_terms(resolved)
        if self.algorithm == "dlga":



            uncovered = set(resolved.spatial_axes) - set(self._default_catalog_axes())
            if uncovered and not self._catalog_supplied(
                "library", DLGAConfig().library
            ):
                raise ValueError(
                    f"dlga dataset axes={resolved.spatial_axes} require explicit "
                    "library: the default library has no terms on "
                    f"{sorted(uncovered)}; set library from this input's axes."
                )



            cast("DLGAPlugin", plugin).refuse_unmodeled_fields(resolved)

    def _effective_max_iterations(self) -> int:
        """Return the runner loop length this Model will actually drive.

        One-shot plugins (PySR / PySINDy) are idempotent: a second ``propose``
        returns ``[]``. Driving one for ``generations`` rounds would pollute the
        recorder with empty no-op iterations and confuse early-stop, so the kd
        runner loop is pinned to a single iteration. The facade ``generations``
        still reaches PySR via its internal GP ``niterations`` (see
        ``_build_pysr_config``). On a resume the pinning is unchanged: the
        restored PySR plugin does its warm fit on the segment's FIRST
        ``propose``, and the runner still drives exactly one iteration. All
        other algorithms are genuinely iterative and keep
        ``max_iterations == generations``. The one-shot flag is the
        plugin's own ``FacadeWiringContract.one_shot`` declaration (no
        facade-resident ``algorithm == "pysr"`` special case).

        Single source for ``fit``'s runner AND the verbose progress printer's
        denominator: printing ``Generation 1/500`` for a one-shot run would
        confirm an iteration budget that never ran.
        """
        if plugin_class(self.algorithm).one_shot:
            return 1
        return self.generations

    def _build_resume_lineage(self, resume_path: Path) -> dict[str, Any]:
        """Assemble the SOURCE half of the M4 resume-provenance dict.

        The result carries the five source-describing ``LINEAGE_FIELDS`` keys;
        ``fit`` stamps the sixth (``reseed``, K4 — a property of THIS segment,
        not of its source) onto the returned dict before any write surface sees
        it.

        Enrichment only — the authoritative resume gates (manifest fence, tier
        guard, payload validation) run unchanged in ``fit``. A source outside
        the recording layout (legacy directory with no ledger and no run-dir
        manifest) yields ``None`` for every ``source_*`` field; a
        manifest-managed source contributes the selected entry's
        ``config_hash`` / ``iteration`` and the directory's final entry's
        ``final_status``; a source inside a standard run directory contributes
        that run's id via :func:`kd.search.run_dir.run_id_of_run_dir`.
        """
        resolved = resume_path.resolve()
        parent = resolved.parent
        source_config_hash: str | None = None
        source_iteration: int | None = None
        source_final_status: str | None = None
        if (parent / MANIFEST_FILENAME).exists():
            entries = load_checkpoint_manifest(parent)
            selected = next(
                (e for e in entries if e.filename == resume_path.name), None
            )
            if selected is not None:
                source_config_hash = selected.config_hash
                source_iteration = selected.iteration
            final = next((e for e in entries if e.kind == KIND_FINAL), None)
            if final is not None:
                source_final_status = final.final_status
        return {
            "resume_from": str(resume_path),
            "source_run_id": (
                run_id_of_run_dir(parent.parent)
                if parent.name == CHECKPOINTS_DIRNAME
                else None
            ),
            "source_config_hash": source_config_hash,
            "source_final_status": source_final_status,
            "source_iteration": source_iteration,
        }

    def _build_callbacks(
        self,
        *,
        lineage: dict[str, Any] | None = None,
        phase_writer: PhaseWriter | None = None,
        task: DiscoveryTask | None = None,
        dataset_fingerprint: str | None = None,
        denoising: Mapping[str, Any] | None = None,
        budget: WallClockBudgetCallback | None = None,
    ) -> list[RunnerCallback]:
        """Return the runner callback list.

        Order: the phase recorder FIRST (``search_started`` must land even if
        a user callback's ``on_experiment_start`` raises), then the fit's
        wall-clock ``budget`` when ``fit(max_seconds=)`` set one, then any
        user-provided callbacks (in order), then a FRESH
        ``CheckpointCallback`` when ``checkpoint_dir`` is set (fresh per fit
        so ``_last_iteration`` cannot leak across fits; carrying this fit's
        resume lineage for the ledger header), then ``_ProgressPrinter`` when
        ``verbose=True``.

        Every ``CheckpointCallback`` of the list, the user's included, gets the
        K4 facade-stage ``dataset_fingerprint`` and the ``denoising`` record for
        the payloads it writes.
        """
        cbs: list[RunnerCallback] = []
        if phase_writer is not None:
            cbs.append(cast(RunnerCallback, _PhaseRecorder(phase_writer)))
        if budget is not None:
            cbs.append(budget)
        cbs.extend(self._user_callbacks or [])
        if self.checkpoint_dir is not None:
            checkpoint = (
                CheckpointCallback(
                    directory=self.checkpoint_dir,
                    every_n=self.checkpoint_every,
                    keep_last_n=self.checkpoint_keep_last,
                    lineage=lineage,
                )
                if task is None
                else CheckpointCallback(
                    directory=self.checkpoint_dir,
                    every_n=self.checkpoint_every,
                    keep_last_n=self.checkpoint_keep_last,
                    lineage=lineage,
                    task=task,
                )
            )
            cbs.append(checkpoint)
        for cb in cbs:
            if isinstance(cb, CheckpointCallback):
                cb.bind_search_input(
                    dataset_fingerprint=dataset_fingerprint, denoising=denoising
                )
        if self.verbose:
            cbs.append(
                _ProgressPrinter(total_generations=self._effective_max_iterations())
            )
        return cbs









_BUILT_IN_ALGORITHMS = {
    name
    for name in algorithm_names()
    if extension_source("algorithm", name) == "builtin"
}
if set(Model._CONFIG_BUILDER_BY_ALGORITHM) != _BUILT_IN_ALGORITHMS:
    raise RuntimeError(
        "kd.api registry drift: _CONFIG_BUILDER_BY_ALGORITHM keys "
        f"{sorted(Model._CONFIG_BUILDER_BY_ALGORITHM)} != built-in algorithms "
        f"{sorted(_BUILT_IN_ALGORITHMS)}. Every built-in algorithm needs a "
        "config-builder entry (and vice versa)."
    )


def format_record_equation(record: RunRecord) -> FormattedEquation | None:
    """Format the law a sealed run record carries, for display.

    Decodes ``record.evidence.catalog_fit`` and renders it through the same
    form-aware path as a live result's equation: the active-law projection
    (the selected support, with any fixed sketch terms the fit sealed in the
    catalog), the order-aware left side of an evolution law, ``0`` for a
    homogeneous law and the target column for a regression. The law is never
    rebuilt from the record's ``expression`` string.

    Args:
        record: A sealed run record, live or loaded from disk.

    Returns:
        The formatted law, or ``None`` when the record carries no equation
        (``catalog_fit`` is ``None``).

    A malformed ``catalog_fit`` raises the equation decoder's own error
    (``ValueError`` for an invalid form, left side or support); it is not
    reported as an absent equation.
    """
    payload = record.evidence.catalog_fit
    if payload is None:
        return None
    return format_equation(equation_from_dict(payload))
