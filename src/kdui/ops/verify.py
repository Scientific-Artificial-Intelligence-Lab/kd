
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import kd
from kd import PDEDataset
from kdui import jobstore
from kdui.api.artifacts import artifact_id
from kdui.api.datasets import periodic_text, split_fingerprint
from kdui.api.runs import UnknownRunError, resolve_run
from kdui.jobstore import JobContext
from kdui.models import (
    AblationResult,
    AblationRow,
    BlockDispersionResult,
    CoefficientMethod,
    CoefficientRecord,
    DatasetRecord,
    FieldSlice,
    FitRequest,
    ForwardErrorResult,
    ForwardField,
    SliceSpec,
    StoredJob,
    VerificationCheck,
    VerifyRequest,
    VerifyResult,
)
from kdui.ops.coefficients import (
    GRID_ONLY,
    KD_REFUSALS,
    WEAK_MAX_ORDER,
    lhs_order_of,
)
from kdui.ops.inspect import load_dataset, sample_field
from kdui.ops.preprocess import after_savgol, apply_preprocessing, searched_copy
from kdui.ops.result import read_coefficients, run_law, sealed_record, shown_terms
from kdui.settings import Settings, Workspace

if TYPE_CHECKING:
    from torch import Tensor

    from kd import TabularDataset
    from kd.search import RunRecord

logger = logging.getLogger(__name__)

FORWARD_ERROR_DEFINITION = (
    "Relative L2 error of the forward solve from the first time slice: "
    "||pred - u||_2 / ||u||_2 over the full grid, with u the data as loaded."
)

FORWARD_FIELD_FILE = "forward_field.json"


@dataclass(frozen=True)
class RunData:

    dataset_id: str
    loaded: PDEDataset | TabularDataset
    fitted: Callable[[], PDEDataset | TabularDataset] | None = None


@dataclass(frozen=True)
class _Refits:

    dataset: PDEDataset
    terms: dict[str, str]
    as_fitted: bool
    method: CoefficientMethod
    options: dict[str, Any]


def _refits(
    data: RunData,
    terms: list[str],
    coefficients: list[float],
    stage: CoefficientRecord | None,
    record: RunRecord,
) -> _Refits:
    lhs = lhs_order_of(record)
    if stage is None or stage.refused is not None:
        given = data.loaded if data.fitted is None else data.fitted()
        fitted = searched_copy(given, record)
        assert isinstance(fitted, PDEDataset)
        return _Refits(
            fitted,
            *shown_terms(record, terms, coefficients, fitted),
            CoefficientMethod.LEAST_SQUARES,

            {"lhs_order": lhs, "max_order": 3},
        )
    assert isinstance(data.loaded, PDEDataset)
    assert stage.bump_degree is not None
    options = {
        "lhs_order": lhs,
        "method": "weak",
        "max_order": WEAK_MAX_ORDER,
        "weak": kd.WeakFormOptions(bump_degree=stage.bump_degree),
    }


    return _Refits(
        data.loaded,
        *shown_terms(record, terms, coefficients),
        CoefficientMethod.WEAK,
        options,
    )


def _ablation(refits: _Refits) -> AblationResult:
    result = kd.ablate_terms(refits.dataset, list(refits.terms), **refits.options)
    baseline = result.baseline
    return AblationResult(
        baseline_mse=float(baseline.mse),
        baseline_nmse=float(baseline.nmse),
        rows=[
            AblationRow(
                dropped_latex=refits.terms[row.dropped_term],
                mse=row.mse,
                nmse=row.nmse,
                delta_mse=row.delta_mse,
                relative_rise=row.relative_rise,
            )
            for row in result.rows
        ],
        method=refits.method,
    )


def _block_dispersion(refits: _Refits, split: str) -> BlockDispersionResult:
    n_blocks = 4
    value = kd.block_dispersion(
        refits.dataset,
        list(refits.terms),
        n_blocks=n_blocks,
        axis=split,
        **refits.options,
    )
    return BlockDispersionResult(
        value=value,
        n_blocks=n_blocks,
        axis=split,
        method=refits.method,
    )


def _forward_error(
    data: RunData,
    terms: list[str],
    coefficients: list[float],
    *,
    max_seconds: float | None,
    job: JobContext,
) -> ForwardErrorResult:
    dataset = data.loaded
    assert isinstance(dataset, PDEDataset)
    start = time.monotonic()
    result = kd.forward_error(dataset, terms, coefficients, max_seconds=max_seconds)
    seconds = time.monotonic() - start
    figure = None
    if result.predicted is not None:
        field = _forward_field(data.dataset_id, dataset, result.predicted)
        job.artifacts_dir.mkdir(parents=True, exist_ok=True)
        jobstore.write_once(
            job.artifacts_dir / FORWARD_FIELD_FILE, field.model_dump_json()
        )
        figure = artifact_id("job", job.job_id, f"artifacts/{FORWARD_FIELD_FILE}")
    return ForwardErrorResult(
        value=result.value,
        definition=FORWARD_ERROR_DEFINITION,
        reason=result.reason,
        warning=result.warning or None,
        seconds=seconds,
        figure_artifact_id=figure,
        measured_on="loaded",
    )


def _forward_field(
    dataset_id: str, dataset: PDEDataset, solved: Tensor
) -> ForwardField:
    name, time_axis = dataset.lhs_field, dataset.lhs_axis
    spatial = dataset.spatial_axes
    if len(spatial) == 1:
        region = SliceSpec(field=name, axes=[spatial[0], time_axis])
    else:
        last = dataset.get_coords(time_axis).shape[0] - 1
        region = SliceSpec(field=name, axes=spatial[:2], fixed={time_axis: last})

    def view(values: Tensor, latex: str) -> FieldSlice:
        return sample_field(
            dataset.with_field(name, values),
            region,
            dataset_id=dataset_id,
            quantity_latex=latex,
            max_points=Settings.preview_max_points,
            max_cells=Settings.forward_field_max_cells,
        )

    observed = dataset.get_field(name)
    return ForwardField(
        observed=view(observed, name),
        solved=view(solved, f"\\hat{{{name}}}"),
        difference=view(solved - observed, f"\\hat{{{name}}} - {name}"),
    )


def check_run(
    run_dir: Path,
    data: RunData,
    checks: Sequence[VerificationCheck],
    *,
    run_id: str,
    job: JobContext,
    axis: str | None = None,
    max_seconds: float | None = None,
) -> VerifyResult:
    record = sealed_record(run_dir)
    support = record.evidence.support if record is not None else None
    if record is None or not support:
        return unavailable(run_id, checks, "the run has no sealed equation to check")
    if not isinstance(data.loaded, PDEDataset):
        return unavailable(run_id, checks, GRID_ONLY)
    stage = read_coefficients(run_dir)
    terms, coefficients = run_law(run_dir, record)
    if coefficients is None:
        return unavailable(
            run_id, checks, "a coefficient of the equation is not finite"
        )

    @cache
    def refits() -> _Refits:
        return _refits(data, terms, coefficients, stage, record)

    axes = list(data.loaded.axis_order or [])

    split = axis or (data.loaded.spatial_axes or axes)[0]
    result = VerifyResult(
        run_id=run_id,
        forward_error=None,
        ablation=None,
        block_dispersion=None,
        unavailable={},
    )
    if VerificationCheck.BLOCK_DISPERSION in checks:
        result.split_axis = split
        if data.loaded.topology == kd.DataTopology.GRID:
            result.split_axes = axes
    for check in checks:
        try:
            if check is VerificationCheck.ABLATION:
                result.ablation = _ablation(refits())
                result.terms_as_fitted = refits().as_fitted
            elif check is VerificationCheck.BLOCK_DISPERSION:
                result.block_dispersion = _block_dispersion(refits(), split)
                result.terms_as_fitted = refits().as_fitted
            else:
                result.forward_error = _forward_error(
                    data,
                    terms,
                    coefficients,
                    max_seconds=max_seconds,
                    job=job,
                )
        except KD_REFUSALS as error:
            result.unavailable[check] = str(error)
    return result


def unavailable(
    run_id: str, checks: Sequence[VerificationCheck], reason: str
) -> VerifyResult:
    return VerifyResult(
        run_id=run_id,
        forward_error=None,
        ablation=None,
        block_dispersion=None,
        unavailable=dict.fromkeys(checks, reason),
    )


def run_verify(request: VerifyRequest, job: JobContext) -> VerifyResult:
    try:
        run = resolve_run(job.workspace, request.run_id)
    except UnknownRunError as error:
        raise ValueError(f"no run {request.run_id}") from error
    run_dir = Path(run.run_dir)
    if run.job_dir is None:
        data = registered_data(job.workspace, run_dir)
        if isinstance(data, str):
            return unavailable(request.run_id, request.checks, data)
    else:
        stored = StoredJob.model_validate_json(
            (Path(run.job_dir) / "request.json").read_text(encoding="utf-8")
        )
        fit = stored.request
        assert isinstance(fit, FitRequest)
        loaded = load_dataset(job.workspace, fit.dataset_id, with_reference=False)
        data = RunData(
            fit.dataset_id,
            loaded,
            lambda: after_savgol(apply_preprocessing(loaded, fit.preprocessing), fit),
        )
    return check_run(
        run_dir,
        data,
        request.checks,
        run_id=request.run_id,
        job=job,
        axis=request.axis,
        max_seconds=request.max_seconds,
    )


NOT_REGISTERED = (
    "the run was started outside the UI and no dataset registered here holds the "
    "data it was fitted on; register that data on the Data page to check the run"
)


def registered_data(workspace: Workspace, run_dir: Path) -> RunData | str:
    record = sealed_record(run_dir)
    if record is None:
        return NOT_REGISTERED
    evidence = record.evidence
    data_key, periodic_axes = split_fingerprint(
        evidence.dataset_cache_fingerprint, evidence.dataset_name
    )
    return registered_by_key(workspace, data_key, periodic_axes)


def registered_by_key(
    workspace: Workspace, data_key: str, periodic_axes: list[str]
) -> RunData | str:
    own = periodic_text(periodic_axes)
    reason = NOT_REGISTERED
    first: RunData | None = None
    names: list[str] = []
    alike = True
    for label, data, axes in _registered_with(workspace, data_key):
        if axes != periodic_axes:
            reason = (
                f"the run was started outside the UI on the data of {label} with "
                f"{own}, and {label} is registered here with "
                f"{periodic_text(axes)}; this changes the derivatives at the ends "
                "of an axis. To check or compare the run, register the file on the "
                f"Data page with {own}"
            )
            continue
        names.append(f"{label} ({data.dataset_id})")
        first = first or data
        alike = alike and _same_values(first.loaded, data.loaded)
    if not alike:
        return (
            "the run was started outside the UI, and more than one dataset registered "
            f"here can be its data: {', '.join(names)}. Their values differ, but KD's "
            "fingerprint, which reads only a part of the values of large data, is the "
            "same for them. To check the run, start it from the Search page on its "
            "dataset"
        )
    return first or reason


def _registered_with(
    workspace: Workspace, data_key: str
) -> Iterator[tuple[str, RunData, list[str]]]:
    for path in sorted(workspace.datasets.glob("*/dataset.json")):
        dataset_id = path.parent.name
        try:
            loaded = load_dataset(workspace, dataset_id, with_reference=False)
        except (OSError, ValueError) as error:


            logger.warning("dataset %s could not be loaded: %s", dataset_id, error)
            continue
        key, axes = split_fingerprint(
            kd.compute_dataset_fingerprint(loaded), loaded.name
        )
        if key == data_key:
            record = DatasetRecord.model_validate_json(path.read_text("utf-8"))
            yield record.label, RunData(dataset_id, loaded), axes


def _same_values(
    one: PDEDataset | TabularDataset, other: PDEDataset | TabularDataset
) -> bool:
    return all(
        np.array_equal(a, b, equal_nan=True)
        for a, b in zip(_values(one), _values(other), strict=True)
    )


def _values(dataset: PDEDataset | TabularDataset) -> list[np.ndarray]:
    if isinstance(dataset, kd.TabularDataset):
        return [dataset.X, dataset.y]
    assert dataset.fields is not None
    return [field.values.numpy() for _, field in sorted(dataset.fields.items())]
