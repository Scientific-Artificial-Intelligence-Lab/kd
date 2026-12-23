
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import kd
from kdui.api.datasets import periodic_text
from kdui.api.runs import UnknownRunError, resolve_run
from kdui.jobstore import JobContext
from kdui.models import (
    CompareRequest,
    CompareResult,
    ComparisonRow,
    RunDetail,
    RunOrigin,
)
from kdui.ops.inspect import load_dataset
from kdui.ops.preprocess import searched_copy
from kdui.ops.result import (
    as_measured,
    finite,
    kd_name,
    project_run,
    run_law,
    sealed_record,
    shown_terms,
)
from kdui.ops.verify import registered_by_key
from kdui.settings import Workspace

if TYPE_CHECKING:
    from kd import PDEDataset, TabularDataset
    from kd.search import RunRecord

logger = logging.getLogger(__name__)

FRAME_METHOD = "finite_diff"


def _require_one_group(details: list[RunDetail]) -> None:
    if any(detail.data_key is None for detail in details):
        raise ValueError(
            "a run without a sealed record has no dataset fingerprint to compare by"
        )
    if len({detail.data_key for detail in details}) != 1:
        found = {f"{run.dataset_name} ({run.loaded_fingerprint})" for run in details}
        raise ValueError(
            f"runs on different data are not compared: {'; '.join(sorted(found))}"
        )
    settings = {periodic_text(detail.periodic_axes) for detail in details}
    if len(settings) != 1:
        raise ValueError(
            "runs on the same data with different periodic axes are not compared, "
            "because this changes the derivatives at the ends of an axis: "
            f"{'; '.join(sorted(settings))}"
        )
    own = [detail for detail in details if detail.origin is RunOrigin.UI]
    if len({detail.loaded_fingerprint for detail in own}) > 1:
        raise ValueError(
            "runs on different registered datasets are not compared: "
            f"{'; '.join(sorted({str(detail.dataset_name) for detail in own}))}"
        )


def _shared_data(
    workspace: Workspace, details: list[RunDetail]
) -> PDEDataset | TabularDataset:
    own = [detail.request for detail in details if detail.request is not None]
    outside = [detail for detail in details if detail.request is None]
    if outside:


        data_key = outside[0].data_key
        assert data_key is not None
        data = registered_by_key(workspace, data_key, outside[0].periodic_axes)
        if isinstance(data, str):
            raise ValueError(data)
        if not own:
            return data.loaded
    return load_dataset(workspace, own[0].dataset_id, with_reference=False)


def frame_data(
    dataset: PDEDataset | TabularDataset, records: list[RunRecord | None]
) -> tuple[PDEDataset | TabularDataset, str]:
    denoised = [
        record
        for record in records
        if record is not None and "denoise" in record.run_spec.config
    ]
    if not denoised:
        return dataset, "as loaded"
    copies = [record.run_spec.config["denoise"] for record in denoised]
    text = "denoised by kd"
    if any(copy != copies[0] for copy in copies):
        text += " with the strengths that the first denoised run recorded"
    return searched_copy(dataset, denoised[0]), text


def _measured_terms(
    detail: RunDetail,
    record: RunRecord | None,
    dataset: PDEDataset | TabularDataset,
) -> tuple[dict[str, str], bool]:
    if record is None:
        return {}, False
    terms, coefficients = run_law(Path(detail.provenance.run_dir), record)
    if coefficients is None:
        return {term: kd_name(term) for term in terms}, True

    grid = dataset if isinstance(dataset, kd.PDEDataset) else None
    shown, as_fitted = shown_terms(record, terms, coefficients, grid)
    named = as_measured(record, shown)
    return named, as_fitted or named != shown


def _frame_text(frame: kd.RefitFrame, data: str) -> str:
    return (
        f"{frame.derivative_method} derivatives of the {frame.field_source} field "
        f"{data}, target {frame.lhs_field} order {frame.lhs_order} in "
        f"{frame.lhs_axis}, {frame.n_samples} samples"
    )


def run_compare(request: CompareRequest, job: JobContext) -> CompareResult:
    runs = []
    for run_id in request.run_ids:
        try:
            runs.append(resolve_run(job.workspace, run_id))
        except UnknownRunError as error:
            raise ValueError(f"no run {run_id}") from error
    details = [project_run(run) for run in runs]
    _require_one_group(details)
    records = [sealed_record(Path(detail.provenance.run_dir)) for detail in details]
    loaded = _shared_data(job.workspace, details)
    dataset, data = frame_data(loaded, records)
    refitted = [
        _measured_terms(detail, record, dataset)
        for detail, record in zip(details, records, strict=True)
    ]
    measured = [list(terms) for terms, _ in refitted if terms]
    scores = kd.score_term_sets(dataset, measured, method=FRAME_METHOD)
    entries = iter(scores.entries)
    rows = []
    for detail, (terms, as_fitted) in zip(details, refitted, strict=True):
        entry = next(entries) if terms else None
        fit = entry.fit if entry is not None else None
        reason = "the run has no sealed equation" if entry is None else entry.failure
        rows.append(
            ComparisonRow(
                run_id=detail.run_id,
                algorithm=detail.algorithm or "",
                seed=detail.seed,
                equation=detail.equation,
                native_score=detail.native_score,
                nmse=finite(fit.nmse) if fit is not None else None,
                measured_terms=list(terms.values()) or None,
                terms_as_fitted=as_fitted,
                complexity=detail.metrics.complexity if detail.metrics else None,
                prior_knowledge=detail.prior_knowledge,
                derivatives=detail.derivatives,
                preprocessing=(
                    detail.preprocessing if detail.origin is RunOrigin.UI else None
                ),
                savgol_window=detail.savgol_window,
                denoised=detail.denoised,
                coefficients=detail.coefficients,
                coefficients_refused=detail.coefficients_refused,
                source_label=detail.source_label,
                error=reason if fit is None else None,
            )
        )
    return CompareResult(
        dataset_fingerprint=kd.compute_dataset_fingerprint(loaded),
        frame=_frame_text(scores.frame, data),
        rows=rows,
        figure_artifact_id=None,
    )
