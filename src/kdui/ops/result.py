
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import sympy
import torch

import kd
from kd.search import BEST_SCORE_KEY, RunRecord
from kdui.api.datasets import split_fingerprint
from kdui.api.runs import MANIFEST_FILE, read_manifest, record_path
from kdui.models import (
    Candidate,
    CandidateList,
    CandidatesRequest,
    CheckpointInfo,
    CheckpointList,
    CheckpointsRequest,
    CoefficientMethod,
    CoefficientRecord,
    Convergence,
    DatasetRecord,
    Equation,
    EquationTerm,
    FitRequest,
    LaunchRecord,
    NativeScore,
    Preprocessing,
    Provenance,
    RunAvailability,
    RunCost,
    RunDetail,
    RunMetrics,
    RunOrigin,
    RunProjectionRequest,
    RunStatus,
    RunSummary,
    ScoreDirection,
    StoredJob,
)

logger = logging.getLogger(__name__)


_TOPK_EXPRESSIONS = "search_topk_expressions"
_TOPK_SCORES = "search_topk_scores"
_TOPK_TERMS = "search_topk_terms"
_TOPK_LHS = "search_topk_lhs"
_PARETO_EXPRESSIONS = "pareto_expressions"
_PARETO_COMPLEXITY = "pareto_complexity"
_PARETO_LOSS = "pareto_loss"
_PARETO_NMSE = "pareto_nmse"

_BEYOND_THIRD_ORDER = re.compile(r"_([^\W_]+?)\1{3,}\b")

ENVIRONMENT_FILE = "environment.json"
COEFFICIENTS_FILE = "coefficients.json"
REPORT_FILE = "report/report.html"
RESULT_FILE = "result.json"
CHECKPOINTS_DIR = "checkpoints"


def finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def direction_of(direction: str) -> ScoreDirection:
    return "max" if direction == "max" else "min"


def _latex(code: str) -> str:
    return str(sympy.latex(kd.to_sympy(code.strip(), as_computed=True)))


def expression_latex(expression: str) -> str:
    if "=" in expression:
        lhs, rhs = expression.split("=", 1)
        return _as_one_law(rhs, lhs=lhs.strip()).latex
    return str(sympy.latex(_as_one_law(expression).rhs))


def _as_one_law(rhs: str, **options: Any) -> kd.FormattedEquation:
    return kd.format_pde([rhs.strip()], [1.0], as_computed=True, **options)







def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_line(path: Path) -> dict[str, Any] | None:
    with path.open(encoding="utf-8") as handle:
        line = handle.readline()
    return json.loads(line) if line.endswith("\n") else None


@dataclass(frozen=True)
class RunFiles:

    run_dir: Path
    manifest: dict[str, Any] | None
    record: RunRecord | None
    recorder: dict[str, Any] | None
    job: StoredJob | None
    ended: bool
    environment: dict[str, Any] | None
    coefficients: CoefficientRecord | None


def job_ended(job_dir: Path) -> bool:
    if (job_dir / "result.json").is_file():
        return True
    state = job_dir / "state.jsonl"
    if not state.is_file():
        return False
    return any(
        json.loads(line).get("record") == "worker_ended"
        for line in state.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.endswith("\n")
    )


def sealed_record(run_dir: Path) -> RunRecord | None:
    manifest_path = run_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        return None
    path = record_path(run_dir, read_manifest(run_dir))
    return RunRecord.load(path) if path.is_file() else None


def read_run_files(run_dir: Path, job_dir: Path | None) -> RunFiles:
    job = (
        StoredJob.model_validate_json(
            (job_dir / "request.json").read_text(encoding="utf-8")
        )
        if job_dir is not None
        else None
    )
    ended = job_dir is None or job_ended(job_dir)
    manifest_path = run_dir / MANIFEST_FILE
    manifest = read_manifest(run_dir) if manifest_path.is_file() else None
    record = None
    recorder = None
    if manifest is not None:
        path = record_path(run_dir, manifest)
        record = RunRecord.load(path) if path.is_file() else None
        if (run_dir / "recorder.json").is_file():
            recorder = _read_json(run_dir / "recorder.json")
    environment_path = run_dir / ENVIRONMENT_FILE
    environment = (
        _read_json(environment_path) if ended and environment_path.is_file() else None
    )
    coefficients = read_coefficients(run_dir) if ended else None
    return RunFiles(
        run_dir, manifest, record, recorder, job, ended, environment, coefficients
    )


def read_coefficients(run_dir: Path) -> CoefficientRecord | None:
    path = run_dir / COEFFICIENTS_FILE
    if not path.is_file():
        return None
    return CoefficientRecord.model_validate_json(path.read_text(encoding="utf-8"))







def _fit_request(files: RunFiles) -> FitRequest | None:
    if files.job is None:
        return None
    request = files.job.request
    return request if isinstance(request, FitRequest) else None


def _refusal(files: RunFiles, request: FitRequest | None) -> str | None:
    if files.coefficients is not None:
        return files.coefficients.refused
    if (
        files.ended
        and files.record is not None
        and request is not None
        and request.coefficients is CoefficientMethod.WEAK
    ):
        return "the weak-form fit did not finish"
    return None


def _savgol_window(request: FitRequest | None) -> int | None:
    if request is None:
        return None
    window = request.params.get("savgol_window", 0)
    if not isinstance(window, int):
        raise TypeError(f"savgol_window of the request is {window!r}, not an integer")
    return window


def _dataset_name(files: RunFiles, request: FitRequest | None) -> str | None:
    if files.record is not None:
        return files.record.evidence.dataset_name
    if request is None:
        return None
    workspace = files.run_dir.parent.parent
    path = workspace / "datasets" / request.dataset_id / "dataset.json"
    if not path.is_file():
        return None
    return DatasetRecord.model_validate_json(path.read_text(encoding="utf-8")).name


def _created_at(files: RunFiles) -> datetime | None:
    phases = files.run_dir / "phases.jsonl"
    if phases.is_file():
        first = _first_line(phases)
        if first is not None:
            return datetime.fromisoformat(first["created_at"])
    if files.job is not None:
        return files.job.created_at
    if files.manifest is not None:
        return datetime.fromisoformat(files.manifest["created_at"])
    return None


def _loaded_fingerprint(
    files: RunFiles, fingerprint: str | None, preprocessing: Preprocessing | None
) -> str | None:
    if files.environment is not None:
        return str(files.environment["loaded_fingerprint"])
    if preprocessing is None or preprocessing.smoothing is None:
        return fingerprint
    return None


def summarize(run: RunProjectionRequest, files: RunFiles) -> RunSummary:
    request = _fit_request(files)
    record = files.record
    manifest = files.manifest
    evidence = record.evidence if record is not None else None
    preprocessing = request.preprocessing if request is not None else None
    fingerprint = (
        evidence.dataset_cache_fingerprint
        if evidence is not None
        else manifest.get("dataset_cache_fingerprint")
        if manifest is not None
        else None
    )
    name = _dataset_name(files, request)
    loaded = _loaded_fingerprint(files, fingerprint, preprocessing)
    data_key, periodic_axes = (
        split_fingerprint(loaded, name)
        if loaded is not None and name is not None
        else (None, [])
    )
    formatted = kd.format_record_equation(record) if record is not None else None
    refit = files.coefficients
    if refit is not None and refit.equation is not None:
        equation_latex: str | None = refit.equation.latex
    else:
        equation_latex = formatted.latex if formatted is not None else None
    return RunSummary(
        run_id=run.run_id,
        origin=run.origin,
        job_id=run.run_id if run.origin is RunOrigin.UI else None,
        source_id=run.source_id,
        source_label=run.source_label,
        kd_run_id=manifest.get("run_id") if manifest is not None else None,
        status=RunStatus(manifest["status"])
        if manifest is not None
        else RunStatus.UNSEALED,
        created_at=_created_at(files),
        algorithm=(
            manifest["instrument"]
            if manifest is not None
            else request.algorithm
            if request is not None
            else None
        ),
        seed=(
            manifest.get("seed")
            if manifest is not None
            else request.seeds[0]
            if request is not None
            else None
        ),
        dataset_id=request.dataset_id if request is not None else None,
        dataset_name=name,
        dataset_fingerprint=fingerprint,
        loaded_fingerprint=loaded,
        data_key=data_key,
        periodic_axes=periodic_axes,
        derivatives=(
            record.run_spec.config.get("provider_kind") if record is not None else None
        ),
        preprocessing=preprocessing,
        savgol_window=_savgol_window(request),
        denoised=record is not None and "denoise" in record.run_spec.config,
        coefficients=request.coefficients if request is not None else None,
        coefficients_refused=_refusal(files, request),
        equation_latex=equation_latex,
        native_score=(
            NativeScore(
                value=finite(evidence.score),
                kind=evidence.score_kind,
                direction=direction_of(evidence.score_direction),
            )
            if evidence is not None
            else None
        ),
        nmse=finite(evidence.nmse) if evidence is not None else None,
        stop_reason=record.cost.stop_reason if record is not None else None,
        prior_knowledge=files.job.prior_knowledge if files.job is not None else None,
        lineage=files.job.lineage if files.job is not None else None,
    )


def _equation(record: RunRecord) -> Equation | None:
    formatted = kd.format_record_equation(record)
    return None if formatted is None else _as_equation(formatted)


def _law_options(record: RunRecord) -> dict[str, Any]:
    searched = kd.format_record_equation(record)
    if searched is None:
        return {}
    fit = record.evidence.catalog_fit
    assert fit is not None
    evolution = fit["form"] == "EVOLUTION"
    return {
        "lhs": searched.lhs,
        "coordinates": (fit["lhs_spec"]["axis"],) if evolution else (),
    }


def refitted_equation(
    record: RunRecord, terms: Sequence[str], coefficients: Sequence[float]
) -> Equation:
    options = _law_options(record)
    assert options
    return _as_equation(kd.format_pde(terms, coefficients, as_computed=True, **options))


def _printed(formatted: kd.FormattedEquation) -> list[tuple[sympy.Expr, sympy.Expr]]:
    if formatted.rhs == 0:
        return []
    parts = [part.as_coeff_Mul() for part in formatted.rhs.as_ordered_terms()]
    return [(term, coefficient) for coefficient, term in parts]


def _as_equation(formatted: kd.FormattedEquation) -> Equation:
    return Equation(
        latex=formatted.latex,
        lhs_latex=str(sympy.latex(formatted.sympy_expr.lhs)),
        terms=[
            EquationTerm(latex=str(sympy.latex(term)), coefficient=float(coefficient))
            for term, coefficient in _printed(formatted)
        ],
    )


def run_law(run_dir: Path, record: RunRecord) -> tuple[list[str], list[float] | None]:
    stage = read_coefficients(run_dir)
    if stage is not None and stage.refused is None:
        return stage.terms, stage.coefficients
    return record.evidence.support or [], _fitted_coefficients(record)


def _fitted_coefficients(record: RunRecord) -> list[float] | None:
    fitted = record.evidence.coefficients or []
    finite_ones = [value for value in fitted if value is not None]
    complete = len(finite_ones) == len(record.evidence.support or [])
    return finite_ones if complete else None


def _column(term: str, options: dict[str, Any]) -> sympy.Expr:
    coordinates = options.get("coordinates", ())
    read = kd.to_sympy(term, as_computed=True, coordinates=coordinates)
    return read.as_coeff_Mul()[1]


def _as_printed(code: str, term: sympy.Expr, options: dict[str, Any]) -> str:
    if _column(code, options) == term:
        return code
    try:
        printed = kd.from_sympy(term)
    except ValueError:
        return code
    return code if _BEYOND_THIRD_ORDER.search(printed) else printed


def _fitted_terms(record: RunRecord) -> list[str]:
    support = record.evidence.support or []
    coefficients = _fitted_coefficients(record)
    if coefficients is None:
        return []
    options = _law_options(record)
    formatted = kd.format_pde(support, coefficients, as_computed=True, **options)
    shown = kd.printed_terms(support, coefficients, **options)
    if not len(support) == len(shown) == len(_printed(formatted)):
        return support
    refitted = {
        _column(_as_printed(code, term, options), options)
        for (code, _), (term, _) in zip(shown, _printed(formatted), strict=True)
    }
    return [] if refitted == {_column(term, options) for term in support} else support


def shown_terms(
    record: RunRecord,
    terms: Sequence[str],
    coefficients: Sequence[float],
    dataset: kd.PDEDataset | None = None,
) -> tuple[dict[str, str], bool]:
    options = _law_options(record)
    formatted = kd.format_pde(terms, coefficients, as_computed=True, **options)
    printed = [term for term, _ in _printed(formatted)]
    shown = kd.printed_terms(terms, coefficients, **options)
    if len(shown) == len(printed):
        latex = [str(sympy.latex(term)) for term in printed]
        codes = [code for code, _ in shown]
        if dataset is None:
            return dict(zip(codes, latex, strict=True)), False
        direct = [
            _as_printed(code, term, options)
            for code, term in zip(codes, printed, strict=True)
        ]
        for columns in (direct, codes):
            if _is_the_law(columns, terms, coefficients, dataset, options):
                return dict(zip(columns, latex, strict=True)), False
    fitted = kd.printed_terms(terms, coefficients, dataset=dataset, **options)
    return {code: kd_name(code) for code, _ in fitted}, True


def _is_the_law(
    columns: list[str],
    terms: Sequence[str],
    coefficients: Sequence[float],
    dataset: kd.PDEDataset,
    options: dict[str, Any],
) -> bool:
    shown = kd.printed_terms(terms, coefficients, **options)
    new = {
        column: 1e-12 * weight
        for column, (code, weight) in zip(columns, shown, strict=True)
        if column != code
    }
    used = kd.printed_terms(
        [*terms, *new], [*coefficients, *new.values()], dataset=dataset, **options
    )
    return [code for code, _ in used] == columns


def as_measured(record: RunRecord, terms: dict[str, str]) -> dict[str, str]:
    options = _law_options(record)

    def is_printed(code: str, latex: str) -> bool:
        column = _column(code, options)
        formatted = kd.format_pde([code], [1.0], as_computed=True, **options)

        return [term for term, _ in _printed(formatted)] == [column] and all(
            sympy.latex(symbol) in latex for symbol in column.free_symbols
        )

    return {
        code: latex if is_printed(code, latex) else kd_name(code)
        for code, latex in terms.items()
    }


def kd_name(term: str) -> str:
    text = term.replace("_", r"\_")
    return rf"\texttt{{{text}}}"


def _cost(record: RunRecord) -> RunCost:
    cost = record.cost
    return RunCost(
        wallclock_seconds=cost.wallclock_seconds,
        search_seconds=cost.search_seconds,
        preprocessing_seconds=cost.preprocessing_seconds,
        surrogate_train_seconds=cost.surrogate_train_seconds,
        cpu_seconds=cost.cpu_seconds,
        tokens_in=cost.tokens_in,
        tokens_out=cost.tokens_out,
        peak_rss_bytes=cost.peak_rss_bytes,
        device=cost.device,
        iterations=cost.iterations,
        max_iterations=cost.max_iterations,
    )


def _convergence(record: RunRecord, recorder: dict[str, Any]) -> Convergence | None:
    series = recorder.get(BEST_SCORE_KEY)
    if not series:
        return None
    return Convergence(
        score_kind=record.evidence.score_kind,
        score_direction=direction_of(record.evidence.score_direction),
        iterations=list(range(len(series))),
        best_score=[finite(value) for value in series],
    )


def _hostname(files: RunFiles) -> str | None:
    if files.job is None:
        return None
    launch = files.run_dir.parent.parent / "jobs" / files.job.job_id / "launch.json"
    if not launch.is_file():
        return None
    return LaunchRecord.model_validate_json(launch.read_text(encoding="utf-8")).hostname


def _has_checkpoints(files: RunFiles) -> bool:
    if not files.ended:
        return False
    try:
        return bool(kd.eligible_checkpoint_iterations(files.run_dir / CHECKPOINTS_DIR))
    except kd.CheckpointManifestError:


        logger.warning("unreadable checkpoint ledger in %s", files.run_dir)
        return False


def project_run(request: RunProjectionRequest) -> RunDetail:
    run_dir = Path(request.run_dir)
    files = read_run_files(run_dir, Path(request.job_dir) if request.job_dir else None)
    summary = summarize(request, files)
    record = files.record
    recorder = files.recorder
    convergence = (
        _convergence(record, recorder)
        if record is not None and recorder is not None
        else None
    )
    candidates = (
        _candidates(record, recorder, None)
        if record is not None and recorder is not None
        else None
    )
    evidence = record.evidence if record is not None else None
    environment = files.environment
    searched = _equation(record) if record is not None else None
    refit = files.coefficients.equation if files.coefficients is not None else None
    return RunDetail(
        **summary.model_dump(),
        equation=searched if refit is None else refit,
        searched_equation=None if refit is None else searched,
        fitted_terms=_fitted_terms(record) if record is not None else [],
        metrics=(
            RunMetrics(
                nmse=finite(evidence.nmse),
                mse=finite(evidence.mse),
                r2=finite(evidence.r2),
                complexity=evidence.complexity,
            )
            if evidence is not None
            else None
        ),
        cost=_cost(record) if record is not None else None,
        config=record.run_spec.config if record is not None else None,
        convergence=convergence,
        candidates=candidates,
        sketch_outcome=None,
        provenance=Provenance(
            kd_version=record.run_spec.kd_version if record is not None else None,
            config_hash=files.manifest.get("config_hash") if files.manifest else None,
            record_hash=record.record_hash if record is not None else None,
            hostname=_hostname(files),
            run_dir=str(run_dir),
            environment=(
                {
                    str(key): str(value)
                    for key, value in environment["environment"].items()
                }
                if environment is not None
                else None
            ),
        ),
        availability=RunAvailability(
            record=record is not None,
            convergence=convergence is not None,
            candidates=candidates is not None,
            report=files.ended and (run_dir / REPORT_FILE).is_file(),
            result_file=files.ended and (run_dir / RESULT_FILE).is_file(),
            checkpoints=_has_checkpoints(files),
        ),
        request=_fit_request(files),
    )







def _candidates(
    record: RunRecord, recorder: dict[str, Any], iteration: int | None
) -> CandidateList | None:
    evidence = record.evidence
    kind = evidence.score_kind
    direction = direction_of(evidence.score_direction)
    expressions = recorder.get(_TOPK_EXPRESSIONS)
    if expressions:
        iterations = [index for index, row in enumerate(expressions) if row]
        if not iterations:
            return None
        chosen = iterations[-1] if iteration is None else iteration
        if chosen not in iterations:
            raise ValueError(
                f"no candidates were kept for iteration {chosen}; iterations with "
                f"candidates are {iterations[0]} to {iterations[-1]}"
            )
        rows = []
        for rank, (score, terms, lhs) in enumerate(
            zip(
                recorder[_TOPK_SCORES][chosen],
                recorder[_TOPK_TERMS][chosen],
                recorder[_TOPK_LHS][chosen],
                strict=True,
            ),
            start=1,
        ):
            shown = _candidate_terms(terms, lhs)
            rows.append(
                Candidate(
                    rank=rank,
                    equation_latex=(
                        f"{_latex(lhs)} = {sympy.latex(sympy.Add(*shown))}"
                    ),
                    score=finite(score),
                    complexity=len(shown),
                )
            )
        return CandidateList(
            form="top_k",
            score_kind=kind,
            score_direction=direction,
            iteration=chosen,
            iterations=iterations,
            rows=rows,
        )
    front = recorder.get(_PARETO_EXPRESSIONS)
    if not front:
        return None
    formatted = kd.format_record_equation(record)
    lhs = f"{formatted.lhs} = " if formatted is not None else ""


    scores = recorder.get(_PARETO_NMSE) or recorder[_PARETO_LOSS]
    rows = [
        Candidate(
            rank=rank,
            equation_latex=expression_latex(f"{lhs}{expression}"),
            score=finite(score),
            complexity=complexity,
        )
        for rank, (expression, score, complexity) in enumerate(
            zip(front[-1], scores[-1], recorder[_PARETO_COMPLEXITY][-1], strict=True),
            start=1,
        )
    ]
    return CandidateList(
        form="pareto",
        score_kind=kind,
        score_direction=direction,
        iteration=None,
        iterations=[],
        rows=rows,
    )


def _candidate_terms(terms: Sequence[str], lhs: str) -> list[sympy.Expr]:
    shown: dict[sympy.Expr, sympy.Expr] = {}
    for index in range(len(terms)):
        alone = [float(index == other) for other in range(len(terms))]
        part = _printed(kd.format_pde(terms, alone, lhs=lhs, as_computed=True))
        for term, factor in part:
            kept = len(part) > 1 and term not in shown
            shown[term] = factor * term if kept else term
    return list(shown.values())


def project_candidates(request: CandidatesRequest) -> CandidateList:
    run_dir = Path(request.run_dir)
    record = sealed_record(run_dir)
    if record is None or not (run_dir / "recorder.json").is_file():
        raise ValueError("the run has no sealed record and recorder, so no candidates")
    recorder = _read_json(run_dir / "recorder.json")
    candidates = _candidates(record, recorder, request.iteration)
    if candidates is None:
        raise ValueError("this search kept no candidate list")
    return candidates







def _algorithm_of(run_dir: Path) -> str | None:
    manifest_path = run_dir / MANIFEST_FILE
    if manifest_path.is_file():
        return str(read_manifest(run_dir)["instrument"])
    checkpoints = run_dir / CHECKPOINTS_DIR
    if not checkpoints.is_dir():
        return None
    entries = kd.load_checkpoint_manifest(checkpoints)
    return entries[0].algorithm if entries else None


def resume_safe_params(schema: dict[str, Any]) -> list[str]:
    names = [
        field["facade_param"] or field["name"]
        for field in schema["fields"]
        if field["resume_tier"] == "resume_safe"
    ]
    budget = any(param["name"] == "generations" for param in schema["facade_params"])
    if budget and "generations" not in names and not schema["one_shot"]:
        names.append("generations")
    return names


def _values_ran(files: RunFiles, checkpoint: Path) -> dict[str, Any]:
    if files.record is None:

        payload = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=False
        )
        return dict(payload["config"])
    values = dict(files.record.run_spec.config)
    if files.record.cost.max_iterations is not None:
        values["generations"] = files.record.cost.max_iterations
    return values


def kept_params(
    files: RunFiles, checkpoint: Path, schema: dict[str, Any]
) -> dict[str, Any]:
    request = _fit_request(files)
    assert request is not None
    ran = _values_ran(files, checkpoint)

    settable = [
        (field["name"], field["name"], field["default"])
        for field in schema["fields"]
        if field["settable_from"] == "json"
    ] + [
        (param["name"], param["config_field"] or param["name"], param["default"])
        for param in schema["facade_params"]
        if param["effect"] in ("config_field", "max_iterations")
        and param["name"] != "seed"
    ]
    modes = [m for m in schema["modes"] if request.mode in (None, m["name"])]
    return {
        name: ran[field]
        for name, field, default in settable
        if name not in request.params
        and field in ran
        and not any(field in mode["refused_fields"] for mode in modes)
        and any(
            ran[field] != mode["default_overrides"].get(field, default)
            for mode in modes
        )
    }


def list_checkpoints(request: CheckpointsRequest) -> CheckpointList:
    run_dir = Path(request.run_dir)
    algorithm = _algorithm_of(run_dir)
    if algorithm is None:
        return CheckpointList(
            run_id=request.run_id,
            resumable=False,
            reason="the run wrote no manifest and no checkpoint",
            unit=None,
            checkpoints=[],
            resume_safe_params=[],
            kept_params={},
        )
    schema = next(s for s in kd.instrument_schemas() if s["algorithm"] == algorithm)
    segmentation = schema["segmentation"]

    def refused(reason: str) -> CheckpointList:
        return CheckpointList(
            run_id=request.run_id,
            resumable=False,
            reason=reason,
            unit=segmentation["unit"],
            checkpoints=[],
            resume_safe_params=[],
            kept_params={},
        )

    if segmentation["archive"] != "progress":
        return refused(
            f"{algorithm} keeps no search progress to resume: its checkpoint "
            "holds a finished fit."
        )
    checkpoint_dir = run_dir / CHECKPOINTS_DIR
    try:
        iterations = kd.eligible_checkpoint_iterations(checkpoint_dir)
        if not iterations:
            kd.resolve_checkpoint(checkpoint_dir)
    except (kd.CheckpointManifestError, kd.CheckpointSelectionError) as error:
        return refused(str(error))
    return CheckpointList(
        run_id=request.run_id,
        resumable=True,
        reason=None,
        unit=segmentation["unit"],
        checkpoints=[
            CheckpointInfo(
                iteration=iteration,
                size_bytes=kd.resolve_checkpoint(checkpoint_dir, iteration)
                .path.stat()
                .st_size,
            )
            for iteration in iterations
        ],
        resume_safe_params=resume_safe_params(schema),
        kept_params=(
            {}
            if request.job_dir is None
            else kept_params(
                read_run_files(run_dir, Path(request.job_dir)),
                kd.resolve_checkpoint(checkpoint_dir).path,
                schema,
            )
        ),
    )
