
from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from kd.core.jsonsafe import NO_MEASUREMENT
from kd.search.checkpoint_manifest import (
    FINAL_STATUS_COMPLETED,
    FINAL_STATUS_CRASHED,
    KIND_FINAL,
    KIND_PERIODIC,
    CheckpointManifestError,
    CheckpointManifestWriter,
    build_manifest_entry,
)
from kd.search.checkpoint_payload import (
    _CHECKPOINT_FINAL,
    _CHECKPOINT_PATTERN,
    atomic_torch_save,
    build_checkpoint_payload,
)
from kd.search.protocol import DeadlineAwareSearchAlgorithm
from kd.search.recorder import BEST_SCORE_KEY

if TYPE_CHECKING:
    from kd.core.evaluator import EvaluationResult
    from kd.search.protocol import DiscoveryTask, SearchAlgorithm
    from kd.search.recorder import VizRecorder

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "EvaluationBudgetCallback",
    "LoggingCallback",
    "RunnerCallback",
    "VizDataCollector",
    "WallClockBudgetCallback",
]





_MIN_EVERY_N = 1







@runtime_checkable
class RunnerCallback(Protocol):

    def on_experiment_start(self, algorithm: SearchAlgorithm) -> None:
        ...

    def on_iteration_start(self, iteration: int, algorithm: SearchAlgorithm) -> None:
        ...

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: SearchAlgorithm,
        candidates: list[str],
        results: list[EvaluationResult],
    ) -> None:
        ...

    def on_experiment_end(self, algorithm: SearchAlgorithm) -> None:
        ...

    @property
    def should_stop(self) -> bool:
        ...







class LoggingCallback:

    def __init__(self, every_n: int = 1) -> None:
        if every_n < _MIN_EVERY_N:
            raise ValueError(f"every_n must be >= 1, got {every_n}")
        self._every_n = every_n

    @property
    def should_stop(self) -> bool:
        return False

    def on_experiment_start(self, algorithm: Any) -> None:
        logger.info("Experiment started")

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        if iteration % self._every_n == 0:
            logger.info(
                "Iteration %d: best_score=%.6g, best_expression='%s'",
                iteration,
                algorithm.best_score,
                algorithm.best_expression,
            )

    def on_experiment_end(self, algorithm: Any) -> None:
        logger.info(
            "Experiment ended: best_score=%.6g, best_expression='%s'",
            algorithm.best_score,
            algorithm.best_expression,
        )


class VizDataCollector:

    def __init__(self, recorder: VizRecorder) -> None:
        self._recorder = recorder

    @property
    def recorder(self) -> VizRecorder:
        return self._recorder

    @property
    def should_stop(self) -> bool:
        return False

    def on_experiment_start(self, algorithm: Any) -> None:
        pass

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        best_score = (
            algorithm.best_score if algorithm.best_expression else NO_MEASUREMENT
        )
        self._recorder.log(BEST_SCORE_KEY, best_score)
        self._recorder.log("_best_expr", algorithm.best_expression)
        self._recorder.log("_n_candidates", len(candidates))

    def on_experiment_end(self, algorithm: Any) -> None:
        pass







def _initial_best(mode: Literal["min", "max"]) -> float:
    if mode == "min":
        return float("inf")
    return float("-inf")


class EarlyStoppingCallback:

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-6,
        mode: Literal["min", "max"] = "min",
    ) -> None:
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self._patience = patience
        self._min_delta = min_delta
        self._mode = mode
        self._best: float = _initial_best(mode)
        self._counter: int = 0
        self._should_stop: bool = False

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    @property
    def mode(self) -> Literal["min", "max"]:
        return self._mode

    def on_experiment_start(self, algorithm: Any) -> None:
        self._best = _initial_best(self._mode)
        self._counter = 0
        self._should_stop = False

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_experiment_end(self, algorithm: Any) -> None:
        pass

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        score = algorithm.best_score


        if math.isnan(score):
            self._counter += 1
        elif self._is_improvement(score):
            self._best = score
            self._counter = 0
        else:
            self._counter += 1



        if (
            self._counter > 0
            and self._counter >= self._patience
            and not self._should_stop
        ):
            self._should_stop = True
            logger.info(
                "Early stopping at iteration %d (patience=%d)",
                iteration,
                self._patience,
            )

    def _is_improvement(self, score: float) -> bool:
        if self._mode == "min":
            return score < self._best - self._min_delta

        return score > self._best + self._min_delta







class WallClockBudgetCallback:

    def __init__(self, max_seconds: float, *, started_at: float | None = None) -> None:
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError(
                f"max_seconds must be positive and finite, got {max_seconds}"
            )
        self._max_seconds = max_seconds
        self._fixed_origin = started_at is not None
        self._started: float = time.perf_counter() if started_at is None else started_at

    @property
    def should_stop(self) -> bool:
        return time.perf_counter() - self._started > self._max_seconds

    @property
    def max_seconds(self) -> float:
        return self._max_seconds

    @property
    def deadline(self) -> float:
        return self._started + self._max_seconds

    def on_experiment_start(self, algorithm: Any) -> None:
        if not self._fixed_origin:
            self._started = time.perf_counter()
        if isinstance(algorithm, DeadlineAwareSearchAlgorithm):
            algorithm.set_wall_clock_deadline(self.deadline)

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        pass

    def on_experiment_end(self, algorithm: Any) -> None:
        pass







class EvaluationBudgetCallback:

    def __init__(self, max_evaluations: int) -> None:


        if isinstance(max_evaluations, bool) or not isinstance(
            max_evaluations, Integral
        ):
            raise ValueError(
                f"max_evaluations must be an integer, got {max_evaluations!r}"
            )
        if max_evaluations <= 0:
            raise ValueError(f"max_evaluations must be > 0, got {max_evaluations}")


        self._max_evaluations: int = int(max_evaluations)
        self._evaluations: int = 0

    @property
    def should_stop(self) -> bool:
        return self._evaluations >= self._max_evaluations

    @property
    def max_evaluations(self) -> int:
        return self._max_evaluations

    @property
    def evaluations(self) -> int:
        return self._evaluations

    def on_experiment_start(self, algorithm: Any) -> None:
        self._evaluations = 0

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        self._evaluations += len(results)

    def on_experiment_end(self, algorithm: Any) -> None:
        pass







class CheckpointCallback:

    def __init__(
        self,
        directory: Path,
        every_n: int = 10,
        keep_last_n: int | None = None,
        lineage: dict[str, Any] | None = None,
        task: DiscoveryTask | None = None,
        dataset_fingerprint: str | None = None,
    ) -> None:
        if every_n < _MIN_EVERY_N:
            raise ValueError(f"every_n must be >= 1, got {every_n}")


        if keep_last_n is not None and (
            type(keep_last_n) is not int or keep_last_n < 1
        ):
            raise ValueError(
                f"keep_last_n must be an int >= 1 or None, got {keep_last_n!r}"
            )
        self._directory = Path(directory)
        self._every_n = every_n
        self._keep_last_n = keep_last_n
        self._lineage = lineage
        self._task = task
        self._dataset_fingerprint = dataset_fingerprint
        self._denoising: Mapping[str, Any] | None = None





        self._last_iteration: int = -1
        self._manifest: CheckpointManifestWriter | None = None

    @property
    def should_stop(self) -> bool:
        return False

    def bind_search_input(
        self,
        *,
        dataset_fingerprint: str | None,
        denoising: Mapping[str, Any] | None,
    ) -> None:
        self._dataset_fingerprint = dataset_fingerprint
        self._denoising = denoising

    def on_experiment_start(self, algorithm: Any) -> None:
        self._manifest = CheckpointManifestWriter.create(
            self._directory, lineage=self._lineage
        )
        self._last_iteration = -1

    def on_iteration_start(self, iteration: int, algorithm: Any) -> None:
        pass

    def on_iteration_updated(self, iteration: int, algorithm: Any) -> None:
        self._last_iteration = iteration

    def on_iteration_end(
        self,
        iteration: int,
        algorithm: Any,
        candidates: list[str],
        results: list[Any],
    ) -> None:
        self._last_iteration = iteration
        if iteration % self._every_n == 0:
            filename = _CHECKPOINT_PATTERN.format(iteration=iteration)
            manifest = self._require_manifest()
            payload = (
                build_checkpoint_payload(
                    iteration,
                    algorithm,
                    dataset_fingerprint=self._dataset_fingerprint,
                    denoising=self._denoising,
                )
                if self._task is None
                else build_checkpoint_payload(
                    iteration,
                    algorithm,
                    task=self._task,
                    dataset_fingerprint=self._dataset_fingerprint,
                    denoising=self._denoising,
                )
            )
            atomic_torch_save(payload, self._directory / filename)
            manifest.append(
                build_manifest_entry(
                    payload,
                    filename=filename,
                    kind=KIND_PERIODIC,
                    final_status=None,
                )
            )
            if self._keep_last_n is not None:
                manifest.prune_periodic(self._keep_last_n)
            logger.debug("Saved checkpoint to %s", self._directory / filename)

    def on_experiment_end(self, algorithm: Any) -> None:
        self.on_experiment_end_status(algorithm, crashed=False)

    def on_experiment_end_status(self, algorithm: Any, *, crashed: bool) -> None:
        manifest = self._require_manifest()
        iteration = max(self._last_iteration, 0)
        payload = (
            build_checkpoint_payload(
                iteration,
                algorithm,
                dataset_fingerprint=self._dataset_fingerprint,
                denoising=self._denoising,
            )
            if self._task is None
            else build_checkpoint_payload(
                iteration,
                algorithm,
                task=self._task,
                dataset_fingerprint=self._dataset_fingerprint,
                denoising=self._denoising,
            )
        )
        atomic_torch_save(payload, self._directory / _CHECKPOINT_FINAL)
        manifest.append(
            build_manifest_entry(
                payload,
                filename=_CHECKPOINT_FINAL,
                kind=KIND_FINAL,
                final_status=(
                    FINAL_STATUS_CRASHED if crashed else FINAL_STATUS_COMPLETED
                ),
            )
        )
        logger.debug(
            "Saved final checkpoint to %s", self._directory / _CHECKPOINT_FINAL
        )

    def _require_manifest(self) -> CheckpointManifestWriter:
        if self._manifest is None:
            raise CheckpointManifestError(
                "CheckpointCallback used before on_experiment_start "
                "(no checkpoint manifest)"
            )
        return self._manifest
