
from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from kd.core.platform.sketch_compile import SKETCH_CONFIG_KEY
from kd.data.denoising import DENOISE_CONFIG_KEY
from kd.search.registry import algorithm_execution_identity
from kd.search.resume_policy import config_artifact_overlay
from kd.search.run_spec import (
    CONFIG_CANON_SCHEME,
    ConfigCanonicalizationError,
    canonicalize_config,
)

if TYPE_CHECKING:
    from kd.search.protocol import DiscoveryTask

logger = logging.getLogger(__name__)

__all__ = [
    "CHECKPOINT_VERSION",
    "atomic_torch_save",
    "build_checkpoint_payload",
]

CHECKPOINT_VERSION = 1
_CHECKPOINT_PATTERN = "checkpoint_{iteration:06d}.pt"
_CHECKPOINT_FINAL = "checkpoint_final.pt"



_CHECKPOINT_TMP_SUFFIX = ".tmp"


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_name(path.name + _CHECKPOINT_TMP_SUFFIX)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            logger.debug("Failed to clean up staging file %s", tmp_path)
        raise


def build_checkpoint_payload(
    iteration: int,
    algorithm: Any,
    *,
    task: DiscoveryTask | None = None,
    dataset_fingerprint: str | None = None,
    denoising: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    config_snapshot = _config_snapshot(algorithm)
    if task is not None and config_snapshot is not None:
        config_snapshot[SKETCH_CONFIG_KEY] = canonicalize_config(task.payload)
    if denoising is not None and config_snapshot is not None:
        config_snapshot[DENOISE_CONFIG_KEY] = canonicalize_config(dict(denoising))
    return {
        "version": CHECKPOINT_VERSION,
        "iteration": iteration,
        "algorithm_state": algorithm.state,
        "best_score": algorithm.best_score,
        "best_expression": algorithm.best_expression,
        "algorithm": _algorithm_name(algorithm),
        "config": config_snapshot,
        "config_canon_scheme": (
            CONFIG_CANON_SCHEME if config_snapshot is not None else None
        ),
        "dataset_fingerprint": dataset_fingerprint,
    }


def _config_snapshot(algorithm: Any) -> dict[str, Any] | None:
    config = algorithm.config
    if not isinstance(config, Mapping):
        raise TypeError(
            "checkpoint writer requires a Mapping algorithm.config; "
            f"got {type(config).__name__}"
        )




    descriptor = getattr(algorithm, "descriptor", None)
    if descriptor is None:
        raise TypeError(
            "checkpoint writer requires algorithm.descriptor (an "
            "InstrumentDescriptor declaring config_artifact_keys); "
            f"got {type(algorithm).__name__} without one"
        )
    try:
        snapshot = canonicalize_config(
            {
                **config,
                **algorithm_execution_identity(algorithm, _algorithm_name(algorithm)),
            }
        )
    except ConfigCanonicalizationError:
        return None
    keys = descriptor.config_artifact_keys
    if keys:

        artifacts = getattr(algorithm, "artifacts", None)
        config_artifact_overlay(snapshot, keys, artifacts)
    return snapshot


def _algorithm_name(algorithm: Any) -> str | None:
    config = algorithm.config
    if not isinstance(config, Mapping):
        raise TypeError(
            "checkpoint writer requires a Mapping algorithm.config; "
            f"got {type(config).__name__}"
        )
    name = config.get("algorithm")
    return name if isinstance(name, str) else None
