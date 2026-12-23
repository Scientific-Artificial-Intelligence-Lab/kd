
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

__all__ = ["SCHEMA_REGISTRY", "SchemaEntry"]


@dataclass(frozen=True)
class SchemaEntry:

    version: int
    module: str


SCHEMA_REGISTRY: Final[Mapping[str, SchemaEntry]] = {

    "kd-surrogate-v1": SchemaEntry(1, "kd.models.serialize"),

    "kd-tabular-npz-v1": SchemaEntry(1, "kd.data.tabular_file"),
    "kd-scattered-npz-v1": SchemaEntry(1, "kd.data.layouts.scattered_npz"),
    "kd-trajectory-regression-v1": SchemaEntry(1, "kd.data.trajectory_regression"),
    "kd-trajectories-v1": SchemaEntry(1, "kd.data.trajectory"),
    "kd-network-smoothing-v1": SchemaEntry(1, "kd.data.network_smoothing"),
    "kd-denoise-v1": SchemaEntry(1, "kd.data.denoising"),



    "kd-fd-v2": SchemaEntry(2, "kd._refit_frame"),
    "kd-fd2-v1": SchemaEntry(1, "kd._refit_frame"),
    "kd-autograd-v1": SchemaEntry(1, "kd._refit_frame"),
    "kd-weak-v2": SchemaEntry(2, "kd._weak_form"),

    "kd-term-v1": SchemaEntry(1, "kd.core.equation.library"),
    "kd-termlib-v1": SchemaEntry(1, "kd.core.equation.library"),
    "kd-lawsig-v2": SchemaEntry(2, "kd.core.equation.signature"),
    "kd-sketch-v1": SchemaEntry(1, "kd.core.equation.sketch"),
    "kd-sketch-v2": SchemaEntry(2, "kd.core.equation.sketch"),
    "kd-sketch-spec-v1": SchemaEntry(1, "kd.core.equation.sketch_input"),
    "kd-verification-v1": SchemaEntry(1, "kd.core.verify"),

    "kd-config-v1": SchemaEntry(1, "kd.search.run_spec"),
    "kd-runspec-v1": SchemaEntry(1, "kd.search.run_spec"),
    "kd-rundir-v1": SchemaEntry(1, "kd.search.run_dir"),
    "kd-runcat-v1": SchemaEntry(1, "kd.search.run_catalog"),
    "kd-iterevent-v1": SchemaEntry(1, "kd.search.iteration_events"),



    "kd-runphase-v1": SchemaEntry(1, "kd.search.iteration_events"),
    "kd-ckptman-v1": SchemaEntry(2, "kd.search._checkpoint_manifest_verify"),
    "kd-confighash-v1": SchemaEntry(1, "kd.search._checkpoint_manifest_verify"),
    "kd-record-v1": SchemaEntry(2, "kd.search.records"),
    "kd-evidence-v1": SchemaEntry(2, "kd.search.records"),
    "kd-torch-module-v1": SchemaEntry(1, "kd.search._torch_module_artifact"),
    "kd-field-model-v1": SchemaEntry(1, "kd.search.sga.plugin"),
    "kd-sketch-outcome-v1": SchemaEntry(1, "kd.search.sketch_outcome"),



    "kd-evaluate-terms-full-grid-v1": SchemaEntry(1, "kd.search.descriptor"),
    "kd-frame-surrogate-field-v1": SchemaEntry(1, "kd.search.descriptor"),
    "kd-frame-native-internal-v1": SchemaEntry(1, "kd.search.descriptor"),

    "kd-plan-v1": SchemaEntry(1, "kd.harness.plan"),
    "kd-consensus-v1": SchemaEntry(1, "kd.harness.consensus"),
    "kd-stratum-rules-v2": SchemaEntry(2, "kd.harness.consensus"),
    "kd-eligibility-rules-v1": SchemaEntry(1, "kd.harness.consensus"),
}
