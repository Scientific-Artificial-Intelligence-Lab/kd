
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast

import torch

from kd.core.expr.stencil_margins import by_order_margins, trimmed_rows
from kd.core.platform.builder import PlatformBuilder
from kd.core.platform.requirements import DerivativeReqs
from kd.data.schema import compute_dataset_fingerprint

if TYPE_CHECKING:
    from torch import Tensor

    from kd.core.executor.context import ExecutionContext
    from kd.data.schema import PDEDataset
    from kd.models import StoredSurrogate
    from kd.search.protocol import PlatformComponents

__all__ = [
    "RefitFrame",
    "Trim",
    "build_components",
    "check_frame_arguments",
    "make_frame",
    "require_source_binding",
    "resolve_rows",
    "unmodeled_field_reasons",
]

Trim = int | Mapping[str, int] | Literal["by_order"]










FD_IMPLEMENTATION: Final[str] = "kd-fd-v2"
FD2_IMPLEMENTATION: Final[str] = "kd-fd2-v1"
AUTOGRAD_IMPLEMENTATION: Final[str] = "kd-autograd-v1"




_SOURCE_KEYS: Final[tuple[str, ...]] = ("dataset", "target_sha256")


@dataclass(frozen=True)
class RefitFrame:

    input_identity: str
    lhs_field: str
    lhs_axis: str
    lhs_order: int
    field_source: str
    derivative_method: str
    implementation: str
    surrogate_identity: Mapping[str, Any] | None
    trim: Mapping[str, int]
    rows_sha256: str | None
    n_samples: int
    condition_number_basis: str
    extension: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if self.extension is None:
            del record["extension"]
        return record


class FrameDeclaration(Protocol):

    @property
    def name(self) -> str: ...
    @property
    def implementation(self) -> str: ...
    @property
    def field_source(self) -> str: ...
    @property
    def condition_number_basis(self) -> str: ...
    @property
    def row_selection(self) -> bool: ...
    @property
    def stencil_trim(self) -> bool: ...
    @property
    def surrogate(self) -> Literal["refused", "required"]: ...
    @property
    def weak_options(self) -> bool: ...


def check_frame_arguments(
    method: FrameDeclaration,
    *,
    trim: Trim,
    rows: Tensor | None,
    surrogate: StoredSurrogate | None,
    weak: object | None,
) -> None:
    _check_trim_value(trim)
    trimmed = not _trim_is_zero(trim)
    if not method.row_selection:
        if rows is not None:
            raise ValueError(f"method={method.name!r}: rows is refused")
        if trimmed:
            raise ValueError(f"method={method.name!r}: trim is refused")
    if weak is not None and not method.weak_options:
        raise ValueError(f"method={method.name!r}: weak options are refused")
    if method.surrogate == "refused" and surrogate is not None:
        raise ValueError(f"method={method.name!r}: surrogate is refused")
    if method.surrogate == "required" and surrogate is None:
        raise ValueError(f"method={method.name!r} needs surrogate=<a stored surrogate>")
    if trimmed and rows is not None:
        raise ValueError("trim and rows select rows two ways; set only one of them")
    if trim == "by_order" and not method.stencil_trim:
        raise ValueError(f"method={method.name!r}: trim='by_order' requires stencils")


def _check_trim_value(trim: Trim) -> None:
    if isinstance(trim, str):
        if trim != "by_order":
            raise ValueError(
                f"trim must be an int, a mapping or 'by_order'; got {trim!r}"
            )
        return
    counts = trim.values() if isinstance(trim, Mapping) else (trim,)
    if any(count < 0 for count in counts):
        raise ValueError(f"trim counts must be nonnegative; got {trim!r}")


def _trim_is_zero(trim: Trim) -> bool:
    if isinstance(trim, str):
        return False
    if isinstance(trim, Mapping):
        return all(count == 0 for count in trim.values())
    return trim == 0


def build_components(
    dataset: PDEDataset,
    *,
    max_order: int,
    lhs_order: int,
    provider_kind: str,
    surrogate: StoredSurrogate | None = None,
) -> PlatformComponents:
    if surrogate is None:
        reqs = DerivativeReqs(
            provider_kind=provider_kind,
            max_atomic_order=max_order,
            lhs_order=lhs_order,
        )
    else:
        reqs = DerivativeReqs(
            provider_kind=provider_kind,
            max_atomic_order=max_order,
            lhs_order=lhs_order,
            needs_surrogate=True,
            surrogate_model=surrogate.module,
        )
    return PlatformBuilder(dataset, reqs, compute_condition_number=True).build()


def require_source_binding(dataset: PDEDataset, surrogate: StoredSurrogate) -> None:
    if surrogate.identity is None:
        raise ValueError(
            f"surrogate {surrogate.path} carries no identity, so the dataset it "
            "was trained on cannot be verified; save it with an identity "
            "(Model.train_surrogate(save_to=...))"
        )


    from kd.search.dlga.config import DLGAConfig
    from kd.search.dlga.surrogate_store import dlga_surrogate_identity

    expected = dlga_surrogate_identity(dataset, DLGAConfig())
    differing = [
        key for key in _SOURCE_KEYS if surrogate.identity.get(key) != expected[key]
    ]
    if differing:
        raise ValueError(
            f"surrogate {surrogate.path} was trained on another dataset; "
            f"differing identity keys: {differing}"
        )


def unmodeled_field_reasons(
    terms: Sequence[str], dataset: PDEDataset
) -> dict[str, str]:

    from kd.search.dlga.plugin import _unmodeled_field_terms

    lhs = dataset.lhs_field
    return {
        term: (
            f"reads {sorted(fields)}; method='autograd' takes values and "
            f"derivatives from the model of the LHS field {lhs!r} only"
        )
        for term, fields in _unmodeled_field_terms(tuple(terms), dataset).items()
    }


def resolve_rows(
    components: PlatformComponents,
    *,
    trim: Trim,
    rows: Tensor | None,
    terms: Sequence[str],
    lhs_order: int,
) -> tuple[dict[str, int], Tensor | None, str | None]:
    dataset = components.dataset
    axes = cast(list[str], dataset.axis_order)
    if rows is not None:
        return dict.fromkeys(axes, 0), rows, _rows_sha256(rows)
    if trim == "by_order":
        context = cast("ExecutionContext", components.context)
        margins = by_order_margins(context, terms, lhs_order=lhs_order)
    elif isinstance(trim, Mapping):
        unknown = sorted(set(trim) - set(axes))
        if unknown:
            raise ValueError(f"trim names axes the dataset lacks: {unknown}")
        margins = {axis: int(trim.get(axis, 0)) for axis in axes}
    else:
        margins = dict.fromkeys(axes, int(trim))
    return margins, trimmed_rows(dataset, margins), None


def _rows_sha256(rows: Tensor) -> str:
    indices = rows.flatten().nonzero().flatten() if rows.dtype == torch.bool else rows
    data = indices.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def make_frame(
    components_dataset: PDEDataset,
    *,
    method: FrameDeclaration,
    lhs_order: int,
    trim: Mapping[str, int],
    n_samples: int,
    rows_sha256: str | None = None,
    surrogate: StoredSurrogate | None = None,
) -> RefitFrame:
    return RefitFrame(
        input_identity=compute_dataset_fingerprint(components_dataset),
        lhs_field=components_dataset.lhs_field,
        lhs_axis=components_dataset.lhs_axis,
        lhs_order=lhs_order,
        field_source=method.field_source,
        derivative_method=method.name,
        implementation=method.implementation,
        surrogate_identity=None if surrogate is None else surrogate.identity,
        trim=dict(trim),
        rows_sha256=rows_sha256,
        n_samples=n_samples,
        condition_number_basis=method.condition_number_basis,
    )
