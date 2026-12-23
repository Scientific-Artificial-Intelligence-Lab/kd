"""Dataset schema: data structures for equation and scalar regression discovery.

This module defines the core data structures:
- TaskType: type of problem (PDE, ODE, regression)
- DataTopology: data layout (grid, scattered, tabular)
- AxisInfo: coordinate axis metadata
- FieldData: field values container
- PDEDataset: complete dataset specification

Design principles:
- n-dimensional support: no hardcoded axis names ("x", "t")
- torch.Tensor throughout, device-aware
- Grid topology (dense tensor), Scattered topology (per-point, via
  ``PDEDataset.from_scatter``); see ``topology`` / ``axes`` docs for the
  per-topology meaning of ``axes`` and ``fields`` (Option A storage), and
  Tabular topology (same-length 1-D feature and target columns, no axes)

Note on axis naming:
- Axis names can be arbitrary strings (e.g., "x", "time", "spatial")
- However, derivative symbols like "u_xx" require single-letter axis names
- For compatibility with expression parsing, prefer single-letter names: "x", "t", "y"
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import numpy as np
import torch

from kd.data._factory import (
    annotate_shape_error,
    build_axes_dict,
    build_fields_dict,
    build_scatter_axes_dict,
    default_lhs,
    parse_lhs_spec,
    to_float_tensor,
    validate_scatter_point_shapes,
)
from kd.data._field_names import (
    is_reserved_field_name,
    reserved_field_name_message,
)
from kd.data.regression import TabularDataset
from kd.data.source import DatasetSource
from kd.data.trajectory import TrajectorySet, trajectory_set_fingerprint
from kd.data.xlsx import read_xlsx_columns

logger = logging.getLogger(__name__)


_LARGE_DATA_THRESHOLD_BYTES = 10_000_000


_SAMPLING_STRIDE = 1000


class TaskType(Enum):
    """Type of discovery task."""

    PDE = "pde"
    ODE = "ode"
    REGRESSION = "regression"


class DataTopology(Enum):
    """Data layout topology."""

    GRID = "grid"
    SCATTERED = "scattered"
    TABULAR = "tabular"


@dataclass
class AxisInfo:
    """Coordinate axis information.

    Attributes:
        name: User-defined axis name (e.g., "x", "t", "y")
        values: 1D tensor of coordinate values
        is_periodic: Whether this axis has periodic boundary conditions
        allow_nan: Whether this ingress explicitly permits missing values
    """

    name: str
    values: torch.Tensor
    is_periodic: bool = False
    allow_nan: bool = False

    def __post_init__(self) -> None:
        """Validate axis info."""
        if self.values.dim() != 1:
            raise ValueError(f"AxisInfo values must be 1D, got {self.values.dim()}D")
        if self.values.numel() == 0:
            raise ValueError("AxisInfo values must not be empty")
        if not self.allow_nan and torch.isnan(self.values).any():
            raise ValueError("AxisInfo values must not contain NaN")
        if torch.isinf(self.values).any():
            raise ValueError("AxisInfo values must not contain Inf")


@dataclass
class FieldData:
    """Field data container.

    Attributes:
        name: Field name (e.g., "u", "v")
        values: nD tensor of field values, shape matches axis order
        allow_nan: Whether this ingress explicitly permits missing values
    """

    name: str
    values: torch.Tensor
    allow_nan: bool = False

    def __post_init__(self) -> None:
        """Validate field data."""
        if self.values.dim() < 1:
            raise ValueError(
                f"FieldData values must be at least 1D, got {self.values.dim()}D"
            )
        if self.values.numel() == 0:
            raise ValueError("FieldData values must not be empty")
        if not self.allow_nan and torch.isnan(self.values).any():
            raise ValueError("FieldData values must not contain NaN")
        if torch.isinf(self.values).any():
            raise ValueError("FieldData values must not contain Inf")
        if not self.values.is_floating_point():
            raise TypeError(
                f"FieldData values must be floating-point, got {self.values.dtype}. "
                f"Use .float() or .double() to convert."
            )


@dataclass
class PDEDataset:
    """Complete PDE dataset specification.

    Attributes:
        name: Dataset identifier
        task_type: Type of problem (PDE, ODE, regression)
        topology: Data layout (grid, scattered, or tabular)
        axes: Mapping from axis name to AxisInfo. GRID: each ``AxisInfo.values``
            is that axis's coordinate vector (length = grid dimension size).
            SCATTERED (Option A, build via :meth:`from_scatter`): each holds the
            per-point coordinate along that axis (length = point count N, shared
            by every axis + field). ``None`` for metadata-only SCATTERED (PINN)
            and for TABULAR.
        axis_order: Ordered list of axis names defining tensor dimensions
        fields: Mapping from field name to FieldData. GRID: nD tensor shaped by
            ``axis_order``. SCATTERED: 1-D per-point vector (length N).
            TABULAR: same-length 1-D feature and target columns.
        lhs_field: Field for LHS of equation (e.g., "u")
        lhs_axis: Axis for time derivative on LHS (e.g., "t" for u_t = RHS)
        lhs_order: Order of the LHS derivative along ``lhs_axis`` (``0`` ->
            homogeneous / no evolution LHS with empty ``lhs_axis`` + ``lhs_field``,
            ``1`` -> u_t, ``2`` -> u_tt for the wave/telegraph case). Default
            ``1``. This is the single source of truth for the LHS order across the
            whole pipeline (parser, fingerprint, platform builder, plugins).
            TABULAR is the exception: it uses order zero with a non-empty target
            ``lhs_field`` and an empty ``lhs_axis``.
        noise_level: Amount of noise added to data
        ground_truth: Optional ground truth equation string
        source: Provenance recorded by ``kd.load`` for a file-loaded dataset
            (path, sha256, container, layout, hints, sample selection);
            ``None`` otherwise. Not hashed into the fingerprint.
        smoothed_by: Name of the kd smoother that made the field values, set by
            ``savgol_smooth``, ``lowpass_smooth``, ``network_smooth`` and
            ``denoise``; ``None`` for data as given. ``denoise`` and the
            automatic denoising of ``Model.fit`` leave such a dataset alone.
            New field values (``with_field``, ``add_noise``) clear it. Not
            hashed into the fingerprint, and lost when a dataset is rebuilt
            from arrays or a file.

    Example:
        >>> dataset = PDEDataset(
        ... name="burgers",
        ... task_type=TaskType.PDE,
        ... axes={"x": x_axis, "t": t_axis},
        ... axis_order=["x", "t"],
        ... fields={"u": u_field},
        ... lhs_field="u",
        ... lhs_axis="t",
        ... )
    """

    name: str
    task_type: TaskType
    topology: DataTopology = DataTopology.GRID



    axes: dict[str, AxisInfo] | None = None
    axis_order: list[str] | None = None
    fields: dict[str, FieldData] | None = None


    lhs_field: str = ""
    lhs_axis: str = ""
    lhs_order: int = 1


    noise_level: float = 0.0
    ground_truth: str | None = None



    source: DatasetSource | None = None



    smoothed_by: str | None = None

    def __post_init__(self) -> None:
        """Validate dataset consistency."""
        self._validate_field_names()
        self._validate_lhs_order_value()
        self._validate_axis_consistency()
        self._validate_field_shapes()
        self._validate_lhs()
        self._validate_lhs_order()

    def _validate_field_names(self) -> None:
        if self.fields is not None:
            for name in self.fields:
                if is_reserved_field_name(name):
                    raise ValueError(
                        reserved_field_name_message(name, label="field name")
                    )

    def _validate_axis_consistency(self) -> None:
        """Validate that axis_order and axes are consistent."""
        if self.axis_order is None or self.axes is None:
            return


        for key, axis in self.axes.items():
            if key != axis.name:
                raise ValueError(
                    f"Axis key '{key}' does not match axis.name '{axis.name}'"
                )


        if len(self.axis_order) != len(set(self.axis_order)):
            raise ValueError(
                f"axis_order contains duplicate elements: {self.axis_order}"
            )

        axis_order_set = set(self.axis_order)
        axes_set = set(self.axes.keys())


        missing_in_axes = axis_order_set - axes_set
        if missing_in_axes:
            raise ValueError(f"axis_order contains axes not in axes: {missing_in_axes}")


        missing_in_order = axes_set - axis_order_set
        if missing_in_order:
            raise ValueError(
                f"axes contains axes not in axis_order: {missing_in_order}"
            )

    def _validate_field_shapes(self) -> None:
        """Validate that field shapes match axes."""
        if self.topology is DataTopology.TABULAR:
            self._validate_tabular_field_shapes()
            return
        if self.fields is None or self.axis_order is None or self.axes is None:
            return


        for key, field in self.fields.items():
            if key != field.name:
                raise ValueError(
                    f"Field key '{key}' does not match field.name '{field.name}'"
                )









        if self.topology == DataTopology.SCATTERED:
            return

        expected_shape = tuple(
            self.axes[axis_name].values.numel() for axis_name in self.axis_order
        )
        n_dims = len(self.axis_order)

        for field_name, field_data in self.fields.items():

            if field_data.values.dim() != n_dims:
                raise ValueError(
                    f"field '{field_name}' dimension mismatch: "
                    f"expected {n_dims}D, got {field_data.values.dim()}D"
                )


            if field_data.values.shape != expected_shape:
                raise ValueError(
                    f"field '{field_name}' shape mismatch: "
                    f"expected {expected_shape}, got {tuple(field_data.values.shape)}"
                )

    def _validate_tabular_field_shapes(self) -> None:
        """Require every tabular field to be a same-length one-dimensional column."""
        if self.fields is None:
            raise ValueError("TABULAR fields must be a non-empty mapping")
        lengths: dict[str, int] = {}
        for key, field in self.fields.items():
            if key != field.name:
                raise ValueError(
                    f"Field key '{key}' does not match field.name '{field.name}'"
                )
            if field.values.dim() != 1:
                raise ValueError(
                    f"TABULAR field '{key}' must be 1-D, got {field.values.dim()}D"
                )
            lengths[key] = field.values.numel()
        if len(set(lengths.values())) > 1:
            details = ", ".join(f"{name}={length}" for name, length in lengths.items())
            raise ValueError(
                "TABULAR fields must all have the same length; got " + details
            )

    def _validate_lhs(self) -> None:
        """Validate that lhs_field and lhs_axis reference existing entries."""
        if (
            self.lhs_field != ""
            and self.fields is not None
            and self.lhs_field not in self.fields
        ):
            raise ValueError(
                f"lhs_field '{self.lhs_field}' not found in fields: "
                f"{list(self.fields.keys())}"
            )
        if (
            self.lhs_axis != ""
            and self.axis_order is not None
            and self.lhs_axis not in self.axis_order
        ):
            raise ValueError(
                f"lhs_axis '{self.lhs_axis}' not found in axis_order: {self.axis_order}"
            )

    def _validate_lhs_order_value(self) -> None:
        """Reject a negative or non-integer LHS order before topology checks."""
        if not isinstance(self.lhs_order, int) or isinstance(self.lhs_order, bool):
            raise ValueError(
                f"lhs_order must be a non-negative int, got {self.lhs_order!r} "
                f"({type(self.lhs_order).__name__})."
            )
        if self.lhs_order < 0:
            raise ValueError(
                f"lhs_order must be >= 0 (0 -> homogeneous/no evolution LHS, "
                f"1 -> u_t, 2 -> u_tt), got {self.lhs_order}."
            )

    def _validate_lhs_order(self) -> None:
        """Reject topology-specific contradictions in the LHS declaration.

        For GRID and SCATTERED, ``lhs_order`` is the LHS derivative order and
        zero denotes a homogeneous equation with no distinguished LHS. TABULAR
        instead requires order zero, an empty ``lhs_axis``, and a non-empty
        target ``lhs_field``.
        """
        if self.topology is DataTopology.TABULAR:
            self._validate_tabular_lhs()
            return
        if self.lhs_order == 0 and (self.lhs_axis or self.lhs_field):
            raise ValueError(
                f"lhs_order=0 (homogeneous, no evolution LHS) requires an empty "
                f"lhs_axis and lhs_field, got lhs_axis={self.lhs_axis!r}, "
                f"lhs_field={self.lhs_field!r}: a homogeneous equation names no "
                f"distinguished LHS axis or field."
            )

    def _validate_tabular_lhs(self) -> None:
        """Validate the fields-only scalar-regression dataset contract."""
        if self.lhs_order != 0:
            raise ValueError(f"TABULAR lhs_order must be 0, got {self.lhs_order}")
        if self.lhs_axis != "":
            raise ValueError(f"TABULAR lhs_axis must be empty, got {self.lhs_axis!r}")
        if not self.lhs_field:
            raise ValueError("TABULAR lhs_field must be non-empty")
        if self.fields is None or self.lhs_field not in self.fields:
            raise ValueError(
                f"TABULAR lhs_field {self.lhs_field!r} must be present in fields"
            )
        if self.axes is not None:
            raise ValueError("TABULAR axes must be None")




        if self.axis_order is not None:
            raise ValueError("TABULAR axis_order must be None")
        if self.task_type is not TaskType.REGRESSION:
            raise ValueError(
                f"TABULAR task_type must be TaskType.REGRESSION, got {self.task_type!r}"
            )

    @property
    def spatial_axes(self) -> list[str]:
        """Spatial axes derived from ``axis_order`` minus ``lhs_axis``.

        A homogeneous SCATTERED dataset (``lhs_order == 0``) has no distinguished
        LHS, so every coordinate in ``axis_order`` is spatial -- required for
        ``lap``/``BiLaplace`` on the steady homogeneous path.
        The all-axes semantics are SCATTERED-scoped (least-power: the steady path
        is always SCATTERED, and no GRID-homogeneous consumer needs them): every
        other empty-``lhs_axis`` dataset keeps ``[]``. In particular the GRID
        integrator spatial-slice (``lhs_axis=""``, ``core/integrator.py``) and a
        GRID homogeneous dataset both stay ``[]`` (``tests/unit/data/
        test_schema_scattered.py`` :258 regression-lock).
        """
        if self.axis_order is None:
            return []
        if self.lhs_order == 0 and self.topology == DataTopology.SCATTERED:
            return list(self.axis_order)
        if not self.lhs_axis:
            return []
        return [axis for axis in self.axis_order if axis != self.lhs_axis]

    def get_shape(self) -> tuple[int, ...]:
        """Return data shape as tuple.

        Returns:
            Tuple of dimensions in axis_order order.

        Raises:
            ValueError: If dataset is not properly configured.
        """
        if not self.axis_order or self.axes is None:
            raise ValueError("Dataset not properly configured: missing axes/axis_order")






        if self.topology == DataTopology.SCATTERED:
            return (self.axes[self.axis_order[0]].values.numel(),)

        return tuple(
            self.axes[axis_name].values.numel() for axis_name in self.axis_order
        )

    def get_coords(self, axis: str) -> torch.Tensor:
        """Get coordinate values for specified axis.

        Args:
            axis: Name of the axis to retrieve.

        Returns:
            1D tensor of coordinate values.

        Raises:
            KeyError: If axis not found.
        """
        if self.axes is None:
            raise KeyError(f"Axis '{axis}' not found: axes is None")
        if axis not in self.axes:
            raise KeyError(f"Axis '{axis}' not found in axes")
        return self.axes[axis].values

    def get_field(self, name: str) -> torch.Tensor:
        """Get field values by name.

        Args:
            name: Name of the field to retrieve.

        Returns:
            Tensor of field values.

        Raises:
            KeyError: If field not found.
        """
        if self.fields is None:
            raise KeyError(f"Field '{name}' not found: fields is None")
        if name not in self.fields:
            raise KeyError(f"Field '{name}' not found in fields")
        return self.fields[name].values

    def retarget(self, target: str) -> PDEDataset:
        """Return a copy of this dataset whose left-hand side is ``target``.

        On a GRID or SCATTERED dataset ``target`` is a field derivative in the
        kd naming convention (``"v_t"``: field ``v``, axis ``t``, order 1;
        ``"v_tt"``: order 2), parsed against this dataset's fields and axes
        the way :meth:`from_arrays` parses ``lhs``. On a TABULAR dataset it is
        the name of the target column. Axes, fields, name, task type,
        topology, axis order, noise level, ground truth and source carry over,
        the tensors are the same objects, and the input is not modified. The
        copy's fingerprint differs from this dataset's through the left-hand
        side alone: :func:`compute_dataset_fingerprint` hashes the field, axis
        and order next to the data bytes.

        Raises:
            ValueError: ``target`` is not one of this dataset's fields
                (TABULAR), or not one field differentiated along one of its
                axes.
        """
        if self.topology is DataTopology.TABULAR:
            return replace(self, lhs_field=target)
        field, axis, order = parse_lhs_spec(
            target, fields=self.fields or {}, coords=self.axes or {}
        )
        return replace(self, lhs_field=field, lhs_axis=axis, lhs_order=order)

    def _require_grid(self, operation: str) -> None:
        """Refuse ``operation`` on a dataset whose topology is not GRID."""
        if self.topology is not DataTopology.GRID:
            raise ValueError(
                f"{operation} needs a GRID dataset, got {self.topology.name} "
                f"({self.name!r})"
            )

    def with_field(self, name: str, values: torch.Tensor | np.ndarray) -> PDEDataset:
        """Return a copy of this GRID dataset whose field ``name`` holds ``values``.

        ``values`` (a tensor or a numpy array) is converted to the dtype and
        device of the field it replaces and must have that field's shape. The
        replaced field keeps its ``allow_nan`` flag, so NaN is accepted only
        where the field already permits it. Everything else is carried as in
        :meth:`retarget`: axes with their periodicity and ``allow_nan``, the
        other fields, the left-hand side, name, task type, noise level,
        ground truth and source. The other tensors are the same objects and
        the input is not modified.

        Raises:
            KeyError: ``name`` is not one of this dataset's fields.
            ValueError: the dataset is SCATTERED or TABULAR, or ``values``
                does not have the field's shape, holds Inf, or holds NaN in a
                field that does not permit it.
        """
        self._require_grid("with_field")
        current = self.get_field(name)
        fields = dict(self.fields or {})
        tensor = to_float_tensor(values, current.dtype, kind="field", label=name)
        if tensor.shape != current.shape:
            raise ValueError(
                f"with_field: values for field {name!r} have shape "
                f"{tuple(tensor.shape)}, expected {tuple(current.shape)}"
            )
        fields[name] = replace(fields[name], values=tensor.to(device=current.device))
        return replace(self, fields=fields, smoothed_by=None)

    def window(
        self, axis: str, *, start: float | None = None, stop: float | None = None
    ) -> PDEDataset:
        """Return a copy of this GRID dataset restricted to a range on ``axis``.

        The copy keeps the points whose coordinate ``c`` on ``axis`` satisfies
        ``start <= c <= stop``. Both bounds are inclusive, in coordinate
        units and compared exactly with the stored grid values; ``None``
        leaves that side open. Every field is sliced along ``axis`` the same
        way into new tensors. The other axes, the left-hand side, name, task
        type, noise level, ground truth and source are carried as in
        :meth:`retarget`. A periodic ``axis`` stays periodic only when the
        window keeps all of its points: a window that cuts it no longer wraps
        around, so the copy marks that axis as not periodic.

        Raises:
            KeyError: ``axis`` is not one of this dataset's axes.
            ValueError: the dataset is SCATTERED or TABULAR, or the range
                keeps fewer than two points of ``axis``.
        """
        self._require_grid("window")
        coords = self.get_coords(axis)
        keep = torch.ones_like(coords, dtype=torch.bool)
        if start is not None:
            keep &= coords >= start
        if stop is not None:
            keep &= coords <= stop
        kept = int(keep.sum())
        if kept < 2:
            raise ValueError(
                f"window on axis {axis!r} with start={start!r}, stop={stop!r} "
                f"keeps {kept} of its {coords.numel()} points; a window needs "
                "at least two"
            )
        assert self.axes is not None and self.axis_order is not None
        index = tuple(keep if name == axis else slice(None) for name in self.axis_order)
        info = self.axes[axis]
        axes = dict(self.axes)
        axes[axis] = replace(
            info,
            values=coords[keep],
            is_periodic=info.is_periodic and kept == coords.numel(),
        )
        fields = {
            name: replace(field, values=field.values[index])
            for name, field in (self.fields or {}).items()
        }
        return replace(self, axes=axes, fields=fields)

    @classmethod
    def from_arrays(
        cls,
        coords: dict[str, torch.Tensor | np.ndarray | Sequence[float]],
        fields: dict[str, torch.Tensor | np.ndarray],
        *,
        lhs: str | None = "u_t",
        periodic: Iterable[str] | None = None,
        name: str = "custom",
        ground_truth: str | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> PDEDataset:
        """Factory: wrap raw arrays into a PDEDataset.

        The order of keys in ``coords`` determines axis_order (i.e., the
        expected shape of each field tensor).

        Args:
            coords: Mapping axis name to 1D coordinate tensor (or numpy/list).
                Insertion order defines axis_order.
            fields: Mapping field name to nD field tensor whose shape matches
                ``(len(coords[axis_0]), len(coords[axis_1]), ...)``.
            lhs: Combined LHS spec ``"{field}_{axis...}"`` encoding the LHS
                derivative via the kd naming convention. ``"u_t"`` -> field
                ``"u"``, axis ``"t"``, order ``1`` (du/dt); ``"u_tt"`` ->
                order ``2`` (the wave/telegraph LHS d²u/dt²). Parsed by
                ``naming.parse_derivative_name`` against the known field/axis
                names, so a multi-underscore field still resolves
                (``"my_field_t"`` -> field=``"my_field"``, axis=``"t"``,
                order ``1``). Must reference a field in ``fields`` and an axis
                in ``coords``. The parsed order is stored as ``lhs_order``
                (the single source of truth). NOTE: a dataset can *carry* a
                second-order LHS, but whether a given search algorithm can
                *discover* it is enforced fail-loud at fit time
                (``assert_dataset_supported``). Modes declaring order 2
                accept ``target_lhs_order=2``; the selected order must
                match this dataset. See each plugin's
                ``InstrumentDescriptor.modes`` for supported orders.
            periodic: Iterable of axis names that are periodic.
            name: Dataset identifier (printed in repr).
            ground_truth: Optional ground-truth equation string.
            dtype: Float dtype to cast coords + fields to (default float64).

        Returns:
            A validated PDEDataset.

        Raises:
            ValueError: If ``lhs`` spec is malformed, references a missing
                field/axis, or field shapes don't match coords.

        Example:
            >>> ds = PDEDataset.from_arrays(
            ... coords={"x": x_array, "t": t_array},
            ... fields={"u": u_array}, # shape (len(x), len(t))
            ... lhs="u_t",
            ... periodic={"x"},
            ... )
        """
        if not coords:
            raise ValueError("coords must be a non-empty mapping")
        if not fields:
            raise ValueError("fields must be a non-empty mapping")

        lhs = default_lhs(fields) if lhs is None else lhs
        lhs_field_parsed, lhs_axis_parsed, lhs_order_parsed = parse_lhs_spec(
            lhs, fields=fields, coords=coords
        )
        axes_dict = build_axes_dict(coords, dtype=dtype, periodic=periodic)
        fields_dict = build_fields_dict(fields, dtype=dtype)
        axis_order = list(coords.keys())




        try:
            return cls(
                name=name,
                task_type=TaskType.PDE,
                topology=DataTopology.GRID,
                axes=axes_dict,
                axis_order=axis_order,
                fields=fields_dict,
                lhs_field=lhs_field_parsed,
                lhs_axis=lhs_axis_parsed,
                lhs_order=lhs_order_parsed,
                ground_truth=ground_truth,
            )
        except ValueError as exc:
            raise annotate_shape_error(
                exc,
                axes_dict=axes_dict,
                fields_dict=fields_dict,
                axis_order=axis_order,
            ) from exc

    @classmethod
    def from_scatter(
        cls,
        coords: dict[str, torch.Tensor | np.ndarray | Sequence[float]],
        fields: dict[str, torch.Tensor | np.ndarray],
        *,
        lhs: str | None = "u_t",
        name: str = "custom",
        ground_truth: str | None = None,
        dtype: torch.dtype = torch.float64,
        allow_nan: bool = False,
    ) -> PDEDataset:
        """Factory: wrap raw per-point scatter arrays into a SCATTERED dataset.

        Honest representation for "no grid + scattered points" data.
        Unlike :meth:`from_arrays` (grid), the
        coordinates are UNORDERED per-point samples: every ``coords[axis]`` is a
        1-D length-``N`` vector of per-point coordinate values (NOT the sorted
        grid axis), every ``fields[field]`` is a 1-D length-``N`` vector of
        per-point values, and all share the single point count ``N``. Scatter
        coords are deliberately NOT required to be monotonic (real data such as
        wave-breaking ``(t, x)`` is unordered).

        Args:
            coords: Mapping axis name to a 1-D per-point coordinate array (or
                numpy/list). Insertion order defines ``axis_order``.
            fields: Mapping field name to a 1-D per-point value array of the
                same length ``N`` as the coords.
            lhs: LHS spec. ``"u_t"`` (default) parses via the kd naming
                convention to (field, axis, order) for the evolution / wave
                track (pivot pinned to ``u_t``). The empty string ``""`` marks
                the HOMOGENEOUS steady track: ``lhs_field=""``, ``lhs_axis=""``,
                ``lhs_order=0`` (Σ term = 0, no distinguished LHS derivative).
            name: Dataset identifier.
            ground_truth: Optional ground-truth equation string.
            dtype: Float dtype to cast coords + fields to (default float64).
            allow_nan: Whether to retain NaN values in the axes/fields. Intended
                for a missing-value-preserving ingress such as ``from_xlsx`` with
                ``drop_na=False``; default ``False`` keeps ordinary scatter
                construction finite-only.

        Returns:
            A validated SCATTERED ``PDEDataset``.

        Raises:
            ValueError: If ``coords``/``fields`` is empty, a coord/field is not
                1-D, the coords + fields do not share one length ``N``, or the
                (non-empty) ``lhs`` spec references a missing field/axis.
        """
        if not coords:
            raise ValueError("coords must be a non-empty mapping")
        if not fields:
            raise ValueError("fields must be a non-empty mapping")

        axes_dict = build_scatter_axes_dict(coords, dtype=dtype, allow_nan=allow_nan)
        fields_dict = build_fields_dict(fields, dtype=dtype, allow_nan=allow_nan)
        axis_order = list(coords.keys())





        validate_scatter_point_shapes(axes_dict, axis_order, fields_dict)

        lhs = default_lhs(fields) if lhs is None else lhs
        if lhs == "":
            lhs_field_parsed, lhs_axis_parsed, lhs_order_parsed = "", "", 0
        else:
            lhs_field_parsed, lhs_axis_parsed, lhs_order_parsed = parse_lhs_spec(
                lhs, fields=fields, coords=coords
            )

        return cls(
            name=name,
            task_type=TaskType.PDE,
            topology=DataTopology.SCATTERED,
            axes=axes_dict,
            axis_order=axis_order,
            fields=fields_dict,
            lhs_field=lhs_field_parsed,
            lhs_axis=lhs_axis_parsed,
            lhs_order=lhs_order_parsed,
            ground_truth=ground_truth,
        )

    @classmethod
    def from_xlsx(
        cls,
        path: str | Path,
        *,
        coords: dict[str, str],
        fields: dict[str, str],
        lhs: str = "u_t",
        name: str = "custom",
        sheet: str | int | None = None,
        header_row: int = 0,
        na_values: Sequence[str] = ("Indeterminate",),
        drop_na: bool = True,
        ground_truth: str | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> PDEDataset:
        """Build a scattered dataset from named XLSX columns.

        This is the honest XLSX ingress for general tabular ``(x, y, u)``
        data. Header names select coordinate and field columns. Set ``lhs=""``
        for a homogeneous steady equation with no distinguished LHS derivative.

        Args:
            path: XLSX workbook to read.
            coords: Mapping from output axis names to XLSX header names.
            fields: Mapping from output field names to XLSX header names.
            lhs: LHS spec; ``""`` denotes a homogeneous steady equation.
            name: Dataset name.
            sheet: Worksheet name or zero-based worksheet position.
            header_row: Zero-based header-row position.
            na_values: String cell values to represent as NaN.
            drop_na: Drop rows containing NaN in any selected column. When
                false, preserve those rows and their NaN values.
            ground_truth: Optional ground-truth equation string.
            dtype: Floating dtype for coordinates and field values.
        """
        column_names = list(dict.fromkeys([*coords.values(), *fields.values()]))
        columns = read_xlsx_columns(
            path,
            column_names,
            sheet=sheet,
            header_row=header_row,
            na_values=na_values,
        )
        arrays = {
            column_name: np.asarray(values, dtype=np.float64)
            for column_name, values in columns.items()
        }
        if drop_na and arrays:
            valid_rows = np.ones(len(next(iter(arrays.values()))), dtype=bool)
            for values in arrays.values():
                valid_rows &= ~np.isnan(values)
            n_raw = len(valid_rows)
            n_kept = int(valid_rows.sum())
            n_dropped = n_raw - n_kept
            if n_dropped:
                logger.info(
                    "from_xlsx: n_raw=%d, n_kept=%d, n_dropped=%d",
                    n_raw,
                    n_kept,
                    n_dropped,
                )
            arrays = {
                column_name: values[valid_rows]
                for column_name, values in arrays.items()
            }

        return cls.from_scatter(
            coords={axis: arrays[column] for axis, column in coords.items()},
            fields={field: arrays[column] for field, column in fields.items()},
            lhs=lhs,
            name=name,
            ground_truth=ground_truth,
            dtype=dtype,
            allow_nan=not drop_na,
        )


def compute_dataset_fingerprint(
    dataset: PDEDataset | TrajectorySet | TabularDataset,
) -> str:
    """Return the content fingerprint of a grid dataset, trajectory set or table.

    For a ``PDEDataset`` the fingerprint covers the name, topology, left-hand
    side and its order, axis order, periodic axes, field shapes, and a hash of
    the coordinate arrays and field values (field values sampled at a fixed
    stride for large fields).

    A ``TrajectorySet`` gets ``kd-trajectories-v1:<sha256>`` over every text
    field, every parameter value and every array's dtype, shape and bytes. A
    ``TabularDataset`` gets the fingerprint of the internal dataset
    ``Model.fit`` builds from the table, the identity ``Model.fit`` and the
    harness use for that table.

    Args:
        dataset: The dataset to fingerprint.

    Returns:
        Unique string identifier for this dataset.
    """
    if isinstance(dataset, TrajectorySet):
        return trajectory_set_fingerprint(dataset)
    if isinstance(dataset, TabularDataset):

        from kd.data.tabular_bridge import dataset_from_tabular

        dataset = dataset_from_tabular(dataset)

    meta = f"{dataset.name}:{dataset.topology.value}"
    meta += f":{dataset.lhs_field}:{dataset.lhs_axis}"





    meta += f":lhs_order={dataset.lhs_order}"





    meta += f":{','.join(dataset.axis_order or [])}"



    if dataset.axes is not None:
        periodic_meta = ",".join(
            f"{name}={'P' if axis.is_periodic else 'N'}"
            for name, axis in sorted(dataset.axes.items())
        )
        meta += f":periodic={periodic_meta}"


    if dataset.fields is not None:
        shapes = "_".join(
            f"{name}{tuple(field.values.shape)}"
            for name, field in sorted(dataset.fields.items())
        )
    else:
        shapes = "no_fields"


    content_hash = hashlib.sha256()




    if dataset.axes is not None:
        for axis_name in sorted(dataset.axes.keys()):
            axis_values = dataset.axes[axis_name].values.detach().cpu().numpy()
            content_hash.update(axis_name.encode("utf-8"))
            content_hash.update(axis_values.tobytes())

    if dataset.fields is not None:
        for field in sorted(dataset.fields.values(), key=lambda f: f.name):

            data = field.values.detach().cpu().numpy()
            data_bytes = data.nbytes

            if data_bytes > _LARGE_DATA_THRESHOLD_BYTES:

                flat = data.ravel()
                sampled = flat[::_SAMPLING_STRIDE]
                content_hash.update(sampled.tobytes())
            else:
                content_hash.update(data.tobytes())

    return f"{meta}_{shapes}_{content_hash.hexdigest()[:8]}"
