# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Construction-input NetCDF files: the format of checkpoints.

A construction input holds exactly the values that build a model
(parameters, topology and initial physical state) and nothing else: no time
axis and no run metadata. Its only optional global attribute is the
``hydroforge_options`` fingerprint of the options the values were built with
(``write_construction_input(..., options=...)``); a model materializing from
such a file rejects options that differ from it.  One dimension rule
names every axis.  The leading axis of a variable partitioned by a
coordinate group is named after that group, so the group's coordinate
variable and all its fields share one CF coordinate dimension; every other
axis of ``name`` is ``{name}_dim{axis}``.  Variables are written in the
order of the given mapping.  Writers target the given path directly;
atomic publication belongs to the caller.

Complete variables carry ``hydroforge_complete_data="true"``: their stored
values, including NetCDF fill sentinels, are all data. Framework readers
disable automatic masking for these variables; external readers must honor
the marker or disable masking explicitly. Unmarked input retains CF missing
value semantics.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from unicodedata import normalize

import numpy as np
from netCDF4 import Dataset
from pydantic import Field, InstanceOf, validate_call

from hydroforge.contracts.options import HydroForgeOptionWarning, OptionsConfig
from hydroforge.contracts.slab import DEFAULT_DOMAIN
from hydroforge.core.arrays import has_duplicates
from hydroforge.core.errors import user_stacklevel
from hydroforge.core.naming import validate_netcdf_name
from hydroforge.core.validation import HydroForgeModel
from hydroforge.io.files import Container
from hydroforge.io.netcdf.encoding import (
    BOOL_NETCDF_READ_DTYPES,
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    decode_netcdf_logical_array,
    netcdf_dtype_encoding,
    read_netcdf_values,
)
from hydroforge.io.netcdf.options import (
    NetCDFOptions,
    create_netcdf_variable,
    ensure_hdf5_plugins,
    plan_fixed_netcdf_chunks,
    prepare_netcdf_variable_options,
)
from hydroforge.io.netcdf.read import decoded_dtype

_FilePath = Annotated[Path, Field(strict=False)]

OPTIONS_ATTR = "hydroforge_options"
"""Global attribute holding the JSON of ``options.parameter_options()``."""

OPTIONS_INACTIVE_ATTR = "hydroforge_options_inactive"
"""Global attribute listing (JSON) parameter options declared by the writer's
options but not recorded because their ``affects_parameters`` condition (or
relevance) was false when the file was written."""


def _json_value(value: Any) -> Any:
    """Round-trip one option value through JSON (tuples become lists)."""

    return json.loads(json.dumps(value, default=str))


def options_fingerprint(
    options: OptionsConfig, *, opened_modules: Iterable[str] | None = None
) -> str:
    """Return the JSON fingerprint of the options parameter files depend on.

    ``opened_modules`` (the model's selection) decides ``affects_parameters``
    conditions that name modules and drops irrelevant options; see
    ``OptionsConfig.parameter_options``.
    """

    return json.dumps(
        dict(options.parameter_options(opened_modules=opened_modules)),
        sort_keys=True,
        default=str,
    )


def options_attributes(
    options: OptionsConfig, *, opened_modules: Iterable[str] | None = None
) -> dict[str, str]:
    """Return the global attributes recording ``options`` in a file."""

    if opened_modules is not None:
        opened_modules = tuple(opened_modules)
    recorded = options.parameter_options(opened_modules=opened_modules)
    attributes = {
        OPTIONS_ATTR: options_fingerprint(options, opened_modules=opened_modules)
    }
    inactive = sorted(options.parameter_option_paths().difference(recorded))
    if inactive:
        attributes[OPTIONS_INACTIVE_ATTR] = json.dumps(inactive)
    return attributes


def _inactive_paths(attrs: Mapping[str, Any]) -> set[str]:
    recorded = attrs.get(OPTIONS_INACTIVE_ATTR)
    if recorded is None:
        return set()
    try:
        paths = json.loads(str(recorded))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"input global attribute {OPTIONS_INACTIVE_ATTR!r} is not valid JSON"
        ) from error
    if not isinstance(paths, list) or any(type(path) is not str for path in paths):
        raise ValueError(
            f"input global attribute {OPTIONS_INACTIVE_ATTR!r} must be a list of paths"
        )
    return set(paths)


def check_options_fingerprint(
    attrs: Mapping[str, Any],
    options: OptionsConfig,
    *,
    opened_modules: Iterable[str] | None = None,
) -> None:
    """Compare a file's ``hydroforge_options`` with the model's options.

    Options recorded in the file and declared ``affects_parameters`` by the
    model must agree; one ``ValueError`` lists every mismatch. Options present
    on only one side are reported in one ``HydroForgeOptionWarning``. Files
    without the attribute are not checked. Options the model leaves out of
    ``parameter_options(opened_modules=...)`` (``affects_parameters``
    condition false, or irrelevant with ``opened_modules``) are neither
    compared nor reported, nor are options the file lists as inactive.
    """

    recorded = attrs.get(OPTIONS_ATTR)
    if recorded is None:
        return
    try:
        stored = json.loads(str(recorded))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"input global attribute {OPTIONS_ATTR!r} is not valid JSON"
        ) from error
    if not isinstance(stored, dict):
        raise ValueError(f"input global attribute {OPTIONS_ATTR!r} must be an object")
    current = {
        path: _json_value(value)
        for path, value in options.parameter_options(
            opened_modules=opened_modules
        ).items()
    }
    inactive = options.parameter_option_paths().difference(current)
    stored = {path: value for path, value in stored.items() if path not in inactive}
    inactive_in_file = _inactive_paths(attrs)
    mismatches = [
        f"options.{path}: model={current[path]!r}, input file={stored[path]!r}"
        for path in sorted(current.keys() & stored.keys())
        if current[path] != stored[path]
    ]
    if mismatches:
        raise ValueError(
            "the model's options differ from the options the input file was "
            "built with (" + OPTIONS_ATTR + "):\n  - " + "\n  - ".join(mismatches)
        )
    only_file = sorted(stored.keys() - current.keys())
    only_model = sorted(current.keys() - stored.keys() - inactive_in_file)
    if only_file or only_model:
        warnings.warn(
            f"input file {OPTIONS_ATTR} and the model's parameter options name "
            f"different options; recorded only in the file: {only_file}; "
            f"declared only by the model: {only_model}",
            HydroForgeOptionWarning,
            stacklevel=user_stacklevel(),
        )


# Row coordinates of slab-decomposed grid fields: a part's global rows join
# the parts along the field's slab axis and are not kept in the merged file.
SLAB_COORDINATES = {
    "cell": "hf_slab_rows",
    "face": "hf_slab_faces",
    "interior": "hf_slab_interior",
}
# The coordinate of a located entity dimension holds the places of a part's
# entities in the complete table; the merge puts every entity back there.
LOCATED_PREFIX = "hf_located_"


def located_coordinate(dim: str) -> str:
    """The construction coordinate of located entity dimension ``dim``."""

    return LOCATED_PREFIX + dim


def slab_coordinate(kind: str, domain: str = DEFAULT_DOMAIN) -> str:
    """The row coordinate of slab rows ``kind`` in spatial ``domain``."""

    base = SLAB_COORDINATES[kind]
    return base if domain == DEFAULT_DOMAIN else f"{base}__{domain}"


def is_slab_coordinate(name: str) -> bool:
    """Whether ``name`` holds the global rows of a slab axis."""

    return name.split("__", 1)[0] in SLAB_COORDINATES.values()


def transient_coordinate(name: str) -> bool:
    """Whether ``name`` is a coordinate the merge consumes and drops."""

    return is_slab_coordinate(name) or name.startswith(LOCATED_PREFIX)


def construction_dims(
    name: str, ndim: int, *, partition: str | None, axis: int = 0
) -> tuple[str, ...]:
    """Return the dimension names of one construction-input variable.

    A partitioned variable names its ``axis`` after the group.
    """

    dims = [f"{name}_dim{axis}" for axis in range(ndim)]
    if partition is not None:
        if not ndim:
            raise ValueError(
                f"construction input {name!r} is partitioned by {partition!r} "
                "but has no axis"
            )
        dims[axis] = partition
    return tuple(dims)


def construction_layout(
    layouts: Mapping[str, tuple[np.dtype, tuple[int, ...]]],
    partitions: Mapping[str, str],
    axes: Mapping[str, int] | None = None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, int]]:
    """Return every variable's dimension names and every dimension's length.

    ``layouts`` maps each variable to its ``(dtype, shape)``.  Dimensions
    follow :func:`construction_dims`; one shared by two variables must have
    one length.
    """

    axes = axes or {}
    _check_partitions(layouts, partitions)
    dims: dict[str, tuple[str, ...]] = {}
    sizes: dict[str, int] = {}
    for name, (_dtype, shape) in layouts.items():
        validate_netcdf_name(name)
        dims[name] = construction_dims(
            name, len(shape), partition=partitions.get(name), axis=axes.get(name, 0)
        )
        for dim, size in zip(dims[name], shape, strict=True):
            previous = sizes.setdefault(dim, size)
            if previous != size:
                raise ValueError(
                    f"construction input {name!r} has length {size} along {dim!r}, which already has length {previous}"
                )
    return dims, sizes


def _check_partitions(
    layouts: Mapping[str, tuple[np.dtype, tuple[int, ...]]],
    partitions: Mapping[str, str],
) -> None:
    missing = set(partitions).union(partitions.values()).difference(layouts)
    if missing:
        raise ValueError(
            f"construction partitions refer to missing variables: {sorted(missing)}"
        )
    for group in set(partitions.values()):
        if partitions.get(group) != group:
            raise ValueError(f"construction coordinate {group!r} must partition itself")
        dtype, shape = layouts[group]
        if len(shape) != 1 or dtype.kind not in "iu":
            raise TypeError(
                f"construction coordinate {group!r} must be a one-dimensional integer vector"
            )


def construction_arrays(values: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """The host arrays of one construction input; none may have missing values."""

    arrays = {}
    for name, value in values.items():
        if np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)):
            raise ValueError(f"construction input {name!r} contains missing values")
        arrays[name] = np.asarray(value)
    return arrays


def fingerprint_attributes(
    options: OptionsConfig | None, opened_modules: tuple[str, ...] | None
) -> dict[str, Any]:
    """:func:`options_attributes`, or none without ``options``."""

    if options is None:
        if opened_modules is not None:
            raise ValueError("opened_modules requires options")
        return {}
    return options_attributes(options, opened_modules=opened_modules)


def check_merge_paths(path: Path, parts: Sequence[Path]) -> None:
    """Reject repeated parts and an output that would overwrite a part."""

    identities = set()
    for part in parts:
        status = part.stat()
        identity = (status.st_dev, status.st_ino)
        if identity in identities:
            raise ValueError("construction input parts must identify distinct files")
        identities.add(identity)
        if path.resolve() == part.resolve() or (path.exists() and path.samefile(part)):
            raise ValueError("construction output must not overwrite an input part")


@dataclass(frozen=True, slots=True)
class _VariablePlan:
    dtype: np.dtype
    storage: np.dtype
    logical: str | None
    shape: tuple[int, ...]
    dimensions: tuple[str, ...]
    options: Mapping[str, Any]


def _plan_variables(
    layouts: Mapping[str, tuple[np.dtype, tuple[int, ...]]],
    partitions: Mapping[str, str],
    netcdf_options: Mapping[str, Any],
    axes: Mapping[str, int] | None = None,
) -> dict[str, _VariablePlan]:
    """Bind the entire file schema before opening a destructive write handle."""

    axes = axes or {}

    _check_partitions(layouts, partitions)
    dimensions: dict[str, int] = {}
    canonical_names = {}
    canonical_dimensions = {}
    plans = {}
    for name, (dtype, shape) in layouts.items():
        validate_netcdf_name(name)
        canonical = normalize("NFC", name)
        if canonical in canonical_names:
            raise ValueError(f"NetCDF names normalize to the same spelling: {name!r}")
        canonical_names[canonical] = name
        storage, logical = netcdf_dtype_encoding(dtype)
        if not (
            storage.kind in "iu"
            and storage.itemsize in {1, 2, 4, 8}
            or storage.kind == "f"
            and storage.itemsize in {4, 8}
            or storage == np.dtype("S1")
            or storage.kind == "U"
        ):
            raise TypeError(
                f"construction input {name!r} has unsupported NetCDF dtype {dtype}"
            )
        dims = construction_dims(
            name, len(shape), partition=partitions.get(name), axis=axes.get(name, 0)
        )
        for dim, size in zip(dims, shape, strict=True):
            validate_netcdf_name(dim)
            canonical = normalize("NFC", dim)
            previous_name = canonical_dimensions.setdefault(canonical, dim)
            if previous_name != dim:
                raise ValueError(
                    f"NetCDF dimensions normalize to the same spelling: {dim!r}"
                )
            previous = dimensions.setdefault(dim, size)
            if previous != size:
                raise ValueError(
                    f"construction input {name!r} has length {size} along {dim!r}, which already has length {previous}"
                )
        options = prepare_netcdf_variable_options(
            plan_fixed_netcdf_chunks(netcdf_options, dtype=storage, shape=shape),
            dtype=storage,
            dimensions=dims,
            name=name,
            logical_dtype=logical,
            shape=shape,
        )
        plans[name] = _VariablePlan(dtype, storage, logical, shape, dims, options)
    return plans


def _create(dataset: Dataset, name: str, plan: _VariablePlan):
    for dim, size in zip(plan.dimensions, plan.shape, strict=True):
        if dim not in dataset.dimensions:
            dataset.createDimension(dim, size)
    variable = create_netcdf_variable(
        dataset, name, plan.storage, plan.dimensions, options=plan.options
    )
    variable.setncattr(COMPLETE_DATA_ATTR, "true")
    if plan.logical is not None:
        variable.setncattr(LOGICAL_DTYPE_ATTR, plan.logical)
    return variable


def _write(
    dataset: Dataset, name: str, values: np.ndarray, plan: _VariablePlan
) -> None:
    variable = _create(dataset, name, plan)
    stored = values.astype(plan.storage, copy=False)
    if values.ndim:
        if values.size:
            variable[:] = stored
    else:
        variable.assignValue(stored)


@validate_call(config=HydroForgeModel.model_config)
def write_construction_input(
    path: _FilePath,
    values: Mapping[str, Any],
    *,
    partitions: Mapping[str, str],
    netcdf_options: NetCDFOptions,
    options: InstanceOf[OptionsConfig] | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """Write host arrays and scalars as one construction-input file.

    ``axes`` gives the partitioned axis of a variable when it is not the first.

    ``partitions`` maps each partitioned variable, including the group's
    coordinate variable, to its coordinate group; ``netcdf_options`` are
    ``Dataset.createVariable`` options. ``options`` (the model's options the
    values were built with) records the ``hydroforge_options`` fingerprint of
    its parameter options as a global attribute; pass the model's
    ``opened_modules`` to decide ``affects_parameters`` conditions that name
    modules (see :func:`options_attributes`).
    """

    arrays = construction_arrays(values)
    plans = _plan_variables(
        {name: (value.dtype, value.shape) for name, value in arrays.items()},
        partitions,
        netcdf_options,
        axes,
    )
    ensure_hdf5_plugins()
    attributes = fingerprint_attributes(options, opened_modules)
    with Dataset(path, "w", format="NETCDF4") as dataset:
        for name, value in attributes.items():
            dataset.setncattr(name, value)
        for name, value in arrays.items():
            _write(dataset, name, value, plans[name])


def _read(part: Path, variable: Any, name: str) -> np.ndarray:
    raw = read_netcdf_values(variable)
    if np.ma.isMaskedArray(raw) and np.any(np.ma.getmaskarray(raw)):
        raise ValueError(
            f"construction part {str(part)!r} variable {name!r} contains missing values"
        )
    values = np.asarray(decode_netcdf_logical_array(variable, raw, name=name))
    if variable.dtype is str:
        # Variable-length strings read as objects; restore the written kind.
        values = values.astype(str)
    return values


def _same_layout(values: np.ndarray, plan: _VariablePlan, axis: int = 0) -> bool:
    # A string's width is a property of its values, not of the variable.
    same_dtype = (
        values.dtype == plan.dtype or values.dtype.kind == plan.dtype.kind == "U"
    )
    return (
        same_dtype
        and values.shape[:axis] == plan.shape[:axis]
        and values.shape[axis + 1 :] == plan.shape[axis + 1 :]
    )


@dataclass(frozen=True, slots=True)
class ConstructionMerge:
    """How the validated rank parts of one construction input join."""

    parts: Sequence[Path]
    datasets: Sequence[Container]
    partitions: Mapping[str, str]
    axes: Mapping[str, int]
    # Decoded dtype and merged shape of every variable, in part zero's order.
    layouts: Mapping[str, tuple[np.dtype, tuple[int, ...]]]
    coordinates: Mapping[str, Sequence[np.ndarray]]
    # The part order of every group.
    orders: Mapping[str, Sequence[int]]
    # Located entities: the place of every concatenated entry.
    places: Mapping[str, np.ndarray]

    def value(self, name: str) -> np.ndarray:
        """Return the complete merged values of ``name``."""

        group = self.partitions.get(name)
        pieces = [
            _read(self.parts[index], self.datasets[index].variables[name], name)
            for index in ((0,) if group is None else self.orders[group])
        ]
        if group is None:
            return pieces[0]
        cut = self.axes.get(name, 0)
        values = np.concatenate(pieces, axis=cut)
        if group not in self.places:
            return values
        placed = np.empty_like(values)
        placed[(slice(None),) * cut + (self.places[group],)] = values
        return placed


def plan_construction_merge(
    parts: Sequence[Path],
    datasets: Sequence[Container],
    *,
    partitions: Mapping[str, str],
    axes: Mapping[str, int],
) -> ConstructionMerge:
    """Validate opened rank parts and bind how :func:`merge_construction_parts`
    joins them."""

    groups = sorted(set(partitions.values()))
    for group in groups:
        if partitions.get(group) != group:
            raise ValueError(f"construction coordinate {group!r} must partition itself")
    coordinates: dict[str, list[np.ndarray]] = {group: [] for group in groups}
    layouts = {}
    signatures = {}
    for index, (part, dataset) in enumerate(zip(parts, datasets, strict=True)):
        if dataset.ncattrs():
            raise ValueError(
                f"construction part {str(part)!r} must not contain global "
                f"attributes: {sorted(dataset.ncattrs())}"
            )
        missing = set(partitions).difference(dataset.variables)
        if missing:
            raise ValueError(
                f"construction part {str(part)!r} is missing partitioned "
                f"variables: {sorted(missing)}"
            )
        unexpected = set(dataset.variables).difference(partitions)
        if index and unexpected:
            raise ValueError(
                f"construction part {str(part)!r} of rank {index} contains "
                f"unpartitioned variables: {sorted(unexpected)}"
            )
        for name, variable in dataset.variables.items():
            dtype = decoded_dtype(variable)
            logical = getattr(variable, LOGICAL_DTYPE_ATTR, None)
            if logical == "bool":
                if np.dtype(variable.dtype) not in BOOL_NETCDF_READ_DTYPES:
                    raise TypeError(
                        f"boolean NetCDF variable {name!r} must use i1/u1 storage"
                    )
                dtype = np.dtype(bool)
            cut = axes.get(name, 0) if name in partitions else 0
            signature = (
                # A string's width is a property of its values.
                dtype.kind if dtype.kind in "SU" else dtype,
                (*variable.shape[:cut], *variable.shape[cut + 1 :]),
                logical,
            )
            if index == 0:
                signatures[name] = signature
                layouts[name] = (dtype, variable.shape)
            elif signature != signatures[name]:
                raise TypeError(
                    f"construction part {str(part)!r} variable {name!r} has "
                    f"dtype, trailing shape and logical dtype {signature}, expected {signatures[name]}"
                )
        for group in groups:
            ids = _read(part, dataset.variables[group], group)
            if ids.ndim != 1 or ids.dtype.kind not in "iu":
                raise TypeError(
                    f"construction coordinate {group!r} must be a "
                    "one-dimensional integer vector"
                )
            coordinates[group].append(ids)
        for name, group in partitions.items():
            shape = dataset.variables[name].shape
            length = coordinates[group][index].size
            if len(shape) <= axes.get(name, 0) or shape[axes.get(name, 0)] != length:
                raise ValueError(
                    f"construction part {str(part)!r} variable {name!r} does "
                    f"not match the length {length} of coordinate group {group!r}"
                )
    # Slab blocks follow node order, not rank order: each slab
    # coordinate joins its parts by its own global rows, which must then
    # cover the axis in order; other groups keep part order.
    orders = {}
    places: dict[str, np.ndarray] = {}
    for group, pieces in coordinates.items():
        order = list(range(len(parts)))
        if group.startswith(LOCATED_PREFIX):
            ids = np.concatenate(pieces)
            if not np.array_equal(np.sort(ids), np.arange(ids.size)):
                raise ValueError(
                    f"construction located coordinate {group!r} does not "
                    f"cover entities 0..{ids.size - 1} exactly once"
                )
            places[group] = ids
        elif is_slab_coordinate(group):
            order.sort(key=lambda i: int(pieces[i][0]) if pieces[i].size else -1)
            ids = np.concatenate([pieces[i] for i in order])
            if not np.array_equal(ids, np.arange(ids.size)):
                raise ValueError(
                    f"construction slab coordinate {group!r} does not cover "
                    f"rows 0..{ids.size - 1} exactly once in block order"
                )
        ids = np.concatenate(pieces)
        if has_duplicates(ids):
            raise ValueError(
                f"construction coordinate {group!r} contains duplicate IDs across parts"
            )
        orders[group] = order

    for name, group in partitions.items():
        dtype, shape = layouts[name]
        cut = axes.get(name, 0)
        layouts[name] = (
            dtype,
            (
                *shape[:cut],
                sum(piece.size for piece in coordinates[group]),
                *shape[cut + 1 :],
            ),
        )
    return ConstructionMerge(
        parts=parts,
        datasets=datasets,
        partitions=partitions,
        axes=axes,
        layouts=layouts,
        coordinates=coordinates,
        orders=orders,
        places=places,
    )


@validate_call(config=HydroForgeModel.model_config)
def merge_construction_parts(
    path: _FilePath,
    parts: Annotated[Sequence[_FilePath], Field(min_length=1)],
    *,
    partitions: Mapping[str, str],
    netcdf_options: NetCDFOptions,
    options: InstanceOf[OptionsConfig] | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """Concatenate rank-local construction parts into one file.

    Every partitioned variable occurs in every part and is concatenated along
    its group axis (the first unless ``axes`` says otherwise) in part order,
    or, along a slab coordinate (:data:`SLAB_COORDINATES`), in the order of
    that coordinate's global rows, which must cover the axis exactly; along
    a located coordinate (:func:`located_coordinate`) every entry goes to
    its place in the complete table, which the parts must cover exactly.
    The other variables come from part zero only, whose variable order the
    merged file keeps.  Coordinate IDs must be unique across the parts, and
    the slab and located coordinates (:func:`transient_coordinate`) are not
    kept.
    ``options`` and ``opened_modules`` record the merged file's option
    fingerprint as in :func:`write_construction_input`.
    """

    axes = axes or {}
    check_merge_paths(path, parts)
    ensure_hdf5_plugins()
    with ExitStack() as stack:
        datasets = [stack.enter_context(Dataset(part, "r")) for part in parts]
        merge = plan_construction_merge(
            parts, datasets, partitions=partitions, axes=axes
        )
        coordinates, places = merge.coordinates, merge.places
        plans = _plan_variables(merge.layouts, partitions, netcdf_options, axes)
        attributes = fingerprint_attributes(options, opened_modules)
        with Dataset(path, "w", format="NETCDF4") as merged:
            for name, value in attributes.items():
                merged.setncattr(name, value)
            for name, plan in plans.items():
                group = partitions.get(name)
                if transient_coordinate(name):
                    continue
                if group is None:
                    _write(
                        merged,
                        name,
                        _read(parts[0], datasets[0].variables[name], name),
                        plan,
                    )
                    continue
                variable = _create(merged, name, plan)
                cut = axes.get(name, 0)
                if group in places:
                    # Small entity tables: gathered whole, then placed.
                    pieces = [
                        _read(part, dataset.variables[name], name)
                        for part, dataset in zip(parts, datasets, strict=True)
                    ]
                    for part, values in zip(parts, pieces, strict=True):
                        if not _same_layout(values, plan, cut):
                            raise TypeError(
                                f"construction part {str(part)!r} variable "
                                f"{name!r} changed decoded layout"
                            )
                    values = np.concatenate(pieces, axis=cut)
                    placed = np.empty_like(values)
                    placed[(slice(None),) * cut + (places[group],)] = values
                    if placed.size:
                        variable[...] = placed.astype(plan.storage, copy=False)
                    continue
                offset = 0
                for index in merge.orders[group]:
                    part, dataset = parts[index], datasets[index]
                    values = (
                        coordinates[name][index]
                        if name == group
                        else _read(part, dataset.variables[name], name)
                    )
                    # Actual decode is a new value boundary even after schema preflight.
                    if not _same_layout(values, plan, axes.get(name, 0)):
                        raise TypeError(
                            f"construction part {str(part)!r} variable {name!r} changed decoded layout"
                        )
                    cut = axes.get(name, 0)
                    end = offset + values.shape[cut]
                    if values.shape[cut]:
                        variable[(slice(None),) * cut + (slice(offset, end),)] = (
                            values.astype(plan.storage, copy=False)
                        )
                    offset = end
