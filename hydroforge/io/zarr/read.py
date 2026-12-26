# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Read views of Zarr stores with the NetCDF container interface."""

from __future__ import annotations

import base64
import binascii
import json
import os
import struct
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from hydroforge.io.backends import require_optional_package
from hydroforge.io.encoding import (
    BOOL_LOGICAL_DTYPE,
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    decode_logical_array,
    unpack_values,
)
from hydroforge.io.files import (
    Dimension,
    LazyMapping,
    StoreIdentity,
    StoreSources,
    store_dimensions,
)
from hydroforge.io.selection import (
    forward_box,
    normalize_selection,
    output_axis,
    prefer_sparse_axis_for_chunks,
    read_orthogonal,
)
from hydroforge.io.zarr.options import (
    DIMENSIONS_ATTR,
    ZARR_BACKEND_ATTR,
    StoreURL,
    open_zarr_store,
)

_ZARR_METADATA_FILES = ("zarr.json", ".zmetadata", ".zgroup", ".zarray", ".zattrs")
# Attributes about the store itself; the views do not show them.
_STORAGE_ATTRS = frozenset({ZARR_BACKEND_ATTR, DIMENSIONS_ATTR})


def zarr_array_dimension_names(array: Any, name: str) -> tuple[str, ...]:
    """Zarr v3 ``dimension_names`` or v2 ``_ARRAY_DIMENSIONS`` of one array.

    Unlabelled axes are named ``{name}_dim{axis}``, as construction inputs
    name the axes of ``name``, so they never join two arrays.
    """

    names = getattr(array.metadata, "dimension_names", None)
    if names is None:
        names = array.attrs.get("_ARRAY_DIMENSIONS")
    if names is None or len(names) != array.ndim:
        names = (None,) * array.ndim
    return tuple(label or f"{name}_dim{axis}" for axis, label in enumerate(names))


def _dtype(array: Any) -> np.dtype:
    """The dtype of ``array`` in the byte order NumPy itself names it by.

    zarr names little-endian dtypes ``<`` even where that is the native
    order, which netCDF4 takes for a foreign one.
    """

    return np.dtype(np.dtype(array.dtype).str)


def _variable_length_dtype(array: Any) -> np.dtype | None:
    """``str`` or ``bytes`` for a variable-length string array, else ``None``.

    The unsized dtype netCDF4 reports for its string variables: a string's
    width is a property of the values read, so no data is read here.
    """

    if np.dtype(array.dtype).kind not in {"T", "O"}:
        return None
    from zarr.dtype import VariableLengthBytes

    metadata = array.metadata
    data_type = metadata.data_type if metadata.zarr_format == 3 else metadata.dtype
    return np.dtype(bytes if isinstance(data_type, VariableLengthBytes) else str)


def normalize_zarr_string_array(values: np.ndarray, *, name: str) -> np.ndarray:
    """Convert variable-length strings to a fixed-width array sized by the values."""

    if values.dtype.kind in {"U", "S"}:
        return values
    items = values.reshape(-1).tolist()
    for item in items:
        if not isinstance(item, (str, bytes)):
            raise ValueError(
                f"Zarr string variable {name!r} contains a non-string or missing "
                f"entry {item!r}"
            )
    if items and all(isinstance(item, bytes) for item in items):
        return np.asarray(items).reshape(values.shape)
    texts = [
        item.decode("utf-8") if isinstance(item, bytes) else item for item in items
    ]
    return np.asarray(texts, dtype="U" if texts else "U1").reshape(values.shape)


def _cf_missing_values(array: Any) -> list[Any]:
    """The values that mark missing data in ``array``.

    The ``_FillValue`` and ``missing_value`` attributes name them.  xarray
    writes the ``_FillValue`` of a Zarr v2 array only as the array's own
    ``fill_value``, where zarr's default of zero marks nothing.
    """

    markers = [
        value
        for name in ("_FillValue", "missing_value")
        for value in np.atleast_1d(array.attrs.get(name, ())).tolist()
        if value is not None
    ]
    if array.metadata.zarr_format == 2 and array.fill_value not in (None, 0):
        markers.append(np.asarray(array.fill_value).item())
    dtype = np.dtype(array.dtype)
    if dtype.kind == "f":
        return [dtype.type(_decode_float_marker(value, array)) for value in markers]
    # A marker the integer type cannot hold matches nothing, as in netCDF4.
    limits = np.iinfo(dtype)
    if _is_unsigned(array):
        high = np.iinfo(_unsigned_dtype(dtype)).max
        return [
            _as_unsigned(value, dtype)
            for value in markers
            if float(value).is_integer() and limits.min <= value <= high
        ]
    return [
        dtype.type(value)
        for value in markers
        if float(value).is_integer() and limits.min <= value <= limits.max
    ]


def _is_unsigned(array: Any) -> bool:
    """Whether signed storage holds unsigned values (``_Unsigned``)."""

    return np.dtype(array.dtype).kind == "i" and array.attrs.get("_Unsigned") in {
        "true",
        "True",
    }


def _unsigned_dtype(dtype: np.dtype) -> np.dtype:
    return np.dtype(dtype.str.replace("i", "u"))


def _as_unsigned(value: Any, dtype: np.dtype) -> Any:
    """A stored-value attribute, spelled signed or unsigned, as unsigned."""

    return value if value >= 0 else value + 2 ** (8 * dtype.itemsize)


def _decode_float_marker(value: Any, array: Any) -> float:
    """A float missing-value attribute; xarray writes base64 of its double.

    Four bytes are a float32 written the same way.
    """

    try:
        return float(value)
    except ValueError:
        pass
    try:
        stored = base64.b64decode(value, validate=True)
        return struct.unpack("<f" if len(stored) == 4 else "<d", stored)[0]
    except (binascii.Error, struct.error) as error:
        raise ValueError(
            f"Zarr array {array.name!r} has an undecodable missing-value "
            f"attribute {value!r}"
        ) from error


def _valid_limits(array: Any) -> tuple[Any, Any]:
    """CF ``(valid_min, valid_max)`` of the stored values, also from ``valid_range``."""

    if "valid_range" in array.attrs:
        low, high = array.attrs["valid_range"]
        return low, high
    return array.attrs.get("valid_min"), array.attrs.get("valid_max")


def _numeric_attribute(value: Any) -> Any:
    """A number or list of numbers as the NumPy scalar or array netCDF4 returns."""

    array = np.asarray(value)
    return array[()] if array.dtype.kind in "iuf" else value


def _is_cf_array(array: Any) -> bool:
    """Whether CF packing and missing values apply: external numeric data."""

    return (
        array.attrs.get(COMPLETE_DATA_ATTR) != "true"
        and np.dtype(array.dtype).kind in "iuf"
    )


def _decode_cf(array: Any, raw: np.ndarray) -> np.ndarray | np.ma.MaskedArray:
    """Mask missing values and unpack one read of an external array."""

    low, high = _valid_limits(array)
    if _is_unsigned(array):
        low, high = (
            None if limit is None else _as_unsigned(limit, raw.dtype)
            for limit in (low, high)
        )
        raw = raw.view(_unsigned_dtype(raw.dtype))
    mask = np.zeros(raw.shape, dtype=np.bool_)
    for marker in _cf_missing_values(array):
        mask |= np.isnan(raw) if marker != marker else raw == marker
    if low is not None:
        mask |= raw < low
    if high is not None:
        mask |= raw > high
    values = unpack_values(
        raw,
        _numeric_attribute(array.attrs.get("scale_factor")),
        _numeric_attribute(array.attrs.get("add_offset")),
    )
    return np.ma.MaskedArray(values, mask=mask) if mask.any() else values


def read_zarr_array(
    array: Any, selectors: tuple[Any, ...]
) -> np.ndarray | np.ma.MaskedArray:
    """Read ``normalize_selection`` selectors, decoded as netCDF4 decodes them."""

    chunks = array.chunks
    # Zarr fetches the shards of one read concurrently: a dense index vector
    # reads its covering range once instead of run by run.
    effective = list(selectors)
    gathers: list[tuple[int, np.ndarray]] = []
    for axis, index in enumerate(selectors):
        if (
            isinstance(index, np.ndarray)
            and index.size > 1
            and not prefer_sparse_axis_for_chunks(
                array.shape[axis], chunks[axis], index
            )
        ):
            low = int(index.min())
            effective[axis] = slice(low, int(index.max()) + 1)
            gathers.append((axis, index - low))

    def read_box(selection: tuple[Any, ...]) -> np.ndarray:
        box = forward_box(selection, array.shape)
        return box.finish(np.asarray(array[box.slices()]))

    raw = read_orthogonal(read_box, effective, chunk_shape=chunks)
    for axis, positions in gathers:
        raw = raw.take(positions, axis=output_axis(effective, axis))

    if _variable_length_dtype(array) is not None:
        return normalize_zarr_string_array(raw, name=array.name)
    decoded = decode_logical_array(
        raw.view(_dtype(raw)),
        logical_dtype=array.attrs.get(LOGICAL_DTYPE_ATTR),
        storage_dtype=_dtype(array),
        name=array.name,
        format_label="Zarr",
    )
    return _decode_cf(array, decoded) if _is_cf_array(array) else decoded


def _is_zarr_array_node(directory: Path) -> bool:
    if (directory / ".zarray").is_file():
        return True
    try:
        metadata = json.loads((directory / "zarr.json").read_bytes())
    except (OSError, ValueError):
        return False
    return metadata.get("node_type") == "array"


def capture_zarr_identity(path: Path) -> StoreIdentity:
    """Capture the root and every metadata file of a local Zarr store.

    Chunk keys below an array are not visited, so verification stats a few
    files per node.  A chunk rewritten in place under unchanged metadata is
    not detected; a resized, retyped or replaced array, group or store is.
    """

    metadata: list[str] = []
    for directory, children, files in os.walk(path):
        relative = Path(directory).relative_to(path)
        metadata.extend(
            str(relative / name) for name in files if name in _ZARR_METADATA_FILES
        )
        if _is_zarr_array_node(Path(directory)):
            children.clear()
    return StoreIdentity.capture(path, sorted(metadata))


class ZarrVariable:
    """Read view of one Zarr array with the NetCDF variable interface.

    Values decode as netCDF4 decodes them: logical dtypes, CF packing and
    missing values, unless the array is marked complete.
    """

    # Zarr stores strings whole, never as a trailing character axis.
    chartostring = False

    def __init__(self, array: Any, name: str, group: ZarrContainer) -> None:
        self._array = array
        self._group = group
        self.name = name
        self.dimensions = zarr_array_dimension_names(array, name)
        self.shape = tuple(array.shape)
        self.ndim = len(self.shape)
        self._attrs = {
            key: _numeric_attribute(value)
            for key, value in array.attrs.items()
            if key != LOGICAL_DTYPE_ATTR
        }
        # Marked logical arrays read, and report their dtype, as booleans.
        self.dtype = (
            np.dtype(np.bool_)
            if array.attrs.get(LOGICAL_DTYPE_ATTR) == BOOL_LOGICAL_DTYPE
            else _variable_length_dtype(array) or _dtype(array)
        )

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str) -> Any:
        return self._attrs[name]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["_attrs"][name]
        except KeyError:
            raise AttributeError(name) from None

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, selection: Any) -> np.ndarray | np.ma.MaskedArray:
        return read_zarr_array(
            self._array, normalize_selection(selection, self.shape, label="Zarr")
        )

    def chunking(self) -> tuple[int, ...]:
        return tuple(self._array.chunks)

    def group(self) -> ZarrContainer:
        return self._group


class ZarrContainer:
    """Read view of one Zarr group with the NetCDF dataset interface."""

    def __init__(self, group: Any) -> None:
        self._group = group
        self.variables = LazyMapping(
            group.array_keys(), lambda name: ZarrVariable(group[name], name, self)
        )
        self.groups = LazyMapping(
            group.group_keys(), lambda name: ZarrContainer(group[name])
        )

    @property
    def dimensions(self) -> dict[str, Dimension]:
        return store_dimensions(
            self.variables, self._group.attrs.get(DIMENSIONS_ATTR, {})
        )

    def ncattrs(self) -> list[str]:
        return [name for name in self._group.attrs if name not in _STORAGE_ATTRS]

    def getncattr(self, name: str) -> Any:
        return self._group.attrs[name]


def open_zarr_container(
    location: Path | StoreURL, *, group: str | None = None
) -> ZarrContainer:
    """Open a local or remote store, or its group ``group``, read-only.

    Consolidated metadata is not used: a later append leaves it stale.
    """

    zarr = require_optional_package("zarr", extra="zarr", feature="Zarr reader")
    if isinstance(location, StoreURL):
        store = open_zarr_store(
            location.url,
            read_only=True,
            storage_options=location.storage_options,
        )
    else:
        store = open_zarr_store(location, read_only=True)
    root = zarr.open_group(store=store, mode="r", use_consolidated=False)
    path = "/".join(filter(None, (group or "").split("/")))
    return ZarrContainer(root[path] if path else root)


class ZarrSources(StoreSources):
    """Captured Zarr stores; ``group`` names the group their views start at."""

    def __init__(
        self,
        identities: Mapping[Path | StoreURL, StoreIdentity | None],
        *,
        label: str,
        group: str | None = None,
    ) -> None:
        super().__init__(identities, label=label, group=group)
        self._group = group
        self._containers: dict[Path | StoreURL, ZarrContainer] = {}
        # zarr's event loop does not survive fork: a child opens its own groups.
        self._pid = os.getpid()

    def _capture(self, path: Path | StoreURL) -> StoreIdentity | None:
        return None if isinstance(path, StoreURL) else capture_zarr_identity(path)

    @contextmanager
    def _open(self, path: Path | StoreURL) -> Iterator[ZarrContainer]:
        if self._pid != os.getpid():
            self._containers, self._pid = {}, os.getpid()
        if path not in self._containers:
            self._containers[path] = open_zarr_container(path, group=self._group)
        yield self._containers[path]

    def close(self) -> None:
        self._containers.clear()


__all__ = [
    "ZarrContainer",
    "ZarrSources",
    "ZarrVariable",
    "capture_zarr_identity",
    "open_zarr_container",
    "read_zarr_array",
    "zarr_array_dimension_names",
]
