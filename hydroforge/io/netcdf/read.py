# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Orthogonal NetCDF reads, read-cache sizing, and read-chunk planning."""

import math
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from netCDF4 import Dataset, Variable
from pydantic import Field, validate_call

from hydroforge.core.validation import HydroForgeModel
from hydroforge.io.encoding import unpack_values
from hydroforge.io.netcdf.encoding import (
    BOOL_LOGICAL_DTYPE,
    BOOL_NETCDF_READ_DTYPES,
    LOGICAL_DTYPE_ATTR,
    read_netcdf_values,
)
from hydroforge.io.netcdf.options import ensure_hdf5_plugins
from hydroforge.io.selection import (
    coalesced_runs as _coalesced_runs,
)
from hydroforge.io.selection import (
    normalize_selection,
    output_axis,
    prefer_sparse_axis_for_chunks,
    read_orthogonal,
)

_NETCDF_VARIABLE_CACHE_BYTES = 80 * 1024 * 1024
_NETCDF_LOGICAL_CHUNK_BYTES = 256 * 1024 * 1024
# A common two-worker/prefetch-two loader can retain four queued chunks plus
# the chunk being consumed.  Keep compact point payloads near one variable
# cache budget across those five in-flight positions.
_POINT_NETCDF_CHUNK_BYTES = _NETCDF_VARIABLE_CACHE_BYTES // 5


def decodes_strings(variable: Any) -> bool:
    """Whether netCDF4 collapses the last character axis while reading."""

    return (
        np.dtype(variable.dtype) == np.dtype("S1")
        and getattr(variable, "_Encoding", None) is not None
        and variable.chartostring
        and bool(variable.shape)
    )


def decoded_dtype(variable: Any) -> np.dtype:
    """Dtype of netCDF4's automatic unsigned and packing decode.

    Apply the same scalar operations to empty storage: no file payload is read,
    and NumPy's promotion follows netCDF4 even for identity packing attributes.
    """

    dtype = np.dtype(variable.dtype)
    if getattr(variable, LOGICAL_DTYPE_ATTR, None) == BOOL_LOGICAL_DTYPE:
        if dtype not in BOOL_NETCDF_READ_DTYPES:
            raise TypeError("boolean NetCDF variables must use i1/u1 storage")
        return np.dtype(np.bool_)
    encoding = getattr(variable, "_Encoding", None)
    if decodes_strings(variable):
        kind = "S" if encoding in {"none", "None", "bytes"} else "U"
        return np.dtype(f"{kind}{variable.shape[-1]}")
    if dtype.kind == "i" and getattr(variable, "_Unsigned", None) in {"true", "True"}:
        dtype = np.dtype(dtype.str.replace("i", "u"))
    if not getattr(variable, "_isprimitive", True) or dtype.kind not in {"i", "u", "f"}:
        return dtype
    return unpack_values(
        np.empty(0, dtype=dtype),
        getattr(variable, "scale_factor", None),
        getattr(variable, "add_offset", None),
    ).dtype


def decoded_element_bytes(variable: Any) -> int:
    """Return a conservative in-memory element width for one variable read.

    netCDF4 applies packing attributes while reading, so a packed integer
    source materializes with the promoted attribute dtype.  Unpacked integer
    sources are promoted to float64 at the source payload boundary.
    """

    read_dtype = decoded_dtype(variable)
    if not np.issubdtype(read_dtype, np.floating):
        return max(8, read_dtype.itemsize)
    return read_dtype.itemsize


_PositiveCount = Annotated[int, Field(gt=0)]


@validate_call(config=HydroForgeModel.model_config)
def plan_read_chunk_len(
    path: str | Path,
    var_name: str,
    *,
    profile: Literal["grid", "points"] = "grid",
    fallback: _PositiveCount = 24,
    max_steps: _PositiveCount = 256,
    max_bytes: _PositiveCount | None = None,
    physical_chunk_multiplier: _PositiveCount = 1,
    step_alignment: _PositiveCount = 1,
) -> int:
    """Choose a bounded logical read batch from one variable's physical layout.

    ``profile="points"`` keeps compact point payloads within one variable cache
    across a prefetched loader while accepting a whole physical time chunk.
    """

    ensure_hdf5_plugins()
    with Dataset(Path(path), "r") as dataset:
        return plan_variable_chunk_len(
            dataset.variables[var_name],
            profile=profile,
            fallback=fallback,
            max_steps=max_steps,
            max_bytes=max_bytes,
            physical_chunk_multiplier=physical_chunk_multiplier,
            step_alignment=step_alignment,
        )


def plan_variable_chunk_len(
    variable: Any,
    *,
    profile: Literal["grid", "points"] = "grid",
    fallback: int = 24,
    max_steps: int = 256,
    max_bytes: int | None = None,
    physical_chunk_multiplier: int = 1,
    step_alignment: int = 1,
) -> int:
    """:func:`plan_read_chunk_len` of an open variable (NetCDF or a container view)."""

    if profile == "points":
        default_bytes = _POINT_NETCDF_CHUNK_BYTES
        physical_chunk_max_bytes = _NETCDF_LOGICAL_CHUNK_BYTES
    else:
        default_bytes = _NETCDF_LOGICAL_CHUNK_BYTES
        physical_chunk_max_bytes = None
    if max_bytes is None:
        max_bytes = default_bytes
    chunking = variable.chunking()
    time_axes = [
        index
        for index, name in enumerate(variable.dimensions)
        if name in {"time", "valid_time"}
    ]
    if len(time_axes) != 1:
        return fallback
    time_axis = time_axes[0]
    element_bytes = decoded_element_bytes(variable)
    bytes_per_step = element_bytes * math.prod(
        size for index, size in enumerate(variable.shape) if index != time_axis
    )
    memory_steps = max(1, max_bytes // max(1, bytes_per_step))
    if chunking == "contiguous" or not chunking:
        return max(1, min(fallback, max_steps, memory_steps))
    physical_steps = int(chunking[time_axis])
    if (
        physical_chunk_max_bytes is not None
        and physical_steps * bytes_per_step <= physical_chunk_max_bytes
    ):
        memory_steps = max(memory_steps, physical_steps)
    target_steps = max(
        fallback,
        physical_steps * physical_chunk_multiplier,
    )
    capacity_steps = min(max_steps, memory_steps)
    if step_alignment > 1:
        target_steps = (
            (target_steps + step_alignment - 1) // step_alignment
        ) * step_alignment
        aligned_capacity = (capacity_steps // step_alignment) * step_alignment
        if aligned_capacity >= step_alignment:
            capacity_steps = aligned_capacity
    return max(1, min(target_steps, capacity_steps))


def configure_variable_cache(
    variable: Any,
    selectors: tuple[Any, ...],
    *,
    time_axis: int,
    max_bytes: int = _NETCDF_VARIABLE_CACHE_BYTES,
) -> None:
    """Size a variable cache for one touched physical time slab.

    Only netCDF4 variables keep a chunk cache; other read views are left as is.
    """

    if not isinstance(variable, Variable):
        return
    chunking = variable.chunking()
    if chunking == "contiguous" or not chunking:
        return
    chunk_shape = tuple(int(value) for value in chunking)
    touched_chunks = 1
    for axis, (selector, chunk_size, axis_size) in enumerate(
        zip(
            selectors,
            chunk_shape,
            variable.shape,
            strict=True,
        )
    ):
        if axis == time_axis:
            continue
        if isinstance(selector, slice):
            start, stop, step = selector.indices(axis_size)
            if stop <= start:
                return
            if step == 1:
                first = start // chunk_size
                last = (stop - 1) // chunk_size
                count = last - first + 1
            else:
                count = np.unique(
                    np.arange(start, stop, step, dtype=np.int64) // chunk_size,
                ).size
        elif isinstance(selector, np.ndarray):
            count = np.unique(selector // chunk_size).size
        else:
            count = 1
        touched_chunks *= max(1, int(count))
    chunk_bytes = math.prod(chunk_shape) * np.dtype(variable.dtype).itemsize
    desired_bytes = min(max_bytes, max(chunk_bytes, touched_chunks * chunk_bytes))
    current_bytes, current_elements, preemption = variable.get_var_chunk_cache()
    if desired_bytes <= current_bytes:
        return
    variable.set_var_chunk_cache(
        size=desired_bytes,
        nelems=max(current_elements, touched_chunks * 2 + 1),
        preemption=preemption,
    )


def read_variable(variable: Any, selectors: tuple[Any, ...]) -> np.ndarray:
    """Read with :func:`normalize_selection` selectors using only slices.

    Each integer vector is read as one or more contiguous slices, then
    reordered in memory to match the requested index order.
    """

    chunking = variable.chunking()
    chunk_shape = (
        None
        if chunking == "contiguous" or not chunking
        else tuple(int(c) for c in chunking)
    )
    return read_orthogonal(
        lambda sel: read_netcdf_values(variable, sel if sel else Ellipsis),
        selectors,
        chunk_shape=chunk_shape,
    )


def prefer_sparse_axis(var: Any, axis: int, index: np.ndarray) -> bool:
    """Avoid whole rows only when selection and physical coverage are sparse."""

    chunking = var.chunking()
    chunk_size = (
        None if chunking == "contiguous" or not chunking else int(chunking[axis])
    )
    return prefer_sparse_axis_for_chunks(var.shape[axis], chunk_size, index)


__all__ = [
    "_coalesced_runs",
    "configure_variable_cache",
    "decoded_dtype",
    "decoded_element_bytes",
    "decodes_strings",
    "normalize_selection",
    "output_axis",
    "plan_read_chunk_len",
    "prefer_sparse_axis",
    "read_variable",
]
