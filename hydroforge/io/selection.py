# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Format-agnostic orthogonal selection and chunk-coalesced slicing."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


def normalize_selection(
    index: Any,
    shape: tuple[int, ...],
    *,
    label: str = "NetCDF",
) -> tuple[Any, ...]:
    """Bound one orthogonal index to integer, int64-vector, or slice selectors.

    Unsupported selectors raise ``TypeError`` and out-of-range positions raise
    ``IndexError``; each public entry point chooses its own error type.
    """

    selectors = list(_normalize_index(index, len(shape), label=label))
    for axis, selector in enumerate(selectors):
        if np.ma.isMaskedArray(selector):
            raise TypeError(f"{label} selectors must not be masked arrays")
        if isinstance(selector, (bool, np.bool_)):
            raise TypeError(f"{label} scalar boolean selectors are invalid")
        if isinstance(selector, slice):
            selectors[axis] = _normalize_integer_slice(selector, label=label)
            continue
        integer_array = _as_integer_array(selector, shape[axis], label=label)
        if integer_array is not None:
            selectors[axis] = integer_array
        elif _is_scalar_integer(selector):
            integer = int(selector)
            if not -shape[axis] <= integer < shape[axis]:
                raise IndexError("Integer index exceeds dimension size")
            selectors[axis] = integer
        else:
            raise TypeError(
                f"{label} selectors must be integer scalars, integer/boolean "
                "vectors, or slices"
            )
    return tuple(selectors)


def _normalize_index(index: Any, ndim: int, *, label: str) -> tuple[Any, ...]:
    """Expand an index into one selector per dimension, resolving Ellipsis."""

    if ndim == 0:
        if index is None or index is Ellipsis:
            return ()
        if isinstance(index, tuple) and len(index) == 0:
            return ()
        if isinstance(index, tuple) and len(index) == 1 and index[0] is Ellipsis:
            return ()

    if index is None or index is Ellipsis:
        return tuple(slice(None) for _ in range(ndim))
    if not isinstance(index, tuple):
        index = (index,)

    ellipsis_count = sum(1 for item in index if item is Ellipsis)
    if ellipsis_count > 1:
        raise IndexError(f"At most one ellipsis is allowed in a {label} index")
    if ellipsis_count == 1:
        fill_count = ndim - (len(index) - 1)
        if fill_count < 0:
            raise IndexError(f"{label} index has too many dimensions")
        expanded = []
        for item in index:
            if item is Ellipsis:
                expanded.extend(slice(None) for _ in range(fill_count))
            else:
                expanded.append(item)
        index = tuple(expanded)
    elif len(index) < ndim:
        index = index + tuple(slice(None) for _ in range(ndim - len(index)))

    if len(index) > ndim:
        raise IndexError(f"{label} index has too many dimensions")
    return index


def _is_scalar_integer(value: Any) -> bool:
    """Return True if the selector is a single integer (Python or numpy)."""

    if np.ma.isMaskedArray(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return False
    return arr.ndim == 0 and arr.dtype.kind in "iu"


def _normalize_integer_slice(value: slice, *, label: str) -> slice:
    """Return a slice whose explicit components are genuine integer values."""

    normalized: list[int | None] = []
    for component in (value.start, value.stop, value.step):
        if component is None:
            normalized.append(None)
            continue
        if isinstance(component, (bool, np.bool_)) or not isinstance(
            component,
            (int, np.integer),
        ):
            raise TypeError(f"{label} slice bounds must be integer values")
        normalized.append(int(component))
    if normalized[2] == 0:
        raise ValueError(f"{label} slice step cannot be zero")
    return slice(*normalized)


def _as_integer_array(
    selector: Any, axis_length: int, *, label: str
) -> np.ndarray | None:
    """Convert a sequence/boolean selector to a 1-D int64 index, else None."""

    if isinstance(selector, slice) or _is_scalar_integer(selector):
        return None
    try:
        arr = np.asarray(selector)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0:
        return None
    if arr.ndim != 1:
        raise IndexError(f"{label} sequence indices must be one-dimensional")
    if arr.dtype.kind == "b":
        if arr.size != axis_length:
            raise IndexError("Boolean index length must match the indexed axis")
        arr = np.flatnonzero(arr)
    elif arr.size == 0:
        arr = np.empty(0, dtype=np.int64)
    elif arr.dtype.kind in "iu":
        if arr.dtype.kind == "u":
            if np.any(arr >= axis_length):
                raise IndexError("Integer index exceeds dimension size")
        elif np.any((arr < -axis_length) | (arr >= axis_length)):
            raise IndexError("Integer index exceeds dimension size")
        arr = arr.astype(np.int64, copy=False)
    else:
        return None

    return np.where(arr < 0, arr + axis_length, arr).astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class ForwardBox:
    """A slice and index tuple as one forward box read and its post-read steps.

    Stores read boxes with unit steps; :meth:`finish` then applies each
    slice's step (reversing for a negative one) and drops indexed axes.
    """

    starts: tuple[int, ...]
    counts: tuple[int, ...]
    steps: tuple[int, ...]
    indexed: tuple[bool, ...]

    def slices(self) -> tuple[slice, ...]:
        """The box as unit-step slices, one element long on indexed axes."""

        return tuple(
            slice(start, start + count)
            for start, count in zip(self.starts, self.counts, strict=True)
        )

    def finish(self, block: np.ndarray, *, leading: int = 0) -> np.ndarray:
        """Step and squeeze a read box; ``leading`` axes precede the box."""

        steps = tuple(slice(None, None, step) for step in self.steps)
        if any(step != 1 for step in self.steps):
            block = block[(slice(None),) * leading + steps]
        dropped = tuple(
            leading + axis for axis, indexed in enumerate(self.indexed) if indexed
        )
        return np.squeeze(block, axis=dropped) if dropped else block


def forward_box(selectors: Sequence[Any], shape: Sequence[int]) -> ForwardBox:
    """Return the forward box covering slice and integer ``selectors``."""

    starts: list[int] = []
    counts: list[int] = []
    steps: list[int] = []
    indexed: list[bool] = []
    for axis, (item, extent) in enumerate(zip(selectors, shape, strict=True)):
        if isinstance(item, slice):
            start, stop, step = item.indices(int(extent))
            if step > 0:
                low, high = start, stop
            else:
                low, high = (stop + 1 if stop >= 0 else 0), start + 1
            starts.append(max(0, low))
            counts.append(max(0, high - max(0, low)))
            steps.append(step)
            indexed.append(False)
            continue
        position = int(item)
        if position < 0:
            position += int(extent)
        if not 0 <= position < int(extent):
            raise IndexError(
                f"index {int(item)} is out of bounds for axis {axis} with size {extent}"
            )
        starts.append(position)
        counts.append(1)
        steps.append(1)
        indexed.append(True)
    return ForwardBox(tuple(starts), tuple(counts), tuple(steps), tuple(indexed))


def output_axis(selectors: Sequence[Any], axis: int) -> int:
    """Map an input axis to its output axis after scalar dimensions collapse."""

    return sum(
        0 if _is_scalar_integer(selector) else 1 for selector in selectors[:axis]
    )


def coalesced_runs(
    index: np.ndarray,
    chunk_size: int | None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Coalesce fragmented selectors that occupy the same physical chunk."""

    if index.size == 0:
        return
    run_start = 0
    breaks = np.diff(index) != 1
    if chunk_size is not None and chunk_size > 0:
        breaks &= np.diff(index // chunk_size) != 0
    split_points = np.flatnonzero(breaks) + 1
    for run_stop in np.concatenate((split_points, np.array([index.size]))):
        run_index = index[run_start:run_stop]
        yield int(run_index[0]), int(run_index[-1]) + 1, run_index
        run_start = int(run_stop)


def compile_sequence_read_plan(index: np.ndarray, chunk_size: int | None):
    """Compile sorted chunk-coalesced slice runs and reorder maps for ``index``."""

    unique_index, inverse = np.unique(index, return_inverse=True)
    runs = []
    positions = []
    output_offset = 0
    for start, stop, run_index in coalesced_runs(unique_index, chunk_size):
        runs.append((start, stop))
        positions.append(output_offset + run_index - start)
        output_offset += stop - start
    selected = np.concatenate(positions) if positions else np.empty(0, dtype=np.int64)
    if np.array_equal(selected, np.arange(selected.size, dtype=np.int64)):
        selected = None
    else:
        selected.setflags(write=False)
    if np.array_equal(index, unique_index):
        inverse = None
    else:
        inverse.setflags(write=False)
    return tuple(runs), selected, inverse


@lru_cache(maxsize=16)
def cached_sequence_read_plan(payload: bytes, chunk_size: int | None):
    return compile_sequence_read_plan(
        np.frombuffer(payload, dtype=np.int64), chunk_size
    )


def prefer_sparse_axis_for_chunks(
    extent: int,
    chunk_size: int | None,
    index: np.ndarray,
) -> bool:
    """Avoid reading whole rows only when selection and chunk coverage are sparse."""

    if index.size * 4 >= extent:
        return False
    if chunk_size is None or chunk_size <= 0:
        return index.size <= 128
    touched = np.unique(index // chunk_size).size
    return touched <= 128 and touched * chunk_size * 2 < extent


def read_orthogonal(
    read_slice: Callable[[tuple[Any, ...]], np.ndarray],
    selectors: Sequence[Any],
    *,
    chunk_shape: Sequence[int] | None = None,
) -> np.ndarray:
    """Read :func:`normalize_selection` selectors through slice-only reads.

    Each integer vector is read as one or more contiguous slices, coalesced
    within the chunks of ``chunk_shape``, then reordered in memory.
    """

    return _read_sliced(read_slice, list(selectors), chunk_shape=chunk_shape)


def _read_sliced(
    read_slice: Callable[[tuple[Any, ...]], np.ndarray],
    selectors: list[Any],
    *,
    chunk_shape: Sequence[int] | None,
) -> np.ndarray:
    for axis, selector in enumerate(selectors):
        if isinstance(selector, np.ndarray):
            return _read_sequence_axis(
                read_slice, selectors, axis, selector, chunk_shape=chunk_shape
            )
    return read_slice(tuple(selectors))


def _read_sequence_axis(
    read_slice: Callable[[tuple[Any, ...]], np.ndarray],
    selectors: list[Any],
    axis: int,
    index: np.ndarray,
    *,
    chunk_shape: Sequence[int] | None,
) -> np.ndarray:
    axis_out = output_axis(selectors, axis)
    if index.size == 0:
        empty_selectors = selectors.copy()
        empty_selectors[axis] = slice(0, 0)
        return _read_sliced(read_slice, empty_selectors, chunk_shape=chunk_shape)

    chunk_size = (
        None
        if chunk_shape is None
        or axis >= len(chunk_shape)
        or int(chunk_shape[axis]) <= 0
        else int(chunk_shape[axis])
    )
    runs, selected_positions, inverse = (
        cached_sequence_read_plan(
            index.astype(np.int64, copy=False).tobytes(), chunk_size
        )
        if index.nbytes <= 128 * 1024
        else compile_sequence_read_plan(index, chunk_size)
    )
    chunks = []
    for start, stop in runs:
        slice_selectors = selectors.copy()
        slice_selectors[axis] = slice(start, stop)
        chunks.append(
            _read_sliced(read_slice, slice_selectors, chunk_shape=chunk_shape)
        )

    if len(chunks) == 1:
        data = chunks[0]
    elif any(np.ma.isMaskedArray(chunk) for chunk in chunks):
        data = np.ma.concatenate(chunks, axis=axis_out)
    else:
        data = np.concatenate(chunks, axis=axis_out)

    for positions in (selected_positions, inverse):
        if positions is not None:
            data = data.take(positions, axis=axis_out)
    return data
