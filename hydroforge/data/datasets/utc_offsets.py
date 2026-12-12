# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Fixed UTC offsets of gridded forcing: logical local time over UTC records.

A dataset declaring ``utc_offset`` reads local time ``t`` from the record
whose interval starts at UTC ``t - offset`` (``local = utc + offset``).  An
offset is one duration or a ``(lat, lon)`` ``timedelta64`` array; cells
sharing an offset form one group, and every group reads its own shifted
records out of one contiguous chunk read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import numpy as np

from hydroforge.core.arrays import immutable_array
from hydroforge.core.time import timedelta_microseconds, utc_offset_duration
from hydroforge.data.datasets.plan import SourceChunk

OffsetAlignment = Literal["exact", "nearest"]
_SECOND = 1_000_000
_DAY = 86_400 * _SECOND
# Rows times columns gathered per group block (64 MiB of float32).
_GATHER_ELEMENTS = 1 << 24


def utc_offset_value(value: Any) -> timedelta | np.ndarray | None:
    """Validate a declared ``utc_offset``: a duration, a fixed timezone, or an array.

    Arrays need a ``timedelta64`` dtype (bare numbers have no unit) and are
    kept as whole seconds, ``timedelta64[s]``.
    """

    if value is None:
        return None
    if isinstance(value, np.timedelta64):
        seconds = value.astype("timedelta64[s]")
        if np.isnat(value) or seconds.astype(value.dtype) != value:
            raise ValueError("utc_offset must be a whole number of seconds")
        value = seconds.item()
    if not isinstance(value, np.ndarray):
        return utc_offset_duration(value)
    if np.ma.isMaskedArray(value):
        raise ValueError("utc_offset must not be a masked array")
    if value.dtype.kind != "m":
        raise TypeError(
            "utc_offset arrays must have a timedelta64 dtype such as "
            "timedelta64[m]; bare numbers have no unit"
        )
    if value.ndim != 2:
        raise ValueError("utc_offset arrays must have the grid shape (lat, lon)")
    if np.isnat(value).any():
        raise ValueError("utc_offset arrays must not contain NaT")
    microseconds = value.astype("timedelta64[us]")
    if not np.array_equal(microseconds.astype(value.dtype), value):
        raise ValueError("utc_offset arrays must be whole seconds")
    integers = microseconds.astype(np.int64)
    if np.any(integers % _SECOND):
        raise ValueError("utc_offset arrays must be whole seconds")
    if np.any(np.abs(integers) >= _DAY):
        raise ValueError("utc_offset values must lie strictly within one day")
    return immutable_array(microseconds.astype("timedelta64[s]"), order="C")


def _aligned(
    offsets: np.ndarray, interval: timedelta, alignment: OffsetAlignment
) -> np.ndarray:
    """Offsets (µs) on whole source records: exact, or rounded half away from zero."""

    step = timedelta_microseconds(interval)
    if alignment == "exact":
        misaligned = offsets[offsets % step != 0]
        if misaligned.size:
            first = timedelta(microseconds=int(misaligned[0]))
            raise ValueError(
                f"utc_offset {first} is not a whole multiple of the source "
                f"record interval {interval}; round the offsets or declare "
                "offset_alignment='nearest'"
            )
        return offsets
    whole = (2 * np.abs(offsets) + step) // (2 * step)
    return np.sign(offsets) * whole * step


@dataclass(frozen=True, slots=True)
class OffsetGroups:
    """Applied UTC offsets, the storage offset of each group and the cell groups.

    ``cells`` holds the group of every flattened grid cell, ``None`` when one
    offset applies everywhere.
    """

    offsets: tuple[timedelta, ...]
    storage: tuple[timedelta, ...]
    cells: np.ndarray | None

    @classmethod
    def resolve(
        cls,
        declared: timedelta | np.ndarray | None,
        *,
        record_offset: timedelta,
        interval: timedelta,
        alignment: OffsetAlignment,
    ) -> OffsetGroups:
        if declared is None:
            values = np.zeros(1, dtype=np.int64)
            cells = None
        elif isinstance(declared, timedelta):
            values = np.asarray([timedelta_microseconds(declared)], dtype=np.int64)
            cells = None
        else:
            flat = declared.astype("timedelta64[us]").astype(np.int64).ravel()
            values, cells = np.unique(flat, return_inverse=True)
        aligned = _aligned(values, interval, alignment)
        offsets, merged = np.unique(aligned, return_inverse=True)
        if cells is not None:
            cells = immutable_array(merged[cells].astype(np.int32), order="C")
            if offsets.size == 1:
                cells = None
        applied = tuple(timedelta(microseconds=int(value)) for value in offsets)
        return cls(
            offsets=applied,
            storage=tuple(record_offset - offset for offset in applied),
            cells=cells,
        )

    @property
    def clock(self) -> timedelta | Literal["spatial"]:
        """The schedule clock marker of these offsets."""

        return self.offsets[0] if len(self.offsets) == 1 else "spatial"


@dataclass(frozen=True, slots=True)
class OffsetReads:
    """Compiled shifted reads: each chunk's record times and group rows.

    ``rows[chunk][group]`` is the first row of that group's ``counts[chunk]``
    consecutive records in the chunk read, or their explicit row indices;
    ``None`` for a group the reads leave out (a view without its cells).
    """

    groups: OffsetGroups
    rows: tuple[tuple[int | np.ndarray | None, ...], ...]
    counts: tuple[int, ...]

    @classmethod
    def compile(
        cls,
        groups: OffsetGroups,
        chunks: Any,
        *,
        interval: timedelta | None,
        factor: int,
        present: Sequence[int] | None = None,
    ) -> tuple[OffsetReads, list[list[Any]]]:
        """Group rows and the ascending record times of every chunk.

        With ``present``, only those groups are read: the other groups' rows
        are ``None`` and their records stay out of the chunk reads.
        """

        storage = np.asarray(
            [timedelta_microseconds(offset) for offset in groups.storage],
            dtype=np.int64,
        )
        kept = np.arange(storage.size) if present is None else np.asarray(present)
        step = 0 if interval is None else timedelta_microseconds(interval)
        rows: list[tuple[int | np.ndarray, ...]] = []
        counts: list[int] = []
        records: list[list[Any]] = []
        for chunk in chunks:
            samples = _sample_offsets(chunk, step, factor)
            per_group = storage[kept, None] + samples[None, :]
            union, inverse = np.unique(per_group, return_inverse=True)
            inverse = inverse.reshape(per_group.shape)
            consecutive = np.arange(samples.size, dtype=inverse.dtype)
            chunk_rows: list[int | np.ndarray | None] = [None] * storage.size
            for group, row in zip(kept.tolist(), inverse, strict=True):
                chunk_rows[group] = (
                    int(row[0])
                    if np.array_equal(row, row[0] + consecutive)
                    else immutable_array(row, dtype=np.int64)
                )
            rows.append(tuple(chunk_rows))
            counts.append(int(samples.size))
            records.append(
                [chunk.source_start + timedelta(microseconds=int(u)) for u in union]
            )
        return cls(groups=groups, rows=tuple(rows), counts=tuple(counts)), records


def _sample_offsets(chunk: SourceChunk, step: int, factor: int) -> np.ndarray:
    """Record offsets (µs) after ``chunk.source_start`` of its unshifted samples."""

    samples = np.arange(chunk.length, dtype=np.int64) * timedelta_microseconds(
        chunk.interval
    )
    if factor > 1:
        samples = (
            samples[:, None] + np.arange(factor, dtype=np.int64)[None, :] * step
        ).ravel()
    return samples


ColumnGroups = tuple[tuple[int, slice | np.ndarray], ...]


def column_groups(
    cells: np.ndarray | None, selection: np.ndarray | None
) -> ColumnGroups:
    """The value columns of each offset group in one (selected) read."""

    if cells is None:
        return ((0, slice(None)),)
    groups = cells if selection is None else cells[selection]
    if groups.size == 0:
        return ()
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.diff(groups[order])) + 1
    result = []
    for part in np.split(order, bounds):
        if part.size == groups.size:
            columns: slice | np.ndarray = slice(None)
        elif int(part[-1]) - int(part[0]) + 1 == part.size:
            columns = slice(int(part[0]), int(part[-1]) + 1)
        else:
            columns = immutable_array(part, dtype=np.int64)
        result.append((int(groups[part[0]]), columns))
    return tuple(result)


def shifted_convert(
    values: np.ndarray,
    reads: OffsetReads,
    columns: ColumnGroups,
    index: int,
    finish: Any,
) -> np.ndarray | dict[str, np.ndarray]:
    """Convert each group's shifted records of one raw chunk read.

    ``finish`` ingests, aggregates, converts units and narrows one
    ``(records, columns)`` block; a single group spanning every column keeps
    the read's shape and so its exact unshifted conversion.
    """

    count = reads.counts[index]
    starts = reads.rows[index]

    def records(group: int) -> slice | np.ndarray:
        start = starts[group]
        return slice(start, start + count) if isinstance(start, int) else start

    if len(columns) == 1 and columns[0][1] == slice(None):
        return finish(values[records(columns[0][0])])
    flat = values.reshape(values.shape[0], -1)
    if not columns:
        result = finish(flat[:count])
        return _reshaped(result, values.shape[1:])
    width = flat.shape[1]
    out: np.ndarray | dict[str, np.ndarray] | None = None
    block = max(1, _GATHER_ELEMENTS // max(1, count))
    for group, selected in columns:
        rows = records(group)
        indices = (
            np.arange(width)[selected] if isinstance(selected, slice) else selected
        )
        for begin in range(0, indices.size, block):
            part = indices[begin : begin + block]
            contiguous = int(part[-1]) - int(part[0]) + 1 == part.size
            target = slice(int(part[0]), int(part[-1]) + 1) if contiguous else part
            if isinstance(rows, slice) or isinstance(target, slice):
                result = finish(flat[rows, target])
            else:
                result = finish(flat[np.ix_(rows, target)])
            if out is None:
                out = _allocate(result, width)
            if isinstance(result, dict):
                for name, array in result.items():
                    out[name][:, target] = array
            else:
                out[:, target] = result
    return _reshaped(out, values.shape[1:])


def _allocate(
    result: np.ndarray | dict[str, np.ndarray], width: int
) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(result, dict):
        return {
            name: np.empty((array.shape[0], width), array.dtype)
            for name, array in result.items()
        }
    return np.empty((result.shape[0], width), result.dtype)


def _reshaped(
    result: np.ndarray | dict[str, np.ndarray], spatial: tuple[int, ...]
) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(result, dict):
        return {
            name: array.reshape(array.shape[0], *spatial)
            for name, array in result.items()
        }
    return result.reshape(result.shape[0], *spatial)
