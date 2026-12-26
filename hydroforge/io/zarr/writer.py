# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Zarr v3 rank output: one ``rank_{rank}[_{year}].zarr`` store per rank.

Every output is a group of the store with the dimensions, coordinates and
attributes of its NetCDF rank file.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hydroforge.core.events import ModelEvent
from hydroforge.io.backends import require_optional_package
from hydroforge.io.encoding import COMPLETE_DATA_ATTR
from hydroforge.io.files import (
    atomic_output_directory,
    fsync_paths,
    tree_paths,
)
from hydroforge.io.rank_output.pipeline import (
    RowBatch,
    StreamingOutputPipeline,
    raise_append_failures,
)
from hydroforge.io.rank_output.schema import (
    COMMITTED_STEPS_ATTR,
    COORDINATE_ATTR,
    FORMAT_ATTR,
    OUTPUT_FORMAT,
    OUTPUT_VERSION,
    POINT_DIM,
    RANK_ATTR,
    RUN_ID_ATTR,
    TIME_DIM,
    TIME_UNITS,
    UTC_OFFSET_ATTR,
    VERSION_ATTR,
    WORLD_SIZE_ATTR,
    OutputSchema,
    RankFileHeader,
    output_components,
    rank_file_name,
)
from hydroforge.io.time_encoding import date2num
from hydroforge.io.zarr.options import (
    TIME_CHUNK,
    VECTOR_CHUNK,
    ZARR_BACKEND_ATTR,
    ZARR_BACKEND_VALUE,
    StoreURL,
    ZarrOptions,
    build_zarr_compressor,
    consolidate_zarr_store,
    open_zarr_store,
    plan_streaming_zarr_layout,
    store_location,
)


def zarr_header_attrs(header: RankFileHeader) -> dict[str, Any]:
    """Root attributes of a Zarr rank store, as NetCDF rank files carry them."""

    attrs: dict[str, Any] = {
        FORMAT_ATTR: OUTPUT_FORMAT,
        VERSION_ATTR: OUTPUT_VERSION,
        ZARR_BACKEND_ATTR: ZARR_BACKEND_VALUE,
        RANK_ATTR: header.rank,
        WORLD_SIZE_ATTR: header.world_size,
        RUN_ID_ATTR: header.run_id,
    }
    if header.utc_offset is not None:
        attrs[UTC_OFFSET_ATTR] = header.utc_offset
    return attrs


def _create_vector(
    group: Any,
    name: str,
    values: np.ndarray,
    dimension: str,
    *,
    compressor: Any,
    attributes: Mapping[str, Any] = {},
) -> None:
    """Write one coordinate, index or static variable of an output."""

    array = group.create_array(
        name,
        shape=values.shape,
        chunks=(max(1, min(values.size, VECTOR_CHUNK)),),
        dtype=values.dtype,
        dimension_names=(dimension,),
        compressors=compressor,
        attributes={**attributes, COMPLETE_DATA_ATTR: "true"},
    )
    if values.size:
        array[:] = values


def _define_output(
    root: Any,
    *,
    file_variable: str,
    long_name: str,
    description_suffix: str,
    schema: OutputSchema,
    header: RankFileHeader,
    coordinate_values: np.ndarray | None,
    calendar: str,
    static_variables: Mapping[str, Mapping[str, Any]],
    ensemble_member_ids: tuple[int, ...] | None,
    options: ZarrOptions,
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Define one output, without rows, and return its chunks and shards."""

    compressor = build_zarr_compressor(options)
    declared = bool(schema.coordinate_name) and coordinate_values is not None
    attributes = {
        **zarr_header_attrs(header),
        COMMITTED_STEPS_ATTR: 0,
        COORDINATE_ATTR: schema.coordinate_name if declared else "",
        "title": f"Time series for rank {header.rank}: {long_name}",
        "original_variable_name": long_name,
    }
    if schema.time_aggregation is not None:
        attributes["time_aggregation"] = schema.time_aggregation
    group = root.create_group(file_variable, attributes=attributes)

    group.create_array(
        TIME_DIM,
        shape=(0,),
        chunks=(max(TIME_CHUNK, schema.write_batch_size),),
        dtype=np.dtype("f8"),
        dimension_names=(TIME_DIM,),
        compressors=None,
        attributes={"units": TIME_UNITS, "calendar": calendar},
    )
    if schema.batched:
        member_ids = ensemble_member_ids
        if member_ids is None:
            member_ids = range(dict(schema.dimensions)["ensemble"])
        _create_vector(
            group,
            "ensemble",
            np.asarray(member_ids, dtype=np.int64),
            "ensemble",
            compressor=compressor,
        )
    if declared:
        _create_vector(
            group,
            schema.coordinate_name,
            np.asarray(coordinate_values),
            POINT_DIM,
            compressor=compressor,
        )
    for dimension, indices in schema.axis_indices:
        _create_vector(
            group,
            dimension,
            np.asarray(indices, dtype=np.int64),
            dimension,
            compressor=compressor,
            attributes={"long_name": f"global logical index of {dimension}"},
        )
    for dimension, variable_name, values in schema.axis_coordinates:
        _create_vector(
            group,
            variable_name,
            np.asarray(values, dtype=np.int64),
            dimension,
            compressor=compressor,
            attributes={"long_name": f"global logical index of each {dimension} cell"},
        )
    for name, spec in static_variables.items():
        if spec["coordinate"] != schema.output_coordinate:
            continue
        _create_vector(
            group,
            spec.get("name", name),
            np.asarray(spec["values"]),
            spec["dim"],
            compressor=compressor,
            attributes=spec["attrs"],
        )

    dtype = np.dtype(schema.dtype)
    row_dimensions = schema.data_dimensions[1:]
    row_shape = tuple(extent for _name, extent in schema.dimensions)
    chunks, shards = plan_streaming_zarr_layout(
        options,
        dtype=dtype,
        row_shape=row_shape,
        write_batch_size=schema.write_batch_size,
        point_axis=(
            row_dimensions.index(POINT_DIM) if POINT_DIM in row_dimensions else None
        ),
    )
    group.create_array(
        file_variable,
        shape=(0, *row_shape),
        chunks=chunks,
        shards=shards,
        dtype=dtype,
        dimension_names=schema.data_dimensions,
        compressors=compressor,
        attributes={
            COMPLETE_DATA_ATTR: "true",
            "description": schema.description + description_suffix,
            **({} if schema.units is None else {"units": schema.units}),
            "actual_shape": str(schema.file_actual_shape),
            "tensor_shape": str(schema.tensor_shape),
            "long_name": long_name,
        },
    )
    return chunks, shards


@dataclass(slots=True)
class _OpenOutput:
    """The arrays of one output being appended and its committed rows."""

    group: Any
    data: Any
    time: Any
    committed: int
    last_time: float | None
    # Time chunks of ``data`` and ``time`` written since the last sync.
    unsynced: tuple[set[int], set[int]] = field(default_factory=lambda: (set(), set()))


class _ZarrAppender:
    """Appends of one output worker, and the outputs it holds open.

    An output whose append failed is refused afterwards: appending later rows
    would close the gap silently instead of leaving the rows before it.
    """

    def __init__(self) -> None:
        self._outputs: dict[tuple[Path | StoreURL, str], _OpenOutput] = {}
        self._failed: set[tuple[Path | StoreURL, str]] = set()

    def append(self, batches: tuple[RowBatch, ...]) -> None:
        """Append each batch in order."""

        failed: list[tuple[str, BaseException]] = []
        for index, batch in enumerate(batches):
            try:
                self._append(batch)
            except BaseException as error:
                # An ``Exception`` costs only its own output; anything else
                # leaves this batch and the rest of the task unappended.
                fatal = not isinstance(error, Exception)
                self._failed.update(
                    (lost.path, lost.file_variable)
                    for lost in (batches[index:] if fatal else (batch,))
                )
                if fatal:
                    raise
                failed.append((batch.stream, error))
        raise_append_failures("Zarr", failed, requested=len(batches))

    def _open(self, store: Path | StoreURL, name: str) -> _OpenOutput:
        zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 output")
        group = zarr.open_group(
            store=_open_store(store),
            path=name,
            mode="r+",
            use_consolidated=False,
        )
        time = group[TIME_DIM]
        committed = group.attrs[COMMITTED_STEPS_ATTR]
        if time.shape[0] != committed:
            raise RuntimeError(
                f"Zarr output {store}/{name} contains an uncommitted append tail: "
                f"committed={committed}, physical={time.shape[0]}"
            )
        return _OpenOutput(
            group=group,
            data=group[name],
            time=time,
            committed=committed,
            last_time=float(time[committed - 1]) if committed else None,
        )

    def _append(self, batch: RowBatch) -> None:
        """Append one batch; its rows count once ``committed_steps`` covers them."""

        key = (batch.path, batch.file_variable)
        if key in self._failed:
            raise RuntimeError(
                f"an earlier append to Zarr output {batch.path}/{batch.file_variable} "
                "failed; later rows are refused"
            )
        output = self._outputs.get(key)
        if output is None:
            output = self._outputs[key] = self._open(*key)
        times = np.asarray(
            date2num(
                batch.times,
                units=TIME_UNITS,
                calendar=output.time.attrs["calendar"],
            ),
            dtype=np.float64,
        )
        previous = () if output.last_time is None else (output.last_time,)
        if not np.isfinite(times).all() or np.any(np.diff((*previous, *times)) <= 0):
            raise ValueError(
                "Zarr write timestamps must be finite and strictly increasing"
            )
        start, stop = output.committed, output.committed + len(times)
        output.time.resize((stop,))
        output.time[start:stop] = times
        output.data.resize((stop, *output.data.shape[1:]))
        if batch.data.size:
            output.data[start:stop] = batch.data
        output.group.attrs[COMMITTED_STEPS_ATTR] = stop
        output.committed, output.last_time = stop, float(times[-1])
        for array, unsynced in zip(
            (output.data, output.time), output.unsynced, strict=True
        ):
            step = (array.shards or array.chunks)[0]
            unsynced.update(range(start // step, (stop - 1) // step + 1))

    def unsynced(
        self, stores: tuple[Path | StoreURL, ...] | None
    ) -> Iterator[tuple[Path, _OpenOutput]]:
        """Yield the group and state of each local output with unsynced rows."""

        for (store, name), output in self._outputs.items():
            if isinstance(store, StoreURL) or not any(output.unsynced):
                continue
            if stores is None or store in stores:
                yield store / name, output

    def release(self, stores: tuple[Path | StoreURL, ...]) -> None:
        """Drop the open outputs of stores that receive no further rows."""

        for key in [key for key in self._outputs if key[0] in stores]:
            del self._outputs[key]


def _open_store(location: Path | StoreURL) -> Any:
    if isinstance(location, StoreURL):
        return open_zarr_store(location.url, storage_options=location.storage_options)
    return open_zarr_store(location)


def _node_paths(directory: Path) -> tuple[Path, Path]:
    """Return the metadata file and the directory of a group or array."""

    return directory / "zarr.json", directory


def _row_paths(group: Path, output: _OpenOutput) -> Iterator[Path]:
    """Yield what the unsynced rows of one output wrote below its group."""

    for name, unsynced in zip((group.name, TIME_DIM), output.unsynced, strict=True):
        array = group / name
        yield from _node_paths(array)
        chunks = array / "c"
        if chunks.is_dir():
            yield chunks
        for index in unsynced:
            chunk = chunks / str(index)
            if chunk.is_file():
                yield chunk
            else:
                yield from tree_paths(chunk)


class ZarrOutputWriter(StreamingOutputPipeline):
    """The Zarr v3 rank stores of one output run.

    Compression and store writes release the GIL, so the output workers are
    threads and the ring stays private to the process.
    """

    _label = "Zarr"
    _max_batch = 366
    _native_bool = True
    _native_float16 = True

    def __init__(self, *, zarr_options: ZarrOptions, **run: Any) -> None:
        self.zarr_options = zarr_options
        super().__init__(**run)
        # One per worker, or one in process.
        self._appenders = [_ZarrAppender() for _ in range(max(1, self.num_workers))]

    def _create_store(self, year: int | None) -> Path | StoreURL:
        """Create the complete store, without rows, before it takes its name."""

        zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 output")
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_start",
                message="Creating Zarr v3 store structure",
                fields={"year": year},
            )
        )
        options = self.zarr_options
        base = (
            Path(self.output_dir)
            if options.store_url is None
            else store_location(options.store_url, options.storage_options)
        )
        target = base / rank_file_name("", self.rank, year, storage="zarr")
        if isinstance(target, StoreURL):
            layouts = self._define_outputs(zarr, target)
        else:
            with atomic_output_directory(target) as staged:
                layouts = self._define_outputs(zarr, staged)
        for output, steps, chunks, shards in layouts:
            self._emit_event(
                ModelEvent(
                    level="info",
                    name="output.batch_configured",
                    message="Configured Zarr v3 write batch",
                    fields={
                        "output": output,
                        "steps": steps,
                        "chunks": chunks,
                        "shards": shards,
                    },
                )
            )
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_complete",
                message="Created Zarr v3 store for streaming",
                fields={"path": str(target), "outputs": len(layouts)},
            )
        )
        return target

    def _define_outputs(
        self, zarr: Any, location: Path | StoreURL
    ) -> list[tuple[Any, ...]]:
        """Define every output and return its write batch, chunks and shards."""

        header = self._header()
        root = zarr.create_group(
            store=_open_store(location),
            zarr_format=3,
            overwrite=True,
            attributes=zarr_header_attrs(header),
        )
        layouts = []
        for variable, schema in self._schemas.items():
            coordinate = schema.output_coordinate
            for file_variable, long_name, description_suffix in output_components(
                variable, schema.order
            ):
                chunks, shards = _define_output(
                    root,
                    file_variable=file_variable,
                    long_name=long_name,
                    description_suffix=description_suffix,
                    schema=schema,
                    header=header,
                    coordinate_values=(
                        None if coordinate is None else self._coord_cache[coordinate]
                    ),
                    calendar=self.calendar,
                    static_variables=self.static_vars,
                    ensemble_member_ids=self.ensemble_member_ids,
                    options=self.zarr_options,
                )
                layouts.append((file_variable, schema.write_batch_size, chunks, shards))
        return layouts

    def _append(self, batches: tuple[RowBatch, ...]) -> None:
        self._appenders[0].append(batches)

    def _submit_append(self, worker: int, batches: tuple[RowBatch, ...]) -> Future[Any]:
        return self._write_executors[worker].submit(
            self._appenders[worker].append, batches
        )

    def _finish_stores(self, stores: tuple[Path | StoreURL, ...]) -> None:
        failures = self._collect_writes(None)
        if not failures:
            try:
                self._sync(stores)
                for appender in self._appenders:
                    appender.release(stores)
                self._consolidate(stores)
            except Exception as error:
                self._poisoned = None
                failures.append(error)
        self._latch_failures("Zarr year rollover", failures)

    def _consolidate(self, stores: tuple[Path | StoreURL, ...]) -> None:
        if not self.zarr_options.consolidate_metadata:
            return
        for store in stores:
            consolidate_zarr_store(_open_store(store))
            if not isinstance(store, StoreURL):
                fsync_paths(_node_paths(store))

    def _sync(self, stores: tuple[Path | StoreURL, ...] | None = None) -> None:
        """Fsync what was written to local stores since the last sync.

        A durability flush then costs the new time chunks, not the store.
        """

        written = [
            entry for appender in self._appenders for entry in appender.unsynced(stores)
        ]
        fsync_paths(path for entry in written for path in _row_paths(*entry))
        # The groups count the committed rows, so they follow the rows.
        fsync_paths(path for group, _output in written for path in _node_paths(group))
        for _group, output in written:
            for chunks in output.unsynced:
                chunks.clear()

    def _close_stores(self, failures: list[BaseException]) -> None:
        try:
            self._sync()
            if not failures:
                self._consolidate(tuple(self._stores.values()))
        except BaseException as error:
            failures.append(error)
