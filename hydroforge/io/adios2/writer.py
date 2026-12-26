# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""ADIOS2 BP5 rank output: one ``output_rank{rank}[_{year}].bp`` per rank.

Each rank writes its own store without MPI, one BP5 step per output time;
it therefore runs under ``torchrun`` like the NetCDF writer.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from hydroforge.core.events import ModelEvent
from hydroforge.io.adios2.options import (
    BP5_ATTR_KIND_SUFFIX,
    BP5_BACKEND_ATTR,
    BP5_BACKEND_VALUE,
    BP5_KIND_BOOL,
    BP5_KIND_EMPTY_ARRAY,
    BP5_KIND_EMPTY_LIST,
    BP5_VARIABLES_ATTR,
    Adios2Options,
    is_lossy_adios2_operator,
    resolve_adios2_operator,
)
from hydroforge.io.backends import require_optional_package
from hydroforge.io.encoding import (
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    logical_dtype_encoding,
)
from hydroforge.io.files import fsync_paths, remove_path, tree_paths
from hydroforge.io.rank_output.pipeline import (
    PendingWrite,
    RowBatch,
    StreamingOutputPipeline,
)
from hydroforge.io.rank_output.schema import (
    COORDINATE_ATTR,
    FORMAT_ATTR,
    OUTPUT_FORMAT,
    OUTPUT_VERSION,
    RANK_ATTR,
    RUN_ID_ATTR,
    TIME_UNITS,
    UTC_OFFSET_ATTR,
    VERSION_ATTR,
    WORLD_SIZE_ATTR,
    OutputSchema,
    output_components,
    rank_file_name,
)
from hydroforge.io.time_encoding import date2num

logger = logging.getLogger(__name__)


def _bindings() -> Any:
    return require_optional_package(
        "adios2.bindings", extra="adios2", feature="ADIOS2 BP5 output"
    )


def attach_adios2_operator(
    var_handle: Any,
    operator: Any,
    *,
    op_name: str | None,
    dtype: np.dtype,
    size: int,
) -> None:
    """Attach ``operator`` to a variable unless it would corrupt the values.

    Lossy operators (``zfp``, ``sz``) attach to floating-point variables
    only, so IDs, counters, indices and boolean masks stay exact.  The
    binding's ``AddOperation`` takes the parameter mapping positionally.
    """

    if operator is None or size <= 0:
        return
    if is_lossy_adios2_operator(op_name) and np.dtype(dtype).kind != "f":
        return
    var_handle.AddOperation(operator, {})


def _define_encoded_attr(io: Any, name: str, kind: str, payload: Any) -> None:
    io.DefineAttribute(name, json.dumps(payload))
    io.DefineAttribute(name + BP5_ATTR_KIND_SUFFIX, kind)


def define_bp5_attr(io: Any, name: str, value: Any) -> None:
    """Define one BP5 attribute from a string, number, boolean, list or array."""

    if isinstance(value, str):
        io.DefineAttribute(name, value)
        return
    if isinstance(value, (bool, np.bool_)):
        _define_encoded_attr(io, name, BP5_KIND_BOOL, bool(value))
        return
    if isinstance(value, (list, tuple)):
        if not value:
            _define_encoded_attr(io, name, BP5_KIND_EMPTY_LIST, [])
            return
        if all(isinstance(item, str) for item in value):
            io.DefineAttribute(name, list(value))
            return
        value = np.asarray(value)
    if isinstance(value, (int, np.integer)):
        io.DefineAttribute(name, np.array([int(value)], dtype=np.int64))
        return
    if isinstance(value, (float, np.floating)):
        io.DefineAttribute(name, np.array([float(value)], dtype=np.float64))
        return
    if isinstance(value, np.ndarray):
        if value.size == 0:
            _define_encoded_attr(
                io, name, BP5_KIND_EMPTY_ARRAY, {"dtype": value.dtype.str}
            )
            return
        arr = value.astype(np.uint8) if value.dtype == np.bool_ else value
        io.DefineAttribute(name, np.ascontiguousarray(arr).reshape(-1))
        return
    io.DefineAttribute(name, str(value))


def _define_array(io: Any, name: str, values: np.ndarray) -> Any:
    """Define a whole array, or one row of an output, of the shape of ``values``."""

    shape = list(values.shape)
    return io.DefineVariable(name, values, shape, [0] * len(shape), shape, True)


@dataclass(slots=True)
class _OpenStore:
    """One BP5 store being written and the variables defined on it."""

    # Owns the native objects behind ``io`` and ``engine``.
    adios: Any
    io: Any
    # ``None`` once a flush closed it; the next step reopens the store.
    engine: Any | None = None
    variables: dict[str, Any] = field(default_factory=dict)
    # Coordinates and static arrays, written by the first step.
    statics: list[tuple[Any, np.ndarray]] = field(default_factory=list)
    steps: int = 0
    failed: bool = False


def _fsync_store(path: Path) -> None:
    fsync_paths((path.parent, *tree_paths(path)))


class Adios2OutputWriter(StreamingOutputPipeline):
    """The ADIOS2 BP5 rank stores of one output run.

    All outputs of a rank share one engine.  With ``workers=0`` the model
    thread hands steps to it and BP5's own ``AsyncWrite`` writes them beside
    the run; ``workers=1`` moves the engine calls to a background thread.
    """

    _label = "ADIOS2"
    _max_batch = 60
    _outputs_share_file = True

    def __init__(self, *, adios2_options: Adios2Options, **run: Any) -> None:
        self.adios2_options = adios2_options
        self._operator = resolve_adios2_operator(adios2_options)
        self._open_stores: dict[Path, _OpenStore] = {}
        super().__init__(**run)

    def _create_store(self, year: int | None) -> Path:
        ab = _bindings()
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_start",
                message="Creating ADIOS2 BP5 store structure",
                fields={"year": year},
            )
        )
        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / rank_file_name("", self.rank, year, storage="adios2")
        if os.path.lexists(target):
            # Aside first: an interrupted removal leaves no partial store.
            earlier = output_dir / f".{target.name}.{uuid4().hex}.old"
            os.replace(target, earlier)
            remove_path(earlier)

        adios = ab.ADIOS()
        io = adios.DeclareIO("hf_bp5_output")
        io.SetEngine("BP5")
        steps = max((s.write_batch_size for s in self._schemas.values()), default=1)
        io.SetParameters(
            self.adios2_options.engine_parameters(default_flush_steps=steps)
        )
        name, parameters = self._operator
        operator = (
            None
            if name is None
            else adios.DefineOperator("hf_operator", name, parameters)
        )
        header = self._header()
        for attribute, value in (
            (FORMAT_ATTR, OUTPUT_FORMAT),
            (VERSION_ATTR, OUTPUT_VERSION),
            (BP5_BACKEND_ATTR, BP5_BACKEND_VALUE),
            (RANK_ATTR, header.rank),
            (WORLD_SIZE_ATTR, header.world_size),
            (RUN_ID_ATTR, header.run_id),
        ):
            define_bp5_attr(io, attribute, value)
        if header.utc_offset is not None:
            define_bp5_attr(io, UTC_OFFSET_ATTR, header.utc_offset)
        store = _OpenStore(adios, io)
        outputs = []
        for variable, schema in self._schemas.items():
            for file_variable, long_name, description_suffix in output_components(
                variable, schema.order
            ):
                outputs.append(file_variable)
                self._define_output(
                    store,
                    file_variable,
                    schema,
                    long_name=long_name,
                    description=schema.description + description_suffix,
                    operator=operator,
                )
        define_bp5_attr(io, BP5_VARIABLES_ATTR, outputs)
        store.engine = io.Open(str(target), ab.Mode.Write)
        self._open_stores[target] = store
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_complete",
                message="Created ADIOS2 BP5 store for streaming",
                fields={
                    "path": str(target),
                    "outputs": len(outputs),
                    "steps": steps,
                    "compressor": name or "none",
                },
            )
        )
        return target

    def _define_output(
        self,
        store: _OpenStore,
        name: str,
        schema: OutputSchema,
        *,
        long_name: str,
        description: str,
        operator: Any,
    ) -> None:
        """Define one output, its coordinates and static arrays on ``store``."""

        coordinate = schema.output_coordinate
        coordinate_values = (
            None if coordinate is None else self._coord_cache[coordinate]
        )
        declared = bool(schema.coordinate_name) and coordinate_values is not None

        def attribute(key: str, value: Any) -> None:
            if value is not None:
                define_bp5_attr(store.io, f"{name}/{key}", value)

        def static(key: str, values: Any, dtype: Any = np.int64) -> None:
            # A writable copy: ``Engine.Put`` crashes on a read-only buffer.
            array = np.array(values, dtype=dtype, order="C")
            store.statics.append(
                (_define_array(store.io, f"{name}/{key}", array), array)
            )

        attribute("__dims", list(schema.data_dimensions))
        attribute(
            "__dim_extents",
            np.array([extent for _name, extent in schema.dimensions], dtype=np.int64),
        )
        attribute("__dtype", schema.dtype)
        attribute(COORDINATE_ATTR, schema.coordinate_name if declared else "")
        attribute("__description", description)
        attribute("__long_name", long_name)
        attribute("__units", schema.units)
        attribute("__time_aggregation", schema.time_aggregation)
        attribute("__actual_shape", str(schema.file_actual_shape))
        attribute("__tensor_shape", str(schema.tensor_shape))
        attribute(COMPLETE_DATA_ATTR, "true")
        attribute(LOGICAL_DTYPE_ATTR, schema.logical_dtype)
        attribute("__time_units", TIME_UNITS)
        attribute("__time_calendar", self.calendar)

        row = np.empty([extent for _name, extent in schema.dimensions], schema.dtype)
        data = store.variables[f"{name}/data"] = _define_array(
            store.io, f"{name}/data", row
        )
        attach_adios2_operator(
            data, operator, op_name=self._operator[0], dtype=row.dtype, size=row.size
        )
        store.variables[f"{name}/time"] = store.io.DefineVariable(
            f"{name}/time", np.empty((), dtype=np.float64)
        )
        if schema.batched:
            member_ids = self.ensemble_member_ids
            if member_ids is None:
                member_ids = range(dict(schema.dimensions)["ensemble"])
            static("ensemble", member_ids)
        if declared:
            static(
                f"coord/{schema.coordinate_name}",
                coordinate_values,
                coordinate_values.dtype,
            )
        for dimension, indices in schema.axis_indices:
            static(f"axis/{dimension}", indices)
        for dimension, axis_variable, values in schema.axis_coordinates:
            attribute(f"axis_coord/{axis_variable}/__dim", dimension)
            static(f"axis_coord/{axis_variable}", values)
        static_names = []
        for key, spec in self.static_vars.items():
            if spec["coordinate"] != schema.output_coordinate:
                continue
            path = f"static/{spec.get('name', key)}"
            storage, logical = logical_dtype_encoding(spec["values"].dtype)
            attribute(f"{path}/__dim", spec["dim"])
            attribute(f"{path}/__attrs", json.dumps(dict(spec["attrs"])))
            attribute(f"{path}/{LOGICAL_DTYPE_ATTR}", logical)
            static(path, spec["values"], storage)
            static_names.append(spec.get("name", key))
        if static_names:
            attribute("__statics", static_names)

    def _append(self, batches: tuple[RowBatch, ...]) -> None:
        """Write the rows as BP5 steps, one per output time."""

        steps: dict[tuple[float, Path], list[tuple[str, np.ndarray]]] = {}
        for batch in batches:
            data = batch.data
            if data.dtype == np.bool_:
                data = data.view(np.uint8)
            times = date2num(batch.times, units=TIME_UNITS, calendar=self.calendar)
            for row, time in enumerate(times):
                steps.setdefault((float(time), batch.path), []).append(
                    (batch.file_variable, data[row, ...])
                )
        for (time, path), rows in sorted(steps.items(), key=lambda step: step[0]):
            self._write_step_rows(path, time, rows)

    def _write_step_rows(
        self, path: Path, time: float, rows: list[tuple[str, np.ndarray]]
    ) -> None:
        store = self._open_stores[path]
        if store.failed:
            raise RuntimeError(
                f"an earlier append to ADIOS2 BP5 store {path} failed; "
                "later rows are refused"
            )
        ab = _bindings()
        try:
            if store.engine is None:
                store.engine = store.io.Open(str(path), ab.Mode.Append)
            engine = store.engine
            engine.BeginStep()
            for variable, array in store.statics:
                engine.Put(variable, array, ab.Mode.Sync)
            store.statics.clear()
            stamp = np.array(time, dtype=np.float64)
            for name, row in rows:
                engine.Put(store.variables[f"{name}/data"], row, ab.Mode.Sync)
                engine.Put(store.variables[f"{name}/time"], stamp, ab.Mode.Sync)
            engine.EndStep()
            store.steps += 1
        except BaseException:
            store.failed = True
            raise

    def _sync(self) -> None:
        """Make every appended step durable.

        ``Engine.Flush`` does not wait for BP5's asynchronous writer, so a
        crash right after it could lose the last steps a checkpoint already
        counts on.  Closing completes every write and the metadata; the next
        step reopens the store in append mode.  The reopen is deferred
        because ADIOS2 2.13 crashes closing an asynchronous append engine
        that wrote no step.
        """

        for path, store in self._open_stores.items():
            # A store with no step yet has nothing to make durable.
            if store.engine is None or not store.steps:
                continue
            try:
                store.engine.Close()
            except BaseException:
                store.failed = True
                raise
            store.engine = None
            _fsync_store(path)

    def _close_files(self, paths: tuple[Path, ...]) -> None:
        for path in paths:
            store = self._open_stores.pop(path)
            if store.engine is None:
                # A flush closed and synced it after its last step.
                continue
            try:
                store.engine.Close()
            except Exception:
                if not store.failed:
                    raise
                # The write failure is already reported; releasing the store
                # after it adds nothing.
                logger.warning(
                    "failed to close ADIOS2 BP5 store %s after a write failure",
                    path,
                    exc_info=True,
                )
            else:
                _fsync_store(path)

    def _finish_stores(self, stores: tuple[Path, ...]) -> None:
        if self._write_executors:
            future = self._write_executors[0].submit(self._close_files, stores)
            self._pending_writes.append(PendingWrite((), future))
            return
        try:
            self._close_files(stores)
        except Exception as error:
            self._latch_failures("ADIOS2 year rollover", [error])

    def _close_stores(self, failures: list[BaseException]) -> None:
        for path in tuple(self._open_stores):
            try:
                self._close_files((path,))
            except BaseException as error:
                failures.append(error)
