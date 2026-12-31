# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""The output pipeline from device results to rank files, for every format.

:class:`StreamingOutputPipeline` copies finalized rows into the ring, checks
them, and hands full slots to its output workers.  A format subclasses it to
create its files, append rows to them and make them durable.
"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import cftime
import numpy as np
import torch

from hydroforge.core.arrays import torch_to_numpy_dtype
from hydroforge.core.errors import (
    DeviceStatusError,
    ResourceCleanupError,
    cleanup_on_exit,
    failure_description,
)
from hydroforge.core.events import ModelEvent
from hydroforge.io.encoding import (
    narrowing_flag,
    raise_narrowing_failures,
    saved_dtype,
)
from hydroforge.io.rank_output.ring import (
    MAX_BATCH,
    OutputRing,
    RingSlots,
    page_lockable,
    place_slots,
    plan_output_batches,
)
from hydroforge.io.rank_output.schema import (
    TIME_UNITS,
    OutputSchema,
    RankFileHeader,
    output_components,
)
from hydroforge.io.time_encoding import date2num

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PendingWrite:
    """One background task and the rows it appends per stream."""

    step_counts: tuple[tuple[str, int], ...]
    future: Future[Any]


@dataclass(frozen=True, slots=True)
class RowBatch:
    """Consecutive rows of one stream, viewed in the ring until appended."""

    stream: str
    file_variable: str
    path: Any
    data: np.ndarray = field(repr=False)
    times: tuple[Any, ...]


class StreamAppendError(RuntimeError):
    """Appends of some streams of one write task failed; the others landed."""

    def __init__(self, label: str, streams: tuple[str, ...], message: str) -> None:
        super().__init__(label, streams, message)
        self.label = label
        self.streams = streams
        self.message = message

    def __str__(self) -> str:
        return f"{self.label} append failed for {list(self.streams)}: {self.message}"


def raise_append_failures(
    label: str, failed: list[tuple[str, BaseException]], *, requested: int
) -> None:
    """Raise the failures of one write task of ``requested`` appends, if any."""

    if len(failed) == 1 and requested == 1:
        raise failed[0][1]
    if failed:
        raise StreamAppendError(
            label,
            tuple(variable for variable, _error in failed),
            "; ".join(
                f"{variable}: {failure_description(error)['message']}"
                for variable, error in failed
            ),
        ) from failed[0][1]


@dataclass(eq=False, slots=True)
class OutputStream:
    """One output component: its rank file, its ring slots and their fill."""

    key: str
    file_variable: str
    component: int | None
    worker: int | None
    slots: RingSlots
    path: Any = None
    # Slot receiving rows and the rows placed in it; a full slot is appended
    # once its last row landed, and the next row moves on to the next slot.
    slot: int = 0
    rows: int = 0
    # Per slot: rows already submitted by a durability flush, and the times
    # of the rows placed since.  A flushed slot keeps filling, so later
    # appends stay aligned with the file's time chunks.
    submitted: list[int] = field(default_factory=list)
    times: list[list[Any]] = field(default_factory=list)
    writes: list[PendingWrite | None] = field(default_factory=list)
    buffers: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True, slots=True)
class StagedStep:
    """One output step whose device-to-host copies may still be in flight.

    ``status`` is the model's device statuses behind the step
    (:class:`~hydroforge.execution.status.StatusTicket`), verified before its
    rows may reach a file; ``before`` is where each stream's rows stood
    before the step, so a failed step and the later ones can be withdrawn.
    """

    rows: tuple[tuple[OutputStream, int, int], ...]
    flags: tuple[tuple[torch.Tensor, str, str], ...]
    flag_row: int
    event: Any
    status: Any = None
    before: tuple[tuple[OutputStream, int, int], ...] = ()


class StreamingOutputPipeline(ABC):
    """Own the rank files of one output run, their ring, workers and lifetime.

    Each finalized row is copied once into its ring slot; a full slot is
    appended to its file by a worker (in process with ``num_workers=0``) and
    reused after that append, so the ring bounds all retained output memory.
    From a CUDA device the copy runs beside compute and is checked one step
    later; other devices copy synchronously.

    Every rank writes one store per run (and year) holding all its outputs;
    a format with other files overrides :meth:`_prepare_output_files`.
    """

    # Format name in messages.
    _label: str
    # Most rows one append writes.
    _max_batch = MAX_BATCH
    # Dtypes the format stores as they are.
    _native_bool = False
    _native_float16 = False
    # Whether the output workers are processes, which attach the ring by name.
    _worker_processes = False
    # Whether one file, appended by at most one worker, holds every output:
    # their rows go out together, and a failed append leaves all in doubt.
    _outputs_share_file = False

    def __init__(
        self,
        *,
        metadata: Mapping[str, Mapping[str, Any]],
        coordinates: Mapping[str, np.ndarray],
        static_vars: Mapping[str, Mapping[str, Any]],
        output_dir: Path,
        rank: int,
        world_size: int,
        ensemble_size: int,
        ensemble_member_ids: tuple[int, ...] | None,
        calendar: str,
        num_workers: int,
        output_split_by_year: bool,
        max_pending_steps: int,
        save_precision: torch.dtype | None,
        device: torch.device,
        event_sink: Any,
        run_id: str | None = None,
        on_failure: Callable[[BaseException], None] | None = None,
        utc_offset: str | None = None,
    ) -> None:
        if self._outputs_share_file and num_workers > 1:
            raise ValueError(
                f"{self._label} output keeps every variable of a rank in one file "
                f"and accepts at most one worker; got {num_workers}"
            )
        self.output_dir = output_dir
        self.utc_offset = utc_offset
        self.rank = rank
        self.world_size = world_size
        self.ensemble_size = ensemble_size
        self.ensemble_member_ids = ensemble_member_ids
        self.calendar = calendar
        self.num_workers = num_workers
        self.output_split_by_year = output_split_by_year
        self.max_pending_steps = max_pending_steps
        self.save_precision = save_precision
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device.type == "cuda" and device.index is None
            else device
        )
        self.event_sink = event_sink
        self.run_id = run_id
        self._on_failure = on_failure
        self.static_vars = static_vars
        self._coord_cache = coordinates
        self._closed = False
        self._current_year = None
        self._stream_years: dict[str, int] = {}
        self._active_append_variables: tuple[str, ...] | None = None
        # Open stores by year (``None`` without ``output_split_by_year``).
        self._stores: dict[int | None, Any] = {}
        self._write_executors: list[Executor] = []
        self._pending_writes: list[PendingWrite] = []
        self._background_failure: BaseException | None = None
        # Output streams whose buffered rows a failure invalidated; ``None``
        # once a failure invalidated the rows of every stream.
        self._poisoned: set[str] | None = set()
        self._ring: OutputRing | None = None
        self._asynchronous = False
        self._copy_stream: Any = None
        self._events: tuple[Any, ...] = ()
        self._flag_rows: tuple[torch.Tensor, ...] = ()
        self._flag_row = 0
        # Steps whose copies were enqueued, oldest first; a step stays here
        # until it landed, so an interrupted wait cannot lose its rows.
        self._staged: deque[StagedStep] = deque()
        # Exact storage layout and saved dtype of every output.
        self._layouts: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        self._last_times: dict[str, float] = {}
        step_bytes: dict[str, int] = {}
        for name, info in metadata.items():
            shape = tuple(info["actual_shape"])
            self._layouts[name] = (shape, info["dtype"])
            dtype = self._dtypes[name] = saved_dtype(
                info["dtype"], save_precision, native_float16=self._native_float16
            )
            step_bytes[name] = math.prod(shape) * dtype.itemsize
        plans = self._plan_batches(step_bytes)
        self._page_lock = page_lockable(step_bytes, plans)
        self._schemas = {
            name: self._compile_schema(name, info, plans[name][1])
            for name, info in metadata.items()
        }
        file_variables: dict[str, str] = {}
        for name, schema in self._schemas.items():
            for file_variable, _long_name, _suffix in output_components(
                name, schema.order
            ):
                other = file_variables.setdefault(file_variable, name)
                if other != name:
                    raise ValueError(
                        f"statistics outputs {other!r} and {name!r} would both "
                        f"write the rank files of {file_variable!r}"
                    )
        rows = {}
        routes = []
        for name, schema in self._schemas.items():
            dtype = np.dtype(torch_to_numpy_dtype(self._dtypes[name]))
            for component, (file_variable, key, _suffix) in enumerate(
                output_components(name, schema.order)
            ):
                rows[key] = (schema.file_actual_shape, dtype, *plans[name])
                routes.append(
                    (name, key, file_variable, component if schema.order > 1 else None)
                )
        placements, self._flags_offset = place_slots(rows)
        self._ring_bytes = self._flags_offset + 2 * len(metadata)
        self._streams: dict[str, list[OutputStream]] = {name: [] for name in metadata}
        for name, key, file_variable, component in routes:
            self._streams[name].append(
                OutputStream(
                    key=key,
                    file_variable=file_variable,
                    component=component,
                    worker=None,
                    slots=placements[key],
                    submitted=[0] * placements[key].depth,
                    times=[[] for _slot in range(placements[key].depth)],
                    writes=[None] * placements[key].depth,
                )
            )
        if num_workers:
            loads = [0] * num_workers
            # Keep every file on one worker, balancing the bytes per output
            # step rather than sending large interleaved streams to one worker.
            for stream in sorted(
                self._all_streams(), key=lambda item: item.slots.row_bytes, reverse=True
            ):
                stream.worker = min(range(num_workers), key=loads.__getitem__)
                loads[stream.worker] += max(1, stream.slots.row_bytes)

    def _plan_batches(
        self, step_bytes: Mapping[str, int]
    ) -> dict[str, tuple[int, int]]:
        """Return each output's ``(depth, batch)`` (:func:`plan_output_batches`)."""

        plan = partial(
            plan_output_batches,
            max_pending_steps=self.max_pending_steps,
            background_writes=bool(self.num_workers),
            max_batch=self._max_batch,
        )
        if not self._outputs_share_file:
            return plan(step_bytes)
        # Outputs of one file fill, and so append, their slots together.
        return dict.fromkeys(step_bytes, plan({"": sum(step_bytes.values())})[""])

    def _compile_schema(
        self, name: str, metadata: Mapping[str, Any], write_batch_size: int
    ) -> OutputSchema:
        return OutputSchema.compile(
            metadata,
            ensemble_size=self.ensemble_size,
            write_batch_size=write_batch_size,
            save_precision=self.save_precision,
            native_bool=self._native_bool,
            native_float16=self._native_float16,
        )

    # The format's part: files, appends and durability.

    @abstractmethod
    def _create_store(self, year: int | None) -> Any:
        """Create the store of ``year`` and return where its rows go."""

    @abstractmethod
    def _append(self, batches: tuple[Any, ...]) -> Any:
        """Append the rows of :meth:`_slot_rows` items in this process."""

    @abstractmethod
    def _sync(self) -> None:
        """Make every appended row durable; no append is running."""

    @abstractmethod
    def _close_stores(self, failures: list[BaseException]) -> None:
        """Close and sync every store; the workers have stopped."""

    def _finish_stores(self, stores: tuple[Any, ...]) -> None:
        """Release the stores of years every output has moved past."""

    def _slot_rows(self, stream: OutputStream, slot: int, start: int, stop: int) -> Any:
        """Describe the slot's rows ``start:stop`` for an append."""

        layout = stream.slots
        return RowBatch(
            stream.key,
            stream.file_variable,
            stream.path,
            self._ring.array(
                layout.slot_offset(slot) + start * layout.row_bytes,
                (stop - start, *layout.row_shape),
                layout.dtype,
            ),
            tuple(stream.times[slot]),
        )

    def _submit_append(self, worker: int, batches: tuple[Any, ...]) -> Future[Any]:
        """Queue :meth:`_append` on output worker ``worker``."""

        return self._write_executors[worker].submit(self._append, batches)

    def _create_worker(self, worker: int) -> Executor:
        return ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"hydroforge-output-{worker}"
        )

    def _release_worker(self, executor: Executor) -> None:
        """Release what a stopping worker holds."""

    def _header(self) -> RankFileHeader:
        """The header every file of this rank carries before its first row."""

        return RankFileHeader(
            rank=self.rank,
            world_size=self.world_size,
            run_id=self._resolve_run_id(),
            utc_offset=self.utc_offset,
        )

    def _emit_event(self, event: ModelEvent) -> None:
        """Keep observability failures outside the output transaction."""

        try:
            self.event_sink.emit(event)
        except Exception:
            logger.exception(
                "statistics event sink failed while emitting %s",
                event.name,
            )

    def _raise_if_background_failed(self) -> None:
        failure = self._background_failure
        if failure is not None:
            raise failure

    def _latch_failures(
        self,
        label: str,
        failures: list[BaseException],
    ) -> None:
        if not failures:
            return
        if len(failures) == 1:
            failure = failures[0]
        else:
            failure = ResourceCleanupError(label, failures)
        if self._background_failure is None:
            self._background_failure = failure
            if self._on_failure is not None:
                self._on_failure(failure)
        raise self._background_failure

    def _poison(self, keys: Iterable[str]) -> None:
        """Mark streams whose buffered rows may no longer reach their files."""

        if self._outputs_share_file:
            self._poisoned = None
        if self._poisoned is not None:
            self._poisoned.update(keys)

    def _resolve_run_id(self) -> str:
        """Return one identity shared by every file in this output run."""

        if self.run_id is None:
            if self.world_size != 1:
                raise RuntimeError(
                    "multi-rank statistics output run ID was not installed by the "
                    "rank-synchronous runtime materialization transaction"
                )
            self.run_id = str(uuid4())
        return self.run_id

    def set_run_id(self, run_id: str) -> None:
        """Adopt the output identity shared by every rank of one run."""

        self.run_id = run_id

    def _all_streams(self) -> tuple[OutputStream, ...]:
        return tuple(stream for streams in self._streams.values() for stream in streams)

    def _submit(self, slots: list[tuple[OutputStream, int, int]]) -> None:
        """Append each slot's unsubmitted rows up to ``stop``, one task per worker.

        ``slots`` holds ``(stream, slot, stop)``; the rows before the slot's
        ``submitted`` mark were already appended by a durability flush.
        """

        by_worker: dict[int | None, list[tuple[OutputStream, int, int]]] = {}
        for item in slots:
            by_worker.setdefault(item[0].worker, []).append(item)
        failures: list[BaseException] = []
        for worker, items in by_worker.items():
            batches = []
            counts = []
            for stream, slot, stop in items:
                start = stream.submitted[slot]
                batches.append(self._slot_rows(stream, slot, start, stop))
                counts.append((stream.key, stop - start))
                stream.times[slot] = []
                stream.submitted[slot] = stop
            if worker is None:
                # In process, one failed file does not hold back the others.
                tasks = (
                    [tuple(batches)]
                    if self._outputs_share_file
                    else [(batch,) for batch in batches]
                )
                for index, task in enumerate(tasks):
                    try:
                        self._append(task)
                    except Exception as error:
                        self._poison((counts[index][0],))
                        failures.append(error)
                    except BaseException:
                        self._poison(key for key, _count in counts[index:])
                        raise
                continue
            try:
                future = self._submit_append(worker, tuple(batches))
            except BaseException as error:
                self._poison(key for key, _count in counts)
                failures.append(error)
                continue
            pending = PendingWrite(step_counts=tuple(counts), future=future)
            self._pending_writes.append(pending)
            for stream, slot, _stop in items:
                stream.writes[slot] = pending
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise ResourceCleanupError(f"{self._label} write submission", failures)

    def _submit_full(self, rows: tuple[tuple[OutputStream, int, int], ...]) -> None:
        """Append every slot whose last row just landed."""

        full = [
            (stream, slot, stream.slots.batch)
            for stream, slot, row in rows
            if row == stream.slots.batch - 1
        ]
        if not full:
            return
        try:
            self._submit(full)
        except BaseException as error:
            self._latch_failures(f"{self._label} write submission", [error])

    def _partial_slots(self) -> list[tuple[OutputStream, int, int]]:
        """Return each partly filled slot holding rows not yet submitted."""

        return [
            (stream, stream.slot, stream.rows)
            for stream in self._all_streams()
            if stream.submitted[stream.slot] < stream.rows < stream.slots.batch
        ]

    def _next_row(
        self, stream: OutputStream, *, dt: datetime | cftime.datetime
    ) -> tuple[int, int]:
        """Return where the stream's next row goes, once that slot is free."""

        slot, row = stream.slot, stream.rows
        if row == stream.slots.batch:
            slot, row = (slot + 1) % stream.slots.depth, 0
            if slot == stream.slot:
                # A single slot is appended once its last row, which may
                # still be in flight, landed.
                self._land_staged()
        pending = stream.writes[slot]
        if row == 0 and pending is not None:
            # The ring bounds retained rows: reuse waits for the slot's last
            # append (a stream's appends complete in submission order).  An
            # interrupted wait keeps the append tracked for a later wait.
            if pending in self._pending_writes:
                try:
                    self._wait_for(pending, dt=dt)
                except Exception as error:
                    self._pending_writes.remove(pending)
                    stream.writes[slot] = None
                    self._latch_failures(f"{self._label} slot reuse", [error])
                self._pending_writes.remove(pending)
            stream.writes[slot] = None
        return slot, row

    @staticmethod
    def _place(
        rows: list[tuple[OutputStream, int, int]], dt: datetime | cftime.datetime
    ) -> None:
        for stream, slot, row in rows:
            stream.slot, stream.rows = slot, row + 1
            if row == 0:
                stream.times[slot] = []
                stream.submitted[slot] = 0
            stream.times[slot].append(dt)

    def _layout_of(self, name: str, storage: torch.Tensor) -> torch.dtype:
        if name not in self._layouts:
            raise ValueError(f"unknown statistics output {name!r}")
        if not isinstance(storage, torch.Tensor) or storage.layout != torch.strided:
            raise TypeError(f"statistics output {name!r} requires a strided tensor")
        if self._asynchronous and storage.device != self.device:
            raise ValueError(
                f"asynchronous statistics output {name!r} must be on {self.device}"
            )
        shape, dtype = self._layouts[name]
        if tuple(storage.shape) != shape or storage.dtype != dtype:
            raise TypeError(
                f"statistics output {name!r} changed layout: expected {shape} "
                f"{dtype}, got {tuple(storage.shape)} {storage.dtype}"
            )
        return self._dtypes[name]

    def _write_step(
        self,
        values: Mapping[str, torch.Tensor],
        dt: datetime | cftime.datetime,
        status: Any = None,
    ) -> None:
        """Copy one step into the ring, check it, and append full slots."""

        flags: list[tuple[torch.Tensor, str, str]] = []
        rows: list[tuple[OutputStream, int, int]] = []
        queued = False
        try:
            for name, storage in values.items():
                dtype = self._dtypes[name]
                # Values are logical: the statistics runtime decodes encoded
                # storage before it reaches this writer.
                if type(storage) is not torch.Tensor:
                    raise TypeError(
                        f"{self._label} output {name!r} requires an ordinary tensor "
                        f"of logical values, got {type(storage).__name__}"
                    )
                storage = storage.detach()
                flag = narrowing_flag(storage, dtype, name=name)
                if flag is not None:
                    flags.append(flag)
                for stream in self._streams[name]:
                    slot, row = self._next_row(stream, dt=dt)
                    source = (
                        storage
                        if stream.component is None
                        else storage[..., stream.component]
                    ).detach()
                    target = stream.buffers[slot][row]
                    try:
                        if source.device.type == "mps" and source.dtype != target.dtype:
                            # MPS has no float64 to widen a row into: convert on
                            # the host.
                            source = source.cpu()
                        wait = True
                        if source.device.type == "mps":
                            # Torch 2.16 returns stale rows from a queued copy
                            # unless both sides are laid out alike.
                            source = source.contiguous()
                            wait = source.stride() != target.stride()
                            queued |= not wait
                        target.copy_(source, non_blocking=not wait)
                    finally:
                        # A retained copy/narrowing failure must not keep a view
                        # alive after close drops the writer's ring buffers.
                        del target
                    rows.append((stream, slot, row))
        finally:
            # MPS rows are only queued above: one wait lands them all, also
            # before a failure can release the ring they write to.
            if queued:
                torch.mps.synchronize()
        # A rejected step leaves no row behind and the writer usable.
        failure = None if status is None else status.verify()
        if failure is not None:
            raise failure
        raise_narrowing_failures(flags)
        self._place(rows, dt)
        self._submit_full(tuple(rows))

    def _stage(
        self,
        values: Mapping[str, torch.Tensor],
        dt: datetime | cftime.datetime,
        status: Any = None,
    ) -> None:
        """Snapshot on the device, enqueue the copies into the ring, queue the step.

        Ring views stay temporaries here and in :meth:`_land`, so a raised
        failure never holds one and the ring can still be released.
        """

        flags: list[tuple[torch.Tensor, str, str]] = []
        rows: list[tuple[OutputStream, int, int]] = []
        snapshots: list[torch.Tensor] = []
        for name, storage in values.items():
            dtype = self._dtypes[name]
            flag = None
            for stream in self._streams[name]:
                rows.append((stream, *self._next_row(stream, dt=dt)))
                source = (
                    storage
                    if stream.component is None
                    else storage[..., stream.component]
                ).detach()
                # A deferred copy must not observe the next step's updates.
                snapshot = source.to(
                    dtype=dtype, memory_format=torch.contiguous_format, copy=True
                )
                snapshots.append(snapshot)
                entry = narrowing_flag(source, dtype, name=name)
                if entry is not None:
                    flag = entry if flag is None else (flag[0] | entry[0], *entry[1:])
            if flag is not None:
                flags.append(flag)
        if flags:
            snapshots.append(torch.stack([flag for flag, _name, _label in flags]))
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
            self._events = (torch.cuda.Event(), torch.cuda.Event())
        copy_stream = self._copy_stream
        # Copy beside compute: the side stream starts after the queued
        # producers and never delays later kernels.
        copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        flag_row = self._flag_row
        with torch.cuda.stream(copy_stream):
            for (stream, slot, row), snapshot in zip(
                rows, snapshots[: len(rows)], strict=True
            ):
                stream.buffers[slot][row].copy_(snapshot, non_blocking=True)
            if flags:
                # The stacked flags follow the rows' snapshots.
                self._flag_rows[flag_row][: len(flags)].copy_(
                    snapshots[-1], non_blocking=True
                )
            for snapshot in snapshots:
                snapshot.record_stream(copy_stream)
            event = self._events[flag_row]
            event.record(copy_stream)
        self._flag_row = 1 - flag_row
        before = {stream: (stream.slot, stream.rows) for stream, _slot, _row in rows}
        self._place(rows, dt)
        self._staged.append(
            StagedStep(
                tuple(rows),
                tuple(flags),
                flag_row,
                event,
                status,
                tuple((stream, *at) for stream, at in before.items()),
            )
        )

    def _land(self, staged: StagedStep) -> None:
        """Wait for a staged step and check its device statuses and flags."""

        staged.event.synchronize()
        failure = None if staged.status is None else staged.status.verify()
        if failure is not None:
            raise failure
        if staged.flags:
            # Host values, so a raised failure holds no view of the ring.
            raise_narrowing_failures(
                staged.flags,
                self._flag_rows[staged.flag_row][: len(staged.flags)].tolist(),
            )

    def _land_staged(self, *, keep: int = 0) -> None:
        """Land queued steps, oldest first, until ``keep`` remain in flight.

        An interrupted wait leaves its step queued for a later landing.
        """

        while len(self._staged) > keep:
            staged = self._staged[0]
            try:
                self._land(staged)
            except DeviceStatusError as error:
                # Kernels failed before this step: it and the later steps
                # never reach a file, the rows before them still do.
                self._withdraw_staged()
                self._latch_failures("statistics output staging", [error])
            except Exception as error:
                # The rejected step's rows already sit in every stream's slot.
                self._poisoned = None
                # The newest step's copies still land before the failure.
                with cleanup_on_exit(
                    "statistics output staging", (self._staged[-1].event.synchronize,)
                ):
                    self._latch_failures("statistics output staging", [error])
            self._staged.popleft()
            self._submit_full(staged.rows)

    def _withdraw_staged(self) -> None:
        """Drop every staged step, oldest included, and their rows: each
        stream returns to where it stood before the first dropped step
        that wrote to it (a later step may write streams the first did not).
        """

        staged = tuple(self._staged)
        self._staged.clear()
        # Their copies finish before the slots take other rows.
        with cleanup_on_exit(
            "statistics output staging", (staged[-1].event.synchronize,)
        ):
            pass
        earliest: dict[OutputStream, tuple[int, int]] = {}
        for step in staged:
            for stream, slot, rows in step.before:
                earliest.setdefault(stream, (slot, rows))
        # Pop every staged timestamp in reverse append order across slot boundaries.
        for step in reversed(staged):
            for stream, slot, _row in step.rows:
                if stream.times[slot]:
                    stream.times[slot].pop()
        for stream, (slot, rows) in earliest.items():
            del stream.times[slot][rows:]
            stream.slot, stream.rows = slot, rows

    def _flush_all_write_buffers(
        self, *, latch: bool = True, next_slot: bool = False
    ) -> None:
        """Append every partly filled slot (year transition, durability, close).

        A flushed slot keeps receiving rows, so later appends stay aligned
        with the file's time chunks; ``next_slot`` instead starts each
        stream's next row in a fresh slot, aligned for a new file.
        """
        self._raise_if_background_failed()
        self._land_staged()
        try:
            partial = self._partial_slots()
            if partial:
                self._submit(partial)
        except BaseException as error:
            if latch:
                self._latch_failures(f"{self._label} write buffers", [error])
            raise
        if next_slot:
            for stream in self._all_streams():
                if 0 < stream.rows < stream.slots.batch:
                    stream.rows = stream.slots.batch

    def _flush_surviving_buffers(self) -> None:
        """After a failure, append the buffered rows the failure left intact."""

        poisoned = self._poisoned
        if poisoned is None or self._ring is None:
            return
        slots: list[tuple[OutputStream, int, int]] = []
        while self._staged:
            staged = self._staged[0]
            # A step that failed its range check must not reach any file.
            try:
                self._land(staged)
            except DeviceStatusError:
                # Nor one after failed kernels, nor the steps after it.
                self._withdraw_staged()
                break
            self._staged.popleft()
            slots.extend(
                (stream, slot, stream.slots.batch)
                for stream, slot, row in staged.rows
                if row == stream.slots.batch - 1
            )
        slots.extend(self._partial_slots())
        slots = [item for item in slots if item[0].key not in poisoned]
        if slots:
            self._submit(slots)

    def _wait_for(
        self,
        pending: PendingWrite,
        *,
        dt: datetime | cftime.datetime | None,
    ) -> None:
        try:
            pending.future.result()
        except Exception as exc:
            # A partial task failure names the streams that did not land.
            outputs = (
                exc.streams
                if isinstance(exc, StreamAppendError)
                else tuple(key for key, _count in pending.step_counts)
            )
            self._poison(outputs)
            self._emit_event(
                ModelEvent(
                    level="error",
                    name="output.write_failed",
                    message="Failed to write time step",
                    fields={
                        "output": outputs[0] if len(outputs) == 1 else outputs,
                        "outputs": outputs,
                        "steps": {
                            key: count
                            for key, count in pending.step_counts
                            if key in outputs
                        },
                        "time": str(dt),
                        "error": failure_description(exc)["message"],
                    },
                )
            )
            raise

    def _collect_writes(
        self, dt: datetime | cftime.datetime | None, *, only_done: bool = False
    ) -> list[BaseException]:
        """Wait for the background writes, or observe the completed ones."""

        remaining: list[PendingWrite] = []
        failures: list[BaseException] = []
        pending, self._pending_writes = self._pending_writes, []
        for index, item in enumerate(pending):
            if only_done and not item.future.done():
                remaining.append(item)
                continue
            try:
                self._wait_for(item, dt=dt)
            except Exception as error:
                failures.append(error)
            except BaseException:
                # Interrupted: the unobserved appends stay tracked.
                self._pending_writes[:0] = [*remaining, *pending[index:]]
                raise
        self._pending_writes = remaining
        return failures

    def poll(self, dt: datetime | cftime.datetime | None) -> None:
        """Observe every completed background write without blocking."""

        self._raise_if_background_failed()
        self._latch_failures(
            f"completed {self._label} background writes",
            self._collect_writes(dt, only_done=True),
        )

    def flush(self, dt: datetime | cftime.datetime | None) -> None:
        """Make every accepted statistics row durable without closing workers."""

        self._raise_if_background_failed()
        failures: list[BaseException] = []
        try:
            self._flush_all_write_buffers(latch=False)
        except Exception as error:
            failures.append(error)
        failures.extend(self._collect_writes(dt))
        if not failures:
            try:
                self._sync()
            except Exception as error:
                self._poisoned = None
                failures.append(error)
        self._latch_failures(f"{self._label} output durability boundary", failures)

    def reset(self) -> None:
        """Land the in-flight step before the output timeline restarts."""

        self._land_staged()

    def _roll_streams(
        self, names: Iterable[str], dt: datetime | cftime.datetime
    ) -> list[str]:
        """Return the outputs of ``names`` that enter the year of ``dt`` from
        an earlier one, after their rows of that year were appended.
        """

        rolling = [
            name
            for name in names
            if name in self._stream_years and self._stream_years[name] != dt.year
        ]
        if not rolling:
            return rolling
        # Rows of the old year go to its files before the new ones,
        # and the new files start in fresh, chunk-aligned slots.
        self._raise_if_background_failed()
        self._land_staged()
        rolling_streams = {stream for name in rolling for stream in self._streams[name]}
        try:
            partial_slots = [
                item for item in self._partial_slots() if item[0] in rolling_streams
            ]
            if partial_slots:
                self._submit(partial_slots)
        except BaseException as error:
            self._latch_failures(f"{self._label} write buffers", [error])
            raise
        for stream in rolling_streams:
            if 0 < stream.rows < stream.slots.batch:
                stream.rows = stream.slots.batch
        return rolling

    def _prepare_output_files(self, dt: datetime | cftime.datetime) -> None:
        """Create the store that receives rows stamped ``dt``.

        A year's store is finished once every output has moved past it: times
        increase per output, not across outputs, so an output that has not
        reached the year yet may still have rows for an earlier one.
        """

        names = self._active_append_variables or ()
        year = dt.year if self.output_split_by_year else None
        if year is not None:
            self._roll_streams(names, dt)
        # A step without rows creates the run's first store only.
        if year not in self._stores and (names or not self._stores):
            self._raise_if_background_failed()
            self._stores[year] = self._create_store(year)
        for name in names:
            for stream in self._streams[name]:
                stream.path = self._stores[year]
        if year is None or not names:
            return
        self._stream_years.update(dict.fromkeys(names, year))
        self._current_year = year
        if len(self._stream_years) == len(self._streams):
            oldest = min(self._stream_years.values())
            finished = [past for past in self._stores if past < oldest]
            if finished:
                self._finish_stores(tuple(self._stores.pop(past) for past in finished))

    def append(
        self,
        dt: datetime | cftime.datetime,
        values: Mapping[str, torch.Tensor],
        status: Any = None,
    ) -> None:
        """Copy one finalized sample; the caller may then reuse its tensors.

        ``status`` (a :class:`~hydroforge.execution.status.StatusTicket`) is
        verified before the sample's rows may reach a file.
        """
        self._raise_if_background_failed()
        if self._ring is None:
            raise RuntimeError("statistics output writer was not started")
        for name, storage in values.items():
            self._layout_of(name, storage)
        numeric_time = None
        if values:
            numeric_time = float(date2num(dt, units=TIME_UNITS, calendar=self.calendar))
            if not math.isfinite(numeric_time):
                raise ValueError(
                    f"{self._label} write timestamps must be finite datetimes"
                )
            if any(
                numeric_time <= self._last_times.get(name, -math.inf) for name in values
            ):
                raise ValueError(
                    f"{self._label} write timestamps must be strictly increasing"
                )
        self._active_append_variables = tuple(values)
        try:
            self._prepare_output_files(dt)
        finally:
            self._active_append_variables = None
        if not self._asynchronous:
            self._write_step(values, dt, status)
            self._last_times.update(dict.fromkeys(values, numeric_time))
            return
        # At most one step is in flight (an interrupted landing may leave
        # two, landed here first), so the two flag rows never overlap.
        self._land_staged(keep=1)
        self._stage(values, dt, status)
        # The previous step is checked while this one's copies run.
        self._land_staged(keep=1)
        self._last_times.update(dict.fromkeys(values, numeric_time))

    def _bind_ring(self, ring: OutputRing) -> None:
        """Map each stream's slots and the two flag rows onto ``ring``."""

        for stream in self._all_streams():
            layout = stream.slots
            stream.buffers = tuple(
                torch.from_numpy(
                    ring.array(
                        layout.slot_offset(slot),
                        (layout.batch, *layout.row_shape),
                        layout.dtype,
                    )
                )
                for slot in range(layout.depth)
            )
        count = len(self._streams)
        self._flag_rows = tuple(
            torch.from_numpy(
                ring.array(self._flags_offset + row * count, (count,), np.dtype(bool))
            )
            for row in range(2)
        )

    def _release_ring(self) -> None:
        """Wait for copies into the ring, drop its views, and release it."""

        ring, self._ring = self._ring, None
        self._staged.clear()
        for stream in self._all_streams():
            stream.buffers = ()
        self._flag_rows = ()
        if ring is None:
            return
        actions = [] if self._copy_stream is None else [self._copy_stream.synchronize]
        actions.append(ring.close)
        with cleanup_on_exit("statistics output ring", actions):
            pass

    def _shutdown(self) -> None:
        """Flush, drain and stop the workers, fsync, then release the ring.

        After a failure the rows of streams it left intact are still
        appended and every appended file is still made durable.
        """

        failures: list[BaseException] = []
        failure = self._background_failure
        try:
            if failure is None:
                self._flush_all_write_buffers()
            else:
                # Failed kernels were reported where found (or by the
                # model's own check at close), not by its output.
                if not isinstance(failure, DeviceStatusError):
                    failures.append(failure)
                self._flush_surviving_buffers()
        except DeviceStatusError:
            # Found by the last landing: the rows before it are still kept.
            try:
                self._flush_surviving_buffers()
            except BaseException as error:
                failures.append(error)
        except BaseException as error:
            if error is not failure:
                failures.append(error)
        pending, self._pending_writes = self._pending_writes, []
        for item in pending:
            try:
                item.future.result()
            except BaseException as error:
                failures.append(error)
        executors, self._write_executors = self._write_executors, []
        for executor in executors:
            try:
                self._release_worker(executor)
            except BaseException as error:
                failures.append(error)
            try:
                executor.shutdown(wait=True)
            except BaseException as error:
                failures.append(error)
        self._close_stores(failures)
        try:
            self._release_ring()
        except BaseException as error:
            failures.append(error)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise ResourceCleanupError("statistics output workers", failures)

    def start(self) -> None:
        """Allocate the ring and start workers while initialization continues.

        A shared ring that ``/dev/shm`` cannot hold fails here; the error
        suggests ``workers=0``, which keeps a private ring in this process.
        """

        if self._ring is not None:
            raise RuntimeError("statistics output writer was already started")
        ring = OutputRing.create(
            self._ring_bytes,
            shared=self._worker_processes and self.num_workers > 0,
            device=self.device,
            page_lock=self._page_lock,
        )
        created = []
        ready = []
        try:
            self._ring = ring
            self._bind_ring(ring)
            for worker in range(self.num_workers):
                executor = self._create_worker(worker)
                created.append(executor)
                ready.append(PendingWrite((), executor.submit(os.getpid)))
        except BaseException as primary:
            failures: list[BaseException] = [primary]
            for executor in reversed(created):
                try:
                    executor.shutdown(wait=True)
                except BaseException as cleanup_error:
                    failures.append(cleanup_error)
            try:
                self._release_ring()
            except BaseException as cleanup_error:
                failures.append(cleanup_error)
            if len(failures) > 1:
                error = ResourceCleanupError(
                    "statistics output worker startup",
                    failures,
                )
                raise error from primary
            raise
        self._write_executors = created
        self._pending_writes.extend(ready)
        self._asynchronous = ring.registered and self.max_pending_steps > 1
        if ring.registration_error is not None:
            self._emit_event(
                ModelEvent(
                    level="warning",
                    name="output.ring_pageable",
                    message=(
                        "The output ring is not page-locked; device copies "
                        "into it block"
                    ),
                    fields={"error": ring.registration_error},
                )
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shutdown()
