# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""NetCDF4 streaming rank-output writer (per-variable and rank-bundle layouts)."""

from __future__ import annotations

import atexit
import logging
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache, partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4
from weakref import WeakSet

import cftime
import netCDF4 as nc
import numpy as np

from hydroforge.core.errors import ResourceCleanupError, cleanup_on_exit
from hydroforge.core.events import ModelEvent
from hydroforge.core.naming import sanitize_symbol
from hydroforge.io.files import (
    fsync_directory,
    fsync_file,
    fsync_paths,
    output_staging_dir,
)
from hydroforge.io.netcdf.encoding import (
    BOOL_LOGICAL_DTYPE,
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    netcdf_dtype_encoding,
)
from hydroforge.io.netcdf.options import (
    _probe_blosc_zstd_filter,
    create_netcdf_variable,
    ensure_hdf5_plugins,
    start_blosc_zstd_probe,
)
from hydroforge.io.netcdf.write import atomic_netcdf_dataset
from hydroforge.io.rank_output.pipeline import (
    OutputStream,
    PendingWrite,
    StreamingOutputPipeline,
    raise_append_failures,
)
from hydroforge.io.rank_output.ring import attached_ring, detach_rings
from hydroforge.io.rank_output.schema import (
    COMMITTED_STEPS_ATTR,
    TIME_DIM,
    NetCDFSchema,
    RankFileHeader,
    create_time_axis,
    output_components,
    rank_file_name,
    write_point_coordinate,
)
from hydroforge.io.time_encoding import date2num

logger = logging.getLogger(__name__)

NetCDFLayout = Literal["per_variable", "rank_bundle"]


@dataclass(frozen=True, slots=True)
class NetCDFWriteRequest:
    """One batch of rows appended to one rank file."""

    variable: str
    data: np.ndarray
    output_path: Path
    times: tuple[Any, ...]
    chunk_cache: int | None = None
    defer_sync: bool = False
    # Group of the output in a rank bundle.
    group: str | None = None


@dataclass(frozen=True, slots=True)
class _SlotWrite:
    """The few bytes an output worker needs to append one ring slot."""

    variable: str
    output_path: Path
    offset: int
    count: int
    row_shape: tuple[int, ...]
    dtype: str
    times: tuple[Any, ...]
    chunk_cache: int | None = None
    defer_sync: bool = False
    # Group of the output in a rank bundle.
    group: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.count) is not int
            or self.count < 1
            or self.count != len(self.times)
        ):
            raise ValueError(
                "NetCDF write row count must be positive and match timestamps"
            )
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("NetCDF write ring offset must be nonnegative")

    def request(self, buffer: Any) -> NetCDFWriteRequest:
        data = np.ndarray(
            (self.count, *self.row_shape),
            dtype=np.dtype(self.dtype),
            buffer=buffer,
            offset=self.offset,
        )
        return NetCDFWriteRequest(
            self.variable,
            data,
            self.output_path,
            self.times,
            self.chunk_cache,
            self.defer_sync,
            self.group,
        )


@cache
def _is_wsl() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open("/proc/version", encoding="utf-8") as stream:
            version = stream.read().lower()
        return "microsoft" in version or "wsl" in version
    except OSError:
        return False


# Least number of append handles a process keeps open; a writer raises it to
# the number of files it routes to that process so appends never thrash.
_WORKER_FILE_CACHE_SIZE = 32


def _worker_file_identity(path: Path) -> tuple[int, int]:
    status = path.stat()
    return status.st_dev, status.st_ino


class _AppendHandles:
    """Bounded LRU of persistent append handles owned by one process.

    A handle is reopened when its path was externally replaced.  A path whose
    append failed is refused afterwards: appending later rows would close the
    gap silently instead of leaving the uncommitted batch detectable.
    """

    def __init__(self, capacity: int = _WORKER_FILE_CACHE_SIZE) -> None:
        self.capacity = max(1, capacity)
        self._handles: OrderedDict[Path, tuple[nc.Dataset, tuple[int, int]]] = (
            OrderedDict()
        )
        self._failed: set[Path] = set()

    def open(self, path: Path) -> nc.Dataset:
        """Return an append handle of ``path``, opening it when needed."""

        canonical = path.absolute()
        if canonical in self._failed:
            raise RuntimeError(
                f"an earlier append to NetCDF output {canonical} failed; "
                "later rows are refused"
            )
        identity = _worker_file_identity(canonical)
        entry = self._handles.pop(canonical, None)
        if entry is not None:
            dataset, cached_identity = entry
            if cached_identity == identity:
                self._handles[canonical] = entry
                return dataset
            dataset.close()
        ensure_hdf5_plugins()
        dataset = nc.Dataset(canonical, "a")
        self._handles[canonical] = (dataset, identity)
        while len(self._handles) > self.capacity:
            _old_path, (old_dataset, _old_identity) = self._handles.popitem(last=False)
            old_dataset.close()
        return dataset

    def evict(self, path: Path) -> None:
        entry = self._handles.pop(path.absolute(), None)
        if entry is not None:
            entry[0].close()

    def release(self, paths: Iterable[Path]) -> None:
        """Close the handles of files that receive no further rows."""

        with cleanup_on_exit(
            "NetCDF append handle release",
            tuple(partial(self.evict, path) for path in paths),
        ):
            pass

    def close(self) -> None:
        """Close every handle, attempting all of them."""

        entries = tuple(self._handles.values())
        self._handles.clear()
        with cleanup_on_exit(
            "NetCDF append handles", tuple(dataset.close for dataset, _ in entries)
        ):
            pass

    def append(
        self, requests: tuple[NetCDFWriteRequest, ...]
    ) -> tuple[tuple[str, int], ...]:
        """Append each request in order through the persistent handles."""

        results = []
        failed: list[tuple[str, BaseException]] = []
        commits = _group_commits(requests)
        for index, commit in enumerate(commits):
            path = commit[0].output_path.absolute()
            try:
                results.extend(_append_netcdf_requests(self.open(path), commit))
            except BaseException as error:
                # An ``Exception`` costs only its own file; anything else
                # leaves this batch and the rest of the task unappended.
                fatal = not isinstance(error, Exception)
                self._failed.update(
                    item.output_path.absolute()
                    for lost in (commits[index:] if fatal else (commit,))
                    for item in lost
                )
                try:
                    self.evict(path)
                except BaseException:
                    logger.exception(
                        "failed to evict NetCDF append handle after append failure: %s",
                        path,
                    )
                if fatal:
                    raise
                failed.extend((request.variable, error) for request in commit)
        raise_append_failures("NetCDF", failed, requested=len(requests))
        return tuple(results)


def _group_commits(
    requests: Iterable[NetCDFWriteRequest],
) -> list[list[NetCDFWriteRequest]]:
    """Split requests, in order, into those one commit covers.

    Neighbouring appends to different groups of one file sync once together.
    """

    commits: list[list[NetCDFWriteRequest]] = []
    for request in requests:
        if (
            commits
            and commits[-1][0].output_path == request.output_path
            and all(item.group != request.group for item in commits[-1])
        ):
            commits[-1].append(request)
        else:
            commits.append([request])
    return commits


# Append handles of an output worker process, sized by its initializer.
_WORKER_HANDLES = _AppendHandles()
# In-process append handles of live writers, closed before any fork so no
# HDF5 handle open for writing is duplicated into a child process.
_OWNER_HANDLES: WeakSet[_AppendHandles] = WeakSet()


def _close_owner_handles_before_fork() -> None:
    for handles in tuple(_OWNER_HANDLES):
        try:
            handles.close()
        except BaseException:
            logger.exception("failed to close NetCDF append handles before fork")


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_close_owner_handles_before_fork)


def _initialize_netcdf_worker(capacity: int = _WORKER_FILE_CACHE_SIZE) -> None:
    """Size the handle cache and install cleanup in one spawned output process."""

    global _WORKER_HANDLES
    _WORKER_HANDLES = _AppendHandles(capacity)
    atexit.register(_release_worker)


def _release_worker() -> None:
    """Close the cached files and ring mappings of one output worker."""

    with cleanup_on_exit("NetCDF output worker", (_WORKER_HANDLES.close, detach_rings)):
        pass


def _close_worker_netcdf_paths(paths: tuple[Path, ...]) -> None:
    """Release cached append handles of files that receive no further rows."""

    _WORKER_HANDLES.release(paths)


def _publish_staged_file(
    staged_path: Path,
    final_path: Path,
    *,
    unlink_source: bool,
    mode: int | None = None,
) -> None:
    """Atomically publish one staged NetCDF file into its final directory."""

    final_dir = final_path.parent
    final_dir.mkdir(parents=True, exist_ok=True)
    if unlink_source:
        try:
            if staged_path.stat().st_dev == final_dir.stat().st_dev:
                if mode is not None:
                    staged_path.chmod(mode)
                fsync_file(staged_path)
                os.replace(staged_path, final_path)
                return
        except OSError:
            pass
    tmp_path = final_dir / f".hydroforge-publish-{uuid4().hex}.tmp"
    try:
        # copyfile uses the kernel's copy_file_range/sendfile where it can.
        shutil.copyfile(staged_path, tmp_path)
        if mode is not None:
            tmp_path.chmod(mode)
        fsync_file(tmp_path)
        os.replace(tmp_path, final_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if unlink_source:
        staged_path.unlink(missing_ok=True)


@contextmanager
def install_files(moves: Iterable[tuple[Path, Path]], directory: Path):
    """Keep recoverable predecessors beside their targets until commit.

    A nested install (staging followed by final copies) can fail during
    either its renames or its directory sync. Undo both batches in that case.
    """

    backups: list[tuple[Path, Path | None]] = []
    try:
        for source, target in moves:
            backup = None
            if os.path.lexists(target):
                backup = directory / f".hydroforge-backup-{uuid4().hex}.tmp"
                os.replace(target, backup)
            backups.append((target, backup))
            os.replace(source, target)
        fsync_directory(directory)
        yield
    except BaseException as primary:
        failures = []
        for target, backup in reversed(backups):
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except BaseException as error:
                failures.append(error)
        if backups:
            try:
                fsync_directory(directory)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise ResourceCleanupError(
                f"NetCDF file creation rollback in {directory}",
                (primary, *failures),
            ) from primary
        raise
    for _, backup in backups:
        if backup is not None:
            try:
                backup.unlink()
            except OSError:
                logger.exception("failed to remove old NetCDF backup %s", backup)


def _install_copies(sources: Iterable[Path], directory: Path) -> None:
    """Prepare and sync all placeholders before replacing any output."""

    copies: list[tuple[Path, Path]] = []
    try:
        for source in sources:
            tmp_path = directory / f".hydroforge-publish-{uuid4().hex}.tmp"
            copies.append((tmp_path, directory / source.name))
            shutil.copyfile(source, tmp_path)
            tmp_path.chmod(stat.S_IMODE(source.stat().st_mode))
            fsync_file(tmp_path)
        with install_files(copies, directory):
            pass
    finally:
        for tmp_path, _target in copies:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("failed to remove NetCDF placeholder %s", tmp_path)


def _publish_staged_files(
    items: tuple[tuple[Path, Path, int | None], ...],
    *,
    unlink_source: bool,
    executor: ThreadPoolExecutor | None = None,
) -> None:
    """Atomically publish a batch of staged files and fsync each destination dir."""

    if not items:
        return
    published_dirs: set[Path] = set()
    failures: list[BaseException] = []
    if executor is not None and len(items) > 1:
        futs = [
            (
                final_path.parent,
                executor.submit(
                    _publish_staged_file,
                    staged_path,
                    final_path,
                    unlink_source=unlink_source,
                    mode=mode,
                ),
            )
            for staged_path, final_path, mode in items
        ]
        for parent, fut in futs:
            try:
                fut.result()
                published_dirs.add(parent)
            except BaseException as error:
                failures.append(error)
    else:
        for staged_path, final_path, mode in items:
            try:
                _publish_staged_file(
                    staged_path,
                    final_path,
                    unlink_source=unlink_source,
                    mode=mode,
                )
                published_dirs.add(final_path.parent)
            except BaseException as error:
                failures.append(error)
    for directory in sorted(published_dirs):
        try:
            fsync_directory(directory)
        except BaseException as error:
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ResourceCleanupError("NetCDF staged output publish", failures)


def _publish_after_close(
    close_future: Future[Any] | None,
    staged_path: Path,
    final_path: Path,
    mode: int | None,
) -> None:
    """Wait for the worker to close ``staged_path``, then atomically publish it.

    The caller syncs the destination directory once for the whole batch
    (:func:`_sync_published_directories`).
    """

    if close_future is not None:
        close_future.result()
    _publish_staged_file(
        staged_path,
        final_path,
        unlink_source=True,
        mode=mode,
    )


def _sync_published_directories(
    publishes: tuple[tuple[Future[Any], Path], ...],
) -> None:
    """Fsync each directory a batch of publishes renamed into, once.

    Waits for every publish; a failed one is reported by its own future, and
    only the directories that received a file are synced.
    """

    directories: set[Path] = set()
    for future, directory in publishes:
        try:
            future.result()
        except BaseException:
            continue
        directories.add(directory)
    for directory in sorted(directories):
        fsync_directory(directory)


def _find_data_variable(ncfile: nc.Dataset, var_name: str) -> str:
    """Locate the target data variable inside an open NetCDF dataset."""
    safe = sanitize_symbol(var_name)
    if var_name in ncfile.variables:
        return var_name
    if safe in ncfile.variables:
        return safe
    raise KeyError(
        f"Could not find variable for '{var_name}' (safe: '{safe}') in {ncfile.filepath()}"
    )


def _wsl_drop_cache(output_path: Path) -> None:
    """WSL optimisation: advise the kernel to drop page-cache for *output_path*."""
    if _is_wsl() and hasattr(os, "posix_fadvise"):
        try:
            with open(output_path, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _append_rows(ncfile: nc.Dataset, request: NetCDFWriteRequest) -> int:
    """Append one batch after the committed rows and return the new length."""

    time_var = ncfile.variables[TIME_DIM]
    target = _find_data_variable(ncfile, request.variable)
    variable = ncfile.variables[target]
    if (
        request.chunk_cache is not None
        and variable.get_var_chunk_cache()[0] != request.chunk_cache
    ):
        # createVariable's cache size lasts only until that Dataset closes.
        # Apply the same budget to the handle that actually appends the rows.
        variable.set_var_chunk_cache(size=request.chunk_cache)
    if time_var.dimensions != ("time",):
        raise ValueError(
            f"time variable in {request.output_path} must have dimensions ('time',)"
        )
    if not variable.dimensions or variable.dimensions[0] != "time":
        raise ValueError(
            f"NetCDF variable {target!r} in {request.output_path} must "
            "start with the time dimension"
        )
    logical_dtype = getattr(variable, LOGICAL_DTYPE_ATTR, None)
    expected_dtype = (
        np.dtype(np.bool_)
        if logical_dtype == BOOL_LOGICAL_DTYPE
        else np.dtype(variable.dtype)
    )
    if request.data.dtype != expected_dtype:
        raise TypeError(
            f"NetCDF write batch for {request.variable!r} has dtype "
            f"{request.data.dtype}, expected exact dtype {expected_dtype}"
        )
    expected_row_shape = tuple(variable.shape[1:])
    observed_row_shape = tuple(request.data.shape[1:])
    if observed_row_shape != expected_row_shape:
        raise ValueError(
            f"NetCDF write rows for {request.variable!r} have shape "
            f"{observed_row_shape}, expected {expected_row_shape}"
        )
    if len(request.data) != len(request.times) or not request.times:
        raise ValueError(
            "NetCDF write batch must contain matching non-empty data and times"
        )
    committed = ncfile.getncattr(COMMITTED_STEPS_ATTR)
    if isinstance(committed, (bool, np.bool_)) or not isinstance(
        committed,
        (int, np.integer),
    ):
        raise TypeError(
            f"{COMMITTED_STEPS_ATTR} must be an integer in {request.output_path}"
        )
    current_len = int(committed)
    physical_len = len(time_var)
    if current_len < 0:
        raise ValueError(
            f"invalid NetCDF append length in {request.output_path}: "
            f"committed={current_len}"
        )
    if physical_len != current_len:
        raise RuntimeError(
            f"NetCDF output {request.output_path} contains an "
            f"uncommitted append tail: committed={current_len}, "
            f"physical={physical_len}"
        )
    units = time_var.getncattr("units")
    calendar = time_var.getncattr("calendar")
    numeric_times = np.asarray(
        date2num(
            request.times,
            units=units,
            calendar=calendar,
        )
    )
    if not np.isfinite(numeric_times).all():
        raise ValueError("NetCDF write timestamps must be finite datetimes")
    if len(numeric_times) > 1 and np.any(np.diff(numeric_times) <= 0):
        raise ValueError("NetCDF write timestamps must be strictly increasing")
    if current_len:
        previous = time_var[current_len - 1]
        if np.ma.is_masked(previous) or not np.isfinite(previous):
            raise ValueError(
                f"last committed timestamp in {request.output_path} is invalid"
            )
        if numeric_times[0] <= previous:
            raise ValueError(
                "NetCDF write timestamps must be strictly increasing across batches"
            )
    committed_len = current_len + len(request.times)
    variable[current_len:committed_len, ...] = request.data
    time_var[current_len:committed_len] = numeric_times
    return committed_len


def _append_netcdf_requests(
    ncfile: nc.Dataset,
    requests: Iterable[NetCDFWriteRequest],
) -> list[tuple[str, int]]:
    """Append one batch per output through an already-open Dataset handle.

    Rows reach the file before the marker that commits them.
    """

    appended = []
    for request in requests:
        output = ncfile if request.group is None else ncfile[request.group]
        appended.append((output, request, _append_rows(output, request)))
    synced = [request for _, request, _ in appended if not request.defer_sync]
    if synced:
        ncfile.sync()
    for output, _request, committed_len in appended:
        output.setncattr(COMMITTED_STEPS_ATTR, committed_len)
    if synced:
        ncfile.sync()
        _wsl_drop_cache(synced[0].output_path)
    return [
        (request.variable, committed_len - 1)
        for _output, request, committed_len in appended
    ]


def _append_netcdf_request(
    ncfile: nc.Dataset,
    request: NetCDFWriteRequest,
) -> tuple[str, int]:
    """Append one batch through an already-open validated Dataset handle."""

    return _append_netcdf_requests(ncfile, (request,))[0]


def _write_ring_slots(
    ring: str, writes: tuple[_SlotWrite, ...]
) -> tuple[tuple[str, int], ...]:
    """Append slots of a shared ring through worker-local file handles."""

    buffer = attached_ring(ring)
    return _WORKER_HANDLES.append(tuple(write.request(buffer) for write in writes))


def _define_output(
    container: nc.Dataset,
    *,
    file_variable: str,
    long_name: str,
    description_suffix: str,
    schema: NetCDFSchema,
    header: RankFileHeader,
    coordinate_values: np.ndarray | None,
    calendar: str,
    static_variables: Mapping[str, Mapping[str, Any]],
    ensemble_member_ids: tuple[int, ...] | None,
) -> None:
    """Define one output, without rows, in its own file or group."""

    container.setncattr("title", f"Time series for rank {header.rank}: {long_name}")
    container.setncattr("original_variable_name", long_name)
    if schema.time_aggregation is not None:
        container.setncattr("time_aggregation", schema.time_aggregation)
    header.write(container)

    # The unlimited time axis is the first dimension of every file.
    container.createDimension(TIME_DIM, None)
    for dimension, extent in schema.dimensions:
        container.createDimension(dimension, extent)

    if schema.batched:
        member_ids = ensemble_member_ids
        if member_ids is None:
            member_ids = tuple(range(dict(schema.dimensions)["ensemble"]))
        ensemble_coordinate = container.createVariable("ensemble", "i8", ("ensemble",))
        ensemble_coordinate.setncattr(COMPLETE_DATA_ATTR, "true")
        ensemble_coordinate[:] = member_ids

    write_point_coordinate(container, schema.coordinate_name, coordinate_values)
    for dimension, indices in schema.axis_indices:
        axis_coordinate = container.createVariable(dimension, "i8", (dimension,))
        axis_coordinate.setncattr(COMPLETE_DATA_ATTR, "true")
        axis_coordinate.setncattr("long_name", f"global logical index of {dimension}")
        axis_coordinate[:] = indices
    for dimension, variable_name, values in schema.axis_coordinates:
        axis_coordinate = container.createVariable(variable_name, "i8", (dimension,))
        axis_coordinate.setncattr(COMPLETE_DATA_ATTR, "true")
        axis_coordinate.setncattr(
            "long_name", f"global logical index of each {dimension} cell"
        )
        axis_coordinate[:] = values

    # Write user-supplied static per-point variables. Coordinate scope
    # decides applicability; once applicable, dimension mismatch is a
    # schema error rather than a silent omission.
    for sv_name, sv_spec in static_variables.items():
        sv_dim = sv_spec["dim"]
        if sv_spec["coordinate"] != schema.output_coordinate:
            continue
        sv_values = sv_spec["values"]
        storage_dtype, logical_dtype = netcdf_dtype_encoding(sv_values.dtype)
        sv_var = container.createVariable(
            # A spec may name its file variable apart from its key.
            sv_spec.get("name", sv_name),
            storage_dtype,
            (sv_dim,),
        )
        if logical_dtype is not None:
            sv_var.setncattr(LOGICAL_DTYPE_ATTR, logical_dtype)
        sv_var[:] = sv_values
        for ak, av in sv_spec["attrs"].items():
            sv_var.setncattr(ak, av)
        sv_var.setncattr(COMPLETE_DATA_ATTR, "true")

    create_time_axis(container, calendar=calendar)

    nc_var = create_netcdf_variable(
        container,
        file_variable,
        schema.dtype,
        schema.data_dimensions,
        options=schema.create_options,
    )
    if schema.logical_dtype is not None:
        nc_var.setncattr(LOGICAL_DTYPE_ATTR, schema.logical_dtype)
    nc_var.setncattr(COMPLETE_DATA_ATTR, "true")
    nc_var.setncattr("description", schema.description + description_suffix)
    if schema.units is not None:
        nc_var.setncattr("units", schema.units)
    nc_var.setncattr("actual_shape", str(schema.file_actual_shape))
    nc_var.setncattr("tensor_shape", str(schema.tensor_shape))
    nc_var.setncattr("long_name", long_name)


def _create_output_files(
    directory: Path,
    variable: str,
    schema: NetCDFSchema,
    *,
    header: RankFileHeader,
    coordinate_values: np.ndarray | None,
    year: int | None,
    calendar: str,
    static_variables: Mapping[str, Mapping[str, Any]],
    ensemble_member_ids: tuple[int, ...] | None,
) -> tuple[Path, ...]:
    """Create one empty rank file per declared output component."""

    paths = []
    for file_variable, long_name, description_suffix in output_components(
        variable, schema.order
    ):
        output_path = directory / rank_file_name(file_variable, header.rank, year)
        paths.append(output_path)
        with atomic_netcdf_dataset(output_path, format="NETCDF4") as ncfile:
            _define_output(
                ncfile,
                file_variable=file_variable,
                long_name=long_name,
                description_suffix=description_suffix,
                schema=schema,
                header=header,
                coordinate_values=coordinate_values,
                calendar=calendar,
                static_variables=static_variables,
                ensemble_member_ids=ensemble_member_ids,
            )
    return tuple(paths)


def _create_bundle_file(
    output_path: Path,
    schemas: Mapping[str, NetCDFSchema],
    *,
    header: RankFileHeader,
    coordinates: Mapping[str, np.ndarray],
    calendar: str,
    static_variables: Mapping[str, Mapping[str, Any]],
    ensemble_member_ids: tuple[int, ...] | None,
) -> Path:
    """Create one bundled NetCDF4 file with one group per output component."""

    with atomic_netcdf_dataset(output_path, format="NETCDF4") as ncfile:
        header.write(ncfile)
        ncfile.setncattr("hydroforge_netcdf_layout", "rank_bundle")
        for variable, schema in schemas.items():
            coord_key = schema.output_coordinate
            coord_values = None if coord_key is None else coordinates[coord_key]
            for file_variable, long_name, description_suffix in output_components(
                variable, schema.order
            ):
                group = ncfile.createGroup(file_variable)
                _define_output(
                    group,
                    file_variable=file_variable,
                    long_name=long_name,
                    description_suffix=description_suffix,
                    schema=schema,
                    header=header,
                    coordinate_values=coord_values,
                    calendar=calendar,
                    static_variables=static_variables,
                    ensemble_member_ids=ensemble_member_ids,
                )
    return output_path


class RankOutputWriter(StreamingOutputPipeline):
    """The NetCDF rank files of one output run.

    ``netcdf_layout="per_variable"`` writes one file per output and rank (and
    year); ``"rank_bundle"`` one per rank (and year) with a group per output.
    With ``staging_dir`` files are appended there and published into
    ``output_dir`` at a year rollover and at :meth:`close`.
    """

    _label = "NetCDF"
    _worker_processes = True

    def __init__(
        self,
        *,
        variable_options: Mapping[str, Mapping[str, Any]],
        staging_dir: Path | Literal["auto"] | None = None,
        netcdf_layout: NetCDFLayout = "per_variable",
        **run: Any,
    ) -> None:
        self._variable_options = variable_options
        self._outputs_share_file = netcdf_layout == "rank_bundle"
        super().__init__(**run)
        if staging_dir == "auto":
            staging_dir = output_staging_dir(self.output_dir)
        # OutputConfig.staging_dir: append locally, publish at rollover/close.
        staging_base = None if staging_dir is None else Path(staging_dir).expanduser()
        if (
            staging_base is not None
            and os.path.lexists(staging_base)
            and not staging_base.is_dir()
        ):
            raise NotADirectoryError(
                f"output staging_dir is not a directory: {staging_base}"
            )
        if (
            staging_base is not None
            and not self.output_split_by_year
            and self.rank == 0
        ):
            # Nothing publishes before close(): the staging directory holds
            # the whole run, and output_dir only empty files until then.
            logger.warning(
                "output staging_dir %s without split_by_year: every row stays "
                "in the staging directory until close()",
                staging_base,
            )
        self._staging_base: Path | None = staging_base
        self._staging_dir: Path | None = None
        self._staged_targets: dict[Path, tuple[Path, int | None]] = {}
        self._publish_executor: ThreadPoolExecutor | None = None
        self._pending_publishes: list[Future[Any]] = []
        self._files_created = False
        self._unsynced_paths: set[Path] = set()
        self._chunk_caches = {
            stream.key: self._schemas[name].create_options.get("chunk_cache")
            for name, streams in self._streams.items()
            for stream in streams
        }
        # Every file a process appends keeps its handle open.
        self._worker_files = [
            max(
                _WORKER_FILE_CACHE_SIZE,
                1 + sum(stream.worker == worker for stream in self._all_streams()),
            )
            for worker in range(self.num_workers)
        ]
        self._local_handles = _AppendHandles(
            max(_WORKER_FILE_CACHE_SIZE, 1 + len(self._all_streams()))
        )
        _OWNER_HANDLES.add(self._local_handles)
        try:
            start_blosc_zstd_probe(
                schema.create_options for schema in self._schemas.values()
            )
        except (OSError, subprocess.SubprocessError):
            logger.warning("could not start the Blosc capability probe early")

    def _compile_schema(
        self, name: str, metadata: Mapping[str, Any], write_batch_size: int
    ) -> NetCDFSchema:
        return NetCDFSchema.compile(
            metadata,
            variable=name,
            ensemble_size=self.ensemble_size,
            netcdf_options=self._variable_options[name],
            write_batch_size=write_batch_size,
            save_precision=self.save_precision,
        )

    def sync_appended_files(self) -> None:
        """Fsync every file appended since the last durability boundary.

        Staged files are not synced: they live in the local staging
        directory, and they become durable when they are published at a year
        rollover or at ``close()``. Copying them out at every boundary would
        cost a whole file per checkpoint.
        """

        fsync_paths(sorted(self._unsynced_paths))
        self._unsynced_paths.clear()

    def _ensure_staging_dir(self) -> Path:
        assert self._staging_base is not None
        if self._staging_dir is None:
            self._staging_base.mkdir(parents=True, exist_ok=True)
            self._staging_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".hydroforge-stage-r{self.rank}-",
                    dir=self._staging_base,
                )
            )
        return self._staging_dir

    def _ensure_publish_executor(self) -> ThreadPoolExecutor:
        if self._publish_executor is None:
            max_workers = min(4, max(2, len(self._all_streams())))
            self._publish_executor = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="hf-stage-pub",
            )
        return self._publish_executor

    def _publish_rolling_staged(
        self,
        files: Mapping[Path, int | None],
        close_futures: Mapping[int, Future[Any]],
    ) -> None:
        """Publish closed rolled-year staged files asynchronously off worker threads."""

        if self._staging_dir is None:
            return
        items: list[tuple[Future[Any] | None, Path, Path, int | None]] = []
        for path, worker in files.items():
            target = self._staged_targets.pop(path, None)
            if target is None:
                continue
            close_fut = None if worker is None else close_futures.get(worker)
            items.append((close_fut, path, target[0], target[1]))
        if not items:
            return
        executor = self._ensure_publish_executor()
        failures: list[BaseException] = []
        publishes: list[tuple[Future[Any], Path]] = []
        for close_fut, staged_path, final_path, mode in items:
            try:
                fut = executor.submit(
                    _publish_after_close, close_fut, staged_path, final_path, mode
                )
            except BaseException as error:
                failures.append(error)
                continue
            self._pending_publishes.append(fut)
            publishes.append((fut, final_path.parent))
        if publishes:
            # Submitted after the publishes it waits for: the pool starts
            # tasks in order, so it never waits on one it is blocking.
            try:
                self._pending_publishes.append(
                    executor.submit(_sync_published_directories, tuple(publishes))
                )
            except BaseException as error:
                failures.append(error)
        self._latch_failures("NetCDF rolling staged publish", failures)

    def _drain_publishes(self, *, only_done: bool = False) -> list[BaseException]:
        """Collect completed (or all) background staged-file publish futures."""

        if not self._pending_publishes:
            return []
        failures: list[BaseException] = []
        remaining: list[Future[Any]] = []
        pending, self._pending_publishes = self._pending_publishes, []
        for index, fut in enumerate(pending):
            if only_done and not fut.done():
                remaining.append(fut)
                continue
            try:
                fut.result()
            except Exception as error:
                failures.append(error)
            except BaseException:
                self._pending_publishes[:0] = [*remaining, *pending[index:]]
                raise
        self._pending_publishes = remaining
        return failures

    def _finalize_staging(self) -> None:
        """Publish all remaining staged files in parallel and remove staging dir."""

        if self._staging_dir is None:
            if self._publish_executor is not None:
                self._publish_executor.shutdown(wait=True)
                self._publish_executor = None
            return
        # A staged file that vanished (a cleaned /tmp, a lost node) fails its
        # publish with the path; the others are still published.
        remaining = tuple(
            (staged_path, final_path, mode)
            for staged_path, (final_path, mode) in sorted(self._staged_targets.items())
        )
        published_ok = False
        try:
            if remaining:
                executor = (
                    self._ensure_publish_executor() if len(remaining) > 1 else None
                )
                _publish_staged_files(
                    remaining,
                    unlink_source=True,
                    executor=executor,
                )
            for staged_path, _final_path, _mode in remaining:
                self._staged_targets.pop(staged_path, None)
            self._staged_targets.clear()
            published_ok = True
        finally:
            if self._publish_executor is not None:
                pub_exec, self._publish_executor = self._publish_executor, None
                pub_exec.shutdown(wait=True)
            if published_ok and not any(self._staging_dir.iterdir()):
                staging_dir, self._staging_dir = self._staging_dir, None
                try:
                    shutil.rmtree(staging_dir)
                except FileNotFoundError:
                    pass
                except Exception:
                    logger.exception(
                        "failed to remove NetCDF output staging directory %s",
                        staging_dir,
                    )
            elif self._staging_dir is not None:
                logger.warning(
                    "preserving NetCDF output staging directory with unfinalized files: %s",
                    self._staging_dir,
                )

    def _file_name(self, file_variable: str, year: int | None) -> str:
        return rank_file_name(
            file_variable,
            self.rank,
            year,
            storage="netcdf_bundle" if self._outputs_share_file else "netcdf",
        )

    def _create_netcdf_files(
        self,
        year: int | None = None,
        variables: Iterable[str] | None = None,
    ) -> None:
        """Create empty NetCDF files with proper structure for streaming.

        Creation writes headers only (~5 ms per output), so it runs inline; a
        spawned pool cost ~1.6 s of interpreter start-up on the first step.
        """
        if not self.output_split_by_year and self._files_created:
            return
        selected = tuple(self._schemas) if variables is None else tuple(variables)
        if not selected:
            return

        self._raise_if_background_failed()
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_start",
                message="Creating NetCDF file structure",
                fields={"year": year},
            )
        )

        # Plan and validate the complete transaction before mutating any final
        # path.  Every file is first created in a sibling staging directory.
        header = self._header()
        planned_by_variable: dict[str, tuple[Path, ...]] = {}
        batch_events: list[ModelEvent] = []
        for out_name in selected:
            schema = self._schemas[out_name]
            planned_by_variable[out_name] = tuple(
                self.output_dir / self._file_name(file_variable, year)
                for file_variable, _name, _suffix in output_components(
                    out_name, schema.order
                )
            )
            batch_events.append(
                ModelEvent(
                    level="info",
                    name="output.batch_configured",
                    message="Configured NetCDF write batch",
                    fields={
                        "output": out_name,
                        "steps": schema.write_batch_size,
                        "elements_per_step": max(
                            1, math.prod(schema.file_actual_shape)
                        ),
                        "storage_bytes_per_element": np.dtype(schema.dtype).itemsize,
                    },
                )
            )

        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        use_staging = self._staging_base is not None
        preserved_modes: dict[Path, int] = {}
        for expected in planned_by_variable.values():
            for final_path in expected:
                if (
                    os.path.lexists(final_path)
                    and final_path.is_dir()
                    and not final_path.is_symlink()
                ):
                    raise IsADirectoryError(
                        f"NetCDF output path is a directory: {final_path}"
                    )
                if os.path.lexists(final_path) and not final_path.is_symlink():
                    preserved_modes[final_path] = (
                        stat.S_IMODE(final_path.stat().st_mode) | stat.S_IWUSR
                    )
        active_dir = self._ensure_staging_dir() if use_staging else output_dir
        install_by_variable: dict[str, tuple[Path, ...]] = (
            {
                out_name: tuple(active_dir / final_path.name for final_path in expected)
                for out_name, expected in planned_by_variable.items()
            }
            if use_staging
            else planned_by_variable
        )
        stage_root = Path(
            tempfile.mkdtemp(
                prefix=".hydroforge-output-",
                dir=active_dir,
            )
        )
        stage_output = stage_root / "new"
        moves: list[tuple[Path, Path]] = []
        try:
            stage_output.mkdir()
            if self._outputs_share_file:
                target = active_dir / self._file_name("", year)
                _create_bundle_file(
                    stage_output / target.name,
                    self._schemas,
                    header=header,
                    coordinates=self._coord_cache,
                    calendar=self.calendar,
                    static_variables=self.static_vars,
                    ensemble_member_ids=self.ensemble_member_ids,
                )
                moves.append((stage_output / target.name, target))
            for out_name in () if self._outputs_share_file else selected:
                schema = self._schemas[out_name]
                expected = install_by_variable[out_name]
                coordinate = schema.output_coordinate
                _create_output_files(
                    stage_output,
                    out_name,
                    schema,
                    header=header,
                    coordinate_values=(
                        None if coordinate is None else self._coord_cache[coordinate]
                    ),
                    year=year,
                    calendar=self.calendar,
                    static_variables=self.static_vars,
                    ensemble_member_ids=self.ensemble_member_ids,
                )
                expected_staged = [
                    stage_output / target_path.name for target_path in expected
                ]
                if any(not path.is_file() for path in expected_staged):
                    raise RuntimeError(
                        f"NetCDF creation for {out_name!r} did not "
                        "materialize every staged file"
                    )
                moves.extend(zip(expected_staged, expected, strict=True))
            for source, target in moves:
                final_target = output_dir / target.name if use_staging else target
                mode = preserved_modes.get(final_target)
                if mode is not None:
                    # Keep the old permissions, but the run appends to the
                    # new file: a read-only predecessor must not lock it.
                    source.chmod(mode)

            with install_files(moves, active_dir):
                if use_staging:
                    # An earlier run's rows must not look like this run's
                    # before rollover or close publishes the actual results.
                    _install_copies((target for _, target in moves), output_dir)
        finally:
            try:
                shutil.rmtree(stage_root)
            except FileNotFoundError:
                pass
            except Exception:
                logger.exception(
                    "failed to remove NetCDF transaction staging directory %s",
                    stage_root,
                )

        # The data transaction is now complete.  Publish owner state in one
        # non-I/O section, then report telemetry on a best-effort basis.
        for out_name in selected:
            streams = self._streams[out_name]
            for stream, active_path, final_path in zip(
                streams,
                install_by_variable[out_name],
                planned_by_variable[out_name],
                strict=True,
            ):
                if not self._outputs_share_file:
                    stream.path = active_path
                if use_staging:
                    self._staged_targets[active_path] = (
                        final_path,
                        preserved_modes.get(final_path),
                    )
        self._files_created = True

        for event in batch_events:
            self._emit_event(event)
        for _source, target_path in moves:
            final_path = output_dir / target_path.name if use_staging else target_path
            fields = {"path": str(final_path)}
            if use_staging:
                fields["staging_path"] = str(target_path)
            self._emit_event(
                ModelEvent(
                    level="info",
                    name="output.file_created",
                    message="Created NetCDF file",
                    fields=fields,
                )
            )
        self._emit_event(
            ModelEvent(
                level="info",
                name="output.create_complete",
                message="Created NetCDF files for streaming",
                fields={"files": len(moves)},
            )
        )

    def _create_store(self, year: int | None) -> Path:
        """Create the bundle of ``year`` and return the file its rows go to."""

        self._create_netcdf_files(year)
        return Path(self._staging_dir or self.output_dir) / self._file_name("", year)

    def _release_worker_files(self, paths: tuple[Path, ...]) -> dict[int, Future[Any]]:
        """Close completed files in every worker after their queued appends."""

        failures: list[BaseException] = []
        close_futures: dict[int, Future[Any]] = {}
        try:
            self._local_handles.release(paths)
        except BaseException as error:
            failures.append(error)
        for worker, executor in enumerate(self._write_executors):
            try:
                future = executor.submit(_close_worker_netcdf_paths, paths)
            except BaseException as error:
                failures.append(error)
                continue
            close_futures[worker] = future
            self._pending_writes.append(PendingWrite((), future))
        self._latch_failures("NetCDF worker file release", failures)
        return close_futures

    def _finish_files(self, files: Mapping[Path, int | None]) -> None:
        """Close and publish files, each with the worker that appended to it."""

        close_futures = self._release_worker_files(tuple(files))
        self._publish_rolling_staged(files, close_futures)

    def _finish_stores(self, stores: tuple[Path, ...]) -> None:
        self._finish_files(dict.fromkeys(stores, 0 if self.num_workers else None))

    def _prepare_output_files(self, dt: datetime | cftime.datetime) -> None:
        """Create the files that receive rows stamped ``dt``."""

        if self._outputs_share_file:
            super()._prepare_output_files(dt)
        elif self.output_split_by_year:
            # A step without rows finishes no year: it only creates the files
            # of outputs that have none yet.
            names = self._active_append_variables or ()
            first_time = [
                name
                for name in names or self._schemas
                if name not in self._stream_years
            ]
            rolling = self._roll_streams(names, dt)
            if rolling:
                self._finish_files(
                    {
                        stream.path: stream.worker
                        for name in rolling
                        for stream in self._streams[name]
                    }
                )
            to_create = (*first_time, *rolling)
            if to_create:
                self._create_netcdf_files(year=dt.year, variables=to_create)
                for name in to_create:
                    self._stream_years[name] = dt.year
                self._current_year = dt.year
        elif not self._files_created:
            self._create_netcdf_files()

    def _slot_rows(
        self, stream: OutputStream, slot: int, start: int, stop: int
    ) -> _SlotWrite:
        layout = stream.slots
        staged = stream.path in self._staged_targets
        if not staged:
            # A staged file syncs once, when it is published.
            self._unsynced_paths.add(stream.path)
        return _SlotWrite(
            stream.key,
            stream.path,
            layout.slot_offset(slot) + start * layout.row_bytes,
            stop - start,
            layout.row_shape,
            layout.dtype.str,
            tuple(stream.times[slot]),
            self._chunk_caches[stream.key],
            staged,
            stream.file_variable if self._outputs_share_file else None,
        )

    def _append(self, batches: tuple[_SlotWrite, ...]) -> None:
        self._local_handles.append(
            tuple(write.request(self._ring.buffer) for write in batches)
        )

    def _submit_append(
        self, worker: int, batches: tuple[_SlotWrite, ...]
    ) -> Future[Any]:
        return self._write_executors[worker].submit(
            _write_ring_slots, self._ring.name, batches
        )

    def _create_worker(self, worker: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn"),
            initializer=_initialize_netcdf_worker,
            initargs=(self._worker_files[worker],),
        )

    def _release_worker(self, executor: ProcessPoolExecutor) -> None:
        executor.submit(_release_worker).result()

    def _collect_writes(
        self, dt: datetime | cftime.datetime | None, *, only_done: bool = False
    ) -> list[BaseException]:
        return [
            *super()._collect_writes(dt, only_done=only_done),
            *self._drain_publishes(only_done=only_done),
        ]

    def _sync(self) -> None:
        # Workers have synced HDF5 buffers and committed-step markers to
        # the OS; fsync makes those committed rows survive a crash. Staged
        # files stay open and local until a rollover or close publishes them.
        self.sync_appended_files()

    def _close_stores(self, failures: list[BaseException]) -> None:
        try:
            self._local_handles.close()
        except BaseException as error:
            failures.append(error)
        failures.extend(self._drain_publishes(only_done=False))
        # Every process has closed its handles; publish staged files and make
        # every appended file durable.
        try:
            self._finalize_staging()
        except BaseException as error:
            failures.append(error)
        try:
            self.sync_appended_files()
        except BaseException as error:
            failures.append(error)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with cleanup_on_exit(
            "statistics output",
            (lambda: _probe_blosc_zstd_filter(start_if_needed=False),),
        ):
            self._shutdown()
