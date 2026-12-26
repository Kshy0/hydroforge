# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Converters between HydroForge rank-output storages.

Each output of a rank store is read through its NetCDF-like view, which names
and decodes the arrays as the writers do; a converter copies every array,
attribute and committed row of it into the target storage.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from hydroforge.core.errors import cleanup_on_exit
from hydroforge.io.adios2.options import BP5_VARIABLES_ATTR
from hydroforge.io.adios2.read import BP5Store
from hydroforge.io.backends import require_optional_package
from hydroforge.io.encoding import COMPLETE_DATA_ATTR, LOGICAL_DTYPE_ATTR
from hydroforge.io.files import (
    Container,
    ContainerVariable,
    atomic_output_directory,
)
from hydroforge.io.netcdf.encoding import netcdf_dtype_encoding
from hydroforge.io.netcdf.options import (
    create_netcdf_variable,
    default_netcdf_options,
    plan_streaming_netcdf_chunks,
    prepare_netcdf_variable_options,
)
from hydroforge.io.netcdf.read import decoded_dtype
from hydroforge.io.netcdf.write import atomic_netcdf_dataset
from hydroforge.io.rank_output.schema import (
    COMMITTED_STEPS_ATTR,
    COORDINATE_ATTR,
    FORMAT_ATTR,
    POINT_DIM,
    RANK_ATTR,
    RUN_ID_ATTR,
    TIME_DIM,
    UTC_OFFSET_ATTR,
    VERSION_ATTR,
    WORLD_SIZE_ATTR,
    RankFileHeader,
    RankStorage,
    create_time_axis,
    parse_rank_file_name,
    rank_file_name,
    write_point_coordinate,
)
from hydroforge.io.rank_output.writer import install_files
from hydroforge.io.time_encoding import num2date
from hydroforge.io.zarr.options import (
    TIME_CHUNK,
    VECTOR_CHUNK,
    ZarrOptions,
    build_zarr_compressor,
    consolidate_zarr_store,
    open_zarr_store,
    plan_streaming_zarr_layout,
)
from hydroforge.io.zarr.read import open_zarr_container
from hydroforge.io.zarr.writer import zarr_header_attrs

_MAX_BLOCK_BYTES = 256 * 1024 * 1024
# Attributes each target writes itself: the rank header and the coordinate.
_HEADER_ATTRS = frozenset(
    {
        FORMAT_ATTR,
        VERSION_ATTR,
        RANK_ATTR,
        WORLD_SIZE_ATTR,
        RUN_ID_ATTR,
        COMMITTED_STEPS_ATTR,
        UTC_OFFSET_ATTR,
        COORDINATE_ATTR,
    }
)


@contextmanager
def _rank_outputs(path: Path, storage: RankStorage) -> Iterator[dict[str, Container]]:
    """Open every output of one rank store, by name."""

    if storage == "zarr":
        groups = open_zarr_container(path).groups
        closers = ()
        outputs = {name: groups[name] for name in sorted(groups)}
    else:
        store = BP5Store.open(path)
        closers = (store.close,)
        outputs = {name: store.view(name) for name in store.names(BP5_VARIABLES_ATTR)}
    with cleanup_on_exit("converter source", closers):
        if not outputs:
            raise ValueError(f"{path} holds no rank output")
        yield outputs


def _block_steps(steps: int, variable: ContainerVariable, *, multiple: int = 1) -> int:
    """Rows to copy at once: about ``steps``, whole ``multiple``s, bounded in memory."""

    row_bytes = math.prod(variable.shape[1:]) * decoded_dtype(variable).itemsize
    limit = max(1, _MAX_BLOCK_BYTES // max(1, row_bytes))
    if multiple > limit:
        multiple = 1
    return max(1, min(steps, limit) // multiple) * multiple


def _attributes(source: Container | ContainerVariable) -> dict[str, Any]:
    return {
        name: source.getncattr(name)
        for name in source.ncattrs()
        if name not in _HEADER_ATTRS
    }


def _netcdf_dtype(dtype: np.dtype) -> tuple[np.dtype, str | None]:
    # NetCDF has no 16-bit floats; float32 holds them exactly.
    return netcdf_dtype_encoding(np.float32 if dtype == np.float16 else dtype)


def _set_netcdf_attributes(
    target: Any, source: ContainerVariable, logical: str | None
) -> None:
    for name, value in _attributes(source).items():
        target.setncattr(name, value)
    target.setncattr(COMPLETE_DATA_ATTR, "true")
    if logical is not None:
        target.setncattr(LOGICAL_DTYPE_ATTR, logical)


def _write_netcdf_output(
    dataset: Any,
    output: Container,
    name: str,
    *,
    header: RankFileHeader,
    netcdf_options: Mapping[str, Any],
    chunk_steps: int,
    year: int | None,
) -> None:
    """Copy one output into a NetCDF file or rank-bundle group."""

    steps = header.committed_steps
    data = output.variables[name]
    header.write(dataset)
    for key, value in _attributes(output).items():
        dataset.setncattr(key, value)
    dataset.createDimension(TIME_DIM, None)
    for dim, size in zip(data.dimensions[1:], data.shape[1:], strict=True):
        dataset.createDimension(dim, size)
    coordinate = output.getncattr(COORDINATE_ATTR)
    write_point_coordinate(
        dataset,
        coordinate,
        output.variables[coordinate][...] if coordinate else None,
    )
    for other, variable in output.variables.items():
        if other in {name, TIME_DIM, coordinate}:
            continue
        for dim, size in zip(variable.dimensions, variable.shape, strict=True):
            if dim not in dataset.dimensions:
                dataset.createDimension(dim, size)
        storage, logical = _netcdf_dtype(decoded_dtype(variable))
        target = dataset.createVariable(other, storage, variable.dimensions)
        _set_netcdf_attributes(target, variable, logical)
        target[...] = variable[...].astype(storage, copy=False)

    time = output.variables[TIME_DIM]
    times = time[:steps]
    if year is not None:
        observed = {
            instant.year
            for instant in num2date(times, units=time.units, calendar=time.calendar)
        }
        if observed - {year}:
            raise ValueError(
                f"output {name!r} holds times of {sorted(observed)}, not only of {year}"
            )
    time_target = create_time_axis(dataset, calendar=time.calendar)
    time_target.setncattr("units", time.units)
    time_target[:] = times

    storage, logical = _netcdf_dtype(decoded_dtype(data))
    target = create_netcdf_variable(
        dataset,
        name,
        storage,
        data.dimensions,
        options=prepare_netcdf_variable_options(
            plan_streaming_netcdf_chunks(
                netcdf_options,
                dtype=storage,
                row_shape=data.shape[1:],
                write_batch_size=min(max(1, steps), _block_steps(chunk_steps, data)),
            ),
            dtype=storage,
            dimensions=data.dimensions,
            name=name,
            logical_dtype=logical,
        ),
    )
    _set_netcdf_attributes(target, data, logical)
    # Read whole source chunks: a BP5 step is one row, a Zarr chunk many.
    chunking = data.chunking()
    source_chunk = 1 if chunking == "contiguous" else int(chunking[0])
    block = _block_steps(max(chunk_steps, source_chunk), data, multiple=source_chunk)
    for start in range(0, steps, block):
        stop = min(start + block, steps)
        target[start:stop] = data[start:stop].astype(storage, copy=False)


def _to_netcdf(
    source: Path,
    storage: RankStorage,
    out_dir: Path,
    *,
    netcdf_options: Mapping[str, Any] | None,
    layout: Literal["per_variable", "rank_bundle"],
    year: int | None,
    chunk_steps: int,
) -> tuple[Path, ...]:
    if chunk_steps < 1:
        raise ValueError("chunk_steps must be positive")
    options = default_netcdf_options() if netcdf_options is None else netcdf_options
    if year is None:
        parsed = parse_rank_file_name(
            source.name, "", split_by_year=True, storage=storage
        )
        year = None if parsed is None else parsed[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    with _rank_outputs(source, storage) as outputs:
        headers = {
            name: RankFileHeader.read(output, path=source)
            for name, output in outputs.items()
        }

        def write(dataset: Any, name: str) -> None:
            _write_netcdf_output(
                dataset,
                outputs[name],
                name,
                header=headers[name],
                netcdf_options=options,
                chunk_steps=chunk_steps,
                year=year,
            )

        if layout == "rank_bundle":
            header = next(iter(headers.values()))
            path = out_dir / rank_file_name(
                "", header.rank, year, storage="netcdf_bundle"
            )
            with atomic_netcdf_dataset(path, format="NETCDF4") as dataset:
                replace(header, committed_steps=0).write(dataset)
                dataset.setncattr("hydroforge_netcdf_layout", "rank_bundle")
                for name in outputs:
                    write(dataset.createGroup(name), name)
            return (path,)

        staging = Path(tempfile.mkdtemp(prefix=".hydroforge-convert-", dir=out_dir))
        try:
            moves = []
            for name in outputs:
                file_name = rank_file_name(name, headers[name].rank, year)
                with atomic_netcdf_dataset(
                    staging / file_name, format="NETCDF4"
                ) as dataset:
                    write(dataset, name)
                moves.append((staging / file_name, out_dir / file_name))
            with install_files(moves, out_dir):
                pass
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return tuple(path for _staged, path in moves)


def bp5_to_netcdf(
    bp5_path: str | Path,
    out_dir: str | Path,
    *,
    netcdf_options: Mapping[str, Any] | None = None,
    layout: Literal["per_variable", "rank_bundle"] = "per_variable",
    year: int | None = None,
    chunk_steps: int = 64,
) -> tuple[Path, ...]:
    """Convert one ADIOS2 BP5 rank store into NetCDF rank files.

    ``year`` names the files of a one-year store; it defaults to the year in
    the store's name.  About ``chunk_steps`` rows are copied at a time.
    """

    return _to_netcdf(
        Path(bp5_path),
        "adios2",
        Path(out_dir),
        netcdf_options=netcdf_options,
        layout=layout,
        year=year,
        chunk_steps=chunk_steps,
    )


def zarr_to_netcdf(
    zarr_path: str | Path,
    out_dir: str | Path,
    *,
    netcdf_options: Mapping[str, Any] | None = None,
    layout: Literal["per_variable", "rank_bundle"] = "per_variable",
    year: int | None = None,
    chunk_steps: int = 64,
) -> tuple[Path, ...]:
    """Convert one Zarr v3 rank store into NetCDF rank files, as
    :func:`bp5_to_netcdf` does."""

    return _to_netcdf(
        Path(zarr_path),
        "zarr",
        Path(out_dir),
        netcdf_options=netcdf_options,
        layout=layout,
        year=year,
        chunk_steps=chunk_steps,
    )


def _write_zarr_output(
    group: Any,
    output: Container,
    name: str,
    *,
    steps: int,
    zarr_options: ZarrOptions,
    chunk_steps: int,
) -> None:
    """Copy one output into a rank-store group as the Zarr writer lays it out."""

    compressor = build_zarr_compressor(zarr_options)
    for other, variable in output.variables.items():
        if other == name:
            continue
        values = variable[...]
        chunk = TIME_CHUNK if other == TIME_DIM else VECTOR_CHUNK
        array = group.create_array(
            other,
            shape=values.shape,
            chunks=tuple(max(1, min(size, chunk)) for size in values.shape),
            dtype=values.dtype,
            dimension_names=variable.dimensions,
            compressors=compressor,
            attributes=_attributes(variable)
            | ({} if other == TIME_DIM else {COMPLETE_DATA_ATTR: "true"}),
        )
        if values.size:
            array[...] = values

    data = output.variables[name]
    dtype = decoded_dtype(data)
    # Explicit shards are filled whole, so none is read back.
    shard_steps = 1 if zarr_options.shards is None else zarr_options.shards[0]
    chunks, shards = plan_streaming_zarr_layout(
        zarr_options,
        dtype=dtype,
        row_shape=data.shape[1:],
        write_batch_size=min(
            max(1, steps), _block_steps(chunk_steps, data, multiple=shard_steps)
        ),
        point_axis=data.dimensions.index(POINT_DIM) - 1
        if POINT_DIM in data.dimensions
        else None,
    )
    target = group.create_array(
        name,
        shape=(steps, *data.shape[1:]),
        chunks=chunks,
        shards=shards,
        dtype=dtype,
        dimension_names=data.dimensions,
        compressors=compressor,
        attributes={**_attributes(data), COMPLETE_DATA_ATTR: "true"},
    )
    block = _block_steps(int((shards or chunks)[0]), data)
    for start in range(0, steps, block):
        stop = min(start + block, steps)
        rows = data[start:stop]
        if rows.size:
            target[start:stop] = rows


def bp5_to_zarr(
    bp5_path: str | Path,
    zarr_path: str | Path,
    *,
    zarr_options: ZarrOptions | None = None,
    chunk_steps: int = 64,
) -> Path:
    """Convert one ADIOS2 BP5 rank store into a Zarr v3 rank store.

    About ``chunk_steps`` rows are copied at a time.
    """

    if chunk_steps < 1:
        raise ValueError("chunk_steps must be positive")
    zarr = require_optional_package("zarr", extra="zarr", feature="bp5_to_zarr")
    options = ZarrOptions() if zarr_options is None else zarr_options
    source, target = Path(bp5_path), Path(zarr_path)
    with (
        _rank_outputs(source, "adios2") as outputs,
        atomic_output_directory(target) as staged,
    ):
        headers = {
            name: RankFileHeader.read(output, path=source)
            for name, output in outputs.items()
        }
        store = open_zarr_store(staged)
        root = zarr.create_group(
            store=store,
            zarr_format=3,
            attributes=zarr_header_attrs(next(iter(headers.values()))),
        )
        for name, output in outputs.items():
            steps = headers[name].committed_steps
            group = root.create_group(
                name,
                attributes={
                    **zarr_header_attrs(headers[name]),
                    COMMITTED_STEPS_ATTR: steps,
                    COORDINATE_ATTR: output.getncattr(COORDINATE_ATTR),
                    **_attributes(output),
                },
            )
            _write_zarr_output(
                group,
                output,
                name,
                steps=steps,
                zarr_options=options,
                chunk_steps=chunk_steps,
            )
        if options.consolidate_metadata:
            consolidate_zarr_store(store)
    return target


__all__ = ["bp5_to_netcdf", "bp5_to_zarr", "zarr_to_netcdf"]
