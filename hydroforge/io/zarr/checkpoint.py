# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Zarr v3 construction-input stores (checkpoints).

The store mirrors :mod:`hydroforge.io.construction_input`: one array per
variable with the same dimension names, the options fingerprint as root
attributes, and every array marked complete.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydroforge.contracts.options import OptionsConfig
from hydroforge.io.backends import require_optional_package
from hydroforge.io.construction_input import (
    check_merge_paths,
    construction_arrays,
    construction_layout,
    fingerprint_attributes,
    plan_construction_merge,
    transient_coordinate,
)
from hydroforge.io.encoding import COMPLETE_DATA_ATTR
from hydroforge.io.files import fsync_tree, remove_path
from hydroforge.io.zarr.options import (
    DIMENSIONS_ATTR,
    ZARR_BACKEND_ATTR,
    ZARR_BACKEND_VALUE,
    ZarrOptions,
    build_zarr_compressor,
    consolidate_zarr_store,
    open_zarr_store,
    plan_fixed_zarr_layout,
)
from hydroforge.io.zarr.read import open_zarr_container


def _write_store(
    path: Path,
    value_of: Callable[[str], np.ndarray],
    *,
    dims: Mapping[str, tuple[str, ...]],
    dim_sizes: Mapping[str, int],
    zarr_options: ZarrOptions,
    fingerprint: Mapping[str, Any],
) -> None:
    """Write the variables of ``dims`` in order, holding one value at a time."""

    zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 checkpoint")
    compressor = build_zarr_compressor(zarr_options)
    path.parent.mkdir(parents=True, exist_ok=True)
    remove_path(path)
    store = open_zarr_store(path)
    root = zarr.create_group(
        store=store,
        zarr_format=3,
        attributes={
            ZARR_BACKEND_ATTR: ZARR_BACKEND_VALUE,
            DIMENSIONS_ATTR: dict(dim_sizes),
            **fingerprint,
        },
    )
    for name, dimensions in dims.items():
        value = value_of(name)
        chunks, shards = plan_fixed_zarr_layout(
            zarr_options, dtype=value.dtype, shape=value.shape
        )
        array = root.create_array(
            name,
            shape=value.shape,
            dtype=value.dtype,
            chunks=chunks,
            shards=shards,
            compressors=compressor if value.ndim else None,
            dimension_names=dimensions,
            attributes={COMPLETE_DATA_ATTR: "true"},
        )
        if value.size:
            array[...] = value
    if zarr_options.consolidate_metadata:
        consolidate_zarr_store(store)
    fsync_tree(path)


def write_zarr_construction_input(
    path: Path,
    values: Mapping[str, Any],
    *,
    partitions: Mapping[str, str],
    zarr_options: ZarrOptions = ZarrOptions(),
    options: OptionsConfig | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """Write host arrays and scalars as one Zarr v3 construction-input store.

    The other arguments follow
    :func:`~hydroforge.io.construction_input.write_construction_input`.
    """

    arrays = construction_arrays(values)
    dims, dim_sizes = construction_layout(
        {name: (value.dtype, value.shape) for name, value in arrays.items()},
        partitions,
        axes,
    )
    _write_store(
        path,
        arrays.__getitem__,
        dims=dims,
        dim_sizes=dim_sizes,
        zarr_options=zarr_options,
        fingerprint=fingerprint_attributes(options, opened_modules),
    )


def merge_zarr_construction_parts(
    path: Path,
    parts: Sequence[Path],
    *,
    partitions: Mapping[str, str],
    zarr_options: ZarrOptions = ZarrOptions(),
    options: OptionsConfig | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """:func:`~hydroforge.io.construction_input.merge_construction_parts` of
    Zarr v3 stores."""

    check_merge_paths(path, parts)
    merge = plan_construction_merge(
        parts,
        [open_zarr_container(part) for part in parts],
        partitions=partitions,
        axes=axes or {},
    )
    dims, dim_sizes = construction_layout(merge.layouts, partitions, axes)
    _write_store(
        path,
        merge.value,
        dims={
            name: names
            for name, names in dims.items()
            if not transient_coordinate(name)
        },
        dim_sizes=dim_sizes,
        zarr_options=zarr_options,
        fingerprint=fingerprint_attributes(options, opened_modules),
    )


__all__ = ["merge_zarr_construction_parts", "write_zarr_construction_input"]
