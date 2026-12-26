# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""ADIOS2 BP5 construction-input stores (checkpoints).

One BP5 step holds every variable of :mod:`hydroforge.io.construction_input`.
Attributes record the variable order, dimension names (``{name}/__dims``) and
lengths, logical dtypes, and the options fingerprint.  Strings are stored as
their raw fixed-width bytes beside a JSON ``{dtype, shape}`` record.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydroforge.contracts.options import OptionsConfig
from hydroforge.core.errors import cleanup_on_exit
from hydroforge.io.adios2.options import (
    BP5_BACKEND_ATTR,
    BP5_BACKEND_VALUE,
    BP5_DIMENSIONS_ATTR,
    BP5_STRING_ATTR,
    BP5_VARIABLES_ATTR,
    Adios2Options,
    is_lossy_adios2_operator,
    resolve_adios2_operator,
)
from hydroforge.io.adios2.read import BP5Store
from hydroforge.io.adios2.writer import define_bp5_attr
from hydroforge.io.backends import require_optional_package
from hydroforge.io.construction_input import (
    check_merge_paths,
    construction_arrays,
    construction_layout,
    fingerprint_attributes,
    plan_construction_merge,
    transient_coordinate,
)
from hydroforge.io.encoding import (
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    logical_dtype_encoding,
)
from hydroforge.io.files import fsync_tree, remove_path

# Bytes put into one BP5 step before its data is written out mid-step.
_PERFORM_WRITE_BYTES = 256 * 1024 * 1024


def _stored_value(value: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """The array BP5 stores for ``value`` and the attributes that decode it.

    The array is writable: ``Engine.Put`` crashes on a read-only buffer.
    """

    attrs = {COMPLETE_DATA_ATTR: "true"}
    if value.dtype.kind in "SU":
        # Every byte is kept, including NULs and invalid UTF-8.
        text = value.astype(value.dtype.newbyteorder("<"))
        attrs[BP5_STRING_ATTR] = json.dumps(
            {"dtype": text.dtype.str, "shape": text.shape}
        )
        return np.frombuffer(bytearray(text.tobytes()), dtype=np.uint8), attrs
    # BP5 has no 16-bit floats.
    dtype = np.float32 if value.dtype == np.float16 else value.dtype
    storage, logical = logical_dtype_encoding(dtype)
    if logical is not None:
        attrs[LOGICAL_DTYPE_ATTR] = logical
    return np.require(value, dtype=storage, requirements=("C", "W")), attrs


def _write_store(
    path: Path,
    value_of: Callable[[str], np.ndarray],
    *,
    dims: Mapping[str, tuple[str, ...]],
    dim_sizes: Mapping[str, int],
    adios2_options: Adios2Options,
    fingerprint: Mapping[str, Any],
) -> None:
    """Write the variables of ``dims`` in order as one step."""

    ab = require_optional_package(
        "adios2.bindings", extra="adios2", feature="ADIOS2 BP5 checkpoint"
    )
    if is_lossy_adios2_operator(adios2_options.compressor):
        # A checkpoint restores the exact state; lossy operators serve outputs.
        adios2_options = Adios2Options()
    operator_name, operator_params = resolve_adios2_operator(adios2_options)
    path.parent.mkdir(parents=True, exist_ok=True)
    remove_path(path)
    adios = ab.ADIOS()
    io = adios.DeclareIO("hf_bp5_construction")
    io.SetEngine("BP5")
    io.SetParameters({"FlushStepsCount": "1", "StatsLevel": "0"})
    operator = (
        None
        if operator_name is None
        else adios.DefineOperator("hf_operator", operator_name, operator_params)
    )
    define_bp5_attr(io, BP5_BACKEND_ATTR, BP5_BACKEND_VALUE)
    define_bp5_attr(io, BP5_VARIABLES_ATTR, list(dims))
    define_bp5_attr(io, BP5_DIMENSIONS_ATTR, json.dumps(dict(dim_sizes)))
    for name, value in fingerprint.items():
        define_bp5_attr(io, name, value)
    engine = io.Open(str(path), ab.Mode.Write)
    with cleanup_on_exit("ADIOS2 BP5 construction input", (engine.Close,)):
        engine.BeginStep()
        buffered = 0
        for name, dimensions in dims.items():
            stored, attrs = _stored_value(value_of(name))
            if dimensions:
                define_bp5_attr(io, f"{name}/__dims", list(dimensions))
            for key, value in attrs.items():
                define_bp5_attr(io, f"{name}/{key}", value)
            shape = list(stored.shape)
            layout = (shape, [0] * len(shape), shape, True) if shape else ()
            variable = io.DefineVariable(
                name, np.empty(stored.shape, dtype=stored.dtype), *layout
            )
            if operator is not None and stored.size and shape:
                variable.AddOperation(operator, {})
            engine.Put(variable, stored, ab.Mode.Sync)
            buffered += stored.nbytes
            # Write large steps out progressively instead of holding the
            # whole checkpoint in BP5's step buffer.
            if buffered >= _PERFORM_WRITE_BYTES:
                engine.PerformDataWrite()
                buffered = 0
        engine.EndStep()
    fsync_tree(path)


def write_bp5_construction_input(
    path: Path,
    values: Mapping[str, Any],
    *,
    partitions: Mapping[str, str],
    adios2_options: Adios2Options = Adios2Options(),
    options: OptionsConfig | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """Write host arrays and scalars as one ADIOS2 BP5 construction-input store.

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
        adios2_options=adios2_options,
        fingerprint=fingerprint_attributes(options, opened_modules),
    )


def merge_bp5_construction_parts(
    path: Path,
    parts: Sequence[Path],
    *,
    partitions: Mapping[str, str],
    adios2_options: Adios2Options = Adios2Options(),
    options: OptionsConfig | None = None,
    opened_modules: tuple[str, ...] | None = None,
    axes: Mapping[str, int] | None = None,
) -> None:
    """:func:`~hydroforge.io.construction_input.merge_construction_parts` of
    BP5 stores."""

    check_merge_paths(path, parts)
    stores: list[BP5Store] = []
    with cleanup_on_exit(
        "ADIOS2 BP5 construction parts",
        (lambda: [store.close() for store in stores],),
    ):
        for part in parts:
            stores.append(BP5Store.open(part))
        merge = plan_construction_merge(
            parts,
            [store.view(None) for store in stores],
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
            adios2_options=adios2_options,
            fingerprint=fingerprint_attributes(options, opened_modules),
        )


__all__ = ["merge_bp5_construction_parts", "write_bp5_construction_input"]
