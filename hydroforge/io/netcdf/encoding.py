# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Value encoding for NetCDF stored outputs: logical dtypes and checked narrowing."""

from __future__ import annotations

from typing import Any

import numpy as np
from netCDF4 import Variable

from hydroforge.io.encoding import (
    BOOL_LOGICAL_DTYPE,
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    decode_logical_array,
    logical_dtype_encoding,
    narrowing_flag,
    raise_narrowing_failures,
    saved_dtype,
)
from hydroforge.io.encoding import (
    BOOL_READ_DTYPES as BOOL_NETCDF_READ_DTYPES,
)
from hydroforge.io.encoding import (
    BOOL_STORAGE_DTYPE as BOOL_NETCDF_STORAGE_DTYPE,
)


def read_netcdf_values(variable: Any, selection: Any = Ellipsis) -> Any:
    """Read complete framework data without treating valid sentinels as missing.

    The marker declares every published element to be data; rank readers
    still restrict reads to committed rows. Unmarked external variables keep
    NetCDF's missing-value semantics. Automatic scale/offset decoding stays on.
    The Zarr and BP5 read views already read marked data unmasked.
    """

    if getattr(variable, COMPLETE_DATA_ATTR, None) == "true" and isinstance(
        variable, Variable
    ):
        variable.set_auto_mask(False)
    return variable[selection]


def netcdf_dtype_encoding(dtype: Any) -> tuple[np.dtype, str | None]:
    """Return the physical NetCDF dtype and optional logical dtype marker."""

    return logical_dtype_encoding(dtype, native_bool=False)


def decode_netcdf_logical_array(
    variable: Any,
    values: Any,
    *,
    name: str,
) -> np.ndarray | Any:
    """Decode one explicitly marked logical array without implicit casting."""

    return decode_logical_array(
        values,
        logical_dtype=getattr(variable, LOGICAL_DTYPE_ATTR, None),
        storage_dtype=np.dtype(variable.dtype),
        name=name,
        format_label="NetCDF",
    )


__all__ = [
    "BOOL_LOGICAL_DTYPE",
    "BOOL_NETCDF_READ_DTYPES",
    "BOOL_NETCDF_STORAGE_DTYPE",
    "COMPLETE_DATA_ATTR",
    "LOGICAL_DTYPE_ATTR",
    "decode_netcdf_logical_array",
    "narrowing_flag",
    "netcdf_dtype_encoding",
    "raise_narrowing_failures",
    "read_netcdf_values",
    "saved_dtype",
]
