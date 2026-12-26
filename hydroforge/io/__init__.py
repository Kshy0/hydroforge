# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""File formats and atomic publication: NetCDF, Zarr v3, ADIOS2 BP5, binary maps.

Importing this package neither probes HDF5 filter plugins nor loads optional
storage backends (``zarr``, ``adios2``) or :class:`MultiRankStatsReader`.
"""

from typing import TYPE_CHECKING, Any

from hydroforge.io.binary import binread, read_map
from hydroforge.io.construction_input import (
    OPTIONS_ATTR,
    OPTIONS_INACTIVE_ATTR,
    check_options_fingerprint,
    options_attributes,
    options_fingerprint,
    write_construction_input,
)
from hydroforge.io.netcdf.encoding import BOOL_LOGICAL_DTYPE, LOGICAL_DTYPE_ATTR
from hydroforge.io.netcdf.write import atomic_netcdf_dataset

if TYPE_CHECKING:
    from hydroforge.io.adios2.options import Adios2Options
    from hydroforge.io.convert import bp5_to_netcdf, bp5_to_zarr, zarr_to_netcdf
    from hydroforge.io.rank_output.reader import MultiRankStatsReader
    from hydroforge.io.zarr.options import ZarrOptions

__all__ = [
    "Adios2Options",
    "BOOL_LOGICAL_DTYPE",
    "LOGICAL_DTYPE_ATTR",
    "MultiRankStatsReader",
    "OPTIONS_ATTR",
    "OPTIONS_INACTIVE_ATTR",
    "ZarrOptions",
    "atomic_netcdf_dataset",
    "binread",
    "bp5_to_netcdf",
    "bp5_to_zarr",
    "check_options_fingerprint",
    "options_attributes",
    "options_fingerprint",
    "read_map",
    "write_construction_input",
    "zarr_to_netcdf",
]


def __getattr__(name: str) -> Any:
    if name == "MultiRankStatsReader":
        from hydroforge.io.rank_output.reader import MultiRankStatsReader

        return MultiRankStatsReader
    if name == "ZarrOptions":
        from hydroforge.io.zarr.options import ZarrOptions

        return ZarrOptions
    if name == "Adios2Options":
        from hydroforge.io.adios2.options import Adios2Options

        return Adios2Options
    if name in {"bp5_to_zarr", "bp5_to_netcdf", "zarr_to_netcdf"}:
        from hydroforge.io import convert

        return getattr(convert, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
