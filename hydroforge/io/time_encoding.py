# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""CF calendar time encoding/decoding backed directly by ``cftime``."""

from __future__ import annotations

from typing import Any

import cftime


def date2num(dates: Any, units: str, calendar: str = "standard") -> Any:
    """Convert date objects to numeric CF time values without importing netCDF4."""

    return cftime.date2num(dates, units=units, calendar=calendar)


def num2date(
    times: Any,
    units: str,
    calendar: str = "standard",
    *,
    only_use_cftime_datetimes: bool = True,
    only_use_python_datetimes: bool = False,
) -> Any:
    """Convert numeric CF time values to date objects without importing netCDF4.

    The defaults are those of ``netCDF4.num2date``: ``cftime`` instants for
    every calendar, as NetCDF readers return them.
    """

    return cftime.num2date(
        times,
        units=units,
        calendar=calendar,
        only_use_cftime_datetimes=only_use_cftime_datetimes,
        only_use_python_datetimes=only_use_python_datetimes,
    )


__all__ = ["date2num", "num2date"]
