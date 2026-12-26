# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Optional xarray backend for HydroForge ADIOS2 BP5 rank stores.

HydroForge never imports ``xarray`` itself; the ``hydroforge-bp5`` entry point
loads this module for
``xarray.open_dataset(path, engine="hydroforge-bp5", group=...)``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing

from hydroforge.io.adios2.options import BP5_VARIABLES_ATTR
from hydroforge.io.adios2.read import BP5HandlePool, BP5Variable
from hydroforge.io.rank_output.schema import TIME_DIM


class _BP5LazyArray(BackendArray):
    """The rows of one BP5 output, read on demand."""

    def __init__(self, pool: BP5HandlePool, path: Path, variable: BP5Variable) -> None:
        self._pool = pool
        self._path = path
        self._output = variable.name
        self.shape = variable.shape
        self.dtype = variable.dtype

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple[Any, ...]) -> np.ndarray:
        with self._pool.acquire(self._path) as store:
            return store.view(self._output).variables[self._output][key]


class HydroForgeBP5Backend(BackendEntrypoint):
    """Open one output of a BP5 rank store as its NetCDF file would open.

    ``group`` names the output; a store of one output needs none.
    """

    description = "Open HydroForge ADIOS2 BP5 rank output stores lazily in xarray"
    url = "https://github.com/Kshy0/hydroforge"
    open_dataset_parameters = (
        "filename_or_obj",
        "drop_variables",
        "group",
        "decode_times",
    )

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        try:
            path = Path(filename_or_obj)
        except TypeError:
            return False
        return path.suffix == ".bp" and (path / "md.idx").is_file()

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        group: str | None = None,
        decode_times: bool = True,
    ) -> xr.Dataset:
        path = Path(filename_or_obj).absolute()
        dropped = (
            {drop_variables}
            if isinstance(drop_variables, str)
            else set(drop_variables or ())
        )
        pool = BP5HandlePool(max_open=1)
        try:
            with pool.acquire(path) as store:
                outputs = store.names(BP5_VARIABLES_ATTR)
                if group is None:
                    if len(outputs) != 1:
                        raise ValueError(
                            f"{path.name} holds outputs {list(outputs)}; pass one as "
                            "group=..."
                        )
                    group = outputs[0]
                view = store.view(group)
                variables = {}
                for name, variable in view.variables.items():
                    if name in dropped:
                        continue
                    values = (
                        indexing.LazilyIndexedArray(_BP5LazyArray(pool, path, variable))
                        if name == group
                        else variable[...]
                    )
                    attrs = {key: variable.getncattr(key) for key in variable.ncattrs()}
                    variables[name] = xr.Variable(variable.dimensions, values, attrs)
                if decode_times and TIME_DIM in variables:
                    variables[TIME_DIM] = xr.coding.times.CFDatetimeCoder().decode(
                        variables[TIME_DIM], name=TIME_DIM
                    )
                dataset = xr.Dataset(
                    variables,
                    attrs={key: view.getncattr(key) for key in view.ncattrs()},
                )
                data = {group, *view.statics}
                dataset = dataset.set_coords(
                    [name for name in variables if name not in data]
                )
        except BaseException:
            pool.close()
            raise
        dataset.set_close(pool.close)
        return dataset


__all__ = ["HydroForgeBP5Backend"]
