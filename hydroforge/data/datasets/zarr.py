# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Gridded ``(time, lat, lon)`` forcing read from Zarr stores."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, model_validator

from hydroforge.core.validation import FrozenMapping
from hydroforge.data.datasets.keys import single_file_key
from hydroforge.data.datasets.netcdf import NetCDFDataset
from hydroforge.data.datasets.timeline import StorageLayout
from hydroforge.io.files import Inspection
from hydroforge.io.netcdf.read import plan_variable_chunk_len
from hydroforge.io.zarr.options import StoreURL, store_location
from hydroforge.io.zarr.read import ZarrSources, open_zarr_container

_ZARR_SOURCE_LABEL = "Zarr forcing store"


class ZarrDataset(NetCDFDataset):
    """:class:`NetCDFDataset` forcing whose shards are Zarr v3 or v2 stores.

    One ``store_path`` holds the whole record, or ``base_dir`` holds one
    store per ``time_to_key`` key (``{prefix}{key}{suffix}``); either may be
    a local directory or an object-store URL (``s3://``, ``gs://``,
    ``memory://``, ...) opened with ``storage_options``.  ``group`` names the
    group that holds the variable and its coordinates.  Every other option
    and its semantics are those of :class:`NetCDFDataset`: arrays read
    through a NetCDF-like view of each store
    (:class:`~hydroforge.io.zarr.read.ZarrContainer`) that applies CF
    decoding as netCDF4 does.
    """

    store_path: str | Annotated[Path, Field(strict=False)] | None = None
    base_dir: str | Annotated[Path, Field(strict=False)] | None = None
    prefix: str = ""
    suffix: str = ".zarr"
    group: str | None = None
    storage_options: FrozenMapping[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _one_location(cls, data: Any) -> Any:
        if isinstance(data, dict) and (data.get("store_path") is None) == (
            data.get("base_dir") is None
        ):
            raise ValueError(
                "ZarrDataset requires exactly one of store_path (one store) or "
                "base_dir (one store per time_to_key key)"
            )
        return data

    def _storage_layout(self) -> StorageLayout:
        if self.store_path is not None:
            store = store_location(self.store_path, self.storage_options)
            return StorageLayout(
                base_dir=store.parent,
                prefix=store.name,
                suffix="",
                time_to_key=single_file_key,
            )
        return StorageLayout(
            base_dir=store_location(self.base_dir, self.storage_options),
            prefix=self.prefix,
            suffix=self.suffix,
            time_to_key=self.time_to_key,
        )

    def _source_inspection(self) -> Inspection:
        return ZarrSources.inspect(label=_ZARR_SOURCE_LABEL, group=self.group)

    def _planned_chunk_len(self, path: Path | StoreURL) -> int:
        container = open_zarr_container(path, group=self.group)
        return plan_variable_chunk_len(container.variables[self.var_name])


__all__ = ["ZarrDataset"]
