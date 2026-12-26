# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Zarr v3 options, chunk and shard planning, and store access."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import numpy as np
from pydantic import Field, model_validator

from hydroforge.core.validation import FrozenMapping, HydroForgeModel
from hydroforge.io.backends import require_optional_package

DEFAULT_ZARR_CHUNK_BYTES = 4 * 1024 * 1024
DEFAULT_ZARR_SHARD_BYTES = 64 * 1024 * 1024
# Spatial chunk extents kept before the time axis is split inside a shard,
# so point time series stay one chunk long per shard.
MIN_SPATIAL_CHUNK = 256

# Chunk length of coordinate, index and static vectors.
VECTOR_CHUNK = 65536
# Smallest chunk length of a stream's time coordinate.
TIME_CHUNK = 4096

ZARR_BACKEND_ATTR = "hydroforge_backend"
ZARR_BACKEND_VALUE = "zarr_v3"
# Root attribute with the named dimension lengths of a construction input.
DIMENSIONS_ATTR = "hydroforge_dimensions"

ZarrCompressor = Literal["blosc_zstd", "blosc_lz4", "zstd", "gzip", "none"]
ZarrShuffle = Literal["noshuffle", "shuffle", "bitshuffle"]

# Process-local backing dictionaries for ``memory://`` Zarr stores so separate
# create/append/read calls targeting the same URI share in-memory state.
_MEMORY_STORES: dict[str, dict[str, Any]] = {}
_MEMORY_STORES_LOCK = RLock()


def clear_memory_zarr_stores(prefix: str | None = None) -> None:
    """Remove cached ``memory://`` Zarr stores (all, or those matching ``prefix``)."""

    with _MEMORY_STORES_LOCK:
        if prefix is None:
            _MEMORY_STORES.clear()
            return
        norm = prefix.rstrip("/")
        for key in [k for k in _MEMORY_STORES if k == norm or k.startswith(norm + "/")]:
            _MEMORY_STORES.pop(key, None)


class ZarrOptions(HydroForgeModel):
    """Validated Zarr v3 storage options for streaming outputs and checkpoints."""

    store_url: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional remote/object-store URL prefix (e.g. 's3://bucket/prefix'). "
            "None writes LocalStore directories under OutputConfig.dir."
        ),
    )
    storage_options: FrozenMapping[str, Any] = Field(
        default_factory=dict,
        description="Optional keyword arguments forwarded to ObjectStore/FsspecStore.",
    )
    compressor: ZarrCompressor = Field(
        default="blosc_zstd",
        description="Zarr v3 bytes-to-bytes compression codec.",
    )
    complevel: int = Field(
        default=5,
        ge=0,
        le=9,
        strict=True,
        description="Compression level (0-9).",
    )
    shuffle: ZarrShuffle = Field(
        default="shuffle",
        description="Blosc shuffle mode ('noshuffle', 'shuffle', or 'bitshuffle').",
    )
    sharding: bool = Field(
        default=True,
        strict=True,
        description="Pack chunks into shards (Zarr v3 ShardingCodec), so stores hold few files.",
    )
    target_chunk_bytes: int = Field(
        default=DEFAULT_ZARR_CHUNK_BYTES,
        gt=0,
        strict=True,
        description="Target uncompressed inner chunk size in bytes.",
    )
    target_shard_bytes: int = Field(
        default=DEFAULT_ZARR_SHARD_BYTES,
        gt=0,
        strict=True,
        description="Target uncompressed outer shard size in bytes when sharding=True.",
    )
    spatial_tile_hint: int | None = Field(
        default=None,
        gt=0,
        strict=True,
        description=(
            "Optional inner chunk extent along saved_points to accelerate "
            "sparse gauge reads inside large shards."
        ),
    )
    chunks: tuple[int, ...] | None = Field(
        default=None,
        description=(
            "Explicit inner chunk shape of streaming outputs, (time, *row); "
            "checkpoint arrays are always planned from target_chunk_bytes."
        ),
    )
    shards: tuple[int, ...] | None = Field(
        default=None,
        description=(
            "Explicit outer shard shape of streaming outputs (a multiple of "
            "chunks); checkpoint arrays are always planned from target_shard_bytes."
        ),
    )
    consolidate_metadata: bool = Field(
        default=False,
        strict=True,
        description=(
            "Write Zarr consolidated metadata at year rollover and close "
            "(optional; emits a Zarr v3 advisory warning on zarr-python 3.x)."
        ),
    )

    @model_validator(mode="after")
    def _validate_options(self) -> ZarrOptions:
        if self.chunks is not None:
            if any(type(v) is not int or v <= 0 for v in self.chunks):
                raise ValueError("Zarr chunks must contain positive exact integers")
        if self.shards is not None:
            if not self.sharding:
                raise ValueError("Zarr shards cannot be set when sharding=False")
            if any(type(v) is not int or v <= 0 for v in self.shards):
                raise ValueError("Zarr shards must contain positive exact integers")
            if self.chunks is not None:
                if len(self.shards) != len(self.chunks):
                    raise ValueError("Zarr shards and chunks must have the same rank")
                for s, c in zip(self.shards, self.chunks, strict=True):
                    if s % c != 0:
                        raise ValueError(
                            f"Zarr shard extent {s} must be an exact multiple of chunk extent {c}"
                        )
        if self.sharding and self.target_shard_bytes < self.target_chunk_bytes:
            raise ValueError(
                "Zarr target_shard_bytes must be >= target_chunk_bytes when sharding=True"
            )
        if self.store_url is not None and not self.store_url.strip():
            raise ValueError("Zarr store_url must not be blank")
        return self


def is_remote_url(path_or_url: str | Path) -> bool:
    """Whether ``path_or_url`` has a non-file URI scheme (``s3://``, ``memory://``)."""

    if isinstance(path_or_url, Path):
        return False
    parsed = urlparse(path_or_url)
    # One-letter schemes are Windows drive letters.
    if not parsed.scheme or len(parsed.scheme) <= 1:
        return False
    return parsed.scheme.lower() != "file"


@dataclass(frozen=True, slots=True)
class StoreURL:
    """A remote store location that joins, names and probes like a ``Path``.

    It lets path-based layouts (``base / name``, ``.name``, ``.exists()``)
    address object stores unchanged.
    """

    url: str
    # Opening options are not part of the location's identity.
    storage_options: Mapping[str, Any] = field(
        default_factory=dict, compare=False, repr=False
    )

    def __truediv__(self, name: str) -> StoreURL:
        separator = "" if self.url.endswith("/") else "/"
        return StoreURL(f"{self.url}{separator}{name}", self.storage_options)

    @property
    def name(self) -> str:
        return self.url.rstrip("/").rsplit("/", 1)[-1]

    @property
    def parent(self) -> StoreURL:
        stripped = self.url.rstrip("/")
        return StoreURL(stripped[: stripped.rfind("/") + 1], self.storage_options)

    def exists(self) -> bool:
        zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 backend")
        try:
            zarr.open_group(
                store=open_zarr_store(
                    self.url, read_only=True, storage_options=dict(self.storage_options)
                ),
                mode="r",
            )
        except (FileNotFoundError, KeyError, ValueError):
            return False
        except Exception as error:  # noqa: BLE001 - backends raise their own "not found"
            if type(error).__name__ in {"GroupNotFoundError", "NodeNotFoundError"}:
                return False
            raise
        return True

    def __str__(self) -> str:
        return self.url


def store_location(
    path_or_url: str | Path, storage_options: Mapping[str, Any] | None = None
) -> Path | StoreURL:
    """The absolute local path of a store, or its :class:`StoreURL`."""

    if is_remote_url(path_or_url):
        return StoreURL(str(path_or_url), dict(storage_options or {}))
    return local_store_path(path_or_url).absolute()


def local_store_path(path_or_url: str | Path) -> Path:
    """The filesystem path of a local store given as a path or ``file://`` URI."""

    if isinstance(path_or_url, Path):
        return path_or_url
    parsed = urlparse(path_or_url)
    if parsed.scheme.lower() == "file":
        return Path(unquote(parsed.path))
    return Path(path_or_url)


def open_zarr_store(
    path_or_url: str | Path,
    *,
    read_only: bool = False,
    storage_options: Mapping[str, Any] | None = None,
) -> Any:
    """Open a Zarr v3 store for a local path or a remote URI.

    Object-store schemes use ``obstore`` when it is installed and fall back to
    ``fsspec``; ``memory://`` URIs share one process-local dictionary per URI.
    """

    zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 backend")
    storage_mod = zarr.storage

    if not is_remote_url(path_or_url):
        return storage_mod.LocalStore(
            local_store_path(path_or_url), read_only=read_only
        )

    url = str(path_or_url)
    scheme = urlparse(url).scheme.lower()
    if scheme == "memory":
        key = url.rstrip("/")
        with _MEMORY_STORES_LOCK:
            backing = _MEMORY_STORES.setdefault(key, {})
        return storage_mod.MemoryStore(store_dict=backing, read_only=read_only)

    opts = dict(storage_options or {})
    if scheme in {"s3", "gs", "gcs", "az", "abfs", "http", "https"}:
        try:
            obstore = import_module("obstore.store")
        except ImportError:
            obstore = None
        if obstore is not None:
            return storage_mod.ObjectStore(
                obstore.from_url(url, **opts), read_only=read_only
            )
    require_optional_package(
        "fsspec",
        extra="zarr-cloud",
        feature=f"Zarr remote store ({scheme}://)",
    )
    return storage_mod.FsspecStore.from_url(
        url,
        storage_options=opts,
        read_only=read_only,
    )


def consolidate_zarr_store(store: Any) -> None:
    """Write consolidated metadata, silencing zarr's not-in-the-spec advisory."""

    zarr = require_optional_package("zarr", extra="zarr", feature="Zarr v3 backend")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Consolidated metadata is currently not part"
        )
        zarr.consolidate_metadata(store)


def build_zarr_compressor(options: ZarrOptions) -> Any:
    """Return the Zarr v3 compressor codec matching ``options``, or ``None``."""

    require_optional_package("zarr", extra="zarr", feature="Zarr v3 backend")
    from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec

    name = options.compressor
    if name == "none" or (name in {"zstd", "gzip"} and options.complevel == 0):
        return None
    if name == "blosc_zstd":
        return BloscCodec(
            cname="zstd", clevel=options.complevel, shuffle=options.shuffle
        )
    if name == "blosc_lz4":
        return BloscCodec(
            cname="lz4", clevel=options.complevel, shuffle=options.shuffle
        )
    if name == "zstd":
        return ZstdCodec(level=options.complevel)
    if name == "gzip":
        return GzipCodec(level=options.complevel)
    raise ValueError(f"unsupported Zarr compressor {name!r}")


def _largest_divisor_le(value: int, limit: int) -> int:
    """Return the largest divisor of ``value`` that is at most ``limit``."""

    if limit >= value:
        return max(1, value)
    if limit <= 1 or value <= 1:
        return 1
    best = 1
    for d in range(1, min(math.isqrt(value), limit) + 1):
        if value % d == 0:
            best = max(best, d)
            pair = value // d
            if pair <= limit:
                best = max(best, pair)
    return best


def _fit_extents(shape: Sequence[int], *, max_elements: int) -> tuple[int, ...]:
    """Shrink extents to at most ``max_elements`` elements, largest axis first.

    While several axes can still shrink, the largest is halved, so 2-D and
    3-D grids converge to balanced tiles instead of one-row strips.
    """

    if not shape:
        return ()
    max_elements = max(1, int(max_elements))
    chunks = [max(1, int(extent)) for extent in shape]
    while math.prod(chunks) > max_elements:
        splittable = [i for i, c in enumerate(chunks) if c > 1]
        if not splittable:
            break
        axis = max(splittable, key=chunks.__getitem__)
        other = math.prod(chunks[:axis] + chunks[axis + 1 :])
        needed = max(1, max_elements // max(other, 1))
        if len(splittable) > 1 and chunks[axis] // 2 >= needed:
            chunks[axis] = (chunks[axis] + 1) // 2
        else:
            chunks[axis] = min(chunks[axis] - 1, needed)
    return tuple(chunks)


def _round_shards(
    extents: Sequence[int], chunks: Sequence[int], shard_budget: int
) -> tuple[int, ...]:
    """Shard extents: multiples of ``chunks`` covering about ``shard_budget``.

    An axis whose whole extent fits takes one shard, rounded up to a chunk
    multiple; Zarr allows the last shard to pass the array's end.
    """

    target = _fit_extents(extents, max_elements=shard_budget)
    return tuple(
        (math.ceil(ext / c) if t >= ext else max(1, t // c)) * c
        for ext, c, t in zip(extents, chunks, target, strict=True)
    )


def plan_streaming_zarr_layout(
    options: ZarrOptions,
    *,
    dtype: np.dtype,
    row_shape: Sequence[int],
    write_batch_size: int,
    point_axis: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Plan ``(chunks, shards)`` of one streaming ``(time, *row_shape)`` array.

    Inner chunks are sized against ``target_chunk_bytes`` first, without
    requiring them to divide the row extents; shards are then whole chunk
    multiples, and the time extent of a shard is ``write_batch_size`` so a
    full write batch replaces whole shards without reading them back.
    ``point_axis`` is the row axis of saved points, which
    ``spatial_tile_hint`` caps.
    """

    ndim = 1 + len(row_shape)
    itemsize = max(1, np.dtype(dtype).itemsize)
    extents = tuple(max(1, int(extent)) for extent in row_shape)
    hint_axis = (
        point_axis
        if point_axis is not None
        and 0 <= point_axis < len(extents)
        and options.spatial_tile_hint is not None
        else None
    )

    if options.chunks is not None:
        if len(options.chunks) != ndim:
            raise ValueError(
                f"Zarr chunks have rank {len(options.chunks)}, expected {ndim}"
            )
        chunks = options.chunks
        if options.shards is not None:
            if len(options.shards) != ndim:
                raise ValueError(
                    f"Zarr shards have rank {len(options.shards)}, expected {ndim}"
                )
            shards: tuple[int, ...] | None = options.shards
        elif not options.sharding:
            shards = None
        else:
            t_shard = math.ceil(write_batch_size / chunks[0]) * chunks[0]
            shards = (t_shard, *chunks[1:])
        return chunks, (None if shards == chunks else shards)

    chunk_budget = max(1, options.target_chunk_bytes // itemsize)

    if options.shards is not None:
        if len(options.shards) != ndim:
            raise ValueError(
                f"Zarr shards have rank {len(options.shards)}, expected {ndim}"
            )
        raw_inner = list(_fit_extents(options.shards, max_elements=chunk_budget))
        if hint_axis is not None:
            raw_inner[1 + hint_axis] = min(
                raw_inner[1 + hint_axis], options.spatial_tile_hint
            )
        # Explicit shards must be chunk multiples.
        chunks = tuple(
            _largest_divisor_le(s, max(1, c))
            for s, c in zip(options.shards, raw_inner, strict=True)
        )
        return chunks, (None if options.shards == chunks else options.shards)

    if not options.sharding:
        row_bytes = max(1, math.prod(extents) * itemsize)
        max_t = max(1, min(write_batch_size, options.target_chunk_bytes // row_bytes))
        t_chunk = _largest_divisor_le(write_batch_size, max_t)
        # A prime batch would collapse chunks to one step; accept unaligned
        # chunks then.
        if t_chunk == 1 and max_t >= 4 and write_batch_size > max_t:
            t_chunk = max_t
        spatial_budget = max(1, options.target_chunk_bytes // (t_chunk * itemsize))
        return (t_chunk, *_fit_extents(extents, max_elements=spatial_budget)), None

    t_shard = max(1, int(write_batch_size))
    shard_budget = max(chunk_budget, options.target_shard_bytes // itemsize)

    inner = list(extents)
    if hint_axis is not None:
        inner[hint_axis] = min(inner[hint_axis], int(options.spatial_tile_hint))
    # Shrink the row first so each chunk keeps the shard's whole time extent
    # (point series read as one strip), but not below MIN_SPATIAL_CHUNK.
    t_inner = t_shard
    if inner and t_inner * math.prod(inner) > chunk_budget:
        fitted = _fit_extents(inner, max_elements=max(1, chunk_budget // t_inner))
        inner = [
            max(min(orig, MIN_SPATIAL_CHUNK), fit)
            for orig, fit in zip(inner, fitted, strict=True)
        ]
    # Then split time inside the shard, on a divisor of the batch.
    if t_inner * math.prod(inner) > chunk_budget and t_inner > 1:
        max_t_inner = max(1, chunk_budget // max(1, math.prod(inner)))
        t_inner = _largest_divisor_le(t_shard, max_t_inner)
    # A prime batch can leave one-step chunks still too large: shrink the row.
    if t_inner * math.prod(inner) > chunk_budget and inner:
        inner = list(_fit_extents(inner, max_elements=max(1, chunk_budget // t_inner)))

    spatial_shards = (
        _round_shards(extents, inner, max(math.prod(inner), shard_budget // t_shard))
        if extents
        else ()
    )
    chunks = (t_inner, *inner)
    shards = (t_shard, *spatial_shards)
    return chunks, (None if shards == chunks else shards)


def plan_fixed_zarr_layout(
    options: ZarrOptions,
    *,
    dtype: np.dtype,
    shape: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Plan ``(chunks, shards)`` of a fixed-shape (checkpoint or static) array.

    Only the byte targets and ``sharding`` apply: explicit ``chunks`` and
    ``shards`` describe streaming outputs, whose rank and axes differ.
    """

    if not shape:
        return (), None
    itemsize = max(1, np.dtype(dtype).itemsize or 16)
    extents = tuple(max(1, int(extent)) for extent in shape)
    chunk_budget = max(1, options.target_chunk_bytes // itemsize)
    chunks = _fit_extents(extents, max_elements=chunk_budget)
    if not options.sharding or math.prod(extents) <= chunk_budget:
        return chunks, None
    shards = _round_shards(
        extents, chunks, max(1, options.target_shard_bytes // itemsize)
    )
    return chunks, (None if shards == chunks else shards)


__all__ = [
    "DEFAULT_ZARR_CHUNK_BYTES",
    "DEFAULT_ZARR_SHARD_BYTES",
    "TIME_CHUNK",
    "VECTOR_CHUNK",
    "StoreURL",
    "ZARR_BACKEND_ATTR",
    "ZARR_BACKEND_VALUE",
    "ZarrCompressor",
    "ZarrOptions",
    "ZarrShuffle",
    "build_zarr_compressor",
    "clear_memory_zarr_stores",
    "consolidate_zarr_store",
    "is_remote_url",
    "local_store_path",
    "open_zarr_store",
    "plan_fixed_zarr_layout",
    "plan_streaming_zarr_layout",
    "store_location",
]
