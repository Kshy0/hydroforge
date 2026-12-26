# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Read views of ADIOS2 BP5 stores with the NetCDF container interface."""

from __future__ import annotations

import atexit
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any
from weakref import WeakSet

import numpy as np

from hydroforge.core.errors import cleanup_on_exit
from hydroforge.io.adios2.options import (
    BP5_ATTR_KIND_SUFFIX,
    BP5_BACKEND_ATTR,
    BP5_DIMENSIONS_ATTR,
    BP5_KIND_BOOL,
    BP5_KIND_EMPTY_ARRAY,
    BP5_KIND_EMPTY_LIST,
    BP5_STRING_ATTR,
    BP5_VARIABLES_ATTR,
)
from hydroforge.io.backends import require_optional_package
from hydroforge.io.encoding import (
    BOOL_LOGICAL_DTYPE,
    COMPLETE_DATA_ATTR,
    LOGICAL_DTYPE_ATTR,
    decode_logical_array,
)
from hydroforge.io.files import (
    Container,
    Dimension,
    LazyMapping,
    StoreIdentity,
    StoreSources,
    store_dimensions,
)
from hydroforge.io.rank_output.schema import (
    COMMITTED_STEPS_ATTR,
    COORDINATE_ATTR,
    POINT_DIM,
    RANK_ATTR,
    TIME_DIM,
)
from hydroforge.io.selection import forward_box, normalize_selection, read_orthogonal

logger = logging.getLogger(__name__)

_BP5_DTYPES = {
    "char": "i1",
    "signed char": "i1",
    "unsigned char": "u1",
    "int8_t": "i1",
    "uint8_t": "u1",
    "int16_t": "i2",
    "uint16_t": "u2",
    "int32_t": "i4",
    "uint32_t": "u4",
    "int64_t": "i8",
    "uint64_t": "u8",
    "float": "f4",
    "double": "f8",
    "float complex": "c8",
    "double complex": "c16",
}
# Attributes about the store itself; the views do not show them.
_STORAGE_ATTRS = frozenset({BP5_BACKEND_ATTR, BP5_VARIABLES_ATTR, BP5_DIMENSIONS_ATTR})
# Elements of an uncompressed block read in one piece for scattered indices.
_BLOCK_WINDOW = 65536


def _bindings() -> Any:
    return require_optional_package(
        "adios2.bindings", extra="adios2", feature="ADIOS2 BP5 reader"
    )


def _numpy_dtype(variable: Any) -> np.dtype:
    """The NumPy dtype of an ADIOS2 variable's C++ element type."""

    try:
        return np.dtype(_BP5_DTYPES[variable.Type()])
    except KeyError:
        raise TypeError(f"unsupported ADIOS2 type {variable.Type()!r}") from None


def _decode_attr(kind: str, raw: Any) -> Any:
    payload = json.loads(raw)
    if kind == BP5_KIND_BOOL:
        return bool(payload)
    if kind == BP5_KIND_EMPTY_LIST:
        return []
    if kind == BP5_KIND_EMPTY_ARRAY:
        return np.empty((0,), dtype=np.dtype(payload["dtype"]))
    raise ValueError(f"unknown HydroForge BP5 attribute encoding {kind!r}")


def read_bp5_attrs(io: Any) -> dict[str, Any]:
    """Read every attribute of an open ADIOS2 IO into plain Python values."""

    out: dict[str, Any] = {}
    for name in io.AvailableAttributes():
        attr = io.InquireAttribute(name)
        if not attr:
            continue
        if attr.Type() == "string":
            values = list(attr.DataString())
            out[name] = (
                values[0] if bool(attr.SingleValue()) and len(values) == 1 else values
            )
        else:
            arr = np.asarray(attr.Data())
            out[name] = arr.item() if arr.size == 1 else arr
    for name in [key for key in out if key.endswith(BP5_ATTR_KIND_SUFFIX)]:
        kind = out.pop(name)
        target = name.removesuffix(BP5_ATTR_KIND_SUFFIX)
        if target in out:
            out[target] = _decode_attr(str(kind), out[target])
    return out


@dataclass(slots=True)
class BP5Store:
    """One BP5 store open for random access, and the views opened on it."""

    path: Path
    # Owns the native objects behind ``io`` and ``engine``.
    adios: Any
    io: Any
    engine: Any
    attrs: dict[str, Any]
    _views: dict[str | None, Container] = field(default_factory=dict)

    @classmethod
    def open(cls, path: Path) -> BP5Store:
        ab = _bindings()
        adios = ab.ADIOS()
        io = adios.DeclareIO("hf_bp5_read")
        io.SetEngine("BP5")
        # Read what is written so far, also while the writer is still open.
        io.SetParameters({"IgnoreActiveFlag": "true"})
        engine = io.Open(str(path), ab.Mode.ReadRandomAccess)
        return cls(path, adios, io, engine, read_bp5_attrs(io))

    def close(self) -> None:
        """Close the engine and remove the profile ADIOS2 leaves behind."""

        self.engine.Close()
        # ADIOS2 2.13 writes it for every reader; its parameters do not stop that.
        profile = f"/tmp/{self.path.name}_{os.getpid():x}_profiling.json"
        with suppress(OSError):
            os.unlink(profile)

    def names(self, attribute: str) -> tuple[str, ...]:
        """A list attribute; ADIOS2 returns a list of one name as the name."""

        value = self.attrs.get(attribute, ())
        return (value,) if isinstance(value, str) else tuple(value)

    def view(self, output: str | None) -> Container:
        """The view of one rank output, or of a construction input (``None``)."""

        if output not in self._views:
            self._views[output] = (
                BP5Input(self) if output is None else BP5Output(self, output)
            )
        return self._views[output]


_BP5_POOLS: WeakSet[BP5HandlePool] = WeakSet()
_BP5_POOLS_LOCK = RLock()


def _reset_bp5_pools_lock_after_fork() -> None:
    global _BP5_POOLS_LOCK
    _BP5_POOLS_LOCK = RLock()


def _close_bp5_pools_before_fork() -> None:
    with _BP5_POOLS_LOCK:
        pools = tuple(_BP5_POOLS)
    for pool in pools:
        try:
            pool.close()
        except BaseException:
            # A fork hook cannot propagate; the child must not inherit the handle.
            logger.exception("failed to close ADIOS2 BP5 read handles before fork")


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_close_bp5_pools_before_fork,
        after_in_child=_reset_bp5_pools_lock_after_fork,
    )
atexit.register(_close_bp5_pools_before_fork)


class BP5HandlePool:
    """Process-local bounded LRU cache of open BP5 stores."""

    def __init__(self, max_open: int = 8) -> None:
        self.max_open = max_open
        self._pid = os.getpid()
        self._stores: OrderedDict[Path, BP5Store] = OrderedDict()
        self._lock = RLock()
        with _BP5_POOLS_LOCK:
            _BP5_POOLS.add(self)

    def _reset_for_process(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            self._stores = OrderedDict()
            self._lock = RLock()
            self._pid = pid

    @contextmanager
    def acquire(self, path: Path) -> Iterator[BP5Store]:
        """Serialize use of one persistent process-local store."""

        self._reset_for_process()
        with self._lock:
            store = self._stores.pop(path, None)
            if store is None:
                store = BP5Store.open(path)
            self._stores[path] = store
            while len(self._stores) > self.max_open:
                _path, oldest = self._stores.popitem(last=False)
                oldest.close()
            yield store

    def close(self) -> None:
        """Close every store of the current process, idempotently."""

        self._reset_for_process()
        with self._lock:
            stores = tuple(self._stores.values())
            self._stores.clear()
            with cleanup_on_exit(
                "ADIOS2 BP5 read handles", tuple(store.close for store in stores)
            ):
                pass

    def __getstate__(self) -> dict[str, int]:
        return {"max_open": self.max_open}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(max_open=state["max_open"])

    def __del__(self) -> None:
        # A finalizer cannot raise; close() already released what it could.
        try:
            self.close()
        except Exception:
            pass


class BP5Variable:
    """Read view of one BP5 array with the NetCDF variable interface.

    A ``stepped`` array holds one record per step: its first axis is the step.
    Marked logical arrays read, and report their dtype, as booleans.
    """

    def __init__(
        self,
        container: Container,
        store: BP5Store,
        name: str,
        path: str,
        *,
        dimensions: tuple[str, ...],
        shape: tuple[int, ...],
        storage: np.dtype,
        attrs: Mapping[str, Any],
        stepped: bool = False,
    ) -> None:
        self._container = container
        self._store = store
        self.name = name
        self._path = path
        self.dimensions = dimensions
        self.shape = shape
        self.ndim = len(shape)
        self._storage = storage
        self._stepped = stepped
        variable = store.io.InquireVariable(path)
        # An operator decompresses a step's whole block for any part of it.
        self._compressed = bool(variable) and bool(variable.Operations())
        self._logical = attrs.get(LOGICAL_DTYPE_ATTR)
        self._attrs = {
            key: value for key, value in attrs.items() if key != LOGICAL_DTYPE_ATTR
        }
        self.dtype = (
            np.dtype(np.bool_) if self._logical == BOOL_LOGICAL_DTYPE else storage
        )

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str) -> Any:
        return self._attrs[name]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["_attrs"][name]
        except KeyError:
            raise AttributeError(name) from None

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, selection: Any) -> np.ndarray:
        selectors = normalize_selection(selection, self.shape, label="BP5")
        return decode_logical_array(
            read_orthogonal(self._read_box, selectors, chunk_shape=self._pieces()),
            logical_dtype=self._logical,
            storage_dtype=self._storage,
            name=self.name,
            format_label="ADIOS2",
        )

    def _read_box(self, selectors: tuple[Any, ...]) -> np.ndarray:
        """Read one slice and index tuple as one forward box."""

        box = forward_box(selectors, self.shape)
        # ADIOS2 fills a scalar through a one-element buffer.
        values = np.empty(box.counts or (1,), dtype=self._storage)
        # A box without elements may have no record at all in the store.
        if values.size:
            variable = self._store.io.InquireVariable(self._path)
            starts, counts = list(box.starts), list(box.counts)
            variable.SetStepSelection(
                (starts.pop(0), counts.pop(0)) if self._stepped else (0, 1)
            )
            if starts:
                variable.SetSelection((starts, counts))
            self._store.engine.Get(variable, values, _bindings().Mode.Sync)
        return box.finish(values.reshape(box.counts))

    def _pieces(self) -> tuple[int, ...]:
        """Extents worth reading in one piece: single steps, and row windows."""

        extents = tuple(
            max(1, extent if self._compressed else min(extent, _BLOCK_WINDOW))
            for extent in self.shape
        )
        return (1, *extents[1:]) if self._stepped else extents

    def chunking(self) -> str | tuple[int, ...]:
        # A compressed row is one chunk per step; a plain one reads in place.
        return self._pieces() if self._compressed else "contiguous"

    def group(self) -> Container:
        return self._container


class _BP5Strings(BP5Variable):
    """Fixed-width strings, stored as their raw bytes and read whole."""

    def _read_box(self, selectors: tuple[Any, ...]) -> np.ndarray:
        raw = b""
        if np.prod(self.shape):
            variable = self._store.io.InquireVariable(self._path)
            data = np.empty(variable.Shape(), dtype=np.uint8)
            variable.SetStepSelection((0, 1))
            variable.SetSelection(([0], [data.size]))
            self._store.engine.Get(variable, data, _bindings().Mode.Sync)
            raw = data.tobytes()
        values = np.frombuffer(raw, dtype=self.dtype).reshape(self.shape)
        return np.array(values[selectors])


class BP5Output:
    """Read view of one output of a BP5 rank store as a NetCDF dataset.

    It holds what the output's NetCDF file or Zarr subgroup holds, under the
    names those writers give: the output, ``time``, the point coordinate,
    ensemble members, axis indices and coordinates, and static variables.
    Its attributes are the store header and those of the output; the
    committed steps are the output's step count.
    """

    def __init__(self, store: BP5Store, output: str) -> None:
        if output not in store.names(BP5_VARIABLES_ATTR):
            raise KeyError(f"output {output!r} not found in the BP5 store")
        if not store.engine.Steps():
            raise ValueError("the BP5 store has no written step yet")
        self._store = store
        self.name = output
        self._prefix = prefix = f"{output}/"
        attrs = store.attrs
        data = store.io.InquireVariable(prefix + "data")
        time = store.io.InquireVariable(prefix + "time")
        steps = int(data.Steps()) if data else 0
        if steps != (int(time.Steps()) if time else 0):
            raise ValueError(
                f"BP5 output {output!r} has {steps} data steps but "
                f"{int(time.Steps()) if time else 0} time steps"
            )
        self._row_dimensions = store.names(prefix + "__dims")[1:]
        self._row_shape = tuple(
            int(extent) for extent in np.atleast_1d(attrs[prefix + "__dim_extents"])
        )
        # Arrays besides the output and ``time``: name -> (path, dimension, attributes).
        self._arrays = dict(self._recorded_arrays())
        self.statics = store.names(prefix + "__statics")
        self.variables = LazyMapping(
            (output, TIME_DIM, *self._arrays), lambda name: self._variable(name, steps)
        )
        self.groups: dict[str, Container] = {}
        long_name = str(attrs[prefix + "__long_name"])
        self._attrs = {
            **{
                key: value
                for key, value in attrs.items()
                if "/" not in key and key not in _STORAGE_ATTRS
            },
            COORDINATE_ATTR: attrs[prefix + COORDINATE_ATTR],
            COMMITTED_STEPS_ATTR: steps,
            "title": f"Time series for rank {attrs[RANK_ATTR]}: {long_name}",
            "original_variable_name": long_name,
            **self._output_attrs("time_aggregation"),
        }

    def _output_attrs(self, *names: str) -> dict[str, Any]:
        """The output's own attributes ``names`` that it records."""

        attrs, prefix = self._store.attrs, self._prefix
        return {
            name: attrs[f"{prefix}__{name}"]
            for name in names
            if f"{prefix}__{name}" in attrs
        }

    def _recorded_arrays(
        self,
    ) -> Iterator[tuple[str, tuple[str, str, dict[str, Any]]]]:
        """Every step-zero array the store holds; none exist before a step."""

        store, prefix = self._store, self._prefix
        attrs = store.attrs
        coordinate = attrs[prefix + COORDINATE_ATTR]
        candidates = [
            ("ensemble", "ensemble", "ensemble", {}),
            (coordinate, f"coord/{coordinate}", POINT_DIM, {}),
        ]
        candidates += [
            (
                name,
                f"axis/{name}",
                name,
                {"long_name": f"global logical index of {name}"},
            )
            for name in self._row_dimensions
        ]
        axis_coordinates = f"{prefix}axis_coord/"
        for key, dimension in attrs.items():
            if key.startswith(axis_coordinates) and key.endswith("/__dim"):
                name = key.removeprefix(axis_coordinates).removesuffix("/__dim")
                label = {"long_name": f"global logical index of each {dimension} cell"}
                candidates.append((name, f"axis_coord/{name}", dimension, label))
        for name in store.names(prefix + "__statics"):
            path = f"{prefix}static/{name}/"
            static_attrs = json.loads(attrs[path + "__attrs"])
            if path + LOGICAL_DTYPE_ATTR in attrs:
                static_attrs[LOGICAL_DTYPE_ATTR] = attrs[path + LOGICAL_DTYPE_ATTR]
            candidates.append(
                (name, f"static/{name}", attrs[path + "__dim"], static_attrs)
            )
        for name, path, dimension, array_attrs in candidates:
            # ADIOS2 records no array without elements; a declared coordinate
            # is still part of the output.
            if name and (name == coordinate or store.io.InquireVariable(prefix + path)):
                yield name, (prefix + path, dimension, array_attrs)

    def _variable(self, name: str, steps: int) -> BP5Variable:
        attrs, prefix = self._store.attrs, self._prefix
        if name == self.name:
            data_attrs = {
                COMPLETE_DATA_ATTR: "true",
                **self._output_attrs(
                    "description", "units", "actual_shape", "tensor_shape", "long_name"
                ),
            }
            if prefix + LOGICAL_DTYPE_ATTR in attrs:
                data_attrs[LOGICAL_DTYPE_ATTR] = attrs[prefix + LOGICAL_DTYPE_ATTR]
            return BP5Variable(
                self,
                self._store,
                name,
                prefix + "data",
                dimensions=(TIME_DIM, *self._row_dimensions),
                shape=(steps, *self._row_shape),
                storage=np.dtype(attrs[prefix + "__dtype"]),
                attrs=data_attrs,
                stepped=True,
            )
        if name == TIME_DIM:
            return BP5Variable(
                self,
                self._store,
                name,
                prefix + "time",
                dimensions=(TIME_DIM,),
                shape=(steps,),
                storage=np.dtype(np.float64),
                attrs={
                    "units": attrs[prefix + "__time_units"],
                    "calendar": attrs[prefix + "__time_calendar"],
                },
                stepped=True,
            )
        path, dimension, array_attrs = self._arrays[name]
        variable = self._store.io.InquireVariable(path)
        shape = tuple(int(size) for size in variable.Shape()) if variable else (0,)
        return BP5Variable(
            self,
            self._store,
            name,
            path,
            dimensions=(dimension,),
            shape=shape,
            storage=_numpy_dtype(variable) if variable else np.dtype(np.int64),
            attrs={**array_attrs, COMPLETE_DATA_ATTR: "true"},
        )

    @property
    def dimensions(self) -> dict[str, Dimension]:
        return store_dimensions(self.variables, {})

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str) -> Any:
        return self._attrs[name]


class BP5Input:
    """Read view of a BP5 construction input (checkpoint) as a NetCDF dataset."""

    def __init__(self, store: BP5Store) -> None:
        self._store = store
        # A store written by other tools records neither names nor dimensions.
        self.variables = LazyMapping(
            store.names(BP5_VARIABLES_ATTR) or sorted(store.io.AvailableVariables()),
            self._variable,
        )
        self.groups: dict[str, Container] = {}

    def _variable(self, name: str) -> BP5Variable:
        store, attrs = self._store, self._store.attrs
        array_attrs = {
            key: attrs[f"{name}/{key}"]
            for key in (COMPLETE_DATA_ATTR, LOGICAL_DTYPE_ATTR)
            if f"{name}/{key}" in attrs
        }
        if f"{name}/{BP5_STRING_ATTR}" in attrs:
            recorded = json.loads(attrs[f"{name}/{BP5_STRING_ATTR}"])
            view, shape = _BP5Strings, tuple(recorded["shape"])
            storage = np.dtype(recorded["dtype"])
        else:
            variable = store.io.InquireVariable(name)
            view, shape = BP5Variable, tuple(int(size) for size in variable.Shape())
            storage = _numpy_dtype(variable)
        return view(
            self,
            store,
            name,
            name,
            dimensions=store.names(f"{name}/__dims")
            or tuple(f"{name}_dim{axis}" for axis in range(len(shape))),
            shape=shape,
            storage=storage,
            attrs=array_attrs,
        )

    @property
    def dimensions(self) -> dict[str, Dimension]:
        return store_dimensions(
            self.variables,
            json.loads(self._store.attrs.get(BP5_DIMENSIONS_ATTR, "{}")),
        )

    def ncattrs(self) -> list[str]:
        return [
            key
            for key in self._store.attrs
            if "/" not in key and key not in _STORAGE_ATTRS
        ]

    def getncattr(self, name: str) -> Any:
        return self._store.attrs[name]


class BP5Sources(StoreSources):
    """Captured BP5 stores, viewed as the rank output ``output`` or as inputs."""

    def __init__(
        self,
        identities: Mapping[Path, StoreIdentity | None],
        *,
        label: str,
        output: str | None = None,
        max_open: int = 8,
    ) -> None:
        super().__init__(identities, label=label, output=output, max_open=max_open)
        self._output = output
        self._pool = BP5HandlePool(max_open)

    def _capture(self, path: Path) -> StoreIdentity:
        return StoreIdentity.capture(
            path, sorted(entry.name for entry in path.iterdir() if entry.is_file())
        )

    @contextmanager
    def _open(self, path: Path) -> Iterator[Container]:
        with self._pool.acquire(path) as store:
            yield store.view(self._output)

    def close(self) -> None:
        self._pool.close()


__all__ = [
    "BP5HandlePool",
    "BP5Input",
    "BP5Output",
    "BP5Sources",
    "BP5Store",
    "BP5Variable",
    "read_bp5_attrs",
]
