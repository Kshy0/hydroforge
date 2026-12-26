# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""File identities, read handles and views, and atomic publication."""

from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import stat
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any, Protocol, Self
from weakref import WeakSet

from netCDF4 import Dataset

from hydroforge.core.errors import ResourceCleanupError, cleanup_on_exit
from hydroforge.io.netcdf.options import ensure_hdf5_plugins

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FileIdentity:
    """Device, inode, size and modification time of one validated file.

    A directory has size 0 here: what a file system reports for one says
    nothing about its entries, and Lustre on ZFS changes it seconds after the
    directory was made.
    """

    device: int
    inode: int
    size: int
    mtime_ns: int

    @classmethod
    def capture(cls, path: Path) -> Self:
        status = path.stat()
        return cls(
            device=status.st_dev,
            inode=status.st_ino,
            size=0 if stat.S_ISDIR(status.st_mode) else status.st_size,
            mtime_ns=status.st_mtime_ns,
        )

    def verify(self, path: Path, *, label: str) -> None:
        """Raise ``RuntimeError`` when ``path`` no longer is the captured file."""

        try:
            observed = type(self).capture(path)
        except OSError as error:
            raise RuntimeError(
                f"{label} {str(path)!r} changed after validation"
            ) from error
        if observed != self:
            raise RuntimeError(f"{label} {str(path)!r} changed after validation")


_HANDLE_POOLS: WeakSet[_NetCDFHandlePool] = WeakSet()
_HANDLE_POOLS_LOCK = RLock()
_HDF5_LOCK = RLock()


def _reset_hdf5_lock_after_fork() -> None:
    global _HDF5_LOCK
    _HDF5_LOCK = RLock()


def _close_handle_pools_before_fork() -> None:
    """Prevent native NetCDF/HDF5 handles from crossing a process fork."""

    with _HANDLE_POOLS_LOCK:
        pools = tuple(_HANDLE_POOLS)
    for pool in pools:
        try:
            pool.close()
        except BaseException:
            # ``close`` clears ownership before reporting cleanup failures.
            # A fork hook cannot safely propagate such an exception.
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_close_handle_pools_before_fork,
        after_in_child=_reset_hdf5_lock_after_fork,
    )


def _close_if_open(dataset: Dataset) -> None:
    if dataset.isopen():
        dataset.close()


class _NetCDFHandlePool:
    """Bounded lazy NetCDF read-handle cache owned by exactly one process.

    Handles are opened only on the first read.  A pool copied into a
    DataLoader worker never reuses a handle created by its parent process,
    and spawn/forkserver pickling drops all live native resources.
    """

    def __init__(self, max_open_files: int = 8) -> None:
        if type(max_open_files) is not int or max_open_files < 1:
            raise ValueError("max_open_files must be a positive exact int")
        self.max_open_files = max_open_files
        self._pid = os.getpid()
        self._handles: OrderedDict[Path, Dataset] = OrderedDict()
        self._lock = RLock()
        with _HANDLE_POOLS_LOCK:
            _HANDLE_POOLS.add(self)

    def _reset_for_process(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        # Native HDF5 state inherited across fork must never be used in the
        # child.  Runtime pools are normally empty before workers start; clear
        # defensively if a caller did perform an earlier main-process read.
        self._handles = OrderedDict()
        self._lock = RLock()
        self._pid = pid

    def _open_locked(self, path: str | Path) -> Dataset:
        """Return one live handle while the process-local lock is held."""

        canonical = Path(path).absolute()
        dataset = self._handles.pop(canonical, None)
        if dataset is not None and dataset.isopen():
            self._handles[canonical] = dataset
            return dataset
        ensure_hdf5_plugins()
        dataset = Dataset(canonical, "r")
        self._handles[canonical] = dataset
        while len(self._handles) > self.max_open_files:
            _old_path, old_dataset = self._handles.popitem(last=False)
            old_dataset.close()
        return dataset

    @contextmanager
    def acquire(self, path: str | Path) -> Iterator[Dataset]:
        """Serialize use of one persistent process-local read handle."""

        self._reset_for_process()
        with _HDF5_LOCK, self._lock:
            yield self._open_locked(path)

    def close(self) -> None:
        """Close all handles owned by the current process, idempotently."""

        self._reset_for_process()
        with _HDF5_LOCK, self._lock:
            handles = tuple(self._handles.values())
            self._handles.clear()
            with cleanup_on_exit(
                "NetCDF read handles",
                tuple(partial(_close_if_open, dataset) for dataset in handles),
            ):
                pass

    def __getstate__(self) -> dict[str, int]:
        return {"max_open_files": self.max_open_files}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(max_open_files=state["max_open_files"])

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


class ContainerVariable(Protocol):
    """The ``netCDF4.Variable`` interface the dataset read path uses.

    Reads decode as netCDF4 decodes them; attributes also read as Python
    attributes.  Implemented by netCDF4 and by the Zarr and BP5 read views
    (:class:`~hydroforge.io.zarr.read.ZarrVariable`,
    :class:`~hydroforge.io.adios2.read.BP5Variable`).
    """

    name: str
    dimensions: tuple[str, ...]
    shape: tuple[int, ...]
    ndim: int
    dtype: Any

    def ncattrs(self) -> list[str]: ...

    def getncattr(self, name: str) -> Any: ...

    def chunking(self) -> str | Sequence[int]: ...

    def group(self) -> Container: ...

    def __len__(self) -> int: ...

    def __getitem__(self, selection: Any) -> Any: ...


class Container(Protocol):
    """The ``netCDF4.Dataset`` (or group) interface the dataset read path uses.

    ``dimensions`` maps each name to an object with its ``size``.
    """

    dimensions: Mapping[str, Any]
    variables: Mapping[str, ContainerVariable]
    groups: Mapping[str, Container]

    def ncattrs(self) -> list[str]: ...

    def getncattr(self, name: str) -> Any: ...


class Sources(Protocol):
    """Read access to one declared source set.

    :class:`SourceFiles` for NetCDF files, :class:`StoreSources` for Zarr and
    BP5 stores.
    """

    identities: Mapping[Any, Any]

    def verify(self, path: Any) -> None: ...

    def open_container(self, path: Any) -> AbstractContextManager[Container]: ...

    def close(self) -> None: ...


class Inspection(Protocol):
    """Construction-time access to the sources one declaration reads.

    :class:`FileInspection` for NetCDF files, :class:`StoreInspection` for
    stores; ``open`` checks the identity of one source around its use, and
    ``files`` freezes the inspected set.
    """

    label: str
    identities: Mapping[Any, Any]

    def open(self, path: Any) -> AbstractContextManager[Any]: ...

    def open_container(self, path: Any) -> AbstractContextManager[Container]: ...

    def files(self) -> Sources: ...


def variable_container(
    dataset: Container, variable: str, *, group: str | None = None
) -> Container:
    """The container of ``dataset`` that holds ``variable``.

    That is ``group`` when given, else ``dataset`` itself, or its group named
    after the variable as rank-bundle files and Zarr rank stores lay out their
    outputs.
    """

    if group is not None:
        container = dataset
        for part in filter(None, group.split("/")):
            if part not in container.groups:
                raise KeyError(f"group {group!r} not found")
            container = container.groups[part]
        return container
    if variable not in dataset.variables and variable in dataset.groups:
        nested = dataset.groups[variable]
        if variable in nested.variables:
            return nested
    return dataset


class LazyMapping(Mapping):
    """Named members of a store view, each opened on first access."""

    def __init__(self, names: Iterable[str], open_member: Callable[[str], Any]) -> None:
        self._names = dict.fromkeys(names)
        self._open = open_member
        self._opened: dict[str, Any] = {}

    def __getitem__(self, name: str) -> Any:
        if name not in self._opened:
            if name not in self._names:
                raise KeyError(name)
            self._opened[name] = self._open(name)
        return self._opened[name]

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


@dataclass(frozen=True, slots=True)
class Dimension:
    """One named extent of a store view."""

    name: str
    size: int


def store_dimensions(
    variables: Mapping[str, ContainerVariable], declared: Mapping[str, int]
) -> dict[str, Dimension]:
    """The dimensions a store declares and its variables span.

    Stores only label the axes of each array, so one name could carry two
    lengths; that is an error here as it is impossible in a NetCDF file.
    """

    sizes = {str(name): int(size) for name, size in declared.items()}
    for variable in variables.values():
        for name, size in zip(variable.dimensions, variable.shape, strict=True):
            if sizes.setdefault(name, size) != size:
                raise ValueError(
                    f"dimension {name!r} has length {size} in {variable.name!r}, "
                    f"which already has length {sizes[name]}"
                )
    return {name: Dimension(name, size) for name, size in sizes.items()}


class FileInspection:
    """Construction-time identity capture of the files one declaration reads.

    The first use of a path captures its identity; every later use, and the end
    of each use, verifies that the path is still that file.
    """

    def __init__(self, *, label: str) -> None:
        self.label = label
        self.identities: dict[Path, FileIdentity] = {}

    @contextmanager
    def open(self, path: str | Path) -> Iterator[Path]:
        """Yield the absolute path of one file checked on both sides of its use."""

        canonical = Path(path).absolute()
        identity = self.identities.get(canonical)
        if identity is None:
            identity = self.identities[canonical] = FileIdentity.capture(canonical)
        else:
            identity.verify(canonical, label=self.label)
        yield canonical
        identity.verify(canonical, label=self.label)

    @contextmanager
    def open_netcdf(self, path: str | Path) -> Iterator[Dataset]:
        """Yield one inspected NetCDF file opened read-only for this use."""

        with self.open(path) as canonical:
            ensure_hdf5_plugins()
            with Dataset(canonical, "r") as dataset:
                yield dataset

    # Datasets open files through this format-neutral name.
    open_container = open_netcdf

    def files(self) -> SourceFiles:
        """Verify every inspected identity once more and freeze the file set."""

        for path, identity in self.identities.items():
            identity.verify(path, label=self.label)
        return SourceFiles(self.identities, label=self.label)


class SourceFiles:
    """Captured identities of one declared file set and its NetCDF read handles.

    Every read checks the file identity before and after using a pooled,
    process-local handle.  Pickling keeps only the identities; the receiving
    process opens its own handles on first use.
    """

    def __init__(
        self,
        identities: Mapping[Path, FileIdentity],
        *,
        label: str,
        max_open: int = 8,
    ) -> None:
        self.identities = MappingProxyType(dict(identities))
        self.label = label
        self._handles = _NetCDFHandlePool(max_open)

    @classmethod
    def inspect(cls, *, label: str) -> FileInspection:
        """Start a construction-time inspection whose result is ``files()``."""

        return FileInspection(label=label)

    @classmethod
    def capture(
        cls,
        paths: Iterable[Path],
        *,
        label: str,
        max_open: int = 8,
    ) -> Self:
        """Capture the identity of each absolute path now."""

        return cls(
            {path: FileIdentity.capture(path) for path in paths},
            label=label,
            max_open=max_open,
        )

    def checked(self, path: str | Path) -> Path:
        """Return the absolute path after confirming its captured identity."""

        canonical = Path(path).absolute()
        self.identities[canonical].verify(canonical, label=self.label)
        return canonical

    def verify(self, path: str | Path) -> None:
        self.checked(path)

    @contextmanager
    def open_netcdf(self, path: str | Path) -> Iterator[Dataset]:
        """Yield a pooled read handle of one captured file, checked on both sides."""

        canonical = self.checked(path)
        with self._handles.acquire(canonical) as dataset:
            yield dataset
        self.verify(canonical)

    open_container = open_netcdf

    def close(self) -> None:
        """Close this process's handles; later reads reopen them lazily."""

        self._handles.close()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "identities": dict(self.identities),
            "label": self.label,
            "max_open": self._handles.max_open_files,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            state["identities"],
            label=state["label"],
            max_open=state["max_open"],
        )


def fsync_file(path: str | Path) -> None:
    """Flush one closed or externally written file's data to stable storage."""

    # Windows _commit requires a writable file descriptor.
    descriptor = os.open(path, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_directory(path: str | Path) -> None:
    """Make directory entries durable where Python can open directories."""

    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


# Flushes in flight at once; they wait on storage, not on a core.  Sixty small
# files on a Lustre disk took 14.8 s one by one, 1.2 s with 16 and 0.9 s with 32.
_FSYNC_THREADS = 32


def fsync_paths(paths: Iterable[Path]) -> None:
    """Flush files and directory entries, several at a time and in no order.

    A network file system may take most of a second for each flush however
    little was written, and the flushes of separate files overlap.  Every
    path is attempted before a failure is raised; several failures arrive
    together in a :class:`ResourceCleanupError`.
    """

    flushes = [
        partial(fsync_directory if path.is_dir() else fsync_file, path)
        for path in paths
    ]
    if len(flushes) > 1:
        try:
            with ThreadPoolExecutor(min(_FSYNC_THREADS, len(flushes))) as executor:
                flushes = [executor.submit(flush).result for flush in flushes]
        except RuntimeError:
            # Too late in interpreter exit to start a thread.
            pass
    with cleanup_on_exit("unsynced files", flushes):
        pass


# Filesystems shared over a network: per-batch syncs and metadata cost the
# most there, and a node-local staging directory (OutputConfig.staging_dir)
# avoids them.
SHARED_FILESYSTEMS = frozenset(
    {
        "lustre",
        "nfs",
        "nfs4",
        "gpfs",
        "beegfs",
        "cifs",
        "smb3",
        "ceph",
        "fuse.glusterfs",
        "panfs",
        "wekafs",
    }
)


_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


def filesystem_type(path: str | Path, mounts: str | None = None) -> str | None:
    """The type of the filesystem holding ``path`` (Linux mount table), or
    ``None`` where it cannot be read.

    ``path`` need not exist: its deepest existing ancestor decides.
    ``mounts`` replaces the text of ``/proc/self/mounts``.
    """

    if mounts is None:
        try:
            mounts = Path("/proc/self/mounts").read_text()
        except OSError:
            return None
    probe = Path(path).expanduser().absolute()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    target = str(probe.resolve())
    best, kind = -1, None
    for line in mounts.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        # The kernel octal-escapes space, tab, newline and backslash.
        point = _MOUNT_ESCAPE.sub(lambda match: chr(int(match[1], 8)), fields[1])
        prefix = point.rstrip("/") + "/"
        # ">=": a later mount on the same point (autofs, then the filesystem
        # it mounts) hides the earlier one.
        if (target == point or target.startswith(prefix)) and len(point) >= best:
            best, kind = len(point), fields[2]
    return kind


def output_staging_dir(
    output_dir: str | Path, mounts: str | None = None
) -> Path | None:
    """A staging directory for ``OutputConfig.staging_dir``, or ``None``.

    The node's temporary directory (``tempfile.gettempdir()``) when
    ``output_dir`` lies on a shared network filesystem (Lustre, NFS, GPFS,
    ...) and the temporary directory is a local disk; ``None`` (write into
    ``output_dir`` directly) otherwise, including a temporary directory that
    is itself shared or in memory (tmpfs) and systems without a readable
    mount table.
    """

    if filesystem_type(output_dir, mounts) not in SHARED_FILESYSTEMS:
        return None
    local = Path(tempfile.gettempdir())
    kind = filesystem_type(local, mounts)
    if kind is None or kind == "tmpfs" or kind in SHARED_FILESYSTEMS:
        return None
    return local


def publish_file(temporary: Path, target: Path) -> None:
    """Durably replace ``target`` with the closed file ``temporary`` beside it.

    An existing target's permissions carry over.  File data is synced before
    the rename; the directory entry is additionally synced on POSIX, where
    Python supports opening directory descriptors.
    """

    try:
        existing_mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        existing_mode = None
    if existing_mode is not None:
        os.chmod(temporary, existing_mode)
    fsync_file(temporary)
    temporary.replace(target)
    fsync_directory(target.parent)


@contextmanager
def atomic_output_path(
    file_path: str | Path,
    *,
    preserve_suffix: bool = False,
) -> Iterator[Path]:
    """Yield a same-directory temporary path and publish it on success.

    ``preserve_suffix`` keeps the target suffix at the end of the temporary
    name for writers that select their container format from the filename.
    """

    target = Path(file_path)
    # tempfile.NamedTemporaryFile hard-codes 0600.  Create the unpredictable,
    # same-directory name ourselves with mode 0666 so the process umask governs
    # permissions of newly published artifacts.
    temporary = None
    for _ in range(100):
        token = secrets.token_hex(8)
        if preserve_suffix and target.suffix:
            stem = target.name[: -len(target.suffix)]
            temporary_name = f".{stem}.{token}.tmp{target.suffix}"
        else:
            temporary_name = f".{target.name}.{token}.tmp"
        candidate = target.parent / temporary_name
        try:
            descriptor = os.open(
                candidate,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o666,
            )
        except FileExistsError:
            continue
        else:
            os.close(descriptor)
            temporary = candidate
            break
    if temporary is None:
        raise FileExistsError(f"could not allocate a temporary output beside {target}")
    try:
        yield temporary
        # Writers using this primitive (including netCDF/HDF5) have closed the
        # temporary when control returns here.
        publish_file(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class StoreIdentity:
    """Identity of a directory-backed store (Zarr v3 or ADIOS2 BP5).

    Captures the root directory stat alongside sentinel metadata files
    (e.g. ``zarr.json`` or ``md.idx``/``md.0``) so readers detect external
    replacements or mutations between inspection and read.
    """

    root: FileIdentity
    sentinels: tuple[tuple[str, FileIdentity], ...]

    @classmethod
    def capture(cls, path: Path, sentinel_names: Sequence[str]) -> Self:
        root = FileIdentity.capture(path)
        entries: list[tuple[str, FileIdentity]] = []
        for relative in sentinel_names:
            candidate = path / relative
            if candidate.exists():
                entries.append((relative, FileIdentity.capture(candidate)))
        return cls(root=root, sentinels=tuple(entries))

    @property
    def size(self) -> int:
        """Bytes of the captured metadata files."""

        return sum(identity.size for _name, identity in self.sentinels)

    @property
    def mtime_ns(self) -> int:
        """When the store was last created, extended or committed to."""

        return max(
            identity.mtime_ns
            for identity in (self.root, *(found for _name, found in self.sentinels))
        )

    def verify(self, path: Path, *, label: str) -> None:
        self.root.verify(path, label=label)
        for relative, identity in self.sentinels:
            identity.verify(path / relative, label=label)


class StoreSources:
    """Captured identities of one declared set of stores and their open views.

    The :class:`SourceFiles` of directory stores.  A subclass captures the
    identity of one location (``None`` for a remote store, which has none) and
    opens its :class:`Container` view.  Pickling keeps only the constructor
    arguments; the receiving process opens its own stores on first use.
    """

    def __init__(
        self,
        identities: Mapping[Any, StoreIdentity | None],
        *,
        label: str,
        **options: Any,
    ) -> None:
        self.identities = dict(identities)
        self.label = label
        self._options = options

    def _capture(self, path: Any) -> StoreIdentity | None:
        raise NotImplementedError

    def _open(self, path: Any) -> AbstractContextManager[Container]:
        raise NotImplementedError

    @classmethod
    def inspect(cls, *, label: str, **options: Any) -> StoreInspection:
        """Start a construction-time inspection whose result is ``files()``."""

        return StoreInspection(cls({}, label=label, **options))

    @classmethod
    def capture(cls, paths: Iterable[Any], *, label: str, **options: Any) -> Self:
        """Capture the identity of each location now."""

        sources = cls({}, label=label, **options)
        sources.identities = {path: sources._capture(path) for path in paths}
        return sources

    def verify(self, path: Any) -> None:
        identity = self.identities[path]
        if identity is not None:
            identity.verify(path, label=self.label)

    @contextmanager
    def open_container(self, path: Any) -> Iterator[Container]:
        """Yield the view of one captured store, checked on both sides."""

        self.verify(path)
        with self._open(path) as container:
            yield container
        self.verify(path)

    def close(self) -> None:
        """Release this process's open stores; later reads reopen them."""

    def __getstate__(self) -> dict[str, Any]:
        return {"identities": self.identities, "label": self.label, **self._options}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(**state)


class StoreInspection:
    """Construction-time identity capture of the stores one declaration reads.

    The :class:`FileInspection` of directory stores.
    """

    def __init__(self, sources: StoreSources) -> None:
        self._sources = sources
        self.label = sources.label
        self.identities = sources.identities

    @contextmanager
    def open(self, path: Any) -> Iterator[Any]:
        """Yield the location of one store checked on both sides of its use."""

        if path not in self.identities:
            self.identities[path] = self._sources._capture(path)
        self._sources.verify(path)
        yield path
        self._sources.verify(path)

    @contextmanager
    def open_container(self, path: Any) -> Iterator[Container]:
        with self.open(path), self._sources._open(path) as container:
            yield container

    def files(self) -> StoreSources:
        """Verify every inspected identity once more and freeze the store set."""

        for path in self.identities:
            self._sources.verify(path)
        self._sources.close()
        return self._sources


def tree_paths(directory: Path) -> Iterator[Path]:
    """Yield ``directory`` and every directory and regular file beneath it."""

    for dirpath, _dirnames, filenames in os.walk(directory):
        current = Path(dirpath)
        yield current
        for name in filenames:
            candidate = current / name
            if candidate.is_file() and not candidate.is_symlink():
                yield candidate


def fsync_tree(directory: Path) -> None:
    """Flush every regular file and directory entry beneath ``directory``."""

    fsync_paths(tree_paths(directory))


def remove_path(path: Path) -> None:
    """Remove a file, symlink or directory tree at ``path`` if one exists."""

    if not os.path.lexists(path):
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def replace_directory(source: Path, target: Path) -> None:
    """Replace the directory ``target`` (which may hold files) by ``source``.

    POSIX cannot rename over a non-empty directory, so an existing target
    first moves aside to ``.{name}.{token}.backup`` and ``source`` then takes
    its name: a crash between the two renames leaves no ``target``, and the
    previous tree only under that backup name.  A failure after the first
    rename restores the backup.  A ``source`` on another filesystem is
    copied and synced beside ``target`` before anything moves; the existing
    target's permissions carry over.
    """

    source = Path(source)
    target = Path(target)
    if not os.path.lexists(source):
        raise FileNotFoundError(f"source directory does not exist: {source}")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target) and source.resolve() == target.resolve():
        return

    existing_mode: int | None = None
    if os.path.lexists(target) and not target.is_symlink():
        try:
            existing_mode = stat.S_IMODE(target.stat().st_mode) | stat.S_IRWXU
        except OSError:
            existing_mode = None

    same_device = source.stat().st_dev == parent.stat().st_dev
    staged_copy: Path | None = None
    effective_source = source
    if not same_device:
        staged_copy = parent / f".{target.name}.{secrets.token_hex(8)}.stage"
        shutil.copytree(source, staged_copy, symlinks=True)
        fsync_tree(staged_copy)
        effective_source = staged_copy

    if existing_mode is not None and not effective_source.is_symlink():
        try:
            os.chmod(effective_source, existing_mode)
        except OSError:
            pass

    backup: Path | None = None
    try:
        if os.path.lexists(target):
            backup = parent / f".{target.name}.{secrets.token_hex(8)}.backup"
            os.replace(target, backup)
        os.replace(effective_source, target)
        fsync_directory(parent)
    except BaseException as primary:
        failures: list[BaseException] = []
        if staged_copy is not None and os.path.lexists(staged_copy):
            shutil.rmtree(staged_copy, ignore_errors=True)
        if backup is not None and os.path.lexists(backup):
            try:
                remove_path(target)
                os.replace(backup, target)
                fsync_directory(parent)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise ResourceCleanupError(
                f"directory replacement rollback for {target}",
                (primary, *failures),
            ) from primary
        raise

    if staged_copy is not None:
        shutil.rmtree(source, ignore_errors=True)
    if backup is not None:
        try:
            remove_path(backup)
        except OSError as exc:
            logger.warning(
                "failed to remove replaced directory backup %s: %s", backup, exc
            )


@contextmanager
def atomic_output_directory(target: Path) -> Iterator[Path]:
    """Yield a path beside ``target`` for a new store and publish it on success.

    The :func:`atomic_output_path` of directory stores; the new store takes
    the final name of ``target`` inside a hidden staging directory.
    """

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        store = staging / target.name
        yield store
        fsync_tree(store)
        replace_directory(store, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def atomic_write_text(
    file_path: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
) -> None:
    """Durably write and atomically publish one text artifact."""

    with atomic_output_path(file_path) as temporary:
        temporary.write_text(content, encoding=encoding)
