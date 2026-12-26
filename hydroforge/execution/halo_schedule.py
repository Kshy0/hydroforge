# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Halo scheduling of one recorded program.

Kernels never communicate: they read ghost rows from their fields like any
other row. The schedule records the exchanges (:mod:`hydroforge.parallel.halo`)
that make those rows current, from what kernels declare and the write sets
the recording sees. Every field the halo exchanges is, at each point of a
recording, either *current* within a depth (its ghost rows within that many
rows of the owned ones hold their owners' values: mirrored here, and nothing
recorded since wrote it) or *dirty* (anything else, the state at the start
of a recording):

- a kernel declaring ``halo={"h": r}`` finds ``h`` mirrored before it unless
  ``h`` is current within the rows ``r`` reaches (a mirror carries the ghost
  rows within its reader's distance). An exchange costs far more than one
  more field in it, so ``h`` joins the latest mirror recorded since ``h`` was
  last written that has room; otherwise what the call needs is mirrored
  together before it;
- a kernel declaring ``contributes=("s",)`` adds to rows of ``s`` other
  ranks own (its ghost rows): before anything but a contributor reads or
  writes ``s``, the contributions are summed into their owners (an
  accumulate, zeroing the ghost rows), and a ``halo`` reader gets a mirror
  of the sums after that. Before a contribution the ghost rows of ``s``
  must be zero: when they hold anything else (copies a mirror wrote) they
  are zeroed, by the next sum recorded once a reader used the copies, or
  by a zeroing of their own. Programs end with every contribution summed.

A loop body (fixed or adaptive physics) runs after itself. A field a
declared reader finds before anything in the loop wrote it is assumed
current at the body's entry. When the body leaves it current the loop
mirrors it once, before its first iteration (:class:`LoopHalo`). When the
body leaves it dirty, a mirror the body records before that reader carries
it, or one put there: once per iteration either way, and nothing before the
loop. (Ghost rows are current for declared readers only: anything else, a
reduction or an expression over a field, covers the owned rows.) Ghost rows
of what the body contributes to are likewise assumed zero at its entry (the
loop zeroes them before it runs) and left so.

Every decision depends on declarations, recorded write sets and the plan
(the same on every rank), never on data, so ranks record the same
exchanges in the same order.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from hydroforge.execution.binding import (
    Storage,
    halo_contributions,
    halo_reads,
    storage_of,
)
from hydroforge.parallel.halo import FieldLayout, covers, deeper


def _deepened(layout: FieldLayout, other: FieldLayout) -> FieldLayout:
    """One field's layout carrying the ghost rows of both."""

    return replace(layout, depth=deeper(layout.depth, other.depth))


@dataclass
class _Entry:
    """A field whose ghost rows are current within ``layout``'s depth since
    ``index`` operators were recorded."""

    tensor: torch.Tensor
    layout: FieldLayout
    index: int


@dataclass(eq=False)
class _Mirror:
    """A mirror of this program: its place among the recorded operators and
    its fields."""

    index: int
    fields: dict[int, tuple[torch.Tensor, FieldLayout]]


@dataclass(eq=False)
class _Ghosts:
    """The ghost rows of a field some kernel contributes to
    (``KernelSpec.contributes``): ``zero``, ``partial`` (contributions not
    yet summed into their owners) or ``copied`` (anything else: owners'
    values a mirror wrote, or unknown); ``read``: read since."""

    tensor: torch.Tensor
    state: str
    read: bool = False


class HaloSchedule:
    """The halo states of one recorder (see the module documentation)."""

    def __init__(self, recorder: Any) -> None:
        # The recorder owns this schedule; it must release recorded tensors
        # without waiting for cyclic garbage collection.
        self.recorder = weakref.proxy(recorder)
        self.entries: dict[int, _Entry] = {}
        self.mirrors: list[_Mirror] = []
        # Whether this recording exchanges: the same on every rank, also on
        # one without messages, which records no operator for it.
        self.exchanges = False
        self.busy = False
        # A loop body: fields first met by a declared reader are assumed
        # current at entry (the module documentation); ``clobbered`` holds
        # the storages the loop's other programs write.
        self.carried = getattr(recorder, "scope_kind", None) in (
            "fixed",
            "adaptive physics",
        )
        self.clobbered: frozenset[Storage] = frozenset()
        # Their entries: the depth every reader needs before the first write,
        # and where the first reader was recorded.
        self.assumed: dict[int, _Entry] = {}
        # Ghost rows of fields exchanged or contributed to here (by storage);
        # the storages kernels contribute to; in a loop body, those whose
        # ghost rows are assumed zero at entry.
        self.ghosts: dict[Storage, _Ghosts] = {}
        self.contributed: set[Storage] = set()
        self.zeroed: dict[Storage, torch.Tensor] = {}
        # The last of the first ``scanned`` recorded operators writing each
        # storage. Mirrors do not count: they only make ghost rows current.
        self.written: dict[Storage, int] = {}
        self.scanned = 0
        # Those an operator other than a kernel wrote, maybe in ghost rows
        # too (kernels write owned rows, and contributions).
        self.unknown: set[Storage] = set()

    # ------------------------------------------------------------------ #
    @property
    def runtime(self) -> Any:
        return getattr(self.recorder.execution, "runtime", None)

    @property
    def halo(self) -> Any:
        return getattr(self.runtime, "halo", None)

    def _entry(self, tensor: torch.Tensor) -> _Entry | None:
        """The entry of ``tensor``: none once a later operator wrote its
        storage (then it is dirty)."""

        entry = self.entries.get(id(tensor))
        if entry is None or entry.tensor is not tensor:
            return None
        if self._last_write(tensor) >= entry.index:
            del self.entries[id(tensor)]
            return None
        return entry

    def _last_write(self, tensor: torch.Tensor) -> int:
        """The last recorded operator writing the storage of ``tensor`` (-1:
        none)."""

        self._scan()
        return self.written.get(storage_of(tensor), -1)

    def _scan(self) -> None:
        operators = self.recorder.operators
        for index in range(self.scanned, len(operators)):
            storages = written_storages(operators[index : index + 1])
            self.written.update(dict.fromkeys(storages, index))
            if getattr(operators[index], "call", None) is None:
                self.unknown |= storages
        self.scanned = len(operators)

    def _set(self, tensor: torch.Tensor, layout: FieldLayout) -> _Entry:
        entry = _Entry(tensor, layout, len(self.recorder.operators))
        self.entries[id(tensor)] = entry
        return entry

    def _assume(self, tensor: torch.Tensor, layout: FieldLayout) -> _Entry | None:
        """In a loop body, a field nothing in the loop wrote yet is current
        at entry within the depth of ``layout``."""

        if (
            not self.carried
            or storage_of(tensor) in self.clobbered
            or self._last_write(tensor) >= 0
        ):
            return None
        entry = self.assumed[id(tensor)] = self._set(tensor, layout)
        return entry

    @property
    def entry(self) -> LoopHalo:
        """What the loop does before its first iteration (nothing outside a
        halo)."""

        if self.halo is None:
            return LoopHalo()
        return LoopHalo(
            [(entry.tensor, entry.layout) for entry in self.assumed.values()],
            tuple(self.zeroed.values()),
        )

    def _record(self, function, *args, **kwargs) -> None:
        """Record framework exchanges without scheduling them again."""

        self.exchanges = self.exchanges or any(self.halo.plan.neighbours)
        self.busy, busy = True, self.busy
        try:
            function(*args, **kwargs)
        finally:
            self.busy = busy

    # ------------------------------------------------------------------ #
    def mirror(self, needed: Sequence[tuple[torch.Tensor, FieldLayout]]) -> None:
        """Make fields current within the depths of their layouts: in the
        latest mirror recorded since they were last written, or a new one."""

        left = self._join(
            needed, lambda mirror, tensor: mirror.index > self._last_write(tensor)
        )
        self._mirror_at(None, left)
        for tensor, layout in needed:
            self._set(tensor, layout)
            self._ghost(tensor, "copied")

    def _join(
        self,
        needed: Sequence[tuple[torch.Tensor, FieldLayout]],
        serves: Callable[[_Mirror, torch.Tensor], bool],
    ) -> list[tuple[torch.Tensor, FieldLayout]]:
        """Add each field to a recorded mirror that ``serves`` it and has
        room; returns those without one."""

        left = []
        grown: dict[_Mirror, dict] = {}
        for tensor, layout in needed:
            # A mirror holding the field already (less deep), then the latest.
            for mirror in sorted(
                reversed(self.mirrors), key=lambda m: id(tensor) not in m.fields
            ):
                if not serves(mirror, tensor):
                    continue
                fields = dict(grown.get(mirror, mirror.fields))
                held = fields.get(id(tensor))
                fields[id(tensor)] = (
                    tensor,
                    layout if held is None else _deepened(layout, held[1]),
                )
                if self.halo.fits(*zip(*fields.values())):
                    grown[mirror] = fields
                    break
            else:
                left.append((tensor, layout))
        for mirror, fields in grown.items():
            mirror.fields = fields
            operator = self._exchange(fields)
            if operator is not None:
                self.recorder.operators[mirror.index] = operator
        return left

    def _mirror_at(
        self, index: int | None, needed: Sequence[tuple[torch.Tensor, FieldLayout]]
    ) -> None:
        """New mirrors of ``needed`` in front of operator ``index`` (``None``:
        after every one recorded)."""

        if not needed:
            return
        operators = self.recorder.operators
        for tensors, layouts in self.halo.batches(*zip(*needed)):
            mirror = _Mirror(
                len(operators) if index is None else index,
                {id(t): (t, layout) for t, layout in zip(tensors, layouts)},
            )
            operator = self._exchange(mirror.fields)
            if operator is not None:
                operators.insert(mirror.index, operator)
                self.scanned += 1
            self.mirrors.append(mirror)

    def _exchange(
        self, fields: dict[int, tuple[torch.Tensor, FieldLayout]]
    ) -> Any | None:
        """One mirror of ``fields`` as an operator for the caller to place:
        calls compile after the recording, so their order may still change
        (``None``: this rank exchanges nothing)."""

        self._scan()
        operators = self.recorder.operators
        self._record(self.halo.exchange, *zip(*fields.values()), "mirror")
        return operators.pop() if len(operators) > self.scanned else None

    def before_operator(self, accessed: Any) -> None:
        """An operator other than a kernel is about to read or write
        ``accessed``: contributions to them are summed first, and it may
        write any row of them."""

        if self.busy or not self.ghosts or self.halo is None:
            return
        tensors = [t for t in accessed if isinstance(t, torch.Tensor)]
        self._reduce([t for t in tensors if self._state(t) == "partial"])
        for tensor in tensors:
            if storage_of(tensor) in self.contributed:
                self._ghost(tensor, "copied")

    def settle(self) -> None:
        """A nested program follows: it finds every contribution summed."""

        if self.halo is not None:
            self._reduce(
                [g.tensor for g in self.ghosts.values() if g.state == "partial"]
            )

    def resume(self, nested: HaloSchedule) -> None:
        """A nested program (recorded after :meth:`settle`, run at least
        once) returned: ghost rows it exchanged or contributed to are as it
        left them; those of contributed fields it otherwise accessed are
        unknown (its operators may write any row)."""

        if self.halo is None:
            return
        self.contributed |= nested.contributed
        for storage, ghosts in nested.ghosts.items():
            self._ghost(ghosts.tensor, ghosts.state)
            self.ghosts[storage].read = ghosts.read
        for operator in nested.recorder.operators:
            for tensor in (
                *getattr(operator, "reads", ()),
                *getattr(operator, "writes", ()),
            ):
                if not isinstance(tensor, torch.Tensor):
                    continue
                storage = storage_of(tensor)
                if storage in self.contributed and storage not in nested.ghosts:
                    self._ghost(tensor, "copied")

    # ------------------------------------------------------------------ #
    # Contributions (KernelSpec.contributes)
    def _ghost(self, tensor: torch.Tensor, state: str) -> None:
        storage = storage_of(tensor)
        previous = self.ghosts.get(storage)
        # Readers may pass views. Retain the field with its complete halo
        # layout, rather than replacing it with a slice of the storage.
        self.ghosts[storage] = _Ghosts(
            tensor if previous is None else previous.tensor, state
        )

    def _state(self, tensor: torch.Tensor) -> str:
        """``zero``, ``partial``, ``copied``, or ``entry`` (nothing here
        touched its ghost rows yet). States are per storage: a view mirrored
        or assumed current at entry gives its field's ghost rows copies."""

        storage = storage_of(tensor)
        found = self.ghosts.get(storage)
        if found is not None:
            return found.state
        self._scan()
        if storage in self.unknown or any(
            storage_of(entry.tensor) == storage for entry in self.assumed.values()
        ):
            return "copied"
        return "entry"

    def _reduce(
        self, fields: list[torch.Tensor], clears: list[torch.Tensor] = ()
    ) -> None:
        """Sum the contributions to ``fields`` into their owners (zeroing
        their ghost rows), and zero the ghost rows of ``clears``: the sum
        zeroes one of them on the way or, when none is asked for, those of a
        field read since they took copies (they are spent: the next
        contribution would zero them)."""

        # An operator may name a storage more than once (or through a view).
        # Exchanging aliases together races reads against ghost zeroing.
        storages = dict.fromkeys(storage_of(t) for t in fields)
        fields = [self.ghosts[storage].tensor for storage in storages]
        clears = list(
            {storage_of(t): t for t in clears if storage_of(t) not in storages}.values()
        )
        if fields:
            spent = (
                g.tensor
                for storage, g in self.ghosts.items()
                if g.state == "copied"
                and g.read
                and storage in self.contributed
                and storage not in storages
            )
            self._accumulate(fields, clears.pop(0) if clears else next(spent, None))
        for tensor in clears:
            # An accumulate of no fields: it only zeroes the ghost rows.
            self._accumulate([], tensor)

    def _accumulate(
        self, fields: list[torch.Tensor], clear: torch.Tensor | None
    ) -> None:
        layout = self.runtime.halo_layout
        self._record(
            self.halo.exchange,
            fields,
            [layout(tensor) for tensor in fields],
            "accumulate",
            clear,
            None if clear is None else layout(clear),
        )
        for tensor in (*fields, *(() if clear is None else (clear,))):
            self.entries.pop(id(tensor), None)
            self._ghost(tensor, "zero")

    def prepare_sums(self, registry: Any, spec: Any, arguments: dict) -> Any:
        """Before a kernel call: sum the contributions to what it accesses
        (but contributes to), and zero the ghost rows of what it
        contributes to unless they hold contributions or nothing (in a loop
        body, nothing at entry: the loop zeroes them before it runs). The
        returned callable notes the call once it is recorded."""

        from hydroforge.execution.operators import buffer_access_semantics

        if self.busy or self.halo is None or not (spec.contributes or self.ghosts):
            return None
        bound = self._bound(registry, arguments)
        contributes = {
            storage_of(tensor): tensor for tensor in halo_contributions(spec, bound)
        }
        accessed, read = [], []
        for name, access in spec.buffers.items():
            tensor = bound.get(name)
            if (
                not isinstance(tensor, torch.Tensor)
                or storage_of(tensor) in contributes
            ):
                continue
            accessed.append(tensor)
            if buffer_access_semantics(access).reads:
                read.append(tensor)
        clears = []
        for storage, tensor in contributes.items():
            self.contributed.add(storage)
            state = self._state(tensor)
            if state == "entry" and self.carried and storage not in self.clobbered:
                self.zeroed[storage] = tensor
                self._ghost(tensor, "zero")
            elif state in ("entry", "copied"):
                clears.append(tensor)
        self._reduce([t for t in accessed if self._state(t) == "partial"], clears)

        def recorded() -> None:
            for tensor in read:
                found = self.ghosts.get(storage_of(tensor))
                if found is not None and found.state == "copied":
                    found.read = True
            for tensor in contributes.values():
                self._ghost(tensor, "partial")

        return recorded

    def _bound(self, registry: Any, arguments: dict) -> dict:
        """The call's complete arguments. Binding is cold-path compiler work
        (a workspace's first allocation, cached scalars), not an operator of
        the recording."""

        from torch.utils._python_dispatch import _disable_current_modes

        with _disable_current_modes():
            bound, _ = self.recorder.binder.arguments(registry, arguments)
        return bound

    # ------------------------------------------------------------------ #
    def prepare_reads(self, registry: Any, spec: Any, arguments: dict) -> None:
        """Before a call of a kernel declaring ``halo``: record a mirror of
        each declared field not current within the rows the kernel reads."""

        if self.halo is None:
            return
        needed = []
        for tensor, layout in halo_reads(
            self.runtime, spec, self._bound(registry, arguments)
        ):
            entry = self._entry(tensor) or self._assume(tensor, layout)
            if entry is not None and entry is self.assumed.get(id(tensor)):
                # Assumed as deep as every reader needs.
                entry.layout = _deepened(entry.layout, layout)
            elif entry is None or not covers(entry.layout.depth, layout.depth):
                needed.append((tensor, layout))
        self.mirror(needed)

    # ------------------------------------------------------------------ #
    def finish(self) -> None:
        """The recording ends: contributions are summed, ghost rows a loop
        body assumed zero at entry are zero again, and fields it assumed
        current at entry but leaves dirty are mirrored before their first
        reader instead."""

        if self.halo is None:
            return
        self._reduce(
            [g.tensor for g in self.ghosts.values() if g.state == "partial"],
            [
                t
                for storage, t in self.zeroed.items()
                if self.ghosts[storage].state == "copied"
            ],
        )
        dirty = []
        for entry in self.assumed.values():
            live = self._entry(entry.tensor)
            if live is not entry and (
                live is None or not covers(live.layout.depth, entry.layout.depth)
            ):
                dirty.append(entry)
        # Nothing wrote them before that reader, so any mirror up to there
        # finds their owners' values.
        first = {id(entry.tensor): entry.index for entry in dirty}
        for key in first:
            del self.assumed[key]
        left = self._join(
            [(entry.tensor, entry.layout) for entry in dirty],
            lambda mirror, tensor: mirror.index <= first[id(tensor)],
        )
        if left:
            self._mirror_at(min(first[id(tensor)] for tensor, _ in left), left)


def written_storages(operators: Any) -> frozenset[Storage]:
    """The storages ``operators`` write."""

    return frozenset(
        storage_of(written)
        for operator in operators
        for written in getattr(operator, "writes", ())
        if isinstance(written, torch.Tensor)
    )


class LoopHalo:
    """What a loop does before each run (outside any recording): it zeroes
    the ghost rows of the fields its body contributes to (``zero``) and
    mirrors the fields its body assumes current (``mirrors``, with the layout
    whose depth it reads). Launches are bound and compiled once: an eager
    exchange would bind its call again on every run, host work each step
    would then wait for."""

    def __init__(
        self,
        mirrors: Sequence[tuple[torch.Tensor, FieldLayout]] = (),
        zero: Sequence[torch.Tensor] = (),
    ) -> None:
        self.mirrors = tuple(mirrors)
        self.zero = tuple(zero)
        self.launches: tuple[Any, ...] | None = None

    def enter(self, execution: Any) -> None:
        if not (self.mirrors or self.zero):
            return
        if self.launches is None:
            self.launches = tuple(
                execution.kernel_binding.bind(
                    execution.runtime.halo.registry, arguments
                ).compile()
                for arguments in self._calls(execution.runtime)
            )
        for launch in self.launches:
            launch()

    def _calls(self, runtime: Any) -> list[dict[str, Any]]:
        halo = runtime.halo
        calls = []
        for tensor in self.zero:
            layout = runtime.halo_layout(tensor)
            calls += halo.calls((), (), "accumulate", tensor, layout)
        fields = [tensor for tensor, _ in self.mirrors]
        return calls + halo.calls(fields, [at for _, at in self.mirrors], "mirror")


__all__ = ["HaloSchedule", "LoopHalo", "written_storages"]
