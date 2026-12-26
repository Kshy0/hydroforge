# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Ghost rows of a decomposed axis and their exchange between ranks.

A model decomposes one axis over the spatial ranks in either of two ways,
and both give every rank read-only *ghost* rows of rows other ranks own:

- a **partition** of the partition-key coordinate whose groups split
  connected structure (a river basin cut between ranks): each rank holds
  ghost rows of the remote key rows its rows reference, after its owned
  rows (:func:`ghost_rows`; kind ``key``, the field's leading axis);
- a **slab** of a structured-grid axis (:class:`~hydroforge.contracts.slab.SlabAxis`):
  contiguous row blocks with ``halo`` ghost rows on each side
  (kinds ``cell`` and ``face`` for its staggered axis).

:meth:`HaloRuntime.exchange` exchanges fields of any of these kinds, up to
:data:`MAX_FIELDS` in one launch, recorded by the schedule for kernels
declaring ``halo`` or ``contributes`` on fields declared ``halo=True``
(:mod:`hydroforge.execution.halo_schedule`): ``"mirror"`` gives ghost rows
their owners' values, ``"accumulate"`` adds what ghost rows hold to their
owners (zeroing the ghosts, and those of ``clear``). Each element travels in
its own bits, so integers and floats arrive exactly. It is a registered
kernel of its own (model kernels never communicate), recorded and
CUDA-graph capturable.

A slab mirror may carry fewer rows than the slab's ghost rows: a field's
layout ``depth`` sends only the ghost rows within that many rows of the
receiver's owned rows (:meth:`HaloPlan.distances`), and rows beyond keep
whatever they held. Mirror messages list their rows nearest first, so the
rows of every depth lead the message and both ends agree on them; a field's
depth picks how many it carries. Accumulates always carry every row.
``HYDROFORGE_HALO_DEPTH=full`` carries every ghost row (for comparisons).

Every pair of ranks exchanging rows takes its fastest link (``links``):

``peer``
    stores straight into the peer's memory (CUDA backend): the peers NCCL
    (>= 2.29) maps into a symmetric window — NVLink, PCIe peer-to-peer, a
    multi-node NVLink fabric — or, without such an NCCL, the ranks of one
    node over CUDA IPC (:mod:`hydroforge.parallel.nccl`);
``nccl``
    NCCL send/receive of the process group (other nodes, other backends);
``host``
    staged through the host over a Gloo group (CPU emulation); no CUDA
    graph captures it (``capturable``), so programs holding it run eagerly.

``HYDROFORGE_HALO_TRANSPORT`` (``auto``, ``peer``, ``nccl``, ``host``)
forces one link for every pair; ``HYDROFORGE_PEER_MEMORY`` (``auto``,
``nccl``, ``ipc``) the provider of peer memory.

Peers write into a ring of :data:`DEPTH` message slots per directed pair:
the sender stores message ``n`` into slot ``n % DEPTH`` only after the
receiver credited message ``n - DEPTH`` (read it into its ghost rows), so
no message overwrites one still unread, however far a rank runs ahead
(``halo.cu``).
Several ranks may hold ghosts of one owned row, and one rank two of them (a
periodic slab over two ranks), so the accumulate messages an owner receives
can list a row more than once. The owner adds them all in passes: pass ``p``
the ``p``-th entry of every row, counted through the messages in ascending
peer order, so a pass touches a row once and contributions add in the same
order on every backend.
Counters live on the device and count against each rank's own, so any
number of identical executions on every rank (capture warm-ups included)
keep the protocol consistent; its buffers use the ``remote`` access mode,
which rollbacks never restore.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch

from hydroforge.core.arrays import sorted_unique
from hydroforge.core.errors import cleanup_on_exit

# Fields one exchange carries (halo.cu): wider batches are split.
MAX_FIELDS = 16
# Fields of the widest row a message slot holds. Most fields are narrower
# (one level, one species), so an exchange of MAX_FIELDS usually fits; one
# that does not is split.
SLOT_FIELDS = 8
# Ring slots of a directed pair (a power of two): a sender may run this many
# messages ahead of the receiver's credits.
DEPTH = 4
CHUNK = 2048  # elements one block moves (four per thread)
KINDS = ("key", "cell", "face", "cell1", "face1", "cell2", "face2")
KEY, CELL, FACE = KINDS[:3]
_FACE_KINDS = frozenset(KINDS[2::2])
LINKS = ("peer", "nccl", "host")
_LINK_CODE = {name: code for code, name in enumerate(LINKS)}
# A message record (halo.cu): peer, link, ring slot, staging slot, the row
# table offset and row count of every kind, then (HaloPlan.levels per kind)
# its rows within each depth.
_HEADER_ALIGN = 256
# halo.cu accumulates these element types.
_ADD_TYPES = {torch.float32: 1, torch.float64: 2, torch.int32: 3, torch.int64: 4}


# HYDROFORGE_HALO_DEPTH=full mirrors every ghost row.
_FULL_DEPTH = os.environ.get("HYDROFORGE_HALO_DEPTH", "declared") == "full"


def read_depth(distance: int, limit: int) -> int:
    """The ghost rows a read ``distance`` rows away needs of a field whose
    layout holds ``limit`` on each side (0, a partition key: every one)."""

    if _FULL_DEPTH or not limit or distance >= limit:
        return 0
    return int(distance)


def covers(depth: int, need: int) -> bool:
    """Whether ghost rows current within ``depth`` serve a read needing
    ``need`` (0: every row)."""

    return depth == 0 or (need != 0 and need <= depth)


def deeper(a: int, b: int) -> int:
    """The depth covering both."""

    return 0 if a == 0 or b == 0 else max(a, b)


# --------------------------------------------------------------------------- #
# Plan
# --------------------------------------------------------------------------- #
def slab_kind(kind: str, index: int) -> str:
    """The halo kind of slab rows ``kind`` in the model's ``index``-th domain."""

    return kind if index == 0 else f"{kind}{index}"


def slab_kind_index(kind: str) -> int:
    """The slab domain a cell or face halo kind belongs to."""

    return (KINDS.index(kind) - 1) // 2


def ghost_rows(
    rank_rows: Sequence[np.ndarray],
    references: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]],
) -> list[np.ndarray]:
    """Ghost rows of every rank, sorted global row indices.

    ``rank_rows[r]`` holds rank ``r``'s owned global rows of the coordinate;
    each reference is ``(targets, local_rows)``: the global target row of
    every source row, and every rank's owned source rows.
    """

    world = len(rank_rows)
    owner = np.full(sum(len(r) for r in rank_rows), -1, np.int64)
    for r, rows in enumerate(rank_rows):
        owner[rows] = r
    ghosts = []
    for r in range(world):
        targets = [t[rows[r]] for t, rows in references]
        targets = np.concatenate(targets) if targets else np.zeros(0, np.int64)
        targets = targets[(targets >= 0) & (owner[targets] != r)]
        ghosts.append(sorted_unique(targets))
    return ghosts


@dataclass(frozen=True)
class RowLayout:
    """One rank's stored rows of one kind: the global row each holds, and
    whether this rank owns it (else it is a ghost of its owner's)."""

    stored: np.ndarray
    owned: np.ndarray

    @property
    def extent(self) -> int:
        return int(self.stored.size)


def partition_layouts(
    rank_rows: Sequence[np.ndarray], ghosts: Sequence[np.ndarray]
) -> list[RowLayout]:
    """Owned key rows, then ghost rows, of every rank."""

    return [
        RowLayout(
            np.concatenate((rows, extra)).astype(np.int64),
            np.arange(rows.size + extra.size) < rows.size,
        )
        for rows, extra in zip(rank_rows, ghosts, strict=True)
    ]


class HaloPlan:
    """Which rows every pair of ranks exchanges, from all ranks' layouts.

    ``pairs[k][(q, p)]`` holds, for kind ``k``, the rows of ``p``'s ghosts
    that ``q`` owns: ``(q-local owned rows, p-local ghost rows)`` in ``p``'s
    stored order. A mirror sends the first to ``p``'s second; an accumulate
    the reverse. ``neighbours[r]`` are the ranks ``r`` exchanges with.

    Slab ghost rows lie some distance from the owned rows
    (:meth:`distances`): ``levels`` is the farthest, ``depth_counts[k, q,
    p, d - 1]`` how many rows of ``(q, p)`` lie within ``d`` (``levels`` 1
    and every row at depth 1 without a slab), and :meth:`rows` lists mirror
    rows nearest first.
    """

    def __init__(self, rank: int, layouts: Mapping[str, Sequence[RowLayout]]) -> None:
        unknown = set(layouts).difference(KINDS)
        if unknown:
            raise ValueError(f"unknown halo kinds {sorted(unknown)}")
        self.rank = rank
        self.world = len(next(iter(layouts.values())))
        # Records list the kinds of one slab domain unless a model has more.
        self.record_kinds = 3 if set(layouts) <= set(KINDS[:3]) else len(KINDS)
        self.layouts = dict(layouts)
        self.pairs: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {}
        # Per kind and pair: the ghost rows' distances, in pair order.
        spans: dict[str, dict[tuple[int, int], np.ndarray]] = {}
        world = self.world
        self.counts = np.zeros((len(KINDS), world, world), np.int64)
        for kind, ranks in layouts.items():
            k = KINDS.index(kind)
            size = 1 + max((int(r.stored.max()) for r in ranks if r.extent), default=0)
            owner = np.full(size, -1, np.int64)
            local = np.zeros(size, np.int64)
            for r, layout in enumerate(ranks):
                rows = np.flatnonzero(layout.owned)
                owner[layout.stored[rows]] = r
                local[layout.stored[rows]] = rows
            pairs, spans[kind] = {}, {}
            for p, layout in enumerate(ranks):
                ghosts = np.flatnonzero(~layout.owned)
                globals_ = layout.stored[ghosts]
                owners = owner[globals_]
                if (owners < 0).any():
                    missing = globals_[owners < 0][:5].tolist()
                    raise ValueError(f"{kind} ghost rows {missing} have no owner")
                distance = self.distances(kind, layout)[ghosts]
                for q in np.unique(owners):
                    if q == p:
                        raise ValueError(
                            f"rank {p} holds a {kind} ghost of its own row"
                        )
                    pick = owners == q
                    pairs[(int(q), p)] = (local[globals_[pick]], ghosts[pick])
                    spans[kind][(int(q), p)] = distance[pick]
                    self.counts[k, q, p] = int(pick.sum())
            self.pairs[kind] = pairs
        self.levels = max(
            (
                int(d.max())
                for found in spans.values()
                for d in found.values()
                if d.size
            ),
            default=1,
        )
        self.depth_counts = np.zeros((len(KINDS), world, world, self.levels), np.int64)
        # Mirror rows of each pair nearest first (stable: stored order
        # within a distance).
        self.order: dict[str, dict[tuple[int, int], np.ndarray]] = {}
        for kind, found in spans.items():
            k = KINDS.index(kind)
            self.order[kind] = {}
            for (q, p), distance in found.items():
                self.order[kind][(q, p)] = np.argsort(distance, kind="stable")
                within = np.arange(1, self.levels + 1)[:, None] >= distance[None, :]
                self.depth_counts[k, q, p] = within.sum(1)
        linked = self.counts.sum(0)
        linked = (linked + linked.T) > 0
        self.neighbours = tuple(
            tuple(np.flatnonzero(linked[r]).tolist()) for r in range(world)
        )

    @staticmethod
    def distances(kind: str, layout: RowLayout) -> np.ndarray:
        """How far each stored row lies from the rank's owned rows (0 for
        owned ones), in rows of the decomposed axis: a field read ``d`` rows
        away needs its ghost rows within ``d``. A face above the owned faces
        counts one row nearer, past the first: the faces bounding the ghost
        cells within ``d`` lie within ``d``, as below. Partition key ghosts
        all lie at 1 (they carry no slab rows to trim)."""

        stored = np.arange(layout.extent)
        owned = np.flatnonzero(layout.owned)
        if kind == KEY or not owned.size:
            return np.where(layout.owned, 0, 1).astype(np.int64)
        at = np.clip(np.searchsorted(owned, stored), 1, owned.size) - 1
        below, above = owned[at], owned[np.minimum(at + 1, owned.size - 1)]
        distance = np.minimum(np.abs(stored - below), np.abs(stored - above))
        if kind in _FACE_KINDS:
            upper = stored > owned[-1]
            distance[upper] = np.maximum(distance[upper] - 1, 1)
        return distance.astype(np.int64)

    def depth_rows(self, kind: str, depth: int) -> np.ndarray:
        """Rows of ``kind`` every (sender, receiver) mirror carries at
        ``depth`` (0: every ghost row)."""

        k = KINDS.index(kind)
        if not depth or depth >= self.levels:
            return self.counts[k]
        return self.depth_counts[k, :, :, depth - 1]

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(kind for kind in KINDS if kind in self.layouts)

    def extent(self, kind: str) -> int:
        return self.layouts[kind][self.rank].extent

    def owned(self, kind: str) -> int:
        return int(self.layouts[kind][self.rank].owned.sum())

    @property
    def ghosts(self) -> int:
        return sum(self.extent(k) - self.owned(k) for k in self.kinds)

    @property
    def ghosts_total(self) -> int:
        return int(self.counts.sum())

    def rows(
        self, direction: Literal["send", "receive"], mode: str, peer: int
    ) -> dict[str, np.ndarray]:
        """This rank's local rows of the message to (send) or from
        (receive) ``peer``, by kind, in the order both ends agree on:
        mirrors nearest first, accumulates in the ghosts' stored order."""

        me = self.rank
        mirror = mode == "mirror"
        out = {}
        for kind, pairs in self.pairs.items():
            pair = (me, peer) if (direction == "send") == mirror else (peer, me)
            entry = pairs.get(pair)
            if entry is None:
                continue
            # The owner's rows (mirror sends, accumulate receives) or the
            # holder's ghosts.
            rows = entry[0] if pair[0] == me else entry[1]
            if mirror:
                rows = rows[self.order[kind][pair]]
            if rows.size:
                out[kind] = rows
        return out

    def levels_of(
        self, direction: Literal["send", "receive"], mode: str, peer: int
    ) -> dict[str, np.ndarray]:
        """Rows of the message :meth:`rows` lists within each depth ``1 ..
        levels``, by kind (accumulates: every row at every depth)."""

        me = self.rank
        mirror = mode == "mirror"
        pair = (me, peer) if (direction == "send") == mirror else (peer, me)
        out = {}
        for kind in self.pairs:
            k = KINDS.index(kind)
            if not self.counts[k][pair]:
                continue
            out[kind] = (
                self.depth_counts[k][pair]
                if mirror
                else np.full(self.levels, self.counts[k][pair], np.int64)
            )
        return out

    def ring_slot(self, sender: int, receiver: int) -> int:
        """The sender's slot in the receiver's ring."""

        return self.neighbours[receiver].index(sender)

    def pair_rows(self, a: int, b: int) -> np.ndarray:
        """Rows of every kind a message between ``a`` and ``b`` may carry."""

        return np.maximum(self.counts[:, a, b], self.counts[:, b, a])


# --------------------------------------------------------------------------- #
# Links
# --------------------------------------------------------------------------- #
@dataclass
class _PeerMemory:
    """A window every rank allocated alike, and its peers' addresses."""

    provider: str
    tensor: torch.Tensor
    addresses: list[int]
    closers: list[Any] = field(default_factory=list)

    def close(self) -> None:
        closers, self.closers = self.closers, []
        with cleanup_on_exit("halo peer memory", closers):
            pass


def _open_peer_memory(
    nbytes: int,
    group: Any,
    device: torch.device,
    details: dict[str, Any],
    requested: str,
) -> tuple[_PeerMemory | None, str | None]:
    """Peer-mapped memory (collective) from the ``HYDROFORGE_PEER_MEMORY``
    provider every rank ``requested``, or why there is none."""

    import torch.distributed as dist

    from hydroforge.parallel.nccl import PeerWindow, nccl_library
    from hydroforge.parallel.symmetric import (
        PeerBuffers,
        gather_rank_facts,
        ipc_problem,
    )

    library, problem = nccl_library()
    states: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        states, None if library is None else library.version, group=group
    )
    problems = {}
    if requested in ("auto", "nccl"):
        if all(state is not None for state in states):
            from hydroforge.parallel.topology import node_label

            nodes: list[Any] = [None] * dist.get_world_size(group)
            dist.all_gather_object(nodes, node_label(), group=group)
            window = PeerWindow(library, group, device, nbytes, nodes)
            try:
                details["nccl"] = library.version_text
                details["window_scope"] = window.scope
                details.update(window.properties)
                if window.node_properties:
                    details["node"] = window.node_properties
                if window.tensor is not None:
                    window.tensor.zero_()
                # Every window is zeroed before any peer stores into it.
                torch.cuda.synchronize(device)
                dist.barrier(group=group)
                tensor = window.tensor
                if tensor is None:
                    # A rank alone on its node keeps a window of its own.
                    tensor = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            except BaseException:
                with cleanup_on_exit("halo peer memory setup", (window.close,)):
                    raise
            return _PeerMemory("nccl", tensor, window.peers, [window.close]), None
        missing = [r for r, state in enumerate(states) if state is None]
        problems["nccl"] = (
            problem if library is None else f"ranks {missing} have no NCCL >= 2.29"
        )
    if requested in ("auto", "ipc"):
        ipc = ipc_problem(gather_rank_facts(group, device))
        if ipc is None:
            # PeerBuffers agrees across ranks: every rank falls back, or none.
            try:
                buffers = PeerBuffers(
                    group, device, {"window": (nbytes, torch.uint8)}, "CUDA"
                )
            except (RuntimeError, ValueError) as error:
                ipc = f"{type(error).__name__}: {error}"
            else:
                if buffers.mapped:
                    addresses = buffers.peers["window"].tolist()
                    return _PeerMemory(
                        "ipc", buffers.tensors["window"], addresses
                    ), None
                ipc = "the peers' memory could not be mapped"
        problems["ipc"] = ipc
    return None, "; ".join(f"{k}: {v}" for k, v in problems.items())


# --------------------------------------------------------------------------- #
# Calls
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FieldLayout:
    """Where an exchanged field's decomposed axis is: its kind and its axis
    counted from the last dimension; and how many ghost rows of it a mirror
    carries (``depth``: those within that many rows of the owned ones, 0
    every one)."""

    kind: str
    axis: int
    depth: int = 0


def layout_code(layout: FieldLayout) -> int:
    """One field's layout as an int32 compile-time constant."""

    if not 0 <= layout.axis < 16:
        raise ValueError("halo fields have at most sixteen dimensions")
    if not 0 <= layout.depth < 2**15:
        raise ValueError(f"halo depth out of range: {layout.depth}")
    return layout.depth << 8 | layout.axis << 3 | KINDS.index(layout.kind)


def code_layout(code: int) -> FieldLayout:
    return FieldLayout(KINDS[code & 7], code >> 3 & 15, code >> 8)


@dataclass(frozen=True)
class _View:
    """A field as (outer, extent, inner) around its decomposed axis."""

    tensor: torch.Tensor
    kind: str
    outer: int
    extent: int
    inner: int
    depth: int = 0  # the layout's: ghost rows a mirror carries (0 every one)

    @classmethod
    def of(cls, tensor: torch.Tensor, layout: FieldLayout) -> _View:
        position = tensor.dim() - 1 - layout.axis
        shape = tuple(tensor.shape)
        return cls(
            tensor,
            layout.kind,
            int(np.prod(shape[:position], dtype=np.int64)),
            shape[position],
            int(np.prod(shape[position + 1 :], dtype=np.int64)),
            layout.depth,
        )

    @property
    def size(self) -> int:
        return self.tensor.element_size()

    def elements(self, rows: int) -> int:
        return rows * self.outer * self.inner


def _aligned(nbytes: int) -> int:
    return -(-nbytes // 16) * 16


@dataclass(frozen=True)
class _Message:
    """One message of this rank: its peer, link and rows by kind."""

    peer: int
    link: str
    rows: dict[str, np.ndarray]
    ring: int  # the sender's slot in the receiver's ring
    stage: int  # its staging slot (non-peer links)
    # Rows within each depth 1 .. levels (HaloPlan.levels_of), by kind.
    levels: dict[str, np.ndarray] = field(default_factory=dict)

    def count(self, kind: str, depth: int = 0) -> int:
        """Rows of ``kind`` it carries for a field of ``depth``."""

        rows = self.rows.get(kind)
        if rows is None:
            return 0
        within = self.levels.get(kind)
        if not depth or within is None or depth > within.size:
            return int(rows.size)
        return int(within[depth - 1])

    def nbytes(self, views: Sequence[_View]) -> int:
        return sum(
            _aligned(v.elements(self.count(v.kind, v.depth)) * v.size) for v in views
        )


def occurrences(rows: np.ndarray) -> np.ndarray:
    """How many earlier entries of ``rows`` hold each entry's row: the pass
    that adds it (accumulate receives)."""

    order = np.argsort(rows, kind="stable")
    ranked = rows[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    run = np.arange(rows.size) - np.repeat(starts, np.diff(np.r_[starts, rows.size]))
    result = np.empty(rows.size, np.int64)
    result[order] = run
    return result


def message_capacity(plan: HaloPlan, row_bytes: Mapping[str, int]) -> int:
    """Bytes of one message slot: :data:`SLOT_FIELDS` fields of the widest
    row with every ghost row, between the pair exchanging most."""

    largest = 1
    for a in range(plan.world):
        for b in plan.neighbours[a]:
            rows = plan.pair_rows(a, b)
            for kind in plan.kinds:
                largest = max(
                    largest, int(rows[KINDS.index(kind)]) * row_bytes[kind] + 16
                )
    return -(-SLOT_FIELDS * largest // _HEADER_ALIGN) * _HEADER_ALIGN


def window_layout(plan: HaloPlan, capacity: int) -> tuple[int, int]:
    """Byte offset of the ring in a window and the window's size: arrivals
    and credits of every rank, then :data:`DEPTH` slots per neighbour."""

    ring = -(-16 * plan.world // _HEADER_ALIGN) * _HEADER_ALIGN
    slots = max((len(n) for n in plan.neighbours), default=0)
    return ring, ring + slots * DEPTH * capacity


# --------------------------------------------------------------------------- #
# Runtime
# --------------------------------------------------------------------------- #
class HaloRuntime:
    """The halo of one rank: its plan, each pair's link and the exchange.

    Construction is collective over ``group``. ``row_bytes[kind]`` bounds the
    bytes of one row of any field of that kind (every element of the field
    at one index of its decomposed axis). A message slot (``capacity``) holds
    :data:`SLOT_FIELDS` such fields with every ghost row.
    """

    def __init__(
        self,
        plan: HaloPlan,
        device: torch.device,
        backend: str,
        group: Any,
        row_bytes: Mapping[str, int],
    ) -> None:
        import torch.distributed as dist

        from hydroforge.parallel.launch import communication_backend
        from hydroforge.parallel.symmetric import agree
        from hydroforge.parallel.topology import node_label

        self.plan = plan
        self.device = device
        self.backend = backend
        self.group = group
        self.details: dict[str, Any] = {}
        self.skipped: dict[str, str] = {}
        rank, world = plan.rank, plan.world
        if dist.get_world_size(group) != world or dist.get_rank(group) != rank:
            raise ValueError(
                f"the halo plan is rank {rank} of {world}, but the process group "
                f"is rank {dist.get_rank(group)} of {dist.get_world_size(group)}"
            )
        # Settings each rank reads for itself: a rank whose settings are
        # invalid fails every rank here, before any other collective.
        requested = os.environ.get("HYDROFORGE_HALO_TRANSPORT", "auto")
        memory = os.environ.get("HYDROFORGE_PEER_MEMORY", "auto")
        group_backend = communication_backend(
            dist.get_backend(group), device_type=device.type
        )
        fallback = "nccl" if group_backend == "nccl" else "host"
        problem = None
        if backend not in ("cuda", "torch"):
            problem = (
                f"halo exchange is not supported on backend {backend!r}; "
                "expected 'cuda' or 'torch'"
            )
        elif requested not in ("auto", *LINKS):
            problem = (
                f"HYDROFORGE_HALO_TRANSPORT must be auto or one of {LINKS}, "
                f"got {requested!r}"
            )
        elif memory not in ("auto", "nccl", "ipc"):
            problem = (
                f"HYDROFORGE_PEER_MEMORY must be auto, nccl or ipc, got {memory!r}"
            )
        elif requested in ("nccl", "host") and requested != fallback:
            problem = (
                f"the {requested} halo transport needs a "
                f"{'NCCL' if requested == 'nccl' else 'Gloo'} process group"
            )
        facts = agree(
            group,
            problem,
            (node_label(), dict(row_bytes), requested, memory),
            setup="halo setup",
        )
        for position, name in (
            (2, "HYDROFORGE_HALO_TRANSPORT"),
            (3, "HYDROFORGE_PEER_MEMORY"),
        ):
            if len({fact[position] for fact in facts}) > 1:
                raise ValueError(
                    f"{name} differs across ranks: {[fact[position] for fact in facts]}"
                )
        # The node every rank runs on, whatever placement assumed.
        self.nodes = tuple(fact[0] for fact in facts)
        self.row_bytes = {
            kind: max(int(fact[1].get(kind, 0)) for fact in facts)
            for kind in plan.kinds
        }
        self.capacity = message_capacity(plan, self.row_bytes)
        self.ring, self.window_bytes = window_layout(plan, self.capacity)
        self.memory: _PeerMemory | None = None
        # The runtime owns the peer memory from here; a failed step (a peer
        # that a forced transport cannot reach, a table error on any rank)
        # releases it before the error leaves.
        try:
            reach = [False] * world
            capable = requested in ("auto", "peer")
            if capable and (backend != "cuda" or device.type != "cuda"):
                self.skipped["peer"] = (
                    "peer stores need the cuda backend on CUDA devices"
                )
                capable = False
            # Every rank takes part in allocating peer memory, or none does.
            flags: list[Any] = [None] * world
            dist.all_gather_object(flags, capable, group=group)
            if all(flags) and any(plan.neighbours):
                self.memory, problem = _open_peer_memory(
                    self.window_bytes, group, device, self.details, memory
                )
                if self.memory is None:
                    self.skipped["peer"] = problem
                else:
                    self.details["memory"] = self.memory.provider
                    reach = [address != 0 for address in self.memory.addresses]
            elif capable:
                self.skipped["peer"] = "some rank cannot store into peers"
            matrix: list[Any] = [None] * world
            dist.all_gather_object(matrix, reach, group=group)
            # Every rank sees every pair, so each raises the same error.
            unreachable = [
                (a, b)
                for a in range(world)
                for b in plan.neighbours[a]
                if not (matrix[a][b] and matrix[b][a])
            ]
            if requested == "peer" and unreachable:
                raise ValueError(
                    "HYDROFORGE_HALO_TRANSPORT=peer, but these neighbouring ranks "
                    f"are not load/store reachable: {unreachable} "
                    f"({self.skipped.get('peer', 'outside the LSA team')})"
                )
            direct = requested in ("auto", "peer")
            self.links: dict[int, str] = {
                peer: "peer"
                if direct and matrix[rank][peer] and matrix[peer][rank]
                else fallback
                for peer in plan.neighbours[rank]
            }
            problem = None
            try:
                self._build_tables()
            except Exception as error:
                problem = f"{type(error).__name__}: {error}"
            everywhere = agree(
                group, problem, sorted(set(self.links.values())), setup="halo setup"
            )
            self.communicates = any(
                link != "peer" for links in everywhere for link in links
            )
            # Host staging (``.cpu()``, Gloo requests) runs on the host at every
            # exchange: no CUDA graph can replay it.
            self.capturable = not any("host" in links for links in everywhere)
            # The registered exchange kernel (hydroforge.kernels.halo.attach),
            # attached by the layer that owns kernels.
            self.registry: Any = None
        except BaseException:
            with cleanup_on_exit("halo setup", (self.close,)):
                raise

    # ------------------------------------------------------------------ #
    def _build_tables(self) -> None:
        plan, device = self.plan, self.device
        rank = plan.rank
        none = np.zeros(0, np.int64)
        rows: list[np.ndarray] = []
        cursor = 0
        records: list[list[int]] = []
        # Where the rows accumulates add into sit in the table, by kind.
        added: dict[str, list[np.ndarray]] = {}
        self.messages: dict[tuple[str, str], tuple[int, list[_Message]]] = {}
        stages = {"send": 0, "receive": 0}
        for mode in ("mirror", "accumulate"):
            for direction in ("send", "receive"):
                first = len(records)
                found = []
                stage = 0
                for peer in plan.neighbours[rank]:
                    kinds = plan.rows(direction, mode, peer)
                    if not kinds:
                        continue
                    link = self.links[peer]
                    ring = (
                        plan.ring_slot(rank, peer)
                        if direction == "send"
                        else plan.ring_slot(peer, rank)
                    )
                    levels = plan.levels_of(direction, mode, peer)
                    message = _Message(
                        peer, link, kinds, ring, -1 if link == "peer" else stage, levels
                    )
                    if link != "peer":
                        stage += 1
                    offsets, counts = [], []
                    for kind in KINDS[: plan.record_kinds]:
                        values = kinds.get(kind, none)
                        offsets.append(cursor)
                        counts.append(int(values.size))
                        rows.append(values.astype(np.int64))
                        if (mode, direction) == ("accumulate", "receive"):
                            added.setdefault(kind, []).append(
                                np.arange(cursor, cursor + values.size)
                            )
                        cursor += int(values.size)
                    within = [
                        int(n)
                        for kind in KINDS[: plan.record_kinds]
                        for n in levels.get(kind, np.zeros(plan.levels, np.int64))
                    ]
                    records.append(
                        [peer, _LINK_CODE[link], ring, message.stage]
                        + offsets
                        + counts
                        + within
                    )
                    found.append(message)
                stages[direction] = max(stages[direction], stage)
                self.messages[(mode, direction)] = (first, found)
        table = np.concatenate(rows) if rows else none
        if table.size and table.max() >= 2**31:
            raise ValueError("halo rows exceed int32")
        # Every entry's row, then the pass that adds it (halo.cu).
        turns = np.zeros_like(table)
        for found in added.values():
            entries = np.concatenate(found)
            turns[entries] = occurrences(table[entries])
        self.passes = 1 + int(turns.max(initial=0))
        self.entries = max(1, table.size)
        self.rows = torch.tensor(
            np.concatenate((table, turns)) if table.size else np.zeros(2, np.int64),
            dtype=torch.int32,
            device=device,
        )
        self.record = 4 + plan.record_kinds * (2 + plan.levels)
        self.records = torch.tensor(
            np.array(records, np.int32).reshape(-1)
            if records
            else np.zeros(1, np.int32),
            dtype=torch.int32,
            device=device,
        )
        # Index tensors of the torch path, by (mode, direction, peer, kind).
        self.index = {
            (mode, direction, m.peer, kind): torch.tensor(
                r, dtype=torch.int64, device=device
            )
            for (mode, direction), (_first, found) in self.messages.items()
            for m in found
            for kind, r in m.rows.items()
        }
        # The torch path adds message after message: its passes over the rows
        # one message repeats, (rows, entries) of each.
        self.repeats = {}
        for m in self.messages[("accumulate", "receive")][1]:
            for kind, r in m.rows.items():
                entry = occurrences(r)
                if entry.max(initial=0) == 0:
                    continue
                self.repeats[("accumulate", "receive", m.peer, kind)] = [
                    tuple(
                        torch.tensor(v, dtype=torch.int64, device=device)
                        for v in (r[entry == p], np.flatnonzero(entry == p))
                    )
                    for p in range(int(entry.max()) + 1)
                ]
        world = plan.world
        # sent, received, sends done and receives done of every peer.
        self.state = torch.zeros(4 * world, dtype=torch.int64, device=device)
        self.send_stage = torch.zeros(
            max(1, stages["send"] * self.capacity), dtype=torch.uint8, device=device
        )
        self.recv_stage = torch.zeros(
            max(1, stages["receive"] * self.capacity), dtype=torch.uint8, device=device
        )
        if self.memory is not None:
            self.window = self.memory.tensor
            self.peers = torch.tensor(
                self.memory.addresses, dtype=torch.int64, device=device
            )
        else:
            self.window = torch.zeros(1, dtype=torch.uint8, device=device)
            self.peers = torch.zeros(world, dtype=torch.int64, device=device)

    def host_stages(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The host memory Gloo sends from and receives into: the staging
        slots on a CPU device, else pinned mirrors made on first use."""

        if self.send_stage.device.type == "cpu":
            return self.send_stage, self.recv_stage
        mirrors = getattr(self, "_host_mirrors", None)
        if mirrors is None:
            pin = torch.cuda.is_available()
            mirrors = self._host_mirrors = tuple(
                torch.empty(stage.numel(), dtype=torch.uint8, pin_memory=pin)
                for stage in (self.send_stage, self.recv_stage)
            )
        return mirrors

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.window,
            self.peers,
            self.state,
            self.send_stage,
            self.recv_stage,
            self.rows,
            self.records,
            *self.index.values(),
            *(t for passes in self.repeats.values() for pair in passes for t in pair),
        )

    def summary(self) -> dict[str, Any]:
        """Links, providers and message counts, for reports."""

        plan = self.plan
        sends = {
            str(m.peer): {k: int(v.size) for k, v in m.rows.items()}
            for m in self.messages[("mirror", "send")][1]
        }
        receives = {
            str(m.peer): {k: int(v.size) for k, v in m.rows.items()}
            for m in self.messages[("mirror", "receive")][1]
        }
        # Ghost rows whose owner runs on another node.
        nodes = np.asarray(self.nodes)
        apart = nodes[:, None] != nodes[None, :]
        across = int(plan.counts[:, apart].sum())
        return {
            "kinds": list(plan.kinds),
            "ghosts": plan.ghosts,
            "ghosts_total": plan.ghosts_total,
            "ghosts_across_nodes": across,
            "links": {str(p): link for p, link in self.links.items()},
            "skipped": dict(self.skipped),
            **self.details,
            "message_bytes": self.capacity,
            "sends": sends,
            "receives": receives,
        }

    def close(self) -> None:
        memory, self.memory = self.memory, None
        self.registry = None
        if memory is not None:

            def _release_window() -> None:
                self.window = torch.empty(0, dtype=torch.uint8)

            with cleanup_on_exit(
                "halo runtime close",
                (_release_window, memory.close),
            ):
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ #
    def exchange(
        self,
        fields: Sequence[torch.Tensor],
        layouts: Sequence[FieldLayout],
        mode: Literal["mirror", "accumulate"],
        clear: torch.Tensor | None = None,
        clear_layout: FieldLayout | None = None,
    ) -> None:
        """Exchange ``fields``, in as many launches as they need (none
        without fields or ``clear``)."""

        for arguments in self.calls(fields, layouts, mode, clear, clear_layout):
            self.registry(**arguments)

    def calls(
        self,
        fields: Sequence[torch.Tensor],
        layouts: Sequence[FieldLayout],
        mode: Literal["mirror", "accumulate"],
        clear: torch.Tensor | None = None,
        clear_layout: FieldLayout | None = None,
    ) -> list[dict[str, Any]]:
        """The exchange kernel's arguments of each launch of
        :meth:`exchange` (none on a rank exchanging nothing in ``mode``).
        The first also zeroes the ghost rows of ``clear``."""

        batches = self.batches(fields, layouts)
        if not batches and clear is not None:
            batches = [([], [])]
        found = []
        for batch in batches:
            found.append(self.exchange_arguments(*batch, mode, clear, clear_layout))
            clear = clear_layout = None
        return [arguments for arguments in found if arguments is not None]

    def batches(
        self, fields: Sequence[torch.Tensor], layouts: Sequence[FieldLayout]
    ) -> list[tuple[list[torch.Tensor], list[FieldLayout]]]:
        """``fields`` in order, split into exchanges that fit
        (:meth:`fits`)."""

        found: list[tuple[list[torch.Tensor], list[FieldLayout]]] = []
        for tensor, layout in zip(fields, layouts, strict=True):
            if found:
                held, theirs = found[-1]
                if self.fits([*held, tensor], [*theirs, layout]):
                    held.append(tensor)
                    theirs.append(layout)
                    continue
            found.append(([tensor], [layout]))
        return found

    def fits(
        self, fields: Sequence[torch.Tensor], layouts: Sequence[FieldLayout]
    ) -> bool:
        """Whether one exchange carries ``fields``: at most
        :data:`MAX_FIELDS`, their largest message within its slot. Every rank
        decides alike."""

        return (
            len(fields) <= MAX_FIELDS
            and self._largest_message(fields, layouts) <= self.capacity
        )

    def _largest_message(
        self, fields: Sequence[torch.Tensor], layouts: Sequence[FieldLayout]
    ) -> int:
        """Bytes of the largest message between any two ranks exchanging
        ``fields``."""

        total = np.zeros((self.plan.world, self.plan.world), np.int64)
        for tensor, layout in zip(fields, layouts, strict=True):
            view = _View.of(tensor, layout)
            rows = self.plan.depth_rows(layout.kind, layout.depth)
            total += _aligned(rows * view.elements(1) * view.size)
        return int(total.max())

    def exchange_arguments(
        self,
        fields: Sequence[torch.Tensor],
        layouts: Sequence[FieldLayout],
        mode: Literal["mirror", "accumulate"],
        clear: torch.Tensor | None = None,
        clear_layout: FieldLayout | None = None,
    ) -> dict[str, Any] | None:
        """The exchange kernel's arguments of one launch, validated
        (``None``: this rank exchanges nothing in ``mode``). An accumulate
        of no fields only zeroes the ghost rows of ``clear``."""

        if mode not in ("mirror", "accumulate"):
            raise ValueError("halo exchange mode must be 'mirror' or 'accumulate'")
        if clear is not None and mode != "accumulate":
            raise ValueError("clear applies to accumulate exchanges")
        if not fields and clear is None:
            raise ValueError(
                "a halo exchange needs fields or an accumulate clear field"
            )
        if len(fields) > MAX_FIELDS:
            raise ValueError(f"a halo exchange carries at most {MAX_FIELDS} fields")
        for tensor, layout in zip(fields, layouts, strict=True):
            self._check(tensor, layout, mode)
            if layout.depth and mode != "mirror":
                raise ValueError("accumulate exchanges carry every ghost row")
        if clear is not None:
            self._check(clear, clear_layout, mode, clearing=True)
        self._check_capacity(fields, layouts)
        if not (
            self.messages[(mode, "send")][1] or self.messages[(mode, "receive")][1]
        ):
            return None
        if self.registry is None:
            raise RuntimeError(
                "this halo has no exchange kernel; attach one with "
                "hydroforge.kernels.halo.attach(runtime)"
            )
        filler = fields[0] if fields else clear
        padded = [*fields, *(filler,) * (MAX_FIELDS - len(fields))]
        codes = [layout_code(layout) for layout in layouts]
        return dict(
            **{f"f{i}": padded[i] for i in range(MAX_FIELDS)},
            **{
                f"layout{i}": codes[i] if i < len(codes) else 0
                for i in range(MAX_FIELDS)
            },
            clear=filler if clear is None else clear,
            window=self.window,
            peers=self.peers,
            state=self.state,
            send_stage=self.send_stage,
            recv_stage=self.recv_stage,
            rows=self.rows,
            records=self.records,
            num_entries=int(self.rows.numel()),
            nf=len(fields),
            accumulate=mode == "accumulate",
            has_clear=clear is not None,
            clear_layout=0 if clear_layout is None else layout_code(clear_layout),
        )

    def _check_capacity(
        self, fields: Sequence[torch.Tensor], layouts: Sequence[FieldLayout]
    ) -> None:
        """Reject an exchange with a message outgrowing its slot: kernels
        store messages by raw address, so a larger one would overwrite the
        next slot or run past the allocation."""

        views = [_View.of(t, layout) for t, layout in zip(fields, layouts)]
        for index, view in enumerate(views):
            rows = int(self.plan.depth_rows(view.kind, view.depth).max())
            if view.elements(rows) >= 2**32:
                raise ValueError(
                    f"halo message field {index} ({view.kind}) carries "
                    f"{view.elements(rows)} elements, exceeding the uint32 CUDA "
                    "addressing limit"
                )
        nbytes = self._largest_message(fields, layouts)
        if nbytes > self.capacity:
            widths = {
                f"{v.kind} field {i}": v.elements(1) * v.size
                for i, v in enumerate(views)
            }
            raise ValueError(
                f"a halo message holds {nbytes} bytes, more than the "
                f"{self.capacity}-byte slot sized at startup for rows of at "
                f"most {self.row_bytes} bytes (these fields' rows: {widths} "
                "bytes); exchange fewer or narrower fields per call"
            )

    def _check(
        self,
        tensor: torch.Tensor,
        layout: FieldLayout,
        mode: str,
        clearing: bool = False,
    ) -> None:
        if layout.kind not in self.plan.kinds:
            raise ValueError(f"the halo has no {layout.kind} rows")
        view = _View.of(tensor, layout)
        if view.extent != self.plan.extent(layout.kind):
            raise ValueError(
                f"a {layout.kind} field holds {view.extent} rows along its "
                f"decomposed axis; this rank stores {self.plan.extent(layout.kind)}"
            )
        if mode == "accumulate" and not clearing and tensor.dtype not in _ADD_TYPES:
            raise ValueError(
                f"accumulate exchanges add float32, float64, int32 or int64 "
                f"fields, not {tensor.dtype}"
            )


__all__ = [
    "CHUNK",
    "DEPTH",
    "KINDS",
    "LINKS",
    "MAX_FIELDS",
    "SLOT_FIELDS",
    "FieldLayout",
    "HaloPlan",
    "HaloRuntime",
    "RowLayout",
    "code_layout",
    "slab_kind",
    "slab_kind_index",
    "covers",
    "deeper",
    "ghost_rows",
    "layout_code",
    "occurrences",
    "partition_layouts",
    "read_depth",
]
