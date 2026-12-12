# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Host-only rank transport bootstrapped through the trusted process group."""

from __future__ import annotations

import atexit
import json
import os
import secrets
import socket
import struct
import tempfile
from typing import Any

import torch.distributed as dist

from hydroforge.parallel.topology import gather_topology, node_label

_ROW_STRUCT = struct.Struct("<8q")
_ROW_BYTES = _ROW_STRUCT.size
_HELLO = struct.Struct("<I32s")
_MAX_RECORD_BYTES = 64 << 20
_U64_STRUCT = struct.Struct("<Q")
_BOOTSTRAP_TIMEOUT = 30.0


def _recv_exact(conn: socket.socket, buf: bytearray | memoryview, size: int) -> None:
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    got = 0
    while got < size:
        n = conn.recv_into(mv[got:size])
        if n == 0:
            raise EOFError("control-plane peer closed connection")
        got += n


def _recv_bytes(conn: socket.socket) -> bytes:
    header = bytearray(_U64_STRUCT.size)
    _recv_exact(conn, header, _U64_STRUCT.size)
    (length,) = _U64_STRUCT.unpack(header)
    if length > _MAX_RECORD_BYTES:
        raise ValueError("control-plane record exceeds 64 MiB")
    if length == 0:
        return b""
    payload = bytearray(length)
    _recv_exact(conn, payload, length)
    return bytes(payload)


def _send_bytes(conn: socket.socket, data: bytes) -> None:
    if len(data) > _MAX_RECORD_BYTES:
        raise ValueError("control-plane record exceeds 64 MiB")
    conn.sendall(_U64_STRUCT.pack(len(data)))
    if data:
        conn.sendall(data)


def _accept_children(
    server: socket.socket, expected: dict[int, bytes]
) -> dict[int, socket.socket]:
    """Verify a one-use per-rank ticket shared through WORLD during setup."""

    accepted = {}
    try:
        for _ in range(len(expected)):
            conn, _ = server.accept()
            try:
                if server.family == socket.AF_INET:
                    _configure_tcp(conn)
                conn.settimeout(_BOOTSTRAP_TIMEOUT)
                hello = bytearray(_HELLO.size)
                _recv_exact(conn, hello, len(hello))
                member, ticket = _HELLO.unpack(hello)
                if member in accepted or not secrets.compare_digest(
                    ticket, expected[member]
                ):
                    raise OSError("invalid control-plane member")
                conn.settimeout(None)
                accepted[member] = conn
            except BaseException:
                conn.close()
                raise
    except BaseException:
        for conn in accepted.values():
            conn.close()
        raise
    return accepted


def _configure_tcp(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _resolve_control_host(all_same_physical_host: bool) -> str:
    if all_same_physical_host:
        return "127.0.0.1"
    override = os.environ.get("HYDROFORGE_CONTROL_ADDR", "").strip()
    if override:
        return override
    master = os.environ.get("MASTER_ADDR", "").strip()
    if master and master not in {"127.0.0.1", "localhost", "::1"}:
        return master
    return socket.gethostname()


class _SocketControlPlane:
    """Hierarchical host-only socket control plane (AF_UNIX intra-node, TCP_NODELAY inter-node).

    Replaces Gloo's linear TCP ring for 64-byte rank-agreement rows and
    full-record error exchanges while staying completely off accelerator streams.
    """

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        local_members: tuple[int, ...],
        parent: socket.socket | None,
        local_children: list[tuple[int, socket.socket]],
        remote_children: list[tuple[tuple[int, ...], socket.socket]],
    ) -> None:
        self.rank = rank
        self.world = world
        self.local_members = local_members
        self._parent = parent
        self._local_children = local_children
        self._remote_children = remote_children
        self._sockets: list[socket.socket] = []
        if parent is not None:
            self._sockets.append(parent)
        self._sockets.extend(conn for _, conn in local_children)
        self._sockets.extend(conn for _, conn in remote_children)
        self._row_buf = bytearray(_ROW_BYTES)
        self._node_buf = bytearray(_ROW_BYTES * len(local_members))
        self._node_mv = memoryview(self._node_buf)
        self._all_buf = bytearray(_ROW_BYTES * world)
        self._all_mv = memoryview(self._all_buf)
        self._remote_bufs = [
            bytearray(_ROW_BYTES * len(members)) for members, _ in remote_children
        ]
        self._timeout: float | None = None
        self._closed = False
        atexit.register(self.close)

    @classmethod
    def connect(cls) -> _SocketControlPlane | None:
        """Bootstrap the hierarchical socket plane over WORLD; return None on fallback."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        if world <= 1:
            return None

        phys_labels: list[Any] = [None] * world
        dist.all_gather_object(phys_labels, node_label())
        topo = gather_topology()
        my_node = topo.nodes[rank]
        local_members = topo.members(my_node)
        local_leader = local_members[0]
        all_leaders = [topo.members(n)[0] for n in range(topo.node_count)]
        all_same_phys = len(set(phys_labels)) == 1
        use_unix = (
            hasattr(socket, "AF_UNIX")
            and len({phys_labels[r] for r in local_members}) == 1
        )

        local_srv: socket.socket | None = None
        tcp_srv: socket.socket | None = None
        unix_dir: str | None = None
        unix_path: str | None = None
        ticket = secrets.token_bytes(32)
        my_endpoint: dict[str, Any] = {"ticket": ticket}
        parent: socket.socket | None = None
        local_children: list[tuple[int, socket.socket]] = []
        remote_children: list[tuple[tuple[int, ...], socket.socket]] = []
        ok = True

        try:
            if rank == local_leader and len(local_members) > 1:
                if use_unix:
                    unix_dir = tempfile.mkdtemp(prefix="hf-ctl-")
                    unix_path = os.path.join(unix_dir, "s")
                    local_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    local_srv.bind(unix_path)
                    local_srv.listen(len(local_members))
                    local_srv.settimeout(_BOOTSTRAP_TIMEOUT)
                    my_endpoint["local"] = ("unix", unix_path)
                else:
                    local_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    local_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    local_srv.bind(("127.0.0.1", 0))
                    local_srv.listen(len(local_members))
                    local_srv.settimeout(_BOOTSTRAP_TIMEOUT)
                    my_endpoint["local"] = (
                        "tcp",
                        ("127.0.0.1", local_srv.getsockname()[1]),
                    )

            if rank == 0 and len(all_leaders) > 1:
                tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                host = _resolve_control_host(all_same_phys)
                tcp_srv.bind((host, 0))
                tcp_srv.listen(len(all_leaders))
                tcp_srv.settimeout(_BOOTSTRAP_TIMEOUT)
                my_endpoint["tcp"] = (host, tcp_srv.getsockname()[1])
        except OSError:
            ok = False

        endpoints: list[Any] = [None] * world
        dist.all_gather_object(endpoints, my_endpoint if ok else None)
        if any(ep is None for ep in endpoints):
            ok = False

        if ok:
            try:
                if rank != local_leader:
                    kind, addr = endpoints[local_leader]["local"]
                    if kind == "unix":
                        parent = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    else:
                        parent = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        _configure_tcp(parent)
                    parent.settimeout(_BOOTSTRAP_TIMEOUT)
                    parent.connect(addr)
                    parent.sendall(_HELLO.pack(rank, ticket))
                    parent.settimeout(None)
                elif local_srv is not None:
                    accepted_local = _accept_children(
                        local_srv,
                        {r: endpoints[r]["ticket"] for r in local_members[1:]},
                    )
                    local_children = [(r, accepted_local[r]) for r in local_members[1:]]

                if rank == local_leader and rank != 0:
                    host, port = endpoints[0]["tcp"]
                    parent = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    _configure_tcp(parent)
                    parent.settimeout(_BOOTSTRAP_TIMEOUT)
                    parent.connect((host, port))
                    parent.sendall(_HELLO.pack(my_node, ticket))
                    parent.settimeout(None)
                elif tcp_srv is not None:
                    accepted_remote = _accept_children(
                        tcp_srv,
                        {
                            n: endpoints[r]["ticket"]
                            for n, r in enumerate(all_leaders)
                            if n
                        },
                    )
                    remote_children = [
                        (topo.members(node_id), accepted_remote[node_id])
                        for node_id in range(1, topo.node_count)
                    ]
            except (OSError, EOFError, KeyError):
                ok = False

        # Close listening sockets and remove temporary AF_UNIX path immediately.
        for srv in (local_srv, tcp_srv):
            if srv is not None:
                try:
                    srv.close()
                except OSError:
                    pass
        if unix_path is not None:
            try:
                os.unlink(unix_path)
            except OSError:
                pass
        if unix_dir is not None:
            try:
                os.rmdir(unix_dir)
            except OSError:
                pass

        ready: list[Any] = [None] * world
        dist.all_gather_object(ready, ok)
        if not all(ready):
            for conn in (
                *([] if parent is None else [parent]),
                *(c for _, c in local_children),
                *(c for _, c in remote_children),
            ):
                try:
                    conn.close()
                except OSError:
                    pass
            return None

        return cls(
            rank=rank,
            world=world,
            local_members=local_members,
            parent=parent,
            local_children=local_children,
            remote_children=remote_children,
        )

    def _set_timeout(self, timeout: float | None) -> None:
        if timeout == self._timeout:
            return
        for sock in self._sockets:
            sock.settimeout(timeout)
        self._timeout = timeout

    def all_gather_rows(
        self, row: tuple[int, ...], *, timeout: float | None = None
    ) -> list[list[int]]:
        if self._closed:
            raise RuntimeError("distributed socket control plane is closed")
        try:
            self._set_timeout(timeout)
            _ROW_STRUCT.pack_into(self._row_buf, 0, *row)
            if self.rank == 0:
                self._all_mv[0:_ROW_BYTES] = self._row_buf
                for child_rank, conn in self._local_children:
                    off = child_rank * _ROW_BYTES
                    _recv_exact(conn, self._all_mv[off : off + _ROW_BYTES], _ROW_BYTES)
                for (members, conn), rbuf in zip(
                    self._remote_children, self._remote_bufs, strict=True
                ):
                    _recv_exact(conn, rbuf, len(rbuf))
                    rmv = memoryview(rbuf)
                    for idx, member_rank in enumerate(members):
                        src_off = idx * _ROW_BYTES
                        dst_off = member_rank * _ROW_BYTES
                        self._all_mv[dst_off : dst_off + _ROW_BYTES] = rmv[
                            src_off : src_off + _ROW_BYTES
                        ]
                for _, conn in self._remote_children:
                    conn.sendall(self._all_buf)
                for _, conn in self._local_children:
                    conn.sendall(self._all_buf)
            elif self.rank == self.local_members[0]:
                self._node_mv[0:_ROW_BYTES] = self._row_buf
                for idx, (_, conn) in enumerate(self._local_children, start=1):
                    off = idx * _ROW_BYTES
                    _recv_exact(conn, self._node_mv[off : off + _ROW_BYTES], _ROW_BYTES)
                assert self._parent is not None
                self._parent.sendall(self._node_buf)
                _recv_exact(self._parent, self._all_buf, len(self._all_buf))
                for _, conn in self._local_children:
                    conn.sendall(self._all_buf)
            else:
                assert self._parent is not None
                self._parent.sendall(self._row_buf)
                _recv_exact(self._parent, self._all_buf, len(self._all_buf))
        except (OSError, EOFError) as error:
            self.close()
            raise RuntimeError(f"distributed control plane failed: {error}") from error
        return [
            list(_ROW_STRUCT.unpack_from(self._all_buf, r * _ROW_BYTES))
            for r in range(self.world)
        ]

    def all_gather_records(
        self, local: Any, *, timeout: float | None = None
    ) -> list[Any]:
        if self._closed:
            raise RuntimeError("distributed socket control plane is closed")
        try:
            self._set_timeout(timeout)
            if self.rank == 0:
                gathered: list[Any] = [None] * self.world
                gathered[0] = local
                for child_rank, conn in self._local_children:
                    gathered[child_rank] = json.loads(_recv_bytes(conn))
                for members, conn in self._remote_children:
                    remote_items = json.loads(_recv_bytes(conn))
                    for member_rank, item in zip(members, remote_items, strict=True):
                        gathered[member_rank] = item
                encoded = json.dumps(gathered).encode()
                for _, conn in self._remote_children:
                    _send_bytes(conn, encoded)
                for _, conn in self._local_children:
                    _send_bytes(conn, encoded)
                return json.loads(encoded)
            if self.rank == self.local_members[0]:
                node_items = [local]
                for _, conn in self._local_children:
                    node_items.append(json.loads(_recv_bytes(conn)))
                assert self._parent is not None
                _send_bytes(
                    self._parent,
                    json.dumps(node_items).encode(),
                )
                encoded = _recv_bytes(self._parent)
                for _, conn in self._local_children:
                    _send_bytes(conn, encoded)
                return json.loads(encoded)
            assert self._parent is not None
            _send_bytes(self._parent, json.dumps(local).encode())
            return json.loads(_recv_bytes(self._parent))
        except (OSError, EOFError, TypeError, ValueError, RecursionError) as error:
            self.close()
            raise RuntimeError(f"distributed control plane failed: {error}") from error

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        for sock in self._sockets:
            try:
                sock.close()
            except OSError:
                pass
        self._sockets.clear()
