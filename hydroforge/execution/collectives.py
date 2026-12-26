# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Explicit distributed operators for model code.

Collectives run wherever model code runs: managed steps (recorded once in a
compiled substep, replayed every iteration), ``initialize_model_state``
(after every rank built its partition, slab and halo) and between-steps
bodies. Every rank must call the same collectives in the same order; each
call is one event of the runtime's rank channel, which checks the order and
tensor ABI and carries a peer's failure to the ranks waiting for it. On a
single-rank runtime every collective is the identity and records nothing,
so models call them unconditionally.

Every collective goes through one batched path: a batch costs a single
handshake and, when the communication backend supports it, one coalescing
group rather than one of each per tensor. ``reduce_`` and ``all_reduce_``
are its one-tensor spellings.

A recorded ``all_reduce_`` of model tensors on CUDA ranks runs as a
registered kernel instead, over the fastest transport of its process group
(:mod:`hydroforge.kernels.reduce`): capturable, with no handshake before
each launch. Eagerly, only the peer-to-peer kernels replace the collective.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
from pydantic import Field, PrivateAttr, model_validator

from hydroforge.core.devices import memory_start
from hydroforge.core.identity import digest63
from hydroforge.core.validation import HydroForgeModel
from hydroforge.execution.channel import (
    ENSEMBLE_COLLECTIVE_FLAG,
    require_process_group,
)
from hydroforge.execution.context import ACTIVE_MODEL
from hydroforge.kernels.calls import compiled_operator_entry, recording_sink
from hydroforge.parallel.launch import communication_backend
from hydroforge.parallel.mesh import ParallelAxis
from hydroforge.parallel.ordered import ordered_keys_, restore_ordered_

Reduction = Literal["min", "max", "sum"]

_DTYPE_CODES = {
    dtype: index
    for index, dtype in enumerate(
        (
            torch.uint8,
            torch.int8,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.float32,
            torch.float64,
            torch.bfloat16,
        ),
        start=1,
    )
}
# MPS physics communicates through Gloo using explicit CPU staging.
_ABI_DEVICE_CODES = {"cpu": 1, "cuda": 2, "xpu": 3, "mps": 4}
_REDUCTIONS = {
    "min": (0, dist.ReduceOp.MIN),
    "max": (1, dist.ReduceOp.MAX),
    "sum": (2, dist.ReduceOp.SUM),
}


class _CollectiveRequest(HydroForgeModel):
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor]
    operation: Literal["all_reduce", "reduce"]
    reduction: Reduction
    destination: int | None = Field(default=None, ge=0)
    scope: ParallelAxis = "spatial"

    _abis: tuple[tuple[int, int, int], ...] = PrivateAttr()

    @model_validator(mode="after")
    def _validate_collective(self):
        batch = tuple(self.tensors)
        if self.operation == "all_reduce" and self.destination is not None:
            raise ValueError("all_reduce does not accept a destination")
        if self.operation == "reduce" and self.destination is None:
            raise ValueError("reduce requires a destination")
        devices = {tensor.device for tensor in batch}
        if len(devices) > 1:
            raise ValueError(
                f"{self.operation} tensors must share one device, got "
                f"{sorted(map(str, devices))}"
            )
        self._abis = tuple(
            _tensor_abi(tensor, operation=self.operation) for tensor in batch
        )
        _reject_overlap(batch, operation=self.operation)
        object.__setattr__(self, "tensors", batch)
        return self

    @property
    def abis(self) -> tuple[tuple[int, int, int], ...]:
        return self._abis


def _tensor_abi(
    tensor: torch.Tensor,
    *,
    operation: str,
) -> tuple[int, int, int]:
    """Validate and encode the process-group-independent tensor ABI."""

    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f"{operation} tensor must be contiguous and strided")
    if tensor.numel() < 1:
        raise ValueError(f"{operation} tensor must be non-empty")
    try:
        dtype_code = _DTYPE_CODES[tensor.dtype]
    except KeyError as error:
        raise ValueError(
            f"{operation} does not support tensor dtype {tensor.dtype}"
        ) from error
    try:
        device_code = _ABI_DEVICE_CODES[tensor.device.type]
    except KeyError as error:
        raise ValueError(
            f"{operation} does not support device {tensor.device.type!r}"
        ) from error
    return dtype_code, tensor.numel(), device_code


def _reject_overlap(batch: Sequence[torch.Tensor], *, operation: str) -> None:
    """Reject a batch whose tensors share elements.

    The batch reduces in place, and a floating minimum or maximum encodes
    each tensor in place before any collective runs (its result lands after
    the coalescing group): a tensor reached twice would be encoded twice.
    """

    if len(batch) < 2:
        return
    # Contiguous tensors occupy comparable, half-open ranges of one memory.
    spans = []
    for tensor in batch:
        memory, start = memory_start(tensor)
        spans.append((memory, start, start + tensor.numel() * tensor.element_size()))
    spans.sort()
    for (memory, _, stop), (other, start, _) in zip(spans, spans[1:], strict=False):
        if memory == other and start < stop:
            raise ValueError(
                f"{operation} tensors must not share elements: pass each tensor once"
            )


def _batch_signature(
    abis: Sequence[tuple[int, int, int]],
    reduction: Reduction,
    destination: int | None,
) -> tuple[int, int, int]:
    """Fold a whole batch into the three-int managed-step signature.

    Slots 0 and 2 carry the batch length and total element count; slot 1 hashes
    each tensor's ABI in order, so any cross-rank difference is still rejected.
    """

    digest = digest63((_REDUCTIONS[reduction][0], destination, tuple(abis)))
    return len(abis), digest, sum(abi[1] for abi in abis)


def _validate_collective_environment(
    device: torch.device | None,
    *,
    operation: str,
    destination: int | None = None,
    group=None,
    group_size: int | None = None,
) -> str | None:
    """Validate batch-invariant process-group state; return its backend."""

    if group_size != 1:
        require_process_group(operation)
    group_kwargs = {} if group is None else {"group": group}
    if destination is not None:
        size = dist.get_world_size(**group_kwargs) if group_size is None else group_size
        if not 0 <= destination < size:
            raise ValueError(f"{operation} destination is outside the process group")
    if device is None or group_size == 1:
        return None
    backend = communication_backend(
        dist.get_backend(**group_kwargs), device_type=device.type
    )
    required_device = {"nccl": "cuda", "xccl": "xpu"}
    for backend_name, device_type in required_device.items():
        if backend_name == backend and device.type != device_type:
            raise ValueError(
                f"{operation} with {backend_name.upper()} requires a "
                f"{device_type.upper()} tensor"
            )
    required_backend = {"cuda": "nccl", "xpu": "xccl", "mps": "gloo"}.get(
        device.type,
    )
    if required_backend is not None and required_backend != backend:
        raise ValueError(
            f"{operation} of a {device.type.upper()} tensor requires "
            f"the {required_backend.upper()} process-group backend, got "
            f"{backend}"
        )
    return backend


def _event_kind(
    operation: str,
    reduction: Reduction,
    destination: int | None = None,
) -> int:
    reduction_code = _REDUCTIONS[reduction][0]
    if operation == "all_reduce":
        return 10 + reduction_code
    return 100 + destination * 3 + reduction_code


def _coalescing_group(device: torch.device, backend: str | None, group=None):
    """Group the batch into one NCCL submission when the backend allows it."""

    manager = getattr(dist, "_coalescing_manager", None)
    if manager is None or device.type != "cuda" or backend != "nccl":
        return nullcontext()
    group_kwargs = {} if group is None else {"group": group}
    return manager(device=device, async_ops=False, **group_kwargs)


@dataclass(frozen=True, slots=True)
class _BatchEnvironment:
    """Process-group facts of one recorded batch, resolved once."""

    group: Any
    group_size: int | None
    backend: str | None
    global_destination: int | None
    receives: bool


# (mesh id, scope, operation, destination, device) -> (mesh, world, environment).
# The mesh and default group are compared by identity, so a rebuilt mesh or a
# re-initialized process group resolves afresh.
_ENVIRONMENTS: dict[tuple[Any, ...], tuple[Any, Any, _BatchEnvironment]] = {}


def _batch_environment(
    mesh: Any,
    *,
    scope: ParallelAxis,
    operation: str,
    destination: int | None,
    device: torch.device | None,
) -> _BatchEnvironment:
    world = dist.group.WORLD if dist.is_available() and dist.is_initialized() else None
    key = (id(mesh), scope, operation, destination, device)
    cached = _ENVIRONMENTS.get(key)
    if cached is not None and cached[0] is mesh and cached[1] is world:
        return cached[2]
    if mesh is None and scope == "ensemble":
        raise ValueError("ensemble collectives require an EnsembleParallel mesh")
    group = None if mesh is None else mesh.group(scope)
    group_size = (
        None
        if mesh is None
        else mesh.spatial_partitions
        if scope == "spatial"
        else mesh.ensemble_partitions
    )
    backend = _validate_collective_environment(
        device,
        operation=operation,
        destination=destination,
        group=group,
        group_size=group_size,
    )
    global_destination = destination
    if destination is not None and mesh is not None:
        ranks = mesh.rank_groups(scope)[
            mesh.ensemble_rank if scope == "spatial" else mesh.spatial_rank
        ]
        global_destination = ranks[destination]
    receives = destination is None or (
        group_size != 1 and dist.get_rank() == global_destination
    )
    environment = _BatchEnvironment(
        group, group_size, backend, global_destination, receives
    )
    # Keep only the current mesh and process group: a stale entry would
    # otherwise retain a released mesh and its groups.
    for stale in [
        other
        for other, (owner, group_world, _environment) in _ENVIRONMENTS.items()
        if owner is not mesh or group_world is not world
    ]:
        del _ENVIRONMENTS[stale]
    _ENVIRONMENTS[key] = (mesh, world, environment)
    return environment


def _run_validated_batch(
    tensors: tuple[torch.Tensor, ...],
    abis: tuple[tuple[int, int, int], ...],
    *,
    operation: str,
    reduction: Reduction,
    destination: int | None,
    scope: ParallelAxis = "spatial",
    device: tuple[Any, str] | None = None,
) -> None:
    """Synchronize once and launch one already validated batch.

    ``device`` (a reducer and transport) reduces the batch on the device
    instead of the process group.
    """

    execution = ACTIVE_MODEL.get()
    if execution is None:
        raise RuntimeError(
            "HydroForge collectives may be called only from model code: a "
            "managed step, initialize_model_state, a @between_steps method or "
            "an update_structure hook"
        )
    runtime = execution.runtime
    _code, op = _REDUCTIONS[reduction]
    environment = _batch_environment(
        runtime.plan.parallel,
        scope=scope,
        operation=operation,
        destination=destination,
        device=tensors[0].device if tensors else None,
    )
    # The handshake runs even for an empty batch: a rank that contributes no
    # tensors must still be seen to disagree with one that does.
    runtime.channel.event(
        _event_kind(operation, reduction, destination)
        | (ENSEMBLE_COLLECTIVE_FLAG if scope == "ensemble" else 0),
        _batch_signature(abis, reduction, destination),
    )
    if not tensors or environment.group_size == 1:
        return
    if device is not None:
        reducer, transport = device
        for tensor in tensors:
            reducer.all_reduce(tensor, reduction, transport)
        return
    group = environment.group
    group_kwargs = {} if group is None else {"group": group}
    staged = []
    try:
        with _coalescing_group(tensors[0].device, environment.backend, **group_kwargs):
            for tensor in tensors:
                # cpu() decodes emulated storage; never reduce its integer
                # carrier.
                staging = tensor.cpu() if tensor.device.type == "mps" else tensor
                # The libraries' float minimum drops a NaN; the keys keep it.
                keys = ordered_keys_(staging, reduction)
                staged.append((tensor, staging, keys))
                carrier = staging if keys is None else keys
                if destination is None:
                    dist.all_reduce(carrier, op=op, **group_kwargs)
                else:
                    dist.reduce(
                        carrier,
                        dst=environment.global_destination,
                        op=op,
                        **group_kwargs,
                    )
    finally:
        # A coalescing group launches its collectives as it closes: decode
        # after. A failed collective still decodes, so no float32/float64
        # tensor is left holding keys.
        for tensor, staging, keys in staged:
            if keys is not None and (staging is tensor or environment.receives):
                restore_ordered_(staging, keys)
    for tensor, staging, _keys in staged:
        if staging is not tensor and environment.receives:
            tensor.copy_(staging)


def _device_reduction(request: _CollectiveRequest) -> tuple[Any, str] | None:
    """The reducer and transport serving ``request`` as a kernel, or ``None``."""

    execution = ACTIVE_MODEL.get()
    tensors = request.tensors
    if (
        execution is None
        or request.operation != "all_reduce"
        or not tensors
        or tensors[0].device.type != "cuda"
    ):
        return None
    recording = recording_sink() is not None
    if recording and (
        execution.executor.name == "eager"
        or not all(execution.is_model_tensor(tensor) for tensor in tensors)
    ):
        # A recorded kernel binds model tensors; temporaries keep the
        # recorded collective, and so do eager steps, which capture nothing
        # and may carry gradients the replay must reject.
        return None
    environment = _batch_environment(
        execution.runtime.plan.parallel,
        scope=request.scope,
        operation=request.operation,
        destination=None,
        device=tensors[0].device,
    )
    group = environment.group if environment.group is not None else dist.group.WORLD
    if environment.group_size == 1 or dist.get_world_size(group) == 1:
        return None
    reducer = execution.reducer(group, tensors[0].device)
    transport = reducer.transport(tensors, request.reduction)
    if transport is None or (transport == "nccl" and not recording):
        # Eagerly, NCCL is the process-group collective itself.
        return None
    return reducer, transport


def _reject_gradients(operation: str, tensors: Iterable[torch.Tensor]) -> None:
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise ValueError(
            f"{operation}_ is not differentiable: autograd would keep the "
            "gradient of this rank's value; detach the tensor, or reduce it with "
            "an autograd function"
        )


def _submit_collective(request: _CollectiveRequest) -> None:
    execution = ACTIVE_MODEL.get()
    if execution is not None and execution.runtime.plan.world_size == 1:
        # One rank: every reduction is the identity, so nothing is recorded
        # and a substep loop stays one captured graph.
        return
    _reject_gradients(request.operation, request.tensors)
    device = _device_reduction(request)
    recorder = recording_sink()
    if recorder is not None and request.scope == "ensemble":
        recorder.ensemble_coupled = True
    if recorder is not None and device is not None:
        # A kernel per tensor: the recorded loop stays capturable.
        reducer, transport = device
        for tensor in request.tensors:
            reducer.all_reduce(tensor, request.reduction, transport)
        return
    if recorder is not None:
        recorder.record_collective_batch(
            request.tensors,
            request.abis,
            request.reduction,
            operation=request.operation,
            destination=request.destination,
            scope=request.scope,
        )
        return
    _run_validated_batch(
        request.tensors,
        request.abis,
        operation=request.operation,
        reduction=request.reduction,
        destination=request.destination,
        scope=request.scope,
        device=device,
    )


def launch_recorded_collective_batch(
    tensors: tuple[torch.Tensor, ...],
    abis: tuple[tuple[int, int, int], ...],
    *,
    operation: str,
    reduction: Reduction,
    destination: int | None,
    scope: ParallelAxis = "spatial",
) -> None:
    """Replay one compiled batch without repeating its tensor ABI checks.

    The recording ran without autograd, so only here do temporaries of a
    differentiable step show that they carry gradients.
    """

    _reject_gradients(operation, tensors)
    _run_validated_batch(
        tensors,
        abis,
        operation=operation,
        reduction=reduction,
        destination=destination,
        scope=scope,
    )


@compiled_operator_entry
def all_reduce_(
    tensor: torch.Tensor, *, reduction: Reduction, scope: ParallelAxis = "spatial"
) -> None:
    """Apply an in-place distributed reduction as an explicit IR operator.

    Unlike calling ``torch.distributed`` directly inside a lexical substep,
    this operation is recorded once and replayed on every physical iteration.
    """

    _submit_collective(
        _CollectiveRequest(
            tensors=(tensor,),
            operation="all_reduce",
            reduction=reduction,
            scope=scope,
        )
    )


@compiled_operator_entry
def all_reduce_many_(
    tensors: Sequence[torch.Tensor],
    *,
    reduction: Reduction = "sum",
    scope: ParallelAxis = "spatial",
) -> None:
    """All-reduce a batch behind one handshake and one coalescing group."""

    _submit_collective(
        _CollectiveRequest(
            tensors=tensors,
            operation="all_reduce",
            reduction=reduction,
            scope=scope,
        )
    )


@compiled_operator_entry
def reduce_(
    tensor: torch.Tensor,
    *,
    destination: int,
    reduction: Reduction = "sum",
    scope: ParallelAxis = "spatial",
) -> None:
    """Reduce one tensor to ``destination`` through the managed-step protocol."""

    _submit_collective(
        _CollectiveRequest(
            tensors=(tensor,),
            operation="reduce",
            reduction=reduction,
            destination=destination,
            scope=scope,
        )
    )


@compiled_operator_entry
def reduce_many_(
    tensors: Sequence[torch.Tensor],
    *,
    destination: int,
    reduction: Reduction = "sum",
    scope: ParallelAxis = "spatial",
) -> None:
    """Reduce a batch to ``destination`` behind one handshake.

    All tensors must share a device, and every rank must supply the same batch
    length, order and ABI; a mismatch raises at the handshake, not in NCCL.
    """

    _submit_collective(
        _CollectiveRequest(
            tensors=tensors,
            operation="reduce",
            reduction=reduction,
            destination=destination,
            scope=scope,
        )
    )
