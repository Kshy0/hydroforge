# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Scratch in slots: memory for what a GPU runs at once, not for all it launches.

A CUDA kernel with large local arrays costs far more memory than it uses: the
driver reserves the largest stack of any kernel for every thread the device can
hold, and keeps it. A Triton program has no stack at all, so its scratch is a
workspace, and one with room for every item grows with the grid. Both can take
the arrays from a workspace of slots instead. A warp (CUDA) or a program (Triton)
claims a free slot when it starts and gives it back when it ends; one that finds
none waits, so the number of slots affects speed but never results.

:func:`with_slots` adds the workspace to a kernel's ABI, :func:`running_slots`
counts the slots, and the device side is ``slots.cuh`` (:data:`SLOTS_HEADER`)
or :mod:`hydroforge.kernels.triton_slots`. ``slots.cuh`` serves NVIDIA warps
only and does not compile for AMD. A kernel with slots in only some
backends declares them through ``BackendRegistry(backend_specs=...)``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from hydroforge.kernels.spec import KernelSpec, KernelWorkspace, constant

SLOTS_HEADER = Path(__file__).with_name("slots.cuh")
"""CUDA side: ``CudaSource(..., inline_includes=(SLOTS_HEADER,))`` and
``#include "slots.cuh"``."""


def running_slots(device: torch.device, launched: int, per_unit: int) -> int:
    """Slots for ``launched`` warps or programs on ``device``.

    ``per_unit`` is how many of them one multiprocessor runs at once; no more
    slots than launched warps are ever in use.
    """
    if device.type != "cuda":
        return launched
    units = torch.cuda.get_device_properties(device).multi_processor_count
    return min(launched, per_unit * units)


def with_slots(
    spec: KernelSpec,
    name: str,
    *,
    key: str,
    shape: tuple[str | int, ...],
    dtype: str = "precision",
    lanes: int = 1,
    constants: tuple[str, ...] = (),
) -> KernelSpec:
    """``spec`` with a workspace of slots, each holding ``shape``.

    Adds ``{name}_ptr``, ``{name}_taken_ptr`` (the claims) and ``{name}_slots``,
    which binds like any scalar: a model field, usually :func:`running_slots`.
    ``lanes`` threads share a slot, their elements next to each other: 32 for a
    CUDA warp. ``constants`` names the dimensions of ``shape`` the device code
    needs that ``spec`` does not declare. Kernels with the same ``key`` share one
    workspace and must agree on everything here.
    """
    slots = f"{name}_slots"
    parameters = {
        f"{name}_ptr": "read_write",
        f"{name}_taken_ptr": "read_write",
        slots: "index",
        **{dimension: constant("int32") for dimension in constants},
    }
    if repeated := sorted(parameters.keys() & spec.parameters.keys()):
        raise ValueError(f"{spec.name}: slots repeat parameter(s) {repeated}")
    fields = {field: getattr(spec, field) for field in KernelSpec.model_fields}
    fields["parameters"] = {**spec.parameters, **parameters}
    fields["workspace"] = {
        **spec.workspace,
        f"{name}_ptr": KernelWorkspace(
            key=key,
            dtype=dtype,
            shape=(slots, *shape, *((lanes,) if lanes > 1 else ())),
        ),
        f"{name}_taken_ptr": KernelWorkspace(
            key=f"{key}_taken", dtype="int32", shape=(slots,)
        ),
    }
    return KernelSpec(**fields)


__all__ = ["SLOTS_HEADER", "running_slots", "with_slots"]
