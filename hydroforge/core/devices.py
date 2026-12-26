# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Device predicates shared by kernel binding and execution."""

import torch


def devices_match(actual: torch.device, expected: torch.device) -> bool:
    if actual.type != expected.type:
        return False
    if actual.type == "cpu":
        # PyTorch accepts cpu:N but CPU tensors have no selectable index.
        return True
    if actual.type == "mps":
        # PyTorch commonly reports an MPS tensor as ``mps:0`` even when the
        # requested model device was the equivalent singleton spelling
        # ``mps``.  MPS exposes no selectable multi-device index today.
        return actual.index in {None, 0} and expected.index in {None, 0}
    return expected.index is None or actual.index == expected.index


def memory_start(tensor: torch.Tensor) -> tuple[int, int]:
    """Where the bytes of ``tensor`` start on its device, as (memory, byte).

    Two tensors of one device can share bytes only within one memory. On CPU
    and CUDA that is the whole address space: independent ``from_numpy`` calls
    may wrap the same bytes in distinct storages. An MPS ``data_ptr`` is its
    Metal buffer's handle, not an address (handles of separate buffers lie a
    few hundred bytes apart), so there every storage is a memory of its own.
    """

    if tensor.device.type == "mps":
        offset = tensor.storage_offset() * tensor.element_size()
        return tensor.untyped_storage()._cdata, offset
    return 0, tensor.data_ptr()
