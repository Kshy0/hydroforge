# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Triton side of :mod:`hydroforge.kernels.slots`."""

import triton
import triton.language as tl


@triton.jit
def take_slot_inline(taken_ptr, slots):
    """A free slot, the program's until :func:`return_slot_inline`."""
    slot = tl.program_id(0) % slots
    while tl.atomic_xchg(taken_ptr + slot, 1) != 0:
        slot = (slot + 1) % slots
    return slot


@triton.jit
def return_slot_inline(taken_ptr, slot):
    # One thread gives the slot back, once every warp is done with it. Triton
    # 3.6 puts no barrier before an atomic by itself.
    tl.debug_barrier()
    tl.atomic_xchg(taken_ptr + slot, 0)


__all__ = ["return_slot_inline", "take_slot_inline"]
