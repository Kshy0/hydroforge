# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""NaN-propagating minimum and maximum through library collectives.

The device all-reductions (``all_reduce.cu`` and their Triton twins) let a
NaN on any rank win a minimum or maximum, so a rank whose state diverged
stops every rank. NCCL and Gloo reduce floats with ``fmin``/``fmax``, which
drop a NaN when another rank holds a number. Their collectives therefore
reduce floating minima and maxima as order-preserving integer keys
instead: an IEEE-754 bit pattern with its magnitude bits flipped when the
sign is set orders as the float does (``-inf < ... < -0 < +0 < ... < +inf``),
and a NaN becomes the smallest key of a minimum or the largest of a maximum.
Integer minima and maxima are exact on every library, one collective carries
the keys, and decoding the winning key restores the winning value bit for
bit (a NaN winner decodes to a NaN).
"""

from __future__ import annotations

import torch

# Floating dtype -> its bit pattern and the integer key the collective reduces.
# 16-bit keys ride in int32: NCCL has no int16 reduction.
_KEYS = {
    torch.float64: (torch.int64, torch.int64),
    torch.float32: (torch.int32, torch.int32),
    torch.float16: (torch.int16, torch.int32),
    torch.bfloat16: (torch.int16, torch.int32),
}


def ordered_keys_(tensor: torch.Tensor, reduction: str) -> torch.Tensor | None:
    """Encode ``tensor`` for a NaN-propagating ``reduction``; the keys to reduce.

    ``None`` when the reduction needs no keys (a sum, or integer elements).
    Float32 and float64 tensors are encoded in place, so the returned keys
    alias ``tensor`` and it holds keys until :func:`restore_ordered_` runs.
    """

    if reduction not in ("min", "max") or tensor.dtype not in _KEYS:
        return None
    bits_dtype, key_dtype = _KEYS[tensor.dtype]
    width = torch.iinfo(bits_dtype).bits
    nan = torch.isnan(tensor)
    keys = tensor.view(bits_dtype)
    if key_dtype != bits_dtype:
        keys = keys.to(key_dtype)  # sign-extends the bit pattern
    shift = torch.iinfo(key_dtype).bits - 1
    keys.bitwise_xor_((keys >> shift).bitwise_and_((1 << (width - 1)) - 1))
    extreme = -(1 << (width - 1)) if reduction == "min" else (1 << (width - 1)) - 1
    keys.masked_fill_(nan, extreme)
    return keys


def restore_ordered_(tensor: torch.Tensor, keys: torch.Tensor) -> None:
    """Decode reduced ``keys`` (from :func:`ordered_keys_`) back into ``tensor``."""

    bits_dtype, key_dtype = _KEYS[tensor.dtype]
    width = torch.iinfo(bits_dtype).bits
    shift = torch.iinfo(key_dtype).bits - 1
    keys.bitwise_xor_((keys >> shift).bitwise_and_((1 << (width - 1)) - 1))
    if key_dtype != bits_dtype:
        tensor.view(bits_dtype).copy_(keys)


__all__ = ["ordered_keys_", "restore_ordered_"]
