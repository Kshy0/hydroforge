# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Format-agnostic value encoding for stored outputs and checked narrowing."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

LOGICAL_DTYPE_ATTR = "hydroforge_dtype"
COMPLETE_DATA_ATTR = "hydroforge_complete_data"
BOOL_LOGICAL_DTYPE = "bool"
BOOL_STORAGE_DTYPE = np.dtype("u1")
BOOL_READ_DTYPES = frozenset({np.dtype("i1"), np.dtype("u1")})


def logical_dtype_encoding(
    dtype: Any,
    *,
    native_bool: bool = False,
) -> tuple[np.dtype, str | None]:
    """Return physical storage dtype and optional logical dtype marker."""

    normalized = np.dtype(dtype)
    if normalized == np.dtype(np.bool_):
        if native_bool:
            return normalized, None
        return BOOL_STORAGE_DTYPE, BOOL_LOGICAL_DTYPE
    return normalized, None


def decode_logical_array(
    values: Any,
    *,
    logical_dtype: str | None,
    storage_dtype: np.dtype,
    name: str,
    format_label: str = "stored",
) -> np.ndarray | Any:
    """Decode one explicitly marked logical array without implicit casting."""

    if logical_dtype != BOOL_LOGICAL_DTYPE:
        return values
    if storage_dtype == np.dtype(np.bool_):
        if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
            raise ValueError(
                f"boolean {format_label} variable {name!r} contains missing values"
            )
        return np.asarray(values, dtype=np.bool_)
    if storage_dtype not in BOOL_READ_DTYPES:
        raise TypeError(
            f"boolean {format_label} variable {name!r} must use i1/u1 storage; "
            f"got {storage_dtype}"
        )
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError(
            f"boolean {format_label} variable {name!r} contains missing values"
        )
    array = np.asarray(values)
    if array.size and not np.isin(array, (0, 1)).all():
        raise ValueError(
            f"boolean {format_label} variable {name!r} contains values outside 0/1"
        )
    return array.astype(np.bool_, copy=False)


def unpack_values(values: Any, scale: Any, offset: Any) -> Any:
    """Apply CF ``scale_factor`` and ``add_offset`` as netCDF4 applies them.

    The result dtype follows NumPy's promotion with the factors, and both
    identity factors still convert to the dtype of ``scale``.
    """

    if scale is not None and offset is not None:
        if scale != 1 or offset != 0:
            return values * scale + offset
        return values.astype(np.asarray(scale).dtype)
    if scale is not None and scale != 1:
        return values * scale
    if offset is not None and offset != 0:
        return values + offset
    return values


def saved_dtype(
    dtype: torch.dtype,
    save_precision: torch.dtype | None,
    *,
    native_float16: bool = False,
) -> torch.dtype:
    """Return the dtype an output of ``dtype`` is saved in.

    ``save_precision`` applies to floating-point outputs only; 16-bit floats
    the format does not hold are saved as float32.
    """

    if save_precision is not None and dtype.is_floating_point:
        return save_precision
    if dtype is torch.bfloat16 or (dtype is torch.float16 and not native_float16):
        return torch.float32
    return dtype


def _narrowing_limit(source: torch.dtype, target: torch.dtype) -> float | None:
    """Return the finite magnitude bound of a lossy float narrowing, if any."""

    if not (source.is_floating_point and target.is_floating_point):
        raise TypeError(
            f"unsupported statistics output conversion from {source} to {target}"
        )
    limit = torch.finfo(target).max
    return limit if limit < torch.finfo(source).max else None


def narrowing_flag(
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    name: str,
) -> tuple[torch.Tensor, str, str] | None:
    """Return the device flag of finite values outside the target range.

    ``None`` when ``target_dtype`` holds every value of the tensor's dtype.
    ``tensor`` holds logical values; encoded storage is decoded by its owner.
    The magnitude is compared before rounding: a value that would round to
    the target's largest finite value is still outside its range.
    """

    source = tensor.detach()
    if source.dtype == target_dtype:
        return None
    limit = _narrowing_limit(source.dtype, target_dtype)
    if limit is None:
        return None
    if source.numel():
        magnitude = torch.nan_to_num(source, nan=0.0, posinf=0.0, neginf=0.0)
        outside = magnitude.abs_().amax() > limit
    else:
        outside = torch.zeros((), dtype=torch.bool, device=source.device)
    return outside, name, str(target_dtype).removeprefix("torch.")


def raise_narrowing_failures(
    flags: tuple[tuple[torch.Tensor, str, str], ...] | list,
    observed: list[bool] | None = None,
) -> None:
    """Raise the first failed narrowing check; ``observed`` holds host values.

    Without ``observed`` the flags are read back in one device transfer.
    """

    if not flags:
        return
    if observed is None:
        device = flags[0][0].device
        observed = (
            torch.stack([failure.to(device=device) for failure, _name, _label in flags])
            .cpu()
            .tolist()
        )
    for outside, (_failure, name, label) in zip(observed, flags, strict=True):
        if outside:
            raise OverflowError(
                f"statistics output {name!r} contains values outside {label} range"
            )
