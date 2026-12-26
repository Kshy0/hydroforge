# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""ADIOS2 BP5 configuration options and compression operator probing."""

from __future__ import annotations

from functools import cache
from typing import Literal

from pydantic import Field, model_validator

from hydroforge.core.validation import FrozenMapping, HydroForgeModel
from hydroforge.io.backends import require_optional_package

Adios2Compressor = Literal["auto", "blosc", "bzip2", "zfp", "sz", "none"]
Adios2AsyncWrite = Literal["off", "naive", "guided"]

BP5_BACKEND_ATTR = "hydroforge_backend"
BP5_BACKEND_VALUE = "adios2_bp5"
# Store attributes: the names of the outputs (or input variables) it holds,
# and the named dimension lengths of a construction input.
BP5_VARIABLES_ATTR = "hydroforge_variables"
BP5_DIMENSIONS_ATTR = "hydroforge_dimensions"
# JSON {dtype, shape} of a string variable, which BP5 stores as raw bytes.
BP5_STRING_ATTR = "hydroforge_string_dtype"
# Attributes BP5 cannot hold natively (booleans, empty lists and arrays) are
# stored as JSON strings beside a ``{name}/__hf_kind`` marker naming the
# encoding, so no user string is ever mistaken for an encoded value.
BP5_ATTR_KIND_SUFFIX = "/__hf_kind"
BP5_KIND_BOOL = "bool"
BP5_KIND_EMPTY_LIST = "empty_list"
BP5_KIND_EMPTY_ARRAY = "empty_array"

_RESERVED_BP5_PARAMS_LOWER = frozenset(
    {"asyncwrite", "flushstepscount", "directio", "bufferchunksize"}
)

_LOSSY_OPERATORS = frozenset({"zfp", "sz"})

# Parameter keys of ADIOS2's CompressBlosc (built on c-blosc2) and
# CompressBZIP2 operators.
_DEFAULT_OPERATOR_PARAMS: dict[str, dict[str, str]] = {
    "blosc": {"compressor": "zstd", "clevel": "5", "doshuffle": "BLOSC_SHUFFLE"},
    "bzip2": {"blockSize100k": "4"},
}
# Lossless operators compressor="auto" tries, in order.
_AUTO_OPERATORS = ("blosc", "bzip2")


def is_lossy_adios2_operator(op_name: str | None) -> bool:
    """Return True when ``op_name`` is a lossy floating-point compressor."""

    return op_name in _LOSSY_OPERATORS


class Adios2Options(HydroForgeModel):
    """Validated ADIOS2 BP5 configuration for streaming outputs and checkpoints."""

    compressor: Adios2Compressor = Field(
        default="auto",
        description=(
            "BP5 compression operator. 'auto' picks the first lossless operator "
            "compiled into the installed ADIOS2 library (blosc, then bzip2), or "
            "none."
        ),
    )
    compressor_params: FrozenMapping[str, str] = Field(
        default_factory=dict,
        description="Optional string parameters forwarded to ADIOS2 DefineOperator.",
    )
    async_write: Adios2AsyncWrite = Field(
        default="guided",
        description="BP5 native C++ asynchronous write mode ('off', 'naive', or 'guided').",
    )
    flush_steps_count: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description=(
            "Number of BP5 steps between data/metadata flushes. None automatically "
            "aligns to the streaming ring batch size so each batch flushes once."
        ),
    )
    direct_io: bool = Field(
        default=False,
        strict=True,
        description="Enable O_DIRECT bypass of OS page cache for large sequential writes.",
    )
    buffer_chunk_size: int | None = Field(
        default=None,
        ge=4096,
        strict=True,
        description="Optional BP5 internal serialization buffer chunk size in bytes (>= 4096).",
    )
    parameters: FrozenMapping[str, str] = Field(
        default_factory=dict,
        description="Additional validated BP5 engine parameters.",
    )

    @model_validator(mode="after")
    def _validate_parameters(self) -> Adios2Options:
        conflicts = sorted(
            key for key in self.parameters if key.lower() in _RESERVED_BP5_PARAMS_LOWER
        )
        if conflicts:
            raise ValueError(
                f"ADIOS2 parameters {conflicts} must be set through their "
                "dedicated Adios2Options fields"
            )
        if self.compressor == "none" and self.compressor_params:
            raise ValueError(
                "ADIOS2 compressor_params cannot be set when compressor='none'"
            )
        return self

    def engine_parameters(self, *, default_flush_steps: int = 64) -> dict[str, str]:
        """Return concrete BP5 ``SetParameters`` dictionary."""

        params = dict(self.parameters)
        has_stats = any(k.lower() == "statslevel" for k in params)
        if not has_stats:
            params["StatsLevel"] = "0"
        if self.async_write == "off":
            params["AsyncWrite"] = "false"
        elif self.async_write == "naive":
            params["AsyncWrite"] = "Naive"
        else:
            params["AsyncWrite"] = "Guided"
        effective_flush = (
            max(1, int(default_flush_steps))
            if self.flush_steps_count is None
            else self.flush_steps_count
        )
        params["FlushStepsCount"] = str(effective_flush)
        if self.direct_io:
            params["DirectIO"] = "true"
        if self.buffer_chunk_size is not None:
            params["BufferChunkSize"] = str(self.buffer_chunk_size)
        return params


@cache
def supported_adios2_operators() -> frozenset[str]:
    """Probe which compression operators are compiled into the active ADIOS2 build."""

    ab = require_optional_package(
        "adios2.bindings", extra="adios2", feature="ADIOS2 BP5 backend"
    )
    ad = ab.ADIOS()
    supported: list[str] = []
    for name in ("blosc", "bzip2", "zfp", "sz"):
        try:
            ad.DefineOperator(f"__hf_probe_{name}", name, {})
        except Exception:
            continue
        else:
            supported.append(name)
    return frozenset(supported)


def resolve_adios2_operator(
    options: Adios2Options,
) -> tuple[str | None, dict[str, str]]:
    """Resolve ``options.compressor`` to ``(operator_name, params)`` or ``(None, {})``."""

    if options.compressor == "none":
        return None, {}
    available = supported_adios2_operators()
    if options.compressor == "auto":
        for candidate in _AUTO_OPERATORS:
            if candidate in available:
                params = dict(_DEFAULT_OPERATOR_PARAMS.get(candidate, {}))
                params.update(options.compressor_params)
                return candidate, params
        return None, {}

    resolved = options.compressor
    if resolved not in available:
        raise ValueError(
            f"ADIOS2 compressor {resolved!r} is not compiled into "
            f"this ADIOS2 build (available: {sorted(available) or 'none'}); "
            "use compressor='auto' or compressor='none', or install a "
            "conda-forge ADIOS2 build with compression plugins"
        )
    if resolved in _LOSSY_OPERATORS and not options.compressor_params:
        raise ValueError(
            f"ADIOS2 lossy compressor {resolved!r} requires explicit "
            "error-bound/rate parameters in compressor_params (e.g. "
            "{'accuracy': '1e-4'})"
        )
    params = dict(_DEFAULT_OPERATOR_PARAMS.get(resolved, {}))
    params.update(options.compressor_params)
    return resolved, params


__all__ = [
    "Adios2AsyncWrite",
    "Adios2Compressor",
    "Adios2Options",
    "is_lossy_adios2_operator",
    "resolve_adios2_operator",
    "supported_adios2_operators",
]
