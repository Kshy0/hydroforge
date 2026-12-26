# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Reproducible model-configuration manifest publication."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hydroforge.io.files import atomic_write_text


def write_model_manifest(
    directory: Path,
    *,
    model: str,
    experiment_name: str,
    backend: str,
    device: str,
    precision: str,
    mixed_precision: bool | None,
    storage_precision: str | None = None,
    opened_modules: Sequence[str],
    options: Mapping[str, Any],
    options_specialization: Iterable[tuple[str, str, Any]],
    metal_emulation: str = "native",
    output_sink: str = "netcdf",
    netcdf_layout: str = "per_variable",
    checkpoint_format: str = "netcdf",
) -> None:
    """Write the fully resolved structural and physical model identity."""

    payload = {
        "schema_version": 1,
        "model": model,
        "experiment_name": experiment_name,
        "backend": backend,
        "device": device,
        "precision": precision,
        "storage_precision": storage_precision,
        "mixed_precision": mixed_precision,
        "opened_modules": list(opened_modules),
        "options": options,
        "options_specialization": [
            {"path": path, "role": role, "value": value}
            for path, role, value in options_specialization
        ],
    }
    if metal_emulation != "native":
        payload["metal_emulation"] = metal_emulation
    if output_sink != "netcdf":
        payload["output_sink"] = output_sink
    if output_sink == "netcdf" and netcdf_layout != "per_variable":
        payload["netcdf_layout"] = netcdf_layout
    if checkpoint_format != "netcdf":
        payload["checkpoint_format"] = checkpoint_format
    atomic_write_text(
        directory / "model_manifest.json",
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


__all__ = ["write_model_manifest"]
