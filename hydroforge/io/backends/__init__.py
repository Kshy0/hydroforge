# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Guards for the optional storage backend dependencies."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def require_optional_package(
    module_name: str,
    *,
    extra: str,
    feature: str,
) -> Any:
    """Lazily import an optional backend dependency with an actionable error."""

    try:
        return import_module(module_name)
    except ImportError as error:
        raise ImportError(
            f"{feature} requires the optional package {module_name!r}; "
            f"install it with `pip install 'hydroforge[{extra}]'`"
        ) from error


__all__ = ["require_optional_package"]
