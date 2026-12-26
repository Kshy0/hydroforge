# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Exit callbacks that run while executors still accept work.

``concurrent.futures`` refuses new work before the interpreter runs its
``atexit`` callbacks, so a callback that still hands work to an executor
belongs here instead.
"""

from __future__ import annotations

import atexit
import concurrent.futures.process
import concurrent.futures.thread  # noqa: F401
import logging
import os
import threading
import types
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# In registration order.
_callbacks: dict[Any, Callable[[], None]] = {}


def _identity(callback: Callable[[], None]) -> Any:
    """``callback`` itself, not its equals: two reads of a bound method are
    equal, not identical, and other callables may compare by value."""

    bound = isinstance(callback, (types.MethodType, types.BuiltinMethodType))
    return callback if bound else id(callback)


def register_exit_callback(callback: Callable[[], None]) -> None:
    """Call ``callback`` at interpreter exit, latest registration first."""

    _callbacks[_identity(callback)] = callback


def unregister_exit_callback(callback: Callable[[], None]) -> None:
    """Forget ``callback``; unknown callbacks are ignored."""

    _callbacks.pop(_identity(callback), None)


def _run_exit_callbacks() -> None:
    while _callbacks:
        _, callback = _callbacks.popitem()
        try:
            callback()
        except BaseException:
            # An error raised here would skip every later exit hook.
            logger.exception("cleanup at interpreter exit failed")


if hasattr(os, "register_at_fork"):
    # A forked child must not release what its parent still owns.
    os.register_at_fork(after_in_child=_callbacks.clear)

# The hook ``concurrent.futures`` uses itself; it runs in reverse order of
# registration, hence the imports above. Without it the callbacks still run,
# but too late to use an executor.
getattr(threading, "_register_atexit", atexit.register)(_run_exit_callbacks)
