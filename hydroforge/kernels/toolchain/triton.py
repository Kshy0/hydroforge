# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Triton toolchain: compile policy, launch options and precision variants.

Compile policy
    Physics kernels are large fused 1-D programs. Two Triton passes spend most
    of their compile time producing results those programs cannot use, so
    HydroForge skips them where the skip provably leaves the generated code
    unchanged:

    - ``TritonGPUCoalesce`` recomputes a whole-kernel data-flow slice for
      every memory access (roughly quadratic in kernel size; about 99% of the
      compile time of VIC's largest kernels). It only chooses per-thread vector
      widths for memory accesses; when every pointer tensor is 1-D with no more
      elements than the block has threads, the only choice is the default
      layout. Accesses through a scalar pointer have no layout. A block wider
      than its threads (128 with Triton's default warps) keeps the pass, so a
      large kernel should declare ``block_sizes={"triton": 128}``.
    - Software pipelining (``num_stages``) only transforms loads feeding dot or
      tensor-descriptor operations; without them ``num_stages=1`` yields the
      same code and skips the latency analysis.

    Both decisions are made per kernel from its TTIR. :func:`activate`
    installs the compiler hooks once and :func:`adopt` marks a HydroForge
    kernel; the policy is active only inside a marked kernel's compilation
    (also on asynchronous compile threads) and is part of its disk-cache key,
    so launches pay nothing for it. Unmarked kernels (Inductor, user Triton)
    compile unchanged; so does everything when the required compiler APIs are
    absent or the target is not NVIDIA.
Launch options
    :func:`launch_options` resolves a kernel's math options once: no kernel
    contracts multiplies and adds into FMA, and framework kernels keep IEEE
    subnormals, unless ``HYDROFORGE_FAST_MATH`` (physics kernels only) or the
    launch's own options say otherwise.
Precision variants
    Triton treats an unannotated Python ``float`` as fp32. A precision-
    dependent scalar is lowered to a typed runtime scalar by rebuilding the
    kernel with explicit annotations (:func:`precision_variant`); a compound
    program's inner launches find the resolved ABI through
    :func:`triton_precision_context`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import logging
import re
import threading
import types
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, wraps
from numbers import Real
from pathlib import Path
from typing import Any

from hydroforge.kernels.codegen.types import SCALARS
from hydroforge.kernels.toolchain import CompileRequest
from hydroforge.platform.backend import TRITON

_POLICY = "hydroforge-physics-v4-scalar-pointers"
_logger = logging.getLogger(__name__)
_native_specializations: set[str] = set()
_policy_attempt: ContextVar[list[bool] | None] = ContextVar(
    "hydroforge_triton_policy_attempt", default=None
)
_MEMORY_OP = re.compile(r"\btt\.(?:load|store|atomic_rmw|atomic_cas)\b")
_POINTER_TENSOR = re.compile(r"tensor<([0-9x]+)x!tt\.ptr<")
# Atomic operations print their operand types as a list in parentheses.
_SCALAR_POINTER = re.compile(r": \(?!tt\.ptr<")
_DESCRIPTOR_OP = re.compile(r"\btt\.descriptor_")
_PIPELINED_OPS = re.compile(r"\btt\.(?:dot|dot_scaled)\b|\btt\.descriptor_|\bttng\.")
# TTIR lines above which the coalescing pass takes several seconds.
_LARGE_KERNEL = 2000
_state = threading.local()
_active_policy: ContextVar[bool] = ContextVar(
    "hydroforge_triton_compile_policy", default=False
)
_install_lock = threading.Lock()
_NATIVE_MARKER = "hydroforge_native_pipeline"
_MISSING = object()


class _IdentityCache:
    """Values per object identity and key, without hashing the object.

    Triton's ``JITFunction.__hash__`` is relatively expensive.  Each entry
    keeps its object, so an ``id`` is never reused while its entry exists;
    like the other compiled-artifact caches, entries are never evicted.
    """

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[tuple[Any, ...], tuple[Any, Any]] = {}

    def get(self, owner: Any, *key: Any) -> Any:
        cached = self._entries.get((id(owner), *key))
        return _MISSING if cached is None or cached[0] is not owner else cached[1]

    def put(self, owner: Any, value: Any, *key: Any) -> Any:
        self._entries[(id(owner), *key)] = (owner, value)
        return value


def _native_marker(key: str) -> Any:
    """Triton's cache entry recording that ``key`` needs the native pipeline."""
    from triton.runtime.cache import get_cache_manager

    return get_cache_manager(hashlib.sha256(f"{_POLICY}:{key}".encode()).hexdigest())


def _known_native(key: str) -> bool:
    """Whether the policy already failed for ``key``, here or in an earlier
    process: a failed compilation leaves no Triton cache entry of its own."""
    if key in _native_specializations:
        return True
    try:
        known = _native_marker(key).get_file(_NATIVE_MARKER) is not None
    except Exception:
        return False
    if known:
        _native_specializations.add(key)
    return known


def _record_native(key: str) -> None:
    _native_specializations.add(key)
    try:
        _native_marker(key).put(b"", _NATIVE_MARKER, binary=True)
    except Exception:
        _logger.debug(
            "could not persist the Triton native-pipeline marker", exc_info=True
        )


def _pointer_shapes(ttir: str) -> list[tuple[int, ...]] | None:
    """Shapes of the pointer tensors every memory access uses.

    Accesses through a scalar pointer are left out: they have no layout, and
    the coalescing pass ignores them. None means that some access is of
    another kind, such as a tensor descriptor, whose layout that pass chooses
    by other rules.
    """

    shapes: list[tuple[int, ...]] = []
    for line in ttir.splitlines():
        if _DESCRIPTOR_OP.search(line):
            return None
        if not _MEMORY_OP.search(line):
            continue
        found = _POINTER_TENSOR.findall(line)
        if not found and not _SCALAR_POINTER.search(line):
            return None
        shapes += (tuple(map(int, shape.split("x"))) for shape in found)
    return shapes


def _coalesce_is_identity(shapes: list[tuple[int, ...]], threads: int) -> bool:
    """Whether every pointer tensor is 1-D and no wider than the block."""

    return all(len(shape) == 1 and shape[0] <= threads for shape in shapes)


def _compile_with_fallback(compile_fn):
    """Compile under the policy; retry a policy failure natively from the AST.

    Only compilation is routed; JIT execution stays outside the retry boundary.
    """

    @wraps(compile_fn)
    def compile_kernel(src, target=None, options=None, _env_vars=None):
        from triton import knobs
        from triton.compiler.compiler import (
            ASTSource,
            get_cache_invalidating_env_vars,
            get_cache_key,
            make_backend,
        )

        if not isinstance(src, ASTSource) or target is None or target.backend != "cuda":
            return compile_fn(src, target=target, options=options, _env_vars=_env_vars)

        env = get_cache_invalidating_env_vars() if _env_vars is None else _env_vars
        backend = make_backend(target)
        merged_options = {**src.parse_options(), **(options or {})}
        parsed = backend.parse_options(merged_options)
        hook = knobs.runtime.add_stages_inspection_hook
        preceding_key = hook() if hook is not None else ("", "")
        key = get_cache_key(src, backend, parsed, env) + repr(preceding_key)
        if _known_native(key):
            return compile_fn(src, target=target, options=options, _env_vars=env)
        attempt_cell = [False]
        policy = _active_policy.set(True)
        attempt = _policy_attempt.set(attempt_cell)
        try:
            try:
                return compile_fn(src, target=target, options=options, _env_vars=env)
            except Exception:
                if not attempt_cell[0]:
                    raise
                # Re-enter the full compiler from the AST, never mutated IR or
                # metadata. Native compilation has its own Triton disk-cache key.
                native = _active_policy.set(False)
                try:
                    result = compile_fn(
                        src, target=target, options=options, _env_vars=env
                    )
                finally:
                    _active_policy.reset(native)
                _record_native(key)
                _logger.warning(
                    "Triton policy compilation failed for %s; using the native pipeline",
                    src.name,
                    exc_info=True,
                )
                return result
        finally:
            _policy_attempt.reset(attempt)
            _active_policy.reset(policy)

    compile_kernel.hydroforge_fallback = True
    return compile_kernel


def _install() -> bool:
    try:
        from triton import knobs
        from triton._C.libtriton import passes
        from triton.backends.compiler import Language
        from triton.runtime.jit import JITFunction
    except ImportError:
        return False
    if not hasattr(knobs.runtime, "add_stages_inspection_hook"):
        return False
    add_coalesce = getattr(getattr(passes, "ttgpuir", None), "add_coalesce", None)
    original_compile = getattr(JITFunction, "_do_compile", None)
    if not callable(add_coalesce) or not callable(original_compile):
        return False
    if getattr(add_coalesce, "hydroforge_policy", False):
        return True

    @wraps(original_compile)
    def do_compile(kernel, *args, **kwargs):
        # A kernel's binder (re)assigns its compiler callable, so adopted
        # kernels adapt it at the cache-miss boundary, on the launching
        # thread; the policy itself is active inside that compilation only.
        if getattr(kernel, "hydroforge_policy", False) and not getattr(
            kernel.compile, "hydroforge_fallback", False
        ):
            with _install_lock:
                if not getattr(kernel.compile, "hydroforge_fallback", False):
                    kernel.compile = _compile_with_fallback(kernel.compile)
        return original_compile(kernel, *args, **kwargs)

    JITFunction._do_compile = do_compile

    def conditional_coalesce(pm) -> None:
        if not getattr(_state, "skip_coalesce", False):
            add_coalesce(pm)

    conditional_coalesce.hydroforge_policy = True
    passes.ttgpuir.add_coalesce = conditional_coalesce
    previous = knobs.runtime.add_stages_inspection_hook

    def inspect_stages(
        backend=None, stages=None, options=None, language=None, capability=None
    ):
        if backend is None:
            # Cache-key query: this policy changes which passes run.
            key, digest = previous() if previous is not None else ("", "")
            if not _active_policy.get():
                return key, digest
            return f"{key}{_POLICY}", f"{digest}{_POLICY}"
        if previous is not None:
            previous(backend, stages, options, language, capability)
        if not _active_policy.get():
            return
        make_ttgir = stages.get("ttgir")
        # Verified on NVIDIA only; AMD passes no capability.
        if language != Language.TRITON or make_ttgir is None or capability is None:
            return

        def policy_ttgir(src, metadata):
            attempt_cell = _policy_attempt.get()
            if attempt_cell is None:
                return make_ttgir(src, metadata)
            ttir = str(src)
            shapes = _pointer_shapes(ttir)
            if shapes is None:
                return make_ttgir(src, metadata)
            threads = getattr(options, "warp_size", 32) * options.num_warps
            compile_ttgir = make_ttgir
            skip_coalesce = _coalesce_is_identity(shapes, threads)
            lines = ttir.count("\n")
            if not skip_coalesce and lines > _LARGE_KERNEL:
                _logger.info(
                    "Triton kernel with %d TTIR lines keeps the slow coalescing "
                    "pass: a pointer tensor has several dimensions or more "
                    "elements than the block has threads (%d)",
                    lines,
                    threads,
                )
            single_stage = (
                options.num_stages != 1 and _PIPELINED_OPS.search(ttir) is None
            )
            attempt_cell[0] = skip_coalesce or single_stage
            if single_stage:
                one_stage = dataclasses.replace(options, num_stages=1)

                def compile_ttgir(module, data):
                    return backend.make_ttgir(module, data, one_stage, capability)

            previous_skip = getattr(_state, "skip_coalesce", False)
            _state.skip_coalesce = skip_coalesce
            try:
                return compile_ttgir(src, metadata)
            finally:
                _state.skip_coalesce = previous_skip

        stages["ttgir"] = policy_ttgir

    knobs.runtime.add_stages_inspection_hook = inspect_stages
    return True


def activate() -> bool:
    """Install the stages hook of the compile policy once; report availability."""

    with _install_lock:
        return _install()


def adopt(kernel: Any) -> Any:
    """Compile ``kernel`` under the HydroForge policy from now on."""

    if hasattr(kernel, "params") and activate():
        kernel.hydroforge_policy = True
    return kernel


@cache
def _toolkit_libdevice() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME, include_paths

    if CUDA_HOME is None:
        return None
    for root in include_paths("cuda"):
        candidate = Path(root).parent / "nvvm" / "libdevice" / "libdevice.10.bc"
        if candidate.is_file():
            return str(candidate)
    return None


_LAUNCH_OPTIONS = _IdentityCache()


def launch_options(kernel: Any, *, physics: bool) -> Mapping[str, Any]:
    """Math options of one JIT kernel, resolved once per active driver.

    No kernel contracts multiplies and adds unless asked to, so its results
    do not depend on how the generated code around an expression is
    structured (as CUDA programs, ``program_options``). Framework kernels
    never do and always preserve subnormals; physics kernels do under fast
    math (``HYDROFORGE_FAST_MATH``) or when their launch passes
    ``enable_fp_fusion`` itself (launch options override these). Already
    lowered launch adapters have no JIT parameters or compiler options.
    Resolving a kernel's options adopts it into the compile policy.
    """

    if not hasattr(kernel, "params"):
        return {}
    from triton.runtime import driver

    active = driver.active
    cached = _LAUNCH_OPTIONS.get(kernel, physics)
    if cached is not _MISSING and cached[0] is active:
        return cached[1]
    adopt(kernel)
    fast = physics and TRITON.math.physics_fast_math
    options: dict[str, Any] = {"enable_fp_fusion": fast}
    target = active.get_current_target().backend
    if target == "cpu":
        options["enable_fast_math"] = fast
    if target == "cuda":
        from triton import knobs

        options["enable_reflect_ftz"] = fast
        if not knobs.nvidia.libdevice_path:
            libdevice = _toolkit_libdevice()
            if libdevice is not None:
                options["extern_libs"] = (("libdevice", libdevice),)
    _LAUNCH_OPTIONS.put(kernel, (active, options), physics)
    return options


def warmup_request(build: Callable[[], object], *, cost: int = 0) -> CompileRequest:
    """Request compiling what ``build`` warms up with exact launch arguments.

    Triton deduplicates its compilations itself, so every warmup is its own
    request.
    """

    return CompileRequest(TRITON.toolchain, f"triton:{id(build)}", cost, build)


_WARMING_UP: ContextVar[bool] = ContextVar("hydroforge_triton_warmup", default=False)


@contextmanager
def warming_up():
    """Compile instead of launch every :func:`launch_triton_kernel` call."""

    token = _WARMING_UP.set(True)
    try:
        yield
    finally:
        _WARMING_UP.reset(token)


def warming() -> bool:
    return _WARMING_UP.get()


_ACTIVE_TRITON_PRECISION: ContextVar[
    tuple[str | None, frozenset[str], Mapping[str, str]] | None
] = ContextVar(
    "hydroforge_triton_precision",
    default=None,
)


@contextmanager
def triton_precision_context(
    precision: str | None,
    scalar_names: frozenset[str] = frozenset(),
    *,
    scalar_types: Mapping[str, str] | None = None,
):
    """Expose one resolved Triton scalar ABI while a program is launching.

    Compound programs are allowed to contain ordinary Python launch helpers,
    so their inner Triton kernels cannot receive the logical ``KernelSpec``
    through the normal factory context.  This small context carries only the
    resolved floating-point ABI needed by ``launch_triton_kernel``.
    """

    token = _ACTIVE_TRITON_PRECISION.set((precision, scalar_names, scalar_types or {}))
    try:
        yield
    finally:
        _ACTIVE_TRITON_PRECISION.reset(token)


def active_triton_precision() -> tuple[str | None, frozenset[str]] | None:
    """Return the active compound-program Triton precision contract."""

    active = _ACTIVE_TRITON_PRECISION.get()
    return None if active is None else active[:2]


_TRITON_PRECISION_VARIANTS = _IdentityCache()


def precision_variant(
    kernel: Any,
    precision: str | None,
    scalar_names: frozenset[str] = frozenset(),
    *,
    scalar_types: Mapping[str, str] | None = None,
) -> Any:
    """Return a Triton JIT variant with the resolved scalar annotations.

    Triton treats an unannotated Python ``float`` as fp32 even when the
    surrounding model is fp64.  Rebuilding the small Python function with
    precision-specific annotations lets Triton generate an ABI-correct
    specialization without changing every downstream launch helper.  Mock
    kernels used by contract tests intentionally do not support this and are
    validated strictly instead.
    """

    types_by_name = {
        **({name: precision for name in scalar_names} if precision is not None else {}),
        **(scalar_types or {}),
    }
    if precision is not None and precision not in {"float32", "float64"}:
        raise ValueError("Triton precision must be float32 or float64")
    if any(kind not in {"float32", "float64"} for kind in types_by_name.values()):
        raise ValueError("Triton scalar precision must be float32 or float64")
    if not types_by_name or not hasattr(kernel, "params") or not hasattr(kernel, "fn"):
        return kernel
    parameters = {parameter.name: parameter for parameter in kernel.params}
    if unknown := set(types_by_name).difference(parameters):
        raise ValueError(f"unknown Triton scalar parameters: {sorted(unknown)}")
    types_by_name = {
        name: kind for name, kind in types_by_name.items() if name in parameters
    }
    if not types_by_name:
        return kernel
    # A precision-dependent parameter is deliberately lowered to a typed
    # runtime scalar.  Matching the dtype alone is not sufficient: a kernel
    # may already spell the parameter as ``tl.float64`` while retaining the
    # ``tl.constexpr`` qualifier, which would still make Triton specialize the
    # value as a compile-time constant and bypass the model precision contract.
    if all(
        parameters[name].annotation_type == SCALARS[kind].triton
        and not getattr(parameters[name], "is_constexpr", False)
        for name, kind in types_by_name.items()
    ):
        return kernel

    typed_names = tuple(sorted(types_by_name.items()))
    cached = _TRITON_PRECISION_VARIANTS.get(kernel, typed_names)
    if cached is not _MISSING:
        return cached

    import triton
    import triton.language as tl

    source = kernel.fn
    annotations = dict(getattr(source, "__annotations__", {}))
    for name, kind in typed_names:
        annotations[name] = tl.float32 if kind == "float32" else tl.float64
    suffix = "_".join(f"{name}_{kind}" for name, kind in typed_names)
    variant_name = f"{source.__name__}__hydroforge_{suffix}"
    variant = types.FunctionType(
        source.__code__,
        source.__globals__,
        variant_name,
        source.__defaults__,
        source.__closure__,
    )
    variant.__kwdefaults__ = source.__kwdefaults__
    variant.__annotations__ = annotations
    variant.__dict__.update(getattr(source, "__dict__", {}))
    variant.__doc__ = source.__doc__
    variant.__module__ = source.__module__
    variant.__qualname__ = f"{source.__qualname__}__hydroforge_{suffix}"
    jit_kwargs = {
        name: getattr(kernel, name)
        for name in (
            "version",
            "do_not_specialize",
            "do_not_specialize_on_alignment",
            "debug",
            "noinline",
            "launch_metadata",
        )
        if hasattr(kernel, name) and getattr(kernel, name) not in (None, [], {})
    }
    return _TRITON_PRECISION_VARIANTS.put(
        kernel, triton.jit(variant, **jit_kwargs), typed_names
    )


@dataclass(frozen=True, slots=True)
class _TritonLaunchSignature:
    """Launch-argument layout of one kernel, inspected once per process."""

    signature: inspect.Signature
    # ``None`` when the signature has kinds that need full ``bind_partial``.
    positional: tuple[str, ...] | None
    number_defaults: frozenset[str]


_TRITON_LAUNCH_SIGNATURES = _IdentityCache()
_TRITON_LAUNCH_VARIANTS = _IdentityCache()


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _triton_launch_signature(kernel: Any) -> _TritonLaunchSignature | None:
    cached = _TRITON_LAUNCH_SIGNATURES.get(kernel)
    if cached is not _MISSING:
        return cached
    try:
        signature = inspect.signature(getattr(kernel, "fn", kernel))
    except (TypeError, ValueError):
        layout = None
    else:
        parameters = tuple(signature.parameters.values())
        simple = all(
            parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            for parameter in parameters
        )
        layout = _TritonLaunchSignature(
            signature,
            tuple(parameter.name for parameter in parameters) if simple else None,
            frozenset(
                parameter.name
                for parameter in parameters
                if _is_number(parameter.default)
            ),
        )
    return _TRITON_LAUNCH_SIGNATURES.put(kernel, layout)


def _declared_float_arguments(
    layout: _TritonLaunchSignature | None,
    declared: frozenset[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> frozenset[str]:
    """Return declared names bound to Python numbers, as ``bind_partial`` would.

    An int counts too: the variant chosen for the first launch also takes the
    floats of later ones.
    """

    if layout is None:
        return frozenset()
    parameters = layout.signature.parameters
    positional = layout.positional
    if positional is None:
        try:
            bound = layout.signature.bind_partial(
                *args,
                **{name: value for name, value in kwargs.items() if name in parameters},
            )
            bound.apply_defaults()
        except (TypeError, ValueError):
            return frozenset()
        return frozenset(
            name
            for name, value in bound.arguments.items()
            if name in declared and _is_number(value)
        )
    if len(args) > len(positional) or any(
        name in kwargs for name in positional[: len(args)]
    ):
        return frozenset()
    names = {
        name
        for name, value in zip(positional, args)
        if name in declared and _is_number(value)
    }
    names.update(
        name
        for name, value in kwargs.items()
        if name in declared and name in parameters and _is_number(value)
    )
    names.update(
        name
        for name in layout.number_defaults.intersection(declared)
        if name not in kwargs and name not in positional[: len(args)]
    )
    return frozenset(names)


def launch_variant(
    kernel: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> Any:
    """Return ``kernel``, or its variant for the active program precision.

    The launch arguments are bound first to find the declared floating scalar
    parameters they pass; the variant is cached per precision and names.
    """

    active = _ACTIVE_TRITON_PRECISION.get()
    if active is None:
        return kernel
    precision, declared, scalar_types = active
    names = _declared_float_arguments(
        _triton_launch_signature(kernel),
        declared | frozenset(scalar_types),
        args,
        dict(kwargs),
    )
    typed = tuple(
        sorted((name, kind) for name, kind in scalar_types.items() if name in names)
    )
    cached = _TRITON_LAUNCH_VARIANTS.get(kernel, precision, names, typed)
    if cached is not _MISSING:
        return cached
    selected = (
        precision_variant(kernel, precision, names, scalar_types=dict(typed))
        if typed
        else precision_variant(kernel, precision, names)
    )
    return _TRITON_LAUNCH_VARIANTS.put(kernel, selected, precision, names, typed)
