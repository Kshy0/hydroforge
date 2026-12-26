# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Metal control kernels of compiled loops.

The kernels are the rules of :mod:`hydroforge.kernels.backends.loop_control`
printed in MSL, one lane each (an empty launch extent), and are recorded
around the loop body in one indirect command buffer.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from hydroforge.kernels.backends import loop_control
from hydroforge.kernels.backends.loop_control import (
    FIXED_CLOCK,
    FIXED_END,
    NEXT,
    SamplePhase,
    cell,
    statistics_control,
)
from hydroforge.kernels.codegen.c import MSL, msl_arguments, spellings
from hydroforge.kernels.codegen.ir import (
    Binary,
    Cast,
    Compare,
    Const,
    If,
    KernelFunction,
    Load,
    Param,
    Select,
    Store,
    Var,
)
from hydroforge.kernels.codegen.msl import emulated_msl
from hydroforge.kernels.metal import MetalArgument, MetalCommand, MetalProgram

_REAL, _INT, _TICKS = torch.float32, torch.int32, torch.int64


@cache
def _program(function: KernelFunction) -> MetalProgram:
    emulated = any(param.type == torch.float64 for param in function.params)
    printer = emulated_msl() if emulated else MSL
    return MetalProgram(
        printer.program((function,)),
        function.name,
        tuple(
            MetalArgument(*field)
            for field in msl_arguments(function, emulated=emulated)
        ),
        extent=(),
        encoding="float32x2" if emulated else "native",
    )


def _command(function: KernelFunction, **values: Any) -> MetalCommand:
    """A launch of ``function`` with its parameters bound by name."""

    names = spellings(function)
    return MetalCommand(
        _program(function),
        {names[param.name]: values[param.name] for param in function.params},
    )


def fixed_clock_command(
    *, counter: torch.Tensor, count: torch.Tensor, clock: torch.Tensor
) -> MetalCommand:
    return _command(FIXED_CLOCK, counter=counter, count=count, clock=clock)


def fixed_control_command(
    *,
    count: torch.Tensor,
    counter: torch.Tensor,
    continue_flag: torch.Tensor,
) -> MetalCommand:
    return _command(
        FIXED_END, count=count, counter=counter, continue_flag=continue_flag
    )


@cache
def _statistics_control(
    sample_phase: SamplePhase, source: torch.dtype, destination: torch.dtype
) -> KernelFunction:
    return statistics_control(sample_phase, source, destination, fixed=False)


def statistics_control_command(
    *,
    sample_phase: SamplePhase,
    weight_source: torch.Tensor,
    continue_flag: torch.Tensor,
    counter: torch.Tensor,
    flags: torch.Tensor,
    weight: torch.Tensor,
    old_weight: torch.Tensor,
    accum_weight: torch.Tensor,
    phase: torch.Tensor,
) -> MetalCommand:
    """``sample_phase(flags, first, last)`` is the statistics phase rule."""

    return _command(
        _statistics_control(sample_phase, weight_source.dtype, weight.dtype),
        weight_source=weight_source,
        continue_flag=continue_flag,
        counter=counter,
        flags=flags,
        weight=weight,
        old_weight=old_weight,
        accum_weight=accum_weight,
        phase=phase,
    )


# An iteration that starts after its loop ended leaves the counter negative.
_OVERRUN = -(2**30)


def _predicate_begin() -> KernelFunction:
    params = (
        Param("predicate", _INT, "write"),
        Param("counter", _INT, "read_write"),
        Param("continue_flag", _INT, "read"),
    )
    predicate, counter, continue_flag = map(cell, params)
    ended = Compare("==", continue_flag, Const(0, _INT))
    return KernelFunction(
        "hf_predicate_begin",
        params,
        (
            Store(predicate.buffer, Const(0), Const(0, _INT)),
            If(ended, (Store(counter.buffer, Const(0), Const(_OVERRUN, _INT)),)),
        ),
    )


def _predicate_end() -> KernelFunction:
    params = (
        Param("predicate", _INT, "read"),
        Param("counter", _INT, "read_write"),
        Param("continue_flag", _INT, "write"),
        Param("execution_range", _INT, "read_write"),
        Param("maximum_steps", _INT),
    )
    predicate, counter, continue_flag, execution_range = map(cell, params[:4])
    return KernelFunction(
        "hf_predicate_end",
        params,
        (
            *loop_control.predicate_end(
                predicate=predicate,
                counter=counter,
                continue_flag=continue_flag,
                maximum_steps=Var("maximum_steps", _INT),
            ),
            Store(
                execution_range.buffer,
                Const(1),
                Binary("*", NEXT, Load(execution_range.buffer, Const(2), _INT)),
            ),
        ),
    )


_PREDICATE_BEGIN = _predicate_begin()
_PREDICATE_END = _predicate_end()


def predicate_control_commands(
    *,
    predicate: torch.Tensor,
    counter: torch.Tensor,
    continue_flag: torch.Tensor,
    execution_range: torch.Tensor,
    maximum_steps: int,
) -> tuple[MetalCommand, MetalCommand]:
    """The commands around one iteration of a predicate loop's body.

    ``execution_range`` is ``(location, length, commands)``: the end command
    sets the length of the next iteration's command buffer range to
    ``commands``, or to zero when the loop ends.  Should an iteration still
    run after that, the begin command makes ``counter`` negative.
    """

    return (
        _command(
            _PREDICATE_BEGIN,
            predicate=predicate,
            counter=counter,
            continue_flag=continue_flag,
        ),
        _command(
            _PREDICATE_END,
            predicate=predicate,
            counter=counter,
            continue_flag=continue_flag,
            execution_range=execution_range,
            maximum_steps=maximum_steps,
        ),
    )


_CANDIDATE = Param("candidate", _REAL, "write")
_ADAPTIVE_BEGIN = KernelFunction(
    "hf_adaptive_begin",
    (_CANDIDATE, Param("maximum", _REAL)),
    (Store(_CANDIDATE.name, Const(0), Var("maximum", _REAL)),),
)


def _adaptive_accept() -> KernelFunction:
    params = (
        Param("candidate", _REAL, "read"),
        Param("duration", _TICKS, "read"),
        Param("elapsed", _TICKS, "read"),
        Param("step", _TICKS, "write"),
        Param("dt", _REAL, "write"),
        Param("error", _INT, "write"),
    )
    candidate, duration, elapsed, step, dt, error = map(cell, params)
    return KernelFunction(
        "hf_adaptive_accept",
        params,
        loop_control.adaptive_accept(
            candidate=candidate,
            duration=duration,
            elapsed=elapsed,
            step=step,
            dt=dt,
            error=error,
        ),
    )


# ``status[0]`` gains this bit when a scatter of the iteration wrote an
# out-of-range index (see :func:`adaptive_control_commands`).
SCATTER_ERROR_STATUS = 2


def _adaptive_end(*, scatter_error: bool = False) -> KernelFunction:
    params = (
        Param("duration", _TICKS, "read"),
        Param("step", _TICKS, "read"),
        Param("dt", _REAL, "read"),
        Param("elapsed", _TICKS, "read_write"),
        Param("counter", _INT, "read_write"),
        Param("continue_flag", _INT, "write"),
        Param("error", _INT, "read_write"),
        Param("status", _REAL, "write"),
        Param("maximum_steps", torch.int64),
        *((Param("scatter_error", _INT, "read"),) if scatter_error else ()),
    )
    duration, step, dt, elapsed, counter, continue_flag, error = map(cell, params[:7])
    failed: Any = Cast(error, _REAL)
    if scatter_error:
        failed = Binary(
            "+",
            failed,
            Select(
                Compare("!=", cell(params[-1]), Const(0, _INT)),
                Const(float(SCATTER_ERROR_STATUS), _REAL),
                Const(0.0, _REAL),
            ),
        )
    return KernelFunction(
        "hf_adaptive_end_checked" if scatter_error else "hf_adaptive_end",
        params,
        (
            *loop_control.adaptive_end(
                duration=duration,
                step=step,
                elapsed=elapsed,
                counter=counter,
                continue_flag=continue_flag,
                error=error,
                maximum_steps=Var("maximum_steps", torch.int64),
            ),
            # ``(error, continue, dt)`` for one host read.
            Store("status", Const(0), failed),
            Store("status", Const(1), Cast(NEXT, _REAL)),
            Store("status", Const(2), dt),
        ),
    )


_ADAPTIVE_ACCEPT = _adaptive_accept()
_ADAPTIVE_END = _adaptive_end()
_ADAPTIVE_END_CHECKED = _adaptive_end(scatter_error=True)


def adaptive_control_commands(
    *,
    candidate: torch.Tensor,
    maximum: float,
    duration: torch.Tensor,
    elapsed: torch.Tensor,
    step: torch.Tensor,
    dt: torch.Tensor,
    counter: torch.Tensor,
    continue_flag: torch.Tensor,
    error_flag: torch.Tensor,
    status: torch.Tensor,
    maximum_steps: int,
    scatter_error: torch.Tensor | None = None,
) -> tuple[MetalCommand, MetalCommand, MetalCommand]:
    """``status`` receives ``(error, continue, dt)`` for one host read.
    ``duration``, ``elapsed`` and ``step`` are the loop's int64 clock ticks.

    With the iteration's ``(1,)`` int32 ``scatter_error`` bounds flag,
    ``status[0]`` also adds :data:`SCATTER_ERROR_STATUS` when that flag is
    set, so the host needs no separate read of it per iteration.
    """

    begin = _command(_ADAPTIVE_BEGIN, candidate=candidate, maximum=maximum)
    accept = _command(
        _ADAPTIVE_ACCEPT,
        candidate=candidate,
        duration=duration,
        elapsed=elapsed,
        step=step,
        dt=dt,
        error=error_flag,
    )
    end = _command(
        _ADAPTIVE_END if scatter_error is None else _ADAPTIVE_END_CHECKED,
        duration=duration,
        step=step,
        dt=dt,
        elapsed=elapsed,
        counter=counter,
        continue_flag=continue_flag,
        error=error_flag,
        status=status,
        maximum_steps=maximum_steps,
        **({} if scatter_error is None else {"scatter_error": scatter_error}),
    )
    return begin, accept, end
