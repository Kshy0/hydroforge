# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Device loop control rules shared by the CUDA and Metal control kernels.

Compiled loops keep their control scalars on the device, so small one-lane
control kernels advance the iteration counter, place each statistics sample
in its loop and accept adaptive widths.  Each rule is written here once as
kernel IR over single-element control buffers (:func:`cell`); the CUDA and
Metal control kernels print it with the C printer, and the eager executor
implements the same rules with tensor operations.  The ecosystem tests
compare the implementations.

Fixed advance
    ``counter`` counts completed iterations.  After an iteration it advances
    to ``next``, and the loop continues while ``next < count``.
Sample position
    With a known count, the sample of the iteration that advanced the counter
    to ``next`` is the first when ``next == 1`` and the last when
    ``next == count``.  An adaptive loop does not know its count ahead; after
    its advance a sample is the first when ``counter == 1`` and the last when
    the continue flag is zero.  A sample's controls are the weight in the
    aggregation's type and the phase its step bits take at that position.
Adaptive iteration
    The clock (``duration``, ``elapsed`` and the accepted ``step``) counts
    int64 ticks of :data:`TICK` seconds, whatever the model's precision: a
    floating clock rounds every ``elapsed + dt`` (FP32 near a day: to 1/128
    s), so it drifts from the widths the physics took and ends the interval
    early or late.  ``begin`` proposes the maximum width and the model's
    proposal may lower it.  ``accept`` takes the remainder when the proposal
    reaches it, else the proposal's whole ticks (truncated: never wider than
    proposed); the physics width ``dt`` is those ticks in seconds, which a
    proposal at least ``2**(mantissa bits - CLOCK_BITS)`` seconds wide keeps
    unchanged and every other width represents exactly, so the ticks the
    clock adds are the width the physics took.  Only the closing width rounds
    (to the nearest of its precision).  An invalid proposal (NaN, not
    positive, or under one tick) sets the error flag and is replaced by the
    remainder, so the loop body stays finite while the error ends the loop.
    ``end`` adds the step to the elapsed ticks, which reach ``duration``
    exactly, advances the counter, flags an interval not complete after
    ``maximum_steps`` iterations, and continues while ticks remain and no
    error is set.
Predicate iteration
    ``begin`` clears the predicate, which the loop body sets to ask for
    another iteration.  ``end`` advances the counter and continues while the
    predicate is set and fewer than ``maximum_steps`` iterations ran.  Only
    Metal compiles these; CUDA graphs capture the tensor operations.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from hydroforge.contracts.step_fields import SUBSTEP_TICK_SECONDS
from hydroforge.kernels.codegen.ir import (
    Binary,
    Call,
    Cast,
    Compare,
    Const,
    Expr,
    If,
    KernelFunction,
    Let,
    Load,
    Logical,
    Param,
    Select,
    Stmt,
    Store,
    Var,
    cast,
)

# The statistics phase rule, injected by its owner: ``(flags, first, last)``.
SamplePhase = Callable[[Expr, Expr, Expr], Expr]

_INT = torch.int32
_TICKS = torch.int64
# The adaptive clock's tick: 2**-30 s (under a nanosecond), so an interval
# of up to 2**32 s (136 years) fits int64 with every intermediate product.
CLOCK_BITS = 30
TICK = SUBSTEP_TICK_SECONDS
TICKS_PER_SECOND = 2.0**CLOCK_BITS
MAXIMUM_TICKS = 2**62


def microsecond_ticks(microseconds: int) -> int:
    """Round cumulative host microseconds to ticks without a floating clock."""

    whole, remainder = divmod(microseconds * (1 << CLOCK_BITS), 1_000_000)
    return whole + int(remainder > 500_000 or (remainder == 500_000 and whole % 2 != 0))


def clock_ticks(seconds: float) -> int:
    """The adaptive clock's ticks in an interval of ``seconds``."""

    ticks = round(seconds * TICKS_PER_SECOND) if math.isfinite(seconds) else 0
    if not 0 < ticks <= MAXIMUM_TICKS:
        raise ValueError(
            f"an adaptive interval must last from {TICK} to "
            f"{MAXIMUM_TICKS * TICK:.0f} seconds, not {seconds}"
        )
    return ticks


NEXT = Var("next", _INT)
"""The advanced counter (fixed) or continue value (adaptive, predicate) a rule
declares."""


def cell(param: Param) -> Load:
    """The single element of the control buffer ``param``."""

    return Load(param.name, Const(0), param.type)


def _store(target: Load, value: Expr) -> Store:
    return Store(target.buffer, target.index, value)


def _fixed_advance(counter: Load, continue_flag: Load, count: Expr) -> tuple[Stmt, ...]:
    """Advance a fixed loop; declares :data:`NEXT` for the sample position."""

    return (
        Let(NEXT, Binary("+", counter, Const(1, _INT))),
        _store(counter, NEXT),
        _store(continue_flag, Cast(Compare("<", NEXT, count), _INT)),
    )


_FIXED_FIRST = Compare("==", NEXT, Const(1, _INT))


def _fixed_last(count: Expr) -> Expr:
    return Compare("==", NEXT, count)


def _adaptive_first(counter: Expr) -> Expr:
    return Compare("==", counter, Const(1, _INT))


def _adaptive_last(continue_flag: Expr) -> Expr:
    return Compare("==", continue_flag, Const(0, _INT))


def _sample_controls(
    sample_phase: SamplePhase,
    *,
    first: Expr,
    last: Expr,
    weight_source: Load,
    flags: Load,
    weight: Load,
    old_weight: Load,
    accum_weight: Load,
    phase: Load,
    stalled: Load | None = None,
) -> tuple[Stmt, ...]:
    """Write the weight, accumulated old weight and phase of the sample."""

    first_var, last_var = Var("first", torch.bool), Var("last", torch.bool)
    phase_var = Var("sample_phase_bits", _INT)
    step_weight = Var("step_weight", weight.type)
    prev_weight = Var("prev_weight", weight.type)
    next_weight = Var("next_weight", weight.type)
    statements: list[Stmt] = [
        Let(first_var, first),
        Let(last_var, last),
        Let(phase_var, sample_phase(flags, first_var, last_var)),
        Let(step_weight, cast(weight_source, weight.type)),
        Let(
            prev_weight,
            Select(
                Compare("!=", Binary("&", phase_var, Const(1, _INT)), Const(0, _INT)),
                Const(0, weight.type),
                accum_weight,
            ),
        ),
        Let(next_weight, Binary("+", prev_weight, step_weight)),
        _store(weight, step_weight),
        _store(old_weight, prev_weight),
        _store(accum_weight, next_weight),
        _store(phase, phase_var),
    ]
    if stalled is not None and weight.type == torch.float32:
        statements.append(
            If(
                Logical(
                    "and",
                    (
                        Compare("!=", step_weight, Const(0.0, weight.type)),
                        Compare("==", next_weight, prev_weight),
                    ),
                ),
                (_store(stalled, Const(1, stalled.type)),),
            )
        )
    return tuple(statements)


def adaptive_accept(
    *,
    candidate: Expr,
    duration: Load,
    elapsed: Load,
    step: Load,
    dt: Load,
    error: Load,
) -> tuple[Stmt, ...]:
    """Accept the proposal ``candidate``: the ``step`` ticks and the physics
    width ``dt``; set ``error``."""

    real = dt.type
    proposal = Var("candidate", real)
    remaining = Var("remaining", _TICKS)
    width = Var("width", real)
    invalid = Var("invalid", torch.bool)
    closes = Var("closes", torch.bool)
    whole = Var("whole", _TICKS)
    ticks = Var("ticks", _TICKS)
    failed = Var("failed", torch.bool)
    accepted = Var("accepted", _TICKS)
    return (
        Let(proposal, candidate),
        Let(remaining, Binary("-", duration, elapsed)),
        Let(width, Binary("*", Cast(remaining, real), Const(TICK, real))),
        Let(
            invalid,
            Logical(
                "or",
                (
                    Call("isnan", (proposal,), torch.bool),
                    Compare("<=", proposal, Const(0.0, real)),
                ),
            ),
        ),
        Let(closes, Logical("or", (invalid, Compare(">=", proposal, width)))),
        # Below the remainder the proposal is finite; scaling by a power of
        # two is exact, and the conversion truncates.
        Let(
            whole,
            Cast(
                Binary(
                    "*",
                    Select(closes, Const(0.0, real), proposal),
                    Const(TICKS_PER_SECOND, real),
                ),
                _TICKS,
            ),
        ),
        Let(
            ticks,
            Select(
                closes,
                remaining,
                Select(Compare("<", whole, remaining), whole, remaining),
            ),
        ),
        Let(failed, Logical("or", (invalid, Compare("<=", ticks, Const(0, _TICKS))))),
        Let(accepted, Select(failed, remaining, ticks)),
        _store(error, Cast(failed, error.type)),
        _store(step, accepted),
        _store(dt, Binary("*", Cast(accepted, real), Const(TICK, real))),
    )


def adaptive_end(
    *,
    duration: Load,
    step: Load,
    elapsed: Load,
    counter: Load,
    continue_flag: Load,
    error: Load,
    maximum_steps: Expr,
) -> tuple[Stmt, ...]:
    """Advance an adaptive loop; declares :data:`NEXT` (the continue value)."""

    time = Var("time", _TICKS)
    count = Var("count", counter.type)
    return (
        Let(time, Binary("+", elapsed, step)),
        _store(elapsed, time),
        Let(count, Binary("+", counter, Const(1, _INT))),
        _store(counter, count),
        If(
            Logical(
                "and",
                (Compare(">=", count, maximum_steps), Compare("<", time, duration)),
            ),
            (_store(error, Const(1, error.type)),),
        ),
        Let(
            NEXT,
            Cast(
                Logical(
                    "and",
                    (
                        Compare("<", time, duration),
                        Compare("==", error, Const(0, error.type)),
                    ),
                ),
                _INT,
            ),
        ),
        _store(continue_flag, NEXT),
    )


def predicate_end(
    *, predicate: Load, counter: Load, continue_flag: Load, maximum_steps: Expr
) -> tuple[Stmt, ...]:
    """Advance a predicate loop; declares :data:`NEXT` (the continue value)."""

    count = Var("count", counter.type)
    more = Logical(
        "and",
        (
            Compare("!=", predicate, Const(0, predicate.type)),
            Compare("<", count, maximum_steps),
        ),
    )
    return (
        Let(count, Binary("+", counter, Const(1, _INT))),
        _store(counter, count),
        Let(NEXT, Cast(more, _INT)),
        _store(continue_flag, NEXT),
    )


# Control buffers of the kernels both device loops launch.
_COUNTER = Param("counter", _INT, "read_write")
_CONTINUE = Param("continue_flag", _INT, "write")
_COUNT = Param("count", _INT, "read")
_FLAGS = Param("flags", _INT, "read")
_PHASE = Param("phase", _INT, "write")


# Advance a fixed loop's counter and continue flag.
FIXED_END = KernelFunction(
    "hf_fixed_end",
    (_COUNTER, _CONTINUE, _COUNT),
    _fixed_advance(cell(_COUNTER), cell(_CONTINUE), cell(_COUNT)),
)


def _fixed_clock() -> KernelFunction:
    """Locate one fixed substep from a duration's quotient and remainder.

    ``clock`` stores (outer, elapsed, width, quotient, remainder). Splitting
    before multiplication bounds every intermediate by duration or count**2.
    The last endpoint is exactly the outer duration even for count=3.
    """

    clock = Param("clock", _TICKS, "read_write")
    index = Var("index", _TICKS)
    count = Var("count64", _TICKS)
    quotient = Load(clock.name, Const(3), _TICKS)
    remainder = Load(clock.name, Const(4), _TICKS)

    def boundary(at: Expr) -> Expr:
        return Binary(
            "+",
            Binary("*", quotient, at),
            Binary("/", Binary("*", remainder, at), count),
        )

    elapsed = Var("elapsed", _TICKS)
    end = Var("end", _TICKS)
    return KernelFunction(
        "hf_fixed_clock",
        (Param("counter", _INT, "read"), _COUNT, clock),
        (
            Let(index, Cast(cell(_COUNTER), _TICKS)),
            Let(count, Cast(cell(_COUNT), _TICKS)),
            Let(elapsed, boundary(index)),
            Let(end, boundary(Binary("+", index, Const(1, _TICKS)))),
            Store(clock.name, Const(1), elapsed),
            Store(clock.name, Const(2), Binary("-", end, elapsed)),
        ),
    )


FIXED_CLOCK = _fixed_clock()


def statistics_control(
    sample_phase: SamplePhase,
    source: torch.dtype,
    destination: torch.dtype,
    *,
    fixed: bool,
    track_stalled: bool = False,
) -> KernelFunction:
    """Write the controls of an iteration's sample from a ``source`` weight.

    ``fixed`` advances a fixed loop first and places the sample by its
    count; otherwise the iteration has advanced and the adaptive rule places
    it, which after a fixed advance (counter ``next``, continue flag
    ``next < count``) gives the same position.
    """

    weight_source = Param("weight_source", source, "read")
    weight = Param("weight", destination, "write")
    old_weight = Param("old_weight", destination, "write")
    accum_weight = Param("accum_weight", destination, "read_write")
    stalled = Param("stalled", _INT, "read_write") if track_stalled else None
    controls: tuple[Param, ...] = (_FLAGS, weight, old_weight, accum_weight, _PHASE)
    if stalled is not None:
        controls = (*controls, stalled)
    if fixed:
        params = (_COUNTER, _CONTINUE, _COUNT, weight_source, *controls)
        advance = _fixed_advance(cell(_COUNTER), cell(_CONTINUE), cell(_COUNT))
        first, last = _FIXED_FIRST, _fixed_last(cell(_COUNT))
    else:
        continue_flag = Param(_CONTINUE.name, _INT, "read")
        counter = Param(_COUNTER.name, _INT, "read")
        params = (weight_source, continue_flag, counter, *controls)
        advance = ()
        first, last = (
            _adaptive_first(cell(counter)),
            _adaptive_last(cell(continue_flag)),
        )
    kind = "fixed" if fixed else "adaptive"
    return KernelFunction(
        f"hf_{kind}_statistics_{_suffix(source)}_{_suffix(destination)}",
        params,
        (
            *advance,
            *_sample_controls(
                sample_phase,
                first=first,
                last=last,
                weight_source=cell(weight_source),
                flags=cell(_FLAGS),
                weight=cell(weight),
                old_weight=cell(old_weight),
                accum_weight=cell(accum_weight),
                phase=cell(_PHASE),
                stalled=None if stalled is None else cell(stalled),
            ),
        ),
    )


def _suffix(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")
