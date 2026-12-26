# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""The statistics reduction state machine, written once as kernel IR.

One sample of one variable element updates, in order, the recorded state
of each inner reduction and then every output operation.  A simple
operation folds the sampled value into its window; a compound operation
folds the closing inner result into its outer window at ``INNER_LAST``.
A settle closes inner windows without a sample: each inner result is read
from its recorded state and the compound operations fold it as a sample at
``INNER_LAST`` would.  Recorded states need no reset at a close: the next
window's first sample (``INNER_FIRST``) restarts them, and a settle only
reads a window that has samples.  Sample weights accumulate in
``SampleContext.weight_dtype``, which may be wider than the value dtype.  A
mean or sum with a carry slot adds each increment together with what rounding
took from the earlier ones.  Printers spell the statements; every dialect runs
the same operation sequence, so their results differ only where their NaN
helpers do.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from hydroforge.core.expr import Reduction
from hydroforge.kernels.codegen.ir import (
    Assign,
    Binary,
    Call,
    Compare,
    Const,
    Expr,
    ForK,
    If,
    Let,
    Load,
    Logical,
    Names,
    PhaseTest,
    Select,
    Stmt,
    Store,
    Unary,
    Var,
    cast,
)
from hydroforge.statistics.lowering import LoweredOperation
from hydroforge.statistics.phases import SampleFlags
from hydroforge.statistics.storage import (
    INDEX_DTYPE,
    InnerSlots,
    OperationSlots,
    StoragePlan,
    records_inner,
)

INNER_FIRST = PhaseTest(int(SampleFlags.INNER_FIRST))
INNER_LAST = PhaseTest(int(SampleFlags.INNER_LAST))
OUTER_FIRST = PhaseTest(int(SampleFlags.OUTER_FIRST))
STEP_LAST = PhaseTest(int(SampleFlags.STEP_LAST))


@dataclass(frozen=True, slots=True)
class SampleContext:
    """The element one sample updates and the controls it reads.

    ``offset`` addresses the element in every slot of the variable (top-k
    slots hold ``k`` entries per element); ``names`` allocates the locals of
    the kernel and ``prefix`` makes them readable.
    """

    offset: Expr
    weight: Expr
    old_weight: Expr
    macro_steps: Expr
    macro_index: Expr
    names: Names
    prefix: str

    def local(self, role: str, dtype: torch.dtype) -> Var:
        return self.names.var(f"{self.prefix}_{role}", dtype)


def _extremum(reduction: Reduction) -> str:
    return "nan_max" if reduction is Reduction.MAX else "nan_min"


def _better(reduction: Reduction) -> str:
    return ">" if reduction is Reduction.MAX else "<"


def _isnan(value: Expr) -> Expr:
    return Call("isnan", (value,), torch.bool)


def _weighted_mean(
    old: Expr,
    value: Expr,
    dtype: torch.dtype,
    ctx: SampleContext,
) -> Expr:
    """Fold ``value`` into the weighted mean ``old`` using the scalar window weight."""

    return Call(
        "weighted_mean",
        (
            old,
            cast(ctx.old_weight, dtype),
            cast(value, dtype),
            cast(ctx.weight, dtype),
        ),
        dtype,
    )


def accumulate(
    reduction: Reduction,
    role: str,
    value: Expr,
    dtype: torch.dtype,
    state: str,
    carry: str | None,
    ctx: SampleContext,
    first: Expr = INNER_FIRST,
) -> tuple[tuple[Stmt, ...], Expr]:
    """Fold one sample into the mean or sum stored in ``state``, which restarts
    where ``first`` holds; return the statements and the new value.

    With a ``carry`` the running value is ``state + carry``, and what a mean
    carries fades with the older samples.
    """

    offset, zero = ctx.offset, Const(0, dtype)
    old = ctx.local(f"{role}_old", dtype)
    result = ctx.local(role, dtype)
    value, weight = cast(value, dtype), cast(ctx.weight, dtype)
    if reduction is Reduction.MEAN:
        folded = _weighted_mean(old, value, dtype, ctx)
    else:
        increment = Binary("*", value, weight)
        folded = Binary("+", old, increment)
    head = Let(old, Select(first, zero, Load(state, offset, dtype)))
    if carry is None:
        return (head, Let(result, folded), Store(state, offset, result)), result
    kept = carried = ctx.local(f"{role}_carried", dtype)
    if reduction is Reduction.MEAN:
        # Halved weights: their sum cannot overflow.
        half = Const(0.5, dtype)
        old_half = Binary("*", cast(ctx.old_weight, dtype), half)
        new_half = Binary("*", weight, half)
        share = Binary("/", new_half, Binary("+", old_half, new_half))
        increment = Binary("*", Binary("-", value, old), share)
        kept = Binary("*", carried, Binary("-", Const(1, dtype), share))
    step = ctx.local(f"{role}_step", dtype)
    moved = ctx.local(f"{role}_moved", dtype)
    added = ctx.local(f"{role}_added", dtype)
    finite = Compare("==", Binary("-", moved, moved), zero)
    lost = Binary(
        "+",
        Binary("-", old, Binary("-", moved, added)),
        Binary("-", step, added),
    )
    return (
        head,
        Let(carried, Select(first, zero, Load(carry, offset, dtype))),
        Let(step, Binary("+", increment, kept)),
        Let(moved, Binary("+", old, step)),
        # Knuth's two-sum: ``old + step == moved + lost`` exactly.
        Let(added, Binary("-", moved, old)),
        Let(result, Select(finite, moved, folded)),
        Store(state, offset, result),
        Store(carry, offset, Select(finite, lost, zero)),
    ), result


def inner(
    reduction: Reduction,
    value: Expr,
    dtype: torch.dtype,
    slots: InnerSlots,
    ctx: SampleContext,
) -> tuple[tuple[Stmt, ...], Expr]:
    """Record one sample in an inner window; return the statements and the
    window's result, which is valid at ``INNER_LAST``."""

    offset = ctx.offset
    state = Load(slots.state, offset, dtype)
    if reduction is Reduction.LAST:
        return (If(STEP_LAST, (Store(slots.state, offset, value),)),), value
    if reduction is Reduction.FIRST:
        result = ctx.local("first_inner", dtype)
        return (
            If(INNER_FIRST, (Store(slots.state, offset, value),)),
            Let(result, state),
        ), result
    role = f"{reduction.value}_inner"
    if reduction in {Reduction.MAX, Reduction.MIN}:
        result = ctx.local(role, dtype)
        old = ctx.local(f"{role}_old", dtype)
        return (
            Let(old, state),
            Let(
                result,
                Select(
                    INNER_FIRST, value, Call(_extremum(reduction), (old, value), dtype)
                ),
            ),
            Store(slots.state, offset, result),
        ), result
    return accumulate(reduction, role, value, dtype, slots.state, slots.carry, ctx)


def _simple(
    operation: LoweredOperation,
    value: Expr,
    dtype: torch.dtype,
    slots: OperationSlots,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    offset, out = ctx.offset, slots.output
    match operation.outer:
        case Reduction.MEAN | Reduction.SUM:
            role = operation.outer.value
            statements, _result = accumulate(
                operation.outer, role, value, dtype, out, slots.carry, ctx
            )
            return statements
        case Reduction.MAX | Reduction.MIN:
            folded = Call(
                _extremum(operation.outer), (Load(out, offset, dtype), value), dtype
            )
            return (
                If(
                    INNER_FIRST,
                    (Store(out, offset, value),),
                    (Store(out, offset, folded),),
                ),
            )
        case Reduction.FIRST:
            return (If(INNER_FIRST, (Store(out, offset, value),)),)
    return (If(STEP_LAST, (Store(out, offset, value),)),)


def _arg(
    operation: LoweredOperation,
    value: Expr,
    dtype: torch.dtype,
    slots: OperationSlots,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    offset, index = ctx.offset, ctx.macro_index
    out, aux = slots.output, slots.aux
    better = Compare(_better(operation.outer), value, Load(aux, offset, dtype))
    if not dtype.is_floating_point:
        return (
            If(
                OUTER_FIRST,
                (Store(out, offset, index), Store(aux, offset, value)),
                (If(better, (Store(aux, offset, value), Store(out, offset, index))),),
            ),
        )
    old = ctx.local(f"{operation.spelling}_old", dtype)
    return (
        If(
            OUTER_FIRST,
            (
                Store(out, offset, Const(-1, INDEX_DTYPE)),
                Store(aux, offset, Const(float("nan"), dtype)),
            ),
        ),
        Let(old, Load(aux, offset, dtype)),
        If(
            Logical(
                "and",
                (
                    Unary("not", _isnan(value)),
                    Logical(
                        "or",
                        (_isnan(old), Compare(_better(operation.outer), value, old)),
                    ),
                ),
            ),
            (Store(aux, offset, value), Store(out, offset, index)),
        ),
    )


def _top(
    operation: LoweredOperation,
    value: Expr,
    dtype: torch.dtype,
    slots: OperationSlots,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    """Insert the value into the sorted top-k entries of its element.

    Entries start missing (NaN); an arg reduction also carries the macro-step
    index and prefers the earlier step among equal values.
    """

    k, name = operation.k, operation.spelling
    base = ctx.local(f"{name}_base", INDEX_DTYPE)
    rank = ctx.local(f"{name}_rank", INDEX_DTYPE)
    entry = Binary("+", base, rank)
    # (slot, carried entry, stored entry, inserted value, missing entry)
    lanes = [
        (
            slots.aux if operation.stores_index else slots.output,
            ctx.local(f"{name}_new", dtype),
            ctx.local(f"{name}_old", dtype),
            value,
            Const(float("nan"), dtype),
        )
    ]
    new, old = lanes[0][1], lanes[0][2]
    precedes: Expr = Compare(_better(operation.outer), new, old)
    if operation.stores_index:
        new_index = ctx.local(f"{name}_new_index", INDEX_DTYPE)
        old_index = ctx.local(f"{name}_old_index", INDEX_DTYPE)
        lanes.append(
            (
                slots.output,
                new_index,
                old_index,
                ctx.macro_index,
                Const(-1, INDEX_DTYPE),
            )
        )
        ties = Logical(
            "and", (Compare("==", new, old), Compare("<", new_index, old_index))
        )
        precedes = Logical("or", (precedes, ties))
    insert = Logical(
        "and", (Unary("not", _isnan(new)), Logical("or", (_isnan(old), precedes)))
    )
    # A new outer window reads its entries as missing instead of storing
    # them first: a backend need not order a store before a load of the same
    # element from another lane, so no entry is read back after a store.
    return (
        Let(base, Binary("*", ctx.offset, Const(k, INDEX_DTYPE))),
        *(Let(carried, start) for _slot, carried, _stored, start, _missing in lanes),
        ForK(
            rank,
            k,
            (
                *(
                    Let(
                        stored,
                        Select(OUTER_FIRST, missing, Load(slot, entry, stored.type)),
                    )
                    for slot, _carried, stored, _start, missing in lanes
                ),
                If(
                    Logical("or", (insert, OUTER_FIRST)),
                    tuple(
                        Store(slot, entry, Select(insert, carried, stored))
                        for slot, carried, stored, *_ in lanes
                    ),
                ),
                If(
                    insert,
                    tuple(
                        Assign(carried, stored) for _slot, carried, stored, *_ in lanes
                    ),
                ),
            ),
        ),
    )


def _compound(
    operation: LoweredOperation,
    value: Expr,
    dtype: torch.dtype,
    slots: OperationSlots,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    offset, out = ctx.offset, slots.output
    if operation.k > 1:
        return _top(operation, value, dtype, slots, ctx)
    if operation.stores_index:
        return _arg(operation, value, dtype, slots, ctx)
    match operation.outer:
        case Reduction.MEAN | Reduction.SUM:
            # Every inner window counts alike.
            one = Const(1, dtype)
            earlier = Binary("-", cast(ctx.macro_steps, dtype), one)
            statements, _result = accumulate(
                operation.outer,
                operation.spelling,
                value,
                dtype,
                out,
                slots.carry,
                replace(ctx, weight=one, old_weight=earlier),
                OUTER_FIRST,
            )
            return statements
        case Reduction.MAX | Reduction.MIN:
            folded = Call(
                _extremum(operation.outer), (Load(out, offset, dtype), value), dtype
            )
            return (
                If(
                    OUTER_FIRST,
                    (Store(out, offset, value),),
                    (Store(out, offset, folded),),
                ),
            )
        case Reduction.FIRST:
            return (If(OUTER_FIRST, (Store(out, offset, value),)),)
    return (Store(out, offset, value),)


def sample(
    operation: LoweredOperation,
    value: Expr,
    dtype: torch.dtype,
    slots: OperationSlots,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    """Update one output operation from a sampled or inner-window value."""

    if operation.inner is None:
        return _simple(operation, value, dtype, slots, ctx)
    return (If(INNER_LAST, _compound(operation, value, dtype, slots, ctx)),)


def _inner_reductions(operations: tuple[LoweredOperation, ...]) -> list[Reduction]:
    return sorted(
        {operation.inner for operation in operations if operation.inner is not None},
        key=lambda item: item.value,
    )


def variable_update(
    variable: str,
    operations: tuple[LoweredOperation, ...],
    value: Expr,
    dtype: torch.dtype,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    """One sample of every operation of ``variable`` at one element."""

    statements: list[Stmt] = []
    results: dict[Reduction, Expr] = {}
    for reduction in _inner_reductions(operations):
        slots = StoragePlan.inner_slots(variable, reduction, operations, dtype)
        recorded, results[reduction] = inner(reduction, value, dtype, slots, ctx)
        statements.extend(recorded)
    for operation in operations:
        if any(records_inner(operation, reduction) for reduction in results):
            # The inner reduction recorded this window in the same slots.
            continue
        sampled = value if operation.inner is None else results[operation.inner]
        statements.extend(
            sample(
                operation,
                sampled,
                dtype,
                StoragePlan.operation_slots(variable, operation, dtype),
                ctx,
            )
        )
    return tuple(statements)


def variable_settle(
    variable: str,
    operations: tuple[LoweredOperation, ...],
    dtype: torch.dtype,
    ctx: SampleContext,
) -> tuple[Stmt, ...]:
    """Close the inner windows of ``variable`` at one element without a sample.

    Simple operations already hold their window results; each compound
    operation folds its inner window's recorded result.  The next window's
    first sample restarts the recorded state.
    """

    statements: list[Stmt] = []
    results: dict[Reduction, Expr] = {}
    for reduction in _inner_reductions(operations):
        slots = StoragePlan.inner_slots(variable, reduction, operations, dtype)
        result = ctx.local(f"{reduction.value}_inner", dtype)
        statements.append(Let(result, Load(slots.state, ctx.offset, dtype)))
        results[reduction] = result
    for operation in operations:
        if operation.inner is not None:
            statements.extend(
                sample(
                    operation,
                    results[operation.inner],
                    dtype,
                    StoragePlan.operation_slots(variable, operation, dtype),
                    ctx,
                )
            )
    return tuple(statements)
