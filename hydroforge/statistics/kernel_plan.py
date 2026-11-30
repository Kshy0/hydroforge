# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Statistics lowered to kernel IR before any backend spelling.

:func:`plan_statistics` turns a lowered schedule into scatter pre-kernels
(zero, atomic add and, for scatter means, divide), and one sample body and,
with compound statistics, one settle body per variable of every output
group.  An output group becomes one kernel entry once a member mapping is
chosen (:meth:`StatisticsKernelPlan.group_kernels`):

``threads``
    One thread per saved point, member and level of an indexed group.
``loop``
    One thread per saved point, looping over members and levels.
``tiles``
    A block of lanes per saved point, unrolling members; level variables
    are ``[point, level]`` tiles whose level axis is contiguous.

A full-layout group maps one thread to each element in every mapping.
Sample bodies address their element through the locals ``t`` (member),
``point`` (saved point), ``idx`` (source index of the point), ``level``
and, in the full layout, ``linear``; the mapping defines them.  A scatter
add runs one thread per source point and member, or one lane per source
point unrolling members (:meth:`StatisticsKernelPlan.scatter_kernels`).

Scatter adds are atomic, so the order in which contributions to one target
are summed is unspecified: CUDA, Triton and Metal float32 scatter sums can
differ in their last bits between runs and from the sequential PyTorch CPU
and Metal float64 (destination-owned) sums, and so can ties of statistics
that compare them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from hydroforge.core.expr import (
    Expression,
    ExpressionSource,
    Reduction,
    ScatterSource,
    TensorSource,
)
from hydroforge.core.naming import sanitize_symbol
from hydroforge.kernels.codegen.expr import lower_expression
from hydroforge.kernels.codegen.ir import (
    PHASE,
    AtomicAdd,
    Binary,
    Block,
    Call,
    Cast,
    Compare,
    Const,
    Expr,
    ForK,
    Guard,
    If,
    KernelFunction,
    Let,
    Load,
    Logical,
    Names,
    Param,
    PhaseTest,
    Select,
    Stmt,
    Store,
    ThreadIndex,
    TileIndex,
    Var,
    cast,
)
from hydroforge.statistics.layout import AxisMap
from hydroforge.statistics.lowering import (
    LoweredVariable,
    OutputLayout,
    StatisticsLowering,
)
from hydroforge.statistics.phases import (
    CLOCK_CONTROL_LAYOUT,
    CONTROL_CLOCK_BASE,
    CONTROL_CLOCK_MIDPOINT,
    CONTROL_CLOCK_PREVIOUS,
    CONTROL_LAYOUT,
    CONTROL_MACRO_INDEX,
    CONTROL_MACRO_STEPS,
    CONTROL_OLD_WEIGHT,
    CONTROL_PHASE,
    CONTROL_WEIGHT,
    KERNEL_CONTROLS,
    SampleFlags,
)
from hydroforge.statistics.point_clock import TWO_DAYS, KernelClock
from hydroforge.statistics.reductions import (
    SampleContext,
    variable_settle,
    variable_update,
)
from hydroforge.statistics.storage import COUNT_DTYPE, StoragePlan, variable_slots

if TYPE_CHECKING:
    from hydroforge.statistics.ir import StatisticsIR
    from hydroforge.statistics.layout import StatisticsVariableLayout

_INDEX = torch.int64
LINEAR = Var("linear", _INDEX)
MEMBER = Var("t", _INDEX)
POINT = Var("point", _INDEX)
POINT_LINEAR = Var("point_linear", _INDEX)
SOURCE = Var("idx", _INDEX)
LEVEL = Var("level", _INDEX)
POINTS = Var("n_saved_points", _INDEX)
ELEMENTS = Var("n_elements", _INDEX)
TOTAL = Var("total", _INDEX)
SOURCE_SIZE = Var("source_size", _INDEX)
TARGET_SIZE = Var("target_size", _INDEX)
_SCATTER_SOURCE = Var("src", _INDEX)
_SCATTER_TARGET = Var("dst", _INDEX)
# Position in a scatter's contributing sources, and the buffer element of a
# needed target.
_SCATTER_SLOT = Var("slot", _INDEX)
_SCATTER_ELEMENT = Var("element", _INDEX)
_CONTROL_NAMES = {
    CONTROL_WEIGHT: "weight",
    CONTROL_OLD_WEIGHT: "old_weight",
    CONTROL_MACRO_STEPS: "num_macro_steps",
    CONTROL_PHASE: PHASE.name,
    CONTROL_MACRO_INDEX: "macro_step_index",
    CONTROL_CLOCK_BASE: "clock_base",
    CONTROL_CLOCK_MIDPOINT: "clock_midpoint",
    CONTROL_CLOCK_PREVIOUS: "clock_previous",
}
_CLOCK_INDEX = torch.int32
_RESERVED = (
    *(var.name for var in (LINEAR, MEMBER, POINT, POINT_LINEAR, SOURCE, LEVEL)),
    *(var.name for var in (POINTS, ELEMENTS)),
    *(var.name for var in (TOTAL, SOURCE_SIZE, TARGET_SIZE)),
    _SCATTER_SOURCE.name,
    _SCATTER_TARGET.name,
    _SCATTER_SLOT.name,
    _SCATTER_ELEMENT.name,
    *_CONTROL_NAMES.values(),
)


@dataclass(frozen=True, slots=True)
class StatisticsCompileContext:
    """Explicit read-only bindings needed by backend code generation.

    Tensor handles refer to runtime-owned storage; code generation neither
    allocates model state nor retains the model or its lifecycle service.
    """

    device: torch.device
    rank: int
    ensemble_size: int
    save_kernels: bool
    kernels_dir: Path | None
    variables: frozenset[str]
    layouts: Mapping[str, StatisticsVariableLayout]
    storage: Mapping[str, torch.Tensor]
    tensors: Mapping[str, torch.Tensor]
    symbol_names: Mapping[str, str]
    control_dtype: torch.dtype
    # Per-point local days (``StatisticsPlan.point_clock``); its tables are
    # bound in ``tensors`` and its weight slots in ``storage``.
    clock: KernelClock | None = None

    def symbol(self, name: str) -> str:
        return self.symbol_names.get(name) or sanitize_symbol(name)

    def buffer(self, name: str) -> torch.Tensor:
        tensor = self.tensors.get(name)
        return self.storage[name] if tensor is None else tensor

    def member_stride(self, name: str, logical_rank: int = 1) -> int:
        """The member stride of a bound buffer; 0 for a member-shared one."""

        tensor = self.buffer(name)
        if self.ensemble_size > 1 and tensor.ndim == logical_rank + 1:
            return int(tensor.shape[1])
        return 0

    def shared_plane(self, name: str, output: str) -> int | None:
        """The member plane of a full output that a shared buffer repeats."""

        layout = self.layouts[output]
        if not layout.batched or self.member_stride(
            name, logical_rank=layout.actual_ndim - 1
        ):
            return None
        return max(1, prod(layout.actual_shape[1:]))


@dataclass(frozen=True, slots=True)
class Count:
    """``factor`` times the saved points of the output index ``points``."""

    factor: int
    points: str | None = None

    def value(self, states: Mapping[str, torch.Tensor]) -> int:
        if self.points is None:
            return self.factor
        return self.factor * states[self.points].numel()


@dataclass(frozen=True, slots=True)
class StatisticsKernel:
    """One entry: buffers bind by parameter name, scalars by ``scalars``."""

    function: KernelFunction
    scalars: Mapping[str, Count]
    extent: Count
    phase_mask: int | None


@dataclass(frozen=True, slots=True)
class VariableBody:
    """One variable's sample body and, with compound statistics, its settle
    body (empty otherwise)."""

    name: str
    batched: bool
    level_axis: bool
    levels: int
    numel: int
    body: tuple[Stmt, ...]
    settle: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class GroupKernel:
    """One output group's buffers and variable bodies, before mapping."""

    name: str
    output_index: Param | None
    buffers: tuple[Param, ...]
    controls: tuple[Stmt, ...]
    variables: tuple[VariableBody, ...]
    phase_mask: int | None
    ensemble_size: int


@dataclass(frozen=True, slots=True)
class ScatterKernels:
    """The pre-kernels of one scatter source.

    ``add`` maps one thread to each source point and member; ``add_members``
    maps one lane to each source point and unrolls the members.  Both add
    atomically, so floating-point sums depend on the device's add order.
    """

    zero: StatisticsKernel
    add: StatisticsKernel
    add_members: StatisticsKernel
    divide: StatisticsKernel | None


Members = Literal["threads", "loop", "tiles"]


@dataclass(frozen=True, slots=True)
class StatisticsKernelPlan:
    lowering: StatisticsLowering
    # Aligned with the ordered scatters; ``None``: no output target selected.
    scatters: tuple[ScatterKernels | None, ...]
    groups: tuple[GroupKernel, ...]

    def scatter_kernels(self, *, unrolled: bool) -> tuple[StatisticsKernel, ...]:
        """Every scatter pre-kernel in launch order."""

        return tuple(
            kernel
            for scatter in self.scatters
            if scatter is not None
            for kernel in (
                scatter.zero,
                scatter.add_members if unrolled else scatter.add,
                scatter.divide,
            )
            if kernel is not None
        )

    def group_kernels(self, members: Members) -> tuple[StatisticsKernel, ...]:
        """One sample kernel per output group."""

        return tuple(_entry(group, members) for group in self.groups)

    def settle_kernels(self, members: Members) -> tuple[StatisticsKernel, ...]:
        """One settle kernel per output group with compound statistics."""

        return tuple(
            _entry(
                replace(
                    group,
                    name=f"{group.name}_settle",
                    variables=tuple(
                        replace(variable, body=variable.settle)
                        for variable in group.variables
                        if variable.settle
                    ),
                    phase_mask=None,
                ),
                members,
            )
            for group in self.groups
            if any(variable.settle for variable in group.variables)
        )

    def kernels(
        self, members: Literal["threads", "loop"]
    ) -> tuple[StatisticsKernel, ...]:
        """Every sample kernel of a thread program in launch order: the
        scatters, one thread per source point and member, then the groups."""

        return (*self.scatter_kernels(unrolled=False), *self.group_kernels(members))


def _control_params(dtype: torch.dtype, clock: bool = False) -> dict[str, Param]:
    dtypes = {name: dtype if kind is None else kind for name, kind in CONTROL_LAYOUT}
    params = {name: Param(name, dtypes[name], "read") for name in KERNEL_CONTROLS}
    if clock:
        params.update(
            {name: Param(name, kind, "read") for name, kind in CLOCK_CONTROL_LAYOUT}
        )
    return params


def _day_index(doubled: Expr) -> Expr:
    """``i(x) = [x >= 0] + [x >= 2T] + [x >= 4T]`` of a doubled local
    midpoint shifted by two days (see :mod:`hydroforge.statistics.point_clock`)."""

    terms = [
        Cast(Compare(">=", doubled, Const(k * TWO_DAYS, _CLOCK_INDEX)), _CLOCK_INDEX)
        for k in (0, 1, 2)
    ]
    return Binary("+", Binary("+", terms[0], terms[1]), terms[2])


def _ring(value: Expr, ring: int) -> Expr:
    """``value mod ring`` for ``0 <= value < 3 ring``."""

    size = Const(ring, _CLOCK_INDEX)
    once = Select(Compare(">=", value, size), Binary("-", value, size), value)
    return Select(Compare(">=", once, size), Binary("-", once, size), once)


def _clock_update(
    context: StatisticsCompileContext,
    variable: LoweredVariable,
    value: Expr,
    dtype: torch.dtype,
    point: Expr,
    offset: Expr,
    names: Names,
    prefix: str,
    controls: Mapping[str, Param],
) -> tuple[Stmt, ...]:
    """One sample of every operation of a variable on its points' local days.

    The whole step folds into one date per point; ``point`` is the element's
    row in the clock table, ``offset`` its element in one ring slot.  See
    :mod:`hydroforge.statistics.point_clock`.
    """

    clock = context.clock
    name = variable.variable.name
    layout = context.layouts[name]
    numel = Const(prod(layout.actual_shape), _INDEX)
    base, midpoint, previous = (
        _control_var(controls[item])
        for item in (CONTROL_CLOCK_BASE, CONTROL_CLOCK_MIDPOINT, CONTROL_CLOCK_PREVIOUS)
    )
    weight = _control_var(controls[CONTROL_WEIGHT])

    def local(role: str, kind: torch.dtype) -> Var:
        return names.var(f"{prefix}_clock_{role}", kind)

    shift, day, day_before, slot = (
        local(role, _CLOCK_INDEX) for role in ("shift", "day", "previous_day", "slot")
    )
    first = local("first", torch.bool)
    index = local("index", _INDEX)
    table = clock.tables[name]
    statements: list[Stmt] = [
        # Twice the offset plus two days, so every compared instant is
        # non-negative unless it lies at least a day before the step's date.
        Let(
            shift,
            Binary(
                "+",
                Binary("*", Load(table, point, _CLOCK_INDEX), Const(2, _CLOCK_INDEX)),
                Const(TWO_DAYS, _CLOCK_INDEX),
            ),
        ),
        Let(day, _day_index(Binary("+", midpoint, shift))),
        Let(day_before, _day_index(Binary("+", previous, shift))),
        # A step opens the point's date at its first substep when the last
        # sampled step lay in an earlier date.
        Let(
            first,
            Logical(
                "and",
                (
                    PhaseTest(int(SampleFlags.INNER_FIRST)),
                    Compare(">", day, day_before),
                ),
            ),
        ),
        Let(slot, _ring(Binary("+", base, day), clock.ring)),
        Let(index, Binary("+", Binary("*", cast(slot, _INDEX), numel), offset)),
    ]
    zero = Const(0, dtype)
    for operation in variable.operations:
        out = StoragePlan.output(name, operation.spelling)
        match operation.outer:
            case Reduction.MEAN | Reduction.SUM:
                # A mean holds its sum weighted by substep width until the
                # host divides it by the date's sampled seconds.
                old = local(f"{operation.spelling}_old", dtype)
                statements.extend(
                    (
                        Let(old, Select(first, zero, Load(out, index, dtype))),
                        Store(
                            out,
                            index,
                            Binary(
                                "+",
                                old,
                                Binary("*", cast(value, dtype), cast(weight, dtype)),
                            ),
                        ),
                    )
                )
            case Reduction.MAX | Reduction.MIN:
                extremum = "nan_max" if operation.outer is Reduction.MAX else "nan_min"
                folded = Call(extremum, (Load(out, index, dtype), value), dtype)
                statements.append(
                    If(first, (Store(out, index, value),), (Store(out, index, folded),))
                )
            case Reduction.FIRST:
                statements.append(If(first, (Store(out, index, value),)))
            case _:
                # A date closes at a step boundary: its last value is the
                # step's last sample.
                statements.append(
                    If(
                        PhaseTest(int(SampleFlags.STEP_LAST)),
                        (Store(out, index, value),),
                    )
                )
    return tuple(statements)


def _control_var(param: Param) -> Var:
    return Var(_CONTROL_NAMES[param.name], param.type)


def _read_control(param: Param) -> Let:
    return Let(_control_var(param), Load(param.name, Const(0), param.type))


def _gated(mask: int | None, control: Param) -> tuple[tuple[Param, ...], tuple]:
    """A pre-kernel's phase parameter and the return of skipped samples."""

    if mask is None:
        return (), ()
    return (control,), (_read_control(control), Guard(PhaseTest(mask)))


class _Values:
    """Loads and expressions of one sample, each computed once.

    ``offset`` addresses a buffer at the sample's element; ``element`` gives
    the sample's member (``None`` without members) and its element in the
    expression's logical shape, from which views address their fields.
    """

    def __init__(
        self,
        context: StatisticsCompileContext,
        lowering: StatisticsLowering,
        names: Names,
        prefix: str,
        dtype: torch.dtype,
        offset: Callable[[str], Expr],
        element: Callable[[], tuple[Expr | None, Expr]] | None = None,
    ) -> None:
        self.context = context
        self.sources = lowering.ir.sources
        self.names = names
        self.prefix = prefix
        self.dtype = dtype
        self.offset = offset
        self.element = element
        self.statements: list[Stmt] = []
        self.values: dict[Any, Var] = {}

    def expression(
        self,
        expression: Expression,
        dtype: torch.dtype | None = None,
        owner: str | None = None,
    ) -> Expr:
        names = {name: self.value(name) for name in expression.operands}
        for view in expression.views:
            names[view.key] = self.view(owner, view.key)
        return lower_expression(
            expression, names, self.dtype if dtype is None else dtype
        )

    def view(self, owner: str | None, key: str) -> Var:
        """The value a view of expression ``owner`` reads at this sample."""

        known = self.values.get((owner, key))
        if known is not None:
            return known
        if owner is None or self.element is None:
            raise ValueError(f"{key} is not available in this statistics kernel")
        geometry = self.context.layouts[owner].views[key]
        member, element = self.element()
        prefix = f"{self.prefix}_{self.context.symbol(geometry.field)}_view"
        if geometry.index is not None:
            index = self.context.buffer(geometry.index)
            row = cast(Load(geometry.index, element, index.dtype), _INDEX)
        else:
            row = _view_source(
                element,
                geometry.shape,
                geometry.field_shape,
                tuple(
                    AxisMap(start=start, step=step)
                    for start, step in zip(geometry.starts, geometry.steps, strict=True)
                ),
                self.names,
                prefix,
                self.statements,
            )
        offset = row
        if geometry.batched:
            plane = Const(prod(geometry.field_shape), _INDEX)
            offset = Binary("+", Binary("*", member, plane), row)
        dtype = self.context.buffer(geometry.field).dtype
        local = self.names.var(prefix, dtype)
        self.statements.append(
            Let(local, cast(Load(geometry.field, offset, dtype), dtype))
        )
        self.values[(owner, key)] = local
        return local

    def value(self, name: str) -> Var:
        known = self.values.get(name)
        if known is not None:
            return known
        source = self.sources.get(name) or TensorSource(name)
        if isinstance(source, ExpressionSource):
            # Preserve each virtual field's resolved precision boundary. The
            # consumer's expression casts this value to its own arithmetic type.
            dtype = self.context.layouts[name].dtype
            value = self.expression(source.expression, dtype, owner=name)
        else:
            key = (
                source.name
                if isinstance(source, TensorSource)
                else StoragePlan.scatter_buffer(name)
            )
            dtype = self.context.buffer(key).dtype
            value = Load(key, self.offset(key), dtype)
        local = self.names.var(f"{self.prefix}_{self.context.symbol(name)}", dtype)
        self.statements.append(Let(local, cast(value, dtype)))
        self.values[name] = local
        return local


def _saved_offset() -> Expr:
    """The saved-point row of the member in indexed storage."""

    return Binary("+", Binary("*", MEMBER, POINTS), POINT)


def _level_offset(row: Expr, width: Const) -> Expr:
    return Binary("+", Binary("*", row, width), LEVEL)


def _member_offset(stride: int, index: Expr) -> Expr:
    if stride == 0:
        return index
    return Binary("+", Binary("*", MEMBER, Const(stride, _INDEX)), index)


def _view_source(
    element: Expr,
    output_shape: tuple[int, ...],
    source_shape: tuple[int, ...],
    maps: tuple[AxisMap, ...],
    names: Names,
    prefix: str,
    statements: list[Stmt],
) -> Expr:
    """The source offset of a row-major output ``element``.

    Output axis ``d`` index ``o`` reads source row ``table_d[o]`` or, for a
    regular axis, ``start_d + step_d * o`` with no table load; the result is
    in the source's row-major strides.
    """

    source: Expr | None = None
    remaining = element
    for axis in range(len(output_shape) - 1, -1, -1):
        extent = Const(output_shape[axis], _INDEX)
        index = names.var(f"{prefix}_axis{axis}", _INDEX)
        statements.append(
            Let(index, remaining if axis == 0 else Binary("%", remaining, extent))
        )
        if axis:
            remaining = Binary("/", remaining, extent)
        item = maps[axis]
        row: Expr = index
        if item.table is not None:
            row = cast(Load(item.table, index, _INDEX), _INDEX)
        else:
            if item.step != 1:
                row = Binary("*", row, Const(item.step, _INDEX))
            if item.start:
                row = Binary("+", row, Const(item.start, _INDEX))
        stride = prod(source_shape[axis + 1 :])
        term = row if stride == 1 else Binary("*", row, Const(stride, _INDEX))
        source = term if source is None else Binary("+", term, source)
    return source if source is not None else Const(0, _INDEX)


def scatter_topology_names(symbol: str) -> tuple[str, str]:
    """Buffers of a scatter's needed targets and contributing sources."""

    return f"__hf_scatter_targets_{symbol}", f"__hf_scatter_sources_{symbol}"


def scatter_topology(
    ir: StatisticsIR,
    tensors: Mapping[str, torch.Tensor],
    widths: Mapping[str, int],
    symbol: Callable[[str], str],
) -> dict[str, torch.Tensor]:
    """The targets each scatter must produce and the sources reaching them.

    A scatter read only through one output selection needs just the
    selected targets: its zero and divide pre-kernels visit those, and its
    add visits the sources whose index reaches one of them. The topology is
    a cold-path product of the index and the selection, rebuilt whenever a
    structural update changes either. A scatter that another scatter reads,
    or an output reads whole, keeps every target.
    """

    topology: dict[str, torch.Tensor] = {}
    scatters = ir.ordered_scatters()
    for scatter in scatters:
        buffer = StoragePlan.scatter_buffer(scatter.name)
        if any(
            buffer in ir.scatter_inputs(other.name)
            for other in scatters
            if other.name != scatter.name
        ):
            continue
        groups = {
            variable.output_group
            for variable in ir.variables
            if buffer in ir.materialized_inputs(variable.name)
        }
        if len(groups) != 1 or "__full__" in groups:
            continue
        width = widths[scatter.name]
        selected = tensors[next(iter(groups))].detach().cpu().flatten().to(torch.int64)
        targets = torch.unique(selected[(selected >= 0) & (selected < width)])
        if targets.numel() >= width:
            continue
        index = tensors[scatter.source.index].detach().cpu().flatten().to(torch.int64)
        needed = torch.zeros(width, dtype=torch.bool)
        needed[targets] = True
        valid = (index >= 0) & (index < width)
        reaching = valid.clone()
        reaching[valid] = needed[index[valid]]
        device = tensors[scatter.source.index].device
        targets_name, sources_name = scatter_topology_names(symbol(scatter.name))
        topology[targets_name] = targets.to(device)
        topology[sources_name] = torch.nonzero(reaching).flatten().to(device)
    return topology


def _scatter(
    context: StatisticsCompileContext,
    lowering: StatisticsLowering,
    name: str,
    source: ScatterSource,
    control: Param,
) -> ScatterKernels | None:
    buffer = StoragePlan.scatter_buffer(name)
    count = (
        StoragePlan.scatter_count(name) if source.reduction is Reduction.MEAN else None
    )
    dtype = context.storage[buffer].dtype
    target_width = context.storage[buffer].shape[-1]
    members = context.ensemble_size if context.layouts[name].batched else 1
    sources = context.tensors[source.index].numel()
    mask = lowering.scatter_phase_mask(name)
    gate_params, gate = _gated(mask, control)
    symbol = context.symbol(name)
    total = Param(TOTAL.name, _INDEX)
    head = (*gate, Let(LINEAR, ThreadIndex()), Guard(Compare("<", LINEAR, TOTAL)))
    targets_name, sources_name = scatter_topology_names(symbol)
    compact = targets_name in context.tensors
    if compact:
        # Only the targets the outputs read, and the sources reaching them.
        targets = context.tensors[targets_name]
        needed = targets.numel()
        if not needed:
            # Outputs select no target of this scatter: it has no work at all.
            return None
        sources = context.tensors[sources_name].numel()
        target_params = (Param(targets_name, targets.dtype, "read"),)
        source_params = (Param(sources_name, torch.int64, "read"),)
    else:
        needed = target_width
        target_params = source_params = ()

    def target_row(slot: Expr) -> Expr:
        """The full-buffer element of the ``slot``-th written target."""

        if not compact:
            return LINEAR
        member = Binary("/", slot, Const(needed, _INDEX))
        row = Binary("-", slot, Binary("*", member, Const(needed, _INDEX)))
        return Binary(
            "+",
            Binary("*", member, Const(target_width, _INDEX)),
            Load(targets_name, row, _INDEX),
        )

    element = _SCATTER_ELEMENT
    targeted = (*head, Let(element, target_row(LINEAR)))

    def kernel(role, params, body, extent, **scalars) -> StatisticsKernel:
        return StatisticsKernel(
            KernelFunction(f"hf_scatter_{role}_{symbol}", tuple(params), body),
            {"total": Count(extent), **scalars},
            Count(extent),
            mask,
        )

    counts = () if count is None else (count,)
    zero = kernel(
        "zero",
        (
            Param(buffer, dtype, "write"),
            *(Param(item, COUNT_DTYPE, "write") for item in counts),
            *target_params,
            *gate_params,
            total,
        ),
        (
            *targeted,
            Store(buffer, element, Const(0, dtype)),
            *(Store(item, element, Const(0, COUNT_DTYPE)) for item in counts),
        ),
        needed * members,
    )

    names = Names(_RESERVED)
    values = _Values(
        context,
        lowering,
        names,
        "scatter",
        dtype,
        lambda key: _member_offset(context.member_stride(key), _SCATTER_SOURCE),
    )
    value = names.var("contribution", dtype)
    values.statements.append(Let(value, cast(values.expression(source.value), dtype)))
    leaves = [key for key in lowering.ir.scatter_inputs(name) if key != source.index]
    index_dtype = context.tensors[source.index].dtype
    target_offset = Binary("+", Binary("*", MEMBER, TARGET_SIZE), _SCATTER_TARGET)
    add_params = (
        Param(buffer, dtype, "atomic_add"),
        Param(source.index, index_dtype, "read"),
        *(Param(item, COUNT_DTYPE, "atomic_add") for item in counts),
        *(Param(key, context.buffer(key).dtype, "read") for key in leaves),
        *source_params,
        *gate_params,
        Param(SOURCE_SIZE.name, _INDEX),
        Param(TARGET_SIZE.name, _INDEX),
    )

    def source_row(position: Expr) -> tuple[Stmt, ...]:
        """Bind the source row of the ``position``-th contributor."""

        if not compact:
            return (Let(_SCATTER_SOURCE, position),)
        return (
            Let(_SCATTER_SLOT, position),
            Let(_SCATTER_SOURCE, Load(sources_name, _SCATTER_SLOT, _INDEX)),
        )

    target = (
        Let(
            _SCATTER_TARGET,
            cast(Load(source.index, _SCATTER_SOURCE, index_dtype), _INDEX),
        ),
        Guard(
            Logical(
                "and",
                (
                    Compare(">=", _SCATTER_TARGET, Const(0, _INDEX)),
                    Compare("<", _SCATTER_TARGET, TARGET_SIZE),
                ),
            )
        ),
    )
    contribution = (
        *values.statements,
        AtomicAdd(buffer, target_offset, value),
        *(AtomicAdd(item, target_offset, Const(1, COUNT_DTYPE)) for item in counts),
    )
    sizes = {"source_size": Count(sources), "target_size": Count(target_width)}
    add = kernel(
        "add",
        (*add_params, total),
        (
            *head,
            Let(MEMBER, Binary("/", LINEAR, SOURCE_SIZE)),
            *source_row(Binary("-", LINEAR, Binary("*", MEMBER, SOURCE_SIZE))),
            *target,
            *contribution,
        ),
        sources * members,
        **sizes,
    )
    add_members = StatisticsKernel(
        KernelFunction(
            f"hf_scatter_add_{symbol}",
            add_params,
            (
                *gate,
                Let(LINEAR, ThreadIndex()),
                Guard(Compare("<", LINEAR, SOURCE_SIZE)),
                *source_row(LINEAR),
                *target,
                ForK(MEMBER, members, contribution),
            ),
        ),
        sizes,
        Count(sources),
        mask,
    )
    if count is None:
        return ScatterKernels(zero, add, add_members, None)
    number = Var("count", COUNT_DTYPE)
    mean = Binary("/", Load(buffer, element, dtype), cast(number, dtype))
    divide = kernel(
        "divide",
        (
            Param(buffer, dtype, "read_write"),
            Param(count, COUNT_DTYPE, "read"),
            *target_params,
            *gate_params,
            total,
        ),
        (
            *targeted,
            Let(number, Load(count, element, COUNT_DTYPE)),
            Store(
                buffer,
                element,
                Select(
                    Compare(">", number, Const(0, COUNT_DTYPE)),
                    mean,
                    Const(float("nan"), dtype),
                ),
            ),
        ),
        needed * members,
    )
    return ScatterKernels(zero, add, add_members, divide)


def _variable(
    context: StatisticsCompileContext,
    lowering: StatisticsLowering,
    variable: LoweredVariable,
    names: Names,
    controls: Mapping[str, Param],
) -> VariableBody:
    name = variable.variable.name
    layout = context.layouts[name]
    dtype = layout.dtype
    prefix = context.symbol(name)
    levels = 1
    statements: list[Stmt] = []
    addressing: list[Stmt] = []
    source_shape = layout.source_shape
    output_shape = layout.actual_shape[int(layout.batched) :]
    rank = len(source_shape)

    def batched_key(key: str) -> bool:
        return context.member_stride(key, rank) != 0

    match variable.layout:
        case OutputLayout.FULL if layout.axes is not None or layout.gather is not None:
            # A view or the owned rows: decompose the output element and
            # read each axis through its rows.
            offset = LINEAR
            plane = prod(output_shape)
            element: Expr = LINEAR
            member: Expr | None = None
            if layout.batched:
                member = names.var(f"{prefix}_member", _INDEX)
                element = names.var(f"{prefix}_element", _INDEX)
                addressing.append(
                    Let(member, Binary("/", LINEAR, Const(plane, _INDEX)))
                )
                addressing.append(
                    Let(element, Binary("%", LINEAR, Const(plane, _INDEX)))
                )
            if layout.gather is not None:
                source = names.var(f"{prefix}_point", _INDEX)
                addressing.append(Let(source, Load(layout.gather, element, _INDEX)))
            else:
                source = _view_source(
                    element,
                    output_shape,
                    source_shape,
                    layout.axes,
                    names,
                    prefix,
                    addressing,
                )
            source_plane = Const(max(1, prod(source_shape)), _INDEX)

            def source_offset(key: str) -> Expr:
                if member is None or not batched_key(key):
                    return source
                return Binary("+", Binary("*", member, source_plane), source)

            def element_at() -> tuple[Expr | None, Expr]:
                return member, source

        case OutputLayout.FULL:
            offset = LINEAR

            def source_offset(key: str) -> Expr:
                plane = context.shared_plane(key, name)
                if plane is None:
                    return LINEAR
                return Binary("%", LINEAR, Const(plane, _INDEX))

            def element_at() -> tuple[Expr | None, Expr]:
                if not layout.batched:
                    return None, LINEAR
                plane = Const(max(1, prod(source_shape)), _INDEX)
                return Binary("/", LINEAR, plane), Binary("%", LINEAR, plane)

        case OutputLayout.INDEXED_VECTOR:
            offset = names.var(f"{prefix}_offset", _INDEX)
            statements.append(Let(offset, _saved_offset()))

            def source_offset(key: str) -> Expr:
                return _member_offset(context.member_stride(key), SOURCE)

            def element_at() -> tuple[Expr | None, Expr]:
                return MEMBER, SOURCE

        case _:
            levels = prod(output_shape[1:])
            width = Const(levels, _INDEX)
            offset = names.var(f"{prefix}_offset", _INDEX)
            statements.append(Let(offset, _level_offset(_saved_offset(), width)))
            inner_axes = (
                (AxisMap(),) * len(output_shape[1:])
                if layout.axes is None
                else layout.axes[1:]
            )
            inner: Expr = LEVEL
            if not all(item.identity for item in inner_axes) or tuple(
                output_shape[1:]
            ) != tuple(source_shape[1:]):
                inner = _view_source(
                    LEVEL,
                    output_shape[1:],
                    source_shape[1:],
                    inner_axes,
                    names,
                    prefix,
                    addressing,
                )
            row = Const(prod(source_shape[1:]), _INDEX)

            def source_offset(key: str) -> Expr:
                point = _member_offset(context.member_stride(key, rank), SOURCE)
                return Binary("+", Binary("*", point, row), inner)

            def element_at() -> tuple[Expr | None, Expr]:
                return MEMBER, Binary("+", Binary("*", SOURCE, row), inner)

    point: Expr | None = None
    if context.clock is not None:
        if name in context.clock.uniform:
            # One offset for every element: the table's only entry.
            point = Const(0, _INDEX)
        elif variable.layout is OutputLayout.FULL:
            if layout.gather is not None:
                raise ValueError(
                    f"statistics output {name!r} is a point view; a point_clock "
                    "spanning several time zones has no offsets for its points"
                )
            # The row of the element along the field's leading (point) axis:
            # the whole coordinate, or on a rank the rows it owns.
            point = LINEAR
            if layout.batched:
                point = Binary("%", point, Const(max(1, prod(output_shape)), _INDEX))
            if len(output_shape) > 1:
                point = Binary(
                    "/", point, Const(max(1, prod(output_shape[1:])), _INDEX)
                )
        else:
            point = POINT
    ctx = SampleContext(
        offset=offset,
        weight=_control_var(controls[CONTROL_WEIGHT]),
        old_weight=_control_var(controls[CONTROL_OLD_WEIGHT]),
        macro_steps=_control_var(controls[CONTROL_MACRO_STEPS]),
        macro_index=_control_var(controls[CONTROL_MACRO_INDEX]),
        names=names,
        prefix=prefix,
    )
    head = tuple(statements)
    statements.extend(addressing)
    values = _Values(context, lowering, names, prefix, dtype, source_offset, element_at)
    value = values.value(name)
    statements.extend(values.statements)
    if point is None:
        statements.extend(variable_update(name, variable.operations, value, dtype, ctx))
    else:
        statements.extend(
            _clock_update(
                context, variable, value, dtype, point, offset, names, prefix, controls
            )
        )
    settle: tuple[Stmt, ...] = ()
    if any(operation.inner is not None for operation in variable.operations):
        settle = (*head, *variable_settle(name, variable.operations, dtype, ctx))
    return VariableBody(
        name,
        layout.batched,
        variable.layout is OutputLayout.INDEXED_LEVEL,
        levels,
        prod(layout.actual_shape),
        tuple(statements),
        settle,
    )


def _group(
    context: StatisticsCompileContext,
    lowering: StatisticsLowering,
    position: int,
    output_index: str,
    variables: tuple[LoweredVariable, ...],
    controls: Mapping[str, Param],
) -> GroupKernel:
    full = output_index == "__full__"
    names = Names(_RESERVED)
    index = (
        None
        if full
        else Param(output_index, context.tensors[output_index].dtype, "read")
    )
    buffers = {} if index is None else {output_index: index}
    inputs = sorted(
        {
            key
            for variable in variables
            for key in lowering.ir.materialized_inputs(variable.variable.name)
        }
    )
    for key in inputs:
        buffers.setdefault(key, Param(key, context.buffer(key).dtype, "read"))
    for variable in variables:
        gather = context.layouts[variable.variable.name].gather
        if gather is not None:
            buffers.setdefault(
                gather, Param(gather, context.buffer(gather).dtype, "read")
            )
        for item in context.layouts[variable.variable.name].axes or ():
            if item.table is not None:
                buffers.setdefault(
                    item.table,
                    Param(item.table, context.buffer(item.table).dtype, "read"),
                )
    for variable in variables:
        name = variable.variable.name
        for slot in variable_slots(
            name, variable.variable.operations, (), context.layouts[name].dtype
        ):
            buffers[slot.name] = Param(
                slot.name, context.storage[slot.name].dtype, "read_write"
            )
        clock = context.clock
        if clock is not None:
            table = clock.tables[name]
            buffers.setdefault(table, Param(table, context.buffer(table).dtype, "read"))
    buffers.update(controls)
    bodies = tuple(
        _variable(context, lowering, variable, names, controls)
        for variable in variables
    )
    return GroupKernel(
        # The position keeps names distinct when selections sanitize alike.
        name=(
            "hf_full"
            if full
            else f"hf_indexed{position}_{context.symbol(output_index)}"
        ),
        output_index=index,
        buffers=tuple(buffers.values()),
        controls=tuple(_read_control(param) for param in controls.values()),
        variables=bodies,
        phase_mask=lowering.group_phase_mask(output_index),
        ensemble_size=context.ensemble_size,
    )


def plan_statistics(
    context: StatisticsCompileContext, lowering: StatisticsLowering
) -> StatisticsKernelPlan:
    """Lower every scatter and output group of ``lowering`` to kernel IR."""

    controls = _control_params(context.control_dtype, context.clock is not None)
    scatters = tuple(
        _scatter(
            context, lowering, scatter.name, scatter.source, controls[CONTROL_PHASE]
        )
        for scatter in lowering.ir.ordered_scatters()
    )
    groups = tuple(
        _group(context, lowering, position, output_index, variables, controls)
        for position, (output_index, variables) in enumerate(
            lowering.grouped_variables.items()
        )
    )
    return StatisticsKernelPlan(lowering, scatters, groups)


def _all(conditions: Sequence[Expr]) -> Expr | None:
    if len(conditions) < 2:
        return conditions[0] if conditions else None
    return Logical("and", tuple(conditions))


def _entry(group: GroupKernel, members: Members) -> StatisticsKernel:
    if group.output_index is None:
        return _full_entry(group, members)
    if members == "tiles":
        return _tile_entry(group)
    if members == "loop":
        return _loop_entry(group)
    return _thread_entry(group)


def _phase_guard(group: GroupKernel) -> tuple[Stmt, ...]:
    if group.phase_mask is None:
        return ()
    return (Guard(PhaseTest(group.phase_mask)),)


def _full_entry(group: GroupKernel, members: Members) -> StatisticsKernel:
    """One thread per element; members are part of the flat index.

    Tiles leave the variables spanning every element unbounded, so their
    statements share one block.
    """

    extent = max(variable.numel for variable in group.variables)
    body = (
        Let(LINEAR, ThreadIndex()),
        Guard(Compare("<", LINEAR, ELEMENTS)),
        *group.controls,
        *_phase_guard(group),
        *(
            node
            for variable in group.variables
            for node in (
                variable.body
                if members == "tiles" and variable.numel == extent
                else (
                    If(
                        Compare("<", LINEAR, Const(variable.numel, _INDEX)),
                        variable.body,
                    ),
                )
            )
        ),
    )
    params = (*group.buffers, Param(ELEMENTS.name, _INDEX))
    return StatisticsKernel(
        KernelFunction(group.name, params, body),
        {ELEMENTS.name: Count(extent)},
        Count(extent),
        group.phase_mask,
    )


def _indexed(
    group: GroupKernel, body: tuple[Stmt, ...], factor: int
) -> StatisticsKernel:
    index = group.output_index.name
    return StatisticsKernel(
        KernelFunction(group.name, (*group.buffers, Param(POINTS.name, _INDEX)), body),
        {POINTS.name: Count(1, index)},
        Count(factor, index),
        group.phase_mask,
    )


def _source_index(group: GroupKernel) -> Let:
    index = group.output_index
    return Let(SOURCE, cast(Load(index.name, POINT, index.type), _INDEX))


_FIRST_MEMBER = Compare("==", MEMBER, Const(0, _INDEX))


def _loop_entry(group: GroupKernel) -> StatisticsKernel:
    """One thread per saved point, looping over members and levels."""

    batched: list[Stmt] = []
    shared: list[Stmt] = []
    for variable in group.variables:
        body = variable.body
        if variable.level_axis:
            body = (ForK(LEVEL, variable.levels, body),)
        (batched if variable.batched else shared).append(
            body[0] if len(body) == 1 else Block(body)
        )
    if shared:
        batched.append(If(_FIRST_MEMBER, tuple(shared)))
    body = (
        Let(POINT, ThreadIndex()),
        Guard(Compare("<", POINT, POINTS)),
        *group.controls,
        *_phase_guard(group),
        _source_index(group),
        ForK(MEMBER, group.ensemble_size, tuple(batched)),
    )
    return _indexed(group, body, 1)


def _tile_entry(group: GroupKernel) -> StatisticsKernel:
    """A block of lanes per saved point, unrolling members.

    Level variables run on ``[point, level]`` tiles over a power-of-two level
    axis, so each point's levels are contiguous; a group with any of them
    addresses its points as a column.
    """

    batched: list[Stmt] = []
    shared: list[Stmt] = []
    for variable in group.variables:
        body = variable.body
        if variable.level_axis:
            width = 1 << (variable.levels - 1).bit_length()
            levels = Compare("<", LEVEL, Const(variable.levels, _INDEX))
            body = (Block((Let(LEVEL, TileIndex(1, width)), If(levels, body))),)
        (batched if variable.batched else shared).extend(body)
    if shared:
        batched.append(If(_FIRST_MEMBER, tuple(shared)))
    tiled = any(variable.level_axis for variable in group.variables)
    body = (
        Let(POINT, TileIndex(0) if tiled else ThreadIndex()),
        Guard(Compare("<", POINT, POINTS)),
        *group.controls,
        *_phase_guard(group),
        _source_index(group),
        ForK(MEMBER, group.ensemble_size, tuple(batched)),
    )
    return _indexed(group, body, 1)


def _thread_entry(group: GroupKernel) -> StatisticsKernel:
    """One thread per saved point, member and level.

    Vector variables use one thread per point and member; only level
    variables spread over the level axis, so no vector lane idles.
    """

    ensemble = group.ensemble_size
    levels = max(variable.levels for variable in group.variables)
    width = Const(max(1, levels), _INDEX)
    parts = []
    for level_axis in (False, True):
        variables = [
            variable
            for variable in group.variables
            if variable.level_axis == level_axis
        ]
        if not variables:
            continue
        guarded = []
        for variable in variables:
            condition = _all(
                (
                    *(
                        (Compare("<", LEVEL, Const(variable.levels, _INDEX)),)
                        if level_axis
                        else ()
                    ),
                    *(() if variable.batched else (_FIRST_MEMBER,)),
                )
            )
            guarded.append(
                Block(variable.body)
                if condition is None
                else If(condition, variable.body)
            )
        point = Binary("/", LINEAR, width) if level_axis else LINEAR
        parts.append(
            Block(
                (
                    Let(POINT_LINEAR, point),
                    Let(MEMBER, Binary("/", POINT_LINEAR, POINTS)),
                    Let(POINT, Binary("-", POINT_LINEAR, Binary("*", MEMBER, POINTS))),
                    *((Let(LEVEL, Binary("%", LINEAR, width)),) if level_axis else ()),
                    If(
                        Compare("<", MEMBER, Const(ensemble, _INDEX)),
                        (_source_index(group), *guarded),
                    ),
                )
            )
        )
    total = Binary("*", POINTS, Const(ensemble * levels, _INDEX))
    body = (
        Let(LINEAR, ThreadIndex()),
        Guard(Compare("<", LINEAR, total)),
        *group.controls,
        *_phase_guard(group),
        *parts,
    )
    return _indexed(group, body, ensemble * levels)
