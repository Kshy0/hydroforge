# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Accumulator storage of compiled statistics and the one source of its names.

Every slot a statistics program allocates, binds or publishes is named by a
:class:`StoragePlan` rule: operation outputs ``{variable}_{operation}``,
arg-reduction values ``..._aux``, inner window states, and scatter buffers
and counts.

A variable with a simple ``mean`` records its inner ``mean`` window in the
same output slot: both are the weighted mean of the open inner window, whose
accumulated sample weight is carried once as a scalar control across all
variables.

A float32 mean or sum also keeps what rounding took from it (``..._carry``),
because the increments of many samples fall below the resolution of the running
value: at 300 K, a 1 K anomaly is lost after 65,000 samples.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from hydroforge.core.expr import Reduction, ScatterSource, StatisticOperation

if TYPE_CHECKING:
    from hydroforge.statistics.ir import StatisticsProgram
    from hydroforge.statistics.layout import StatisticsVariableLayout

INDEX_DTYPE = torch.int64
COUNT_DTYPE = torch.int32


def _compensated(reduction: Reduction, dtype: torch.dtype) -> bool:
    return dtype == torch.float32 and reduction in {Reduction.MEAN, Reduction.SUM}


class StorageInitialization(StrEnum):
    __str__ = Enum.__str__
    __format__ = Enum.__format__

    ZERO = "zero"
    NEGATIVE_INFINITY = "negative_infinity"
    POSITIVE_INFINITY = "positive_infinity"


def storage_initialization(reduction: Reduction) -> StorageInitialization:
    if reduction is Reduction.MAX:
        return StorageInitialization.NEGATIVE_INFINITY
    if reduction is Reduction.MIN:
        return StorageInitialization.POSITIVE_INFINITY
    return StorageInitialization.ZERO


@dataclass(frozen=True, slots=True)
class StorageSlot:
    """One allocation; ``owner`` is its statistic variable or scatter field."""

    name: str
    owner: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    initialization: StorageInitialization
    output: bool


@dataclass(frozen=True, slots=True)
class OperationSlots:
    """The slots one output operation updates."""

    output: str
    aux: str | None
    carry: str | None = None


@dataclass(frozen=True, slots=True)
class InnerSlots:
    """The recorded state of one inner window reduction."""

    state: str
    carry: str | None = None


@dataclass(frozen=True, slots=True)
class StoragePlan:
    """Every storage slot of one program, in allocation order."""

    slots: Mapping[str, StorageSlot]

    @staticmethod
    def output(variable: str, operation: str) -> str:
        return f"{variable}_{operation}"

    @staticmethod
    def aux(variable: str, operation: str) -> str:
        return f"{variable}_{operation}_aux"

    @staticmethod
    def inner_state(variable: str, inner: Reduction) -> str:
        return f"{variable}_{inner.value}_inner_state"

    @staticmethod
    def carry(state: str) -> str:
        return f"{state}_carry"

    @staticmethod
    def scatter_buffer(name: str) -> str:
        return f"__scatter_buf_{name}"

    @staticmethod
    def scatter_count(name: str) -> str:
        return f"__scatter_cnt_{name}"

    @classmethod
    def operation_slots(
        cls, variable: str, operation: StatisticOperation, dtype: torch.dtype
    ) -> OperationSlots:
        output = cls.output(variable, operation.spelling)
        return OperationSlots(
            output,
            cls.aux(variable, operation.spelling) if operation.stores_index else None,
            cls.carry(output) if _compensated(operation.outer, dtype) else None,
        )

    @classmethod
    def inner_slots(
        cls,
        variable: str,
        inner: Reduction,
        operations: Iterable[StatisticOperation],
        dtype: torch.dtype,
    ) -> InnerSlots:
        """The recorded state of ``inner``; ``operations`` are the variable's
        own, one of which may already record that reduction of the window as
        its result (:func:`records_inner`)."""

        state = cls.inner_state(variable, inner)
        for operation in operations:
            if records_inner(operation, inner):
                state = cls.output(variable, operation.spelling)
        return InnerSlots(
            state, cls.carry(state) if _compensated(inner, dtype) else None
        )

    def owned_by(self, owners: Iterable[str]) -> tuple[str, ...]:
        """Names of the slots of ``owners``, in allocation order."""

        owners = frozenset(owners)
        return tuple(name for name, slot in self.slots.items() if slot.owner in owners)


def records_inner(operation: StatisticOperation, inner: Reduction) -> bool:
    """Whether the simple ``operation`` stores what an inner ``inner`` records:
    ``max`` holds the inner maxima ``max_max`` or ``mean_max`` fold."""

    return (
        operation.inner is None
        and operation.outer is inner
        and operation.k == 1
        and not operation.stores_index
    )


def variable_slots(
    variable: str,
    operations: Iterable[StatisticOperation],
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[StorageSlot, ...]:
    """Slots of one statistic variable of ``shape`` and value ``dtype``."""

    operations = tuple(operations)
    slots: dict[str, StorageSlot] = {}

    def add(name, slot_shape, slot_dtype, initialization, output=False) -> None:
        # A shared inner state may name a simple operation's output first.
        if name not in slots or output and not slots[name].output:
            slots[name] = StorageSlot(
                name, variable, slot_shape, slot_dtype, initialization, output
            )

    zero = StorageInitialization.ZERO
    for operation in operations:
        operation_shape = shape + (operation.k,) if operation.k > 1 else shape
        initialization = storage_initialization(operation.outer)
        names = StoragePlan.operation_slots(variable, operation, dtype)
        if names.carry is not None:
            add(names.carry, shape, dtype, zero)
        if operation.stores_index:
            add(names.output, operation_shape, INDEX_DTYPE, zero, output=True)
            add(names.aux, operation_shape, dtype, initialization)
        else:
            add(names.output, operation_shape, dtype, initialization, output=True)
        if operation.inner is None:
            continue
        # A ``last`` inner state records the last sampled value for a window
        # closed by a step that collects no output.
        inner = StoragePlan.inner_slots(variable, operation.inner, operations, dtype)
        add(inner.state, shape, dtype, storage_initialization(operation.inner))
        if inner.carry is not None:
            add(inner.carry, shape, dtype, zero)
    return tuple(slots.values())


def build_storage_plan(
    program: StatisticsProgram,
    layouts: Mapping[str, StatisticsVariableLayout],
    variables: Iterable[str],
    ensemble_size: int,
) -> StoragePlan:
    """Scatter buffers of every scatter source, then each variable's slots."""

    slots: dict[str, StorageSlot] = {}
    zero = StorageInitialization.ZERO
    for name, source in program.sources.items():
        if not isinstance(source, ScatterSource):
            continue
        layout = layouts[name]
        extent = layout.scatter_extent
        shape = (ensemble_size, extent) if layout.batched else (extent,)
        buffer = StoragePlan.scatter_buffer(name)
        slots[buffer] = StorageSlot(buffer, name, shape, layout.dtype, zero, False)
        if source.reduction is Reduction.MEAN:
            count = StoragePlan.scatter_count(name)
            slots[count] = StorageSlot(count, name, shape, COUNT_DTYPE, zero, False)
    for variable in variables:
        layout = layouts[variable]
        for slot in variable_slots(
            variable,
            program.operations[variable],
            layout.actual_shape,
            layout.dtype,
        ):
            slots[slot.name] = slot
    return StoragePlan(MappingProxyType(slots))
