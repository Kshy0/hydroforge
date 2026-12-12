# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Local calendar windows of a statistics point clock.

The kernels of a point clock fold every point's samples into its local days
(:mod:`hydroforge.statistics.point_clock`).  Every window of the plan is a
union of local days: a point's local month is its local days labelled in that
month, wherever its offset puts them in UTC.  So the windows are evaluated on
the axis of local dates, one synthetic day-long step per date, by the same
window controller and window state as plans without a point clock: they
supply the calendars, annual origins, explicit windows (which must lie on
local midnights), window alignment, incomplete periods at both ends, labels
and the macro-step indices of compound statistics.

:class:`LocalWindows` is the host side: it turns each completed date into
fold and publish events, deciding only from the full offset table (so every
rank decides alike) and changing only snapshot state.  :class:`LocalFold`
applies the events to accumulators once per date, after the step commits:

* inner windows fold the local days of each needed reduction: a ``mean``
  sums weighted sums and divides by the exact sampled seconds, ``max`` takes
  the largest daily maximum, ``first``/``last`` the earliest/latest sampled
  day's, ...;
* compound statistics fold each complete inner result into the outer window
  by the rules of the kernels without a point clock (``nan_max`` ignores a
  missing value, ``argmax`` records the inner window's index, ``top-k``
  keeps the k best with earlier windows first among equals).

A point's window is missing (NaN, or -1 for an index) when it has no sample,
and in ``incomplete="nan"`` mode also when the run cuts it.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch

from hydroforge.contracts.schedule import SimulationSchedule
from hydroforge.contracts.windows import CalendarWindow, StatisticsPlan
from hydroforge.core.expr import Reduction, StatisticOperation
from hydroforge.kernels.emulated import EmulatedTensor
from hydroforge.statistics.phases import SampleFlags, sample_phase
from hydroforge.statistics.point_clock import PointClockTimeline, PublishedDate
from hydroforge.statistics.windows import (
    StatisticsWindowController,
    WindowState,
    bind_statistics_plan_schedule,
    validate_statistics_window_schedule,
)

_TABLE_CACHE_BYTES = 64 << 20
_INNER_LAST = int(SampleFlags.INNER_LAST)
_OUTER_FIRST = int(SampleFlags.OUTER_FIRST)


@dataclass(frozen=True, slots=True)
class ResetInner:
    """A new inner window opens: its accumulators restart."""


@dataclass(frozen=True, slots=True)
class FoldDate:
    """Fold one local date's day partials into the open inner window."""

    date: PublishedDate


@dataclass(frozen=True, slots=True)
class FoldInner:
    """Fold the closing inner window's results into the outer window.

    ``ok`` are the offsets whose inner window is sampled and complete;
    ``weights`` each offset's sampled seconds of it; ``indices`` each
    offset's macro-step index of the window in its outer window (its own
    earlier sampled inner windows there), which ``restart`` reopens.
    """

    indices: Mapping[int, int]
    restart: bool
    ok: frozenset[int]
    weights: Mapping[int, float]


@dataclass(frozen=True, slots=True)
class Publish:
    """Publish ``keys`` at local ``label``."""

    label: Any
    keys: tuple[str, ...]
    inner_ok: frozenset[int]
    inner_weights: Mapping[int, float]
    outer_ok: frozenset[int]
    outer_counts: Mapping[int, int]


def _local_plan(plan: StatisticsPlan, *, drop: bool) -> StatisticsPlan:
    return StatisticsPlan(
        inner=plan.inner,
        outer=plan.outer,
        partial_period="drop" if drop else "close",
    )


def local_window_plan(
    plan: StatisticsPlan, timeline: PointClockTimeline
) -> tuple[SimulationSchedule, StatisticsPlan]:
    """The local-date schedule of a run and its validated local plan.

    The schedule holds one day step per date the run publishes; a run that
    publishes none (too short for a whole local date) is validated on the
    dates its steps touch, so its windows are checked all the same.  Model
    compilation and :class:`LocalWindows` share this check.
    """

    first, last = timeline.first_date(), timeline.last_date()
    if last < first:
        first = min(timeline.first_dates.values())
        last = max(timeline.last_dates.values())
    schedule = SimulationSchedule.regular(
        start=timeline.label(first),
        end=timeline.label(last + 1),
        step=timedelta(days=1),
        calendar=timeline.calendar,
    )
    local = _local_plan(plan, drop=not timeline.nan)
    local = bind_statistics_plan_schedule(local, schedule)
    validate_statistics_window_schedule(local, schedule)
    return schedule, local


class LocalWindows:
    """The plan's windows on the local-date axis of one run."""

    def __init__(
        self,
        plan: StatisticsPlan,
        timeline: PointClockTimeline,
        start: int,
        *,
        inner_outputs: tuple[str, ...],
        outer_outputs: tuple[str, ...],
    ) -> None:
        self.timeline = timeline
        self.classes = timeline.classes
        self.run_start = start
        self.first = timeline.first_date()
        self.last = timeline.last_date()
        self.inner_outputs = inner_outputs
        self.outer_outputs = outer_outputs
        self.schedule: SimulationSchedule | None = None
        self.controller: StatisticsWindowController | None = None
        schedule, local = local_window_plan(plan, timeline)
        if self.last >= self.first:
            self.schedule = schedule
            self.plan = local
            self.controller = StatisticsWindowController(local, self.schedule)
        self.state = WindowState(inner_outputs, outer_outputs, None)
        self._reset_inner(True)
        self._reset_outer(True)

    # Host bookkeeping, all of it snapshot state.

    def _reset_inner(self, edge: bool) -> None:
        self.inner_weights = dict.fromkeys(self.classes, 0.0)
        self.inner_complete = dict.fromkeys(self.classes, edge)

    def _reset_outer(self, edge: bool) -> None:
        self.outer_complete = dict.fromkeys(self.classes, edge)
        self.outer_counts = dict.fromkeys(self.classes, 0)
        # Sampled inner windows of each offset so far: a window's index
        # never depends on dates only other offsets sampled.
        self.outer_sampled = dict.fromkeys(self.classes, 0)

    def snapshot_state(self) -> tuple[Any, ...]:
        return (
            None if self.controller is None else self.controller.snapshot_state(),
            self.state.snapshot_state(),
            dict(self.inner_weights),
            dict(self.inner_complete),
            dict(self.outer_complete),
            dict(self.outer_counts),
            dict(self.outer_sampled),
        )

    def restore_snapshot_state(self, state: tuple[Any, ...]) -> None:
        controller, window, inner_w, inner_c, outer_c, outer_n, outer_s = state
        if self.controller is not None:
            self.controller.restore_snapshot_state(controller)
        self.state.restore_snapshot_state(window)
        self.inner_weights, self.inner_complete = dict(inner_w), dict(inner_c)
        self.outer_complete, self.outer_counts = dict(outer_c), dict(outer_n)
        self.outer_sampled = dict(outer_s)

    # Window edges: a window the run cuts is incomplete at every offset.

    def _starts_window(self, rule: Any, step: Any) -> bool:
        return self.controller._starts_complete_period(rule, step.start)

    def _ends_window(self, rule: Any, step: Any) -> bool:
        if isinstance(rule, CalendarWindow):
            return StatisticsWindowController._is_calendar_boundary(rule, step.end)
        located = self.controller._locate(rule, step.start)
        return located is not None and step.end == located[1].end

    def advance(self, date: PublishedDate) -> list[Any]:
        """The events of one completed local date, in order."""

        if self.controller is None or not self.first <= date.date <= self.last:
            return []
        step = self.schedule._step_at_trusted(date.date - self.first)
        events = self.controller.resolve(step)
        sampling = not date.empty
        state = self.state
        flags = state.begin(events, sampling=sampling, time=date.label)
        if events is None:
            state.close()
            return []
        plan = self.plan
        out: list[Any] = []
        if events.outer_first:
            self._reset_outer(self._starts_window(plan.effective_outer, step))
        if events.inner_first:
            self._reset_inner(self._starts_window(plan.inner, step))
            out.append(ResetInner())
        out.append(FoldDate(date))
        for seconds in self.classes:
            self.inner_weights[seconds] += date.weights[seconds]
            if seconds in date.incomplete:
                self.inner_complete[seconds] = False
        # The shared claim keeps the window state's accounting; indices
        # are per offset (below).
        restart: int | None = None
        if sampling:
            phase = sample_phase(flags, first=True, last=True)
            if phase & _INNER_LAST:
                state.claim(phase)
                restart = phase & _OUTER_FIRST
        else:
            phase = state.settle_phase()
            if phase:
                state.claim(phase)
                restart = phase & _OUTER_FIRST
        inner_ok: frozenset[int] = frozenset()
        if events.inner_last:
            ends = self._ends_window(plan.inner, step)
            complete = {s: self.inner_complete[s] and ends for s in self.classes}
            inner_ok = frozenset(
                s for s in self.classes if complete[s] and self.inner_weights[s] > 0
            )
            indices = dict(self.outer_sampled)
            for seconds in self.classes:
                self.outer_complete[seconds] &= complete[seconds]
                self.outer_counts[seconds] += seconds in inner_ok
                self.outer_sampled[seconds] += self.inner_weights[seconds] > 0
            if restart is not None:
                out.append(
                    FoldInner(
                        indices, bool(restart), inner_ok, dict(self.inner_weights)
                    )
                )
        outer_ok: frozenset[int] = frozenset()
        if events.outer_last:
            ends = self._ends_window(plan.effective_outer, step)
            outer_ok = frozenset(
                s
                for s in self.classes
                if self.outer_complete[s] and ends and self.outer_counts[s] > 0
            )
        for label, keys in state.close():
            # Published now: a later window without samples publishes nothing.
            state.dirty.difference_update(keys)
            out.append(
                Publish(
                    label,
                    tuple(keys),
                    inner_ok,
                    dict(self.inner_weights),
                    outer_ok,
                    dict(self.outer_counts),
                )
            )
        return out


@dataclass(frozen=True, slots=True)
class ClockVariable:
    """One statistic variable of a point clock.

    ``days`` maps each day reduction to its ring of day partials; ``outputs``
    lists the variable's published outputs.
    """

    name: str
    axis: int
    classes: Mapping[int, torch.Tensor]
    rows: int
    days: Mapping[Reduction, torch.Tensor]
    outputs: tuple[tuple[str, StatisticOperation], ...]


def _along(vector: torch.Tensor, variable: ClockVariable, ndim: int) -> torch.Tensor:
    """A per-point table (or a one-entry table of a single offset) along the
    variable's point axis of an ``ndim`` tensor."""

    shape = [1] * ndim
    shape[variable.axis] = vector.shape[0]
    return vector.view(shape)


class LocalFold:
    """Accumulators of a point clock's local windows (applied at commit).

    Day partials in encoded float64 (Metal) are decoded once per date and
    folded in float64 on the CPU, where their output buffers live.

    Records are written into the output buffers, which the sinks copy.  An
    inner window of one date reads its day partials as they are; a second
    date widens a sum to the accumulator dtype.  Masks and divisors are
    per-offset tables (a single offset's has one entry): a divisor is NaN off
    the offsets a result keeps, so one division also masks.
    """

    def __init__(
        self,
        variables: tuple[ClockVariable, ...],
        buffers: Mapping[str, torch.Tensor],
        *,
        wide: bool,
    ) -> None:
        self.variables = variables
        self.buffers = buffers
        self.wide = wide
        self._inner: dict[tuple[str, Reduction], torch.Tensor] = {}
        self._seen: dict[str, torch.Tensor] = {}
        self._outer: dict[str, dict[str, torch.Tensor]] = {}
        # Each point's offset class, and per-point tables of recent class
        # values: whole days repeat, so most dates reuse them.
        self._order: dict[str, tuple[int, ...]] = {}
        self._class_of: dict[str, torch.Tensor] = {}
        self._tables: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._table_bytes = 0
        self.peak_table_bytes = 0
        self._constants: dict[tuple[Any, ...], torch.Tensor] = {}
        self._decoded: frozenset[str] = frozenset(
            variable.name
            for variable in variables
            if any(isinstance(ring, EmulatedTensor) for ring in variable.days.values())
        )
        # Clock variables on one output coordinate share their class map.
        indices: dict[tuple[int, torch.device], torch.Tensor] = {}
        for variable in variables:
            device = self._device(variable)
            order = tuple(sorted(variable.classes))
            key = (id(variable.classes), device)
            index = indices.get(key)
            if index is None:
                index = indices[key] = torch.zeros(
                    variable.rows, dtype=torch.int64, device=device
                )
                for position, seconds in enumerate(order):
                    index.index_fill_(0, variable.classes[seconds].to(device), position)
            self._order[variable.name] = order
            self._class_of[variable.name] = index

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor this fold holds (its accumulators, masks and tables)."""

        held: list[torch.Tensor] = [
            *self._inner.values(),
            *self._seen.values(),
            *self._class_of.values(),
            *self._tables.values(),
            *self._constants.values(),
        ]
        for state in self._outer.values():
            held.extend(state.values())
        return tuple(held)

    def _device(self, variable: ClockVariable) -> torch.device:
        if variable.name in self._decoded:
            return torch.device("cpu")
        return next(iter(variable.days.values())).device

    def _day(self, variable: ClockVariable, reduction: Reduction, slot: int):
        """One date's day partials of ``reduction``, as an ordinary tensor."""

        day = variable.days[reduction][slot]
        if isinstance(day, EmulatedTensor):
            return day.decode()
        return day

    def _accumulator(self, dtype: torch.dtype) -> torch.dtype:
        return torch.float64 if self.wide or dtype == torch.float64 else dtype

    def _constant(self, value: Any, like: torch.Tensor) -> torch.Tensor:
        """A cached 0-d ``value`` of ``like``'s dtype and device."""

        key = (repr(value), like.dtype, like.device)
        constant = self._constants.get(key)
        if constant is None:
            constant = self._constants[key] = torch.full(
                (), value, dtype=like.dtype, device=like.device
            )
        return constant

    def _missing(self, like: torch.Tensor) -> torch.Tensor:
        return self._constant(
            float("nan") if like.dtype.is_floating_point else -1, like
        )

    def _table(
        self,
        variable: ClockVariable,
        dtype: torch.dtype,
        per_class: tuple,
        kind: str = "",
    ) -> torch.Tensor:
        """The per-point table of per-class values (``None`` is NaN)."""

        index = self._class_of[variable.name]
        key = (id(index), kind, dtype, per_class)
        table = self._tables.get(key)
        if table is not None:
            self._tables.move_to_end(key)
        else:
            values = tuple(float("nan") if v is None else v for v in per_class)
            classes = torch.tensor(values, dtype=dtype).to(index.device)
            # One offset: a one-entry table broadcasts along the points.
            size = classes.element_size() * (
                1 if len(per_class) == 1 else index.numel()
            )
            if size > _TABLE_CACHE_BYTES:
                return classes[index]
            # Keep both the expanded device tables and small host keys bounded.
            while (
                len(self._tables) >= 256
                or self._table_bytes + size > _TABLE_CACHE_BYTES
            ):
                _, oldest = self._tables.popitem(last=False)
                self._table_bytes -= oldest.nbytes
            table = self._tables[key] = (
                classes if len(per_class) == 1 else classes[index]
            )
            self._table_bytes += table.nbytes
            self.peak_table_bytes = max(self.peak_table_bytes, self._table_bytes)
        return table

    def _rows(
        self,
        variable: ClockVariable,
        offsets: Any,
        value: Any = True,
        dtype: torch.dtype = torch.float32,
    ):
        """Per-point values (in ``dtype``) of a per-offset ``value`` mapping,
        or the mask of the points whose offset is in ``offsets``."""

        order = self._order[variable.name]
        if isinstance(value, Mapping):
            per_class = tuple(float(value[seconds]) for seconds in order)
        else:
            selected = frozenset(offsets)
            per_class = tuple(seconds in selected for seconds in order)
            dtype = torch.bool
        # Counts (1.0, 1.0) and the mask (True, True) are equal tuples.
        return self._table(variable, dtype, per_class)

    def _divisor(
        self,
        variable: ClockVariable,
        ok: frozenset[int],
        value: Mapping[int, float],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Per-point ``value`` of the offsets in ``ok``, NaN elsewhere."""

        per_class = tuple(
            float(value[seconds]) if seconds in ok else None
            for seconds in self._order[variable.name]
        )
        return self._table(variable, dtype, per_class, "divisor")

    # Inner windows.

    def reset_inner(self) -> None:
        self._inner.clear()
        self._seen.clear()

    def fold_date(self, date: PublishedDate) -> None:
        sampled = frozenset(s for s, w in date.weights.items() if w > 0)
        for variable in self.variables:
            has = self._rows(variable, sampled)
            seen = self._seen.get(variable.name)
            for reduction in variable.days:
                day = self._day(variable, reduction, date.slot)
                where = _along(has, variable, day.dim())
                key = (variable.name, reduction)
                acc = self._inner.get(key)
                if reduction in {Reduction.MEAN, Reduction.SUM}:
                    if acc is None:
                        # One date's sum is exact in its own dtype.
                        acc = torch.where(where, day, 0.0)
                    else:
                        kind = self._accumulator(day.dtype)
                        if acc.dtype != kind:
                            acc = acc.to(kind)
                        acc.add_(torch.where(where, day, 0.0))
                elif acc is None:
                    acc = torch.where(where, day, math.nan)
                elif reduction is Reduction.MAX:
                    torch.where(where, torch.fmax(acc, day), acc, out=acc)
                elif reduction is Reduction.MIN:
                    torch.where(where, torch.fmin(acc, day), acc, out=acc)
                elif reduction is Reduction.FIRST:
                    fresh = where & ~_along(seen, variable, day.dim())
                    torch.where(fresh, day, acc, out=acc)
                else:
                    torch.where(where, day, acc, out=acc)
                self._inner[key] = acc
            # Earlier sampled dates matter to ``first`` only.
            if seen is None or Reduction.FIRST not in variable.days:
                self._seen[variable.name] = has
            else:
                self._seen[variable.name] = seen | has

    def _inner_into(
        self,
        variable: ClockVariable,
        reduction: Reduction,
        ok: frozenset[int],
        weights: Mapping[int, float],
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Write the open inner window's ``reduction`` (NaN off ``ok``) into
        ``out`` and return it."""

        acc = self._inner.get((variable.name, reduction))
        if acc is None:
            return out.fill_(float("nan"))
        if reduction is Reduction.MEAN:
            # Exact seconds in the accumulator's dtype (float64 when wide or
            # decoded): float32 holds whole seconds only up to 2**24.
            kind = self._accumulator(acc.dtype)
            divisor = self._divisor(variable, ok, weights, kind)
            return torch.div(acc, _along(divisor, variable, acc.dim()), out=out)
        mask = _along(self._rows(variable, ok), variable, acc.dim())
        if acc.dtype == out.dtype:
            return torch.where(mask, acc, self._missing(acc), out=out)
        return out.copy_(torch.where(mask, acc, self._missing(acc)))

    def inner_result(
        self,
        variable: ClockVariable,
        reduction: Reduction,
        ok: frozenset[int],
        weights: Mapping[int, float],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """The open inner window's ``reduction``; NaN off ``ok``."""

        ring = variable.days[reduction]
        out = torch.empty(ring.shape[1:], dtype=dtype, device=self._device(variable))
        return self._inner_into(variable, reduction, ok, weights, out)

    # Outer windows (compound statistics).

    def _indices(
        self, variable: ClockVariable, indices: Mapping[int, int], ndim: int
    ) -> int | torch.Tensor:
        """The inner window's index of every point: one number when every
        offset has the same, else per point (never cached: it changes every
        window)."""

        order = self._order[variable.name]
        values = {indices[seconds] for seconds in order}
        if len(values) == 1:
            return values.pop()
        index = self._class_of[variable.name]
        table = torch.tensor(
            tuple(indices[seconds] for seconds in order), dtype=torch.int64
        ).to(index.device)
        return _along(table[index], variable, ndim)

    def fold_inner(self, event: FoldInner) -> None:
        for variable in self.variables:
            ok = self._rows(variable, event.ok)
            index: int | torch.Tensor | None = None
            # Each inner reduction once, whatever folds it.
            inner: dict[tuple[Reduction, torch.dtype], torch.Tensor] = {}
            for key, operation in variable.outputs:
                if operation.inner is None:
                    continue
                buffer = self.buffers[key]
                value_dtype = (
                    variable.days[operation.inner].dtype
                    if operation.stores_index
                    else buffer.dtype
                )
                x = inner.get((operation.inner, value_dtype))
                if x is None:
                    x = inner[operation.inner, value_dtype] = self.inner_result(
                        variable, operation.inner, event.ok, event.weights, value_dtype
                    )
                state = self._outer.get(key)
                if state is None or event.restart:
                    state = self._outer[key] = self._fresh(buffer, x, operation)
                counted = _along(ok, variable, x.dim())
                if index is None:
                    index = self._indices(variable, event.indices, x.dim())
                self._fold(state, operation, x, counted, index)

    def _fresh(
        self, buffer: torch.Tensor, x: torch.Tensor, operation: StatisticOperation
    ) -> dict[str, torch.Tensor]:
        nan = float("nan")
        if operation.k > 1:
            values = torch.full(buffer.shape, nan, dtype=x.dtype, device=x.device)
            index = torch.full(buffer.shape, -1, dtype=torch.int64, device=x.device)
            return {"values": values, "index": index}
        if operation.stores_index:
            return {
                "value": torch.full_like(x, nan),
                "index": torch.full(x.shape, -1, dtype=torch.int64, device=x.device),
            }
        if operation.outer in {Reduction.MEAN, Reduction.SUM}:
            kind = self._accumulator(x.dtype)
            return {"total": torch.zeros(x.shape, dtype=kind, device=x.device)}
        return {
            "value": torch.full_like(x, nan),
            "seen": torch.zeros(x.shape, dtype=torch.bool, device=x.device),
        }

    def _fold(
        self,
        state: dict[str, torch.Tensor],
        operation: StatisticOperation,
        x: torch.Tensor,
        counted: torch.Tensor,
        index: int | torch.Tensor,
    ) -> None:
        outer = operation.outer
        better = torch.gt if outer is Reduction.MAX else torch.lt
        if operation.k > 1:
            # Insert into the k best, kept best first with missing slots
            # last: the candidate goes after every value ranking at or
            # ahead of it (an earlier window precedes an equal later one).
            # A missing candidate lands in a missing slot, changing nothing;
            # an infinite value still ranks.
            values, indices = state["values"], state["index"]
            candidate = torch.where(counted, x, math.nan).unsqueeze(-1)
            ahead = ~(torch.isnan(values) | better(candidate, values))
            position = ahead.sum(dim=-1, keepdim=True)
            slots = torch.arange(values.shape[-1], device=values.device)
            slot = (
                index.expand(x.shape).unsqueeze(-1).to(indices.dtype)
                if isinstance(index, torch.Tensor)
                else index
            )
            keep, here = slots < position, slots == position
            new_values = torch.where(
                keep,
                values,
                torch.where(here, candidate, values.roll(1, dims=-1)),
            )
            new_index = torch.where(
                keep,
                indices,
                torch.where(here, slot, indices.roll(1, dims=-1)),
            )
            state["values"] = new_values
            state["index"] = new_index.masked_fill_(torch.isnan(new_values), -1)
            return
        if operation.stores_index:
            value = state["value"]
            take = counted & ~torch.isnan(x) & (torch.isnan(value) | better(x, value))
            torch.where(take, x, value, out=value)
            target = state["index"]
            if isinstance(index, torch.Tensor):
                torch.where(take, index, target, out=target)
            else:
                target.masked_fill_(take, index)
            return
        if outer in {Reduction.MEAN, Reduction.SUM}:
            state["total"].add_(torch.where(counted, x, 0.0))
            return
        value = state["value"]
        if outer is Reduction.MAX:
            torch.where(counted, torch.fmax(value, x), value, out=value)
        elif outer is Reduction.MIN:
            torch.where(counted, torch.fmin(value, x), value, out=value)
        elif outer is Reduction.FIRST:
            torch.where(counted & ~state["seen"], x, value, out=value)
        else:
            torch.where(counted, x, value, out=value)
        state["seen"].logical_or_(counted)

    def _outer_into(
        self,
        variable: ClockVariable,
        key: str,
        operation: StatisticOperation,
        event: Publish,
    ) -> torch.Tensor:
        """Write the closing outer window's result into its buffer."""

        buffer = self.buffers[key]
        state = self._outer.get(key)
        if state is None:
            return buffer.fill_(-1 if not buffer.dtype.is_floating_point else math.nan)
        if operation.outer is Reduction.MEAN and operation.k == 1:
            total = state["total"]
            counts = self._divisor(
                variable, event.outer_ok, event.outer_counts, total.dtype
            )
            return torch.div(total, _along(counts, variable, total.dim()), out=buffer)
        if operation.k > 1:
            result = state["index" if operation.stores_index else "values"]
        elif operation.stores_index:
            result = state["index"]
        elif operation.outer is Reduction.SUM:
            result = state["total"]
        else:
            result = state["value"]
        mask = _along(self._rows(variable, event.outer_ok), variable, result.dim())
        if result.dtype != buffer.dtype:
            result = result.to(buffer.dtype)
        return torch.where(mask, result, self._missing(buffer), out=buffer)

    def publish(self, event: Publish) -> dict[str, torch.Tensor]:
        """Write the records of ``event`` into their buffers; the sinks copy
        them before the buffers change again."""

        keys = frozenset(event.keys)
        values: dict[str, torch.Tensor] = {}
        for variable in self.variables:
            for key, operation in variable.outputs:
                if key not in keys:
                    continue
                buffer = self.buffers[key]
                if operation.inner is None:
                    values[key] = self._inner_into(
                        variable,
                        operation.outer,
                        event.inner_ok,
                        event.inner_weights,
                        buffer,
                    )
                else:
                    values[key] = self._outer_into(variable, key, operation, event)
        return values
