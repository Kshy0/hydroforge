# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Declarative statistics windows and their canonical output requests."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from hydroforge.core.expr import parse_operation
from hydroforge.core.time import DateLike, declared_dates, utc_offset_duration
from hydroforge.core.validation import HydroForgeModel

CalendarPeriod = Literal["day", "month", "year"]
_MAX_MONTH_DAYS = {
    month: 30 if month in {2, 4, 6, 9, 11} else 31 for month in range(1, 13)
}


class EveryStep(HydroForgeModel):
    """Every model call is a complete inner statistics window."""


class CalendarWindow(HydroForgeModel):
    period: CalendarPeriod
    start_month: int = Field(default=1, ge=1, le=12)
    start_day: int = Field(default=1, ge=1, le=31)

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        if self.period != "year" and (self.start_month != 1 or self.start_day != 1):
            raise ValueError("custom origins are supported only for year windows")
        # The longest month in any supported calendar; whether the origin
        # exists in every year is checked once a schedule binds the calendar.
        if self.start_day > _MAX_MONTH_DAYS[self.start_month]:
            raise ValueError(
                f"annual statistics origin {self.start_month:02d}-"
                f"{self.start_day:02d} does not exist in any supported calendar"
            )
        return self


class ExplicitWindow(HydroForgeModel):
    name: str = Field(min_length=1)
    start: DateLike
    end: DateLike

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        start, end = declared_dates(
            {
                f"explicit window {self.name!r} start": self.start,
                f"explicit window {self.name!r} end": self.end,
            }
        )
        if end <= start:
            raise ValueError(f"explicit window {self.name!r} is empty")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        return self


class ExplicitWindows(HydroForgeModel):
    windows: tuple[ExplicitWindow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_windows(self) -> Self:
        names = tuple(window.name for window in self.windows)
        if len(set(names)) != len(names):
            raise ValueError("explicit statistics window names must be unique")
        dates = declared_dates(
            {
                f"explicit window {index} {bound}": getattr(window, bound)
                for index, window in enumerate(self.windows)
                for bound in ("start", "end")
            }
        )
        # Each window was validated on construction; joint normalization
        # only changes the date representation.
        windows = tuple(
            ExplicitWindow.model_construct(name=window.name, start=start, end=end)
            for window, start, end in zip(
                self.windows, dates[0::2], dates[1::2], strict=True
            )
        )
        object.__setattr__(self, "windows", windows)
        previous_end: DateLike | None = None
        for window in windows:
            if previous_end is not None and window.start < previous_end:
                raise ValueError("explicit statistics windows must not overlap")
            previous_end = window.end
        return self


WindowRule = EveryStep | CalendarWindow | ExplicitWindows


class PointClock(HydroForgeModel):
    """A local clock for every output point, keyed by the point's coordinate ID.

    Every window of a plan with a point clock is evaluated on each point's
    own local time, ``local = model time + utc_offsets[i]`` for the point
    whose ``coordinate`` ID is ``ids[i]``: days, months and years (and the
    annual origin) start at the point's local midnight, explicit windows are
    declared in local time, and the record labelled ``D`` holds every point's
    statistic over its own local window starting ``D``.  Simple statistics
    (``mean``, ``max``, ``last``, ...) aggregate the samples of the local
    inner window; compound ones (``max_mean``, ``argmax_mean``, ...) fold the
    local inner results over the local outer window, their indices counting
    inner windows as without a point clock.  An offset is the position of the
    day boundary relative to the model's UTC clock in whole seconds, so a day
    starting at 08:00 local time takes the time-zone offset minus eight hours.

    Days are made of whole model steps: each step belongs, for each point, to
    the one local date holding most of it (the date containing its local
    midpoint; a midpoint exactly on local midnight belongs to the date
    starting there), and every substep of the step folds into that date.
    Nothing inside a step is split, so a day-long step stays on its UTC date
    for any offset within twelve hours, and finer steps resolve the offset
    to the nearest whole step.  Offsets lie within a day of UTC; model steps
    last at most a day, and they and the schedule start are whole seconds.

    ``incomplete="drop"`` publishes only the windows every point's local
    window lies wholly inside the run (like ``partial_period="drop"``): a
    point's first (last) date is whole unless a step of the same length
    before the first (after the last) step would also fall in it.
    ``"nan"`` publishes every window with samples and writes NaN where a
    point's window is cut by the start or end of the run.  Either way a point
    whose window collected no sample (outputs disabled for all of it) is NaN
    on a published window (an index output: -1).  Explicit windows must start
    and end on local midnights.

    The table covers every point of every rank, so ranks agree on the dates
    they publish without communication.
    """

    coordinate: str = Field(min_length=1)
    ids: tuple[int, ...] = Field(min_length=1)
    utc_offsets: tuple[timedelta, ...] = Field(min_length=1)
    incomplete: Literal["drop", "nan"] = "drop"

    @model_validator(mode="before")
    @classmethod
    def _normalize_tables(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "ids" in data:
            data["ids"] = _point_ids(data["ids"])
        if "utc_offsets" in data:
            data["utc_offsets"] = _point_offsets(data["utc_offsets"])
        return data

    @model_validator(mode="after")
    def _validate_tables(self) -> Self:
        if len(self.ids) != len(self.utc_offsets):
            raise ValueError(
                f"point clock has {len(self.ids)} ids but "
                f"{len(self.utc_offsets)} utc_offsets"
            )
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("point clock ids must be unique")
        return self


def _point_ids(values: Any) -> tuple[int, ...]:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("point clock ids must be one-dimensional")
    if array.size and array.dtype.kind not in "iu":
        raise TypeError("point clock ids must be integers")
    if array.dtype.kind == "u" and array.size and array.max() > np.iinfo(np.int64).max:
        raise ValueError("point clock ids must fit int64")
    return tuple(int(item) for item in array.astype(np.int64, copy=False))


def _point_offsets(values: Any) -> tuple[timedelta, ...]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("point clock utc_offsets must be one-dimensional")
        if values.dtype.kind != "m":
            raise TypeError(
                "point clock utc_offsets arrays must have a timedelta64 dtype "
                "such as timedelta64[m]; bare numbers have no unit"
            )
        if np.isnat(values).any():
            raise ValueError("point clock utc_offsets must not contain NaT")
        values = [
            timedelta(microseconds=int(item))
            for item in _microseconds(values).astype(np.int64)
        ]
    return tuple(
        utc_offset_duration(
            _microseconds(value).item() if isinstance(value, np.timedelta64) else value,
            label="point clock utc_offset",
        )
        for value in values
    )


def _microseconds(values: Any) -> Any:
    """``values`` in microseconds, neither truncated nor wrapped around."""

    micro = values.astype("timedelta64[us]")
    # Comparing in the common unit would wrap the same way.
    if np.any(micro.astype(values.dtype) != values):
        raise ValueError(
            "point clock utc_offset must be a whole number of seconds within "
            "a day of UTC"
        )
    return micro


class StatisticsOutput(HydroForgeModel):
    """One canonical output compiled from ``OutputConfig.variables``."""

    name: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    expression: str | None = Field(default=None, min_length=1)
    view: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_output(self) -> Self:
        if self.operation == "static":
            if self.expression is not None or self.view is not None:
                raise ValueError("static statistics outputs must name a declared field")
            return self
        parse_operation(self.operation)
        return self


class StatisticsPlan(HydroForgeModel):
    """User-defined temporal windows for model statistics.

    Simple statistics aggregate the samples of each ``inner`` window;
    compound statistics fold complete inner results over ``outer`` windows
    (the inner rule when omitted).  Windows follow the schedule whether or
    not a step collects output: a step called with ``output_enabled=False``
    contributes no sample, but windows keep their boundaries and still close
    there.  A window without samples publishes nothing and takes no part in
    the outer fold, and means weight only the sampled time.  Spin-up steps
    belong to no window; the main timeline starts new windows.

    ``partial_period="close"`` publishes the incomplete windows at both ends
    of the schedule; ``"drop"`` keeps only complete outer periods at both
    ends, including the inner windows of a dropped period, and therefore
    requires ``simulation_schedule``.

    Windows are evaluated on the model clock.  ``point_clock`` evaluates
    them on local time instead, every output point on its own (see
    :class:`PointClock`; one time zone gives every point the same offset),
    with model steps of up to a day folded whole into local dates.  It
    requires calendar or explicit windows (no ``EveryStep``), simple
    reductions ``mean``, ``sum``, ``max``, ``min``, ``first`` and ``last``
    (compound statistics of any kind) and a UTC schedule; its ``incomplete`` rule replaces ``partial_period``, which
    must keep its default.  A schedule whose forcing already shifted its
    records to local time (``SimulationSchedule.utc_offset``) runs on local
    time and takes no point clock.
    """

    inner: WindowRule = EveryStep()
    outer: WindowRule | None = None
    partial_period: Literal["close", "drop"] = "close"
    point_clock: PointClock | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_scalar_offset(cls, data: Any) -> Any:
        if isinstance(data, dict) and "utc_offset" in data:
            raise ValueError(
                "StatisticsPlan has no utc_offset; local-time statistics use "
                "point_clock=PointClock(...), giving every point the same "
                "utc_offsets entry for a single time zone"
            )
        return data

    @model_validator(mode="after")
    def _validate_point_clock(self) -> Self:
        if self.point_clock is None:
            return self
        if isinstance(self.inner, EveryStep) or isinstance(
            self.effective_outer, EveryStep
        ):
            raise ValueError(
                "a statistics point_clock evaluates calendar or explicit "
                "windows on local time; EveryStep windows have none"
            )
        if self.partial_period != "close":
            raise ValueError(
                "a statistics point_clock decides incomplete dates through "
                "PointClock.incomplete; leave partial_period at its default"
            )
        return self

    @property
    def effective_outer(self) -> WindowRule:
        """Return the resolved outer rule without rewriting caller input."""

        return self.inner if self.outer is None else self.outer

    @property
    def _effective_outer(self) -> WindowRule:
        """Private alias of :attr:`effective_outer` kept for existing callers."""

        return self.effective_outer
