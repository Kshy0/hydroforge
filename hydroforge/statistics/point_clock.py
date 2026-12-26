# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Local days per output point in whole model steps (``point_clock``).

Every main step belongs, for each point, to exactly one local date: the one
holding most of the step, i.e. the date containing the step's local
midpoint.  Point ``p``'s day boundary lies ``δ_p`` after UTC midnight
(``local = UTC + δ_p``, whole seconds, ``|δ_p| <`` a day), so the step
``[s, e)`` (seconds after the epoch, the UTC midnight of the schedule start)
lies in local date ``⌊(s + e + 2 δ_p) / 2T⌋`` with ``T`` a day.  A midpoint
exactly on a local midnight belongs to the date starting there.  Samples
are never split: every substep of a step folds into the step's date, so a
day-long step stays on its UTC date for any ``|δ_p| < 12 h``.

The host writes three int32 scalars per step: the ring slot of the step's
UTC date ``U = ⌊(s + e) / 2T⌋`` less two, the doubled midpoint ``M`` after
``2 T U`` and the doubled midpoint of the last sampled step after the same
origin.  With ``u = M + 2 δ_p + 2 T`` a kernel finds the point's date
``U - 2 + i(u)``, ``i(x) = [x >= 0] + [x >= 2T] + [x >= 4T]``, by three
comparisons; a sample opens the date at the first substep of a step whose
previous sampled step lay in an earlier date.

``mean`` accumulates the sum of value times substep width; the host divides
a published date by each offset's sampled seconds of it, the durations of
the sampled steps in it.  Each output keeps a ring of
``R = 1 + ⌈(spread + Δ) / T⌉`` dates (``spread`` the range of offsets, ``Δ``
the longest step, at least two): date ``D`` lives in slot ``D mod R`` from
its first sample until the step after which no point can still reach it,
when it is published.  Every rank derives the dates from the full offset
table.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np

from hydroforge.contracts.schedule import SimulationSchedule
from hydroforge.contracts.windows import PointClock
from hydroforge.core.time import timedelta_microseconds

_SECOND = 1_000_000
DAY_SECONDS = 86_400
# Doubled midpoints are compared against doubled days.
TWO_DAYS = 2 * DAY_SECONDS
# The doubled midpoint of the last sampled step when none is recent: every
# kernel sees it in a date before the current one.
NO_PREVIOUS = -3 * TWO_DAYS


@dataclass(frozen=True, slots=True)
class KernelClock:
    """What statistics kernels read of a point clock: the ring length and,
    per variable, the buffer of its points' offsets in seconds; a
    ``uniform`` variable's buffer holds the one offset of all its elements."""

    ring: int
    tables: Any
    uniform: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PublishedDate:
    """One completed local date, read from ring slot ``slot``.

    ``weights`` holds each offset's sampled seconds of the date (the divisor
    of a ``mean``); ``incomplete`` the offsets whose day the run cuts and
    ``missing`` those without a whole sampled day (no samples or cut).  An
    ``empty`` date has no sample at any offset: it only advances windows.
    """

    date: int
    slot: int
    label: Any
    weights: Any
    missing: frozenset[int]
    incomplete: frozenset[int] = frozenset()

    @property
    def empty(self) -> bool:
        return not any(self.weights.values())


def _whole_seconds(value: timedelta, label: str) -> int:
    microseconds = timedelta_microseconds(value)
    if microseconds % _SECOND:
        raise ValueError(
            f"a statistics point_clock requires {label} on whole seconds; got {value}"
        )
    return microseconds // _SECOND


class PointClockTimeline:
    """A validated point clock bound to a schedule."""

    def __init__(self, clock: PointClock, schedule: SimulationSchedule) -> None:
        if schedule.utc_offset is not None:
            raise ValueError(
                "a statistics point_clock and a forcing utc_offset are mutually "
                "exclusive: the schedule already runs on the forcing's local "
                f"clock (utc_offset={schedule.utc_offset!r})"
            )
        self.clock = clock
        start = schedule.start
        self.epoch = start.replace(hour=0, minute=0, second=0, microsecond=0)
        self.num_main_steps = schedule.num_main_steps
        self.num_spinup_steps = schedule._num_spinup_steps
        if schedule._is_regular:
            longest = _whole_seconds(schedule.cadence, "the model step")
        else:
            first = self.num_spinup_steps
            longest = max(
                (
                    _whole_seconds(item.end - item.start, "every model step")
                    for item in schedule.explicit_steps[first:]
                ),
                default=0,
            )
        if longest > DAY_SECONDS:
            raise ValueError(
                "a statistics point_clock requires model steps of at most one "
                f"day; the longest lasts {timedelta(seconds=longest)}"
            )
        self.calendar = schedule.calendar
        self.end_seconds = self.seconds_of(schedule.end, label="the schedule end")
        order = np.argsort(np.asarray(clock.ids, dtype=np.int64), kind="stable")
        self.ids = np.asarray(clock.ids, dtype=np.int64)[order]
        seconds = np.array(
            [timedelta_microseconds(item) // _SECOND for item in clock.utc_offsets],
            dtype=np.int64,
        )[order]
        self.seconds = seconds
        self.classes = tuple(int(item) for item in np.unique(seconds))
        self.offset_min = self.classes[0]
        self.offset_max = self.classes[-1]
        spread = self.offset_max - self.offset_min + longest
        self.ring = max(2, 1 + -(-spread // DAY_SECONDS))
        self.nan = clock.incomplete == "nan"
        # Each offset's first and last whole local dates of the run: the date
        # of the first (last) main step, or the next (previous) one when a
        # step of the same length before (after) it would fall in it too.
        first = schedule._step_at_trusted(self.num_spinup_steps)
        last = schedule._step_at_trusted(
            self.num_spinup_steps + self.num_main_steps - 1
        )
        self._start(
            *(
                self.seconds_of(t, label="the first step")
                for t in (first.start, first.end)
            )
        )
        s1, e1 = (
            self.seconds_of(t, label="the last step") for t in (last.start, last.end)
        )
        self.last_dates = {c: self.date(s1, e1, c) for c in self.classes}
        self.last_whole = {
            c: d - (self.date(e1, 2 * e1 - s1, c) == d)
            for c, d in self.last_dates.items()
        }

    def _start(self, start: int, end: int) -> None:
        """Begin the run with the step ``[start, end)``."""

        self.start_seconds = start
        self.first_dates = {c: self.date(start, end, c) for c in self.classes}
        self.first_whole = {
            c: d + (self.date(2 * start - end, start, c) == d)
            for c, d in self.first_dates.items()
        }

    def starting(self, start: int, end: int) -> PointClockTimeline:
        """The same clock for a run whose first step is ``[start, end)``."""

        timeline = copy.copy(self)
        timeline._start(start, end)
        return timeline

    # Points.

    def lookup(self, ids: np.ndarray, *, label: str) -> np.ndarray:
        """Positions in the table of ``ids``; every ID must be present."""

        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        positions = np.minimum(np.searchsorted(self.ids, ids), len(self.ids) - 1)
        missing = self.ids[positions] != ids
        if missing.any():
            raise ValueError(
                f"point clock has no utc_offset for {label} ID "
                f"{int(ids[missing][0])} (coordinate {self.clock.coordinate!r})"
            )
        return positions

    def offset_seconds(self, ids: np.ndarray, *, label: str) -> np.ndarray:
        """The offsets of ``ids`` in whole seconds (int32)."""

        return self.seconds[self.lookup(ids, label=label)].astype(np.int32)

    # Steps and dates.

    def seconds_of(self, value: Any, *, label: str) -> int:
        """Whole seconds of an instant after the epoch."""

        return _whole_seconds(value - self.epoch, label)

    @staticmethod
    def date(start: int, end: int, seconds: int) -> int:
        """The local date at offset ``seconds`` of the step ``[start, end)``:
        the one containing its local midpoint."""

        return (start + end + 2 * seconds) // TWO_DAYS

    def main_index(self, schedule_index: int) -> int | None:
        index = schedule_index - self.num_spinup_steps
        return index if index >= 0 else None

    def controls(
        self, start: int, end: int, previous: int | None
    ) -> tuple[int, int, int]:
        """The ring base, doubled midpoint and previous sampled doubled
        midpoint of the step ``[start, end)``, after its midpoint's UTC
        midnight (see the module docstring)."""

        utc, midpoint = divmod(start + end, TWO_DAYS)
        before = NO_PREVIOUS if previous is None else previous - utc * TWO_DAYS
        return (utc - 2) % self.ring, midpoint, max(NO_PREVIOUS, before)

    def first_date(self) -> int:
        """The first date the run publishes."""

        if self.nan:
            return min(self.first_dates.values())
        return max(self.first_whole.values())

    def last_date(self) -> int:
        if self.nan:
            return max(self.last_dates.values())
        return min(self.last_whole.values())

    def completion(self, date: int) -> int:
        """The step end from which no point's later step reaches ``date``:
        every later midpoint lies after it."""

        return (date + 1) * DAY_SECONDS - self.offset_min

    def label(self, date: int) -> Any:
        return self.epoch + timedelta(days=date)


class PointClockState:
    """Host state of a point clock across the steps of one run.

    It records the first main step of the run, each offset's sampled seconds
    of the dates still to publish, the doubled midpoint of the last sampled
    step and the next date to publish.  ``begin`` only records the step;
    ``close`` changes state, so an unentered step needs no rollback.
    """

    __slots__ = (
        "timeline",
        "start",
        "last_end",
        "previous",
        "weights",
        "next_date",
        "current",
    )

    def __init__(self, timeline: PointClockTimeline) -> None:
        self.timeline = timeline
        self.start: int | None = None
        self.last_end: int | None = None
        self.previous: int | None = None
        # (date, offset seconds) -> sampled seconds.
        self.weights: dict[tuple[int, int], int] = {}
        self.next_date: int | None = None
        self.current: tuple[int, int, bool, bool] | None = None

    def snapshot_state(self) -> tuple[Any, ...]:
        return (
            self.start,
            self.last_end,
            self.previous,
            tuple(self.weights.items()),
            self.next_date,
        )

    def restore_snapshot_state(self, state: tuple[Any, ...]) -> None:
        (
            self.start,
            self.last_end,
            self.previous,
            weights,
            self.next_date,
        ) = state
        self.weights = dict(weights)
        self.current = None

    def begin(
        self, start: int, end: int, *, sampling: bool, final: bool
    ) -> tuple[int, int, int]:
        """Record the main step ``[start, end)``; return its kernel controls."""

        if self.last_end is not None and start < self.last_end:
            raise ValueError(
                "a statistics point_clock requires increasing model time; a "
                f"step starting {start} s after the epoch follows one ending at "
                f"{self.last_end} s"
            )
        if not 0 < end - start <= DAY_SECONDS:
            raise ValueError("a statistics point_clock step must last up to a day")
        self.current = (start, end, sampling, final)
        return self.timeline.controls(start, end, self.previous)

    def close(self) -> tuple[PublishedDate, ...]:
        """Finish the recorded step; return the dates it completes."""

        current, self.current = self.current, None
        if current is None:
            return ()
        start, end, sampling, final = current
        timeline = self.timeline
        if self.start is None:
            self.start = start
            self.next_date = timeline.first_date()
        self.last_end = end
        if sampling:
            for seconds in timeline.classes:
                key = (timeline.date(start, end, seconds), seconds)
                self.weights[key] = self.weights.get(key, 0) + end - start
            self.previous = start + end
        last = timeline.last_date()
        published: list[PublishedDate] = []
        while self.next_date <= last and (
            timeline.completion(self.next_date) <= end or final
        ):
            date = self.next_date
            self.next_date += 1
            weights: dict[int, float] = {}
            missing: set[int] = set()
            incomplete: set[int] = set()
            for seconds in timeline.classes:
                weight = self.weights.pop((date, seconds), 0)
                weights[seconds] = float(weight)
                if not (
                    timeline.first_whole[seconds]
                    <= date
                    <= timeline.last_whole[seconds]
                ):
                    incomplete.add(seconds)
                    missing.add(seconds)
                elif not weight:
                    missing.add(seconds)
            # Dates without any sample are returned too: windows still close.
            published.append(
                PublishedDate(
                    date=date,
                    slot=date % timeline.ring,
                    label=timeline.label(date),
                    weights=weights,
                    missing=frozenset(missing),
                    incomplete=frozenset(incomplete),
                )
            )
        # Dates before the first published one are never read.
        for key in [key for key in self.weights if key[0] < self.next_date]:
            del self.weights[key]
        return tuple(published)
