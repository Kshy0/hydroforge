# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Backend-neutral compiled loops over recorded operator programs.

A loop owns its device control scalars and recorded bodies.  ``bind`` asks
the model's executor for the runner that launches the loop on the model
backend; the loop itself never branches on the backend.  The torch
iterations here are the tensor implementation of the control rules in
:mod:`hydroforge.kernels.backends.loop_control`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch.utils._python_dispatch import _disable_current_modes

from hydroforge.core.time import timedelta_microseconds
from hydroforge.execution.context import SubstepFrame, close_runner
from hydroforge.execution.halo_schedule import LoopHalo
from hydroforge.execution.operators import PredicateLoopOperator
from hydroforge.kernels.backends.loop_control import (
    MAXIMUM_TICKS,
    TICK,
    TICKS_PER_SECOND,
    microsecond_ticks,
)

if TYPE_CHECKING:
    from hydroforge.execution.runtime import ModelExecution


def _interval_clock(step: Any) -> tuple[int, int]:
    """One interval on the committed runtime clock, rounded at its endpoints."""

    elapsed = step.clock.elapsed_microseconds
    outer = microsecond_ticks(elapsed)
    end = microsecond_ticks(elapsed + timedelta_microseconds(step.duration))
    if end > torch.iinfo(torch.int64).max or not 0 < end - outer <= MAXIMUM_TICKS:
        raise ValueError("substep clock interval exceeds its int64 tick range")
    return outer, end - outer


def distributed_capture_safe(*programs: Any) -> bool:
    """Return whether recorded loop programs may be device-captured multi-rank.

    Collectives must pass the host rank handshake before every launch, so a
    program containing any non-capturable operator other than a nested
    predicate loop (whose body is inspected instead) stays eager.
    """

    pending = [program for program in programs if program is not None]
    while pending:
        program = pending.pop()
        for operator in program.operators:
            if isinstance(operator, PredicateLoopOperator):
                body = operator.loop.body
                if body is None:
                    return False
                pending.append(body)
            elif not getattr(operator, "cuda_graph_capture_safe", True):
                return False
    return True


def conditional_capture_safe(*programs: Any) -> bool:
    """Return whether recorded loop programs may run in a device-side
    conditional graph: kernels issuing process-group communication cannot be
    instantiated there, so their loops stay host-driven (each launch may still
    replay a captured graph)."""

    from hydroforge.execution.operators import CompiledKernelCall

    pending = [program for program in programs if program is not None]
    while pending:
        program = pending.pop()
        for operator in program.operators:
            if isinstance(operator, PredicateLoopOperator):
                body = operator.loop.body
                if body is None:
                    return False
                pending.append(body)
            elif isinstance(operator, CompiledKernelCall) and getattr(
                getattr(operator.call, "implementation", None), "communicates", False
            ):
                return False
    return True


def predicate_has_halo(*programs: Any) -> bool:
    """Return whether any recorded predicate loop program exchanges halos.

    Every rank answers alike, also one without neighbours: it takes part in
    the loop's exit decisions although it records no exchange."""

    from hydroforge.execution.operators import CompiledKernelCall, DeferredKernelCall

    pending = [program for program in programs if program is not None]
    while pending:
        program = pending.pop()
        if getattr(program, "exchanges_halo", False):
            return True
        for operator in program.operators:
            if isinstance(operator, PredicateLoopOperator):
                if operator.loop.body is not None:
                    pending.append(operator.loop.body)
            # A nested body binds before its parent's batch compiles its calls.
            elif (
                isinstance(operator, (CompiledKernelCall, DeferredKernelCall))
                and operator.call is not None
                and operator.call.implementation.spec.name == "halo_exchange"
            ):
                return True
    return False


def predicate_capture_safe(*programs: Any) -> bool:
    """Return whether a rank-local predicate loop may run as a device WHILE
    graph: cross-rank halo exchanges require rank-synchronous iteration counts
    and must not spin inside a rank-local conditional graph."""

    return conditional_capture_safe(*programs) and not predicate_has_halo(*programs)


class FixedLoop:
    """Fixed-width loop over one recorded body and an optional final tail."""

    def __init__(self, execution: ModelExecution) -> None:
        self.executor = execution.executor
        with _disable_current_modes(), torch.inference_mode(False):
            options = {"device": execution.device, "dtype": torch.int32}
            # ``(counter, continue, count)``: one copy from ``initial`` resets
            # a launch, and ``initial`` changes only with the count.
            self.controls = torch.zeros(3, **options)
            self.initial = torch.tensor((0, 1, 1), **options)
            self.weight = torch.zeros(1, device=execution.device, dtype=execution.dtype)
            self.counter = self.controls[0:1]
            self.continue_flag = self.controls[1:2]
            self.count = self.controls[2:3]
            self._initial_count = self.initial[2:3]
            # (outer start, substep start, substep width, quotient, remainder).
            self.clock = torch.zeros(5, device=execution.device, dtype=torch.int64)
            self.outer_ticks = self.clock[0:1]
            self.elapsed_ticks = self.clock[1:2]
            self.dt_ticks = self.clock[2:3]
            self.quotient = self.clock[3:4]
            self.remainder = self.clock[4:5]
            self.clock_index = torch.zeros_like(self.outer_ticks)
            self.clock_product = torch.zeros_like(self.outer_ticks)
        self.frame = SubstepFrame(
            index=self.counter,
            dt=self.weight,
            outer_ticks=self.outer_ticks,
            elapsed_ticks=self.elapsed_ticks,
            dt_ticks=self.dt_ticks,
        )
        self.body: Any = None
        self.final: Any = None
        self.halo_entry = LoopHalo()
        self.controlled = False
        self.weighted = False
        self.clocked = False
        self.timed = False
        self.runner: Any = None
        # Host copies of the count in ``initial`` and of the width in
        # ``weight``; a body that writes its width is refilled every launch.
        self._count = 1
        self._width: float | None = None
        self._keeps_width = True

    @property
    def programs(self) -> tuple[Any, ...]:
        return tuple(
            program for program in (self.body, self.final) if program is not None
        )

    def bind(
        self,
        body: Any,
        final: Any | None = None,
        *,
        halo_entry: LoopHalo | None = None,
    ) -> FixedLoop:
        """Attach the recorded body and build its backend runner.

        Recordings reject an empty operator IR before any loop binds it.
        ``halo_entry``: what the loop exchanges before and after every run
        (:class:`~hydroforge.execution.halo_schedule.LoopHalo`).
        """

        self.halo_entry = halo_entry or LoopHalo()
        self.body = body
        self.final = final
        programs = self.programs
        self.clocked = any(
            program.references_tensor(tensor)
            for program in programs
            for tensor in (self.elapsed_ticks, self.dt_ticks)
        )
        self.timed = self.clocked or any(
            program.references_tensor(self.outer_ticks) for program in programs
        )
        self.controlled = self.clocked or any(
            program.references_tensor(self.counter) for program in programs
        )
        self.weighted = any(
            program.references_tensor(self.weight) for program in programs
        )
        self._keeps_width = not any(
            tensor is self.weight
            for program in programs
            for tensor in program.mutated_tensors
        )
        self.runner = self.executor.fixed(self)
        return self

    def prepare(
        self, count: int, width: float, *, controls: bool, weight: bool
    ) -> None:
        """Write the controls of one launch; values already held stay."""

        if controls:
            if count != self._count:
                self._initial_count.fill_(count)
                self._count = count
            self.controls.copy_(self.initial)
        if weight and width != self._width:
            self.weight.fill_(width)
            if self._keeps_width:
                self._width = width

    def reset(self) -> None:
        self.controls.copy_(self.initial)

    def locate(self) -> None:
        """Torch equivalent of loop_control.FIXED_CLOCK, without new tensors."""

        self.clock_index.copy_(self.counter)
        self.clock_product.copy_(self.clock_index).mul_(self.remainder).div_(
            self.count, rounding_mode="floor"
        )
        self.elapsed_ticks.copy_(self.clock_index).mul_(self.quotient).add_(
            self.clock_product
        )
        self.clock_index.add_(1)
        self.clock_product.copy_(self.clock_index).mul_(self.remainder).div_(
            self.count, rounding_mode="floor"
        )
        self.dt_ticks.copy_(self.clock_index).mul_(self.quotient).add_(
            self.clock_product
        ).sub_(self.elapsed_ticks)

    def execute(self, count: int, duration: float, step: Any) -> int:
        if self.timed:
            outer, ticks = _interval_clock(step)
            quotient, remainder = divmod(ticks, count)
            initial = torch.tensor(
                (outer, 0, 0, quotient, remainder),
                dtype=torch.int64,
                pin_memory=self.clock.device.type == "cuda",
            )
            self.clock.copy_(initial, non_blocking=True)
        return self.runner.run(count, duration, step)

    def close(self) -> None:
        runner, self.runner = self.runner, None
        programs = self.programs
        self.body = self.final = None
        close_runner(self.executor, runner, programs, scope="fixed substep loop")


class PredicateLoop:
    """Nested loop controlled by a body-authored device predicate."""

    def __init__(self, execution: ModelExecution, *, maximum_steps: int) -> None:
        self.executor = execution.executor
        self._runtime = getattr(execution, "runtime", None)
        self.maximum_steps = maximum_steps
        with _disable_current_modes(), torch.inference_mode(False):
            options = {"device": execution.device, "dtype": torch.int32}
            # One slab lets every launch reset (predicate, counter, continue)
            # with a single device copy.
            self.controls = torch.zeros(3, **options)
            self.initial = torch.tensor((0, 0, 1), **options)
            self.maximum_count = torch.full((1,), maximum_steps, **options)
            self.zero_count = torch.zeros(1, **options)
            self.one_count = torch.ones(1, **options)
            self.has_more = torch.zeros(1, device=execution.device, dtype=torch.bool)
            self.under_limit = torch.zeros_like(self.has_more)
            self.predicate = self.controls[0:1]
            self.counter = self.controls[1:2]
            self.continue_flag = self.controls[2:3]
        self.body: Any = None
        self.runner: Any = None
        self.sync_channel: Any = None
        self.ensemble_coupled = False

    @property
    def programs(self) -> tuple[Any, ...]:
        return () if self.body is None else (self.body,)

    @property
    def control_state(self) -> tuple[torch.Tensor, ...]:
        """Control tensors one torch iteration writes."""
        return (
            self.predicate,
            self.counter,
            self.continue_flag,
            self.has_more,
            self.under_limit,
        )

    def bind(self, body: Any, *, ensemble_coupled: bool = False) -> PredicateLoop:
        """Attach the recorded loop body and build its backend runner.

        Each spatial group runs its own count, unless
        ``ensemble_coupled``: the body reduces across ensemble ranks, so
        the groups must reach one exit decision or every rank raises.
        """

        self.body = body
        self.ensemble_coupled = ensemble_coupled
        plan = getattr(self._runtime, "plan", None)
        self.sync_channel = (
            self._runtime.channel
            if (getattr(plan, "spatial_world_size", 1) > 1 and predicate_has_halo(body))
            or (ensemble_coupled and getattr(plan, "world_size", 1) > 1)
            else None
        )
        self.runner = self.executor.predicate(self)
        return self

    def reset(self) -> None:
        self.controls.copy_(self.initial)

    def iterate(self) -> None:
        self.predicate.zero_()
        self.body.launch()
        self.counter.add_(self.one_count)
        torch.ne(self.predicate, self.zero_count, out=self.has_more)
        torch.lt(self.counter, self.maximum_count, out=self.under_limit)
        torch.logical_and(self.has_more, self.under_limit, out=self.has_more)
        self.continue_flag.copy_(self.has_more)

    def execute(self) -> None:
        self.runner.run()

    def close(self) -> None:
        runner, self.runner = self.runner, None
        programs = self.programs
        self.body = None
        close_runner(self.executor, runner, programs, scope="predicate loop")


class AdaptiveLoop:
    """Adaptive loop over one recorded width proposal and physics body."""

    def __init__(
        self,
        execution: ModelExecution,
        *,
        candidate_dt: torch.Tensor,
        dt: torch.Tensor,
        maximum_dt: float,
        maximum_steps: int,
    ) -> None:
        self.executor = execution.executor
        self.maximum = maximum_dt
        self.maximum_steps = maximum_steps
        # The first loop build may happen under ``torch.inference_mode``.
        # Runtime-owned controls must remain ordinary tensors because they are
        # also mutated by capture setup and cleanup outside inference mode.
        # Like the other loops, construction is compiler work that no active
        # operator recorder may intercept.
        with _disable_current_modes():
            self._allocate(candidate_dt, dt, maximum_dt, maximum_steps)
            self.status_sources = (self.error_flag, self.continue_flag, dt.view(1))
        self.completion_sources = (self.error_flag, self.counter, self.weight_stalled)
        self.frame = SubstepFrame(
            index=self.counter,
            dt=dt,
            outer_ticks=self.outer_ticks,
            elapsed_ticks=self.elapsed,
            dt_ticks=self.step,
        )
        self.proposal: Any = None
        self.body: Any = None
        self.halo_entry = LoopHalo()
        self.runner: Any = None

    def _allocate(
        self,
        candidate_dt: torch.Tensor,
        dt: torch.Tensor,
        maximum_dt: float,
        maximum_steps: int,
    ) -> None:
        self.candidate = candidate_dt.view(1)
        self.time_step = dt.view(1)
        with torch.inference_mode(False):
            options = dict(device=candidate_dt.device, dtype=candidate_dt.dtype)
            counts = dict(device=candidate_dt.device, dtype=torch.int32)
            # The clock counts int64 ticks (loop_control.TICK), not seconds.
            ticks = dict(device=candidate_dt.device, dtype=torch.int64)
            self.outer_ticks = torch.zeros(1, **ticks)
            self.duration = torch.zeros(1, **ticks)
            self.elapsed = torch.zeros(1, **ticks)
            self.step = torch.zeros(1, **ticks)
            self.counter = torch.zeros(1, **counts)
            self.continue_flag = torch.zeros_like(self.counter)
            self.error_flag = torch.zeros_like(self.counter)
            self.weight_stalled = torch.zeros_like(self.counter)
            # Stable scalar scratch belongs to the loop, not to an iteration.
            # CUDA captures these addresses and eager execution performs no
            # per-substep tensor allocation.
            self.remaining = torch.zeros(1, **ticks)
            self.whole = torch.zeros(1, **ticks)
            self.zero_ticks = torch.zeros(1, **ticks)
            self.width = torch.zeros(1, **options)
            self.scaled = torch.zeros(1, **options)
            self.predicate_a = torch.zeros(
                1, device=candidate_dt.device, dtype=torch.bool
            )
            self.predicate_b = torch.zeros_like(self.predicate_a)
            self.predicate_c = torch.zeros_like(self.predicate_a)
            self.maximum_value = torch.full((1,), maximum_dt, **options)
            self.zero_value = torch.zeros(1, **options)
            self.maximum_count = torch.full((1,), maximum_steps, **counts)
            self.one_count = torch.ones_like(self.maximum_count)
            # Host-read loop status: ``(error, continue, dt)`` per host-driven
            # substep and ``(error, counter, weight_stalled)`` per device loop,
            # each fetched with one small transfer into reused (pinned on CUDA)
            # storage.
            self.status = torch.zeros(3, **options)
            self.completion = torch.zeros(3, **counts)
            pinned = candidate_dt.device.type == "cuda"
            self.status_host = torch.zeros(3, dtype=dt.dtype, pin_memory=pinned)
            self.completion_host = torch.zeros(3, dtype=torch.int32, pin_memory=pinned)

    @property
    def programs(self) -> tuple[Any, ...]:
        return tuple(
            program for program in (self.proposal, self.body) if program is not None
        )

    @property
    def control_state(self) -> tuple[torch.Tensor, ...]:
        """Control tensors of one torch iteration; capture rollback restores them."""
        return (
            self.candidate,
            self.time_step,
            self.outer_ticks,
            self.duration,
            self.elapsed,
            self.step,
            self.counter,
            self.continue_flag,
            self.error_flag,
            self.weight_stalled,
            self.remaining,
            self.whole,
            self.zero_ticks,
            self.width,
            self.scaled,
            self.predicate_a,
            self.predicate_b,
            self.predicate_c,
            self.maximum_value,
            self.zero_value,
            self.maximum_count,
            self.one_count,
        )

    def bind(
        self,
        proposal: Any,
        body: Any,
        *,
        halo_entry: LoopHalo | None = None,
    ) -> AdaptiveLoop:
        """Attach the recorded proposal and physics body; build the runner
        (``halo_entry`` as for :meth:`FixedLoop.bind`)."""

        self.halo_entry = halo_entry or LoopHalo()
        self.proposal = proposal
        self.body = body
        self.runner = self.executor.adaptive(self)
        return self

    def reset(self) -> None:
        self.elapsed.zero_()
        self.counter.zero_()
        self.continue_flag.fill_(1)
        self.error_flag.zero_()
        self.weight_stalled.zero_()

    def iterate(self) -> None:
        self.candidate.copy_(self.maximum_value)
        self.proposal.launch()
        # loop_control.adaptive_accept: the remainder in ticks and seconds.
        torch.sub(self.duration, self.elapsed, out=self.remaining)
        self.width.copy_(self.remaining).mul_(TICK)
        # A NaN or non-positive proposal is invalid; it and a proposal
        # reaching the remainder close the interval.
        torch.ne(self.candidate, self.candidate, out=self.predicate_a)
        torch.le(self.candidate, self.zero_value, out=self.predicate_b)
        torch.logical_or(self.predicate_a, self.predicate_b, out=self.predicate_a)
        torch.ge(self.candidate, self.width, out=self.predicate_b)
        torch.logical_or(self.predicate_a, self.predicate_b, out=self.predicate_b)
        # The whole ticks of a proposal below the remainder (finite there;
        # the conversion truncates).
        torch.where(self.predicate_b, self.zero_value, self.candidate, out=self.scaled)
        self.whole.copy_(self.scaled.mul_(TICKS_PER_SECOND))
        torch.minimum(self.whole, self.remaining, out=self.whole)
        torch.where(self.predicate_b, self.remaining, self.whole, out=self.step)
        # Under one tick is invalid too. The remainder replaces an invalid
        # width, so the already-captured physics tail does not receive
        # zero/NaN before the host reports the strict error.
        torch.le(self.step, self.zero_ticks, out=self.predicate_c)
        torch.logical_or(self.predicate_a, self.predicate_c, out=self.predicate_a)
        torch.where(self.predicate_a, self.remaining, self.step, out=self.step)
        self.time_step.copy_(self.step).mul_(TICK)
        self.body.launch()
        # loop_control.adaptive_end: exact ticks reach the duration.
        self.elapsed.add_(self.step)
        self.counter.add_(self.one_count)
        torch.ge(self.counter, self.maximum_count, out=self.predicate_b)
        torch.lt(self.elapsed, self.duration, out=self.predicate_c)
        torch.logical_and(self.predicate_b, self.predicate_c, out=self.predicate_b)
        torch.logical_or(self.predicate_a, self.predicate_b, out=self.predicate_a)
        self.error_flag.copy_(self.predicate_a)
        torch.logical_not(self.predicate_a, out=self.predicate_b)
        torch.logical_and(self.predicate_b, self.predicate_c, out=self.predicate_c)
        self.continue_flag.copy_(self.predicate_c)

    def check_completion(self, failed: int) -> None:
        if failed:
            raise ValueError(
                "adaptive substep proposal must be finite and positive and "
                "the interval must complete within "
                f"maximum_steps={self.maximum_steps}"
            )

    @staticmethod
    def fetch(
        sources: tuple[torch.Tensor, ...],
        device: torch.Tensor,
        host: torch.Tensor,
    ) -> list[Any]:
        """Pack loop scalars on device and read them with one transfer."""
        if sources:
            torch.cat(sources, out=device)
        host.copy_(device)
        return host.tolist()

    def execute(self, duration: float, step: Any) -> int:
        outer, ticks = _interval_clock(step)
        self.outer_ticks.fill_(outer)
        self.duration.fill_(ticks)
        return self.runner.run(duration, step)

    def close(self) -> None:
        runner, self.runner = self.runner, None
        programs = self.programs
        self.proposal = self.body = None
        close_runner(self.executor, runner, programs, scope="adaptive substep loop")
