# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Single owner of one model's runtime state and external resources."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import numpy as np
import torch

from hydroforge.core.errors import (
    ResourceCleanupError,
    cleanup_on_exit,
    distributed_failure_error,
    failure_description,
)
from hydroforge.core.events import emit
from hydroforge.core.identity import canonical
from hydroforge.core.time import (
    DateLike,
    normalize_calendar_dates,
    timedelta_microseconds,
)
from hydroforge.declare.initial import evaluate_after_init, materialize_declared
from hydroforge.declare.module import AbstractModule, construct_module
from hydroforge.declare.spec import ModuleBinding
from hydroforge.execution.channel import (
    LocalChannel,
    PeerFailureError,
    ProcessGroupChannel,
)
from hydroforge.execution.checkpoint import CheckpointRuntime
from hydroforge.execution.context import managed_step_active, model_call
from hydroforge.execution.inputs import InputBinding, prepare_payloads, shard_inputs
from hydroforge.execution.namespace import bind_field_owners, bind_namespace
from hydroforge.execution.progress import ProgressRuntime, ProgressState
from hydroforge.execution.runtime import ModelExecution
from hydroforge.execution.signatures import compiled_signature, declaration_signature
from hydroforge.execution.status import DeviceStatus
from hydroforge.execution.step import compile_step_policies
from hydroforge.execution.structure import (
    StructuralUpdateContext,
    StructuralUpdateResult,
)
from hydroforge.io.construction_input import check_options_fingerprint
from hydroforge.io.manifest import write_model_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from hydroforge.compiler.plan import ModelPlan
    from hydroforge.contracts.schedule import SimulationSchedule
    from hydroforge.declare.tensors import ModulePayload
    from hydroforge.execution.parameters import ParameterPlanRuntime
    from hydroforge.execution.partition import PartitionRuntime
    from hydroforge.statistics.runtime import StatisticsRuntime

_EMPTY_STRUCTURE_HOOK = AbstractModule.update_structure


# Process-unique identities of clock timelines (materializations and resets).
_TIMELINES = itertools.count(1)


class RuntimeClock:
    """Next execution index and physical date of one runtime.

    ``time`` is the unscheduled clock; a schedule derives the date from
    ``schedule_index`` instead. ``frontier`` is the furthest elapsed time a
    step has reached on this timeline (steps before it are replays, see
    :mod:`hydroforge.execution.step`); ``timeline`` counts clock resets, so a
    captured clock is assigned only on the timeline it came from.
    """

    __slots__ = (
        "schedule",
        "schedule_index",
        "time",
        "elapsed_microseconds",
        "frontier",
        "timeline",
    )

    def __init__(
        self, schedule: SimulationSchedule | None, initial_time: DateLike | None
    ) -> None:
        self.schedule = schedule
        self.schedule_index = 0
        self.time = initial_time if schedule is None else None
        self.elapsed_microseconds = 0
        self.frontier = 0
        self.timeline = next(_TIMELINES)

    @property
    def current_time(self) -> DateLike | None:
        """Physical date of the next step, or the end of a completed schedule."""

        schedule = self.schedule
        if schedule is None:
            return self.time
        if self.schedule_index == len(schedule):
            return schedule.end
        return schedule._step_at_trusted(self.schedule_index).start

    @property
    def next_step_seconds(self) -> float | None:
        """Width of the next scheduled step; unknown without a schedule."""

        schedule = self.schedule
        if schedule is None or self.schedule_index == len(schedule):
            return None
        step = schedule._step_at_trusted(self.schedule_index)
        return timedelta_microseconds(step.end - step.start) / 1_000_000


class ModelRuntime:
    """Single owner of one model's runtime state and external resources.

    Created empty with the model: it holds the plan and the rank channel
    (whose agreement sequence spans every materialization), and performs no
    I/O or allocation until ``materialize()``. One release routine serves both a failed
    materialization and ``close()``.

    Only operations that advance or rewrite the run (managed steps,
    between-step APIs, checkpoint saves and structure updates) materialize a
    declared runtime; a closed runtime is rebuilt only by an explicit
    ``materialize()``.
    """

    state: Literal["declared", "materializing", "materialized", "closed"]
    input: InputBinding | None
    partition: PartitionRuntime | None
    modules: dict[str, AbstractModule]
    structure_hooks: tuple[Callable[[StructuralUpdateContext], None], ...]
    module_links: Mapping[str, AbstractModule | None] | None
    namespace: Mapping[str, Any]
    field_owners: Mapping[str, Any]
    execution: ModelExecution | None
    statistics: StatisticsRuntime | None
    checkpoint: CheckpointRuntime | None
    parameters: ParameterPlanRuntime | None
    progress: ProgressRuntime | None

    def __init__(self, owner: Any, plan: ModelPlan) -> None:
        self.owner = owner
        self.plan = plan
        self.event_sink = owner.event_sink
        self.channel = (
            LocalChannel()
            if plan.world_size == 1
            else ProcessGroupChannel(plan.world_size, plan.device, plan.parallel)
        )
        self.state = "declared"
        self._discard()

    @staticmethod
    def of(model: Any) -> ModelRuntime:
        """Return the runtime owned by ``model``."""

        return model.__pydantic_private__["_runtime"]

    def _discard(self) -> None:
        """Drop every object derived from one materialization."""

        for name in self.plan.spec.kernel_fields:
            self.owner.__dict__.pop(name, None)
        self.clock = RuntimeClock(self.plan.schedule, self.plan.initial_time)
        self.input = None
        self.partition = None
        self.modules = {}
        self.structure_hooks = ()
        self.module_links = None
        self.namespace = MappingProxyType({})
        self.field_owners = MappingProxyType({})
        self.execution = None
        self.statistics = None
        self.checkpoint = None
        self.parameters = None
        self.halo = None
        # This rank's rows of every slab domain, and of the only one.
        self.slabs: dict[str, Any] = {}
        self.slab = None
        # This rank's share of each located entity dimension (cut_located).
        self.located: dict[str, Any] = {}
        self.remaps: dict[Any, Any] = {}
        self.topology = None
        self._halo_layouts: dict[int, tuple[Any, Any]] = {}
        self.fixed_parameters: Mapping[str, frozenset[str]] = MappingProxyType({})
        # What each computed_cache feeds (execution.derivation), on demand.
        self.derivations: Any = None
        self.missing_inputs: frozenset[str] = frozenset()
        self.progress = None
        self.model_state_entered = False

    def halo_layout(self, tensor: torch.Tensor):
        """Where an exchanged field's decomposed axis is: a field declared
        ``halo=True`` whose shape names the slab axis (cells or faces), or
        whose leading axis holds the partition key's owned and ghost rows;
        or a kernel workspace declared ``halo=True`` (:meth:`halo_workspace`)."""

        from hydroforge.parallel.halo import KEY, FieldLayout

        found = self._halo_layouts.get(id(tensor))
        if found is not None and found[0] is tensor:
            return found[1]
        entry = next(
            (
                entry
                for entry in self.plan.fields.entries.values()
                if (module := self.modules.get(entry.module)) is not None
                and module.__dict__.get(entry.name) is tensor
            ),
            None,
        )
        if entry is None or not entry.tensor.halo:
            what = (
                "a tensor that is neither a module field nor a halo workspace"
                if entry is None
                else entry.qualified
            )
            raise ValueError(
                f"{what} is exchanged across ranks (a kernel's halo or "
                "contributes); declare the field halo=True (a kernel "
                "workspace: KernelWorkspace(halo=True))"
            )
        info = self.plan.fields.slab.get(entry.qualified)
        halo = self.halo
        module = self.modules[entry.module]
        batched = int(module.is_batched(entry.name))
        if info is not None and info.kind != "interior":
            axis = len(entry.tensor.shape) - 1 - info.position
            layout = FieldLayout(self._slab_halo_kind(info.kind, info.domain), axis)
        elif (
            halo is not None
            and KEY in halo.plan.kinds
            and tensor.dim() > batched
            and tensor.shape[batched] == halo.plan.extent(KEY)
        ):
            layout = FieldLayout(KEY, tensor.dim() - 1 - batched)
        else:
            raise ValueError(
                f"{entry.qualified} is declared halo=True but neither names the "
                "slab axis nor holds the partition key's rows"
            )
        self._halo_layouts[id(tensor)] = (tensor, layout)
        return layout

    def halo_workspace(
        self,
        key: str,
        dims: tuple[str | int, ...],
        shape: tuple[int, ...],
        itemsize: int,
    ) -> tuple[tuple[int, ...], Any]:
        """The stored shape of a kernel workspace declared ``halo=True`` and
        its decomposed axis's layout (``None`` while ranks exchange nothing).

        Exchanged like a field declared ``halo=True``: the partition key's
        dimension leads its shape (after ``ensemble_size``, one member while
        ranks exchange) and holds the rank's ghost rows after the owned ones,
        or it names the slab axis (whose dimensions are the stored rows).
        Its rows must fit the message slots the halo sized at startup for
        the rows of the fields declared ``halo=True``.
        """

        from hydroforge.compiler.partition import bare
        from hydroforge.compiler.slab import domain_tokens
        from hydroforge.parallel.halo import CELL, FACE, KEY, FieldLayout

        halo, plan = self.halo, self.plan
        if halo is None:
            return shape, None
        names = [bare(dim) if isinstance(dim, str) else dim for dim in dims]
        layout = None
        tokens = domain_tokens(plan.spec.slabs, plan.spec.grid_axes)
        hits = [
            (position, *tokens[name])
            for position, name in enumerate(names)
            if isinstance(name, str) and name in tokens
        ]
        if len(hits) == 1 and hits[0][2] in (CELL, FACE):
            layout = FieldLayout(
                self._slab_halo_kind(hits[0][2], hits[0][1]),
                len(shape) - 1 - hits[0][0],
            )
        elif not hits and KEY in halo.plan.kinds:
            # Ensemble members may lead (one member whenever ranks exchange).
            position = 0
            while position < len(names) - 1 and names[position] == "ensemble_size":
                position += 1
            if names[position] == self._partition_dimension():
                ghosts = self.partition.ghost_indices(plan.spec.partition_key).size
                rows = shape[position] + ghosts
                if rows != halo.plan.extent(KEY):
                    raise ValueError(
                        f"halo workspace {key!r} holds {rows} rows of "
                        f"{names[position]!r}; the partition key's rank holds "
                        f"{halo.plan.extent(KEY)} with its ghost rows"
                    )
                shape = (*shape[:position], rows, *shape[position + 1 :])
                layout = FieldLayout(KEY, len(shape) - 1 - position)
        if layout is None:
            raise ValueError(
                f"workspace {key!r} is declared halo=True but its shape "
                f"{tuple(dims)!r} neither names the slab axis nor leads with "
                "the partition key's dimension (after ensemble_size)"
            )
        position = len(shape) - 1 - layout.axis
        row = itemsize * int(np.prod(shape, dtype=np.int64)) // max(shape[position], 1)
        if row > halo.row_bytes.get(layout.kind, 0):
            raise ValueError(
                f"halo workspace {key!r} has {row}-byte rows; the halo sized its "
                f"message slots at startup for rows of at most "
                f"{halo.row_bytes.get(layout.kind, 0)} bytes, the widest "
                "field declared halo=True"
            )
        return shape, layout

    def _partition_dimension(self) -> str | None:
        """The dimension of the partition key's coordinate field."""

        from hydroforge.compiler.partition import bare

        key = self.plan.spec.partition_key
        found = {
            bare(entry.tensor.shape[0])
            for entry in self.plan.fields.entries.values()
            if entry.active
            and entry.name == key
            and entry.tensor.shape
            and isinstance(entry.tensor.shape[0], str)
        }
        return found.pop() if len(found) == 1 else None

    def attach_halo_layout(self, tensor: torch.Tensor, layout: Any) -> None:
        """Exchange ``tensor`` (a halo workspace) with ``layout``."""

        self._halo_layouts[id(tensor)] = (tensor, layout)

    def detach_halo_layout(self, tensor: torch.Tensor) -> None:
        found = self._halo_layouts.get(id(tensor))
        if found is not None and found[0] is tensor:
            del self._halo_layouts[id(tensor)]

    def spatial_group(self) -> Any:
        """The process group of this rank's spatial partitions: the mesh's
        spatial group, or WORLD when the spatial ranks are every rank.
        Halo and topology ranks are ranks of this group."""

        import torch.distributed as dist

        parallel = self.plan.parallel
        group = None if parallel is None else parallel.group("spatial")
        return dist.group.WORLD if group is None else group

    def halo_depth(self, layout: Any) -> int:
        """Ghost rows on each side of a slab field's rows; 0 for partition
        key fields (their ghosts are whole rows, read or not)."""

        from hydroforge.parallel.halo import KEY, slab_kind_index

        if layout.kind == KEY or not self.slabs:
            return 0
        domains = tuple(self.plan.spec.slabs)
        return self.slabs[domains[slab_kind_index(layout.kind)]].halo

    def module_slab(self, name: str) -> Any:
        """The rows of module ``name``'s slab domain (the only one unless it
        binds one), or ``None``."""

        bound = self.plan.spec.modules[name].module_type.spatial_domain
        return self.slab if bound is None else self.slabs.get(bound)

    def _slab_halo_kind(self, kind: str, domain: str) -> str:
        """The halo kind of slab rows ``kind`` of ``domain``."""

        from hydroforge.parallel.halo import slab_kind

        return slab_kind(kind, tuple(self.plan.spec.slabs).index(domain))

    def _halo_rows(self) -> tuple[dict[str, Any], dict[str, int]]:
        """Every rank's rows of each halo kind (the partition's ghost rows,
        the slab's) and the widest row of the fields declared ``halo=True``
        of each kind on this rank. Kernel workspaces declared ``halo=True``
        are allocated later, on their first call; their rows must fit."""

        from hydroforge.parallel.halo import CELL, FACE, KEY, partition_layouts
        from hydroforge.parallel.slab import slab_layouts

        plan = self.plan
        layouts = {}
        row_bytes = {}
        rows = self.partition.halo_rows()
        if rows is not None:
            layouts[KEY] = partition_layouts(*rows)
            extent = layouts[KEY][plan.spatial_rank].extent
            # Rows of the fields declared halo=True, as materialized or
            # declared (computed ones not yet materialized, at the widest
            # element).
            widths = []
            for entry in plan.fields.entries.values():
                module = self.modules.get(entry.module)
                if not entry.tensor.halo or module is None:
                    continue
                value = module.__dict__.get(entry.name)
                if isinstance(value, torch.Tensor) and value.dim() >= 1:
                    if value.shape[0] == extent:
                        widths.append(value.numel() // extent * value.element_size())
                try:
                    shape = module._tensors._expected_shape(entry.name)
                except ValueError:
                    continue
                if shape and shape[int(module.is_batched(entry.name))] == extent:
                    widths.append(
                        8 * (int(np.prod(shape, dtype=np.int64)) // max(extent, 1))
                    )
            row_bytes[KEY] = max(widths or [8])
        for domain, slab in self.slabs.items():
            if slab.world == 1:
                continue
            positions = self.topology.positions()
            ranks = [
                type(slab).build(
                    rank,
                    slab.world,
                    slab.total,
                    slab.halo,
                    slab.periodic,
                    positions[rank],
                )
                for rank in range(slab.world)
            ]
            layouts[self._slab_halo_kind(CELL, domain)] = slab_layouts(ranks, CELL)
            layouts[self._slab_halo_kind(FACE, domain)] = slab_layouts(ranks, FACE)
            for qualified, info in plan.fields.slab.items():
                if info.domain != domain:
                    continue
                entry = plan.fields.entries[qualified]
                module = self.modules.get(entry.module)
                if module is None or info.kind == "interior" or not info.halo:
                    continue
                shape = module._tensors._expected_shape(entry.name)
                if shape is None:
                    continue
                pos = info.position + int(module.is_batched(entry.name))
                kind = self._slab_halo_kind(info.kind, domain)
                width = 8 * (int(np.prod(shape, dtype=np.int64)) // max(shape[pos], 1))
                row_bytes[kind] = max(row_bytes.get(kind, 8), width)
        return layouts, row_bytes

    def _build_halo(self, layouts: dict[str, Any], row_bytes: dict[str, int]) -> None:
        """Create the halo of ``layouts`` (collective over the spatial group),
        its message slots sized for the widest rows of the fields declared
        ``halo=True``."""

        from hydroforge.kernels.halo import attach
        from hydroforge.parallel.halo import HaloPlan, HaloRuntime

        if not layouts:
            return
        plan, slab = self.plan, self.slab
        self.halo = attach(
            HaloRuntime(
                HaloPlan(plan.spatial_rank, layouts),
                plan.device,
                plan.backend.name,
                self.spatial_group(),
                row_bytes,
            )
        )
        summary = self.halo.summary()
        emit(
            self,
            "info",
            "model.halo",
            "Ranks exchange ghost rows of the decomposed axis",
            rank=plan.rank,
            kinds=summary["kinds"],
            ghosts=summary["ghosts"],
            ghosts_total=summary["ghosts_total"],
            ghosts_across_nodes=summary["ghosts_across_nodes"],
            links=summary["links"],
            skipped=summary["skipped"],
            **({} if slab is None else {"slab_rows": (slab.start, slab.stop)}),
        )

    def _close_remaps(self) -> None:
        """Release the cached exchanges (``exchange_``) and their halos."""

        remaps, self.remaps = self.remaps, {}
        with cleanup_on_exit(
            "exchange release", tuple(item.close for item in remaps.values())
        ):
            pass

    def _release(self) -> list[BaseException]:
        """Attempt every release of one materialization; return the failures.

        Captured programs may reference author-owned buffers, so execution
        closes before the model releases the state it initialized.  The input
        proxy's read handles close last; a later read reopens them.
        """

        releases = [
            self._close_remaps,
            *(
                resource.close
                for resource in (self.statistics, self.execution, self.halo)
                if resource is not None
            ),
        ]
        if self.model_state_entered:
            releases.append(self.owner.release_model_state)
        releases.append(self.owner.input_proxy.close)
        failures: list[BaseException] = []
        for release in releases:
            try:
                release()
            except BaseException as error:
                failures.append(error)
        self._discard()
        return failures

    def unavailable(self, what: str) -> RuntimeError:
        """Explain why ``what`` needs a materialized runtime in this state."""

        if self.state == "materializing":
            return RuntimeError(
                f"{what} is unavailable while the model is materializing"
            )
        if self.state == "closed":
            reason = (
                "the model runtime was closed. Call model.materialize() to "
                "build a new runtime from the declared initial state."
            )
        else:
            reason = (
                "the model has not been materialized. Call model.materialize() "
                "(or enter `with model:`) to load inputs and construct modules; "
                "the first managed step also materializes it."
            )
        return RuntimeError(f"{what} is unavailable: {reason}")

    def require_materialized(self, what: str) -> None:
        """Reject a query of ``what`` unless the runtime is materialized."""

        if self.state != "materialized":
            raise self.unavailable(what)

    def ensure_materialized(self, what: str) -> None:
        """Materialize a declared runtime before ``what`` advances the run."""

        if self.state == "declared":
            self.materialize()
        elif self.state != "materialized":
            raise self.unavailable(what)

    def materialize(self) -> None:
        """Bind inputs and build every runtime service as one transaction.

        Multi-rank materialization is collective: every rank first proves
        the same declaration and inputs, then commits only after every rank
        built its services. A closed runtime is rebuilt from the declared
        initial state.
        """

        if self.state == "materialized":
            return
        if self.state == "materializing":
            raise self.unavailable(f"{type(self.owner).__name__}.materialize")
        self.state = "materializing"
        distributed = self.channel.distributed
        if distributed:
            try:
                self._preflight()
            except BaseException as error:
                failures = self._release()
                self.state = "declared"
                if failures:
                    raise ResourceCleanupError(
                        "model after preflight failure", (error, *failures)
                    ) from error
                raise
        error: BaseException | None = None
        # ``initialize_model_state`` may run collectives: until every rank
        # closed it, a failure is published where peers may wait for it.
        self._body_open = True
        try:
            from hydroforge.kernels.emulated import factories

            self.channel.open_body()
            with factories(self.plan.metal_emulation):
                self._build()
        except BaseException as caught:
            error = caught
            if self._body_open:
                error = self._close_body(error)
        if distributed:
            self._commit(error)
            return
        if error is not None:
            failures = self._release()
            self.state = "declared"
            if failures:
                raise ResourceCleanupError(
                    "model after initialization failure", (error, *failures)
                ) from error
            raise error
        self.state = "materialized"

    def _close_body(self, error: BaseException | None) -> BaseException | None:
        """End initialization on every rank at once (``Channel.close_body``):
        its collectives are over, or a failure reached every rank."""

        self._body_open = False
        return self.channel.close_body(error)

    def _preflight(self) -> None:
        """Prove every rank will materialize the same declaration and inputs."""

        # Resolve rank agreement without constructing an InputBinding.
        from hydroforge.execution.signatures import field_selection_signature

        failures = self.channel.gather(
            None,
            phase="runtime.materialization.field_selection",
            signature=field_selection_signature(self),
        )
        if any(failure is not None for failure in failures):
            raise distributed_failure_error("distributed field selection", failures)
        signature: tuple[Any, ...] | None = None
        local_error: BaseException | None = None
        try:
            self.input = InputBinding(
                self.plan, self.owner.input_proxy, self.event_sink
            )
            signature = declaration_signature(self)
        except BaseException as error:
            local_error = error
        failures = self.channel.gather(
            local_error, phase="runtime.materialization.preflight", signature=signature
        )
        if not any(failure is not None for failure in failures):
            return
        if local_error is not None:
            raise local_error
        raise distributed_failure_error(
            "distributed model runtime declaration validation", failures
        )

    def _build(self) -> None:
        # Declaration-only imports do not need partition compilation or Numba.
        from hydroforge.execution.derivation import record_before_discard
        from hydroforge.execution.parameters import (
            LocalParameterCompiler,
            ParameterPlanRuntime,
            fixed_derived_parameters,
        )
        from hydroforge.execution.partition import PartitionRuntime

        plan = self.plan
        owner = self.owner
        check_options_fingerprint(
            owner.input_proxy.attrs, plan.options, opened_modules=plan.modules
        )
        if self.input is None:
            self.input = InputBinding(plan, owner.input_proxy, self.event_sink)
        from hydroforge.parallel.topology import Topology, gather_topology

        # Placement prefers links within a node; every rank knows every node.
        self.topology = (
            gather_topology(self.spatial_group())
            if plan.spatial_world_size > 1
            else Topology.single(plan.spatial_world_size)
        )
        self.partition = PartitionRuntime(plan, self.input, self.topology)
        from hydroforge.execution.slab import build_slabs, cut_located

        self.slabs = build_slabs(plan, self.input, self.topology)
        self.slab = next(iter(self.slabs.values())) if len(self.slabs) == 1 else None
        # Every input-dependent check completes before any output side effect.
        # The model's hook sees complete located tables; the rank keeps its own.
        payloads = prepare_payloads(
            self, cut_located(self, owner.prepare_model_input(shard_inputs(self)))
        )
        changes = LocalParameterCompiler(self, payloads).compile(plan.parameters)
        directory = plan.output.directory
        if directory is not None:
            self._prepare_output_directory(directory)
        execution = ModelExecution(self)
        self.execution = execution
        self.progress = ProgressRuntime(self) if self.owner.progress else None
        if directory is not None and plan.rank == 0:
            write_model_manifest(
                directory,
                model=plan.model,
                experiment_name=plan.output.config.experiment,
                backend=execution.backend.name,
                device=str(plan.device),
                precision=plan.precisions.compute,
                storage_precision=plan.precisions.storage,
                mixed_precision=plan.precisions.mixed,
                metal_emulation=plan.metal_emulation,
                opened_modules=plan.modules,
                options=plan.options.resolved_dict(),
                options_specialization=plan.options.specialization_key(),
            )
        emit(
            self,
            "info",
            "model.initializing",
            "Initializing model",
            rank=plan.rank,
            modules=plan.modules,
        )
        balance = {}
        if plan.spatial_world_size > 1 and plan.spec.partition_key is not None:
            pieces = self.partition.pieces
            balance = {
                "split": pieces.split,
                "pieces": pieces.pieces,
                "imbalance": round(pieces.imbalance, 4),
                "cut": pieces.cut,
            }
        emit(
            self,
            "info",
            "model.partition",
            "Using partition root",
            key=plan.spec.partition_key,
            group=plan.spec.partition_group,
            **balance,
        )
        missing = {
            name: frozenset(
                field
                for field, spec in plan.spec.modules[name].tensor_fields.items()
                if not spec.computed
                and field in plan.fields.modules[name].active
                and field not in payloads[name]._input_values
            )
            for name in plan.module_order
        }
        self.missing_inputs = frozenset(
            f"{name}.{field}" for name, fields in missing.items() for field in fields
        )
        self._construct_modules(payloads, missing)
        halo = self._halo_rows()
        # Every rank built its modules and halo layout before collective
        # setup (the halo, initialization collectives) can wait for one that
        # failed: a failure published from here on reaches this agreement.
        self.channel.preflight(
            None, phase="runtime.modules", scope="distributed module construction"
        )
        self._build_halo(*halo)
        modules = tuple(self.modules[name] for name in plan.module_order)
        for module in modules:
            module._tensors.constructed = True
        materialize_declared(modules)
        self._check_field_values()
        # What derived parameters read is recorded before inputs are discarded.
        self.fixed_parameters = fixed_derived_parameters(self)
        record_before_discard(self)
        for name in plan.modules:
            self.modules[name]._tensors._apply_modes()
        self.model_state_entered = True
        # Registered kernels called by the hook bind like inside a step,
        # with step fields describing the initial clock.
        execution.step_fields.prepare_initial(
            self.clock.current_time, self.clock.next_step_seconds
        )
        execution.status = DeviceStatus.declared(self)
        with model_call(execution):
            owner.initialize_model_state()
        # Initialization kernels report like a step's, before the commit.
        failure = execution.status.check()
        if failure is not None:
            raise failure
        failure = self._close_body(None)
        if failure is not None:
            raise failure
        evaluate_after_init(modules)
        self.checkpoint = CheckpointRuntime(self)
        if plan.output.declaration is not None:
            from hydroforge.execution.outputs import bind_statistics

            self.statistics = bind_statistics(self)
        self.field_owners = bind_field_owners(plan.fields.binding, self.modules, owner)
        execution._refresh_model_tensor_index()
        self.parameters = ParameterPlanRuntime(self, changes)
        compile_step_policies(self)
        self._emit_memory_summary()
        emit(self, "info", "model.initialized", "Model initialized")

    def _emit_memory_summary(self) -> None:
        """Report resident tensor memory by module; shared storage counts once."""

        plan = self.plan
        if plan.rank != 0:
            return
        seen: set[tuple[torch.device, int]] = set()
        modules: dict[str, float] = {}
        total = 0
        for name in plan.modules:
            module = self.modules[name]
            size = 0
            for field in module.spec().tensor_fields.values():
                # Unmaterialized computed fields stay lazy.
                if field.computed and field.name not in module.__dict__:
                    continue
                value = getattr(module, field.name, None)
                if (
                    not isinstance(value, torch.Tensor)
                    or value.device.type != module.device.type
                ):
                    continue
                # Views share one storage; count each storage once in full.
                storage = value.untyped_storage()
                identity = (value.device, storage._cdata)
                if identity not in seen:
                    seen.add(identity)
                    size += storage.nbytes()
            total += size
            modules[name] = size / (1024 * 1024)
        statistics = (
            0 if self.statistics is None else self.statistics.get_memory_usage()
        )
        total += statistics
        if statistics:
            modules["StatisticsAggregator"] = statistics / (1024 * 1024)
        emit(
            self,
            "info",
            "model.memory",
            "Model memory summary",
            rank=plan.rank,
            modules=modules,
            total_mb=total / (1024 * 1024),
        )

    def _prepare_output_directory(self, directory: Path) -> None:
        """Acquire the output directory only after the inputs validated."""

        if self.plan.spatial_rank != 0:
            return
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            return
        emit(
            self,
            "warning",
            "output.directory_exists",
            "Output directory already exists; contents may be overwritten",
            directory=directory,
        )

    def _construct_modules(
        self,
        payloads: Mapping[str, ModulePayload],
        missing: Mapping[str, frozenset[str]],
    ) -> None:
        specs = self.plan.spec.modules
        modules = self.modules
        key = self.plan.spec.partition_key
        count = 0 if key is None else self.partition.ghost_indices(key).size
        ghosts = MappingProxyType({key: count} if count else {})
        for name in self.plan.module_order:
            spec = specs[name]
            view = payloads[name]
            modules[name] = construct_module(
                spec.module_type,
                view._input_values,
                ModuleBinding(
                    plan=self.plan.fields.modules[name],
                    references=MappingProxyType(
                        {
                            reference: modules.get(reference)
                            for reference in spec.references
                        }
                    ),
                    event_sink=self.event_sink,
                    prepared=True,
                    defaults=MappingProxyType(view._default_values),
                    missing=missing[name],
                    ghosts=ghosts,
                    slab=self.module_slab(name),
                ),
            )
        self.input.clear_cache()
        self.structure_hooks = tuple(
            hook
            for name in self.plan.module_order
            if getattr(hook := modules[name].update_structure, "__func__", None)
            is not _EMPTY_STRUCTURE_HOOK
        )
        self.module_links = MappingProxyType(
            {name: modules.get(name) for name in specs}
        )
        self.namespace = bind_namespace(self.plan.fields.names, modules)

    def _check_field_values(self) -> None:
        """Check declared ``finite`` and bounds of stored fields in one pass.

        Runs on each rank's local values before tensor modes discard any
        construction-only field.
        """

        problems: list[str] = []
        for name in self.plan.module_order:
            problems.extend(self.modules[name]._tensors.constraint_violations())
        if problems:
            raise ValueError(
                "model input violates declared field constraints:\n  - "
                + "\n  - ".join(problems)
            )

    def _commit(self, initialization_error: BaseException | None) -> None:
        """Commit materialization only after every rank reports success."""

        world_size = self.plan.world_size
        signature: tuple[Any, ...] | None = None
        peer_failure = isinstance(initialization_error, PeerFailureError)
        if peer_failure:
            # The failed peer reports what happened.
            initialization_error = None
        if initialization_error is None and not peer_failure:
            try:
                signature = compiled_signature(self)
            except BaseException as error:
                initialization_error = error
        run_id_candidate: str | None = None
        if initialization_error is None and not peer_failure and self.plan.rank == 0:
            try:
                run_id_candidate = str(uuid4())
            except BaseException as error:
                initialization_error = error
        try:
            initialization_failures, run_id_payloads = self.channel.exchange(
                initialization_error,
                phase="runtime.materialization",
                signature=signature,
                payload=run_id_candidate,
            )
        except BaseException as coordination_error:
            cleanup_error = self._release_error()
            failures = tuple(
                error
                for error in (initialization_error, coordination_error, cleanup_error)
                if error is not None
            )
            if len(failures) == 1:
                raise failures[0]
            error = ResourceCleanupError(
                "distributed model initialization coordination", failures
            )
            raise error from coordination_error
        if not any(failure is not None for failure in initialization_failures):
            try:
                self._install_run_id(run_id_payloads)
            except BaseException as error:
                initialization_error = error
                description = failure_description(error)
                initialization_failures = tuple(description for _ in range(world_size))
            else:
                self.state = "materialized"
                return
        cleanup_error = self._release_error()
        primary = (
            initialization_error
            if initialization_error is not None
            else distributed_failure_error(
                "distributed model initialization", initialization_failures
            )
        )
        try:
            cleanup_failures = self.channel.gather(
                cleanup_error, phase="runtime.materialization.cleanup"
            )
        except BaseException as coordination_error:
            failures = [primary, coordination_error]
            if cleanup_error is not None:
                failures.append(cleanup_error)
            error = ResourceCleanupError(
                "distributed model initialization cleanup coordination", failures
            )
            raise error from primary
        if any(failure is not None for failure in cleanup_failures):
            cleanup_failure = (
                cleanup_error
                if cleanup_error is not None
                else distributed_failure_error(
                    "distributed model initialization cleanup", cleanup_failures
                )
            )
            error = ResourceCleanupError(
                "distributed model initialization rollback", (primary, cleanup_failure)
            )
            raise error from primary
        raise primary

    def _release_error(self) -> BaseException | None:
        """Release a failed materialization and return its cleanup failure."""

        failures = self._release()
        self.state = "declared"
        return ResourceCleanupError("model resources", failures) if failures else None

    def _install_run_id(self, payloads: tuple[Any, ...]) -> None:
        """Install the rank-zero output identity exchanged at runtime commit."""

        if len(payloads) != self.plan.world_size:
            raise RuntimeError(
                "distributed runtime materialization returned an invalid output run-ID payload count"
            )
        run_id = payloads[0]
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(
                "distributed runtime materialization did not publish a non-empty output run ID from rank zero"
            )
        if any(payload is not None for payload in payloads[1:]):
            raise RuntimeError(
                "distributed runtime materialization received output run IDs from nonzero ranks"
            )
        if self.statistics is not None:
            self.statistics.sink.set_run_id(run_id)

    def require_healthy(self, what: str) -> None:
        """Materialize a declared runtime; reject a poisoned or detached one."""

        parallel = self.plan.parallel
        if parallel is not None:
            parallel.validate_live()
        self.ensure_materialized(what)
        execution = self.execution
        failure = execution.failure
        if failure is not None:
            raise execution.poisoned_error(failure)

    def update_structure(self) -> StructuralUpdateResult | None:
        """Run the ordered module structure pass and commit one staged update."""

        self.require_healthy(f"{type(self.owner).__name__}.update_structure")
        return self.run_structure_hooks()

    def reset_clock(self, time: DateLike | None) -> None:
        """Validate collectively before discarding the current timeline."""

        if managed_step_active():
            raise RuntimeError("reset_clock is allowed only between managed steps")
        plan = self.plan
        target = plan.initial_time
        error: BaseException | None = None
        signature = None
        try:
            if plan.schedule is not None and time is not None:
                raise ValueError("reset_clock with a schedule does not accept time")
            if plan.parameters:
                raise ValueError(
                    "reset_clock does not support scheduled parameter changes"
                )
            if (
                plan.output.declaration is not None
                and plan.output.config.sink != "memory"
            ):
                raise ValueError(
                    "reset_clock requires in-memory statistics or no statistics"
                )
            if time is not None:
                _, normalized, _ = normalize_calendar_dates(
                    {"reset time": time}, calendar=plan.calendar
                )
                target = normalized["reset time"]
                if plan.initial_time is None:
                    raise ValueError(
                        "reset_clock(time) requires a declared initial_time"
                    )
            signature = (self.state, canonical(target))
        except BaseException as caught:
            error = caught
        self.channel.preflight(
            error,
            phase="clock.reset.validation",
            scope="distributed clock reset validation",
            signature=signature,
        )
        error = None
        try:
            self.require_healthy(f"{type(self.owner).__name__}.reset_clock")
        except BaseException as caught:
            error = caught
        self.channel.preflight(
            error,
            phase="clock.reset.health",
            scope="distributed clock reset runtime health",
        )
        # Preserve the clock/progress owners cached by managed-step policies.
        error = None
        try:
            if self.statistics is not None:
                self.statistics.restart()
            self.clock.time = target
            self.clock.schedule_index = 0
            self.clock.elapsed_microseconds = 0
            self.clock.frontier = 0
            self.clock.timeline = next(_TIMELINES)
            if self.progress is not None:
                self.progress.state = ProgressState()
        except BaseException as caught:
            error = caught
        try:
            failures = self.channel.gather(error, phase="clock.reset.commit")
        except BaseException as coordination_error:
            failure = (
                coordination_error
                if error is None
                else ResourceCleanupError(
                    "clock reset coordination", (error, coordination_error)
                )
            )
            self.execution.poison(failure, phase="clock reset")
            raise failure
        if any(failure is not None for failure in failures):
            failure = error or distributed_failure_error(
                "distributed clock reset", failures
            )
            self.execution.poison(failure, phase="clock reset")
            raise failure

    def run_structure_hooks(self) -> StructuralUpdateResult | None:
        """Run the structure pass of a runtime already proven healthy."""

        if not self.structure_hooks:
            return None
        context = StructuralUpdateContext(self)
        for hook in self.structure_hooks:
            hook(context)
        return context.commit()

    @staticmethod
    def _is_device_fault(error: BaseException | None) -> bool:
        """Whether ``error`` is a sticky accelerator fault that poisoned the device context."""

        if error is None:
            return False
        accelerator_error = getattr(torch, "AcceleratorError", None)
        stack: list[BaseException] = [error]
        seen: set[int] = set()
        while stack:
            current = stack.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if accelerator_error is not None and isinstance(current, accelerator_error):
                return True
            if isinstance(current, ResourceCleanupError):
                stack.extend(current.errors)
            if isinstance(current, RuntimeError):
                text = str(current).lower()
                if any(
                    token in text
                    for token in (
                        "cuda error:",
                        "hip error:",
                        "xpu error:",
                        "illegal memory access",
                        "device-side assert",
                        "illegal instruction",
                        "unspecified launch failure",
                    )
                ):
                    return True
            cause = current.__cause__
            if cause is not None:
                stack.append(cause)
        return False

    def close(self, *, active_error: BaseException | None = None) -> None:
        """Release every resource of a materialized runtime; mark it closed."""

        if self.state != "materialized":
            return
        # The statuses behind the last work no output window carried.
        execution = self.execution
        healthy = execution.failure is None
        status: BaseException | None = None
        device_fault = self._is_device_fault(active_error)
        if not device_fault and not healthy and execution.failure is not None:
            failure_text = " ".join(str(part) for part in execution.failure).lower()
            device_fault = any(
                token in failure_text
                for token in (
                    "acceleratorerror",
                    "cuda error:",
                    "hip error:",
                    "illegal memory access",
                    "device-side assert",
                )
            )
        if healthy and not device_fault:
            try:
                status = execution.status.check()
            except BaseException as error:
                status = error
                device_fault = self._is_device_fault(error)
        if (
            healthy
            and not device_fault
            and self.halo is not None
            and self.plan.device.type == "cuda"
        ):
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(self.plan.device)
                except BaseException as error:
                    device_fault = self._is_device_fault(error)
                    status = (
                        error
                        if status is None
                        else ResourceCleanupError(
                            "model close device synchronization", (status, error)
                        )
                    )
        if self.channel.distributed and not device_fault:
            # Every rank learns whether kernels failed on any rank: one that
            # has not failed yet fails its close with them.  Skip coordination
            # when a sticky accelerator fault poisoned the device context,
            # because peers waiting on device-side peer signals cannot reach
            # close and a blocking collective would hang until timeout.
            found = status if status is not None else execution.status.error
            close_timeout = (
                10.0 if (active_error is not None or found is not None) else None
            )
            try:
                failures = self.channel.gather(
                    found,
                    phase="runtime.close.status",
                    timeout=close_timeout,
                )
            except BaseException as error:
                status = (
                    error
                    if status is None
                    else ResourceCleanupError(
                        "model close coordination", (status, error)
                    )
                )
            else:
                if (
                    status is None
                    and healthy
                    and any(failure is not None for failure in failures)
                ):
                    status = distributed_failure_error(
                        "kernels on another rank", failures
                    )
        failures = self._release()
        self.state = "closed"
        if failures:
            error = ResourceCleanupError(
                "model resources", (*failures, *(() if status is None else (status,)))
            )
            raise error from failures[0]
        if status is not None:
            raise status
