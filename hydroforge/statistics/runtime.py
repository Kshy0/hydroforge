# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import cftime
import numpy as np
import torch

from hydroforge.contracts.fields import RuntimeTensorMetadata
from hydroforge.contracts.precision import Precisions
from hydroforge.contracts.schedule import SimulationSchedule, SimulationStep
from hydroforge.contracts.windows import StatisticsPlan
from hydroforge.core.arrays import find_indices_in_torch
from hydroforge.core.devices import devices_match
from hydroforge.core.errors import cleanup_on_exit
from hydroforge.core.events import ConsoleEventSink, emit
from hydroforge.core.expr import (
    Reduction,
    ScatterSource,
    StatisticOperation,
    TensorSource,
    parse_operation,
)
from hydroforge.core.naming import sanitize_symbol
from hydroforge.core.shutdown import (
    register_exit_callback,
    unregister_exit_callback,
)
from hydroforge.core.time import utc_offset_label
from hydroforge.io.adios2.options import Adios2Options
from hydroforge.io.adios2.writer import Adios2OutputWriter
from hydroforge.io.netcdf.encoding import saved_dtype
from hydroforge.io.rank_output.schema import TIME_UNITS
from hydroforge.io.rank_output.writer import RankOutputWriter
from hydroforge.io.zarr.options import ZarrOptions
from hydroforge.io.zarr.writer import ZarrOutputWriter
from hydroforge.kernels.emulated import EmulatedTensor
from hydroforge.kernels.toolchain import CompileRequest
from hydroforge.kernels.toolchain.python import release_generated_module
from hydroforge.platform.backend import Backend
from hydroforge.platform.devices import float64_supported
from hydroforge.statistics.compiler import compile_statistics_program
from hydroforge.statistics.ir import StatisticsProgram, build_statistics_ir
from hydroforge.statistics.kernel_plan import (
    StatisticsCompileContext,
    scatter_topology,
)
from hydroforge.statistics.layout import (
    StatisticsCompilation,
    StatisticsVariableLayout,
    compile_statistics,
)
from hydroforge.statistics.local_windows import (
    ClockVariable,
    FoldDate,
    FoldInner,
    LocalFold,
    LocalWindows,
    Publish,
    ResetInner,
)
from hydroforge.statistics.phases import (
    CLOCK_CONTROL_LAYOUT,
    CLOCK_CONTROLS,
    CONTROL_ACCUM_WEIGHT,
    CONTROL_FLAGS,
    CONTROL_LAYOUT,
    CONTROL_MACRO_INDEX,
    CONTROL_MACRO_STEPS,
    CONTROL_OLD_WEIGHT,
    CONTROL_PHASE,
    CONTROL_WEIGHT,
    RESERVED_CONTROLS,
    SampleFlags,
    sample_phase,
)
from hydroforge.statistics.point_clock import (
    KernelClock,
    PointClockState,
    PointClockTimeline,
)
from hydroforge.statistics.sinks import (
    MemorySink,
    StatisticsSink,
    decoded_output_tensor,
)
from hydroforge.statistics.storage import (
    StorageInitialization,
    StoragePlan,
    build_storage_plan,
)
from hydroforge.statistics.windows import (
    WHOLE_WINDOW,
    StatisticsWindowController,
    WindowState,
)

_INNER_FIRST = int(SampleFlags.INNER_FIRST)
_INNER_LAST = int(SampleFlags.INNER_LAST)


def _control_float_value(dtype: torch.dtype, value: float) -> float:
    """``value`` rounded to the control ``dtype`` without a tensor."""

    if dtype == torch.float64:
        return float(value)
    with np.errstate(over="ignore"):
        return float(np.float32(value))


def _weak_shutdown_callback(runtime: Any):
    """Return an exit callback that does not keep ``runtime`` alive."""

    runtime_ref = weakref.ref(runtime)

    def shutdown() -> None:
        instance = runtime_ref()
        if instance is not None:
            instance.close()

    return shutdown


@dataclass(frozen=True, slots=True)
class StatisticsStaticBinding:
    """One compiler-resolved static output owned by an installation."""

    name: str
    tensor: torch.Tensor
    output_index: torch.Tensor | None
    coordinate: str
    dim: str = "saved_points"


@dataclass(frozen=True, slots=True)
class StatisticsLaunch:
    """One installed statistics program and the storage it binds.

    ``function(states, block_size, phase)`` runs one sample; a negative
    ``phase`` gates every kernel on the device control instead, which is the
    form a captured or device-loop launch uses.  ``mutated`` is the storage
    the program writes, which capture rollback restores; model sources are
    only read and every launch path rewrites the control scalars first.
    ``gated``: phase 0 launches fewer kernels than a negative phase.
    """

    function: Callable[[Mapping[str, torch.Tensor], int, int], None]
    states: Mapping[str, torch.Tensor]
    block_size: int
    mutated: tuple[torch.Tensor, ...]
    gated: bool = False

    def __call__(self, phase: int) -> None:
        self.function(self.states, self.block_size, phase)


@dataclass(frozen=True, slots=True)
class StatisticsInstallation:
    """Complete trusted compiler output installed into a runtime once."""

    variable_ops: Mapping[str, tuple[str, ...]]
    program: StatisticsProgram
    tensors: Mapping[str, torch.Tensor]
    fields: Mapping[str, RuntimeTensorMetadata]
    scatter_extents: Mapping[str, int]
    statics: tuple[StatisticsStaticBinding, ...]
    netcdf_options: Mapping[str, Mapping[str, Any]]
    selection_sources: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] = ()
    # Coordinates labelling full outputs: (name, the model's tensor). Their
    # IDs were copied at installation and written as the outputs' axis.
    coordinate_sources: tuple[tuple[str, torch.Tensor], ...] = ()


@dataclass
class StatisticsRuntime:
    """Trusted execution state built from a validated model declaration."""

    device: torch.device
    backend: Backend
    installation: StatisticsInstallation = field(repr=False)
    windows: StatisticsPlan = field(repr=False)
    schedule: SimulationSchedule | None = field(repr=False)
    on_write_failure: Callable[[BaseException], None] = field(repr=False)
    block_size: int
    precisions: Precisions
    # The model's device statuses behind the work so far, carried by each
    # finalized window for its sink to verify before publishing it.
    status_ticket: Callable[[], Any] | None = field(default=None, repr=False)
    output_dir: Path | None = None
    rank: int = 0
    world_size: int = 1
    num_workers: int = 4
    save_kernels: bool = False
    output_split_by_year: bool = False
    # OutputConfig.staging_dir: node-local directory NetCDF files append in.
    output_staging_dir: Path | Literal["auto"] | None = None
    output_sink: Literal["netcdf", "zarr", "adios2", "memory"] = "netcdf"
    netcdf_layout: Literal["per_variable", "rank_bundle"] = "per_variable"
    zarr_options: ZarrOptions | None = None
    adios2_options: Adios2Options | None = None
    ensemble_size: int = 1
    ensemble_member_ids: tuple[int, ...] | None = None
    max_pending_steps: int = 200
    calendar: str = "standard"
    in_memory: bool = False
    result_device: torch.device = field(
        default_factory=lambda: torch.device("cpu"),
    )
    save_precision: torch.dtype | None = None
    event_sink: Any = field(default_factory=ConsoleEventSink)

    kernels_dir: Path | None = field(init=False, default=None, repr=False)
    # Without a point clock (class defaults, so a runtime assembled without
    # ``__post_init__`` keeps the plain control path).
    _clock_timeline = None
    _clock_state = None
    _ring_slots = frozenset()
    static_vars: dict[str, dict[str, Any]] = field(
        init=False,
        default_factory=dict,
        repr=False,
    )

    def __post_init__(self) -> None:
        self._closed = False

        # Create kernels directory if saving is enabled (must precede any
        # codegen step so the generated .py files have a destination).
        if self.save_kernels:
            self.kernels_dir = self.output_dir / "generated_kernels"
            self.kernels_dir.mkdir(parents=True, exist_ok=True)

        point_clock = self.windows.point_clock
        # A point clock closes each point's day in the kernels: on the host
        # every step is a window, and dates publish from the clock.
        self._clock_timeline: PointClockTimeline | None = None
        self._clock_state: PointClockState | None = None
        # After ``restart`` the next step begins the run, wherever it lies.
        self._clock_restarted = False
        # (ring base, doubled midpoint, previous sampled doubled midpoint) of
        # the begun step.
        self._clock_values = (0, 0, 0)
        self._clock_tensors: dict[str, torch.Tensor] = {}
        # Output key -> (point axis, {offset seconds: rows}, mean divisor or
        # None); a divisor maps offset seconds to the rows' sampled seconds.
        self._clock_fill: dict[str, tuple[int, dict[int, torch.Tensor], bool]] = {}
        self._kernel_clock: KernelClock | None = None
        self._ring_slots: frozenset[str] = frozenset()
        # The user's outputs, apart from the kernels' day partials of the
        # same names, and the local windows built from those days.
        self._clock_outputs: dict[str, torch.Tensor] = {}
        self._clock_encoded: frozenset[str] = frozenset()
        self._clock_operations: dict[str, tuple[StatisticOperation, ...]] = {}
        self._clock_windows: LocalWindows | None = None
        self._clock_fold: LocalFold | None = None
        if point_clock is not None:
            if self.schedule is None:
                raise ValueError(
                    "a statistics point_clock requires simulation_schedule"
                )
            self._clock_timeline = PointClockTimeline(point_clock, self.schedule)
            self._clock_state = PointClockState(self._clock_timeline)
        self._controller = StatisticsWindowController(
            self.windows if point_clock is None else StatisticsPlan(), self.schedule
        )
        # The clock of the time axis: per point, or the forcing's.
        clock = (
            (
                timedelta(seconds=self._clock_timeline.classes[0])
                if len(self._clock_timeline.classes) == 1
                else "spatial"
            )
            if point_clock is not None
            else None
            if self.schedule is None
            else self.schedule.utc_offset
        )
        self._clock_label = utc_offset_label(clock)
        self._step_flags = 0
        # Host mirror of the window sample weight sum (see ``sample``).
        self._wide_weights = False
        self._weight_guard = False
        self._accumulated_weight = 0.0
        self._step_start_weight = 0.0
        self._window_weight = np.float32(0.0)

        self._variable_ops: dict[str, list[str]] = {}  # var -> list[ops]
        self._storage: dict[str, torch.Tensor] = {}  # out_name -> tensor
        self._scatter_topology: dict[str, torch.Tensor] = {}
        self._output_keys: list[str] = []  # list of keys in storage that are outputs
        self._output_metadata: dict[str, dict[str, Any]] = {}  # out_name -> meta
        self._coord_cache: dict[str, np.ndarray] = {}

        self._tensor_registry: dict[str, torch.Tensor] = {}
        self._field_registry: dict[str, RuntimeTensorMetadata] = {}

        # Cache for sanitized names
        self._safe_name_cache: dict[str, str] = {}

        # Installed backend program
        self._kernel_module = None
        self._generated_modules: list[tuple[str, str]] = []
        self._saved_kernel_file = None
        self._close_program = lambda: None
        # Destination of finalized samples, installed with the compilation.
        self.sink: StatisticsSink | None = None
        self._last_time_number: float | None = None
        self._last_outer_time_number: float | None = None
        self._current_time_index: int = 0

        emit(
            self,
            "info",
            "statistics.initialized",
            "Initialized streaming statistics",
            rank=self.rank,
            workers=self.num_workers,
        )
        if self.in_memory:
            emit(
                self,
                "info",
                "statistics.memory_mode",
                "Statistics results will be retained in memory",
                device=self.result_device,
            )
        if self.save_kernels:
            emit(
                self,
                "info",
                "statistics.kernel_output",
                "Generated statistics kernels will be saved",
                directory=self.kernels_dir,
            )
        self._exit_callback = _weak_shutdown_callback(self)
        register_exit_callback(self._exit_callback)
        try:
            self._materialize_installation(self.installation)
        except BaseException:
            with cleanup_on_exit("statistics initialization", (self.close,)):
                raise

    def _prepare_kernel_states(self, ir=None) -> None:
        """Pre-compute and cache all tensors required for kernel execution."""
        ir = self._statistics_ir if ir is None else ir
        scatters = ir.ordered_scatters()
        required_tensors: dict[str, torch.Tensor] = {
            name: self._storage[name]
            for name in self._storage_plan.owned_by(
                (
                    *(variable.name for variable in ir.variables),
                    *(scatter.name for scatter in scatters),
                )
            )
        }
        reserved = self._storage_plan.slots.keys() | RESERVED_CONTROLS

        def bind_model(name: str) -> None:
            # Kernels bind model tensors and statistics storage by name: a
            # model tensor named like a slot would receive its updates.
            if name in reserved:
                raise ValueError(
                    f"model tensor {name!r} collides with statistics state"
                )
            required_tensors[name] = self._tensor_registry[name]

        for name in (
            *(variable.name for variable in ir.variables),
            *(scatter.name for scatter in scatters),
        ):
            for dependency in self._statistics_program.leaf_tensors(name):
                bind_model(dependency)
        for scatter in scatters:
            bind_model(scatter.source.index)
        # The needed targets and contributing sources of restricted scatters.
        required_tensors.update(self._scatter_topology)
        required_tensors.update(self._clock_tensors)
        for variable in ir.variables:
            if variable.output_group != "__full__":
                bind_model(variable.output_group)
            layout = self._statistics_layouts[variable.name]
            if layout.gather is not None:
                bind_model(layout.gather)
            for item in layout.axes or ():
                if item.table is not None:
                    bind_model(item.table)
            for dim_name in variable.tensor_shape:
                if isinstance(dim_name, str) and dim_name in self._tensor_registry:
                    bind_model(dim_name)

        for name, tensor in required_tensors.items():
            if not devices_match(tensor.device, self.device):
                raise ValueError(f"statistics buffer {name!r} must be on {self.device}")
            if tensor.layout != torch.strided or not tensor.is_contiguous():
                raise ValueError(
                    f"statistics buffer {name!r} must be contiguous strided storage"
                )
        # Scalar parameters as 1-element device tensors for CUDA Graph compatibility.
        # Kernel code loads these via tl.load (Triton) or reads from states dict,
        # so CUDA Graphs can replay without recapture when values change.
        if self.backend.max_extent is not None:
            self._check_offsets(required_tensors)
        control_dtype = self._statistics_control_dtype()
        layout = tuple(
            (name, control_dtype if dtype is None else dtype)
            for name, dtype in CONTROL_LAYOUT
        )
        if self._clock_timeline is not None:
            # Widest first keeps every view aligned: the int64 clock entries
            # lead the slab and its int32 ring base closes it.
            wide = tuple(item for item in CLOCK_CONTROL_LAYOUT if item[1].itemsize == 8)
            narrow = tuple(
                item for item in CLOCK_CONTROL_LAYOUT if item[1].itemsize != 8
            )
            layout = (*wide, *layout, *narrow)
        if self.device.type == "mps":
            # An unpinned host copy to MPS waits for the whole queue; queued
            # fills keep sampling asynchronous.
            required_tensors.update(
                {name: self._full_tensor((1,), 0, dtype) for name, dtype in layout}
            )
            self._kernel_states = required_tensors
            self._control_host_slots = None
            return
        control_bytes = sum(dtype.itemsize for _name, dtype in layout)
        control_buffer = torch.zeros(
            control_bytes, dtype=torch.uint8, device=self.device
        )
        host_slots = []
        # Pinned slots let the host run ahead of queued statistics launches
        # on stream-ordered accelerators; elsewhere one slot copies in order.
        streams = (
            getattr(torch, self.device.type)
            if self.device.type in {"cuda", "xpu"}
            else None
        )
        for _slot in range(1 if streams is None else 16):
            host = torch.zeros(
                control_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=streams is not None,
            )
            host_slots.append((host, {}, None if streams is None else streams.Event()))
        offset = 0
        for name, dtype in layout:
            if offset % dtype.itemsize:
                raise AssertionError(
                    f"statistics control {name!r} is misaligned in its slab"
                )
            stop = offset + dtype.itemsize
            required_tensors[name] = control_buffer[offset:stop].view(dtype)
            for host, views, _event in host_slots:
                views[name] = host[offset:stop].view(dtype).numpy()
            offset = stop
        # Publish only after dependency resolution, device checks, and every
        # allocation succeeded.  Rebinding may never expose partial states.
        self._kernel_states = required_tensors
        self._control_buffer = control_buffer
        self._control_host_slots = host_slots
        self._control_streams = streams
        self._control_slot_index = 0
        self._accum_weight_host = torch.zeros(
            1,
            dtype=required_tensors[CONTROL_ACCUM_WEIGHT].dtype,
            device="cpu",
            pin_memory=streams is not None,
        )

    def _check_offsets(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Reject bindings whose kernel element offsets would wrap."""

        for name, tensor in tensors.items():
            # Masked tail lanes of the last block address up to one block of
            # rows past the end; only indexed storage rows span a trailing
            # level/top-k axis.  Every other binding is addressed flat.
            row = self._indexed_storage_rows.get(name, 1)
            self.backend.validate_extent(
                f"statistics buffer {name!r}", tensor.numel(), self.block_size * row
            )

    def _statistics_control_dtype(self) -> torch.dtype:
        """Return the precision shared by aggregation control scalars."""

        if self.backend.name == "metal" and any(
            layout.dtype == torch.float64
            for layout in self._statistics_layouts.values()
        ):
            return torch.float64
        if "float64" not in self.backend.precisions:
            return torch.float32
        if self._wide_weights or any(
            tensor.dtype == torch.float64 for tensor in self._storage.values()
        ):
            return torch.float64
        return torch.float32

    def _full_tensor(self, shape, value, dtype):
        """Allocate statistics storage explicitly, including later recompiles."""
        if self.backend.name == "metal" and dtype == torch.float64:
            from hydroforge.kernels.emulated import EmulatedTensor

            return EmulatedTensor.encode(
                torch.full(shape, value, dtype=dtype, device="cpu"), self.device
            )
        return torch.full(shape, value, dtype=dtype, device=self.device)

    def _materialize_compilation(
        self,
        compilation: StatisticsCompilation,
    ) -> None:
        """Materialize one trusted compiler-owned statistics program.

        With a point clock the kernels run a derived program of the day
        partials the outputs need; the outputs themselves are the user's.
        """
        user = compilation
        if self._clock_timeline is not None:
            compilation = self._clock_kernel_compilation(compilation)
        self._variable_ops = {
            name: list(operations)
            for name, operations in compilation.variable_ops.items()
        }
        self._statistics_program = compilation.program
        self._statistics_layouts = compilation.layouts
        outer_outputs: dict[str, bool] = {}
        self._indexed_storage_rows: dict[str, int] = {}

        mean_count_limits: set[int] = set()
        has_mean = False
        for name, operations in compilation.program.operations.items():
            if any(
                (operation.inner is None and operation.outer is Reduction.MEAN)
                or operation.inner is Reduction.MEAN
                for operation in operations
            ):
                has_mean = True
            if not any(
                operation.compound and operation.outer is Reduction.MEAN
                for operation in operations
            ):
                continue
            dtype = compilation.layouts[name].dtype
            if dtype == torch.float32:
                mean_count_limits.add(2**24)
            elif dtype == torch.float64:
                mean_count_limits.add(2**48 if self.backend.name == "metal" else 2**53)

        # Visible outputs and hidden dependencies use the same scatter storage.
        # Sample weights accumulate as one scalar control in float64 where
        # backend and device have it natively; elsewhere ``sample`` guards
        # their float32 sum.
        self._wide_weights = (
            has_mean
            and "float64" in self.backend.precisions
            and self.device.type in {"cpu", "cuda", "mps", "xpu"}
            and float64_supported(self.device)
        )
        self._storage_plan = build_storage_plan(
            compilation.program,
            compilation.layouts,
            self._variable_ops,
            self.ensemble_size,
        )
        timeline = self._clock_timeline
        # A point clock keeps a ring of slots of every variable's storage;
        # shapes elsewhere stay the logical one.
        self._ring_slots = (
            frozenset()
            if timeline is None
            else frozenset(
                slot.name
                for slot in self._storage_plan.slots.values()
                if slot.owner in self._variable_ops
            )
        )
        ring = 1 if timeline is None else timeline.ring
        for slot in self._storage_plan.slots.values():
            if slot.owner in self._variable_ops:
                layout = self._statistics_layouts[slot.owner]
                if self._field_registry[slot.owner].output_index is not None:
                    # Saved points index the rows after any member axis.
                    self._indexed_storage_rows[slot.name] = math.prod(
                        slot.shape[int(layout.batched) + 1 :]
                    )
            self.backend.validate_extent(
                f"statistics buffer {slot.name!r}",
                math.prod(slot.shape) * (ring if slot.name in self._ring_slots else 1),
                self.block_size * self._indexed_storage_rows.get(slot.name, 1),
            )
        for slot in self._storage_plan.slots.values():
            dtype = slot.dtype
            if slot.initialization is StorageInitialization.NEGATIVE_INFINITY:
                initial = (
                    -torch.inf
                    if dtype.is_floating_point
                    else False
                    if dtype is torch.bool
                    else torch.iinfo(dtype).min
                )
            elif slot.initialization is StorageInitialization.POSITIVE_INFINITY:
                initial = (
                    torch.inf
                    if dtype.is_floating_point
                    else True
                    if dtype is torch.bool
                    else torch.iinfo(dtype).max
                )
            else:
                initial = 0
            shape = (ring, *slot.shape) if slot.name in self._ring_slots else slot.shape
            self._storage[slot.name] = self._full_tensor(shape, initial, dtype)
            if slot.output:
                self._output_keys.append(slot.name)
        # A point clock's mean divides by the host's sampled seconds instead
        # of an accumulated float32 window weight.
        self._weight_guard = (
            has_mean
            and timeline is None
            and self._statistics_control_dtype() == torch.float32
        )

        if timeline is not None:
            self._allocate_clock_outputs(user)
        for var_name in user.variable_ops:
            operation_nodes = user.program.operations[var_name]
            field_info = self._field_registry[var_name]
            metadata = field_info.tensor
            layout = self._statistics_layouts[var_name]
            tensor_shape = metadata.shape
            description = field_info.description
            output_coord = field_info.output_coord
            dim_coords = metadata.dim_coords
            full_output = field_info.output_index is None

            for operation in operation_nodes:
                op = operation.spelling
                out_name = StoragePlan.output(var_name, op)

                if output_coord and output_coord not in self._coord_cache:
                    coord_tensor = self._tensor_registry[output_coord]
                    coordinate = np.array(
                        coord_tensor.detach().cpu().numpy(),
                        dtype=np.int64,
                        order="C",
                        copy=True,
                    )
                    coordinate.setflags(write=False)
                    self._coord_cache[output_coord] = coordinate

                meta = {
                    "full_output": full_output,
                    "tensor_shape": tensor_shape,
                    "dtype": self._output_tensor(out_name).dtype,
                    "actual_shape": self._logical_shape(out_name),
                    "batched": layout.batched,
                    "output_coord": output_coord,
                    "dim_coords": dim_coords,
                    "axes": tuple(
                        (axis.name, axis.indices, axis.coordinates)
                        for axis in field_info.output_axes or ()
                    ),
                    "description": f"{description} ({op})",
                    "k": operation.k,
                }
                self._output_metadata[out_name] = meta

                # Compound outputs (e.g. max_mean) publish at outer closes
                outer_outputs[out_name] = operation.compound

        inner_keys = tuple(name for name, outer in outer_outputs.items() if not outer)
        outer_keys = tuple(name for name, outer in outer_outputs.items() if outer)
        if timeline is not None:
            self._bind_clock_tables(timeline)
            self._clock_keys = (inner_keys, outer_keys)
            # Host windows are single steps: dates publish from the clock.
            inner_keys = outer_keys = ()
            self._start_local_windows()
        self.window_state = WindowState(
            inner_outputs=inner_keys,
            outer_outputs=outer_keys,
            mean_count_limit=min(mean_count_limits) if mean_count_limits else None,
        )
        # Generate kernels and prepare states for all requested variables/ops
        self._compile_program(self._statistics_layouts)
        self._publish_launch()

    def _output_tensor(self, name: str) -> torch.Tensor:
        """The buffer of output ``name`` (a point clock keeps its own)."""

        if self._clock_timeline is not None:
            return self._clock_outputs[name]
        return self._storage[name]

    def _logical_shape(self, name: str) -> tuple[int, ...]:
        """The shape of one record of output ``name``."""

        return tuple(self._output_tensor(name).shape)

    def _clock_kernel_compilation(
        self, user: StatisticsCompilation
    ) -> StatisticsCompilation:
        """The program of the day partials a point clock's outputs need.

        Every local window is a union of local days, so the kernels fold
        each variable's samples into its local days only: the reduction of
        every simple output and the inner reduction of every compound one.
        """

        operations: dict[str, tuple[StatisticOperation, ...]] = {}
        for name, items in user.program.operations.items():
            needed = {
                item.outer if item.inner is None else item.inner for item in items
            }
            operations[name] = tuple(
                parse_operation(reduction.value)
                for reduction in sorted(needed, key=lambda item: item.value)
            )
            self._clock_operations[name] = tuple(items)
        program = StatisticsProgram(
            operations=MappingProxyType(operations), sources=user.program.sources
        )
        return compile_statistics(
            {
                name: [item.spelling for item in items]
                for name, items in operations.items()
            },
            program,
            tensors=self._tensor_registry,
            fields=self._field_registry,
            scatter_extents=self.installation.scatter_extents,
            ensemble_size=self.ensemble_size,
            precisions=self.precisions,
        )

    @property
    def _fold_device(self) -> torch.device:
        return torch.device("cpu") if self.device.type == "mps" else self.device

    def _allocate_clock_outputs(self, user: StatisticsCompilation) -> None:
        """The buffers of the user's outputs: each holds its last record.

        The host folds local windows in torch and float64, which Metal's
        tensors lack: there the fold and its outputs live on the CPU.
        """

        self._output_keys = []
        plan = build_storage_plan(
            user.program, user.layouts, list(user.variable_ops), self.ensemble_size
        )
        for slot in plan.slots.values():
            if not slot.output:
                continue
            missing = float("nan") if slot.dtype.is_floating_point else -1
            self._clock_outputs[slot.name] = torch.full(
                slot.shape, missing, dtype=slot.dtype, device=self._fold_device
            )
            self._output_keys.append(slot.name)

    def _clock_rows(self, name: str, coordinate: str) -> np.ndarray | None:
        """The clock coordinate IDs of an output's rows, ``None`` when its
        rows are not rows of that coordinate.

        Saved points of one of its selections and the whole coordinate (on a
        rank, the rows it owns; its other axes may be views) qualify; grid
        fields, their views and point views have no such row.
        """

        info = self._field_registry[name]
        dims = info.tensor.dim_coords
        owner = None if dims is None else dims.split(".")[-1]
        output = info.output_coord
        if owner != coordinate or output is None:
            return None
        layout = self._statistics_layouts[name]
        if info.output_index is None:
            # The field's gather, not the layout's: a rank holding none of a
            # point view's points elides it, and must still reject it.
            if info.output_gather is not None or layout.gather is not None:
                return None
            if layout.axes is not None:
                rows = layout.axes[0]
                if rows.table is not None or rows.start != 0 or rows.step != 1:
                    return None
        ids = self._coord_cache[output]
        if layout.actual_shape[int(layout.batched)] != ids.shape[0]:
            raise ValueError(
                f"statistics output {name!r} has "
                f"{layout.actual_shape[int(layout.batched)]} points but "
                f"{ids.shape[0]} {output!r} IDs"
            )
        return ids

    def _bind_clock_tables(self, timeline: PointClockTimeline) -> None:
        """Each output point's offset in seconds, and the rows of each offset.

        An output on the clock's coordinate (saved points of one of its
        selections, or the whole coordinate) reads every point's own offset.
        Any other output (a grid field, a view, a point view) has no point
        IDs: it takes the clock's offset when every point has the same one,
        and a clock spanning several time zones rejects it.
        """

        coordinate = timeline.clock.coordinate
        single = len(timeline.classes) == 1
        tables: dict[str, str] = {}
        tensors: dict[str, torch.Tensor] = {}
        uniform: set[str] = set()
        by_coordinate: dict[str, tuple[str, dict[int, torch.Tensor]]] = {}
        fill: dict[str, tuple[int, dict[int, torch.Tensor], bool]] = {}
        offsets: dict[str, np.ndarray] = {}

        def table_name(label: str) -> str:
            table = f"__hf_clock_offset_{self._get_safe_name(label)}"
            if table in self._tensor_registry or table in self._storage:
                raise ValueError(
                    f"statistics point clock table {table!r} collides "
                    "with another buffer"
                )
            return table

        for name in self._variable_ops:
            for operation in self._variable_ops[name]:
                key = StoragePlan.output(name, operation)
                if not self._storage[key].dtype.is_floating_point:
                    # A point without a sampled local day is NaN on its date.
                    raise ValueError(
                        f"statistics output {key!r} is "
                        f"{self._storage[key].dtype}; a point_clock needs "
                        "floating-point outputs to mark points without a day"
                    )
            layout = self._statistics_layouts[name]
            rows = layout.actual_shape[int(layout.batched)]
            ids = self._clock_rows(name, coordinate)
            if ids is None:
                if not single:
                    raise ValueError(
                        f"statistics output {name!r} is not on the point clock "
                        f"coordinate {coordinate!r} (a grid field, a view or a "
                        "point view), so its points have no offsets of their "
                        "own; it needs a point clock giving every point one "
                        f"offset, but this one spans {len(timeline.classes)}"
                    )
                (seconds,) = timeline.classes
                table = table_name(f"uniform_{name}")
                tensors[table] = torch.tensor([seconds], dtype=torch.int32).to(
                    self.device
                )
                tables[name] = table
                uniform.add(name)
                classes = {seconds: torch.arange(rows, device=self.device)}
            else:
                output = self._field_registry[name].output_coord
                if output not in by_coordinate:
                    seconds = timeline.offset_seconds(ids, label=output)
                    table = table_name(output)
                    tensors[table] = torch.as_tensor(seconds).to(self.device)
                    by_coordinate[output] = (
                        table,
                        {
                            int(value): torch.as_tensor(
                                np.flatnonzero(seconds == value)
                            ).to(self.device)
                            for value in np.unique(seconds)
                        },
                    )
                    offsets[output] = seconds
                table, classes = by_coordinate[output]
                tables[name] = table
            for operation in self._variable_ops[name]:
                fill[StoragePlan.output(name, operation)] = (
                    int(layout.batched),
                    classes,
                    operation == Reduction.MEAN.value,
                )
        # One offset everywhere labels the files with it; several, per point.
        # Every file holds one coordinate, so each keeps the one name.
        for output, seconds in offsets.items() if not single else ():
            static = "utc_offset_seconds"
            key = static if len(offsets) == 1 else f"{static}@{output}"
            if key in self.static_vars or any(
                spec.get("name", name) == static and spec["coordinate"] == output
                for name, spec in self.static_vars.items()
            ):
                raise ValueError(
                    f"static output {static!r} collides with the point clock "
                    "offsets written to statistics files"
                )
            seconds.setflags(write=False)
            self.static_vars[key] = {
                "name": static,
                "values": seconds,
                "dim": "saved_points",
                "coordinate": output,
                "attrs": {
                    "units": "s",
                    "long_name": "offset of each point's local day clock from "
                    "UTC (local = UTC + offset)",
                },
            }
        self._clock_tensors = tensors
        self._clock_fill = fill
        self._kernel_clock = KernelClock(
            ring=timeline.ring,
            tables=MappingProxyType(tables),
            uniform=frozenset(uniform),
        )

    def _publish_launch(self) -> None:
        self.launch = StatisticsLaunch(
            self._aggregator_function,
            self._kernel_states,
            self.block_size,
            (*self._storage.values(), self._kernel_states[CONTROL_ACCUM_WEIGHT]),
            self._statistics_gated,
        )
        self._requests = self._request_builder(self._kernel_states, self.block_size)

    def take_requests(self) -> tuple[CompileRequest, ...]:
        """The native compilation of the published program, once."""

        requests, self._requests = self._requests, ()
        return requests

    @property
    def per_substep(self) -> bool:
        """Whether device loops must fold a sample into every iteration."""
        return self._statistics_lowering.per_substep

    def begin_step(
        self,
        step: SimulationStep | None,
        *,
        enabled: bool,
        time: Any,
    ) -> bool:
        """Resolve the windows of one managed step; return whether it samples.

        ``step`` is ``None`` for an unscheduled call, which is a whole
        window.  A spin-up step belongs to no window.  A sampled window is
        published at its start time, so it needs one.
        """

        if step is None and self._clock_state is not None:
            raise ValueError(
                "a statistics point_clock requires every step to come from "
                "simulation_schedule"
            )
        if step is None:
            if enabled and time is None:
                raise ValueError(
                    "statistics outputs are labeled by model time; configure "
                    "simulation_schedule or initial_time"
                )
            events = WHOLE_WINDOW
        elif step.is_spin_up:
            events = None
        else:
            events = self._controller.resolve(step)
        self._step_flags = self.window_state.begin(events, sampling=enabled, time=time)
        if self._clock_state is not None and events is not None:
            timeline = self._clock_timeline
            start = timeline.seconds_of(step.start, label="every model step start")
            end = timeline.seconds_of(step.end, label="every model step end")
            if (
                self._clock_restarted
                and self._clock_state.start is None
                and start != timeline.start_seconds
            ):
                self._start_clock(timeline.starting(start, end))
                timeline = self._clock_timeline
            main = timeline.main_index(step.index)
            self._clock_values = self._clock_state.begin(
                start,
                end,
                sampling=self.window_state.sampling,
                final=main is not None and main == timeline.num_main_steps - 1,
            )
        if self.window_state.sampling:
            if self._step_flags & _INNER_FIRST:
                self._accumulated_weight = 0.0
                self._window_weight = np.float32(0.0)
            self._step_start_weight = self._accumulated_weight
        return self.window_state.sampling

    @property
    def step_flags(self) -> int:
        """Window bits of the begun step's samples (0 when it samples none)."""
        return self._step_flags

    @property
    def step_closes(self) -> bool:
        """Whether the begun step closes an inner window and may publish."""
        events = self.window_state.events
        return events is not None and events.inner_last

    def snapshot(self) -> tuple[Any, ...]:
        """Capture the window cursor and open-window state for rollback."""
        return (
            self._controller.snapshot_state(),
            self.window_state.snapshot_state(),
            self._accumulated_weight,
            self._step_start_weight,
            float(self._window_weight),
            None
            if self._clock_state is None
            else (
                # The first step after a restart may begin a run of its own.
                self._clock_timeline,
                self._clock_state,
                self._clock_state.snapshot_state(),
                self._clock_windows,
                self._clock_windows.snapshot_state(),
                self._clock_fold,
            ),
        )

    def restore(self, snapshot: tuple[Any, ...]) -> None:
        (
            controller_state,
            window_state,
            self._accumulated_weight,
            self._step_start_weight,
            window_weight,
            clock_state,
        ) = snapshot
        self._controller.restore_snapshot_state(controller_state)
        self.window_state.restore_snapshot_state(window_state)
        self._window_weight = np.float32(window_weight)
        if self._clock_state is not None:
            (
                self._clock_timeline,
                self._clock_state,
                dates,
                self._clock_windows,
                windows,
                self._clock_fold,
            ) = clock_state
            self._clock_state.restore_snapshot_state(dates)
            self._clock_windows.restore_snapshot_state(windows)

    def sample(self, *, first: bool, last: bool, weight: float) -> int:
        """Publish the controls of one host-issued sample; return its phase."""

        phase = sample_phase(self._step_flags, first=first, last=last)
        weight = self._convert_weight(weight)
        if self._weight_guard:
            self._accumulate_float32_weight(weight, phase)
        dtype = self._kernel_states[CONTROL_WEIGHT].dtype
        old_weight = 0.0 if phase & _INNER_FIRST else self._accumulated_weight
        accum_weight = _control_float_value(dtype, old_weight + weight)
        self._accumulated_weight = accum_weight
        state = self.window_state
        count, index = (
            state.claim(phase)
            if phase & _INNER_LAST
            else (state.macro_count, state.macro_index)
        )
        self._write_control(weight, old_weight, accum_weight, phase, count, index)
        return phase

    def _accumulate_float32_weight(
        self,
        weight: float,
        phase: int,
        *,
        samples: int = 1,
        initial: np.float32 | None = None,
    ) -> None:
        """Mirror the device's float32 window weight sum of ``samples`` samples.

        A float32 sum stops growing once it is 2**24 times the sample weight;
        the mean would then silently become a moving average, so the sample
        that would leave the sum unchanged is rejected instead.  The device
        adds samples one at a time, which a sequential float32 accumulation
        reproduces exactly.
        """

        base = self._window_weight if initial is None else initial
        total = np.float32(0.0) if phase & _INNER_FIRST else base
        totals = np.add.accumulate(
            np.concatenate(
                ([total], np.full(samples, weight, dtype=np.float32))
            ).astype(np.float32),
            dtype=np.float32,
        )
        stalled = np.flatnonzero(totals[1:] == totals[:-1])
        if stalled.size:
            raise OverflowError(
                "statistics mean window weight exceeds float32 resolution: "
                f"a {weight!r} weight no longer changes the accumulated "
                f"{float(totals[stalled[0]])!r}; use shorter windows or float64 "
                "storage"
            )
        self._window_weight = totals[-1]

    def copy_accumulated_weight_async(self) -> torch.Tensor:
        """Enqueue a non-blocking read of the device's accumulated weight.

        Callers must synchronize the current stream (for example via a
        subsequent synchronous device-to-host read on the same stream) before
        reading the returned host tensor.
        """

        accum = self._kernel_states[CONTROL_ACCUM_WEIGHT]
        host = getattr(self, "_accum_weight_host", None)
        if host is None or host.dtype != accum.dtype:
            host = torch.zeros(
                1,
                dtype=accum.dtype,
                device="cpu",
                pin_memory=accum.device.type == "cuda",
            )
            self._accum_weight_host = host
        host.copy_(accum, non_blocking=True)
        return host

    def sync_accumulated_weight(
        self, accumulated: float, *, stalled: bool = False
    ) -> None:
        """Record the device's exact accumulated window weight after an
        adaptive loop completes, and report any float32 precision stall."""

        if self._weight_guard and stalled:
            raise OverflowError(
                "statistics mean window weight exceeds float32 resolution: "
                "an adaptive substep weight no longer changes the accumulated "
                f"{accumulated!r}; use shorter windows or float64 storage"
            )
        self._accumulated_weight = float(accumulated)
        self._window_weight = np.float32(accumulated)

    def fold_weights(self, count: int, duration: float) -> None:
        """Mirror the window weight sum of a fixed device loop that folds samples.

        Fixed loops fold ``count`` uniform samples of ``duration / count`` and
        are mirrored exactly without a post-launch device readback.  Adaptive
        loops use :meth:`sync_accumulated_weight` with the device's actual
        accumulated weight instead.
        """

        weight = self._convert_weight(duration / count)
        phase = sample_phase(self._step_flags, first=True, last=count == 1)
        if self._weight_guard:
            self._accumulate_float32_weight(
                weight,
                phase,
                samples=count,
                initial=np.float32(self._step_start_weight),
            )
        dtype = self._kernel_states[CONTROL_WEIGHT].dtype
        if dtype == torch.float64:
            self._accumulated_weight = float(self._step_start_weight + duration)
        else:
            self._accumulated_weight = float(self._window_weight)

    def prelaunch(self) -> None:
        """Publish the controls of a device loop that folds every iteration.

        Loop controls write each iteration's weight and phase from the step
        bits written here; a fold at the loop's last iteration is claimed now.
        """

        flags = self._step_flags
        state = self.window_state
        count, index = (
            state.claim(flags)
            if flags & _INNER_LAST
            else (state.macro_count, state.macro_index)
        )
        start = self._step_start_weight
        self._write_control(0.0, start, start, 0, count, index)

    def prepare_finish(
        self,
    ) -> tuple[tuple[Any, tuple[str, ...], bool, bool, float], ...] | None:
        """Settle and validate closing windows before rank-wide step commit."""

        if self._clock_state is not None:
            return self._prepare_clock_finish()
        state = self.window_state
        phase = state.settle_phase()
        if phase:
            count, index = state.claim(phase)
            # Only settle kernels read the controls of a close.
            if self._settle_function is not None:
                accum = self._accumulated_weight
                self._write_control(0.0, accum, accum, phase, count, index)
                self._settle_function(self._kernel_states, phase)
        batches = state.close()
        if not batches:
            return None
        inner_set = frozenset(state.inner_outputs)
        outer_set = frozenset(state.outer_outputs)
        has_separate_outer = bool(inner_set and outer_set)
        prepared: list[tuple[Any, tuple[str, ...], bool, bool, float]] = []
        last_inner = self._last_time_number
        last_outer = self._last_outer_time_number
        for dt, batch_keys in batches:
            batch_set = frozenset(batch_keys)
            ordered = tuple(key for key in self._output_keys if key in batch_set)
            if not ordered:
                continue
            touches_inner = bool(batch_set & inner_set) or not has_separate_outer
            touches_outer = has_separate_outer and bool(batch_set & outer_set)
            previous = last_inner if touches_inner else last_outer
            time_number = self._validate_next_time(dt, last_time_number=previous)
            if touches_inner:
                last_inner = time_number
            if touches_outer:
                last_outer = time_number
            prepared.append((dt, ordered, touches_inner, touches_outer, time_number))
        return tuple(prepared) if prepared else None

    def commit_finish(
        self,
        prepared: tuple[tuple[Any, tuple[str, ...], bool, bool, float], ...] | None,
    ) -> None:
        """Export validated window batches after rank-wide step finalization."""

        if not prepared:
            return
        if self._clock_state is not None:
            self._commit_clock_events(prepared)
            return
        dirty = self.window_state.dirty
        for dt, keys, touches_inner, touches_outer, time_number in prepared:
            self._export_batch(dt, keys)
            dirty.difference_update(keys)
            if touches_inner:
                self._last_time_number = time_number
            if touches_outer:
                self._last_outer_time_number = time_number
        self._current_time_index += 1

    def _start_clock(self, timeline: PointClockTimeline) -> None:
        """Begin a run of the point clock with nothing sampled."""

        self._clock_timeline = timeline
        self._clock_state = PointClockState(timeline)
        self._start_local_windows()

    def _start_local_windows(self) -> None:
        """Open the local windows of a run from its start."""

        timeline = self._clock_timeline
        inner_keys, outer_keys = self._clock_keys
        self._clock_windows = LocalWindows(
            self.windows,
            timeline,
            timeline.start_seconds,
            inner_outputs=inner_keys,
            outer_outputs=outer_keys,
        )
        variables = []
        for name in self._variable_ops:
            layout = self._statistics_layouts[name]
            axis = int(layout.batched)
            first = StoragePlan.output(name, self._variable_ops[name][0])
            _axis, classes, _mean = self._clock_fill[first]
            variables.append(
                ClockVariable(
                    name=name,
                    axis=axis,
                    classes=classes,
                    rows=layout.actual_shape[axis],
                    days=MappingProxyType(
                        {
                            Reduction(op): self._storage[StoragePlan.output(name, op)]
                            for op in self._variable_ops[name]
                        }
                    ),
                    outputs=tuple(
                        (StoragePlan.output(name, item.spelling), item)
                        for item in self._clock_operations[name]
                    ),
                )
            )
        self._clock_fold = LocalFold(
            tuple(variables),
            MappingProxyType(self._clock_outputs),
            device=self._fold_device,
        )

    def _prepare_clock_finish(self) -> tuple[tuple[Any, ...], ...] | None:
        """Close the begun step of a point clock: its completed local dates
        and the window events they cause, with validated output times.

        Host windows are single steps whose results nothing reads; nothing
        here touches a tensor.
        """

        state = self.window_state
        state.close()
        state.dirty.clear()
        dates = self._clock_state.close()
        start = self._clock_state.start
        if start is not None and start != self._clock_windows.run_start:
            raise ValueError(
                "a statistics point_clock run must start at the schedule start"
            )
        inner_keys, outer_keys = (frozenset(keys) for keys in self._clock_keys)
        separate = bool(inner_keys and outer_keys)
        last_inner = self._last_time_number
        last_outer = self._last_outer_time_number
        prepared: list[tuple[Any, ...]] = []
        for date in dates:
            for event in self._clock_windows.advance(date):
                if not isinstance(event, Publish):
                    prepared.append((event, False, False, None))
                    continue
                keys = frozenset(event.keys)
                ordered = tuple(key for key in self._output_keys if key in keys)
                if not ordered:
                    continue
                touches_inner = bool(keys & inner_keys) or not separate
                touches_outer = separate and bool(keys & outer_keys)
                previous = last_inner if touches_inner else last_outer
                number = self._validate_next_time(
                    event.label, last_time_number=previous
                )
                if touches_inner:
                    last_inner = number
                if touches_outer:
                    last_outer = number
                prepared.append(
                    (
                        Publish(
                            event.label,
                            ordered,
                            event.inner_ok,
                            event.inner_weights,
                            event.outer_ok,
                            event.outer_counts,
                        ),
                        touches_inner,
                        touches_outer,
                        number,
                    )
                )
        return tuple(prepared) if prepared else None

    def _commit_clock_events(self, prepared: tuple[tuple[Any, ...], ...]) -> None:
        """Apply a committed step's local window events, once per date."""

        fold = self._clock_fold
        # Each local date publishing a record is one finalized window (as a
        # step is without a point clock); a date's events start at its fold.
        records = 0
        counted = True
        for event, touches_inner, touches_outer, number in prepared:
            if isinstance(event, ResetInner):
                fold.reset_inner()
            elif isinstance(event, FoldDate):
                fold.fold_date(event.date)
                counted = False
            elif isinstance(event, FoldInner):
                fold.fold_inner(event)
            else:
                self._export_values(
                    event.label, self._clock_export(fold.publish(event))
                )
                if not counted:
                    records += 1
                    counted = True
                if touches_inner:
                    self._last_time_number = number
                if touches_outer:
                    self._last_outer_time_number = number
        self._current_time_index += records

    def _clock_export(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Float64 records folded on the CPU, encoded for an MPS memory sink."""

        if not self._clock_encoded:
            return values
        return {
            key: (
                EmulatedTensor.encode(value, self.sink.device)
                if key in self._clock_encoded
                else value
            )
            for key, value in values.items()
        }

    def finish_step(self) -> None:
        """Close the begun step: settle a window without a closing sample,
        then publish every output its closes completed."""

        self.commit_finish(self.prepare_finish())

    def _write_control(
        self,
        weight: float,
        old_weight: float,
        accum_weight: float,
        phase: int,
        count: int,
        index: int,
    ) -> None:
        values = {
            CONTROL_WEIGHT: weight,
            CONTROL_OLD_WEIGHT: old_weight,
            CONTROL_ACCUM_WEIGHT: accum_weight,
            CONTROL_MACRO_STEPS: count,
            CONTROL_FLAGS: self._step_flags,
            CONTROL_PHASE: phase,
            CONTROL_MACRO_INDEX: index,
        }
        if self._clock_timeline is not None:
            values.update(
                zip(
                    CLOCK_CONTROLS,
                    self._clock_values,
                    strict=True,
                )
            )
        slots = self._control_host_slots
        if slots is None:
            for name, value in values.items():
                self._kernel_states[name].fill_(value)
            return
        host, host_values, event = slots[self._control_slot_index]
        if event is not None and not event.query():
            event.synchronize()
        for name, value in values.items():
            host_values[name][0] = value
        self._control_buffer.copy_(host, non_blocking=event is not None)
        if event is not None:
            event.record(self._control_streams.current_stream(self.device))
        self._control_slot_index = (self._control_slot_index + 1) % len(slots)

    def _convert_weight(self, weight: float) -> float:
        """Convert a trusted schedule weight while preserving overflow errors."""

        dtype = self._kernel_states[CONTROL_WEIGHT].dtype
        converted = _control_float_value(dtype, weight)
        if not math.isfinite(converted):
            raise OverflowError(f"statistics weight {weight!r} exceeds {dtype} range")
        if converted == 0.0:
            raise OverflowError(f"statistics weight {weight!r} underflows {dtype}")
        return converted

    def accumulator(self, variable: str, operation: str) -> torch.Tensor:
        """Return an ownership-isolated differentiable accumulator snapshot.

        With a point clock it holds the output's last published record.
        """
        return self._output_tensor(StoragePlan.output(variable, operation)).clone(
            memory_format=torch.preserve_format,
        )

    def get_time_index(self) -> int:
        return self._current_time_index

    def reset_time_index(self) -> None:
        self.sink.reset()
        self._current_time_index = 0
        self._last_time_number = None
        self._last_outer_time_number = None

    def restart(self) -> None:
        """Discard results and partial windows; the next step begins a run.

        Keep captured tensor addresses: first-sample flags initialize the
        device accumulators when sampling resumes.
        """

        self.reset_time_index()
        self._controller.restore_snapshot_state((None, None))
        state = self.window_state
        self.window_state = WindowState(
            state.inner_outputs, state.outer_outputs, state.mean_count_limit
        )
        self._step_flags = 0
        self._accumulated_weight = 0.0
        self._step_start_weight = 0.0
        self._window_weight = np.float32(0.0)
        if self._clock_timeline is not None:
            # In place: the records keep their addresses, but no longer hold
            # the discarded run's last dates.
            for record in self._clock_outputs.values():
                record.fill_(float("nan") if record.dtype.is_floating_point else -1)
            self._clock_restarted = True
            self._start_clock(self._clock_timeline)

    def _validate_next_time(
        self,
        dt: datetime | cftime.datetime,
        *,
        last_time_number: float | None = ...,  # type: ignore[assignment]
    ) -> float:
        value = float(
            cftime.date2num(
                dt,
                units=TIME_UNITS,
                calendar=self.calendar,
            )
        )
        if not np.isfinite(value):
            raise ValueError("statistics output time must be finite")
        previous = (
            self._last_time_number if last_time_number is ... else last_time_number
        )
        if previous is not None and value <= previous:
            raise ValueError("statistics output times must be strictly increasing")
        return value

    def _export_batch(self, dt: Any, keys: tuple[str, ...] | list[str]) -> None:
        self._export_values(dt, {key: self._storage[key] for key in keys})

    def _export_values(self, dt: Any, values: Mapping[str, torch.Tensor]) -> None:
        if not self.in_memory:
            # The NetCDF writer exports logical values, never an encoded
            # tensor's hi/lo carrier; memory results may stay encoded on MPS.
            values = {
                key: decoded_output_tensor(value) for key, value in values.items()
            }
        ticket = (
            self.status_ticket() if values and self.status_ticket is not None else None
        )
        self.sink.append(dt, values, status=ticket)

    def finalize_time_step(self, dt: Any) -> None:
        if self._clock_timeline is not None:
            raise RuntimeError(
                "a statistics point_clock publishes its local dates itself; "
                "finalize_time_step does not apply"
            )
        time_number = self._validate_next_time(dt)
        dirty = self.window_state.dirty
        keys = [key for key in self._output_keys if key in dirty]
        self._export_batch(dt, keys)
        dirty.difference_update(keys)
        self._current_time_index += 1
        self._last_time_number = time_number

    def require_output_coordinate_resize_safe(
        self,
        coordinate: str,
        *,
        old_extent: int,
        new_extent: int,
        stable_scatter_index: str | None = None,
        stable_output_coordinate: str | None = None,
    ) -> None:
        """Reject a resize unless affected outputs keep a stable domain."""

        if old_extent == new_extent:
            return
        unsafe: list[str] = []
        program = self.installation.program
        for variable in self._variable_ops:
            touches_coordinate = any(
                (field := self._field_registry.get(leaf)) is not None
                and field.tensor.dim_coords is not None
                and field.tensor.dim_coords.split(".")[-1] == coordinate
                for leaf in program.leaf_tensors(variable)
            )
            if not touches_coordinate:
                continue
            source = program.sources.get(variable, TensorSource(variable))
            scatter_is_stable = (
                stable_scatter_index is not None
                and stable_output_coordinate is not None
                and isinstance(source, ScatterSource)
                and source.index == stable_scatter_index
                and (output_field := self._field_registry.get(variable)) is not None
                and output_field.tensor.dim_coords is not None
                and output_field.tensor.dim_coords.split(".")[-1]
                == stable_output_coordinate
            )
            if not scatter_is_stable:
                unsafe.append(variable)

        if unsafe:
            raise RuntimeError(
                f"cannot resize output coordinate {coordinate!r} from "
                f"{old_extent} to {new_extent}; affected outputs do not preserve "
                f"a supported stable aggregation domain: {sorted(unsafe)}. "
                "Contributor growth is supported only through the declared "
                f"{stable_scatter_index!r} aggregation onto "
                f"{stable_output_coordinate!r}"
            )

    def recompile_resized_sources(self) -> None:
        """Recompile source addressing after model tensor shapes change.

        Output domains and accumulator layouts must remain unchanged.  This
        cold path is intended for topology growth where contributor arrays
        gain rows while the saved coordinate domain is stable.
        """

        compilation = compile_statistics(
            self.installation.variable_ops,
            self.installation.program,
            tensors=self._tensor_registry,
            fields=self._field_registry,
            scatter_extents=self.installation.scatter_extents,
            ensemble_size=self.ensemble_size,
            precisions=self.precisions,
        )
        for name in self._variable_ops:
            previous = self._statistics_layouts[name]
            updated = compilation.layouts[name]
            if (
                previous.actual_shape != updated.actual_shape
                or previous.dtype != updated.dtype
                or previous.batched != updated.batched
                or previous.scatter_extent != updated.scatter_extent
            ):
                raise RuntimeError(
                    "statistics topology growth changed the saved layout for "
                    f"{name!r}: {previous!r} -> {updated!r}"
                )

        self._compile_program(compilation.layouts)
        self._publish_launch()

    def content_requires_rebind(self, tensors) -> bool:
        """Address-stable edits invalidating cold topology: Metal CSR, and the
        needed targets and sources of restricted scatters."""
        sources = set()
        if self.backend.name == "metal":
            sources.update(
                self._tensor_registry[scatter.source.index].untyped_storage()._cdata
                for scatter in self._statistics_ir.ordered_scatters()
                if self._storage[StoragePlan.scatter_buffer(scatter.name)].dtype
                == torch.float64
            )
        if self._scatter_topology:
            # Their index, and every selection (whose rows move with its
            # coordinate), decide the topology.
            sources.update(
                self._tensor_registry[scatter.source.index].untyped_storage()._cdata
                for scatter in self._statistics_ir.ordered_scatters()
            )
            sources.update(
                tensor.untyped_storage()._cdata
                for selection in self.installation.selection_sources
                for tensor in selection
            )
        return any(tensor.untyped_storage()._cdata in sources for tensor in tensors)

    def require_stable_coordinates(
        self, replacements: Mapping[int, torch.Tensor], *, kind: str
    ) -> None:
        """Reject an update that changes the IDs labelling full outputs.

        A full output writes the model's rows in their current order under
        the IDs installed with it; its files cannot be relabelled without
        mislabelling the records already written. A ``SelectionField`` maps
        saved IDs to their current rows instead.
        """

        for name, source in self.installation.coordinate_sources:
            replacement = replacements.get(id(source))
            # The IDs the files were written with (a copy taken at install).
            written = self._coord_cache.get(name)
            if replacement is None or written is None:
                continue
            rows = written.shape[0]
            if replacement.shape[0] >= rows and np.array_equal(
                replacement.detach()[:rows].to("cpu", torch.int64).numpy(), written
            ):
                continue
            outputs = sorted(
                variable
                for variable in self._variable_ops
                if self._field_registry[variable].output_coord == name
            )
            raise ValueError(
                f"{kind} update changes the IDs or order of {name!r}, which "
                f"labels the outputs {outputs}: their files keep the IDs "
                "installed with them, so new row order would be mislabelled. "
                f"Keep {name!r} unchanged, or save these outputs through a "
                f"SelectionField of {name!r}, whose IDs follow their rows"
            )

    def prepare_selection_update(
        self, replacements: Mapping[int, torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Rebind selections against staged coordinates before mutation.

        Saved IDs and their order belong to the installed output schema. Only
        their position in the model's current coordinate may change.
        """

        updates = []
        for coordinate, selected, installed in self.installation.selection_sources:
            if id(coordinate) not in replacements and id(selected) not in replacements:
                continue
            candidate = replacements.get(id(selected), selected)
            if not torch.equal(candidate, selected):
                raise ValueError(
                    "structural updates cannot change installed output selection IDs"
                )
            target = replacements.get(id(coordinate), coordinate)
            fresh = find_indices_in_torch(candidate.to(target.device), target).to(
                installed.device
            )
            updates.append((installed, fresh))
        return tuple(updates)

    def _compile_program(
        self,
        layouts: Mapping[str, StatisticsVariableLayout],
    ) -> None:
        """Compile a candidate before replacing the installed statistics program."""
        ir = build_statistics_ir(
            self._statistics_program,
            fields=self._field_registry,
            layouts=layouts,
            symbol_names=self._safe_name_cache,
        )
        topology = scatter_topology(
            ir,
            self._tensor_registry,
            {
                scatter.name: self._storage[
                    StoragePlan.scatter_buffer(scatter.name)
                ].shape[-1]
                for scatter in ir.ordered_scatters()
            },
            self._get_safe_name,
        )
        collision = set(topology).intersection({*self._tensor_registry, *self._storage})
        if collision:
            raise ValueError(
                f"statistics scatter topology names collide with buffers {sorted(collision)}"
            )
        previous_topology = self._scatter_topology
        self._scatter_topology = topology
        context = StatisticsCompileContext(
            device=self.device,
            rank=self.rank,
            ensemble_size=self.ensemble_size,
            save_kernels=self.save_kernels,
            kernels_dir=self.kernels_dir,
            variables=frozenset(self._variable_ops),
            layouts=MappingProxyType(dict(layouts)),
            storage=MappingProxyType(dict(self._storage)),
            tensors=MappingProxyType(
                {**self._tensor_registry, **topology, **self._clock_tensors}
            ),
            symbol_names=MappingProxyType(dict(self._safe_name_cache)),
            control_dtype=self._statistics_control_dtype(),
            clock=self._kernel_clock,
        )
        try:
            result = compile_statistics_program(
                context, ir, dialect=self.backend.dialect
            )
        except BaseException:
            self._scatter_topology = previous_topology
            raise
        try:
            self._prepare_kernel_states(result.lowering.ir)
            self._cleanup_generated_modules()
        except BaseException:
            self._scatter_topology = previous_topology
            with cleanup_on_exit(
                "uninstalled statistics program",
                (
                    result.close,
                    *(
                        partial(release_generated_module, name, filename)
                        for name, filename in result.generated_modules
                    ),
                ),
            ):
                raise
        self._statistics_layouts = layouts
        self._statistics_ir = result.lowering.ir
        self._statistics_lowering = result.lowering
        self._generated_modules = list(result.generated_modules)
        self._aggregator_function = result.function
        self._statistics_gated = result.gated
        self._request_builder = result.requests
        self._settle_function = result.settle
        self._kernel_module = result.module
        self._saved_kernel_file = result.saved_kernel_file
        self._close_program = result.close

    def _cleanup_generated_modules(self) -> None:
        modules, self._generated_modules = self._generated_modules, []
        self._kernel_module = None
        close, self._close_program = self._close_program, lambda: None
        with cleanup_on_exit(
            "statistics generated modules",
            (
                close,
                *(
                    partial(release_generated_module, name, filename)
                    for name, filename in reversed(modules)
                ),
            ),
        ):
            pass

    def _unregister_exit_callback(self) -> None:
        callback = getattr(self, "_exit_callback", None)
        if callback is not None:
            unregister_exit_callback(callback)
            self._exit_callback = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with cleanup_on_exit(
            "statistics runtime",
            (
                self._unregister_exit_callback,
                self._cleanup_generated_modules,
                *((self.sink.close,) if self.sink is not None else ()),
            ),
        ):
            pass

    def get_memory_usage(self) -> int:
        seen: set[int] = set()
        total = 0
        tensors = list(self._storage.values())
        # A point clock's records and its host fold state count too.
        tensors.extend(self._clock_outputs.values())
        fold = self._clock_fold
        if fold is not None:
            tensors.extend(fold.tensors())
        for tensor in tensors:
            if tensor.data_ptr() not in seen:
                seen.add(tensor.data_ptr())
                total += tensor.element_size() * tensor.numel()
        return total

    def _get_safe_name(self, name: str) -> str:
        if name not in self._safe_name_cache:
            self._safe_name_cache[name] = sanitize_symbol(name)
        return self._safe_name_cache[name]

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _materialize_static(self, binding: StatisticsStaticBinding) -> None:
        tensor = (
            binding.tensor
            if binding.output_index is None
            else binding.tensor[binding.output_index]
        )
        cpu = tensor.detach().to(device="cpu", copy=True)
        if cpu.dtype in {torch.bfloat16, torch.float16}:
            cpu = cpu.to(dtype=torch.float32)
        values = np.array(cpu.numpy(), order="C", copy=True)
        values.setflags(write=False)
        self.static_vars[binding.name] = {
            "values": values,
            "dim": binding.dim,
            "coordinate": binding.coordinate,
            "attrs": {},
        }

    def _materialize_installation(
        self,
        installation: StatisticsInstallation,
    ) -> None:
        """Materialize the complete compiler-owned registry during construction."""

        self._tensor_registry = dict(installation.tensors)
        self._field_registry = dict(installation.fields)
        for name in self._tensor_registry.keys() | self._field_registry.keys():
            self._get_safe_name(name)
        for binding in installation.statics:
            self._materialize_static(binding)
        compilation = compile_statistics(
            installation.variable_ops,
            installation.program,
            tensors=self._tensor_registry,
            fields=self._field_registry,
            scatter_extents=installation.scatter_extents,
            ensemble_size=self.ensemble_size,
            precisions=self.precisions,
        )
        self._activate_compilation(compilation)

    def _activate_compilation(
        self,
        compilation: StatisticsCompilation,
    ) -> None:
        """Materialize ``compilation`` and install its sink: retained results
        in memory, or a streaming NetCDF writer."""
        emit(
            self,
            "info",
            "statistics.variables",
            "Configured statistics variables",
            variables=dict(compilation.variable_ops),
        )

        self._last_time_number = None

        # Initialize single time step aggregation (generic)
        self._materialize_compilation(compilation)

        self._clock_encoded = frozenset()
        if self.in_memory:
            layouts = {
                key: (
                    self._logical_shape(key),
                    saved_dtype(self._output_tensor(key).dtype, self.save_precision),
                )
                for key in self._output_keys
            }
            encoded = {
                key
                for key in self._output_keys
                if getattr(self._output_tensor(key), "encoding", None) == "float32x2"
            }
            # A point clock's float64 records are plain CPU tensors: an MPS
            # sink keeps them encoded like every float64 result there.
            self._clock_encoded = frozenset(
                key
                for key, (_shape, dtype) in layouts.items()
                if self._clock_timeline is not None
                and torch.device(self.result_device).type == "mps"
                and dtype == torch.float64
                and key not in encoded
            )
            self.sink = MemorySink(
                layouts,
                device=self.result_device,
                encoded_outputs=encoded | self._clock_encoded,
            )
            emit(
                self,
                "info",
                "statistics.memory_ready",
                "In-memory statistics aggregation initialized",
                outputs=len(self._output_keys),
            )
            return
        common = dict(
            metadata=self._output_metadata,
            coordinates=self._coord_cache,
            static_vars=self.static_vars,
            output_dir=self.output_dir,
            rank=self.rank,
            world_size=self.world_size,
            ensemble_size=self.ensemble_size,
            ensemble_member_ids=self.ensemble_member_ids,
            calendar=self.calendar,
            num_workers=self.num_workers,
            output_split_by_year=self.output_split_by_year,
            max_pending_steps=self.max_pending_steps,
            save_precision=self.save_precision,
            device=self.device,
            event_sink=self.event_sink,
            on_failure=self.on_write_failure,
            utc_offset=self._clock_label,
        )
        if self.output_sink == "zarr":
            writer = ZarrOutputWriter(
                zarr_options=self.zarr_options or ZarrOptions(), **common
            )
        elif self.output_sink == "adios2":
            writer = Adios2OutputWriter(
                adios2_options=self.adios2_options or Adios2Options(), **common
            )
        else:
            writer = RankOutputWriter(
                variable_options=self.installation.netcdf_options,
                staging_dir=self.output_staging_dir,
                netcdf_layout=self.netcdf_layout,
                **common,
            )
        self.sink = writer
        writer.start()
        emit(
            self,
            "info",
            "statistics.streaming_ready",
            "Streaming statistics aggregation initialized",
            executors=self.num_workers,
            sink=self.output_sink,
        )
