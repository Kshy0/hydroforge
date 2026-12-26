# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Model declaration fields, class-level declarations and the frozen ``ModelSpec``."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

import cftime
import torch
from pydantic import (
    ConfigDict,
    Field,
    InstanceOf,
    PrivateAttr,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from hydroforge.contracts.conditions import (
    declared_condition_errors,
    field_conditions,
)
from hydroforge.contracts.coupling import Port
from hydroforge.contracts.options import OptionsConfig, reject_rules_declaration
from hydroforge.contracts.parameters import ParameterChange
from hydroforge.contracts.precision import PrecisionTier, StorageTier
from hydroforge.contracts.runtime import BackendRequirement, ModuleRequirement
from hydroforge.contracts.schedule import SimulationSchedule
from hydroforge.contracts.slab import (
    DEFAULT_DOMAIN,
    MAX_SLAB_DOMAINS,
    PARTITION_DOMAIN,
    SlabAxis,
)
from hydroforge.contracts.step_fields import (
    StepFieldProvider,
    compile_step_field_expressions,
    validate_step_field_providers,
)
from hydroforge.contracts.views import GridAxis, Out, OutputUnion, OutputView
from hydroforge.contracts.windows import StatisticsPlan
from hydroforge.core.events import ConsoleEventSink, EventSink
from hydroforge.core.expr import parse_operation, parse_value_source
from hydroforge.core.naming import Identifier, validate_safe_path_component
from hydroforge.core.validation import FrozenMapping, HydroForgeModel, field_default
from hydroforge.data.input import InputProxy
from hydroforge.declare.kernel_field import _KernelField
from hydroforge.declare.module import (
    _SPEC,
    _STRICT,
    ModuleReference,
    _declared_attributes,
    check_module_conflicts,
)
from hydroforge.declare.spec import ModelSpec, ModuleSpec, StepFieldPlan
from hydroforge.io.adios2.options import Adios2Options
from hydroforge.io.netcdf.options import (
    default_netcdf_options,
    normalize_netcdf_variable_options,
)
from hydroforge.io.zarr.options import ZarrOptions
from hydroforge.parallel.mesh import EnsembleParallel

_BACKEND_REQUIREMENTS = TypeAdapter(
    FrozenMapping[Literal["torch", "cuda", "triton", "metal"], BackendRequirement],
    config=_STRICT,
)
_MODULE_REQUIREMENTS = TypeAdapter(
    FrozenMapping[str, ModuleRequirement],
    config=_STRICT,
)
_PARTITION_KEY = TypeAdapter(Identifier | None, config=_STRICT)
_PARTITION_GROUP = TypeAdapter(Identifier, config=_STRICT)
_GRID_AXES = TypeAdapter(FrozenMapping[Identifier, GridAxis], config=_STRICT)
_SLAB = TypeAdapter(SlabAxis | None, config=_STRICT)
_DOMAINS = TypeAdapter(FrozenMapping[Identifier, SlabAxis], config=_STRICT)


def _grid_axes(cls: type[ModelDeclaration]) -> Mapping[str, GridAxis]:
    """Validate the axis names a model gives its symbolic dimensions."""

    axes = _GRID_AXES.validate_python(cls.grid_axes)
    names = [axis.name for axis in axes.values()]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"grid_axes repeat axis names {duplicates}")
    for symbol, axis in axes.items():
        if axis.staggers is not None and (
            axis.staggers not in names or axis.staggers == axis.name
        ):
            raise ValueError(
                f"grid axis {axis.name!r} of {symbol!r} staggers {axis.staggers!r}, "
                "which is not another declared axis"
            )
    return axes


def _contract_errors(
    cls: type[ModelDeclaration], modules: Mapping[str, ModuleSpec]
) -> list[str]:
    """Check every condition and option declaration of a model class."""

    errors: list[str] = []
    options_type = cls.model_fields["options"].annotation
    for module in modules.values():
        unknown = set(module.references).difference(modules)
        for field in module.tensor_fields.values():
            for condition in field_conditions(field):
                unknown.update(condition.modules().difference(modules))
                errors.extend(
                    f"{module.name}.{field.name}: {error}"
                    for error in declared_condition_errors(condition, options_type)
                )
        if unknown:
            errors.append(
                f"Module {module.name!r} references unknown modules: {sorted(unknown)}"
            )
    if (
        isinstance(options_type, type)
        and issubclass(options_type, OptionsConfig)
        and options_type is not OptionsConfig
    ):
        unknown = options_type.referenced_modules().difference(modules)
        if unknown:
            errors.append(
                f"options type {options_type.__name__} references unknown "
                f"modules: {sorted(unknown)}"
            )
        errors.extend(options_type.nested_declaration_errors())
    return errors


def _port_errors(modules: Mapping[str, ModuleSpec]) -> list[str]:
    """Check that every port names a field and every import an export."""

    errors: list[str] = []
    for name, module in modules.items():
        declared = module.module_type
        for kind, ports in (("export", declared.exports), ("import", declared.imports)):
            for port_name, port in ports.items():
                if not isinstance(port, Port):
                    errors.append(f"{name}.{port_name}: {kind} must be a Port")
                elif port.field not in module.tensor_fields:
                    errors.append(
                        f"{name}.{port_name}: {kind} names no tensor field "
                        f"{port.field!r}"
                    )
                elif port.dims is not None and (
                    not port.dims
                    or not set(port.dims)
                    <= {
                        item if not isinstance(item, str) else item.rsplit(".", 1)[-1]
                        for item in module.tensor_fields[port.field].shape
                    }
                ):
                    errors.append(
                        f"{name}.{port_name}: dims {port.dims} are not dimensions "
                        f"of {port.field!r}"
                    )
                elif kind == "export" and port.source is not None:
                    errors.append(f"{name}.{port_name}: an export has no source")
                elif kind == "import":
                    provider, _, export = (port.source or "").partition(".")
                    if provider not in modules or export not in (
                        modules[provider].module_type.exports
                    ):
                        errors.append(
                            f"{name}.{port_name}: import source {port.source!r} "
                            "is no export of a module of this model"
                        )
    return errors


def _model_spec(cls: type[ModelDeclaration]) -> ModelSpec:
    """Validate and freeze one model class declaration."""

    reject_rules_declaration(cls)
    for name, field in cls.model_fields.items():
        if isinstance(field.default, ModuleReference):
            raise ValueError(f"module reference {name!r} conflicts with a model field")
    references: dict[str, ModuleReference] = {}
    kernel_fields: list[str] = []
    for name, value in _declared_attributes(cls).items():
        if isinstance(value, ModuleReference):
            references[name] = value
        elif isinstance(value, _KernelField):
            kernel_fields.append(name)
    module_requirements = _MODULE_REQUIREMENTS.validate_python(cls.module_requirements)
    unknown_modules = set(module_requirements).difference(references)
    if unknown_modules:
        raise ValueError(
            f"module_requirements names unknown modules: {sorted(unknown_modules)}"
        )
    providers = validate_step_field_providers(cls.step_field_providers)
    modules = {
        name: reference.module_type.spec() for name, reference in references.items()
    }
    errors = [*_contract_errors(cls, modules), *_port_errors(modules)]
    if len(errors) == 1:
        raise ValueError(errors[0])
    if errors:
        raise ValueError(
            f"{cls.__name__} declares invalid contracts:\n  - " + "\n  - ".join(errors)
        )
    slab = _SLAB.validate_python(cls.slab_axis)
    domains = _DOMAINS.validate_python(cls.spatial_domains)
    if slab is not None and cls.partition_key is not None:
        raise ValueError(
            "a model declares either a partition_key (row-wise partition groups) "
            "or a slab axis (contiguous row blocks of a structured grid), not both; "
            "declare spatial_domains to decompose different modules differently"
        )
    if slab is not None and domains:
        raise ValueError("a model declares either slab_axis or spatial_domains")
    if len(domains) > MAX_SLAB_DOMAINS:
        raise ValueError(f"a model declares at most {MAX_SLAB_DOMAINS} slab domains")
    if PARTITION_DOMAIN in domains:
        raise ValueError(f"spatial domain name {PARTITION_DOMAIN!r} is reserved")
    slabs = {DEFAULT_DOMAIN: slab} if slab is not None else dict(domains)
    known = {*slabs, *(() if cls.partition_key is None else (PARTITION_DOMAIN,))}
    for name, module in modules.items():
        bound = module.module_type.spatial_domain
        if bound is not None and bound not in known:
            raise ValueError(
                f"module {name!r} binds spatial domain {bound!r}; the model "
                f"declares {sorted(known)}"
            )
    return ModelSpec(
        model_type=cls,
        modules=MappingProxyType(modules),
        required_modules=tuple(
            name for name, reference in references.items() if not reference.optional
        ),
        backend_requirements=_BACKEND_REQUIREMENTS.validate_python(
            cls.backend_requirements
        ),
        module_requirements=module_requirements,
        partition_key=_PARTITION_KEY.validate_python(cls.partition_key),
        partition_group=_PARTITION_GROUP.validate_python(cls.partition_group),
        grid_axes=_grid_axes(cls),
        slab=next(iter(slabs.values())) if len(slabs) == 1 else None,
        slabs=MappingProxyType(slabs),
        step_fields=StepFieldPlan(
            providers=providers,
            expressions=compile_step_field_expressions(
                cls.step_field_expressions, host_sources=frozenset(providers)
            ),
        ),
        kernel_fields=tuple(kernel_fields),
        authored_fields=tuple(
            name
            for name in cls.model_fields
            if name not in ModelDeclaration.model_fields
        ),
    )


def include_option_required_modules(cls: type[ModelDeclaration], data: Any) -> Any:
    """Open modules required by options declared ``on_missing="open"``."""

    if not isinstance(data, Mapping):
        return data
    values = dict(data)
    options_field = cls.model_fields["options"]
    raw_options = (
        values["options"] if "options" in values else field_default(options_field)
    )
    options = (
        raw_options
        if isinstance(raw_options, OptionsConfig)
        else TypeAdapter(options_field.annotation).validate_python(raw_options)
    )
    values["options"] = options
    opened_field = cls.model_fields["opened_modules"]
    opened = (
        values["opened_modules"]
        if "opened_modules" in values
        else field_default(opened_field)
    )
    if type(opened) is not tuple:
        return values
    module_specs = cls.spec().modules
    # Only on_missing="open" choices add modules; "error" choices are checked
    # with every other construction contract once the selection is final.
    required = {
        module
        for requirement in options.option_requirements()
        if requirement.on_missing == "open"
        for module in requirement.modules
    }
    pending = list(required)
    while pending:
        module_spec = module_specs.get(pending.pop())
        if module_spec is None:
            continue
        for dependency in module_spec.required_modules:
            if dependency not in required:
                required.add(dependency)
                pending.append(dependency)
    selected = list(opened)
    for module in module_specs:
        if module in required and module not in selected:
            selected.append(module)
    for module in sorted(required.difference(module_specs)):
        if module not in selected:
            selected.append(module)
    values["opened_modules"] = tuple(selected)
    return values


class OutputConfig(HydroForgeModel):
    """What a model writes and where; ``dir=None`` writes no file at all."""

    dir: Path | None = Field(
        default=None,
        strict=False,
        description=(
            "Output root directory. None creates no directory and writes no "
            "manifest, log, NetCDF output or checkpoint."
        ),
    )
    experiment: str = Field(
        default="experiment",
        description="Experiment directory name beneath dir",
    )
    variables: FrozenMapping[str, tuple[Out, ...]] = Field(
        default_factory=dict,
        description=(
            "Statistics outputs as {operation: [field, {alias: expression} or "
            "Out(name, expression=..., view=...)]}."
        ),
    )
    views: FrozenMapping[Identifier, OutputView | OutputUnion] = Field(
        default_factory=dict,
        description=(
            "Named spatial extents of outputs over global grid-axis indices "
            "(axis ranges, paired points, or their union with |), referenced "
            "by Out(..., view=name)."
        ),
    )
    statistics_plan: InstanceOf[StatisticsPlan] | None = Field(
        default=None,
        description=(
            "Optional temporal window policy for variables; omitted means "
            "every model step"
        ),
    )
    materialized: tuple[str, ...] = Field(
        default=(),
        description=(
            "Output-capable fields to keep resident for direct consumers "
            "without registering a statistics writer"
        ),
    )
    save_precision: Literal["float32", "float64"] | None = Field(
        default="float32",
        description=(
            "Floating-point precision used for persisted statistics; None "
            "preserves each statistics tensor's resolved precision."
        ),
    )
    save_kernels: bool = Field(
        default=False,
        description="Save effective generated statistics source under dir/experiment/generated_kernels",
    )
    workers: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        description=(
            "Number of workers for writing output files.  None resolves to 2, "
            "or to 0 for sink='adios2' and 1 for netcdf_layout='rank_bundle', "
            "which write through one engine or file per rank and accept at "
            "most one worker"
        ),
    )
    split_by_year: bool = Field(
        default=False,
        strict=True,
        description="Whether to split output files by year",
    )
    staging_dir: Literal["auto"] | Annotated[Path, Field(strict=False)] | None = Field(
        default=None,
        description=(
            "Node-local directory (e.g. /tmp) where each process appends its "
            "NetCDF output files without a sync per batch, publishing each "
            "into dir atomically at a year rollover and at close. 'auto' "
            "resolves automatically to the node's local tempdir when dir lies "
            "on a shared network filesystem (Lustre, NFS, GPFS, ...) and None "
            "on local disks. A new file still replaces an earlier run's file "
            "in dir, empty, when it is created. Checkpoints do not publish: "
            "until the next publish a file's rows exist only here, so a lost "
            "node or a crash loses them, and dir does not show a running year. "
            "It must hold a year of the process's output, or with "
            "split_by_year=False (nothing publishes before close) the whole "
            "run's; a full disk fails the run. None writes into dir directly; "
            "it has no effect with sink='memory', and the Zarr and ADIOS2 "
            "sinks reject it."
        ),
    )
    sink: Literal["netcdf", "zarr", "adios2", "memory"] = Field(
        default="netcdf",
        description=(
            "Statistics destination: NetCDF4 files ('netcdf'), Zarr v3 sharded "
            "stores ('zarr'), ADIOS2 BP5 rank stores ('adios2'), or results "
            "retained in memory for model.results ('memory')."
        ),
    )
    netcdf_layout: Literal["per_variable", "rank_bundle"] = Field(
        default="per_variable",
        description=(
            "NetCDF4 file layout: 'per_variable' writes one file per variable "
            "per rank; 'rank_bundle' packs all variables of one rank into a "
            "single grouped output_rank{r}[_{year}].nc file to cut Lustre "
            "metadata and fsync overhead."
        ),
    )
    zarr: ZarrOptions = Field(
        default_factory=ZarrOptions,
        description="Validated Zarr v3 storage options (requires sink='zarr' or checkpoint_format='zarr').",
    )
    adios2: Adios2Options = Field(
        default_factory=Adios2Options,
        description="Validated ADIOS2 BP5 storage options (requires sink='adios2' or checkpoint_format='adios2').",
    )
    checkpoint_format: Literal["netcdf", "zarr", "adios2"] | None = Field(
        default=None,
        description=(
            "Format for model.save_state() checkpoints. None follows sink when "
            "sink is a file backend ('netcdf', 'zarr', 'adios2'), or defaults "
            "to 'netcdf' when sink='memory'."
        ),
    )
    result_device: torch.device = Field(
        default=torch.device("cpu"),
        description='Device of in-memory results; requires sink="memory"',
    )
    max_pending_steps: int = Field(
        default=200,
        ge=1,
        strict=True,
        description="Maximum number of pending time steps for output buffering",
    )
    netcdf: FrozenMapping[str, Any] = Field(
        default_factory=default_netcdf_options,
        description=(
            "Additional validated keyword options passed to netCDF4 "
            "Dataset.createVariable for dynamic output variables."
        ),
    )
    checkpoint_netcdf: FrozenMapping[str, Any] = Field(
        default_factory=default_netcdf_options,
        description=(
            "Validated netCDF4 Dataset.createVariable options for model "
            "checkpoint variables."
        ),
    )

    @field_validator("dir", "staging_dir", mode="before")
    @classmethod
    def _reject_empty_dir(cls, value: Any, info: ValidationInfo) -> Any:
        """Keep lax path coercion without mapping ``""`` to the cwd."""

        if isinstance(value, str) and not value:
            raise ValueError(f"{info.field_name} must not be an empty string")
        if info.field_name == "staging_dir" and value == "auto":
            return "auto"
        return value

    @field_validator("experiment", mode="before")
    @classmethod
    def _validate_experiment(cls, value: Any) -> str:
        """Require one directory component beneath ``dir``."""

        return validate_safe_path_component(value, label="experiment")

    @field_validator("netcdf", "checkpoint_netcdf", mode="before")
    @classmethod
    def _validate_netcdf_options(cls, value):
        return normalize_netcdf_variable_options(value)

    @field_validator("variables", mode="before")
    @classmethod
    def _validate_variables(cls, value: Any):
        """Canonicalize the original user-facing statistics declaration."""

        # A mapping of lists, or the frozen mapping of tuples this field
        # stores, so a validated configuration can be passed on again.
        if not isinstance(value, Mapping):
            raise ValueError("variables must be a mapping")
        normalized: dict[str, tuple[Out, ...]] = {}
        for operation, items in value.items():
            if type(operation) is not str or not operation:
                raise ValueError(
                    "variables operation names must be non-empty exact strings"
                )
            canonical = operation.lower()
            if canonical != "static":
                canonical = parse_operation(canonical).spelling
            if canonical in normalized:
                raise ValueError(
                    f"variables contains duplicate normalized operation {canonical!r}"
                )
            if type(items) not in (list, tuple):
                raise ValueError(
                    f"variables[{operation!r}] must be an exact list or tuple"
                )
            compiled_items: list[Out] = []
            for item in items:
                if type(item) is str:
                    if not item:
                        raise ValueError("statistics field names must be non-empty")
                    compiled_items.append(Out(item))
                    continue
                if isinstance(item, Out):
                    output = item
                elif isinstance(item, Mapping) and len(item) == 1:
                    alias, expression = next(iter(item.items()))
                    if (
                        type(alias) is not str
                        or not alias
                        or type(expression) is not str
                        or not expression
                    ):
                        raise ValueError(
                            "statistics aliases and expressions must be "
                            "non-empty exact strings"
                        )
                    output = Out(alias, expression=expression)
                else:
                    raise ValueError(
                        "variables items must be field names, one-item "
                        "{alias: expression} dicts or Out(...)"
                    )
                if canonical == "static" and (
                    output.expression is not None or output.view is not None
                ):
                    raise ValueError("static output names a declared field only")
                if output.expression is not None:
                    parse_value_source(output.expression)
                compiled_items.append(output)
            normalized[canonical] = tuple(compiled_items)
        pairs = set()
        declared: dict[str, tuple[str | None, str | None]] = {}
        for operation, items in normalized.items():
            for item in items:
                if (item.name, operation) in pairs:
                    raise ValueError("variables must not repeat a field/operation")
                pairs.add((item.name, operation))
                if operation == "static":
                    continue
                # One variable has one expression and one view: alias a field
                # to output it under another view.
                if declared.setdefault(item.name, (item.expression, item.view)) != (
                    item.expression,
                    item.view,
                ):
                    raise ValueError(
                        f"statistics output {item.name!r} has conflicting "
                        "expressions or views"
                    )
        if normalized and not any(
            operation != "static" and items for operation, items in normalized.items()
        ):
            raise ValueError("variables requires at least one dynamic output")
        return normalized

    @property
    def effective_workers(self) -> int:
        """Resolved number of output workers (see ``workers``)."""

        if self.workers is not None:
            return self.workers
        if self.sink == "adios2":
            return 0
        if self.netcdf_layout == "rank_bundle":
            return 1
        return 2

    @property
    def effective_checkpoint_format(self) -> Literal["netcdf", "zarr", "adios2"]:
        """Resolved checkpoint container format."""

        if self.checkpoint_format is not None:
            return self.checkpoint_format
        if self.sink in {"netcdf", "zarr", "adios2"}:
            return self.sink
        return "netcdf"

    @model_validator(mode="after")
    def _validate_destination(self) -> Self:
        unknown = sorted(
            {
                item.view
                for items in self.variables.values()
                for item in items
                if item.view is not None and item.view not in self.views
            }
        )
        if unknown:
            raise ValueError(f"variables name undeclared views {unknown}")
        if self.save_kernels and self.dir is None:
            raise ValueError("save_kernels requires OutputConfig(dir=...)")
        if self.statistics_plan is not None and not self.variables:
            raise ValueError("statistics_plan requires non-empty variables")
        if self.sink != "memory" and "result_device" in self.model_fields_set:
            raise ValueError(
                'result_device applies only to OutputConfig(sink="memory")'
            )
        if self.sink != "netcdf" and self.netcdf_layout != "per_variable":
            raise ValueError(
                'netcdf_layout applies only to OutputConfig(sink="netcdf")'
            )
        if self.sink in {"zarr", "adios2"} and self.staging_dir is not None:
            raise ValueError('staging_dir applies only to OutputConfig(sink="netcdf")')
        if (
            self.sink != "zarr"
            and self.effective_checkpoint_format != "zarr"
            and self.zarr != ZarrOptions()
        ):
            raise ValueError(
                'zarr options require OutputConfig(sink="zarr") or '
                'checkpoint_format="zarr"'
            )
        if (
            self.sink != "adios2"
            and self.effective_checkpoint_format != "adios2"
            and self.adios2 != Adios2Options()
        ):
            raise ValueError(
                'adios2 options require OutputConfig(sink="adios2") or '
                'checkpoint_format="adios2"'
            )
        if self.effective_workers > 1 and (
            self.sink == "adios2" or self.netcdf_layout == "rank_bundle"
        ):
            raise ValueError(
                'OutputConfig(sink="adios2") and netcdf_layout="rank_bundle" '
                f"write one store per rank with workers=0 or 1; got {self.workers}"
            )
        if self.sink == "netcdf" and self.variables and self.dir is None:
            raise ValueError(
                "NetCDF statistics output requires OutputConfig(dir=...); "
                'use sink="memory" to retain results without files'
            )
        if (
            self.sink == "zarr"
            and self.variables
            and self.dir is None
            and self.zarr.store_url is None
        ):
            raise ValueError(
                "Zarr statistics output requires OutputConfig(dir=...) or "
                "zarr=ZarrOptions(store_url=...)"
            )
        if self.sink == "adios2" and self.variables and self.dir is None:
            raise ValueError(
                "ADIOS2 statistics output requires OutputConfig(dir=...); "
                'use sink="memory" to retain results without files'
            )
        return self


class ModelDeclaration(HydroForgeModel):
    """Framework fields and class-level declarations shared by every model.

    Validators here only normalize one declared value; everything resolved
    from several values or from the environment lives in the compiled plan.
    """

    model_config = ConfigDict(
        ignored_types=(_KernelField, ModuleReference),
    )

    backend_requirements: ClassVar[Mapping[str, BackendRequirement]] = MappingProxyType(
        {}
    )
    module_requirements: ClassVar[Mapping[str, ModuleRequirement]] = MappingProxyType(
        {}
    )
    partition_key: ClassVar[str | None] = None
    partition_group: ClassVar[str] = "group_id"
    slab_axis: ClassVar[SlabAxis | None] = None
    """Row-slab decomposition of one structured-grid axis over the spatial
    ranks (:class:`~hydroforge.contracts.slab.SlabAxis`); a staggered axis of
    it is a ``grid_axes`` entry that ``staggers`` the cell axis."""
    spatial_domains: ClassVar[Mapping[str, SlabAxis]] = MappingProxyType({})
    """Named slab decompositions of different grid axes, over the same spatial
    ranks. A field belongs to the domain whose axis its shape names; a module
    may declare ``spatial_domain`` to have that checked. Replaces ``slab_axis``
    and may accompany a ``partition_key``."""
    grid_axes: ClassVar[Mapping[str, GridAxis]] = MappingProxyType({})
    """Names of symbolic dimensions as grid axes (``{"num_i": GridAxis(name=
    "west_east")}``); outputs name their dimensions and views select by them.
    Undeclared symbols name themselves (see :mod:`hydroforge.contracts.views`).
    """
    step_field_providers: ClassVar[Mapping[str, StepFieldProvider]] = MappingProxyType(
        {}
    )
    step_field_expressions: ClassVar[Mapping[str, str]] = MappingProxyType({})

    input_proxy: InstanceOf[InputProxy] = Field(
        description="InputProxy object containing model data",
    )
    opened_modules: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Ordered tuple of active modules",
    )
    options: OptionsConfig = Field(
        default_factory=OptionsConfig,
        description="Immutable typed model options and constants",
    )
    device: torch.device = Field(
        default=torch.device("cpu"),
        description="Device for tensors (e.g., 'cuda:0', 'xpu:0', 'cpu')",
    )
    precision: PrecisionTier = Field(
        default="float32",
        description=(
            "Compute tier: elements of float tensors (float64, float32, "
            "bfloat16, float16), or tf32: float32 elements whose torch matrix "
            "products and convolutions run on TF32 (see "
            "hydroforge.contracts.precision)"
        ),
    )
    storage_precision: StorageTier | None = Field(
        default=None,
        description=(
            "Storage tier: elements of hpfloat tensors, at least as precise as "
            "the compute tier. Omitted, mixed_precision decides"
        ),
    )
    metal_emulation: Literal["auto", "native", "float32x2"] = Field(
        default="auto",
        description="Metal hpfloat representation; auto selects float32x2 for Metal mixed precision",
    )
    mixed_precision: bool | None = Field(
        default=None,
        strict=True,
        description=(
            "Enable mixed precision for hpfloat (storage) tensors.\n"
            "When True, hpfloat tensors are promoted one level above the compute tier:\n"
            "  16-bit → float32, float32/tf32 → float64, float64 → float64.\n"
            "With storage_precision it may be omitted, or must agree with it.\n"
            "If omitted, uses the model's backend-specific default when declared; "
            "otherwise defaults to enabled for CUDA/ROCm and for XPU "
            "Triton devices that report FP64 support; it is disabled for "
            "other backends and XPU devices without FP64."
        ),
    )
    event_sink: EventSink = Field(
        default_factory=ConsoleEventSink,
        description="Structured lifecycle/progress event destination",
    )
    progress: bool = Field(
        default=True,
        strict=True,
        description=(
            "Emit a step.completed progress event after managed steps; False "
            "for drivers that step many times per output (training loops)"
        ),
    )
    simulation_schedule: InstanceOf[SimulationSchedule] | None = Field(
        default=None,
        description="Runtime-owned model call schedule and calendar contract",
    )
    initial_time: datetime | cftime.datetime | None = Field(
        default=None,
        description=(
            "Initial runtime clock when no simulation schedule is supplied; "
            "a cftime date also selects the calendar"
        ),
    )
    parameter_changes: tuple[InstanceOf[ParameterChange], ...] = Field(
        default=(),
        description="Complete immutable scheduled parameter declarations",
    )
    ensemble_size: int | None = Field(
        default=None,
        ge=2,
        strict=True,
        description="Number of parallel simulations (ensemble members)",
    )
    ensemble_forcing_fields: FrozenMapping[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description=(
            "Construction-time member-batched forcing fields grouped by module; "
            "unlisted forcing fields remain shared"
        ),
    )
    execution_mode: Literal["auto", "eager"] = Field(
        default="auto",
        description=(
            "Execution scheduling policy. 'auto' selects the cached native "
            "capture supported by the active device and allowed by the "
            "model's backend requirement. CUDA conditional graphs require a "
            "native CUDA build with CUDA >= 12.4; ROCm/HIP uses the eager "
            "fallback. 'eager' keeps every launch directly observable for "
            "differentiation and debugging."
        ),
    )
    block_size: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        strict=True,
        description=(
            "Global GPU block-size override. None selects the model's "
            "backend default or, without one, each kernel's backend default."
        ),
    )
    parallel: InstanceOf[EnsembleParallel] | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Live ensemble process mesh; requires ensemble_size",
    )
    output: OutputConfig = Field(
        default_factory=OutputConfig,
        description="Statistics, checkpoint and output-file configuration",
    )
    partition_imbalance: float | None = Field(
        default=0.05,
        ge=0,
        description=(
            "Fraction by which a rank's partition-key rows may exceed the mean "
            "of all ranks before partition groups are cut along their references (only when "
            "the model exchanges the halo); None keeps every group whole"
        ),
    )
    strict_options: bool = Field(
        default=False,
        strict=True,
        description=(
            "Reject, instead of warning about, options that differ from their "
            "defaults while their relevant_when condition is false"
        ),
    )

    # The compiled plan and the runtime that owns every materialized resource.
    _plan: Any = PrivateAttr()
    _runtime: Any = PrivateAttr()

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        setattr(cls, _SPEC, _model_spec(cls))

    @classmethod
    def spec(cls) -> ModelSpec:
        """Return the frozen declaration of this model class."""

        spec = cls.__dict__.get(_SPEC)
        if spec is None:
            spec = _model_spec(cls)
            setattr(cls, _SPEC, spec)
        return spec

    @model_validator(mode="before")
    @classmethod
    def _include_option_required_modules(cls, data: Any) -> Any:
        return include_option_required_modules(cls, data)

    @field_validator("opened_modules", mode="before")
    @classmethod
    def _validate_modules(cls, value: Any) -> tuple[str, ...]:
        """Require an exact, complete and conflict-free module selection."""

        if type(value) is not tuple:
            raise ValueError("opened_modules must be an exact tuple")
        if any(type(module) is not str or not module for module in value):
            raise ValueError("opened_modules must contain non-empty exact strings")
        if not value:
            raise ValueError(
                "No modules opened. Please specify at least one module in "
                "opened_modules."
            )
        if len(value) != len(set(value)):
            raise ValueError("opened_modules must not contain duplicates")
        model_spec = cls.spec()
        modules = model_spec.modules
        for module in value:
            if module not in modules:
                raise ValueError(
                    f"Invalid module name: {module}. Available modules: {list(modules)}"
                )
        missing_model_modules = [
            name for name in model_spec.required_modules if name not in value
        ]
        if missing_model_modules:
            raise ValueError(
                "Missing required model modules in opened_modules: "
                f"{missing_model_modules}. Available modules: {value}"
            )
        for module in value:
            module_spec = modules[module]
            for name, reference in module_spec.references.items():
                if name in value:
                    reference.validate_type(modules[name].module_type)
            unknown_references = sorted(
                {
                    reference
                    for reference in module_spec.references
                    if reference not in modules
                }
            )
            if unknown_references:
                raise ValueError(
                    f"Module '{module}' declares references to unknown modules: "
                    f"{unknown_references}. Available modules: {list(modules)}"
                )
            required = module_spec.required_modules
            missing_deps = [dep for dep in required if dep not in value]
            if missing_deps:
                raise ValueError(
                    f"Module '{module}' has missing required modules in "
                    f"opened_modules: {missing_deps}. Required modules: "
                    f"{required}. Available modules: {value}"
                )
            check_module_conflicts(module, module_spec.conflicts, value)
        return value

    @field_validator("ensemble_forcing_fields", mode="before")
    @classmethod
    def _validate_ensemble_forcing_declaration(cls, value: Any):
        if not isinstance(value, Mapping):
            raise ValueError("ensemble_forcing_fields must be a mapping")
        normalized: dict[str, tuple[str, ...]] = {}
        for module_name, field_names in value.items():
            if type(module_name) is not str or not module_name:
                raise ValueError(
                    "ensemble_forcing_fields module names must be non-empty strings"
                )
            if type(field_names) is not tuple:
                raise ValueError(
                    f"ensemble_forcing_fields[{module_name!r}] must be an exact tuple"
                )
            if any(
                type(field_name) is not str or not field_name
                for field_name in field_names
            ):
                raise ValueError(
                    f"ensemble_forcing_fields[{module_name!r}] must contain "
                    "non-empty strings"
                )
            if len(field_names) != len(set(field_names)):
                raise ValueError(
                    f"ensemble_forcing_fields[{module_name!r}] contains duplicates"
                )
            normalized[module_name] = field_names
        return normalized
