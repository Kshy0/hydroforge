# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Output stage: statistics declaration, windows and the output directory."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import torch

from hydroforge.compiler.fields import (
    FieldEntry,
    FieldNameResolver,
    FieldPlan,
    source_dependencies,
)
from hydroforge.compiler.partition import bare, coordinate_identity, coordinate_index
from hydroforge.compiler.selection import Selection
from hydroforge.compiler.slab import slab_tokens
from hydroforge.contracts.fields import concrete_tensor_dtype
from hydroforge.contracts.slab import CELL, INTERIOR
from hydroforge.contracts.views import OutputUnion, OutputView
from hydroforge.contracts.windows import EveryStep, StatisticsOutput, StatisticsPlan
from hydroforge.core.arrays import torch_to_numpy_dtype
from hydroforge.core.expr import (
    ExpressionSource,
    Reduction,
    ScatterSource,
    TensorSource,
    ValueSource,
    bind_options,
    parse_operation,
    parse_value_source,
    validate_expression_constants,
)
from hydroforge.core.graph import dependency_order
from hydroforge.core.naming import sanitize_symbol
from hydroforge.io.netcdf.encoding import netcdf_dtype_encoding
from hydroforge.io.netcdf.encoding import saved_dtype as saved_dtype_of
from hydroforge.io.netcdf.options import prepare_netcdf_variable_options
from hydroforge.statistics.ir import StatisticsDeclaration, StatisticsProgram
from hydroforge.statistics.local_windows import local_window_plan
from hydroforge.statistics.phases import RESERVED_CONTROLS
from hydroforge.statistics.point_clock import PointClockTimeline
from hydroforge.statistics.storage import StoragePlan, variable_slots
from hydroforge.statistics.windows import (
    bind_statistics_plan_schedule,
    validate_statistics_window_schedule,
)

if TYPE_CHECKING:
    from hydroforge.declare.model import ModelDeclaration, OutputConfig

_SAVE_DTYPES = MappingProxyType({"float32": torch.float32, "float64": torch.float64})


@dataclass(frozen=True, slots=True)
class OutputPlan:
    """Resolved output of one model: directory, windows and statistics program.

    ``directory`` is ``None`` exactly when the model writes no file.
    ``windows`` is bound to the simulation schedule and is ``None`` exactly
    when the model declares no statistics.
    """

    config: OutputConfig
    directory: Path | None
    windows: StatisticsPlan | None
    outputs: tuple[StatisticsOutput, ...]
    declaration: StatisticsDeclaration | None
    save_dtype: torch.dtype | None


class StatisticsDeclarationCompiler:
    """Compile fields, expressions, operations and output storage without I/O."""

    def __init__(
        self,
        selection: Selection,
        fields: FieldPlan,
        config: OutputConfig,
    ) -> None:
        self.selection = selection
        self.field_plan = fields
        self.config = config
        self._parsed_sources: dict[str, ValueSource] = {}
        # Built once: schema_identity resolves coordinates per dependency.
        self.coordinate_index = coordinate_index(fields.entries.values())

    def parse_source(self, expression: str) -> ValueSource:
        source = self._parsed_sources.get(expression)
        if source is None:
            source = parse_value_source(expression, self.known)
            # Option constants hold this model's values from here on.
            value = self.selection.options.value
            if isinstance(source, ExpressionSource):
                source = ExpressionSource(bind_options(source.expression, value))
            elif isinstance(source, ScatterSource):
                source = ScatterSource(
                    source.reduction, bind_options(source.value, value), source.index
                )
            self._parsed_sources[expression] = source
        return source

    def active_declared_field(self, name: str) -> bool:
        field = self.fields.get(name)
        return field is not None and field.active

    def metadata(self, name: str) -> tuple[Any, ...]:
        tensor = self.fields[name].tensor
        coordinate = bare(tensor.dim_coords)
        return (
            tuple(
                bare(dimension) if isinstance(dimension, str) else dimension
                for dimension in tensor.shape
            ),
            tensor.output,
            coordinate,
            tensor.dtype,
            tensor.category,
        )

    def schema_identity(self, name: str) -> tuple[tuple[Any, ...], str | None]:
        entry = self.fields[name]
        return (
            tuple(
                bare(token) if isinstance(token, str) else token
                for token in entry.tensor.shape
            ),
            None
            if entry.tensor.dim_coords is None
            else coordinate_identity(
                entry.tensor.dim_coords, index=self.coordinate_index
            ),
        )

    def validate_expression(
        self,
        *,
        name: str,
        expression: str,
        target_metadata: tuple[Any, ...] | None,
        allow_scatter: bool,
    ) -> tuple[Any, ...]:
        source = self.parse_source(expression)
        if isinstance(source, ScatterSource) and (not allow_scatter):
            raise ValueError(
                "ad-hoc scatter statistics must be declared as a computed tensor field"
            )
        views = (
            source.value.views
            if isinstance(source, ScatterSource)
            else source.expression.views
            if isinstance(source, ExpressionSource)
            else ()
        )
        if views:
            return self.validate_views(name, source, target_metadata)
        names = (
            source.value.dependencies
            if isinstance(source, ScatterSource)
            else source_dependencies(source)
        )
        if not names:
            raise ValueError(f"statistics expression {name!r} has no field dependency")
        forcing_dependencies = tuple(
            dependency
            for dependency in names
            if self.metadata(dependency)[4] == "forcing"
        )
        if forcing_dependencies:
            raise ValueError(
                f"statistics expression {name!r} depends on forcing fields {forcing_dependencies}; forcing layout is run-specific and cannot define persistent output storage"
            )
        reference_name = next(
            (
                dependency
                for dependency in names
                if self.metadata(dependency)[3] != "bool"
            ),
            names[0],
        )
        reference = self.metadata(reference_name)
        definite_ensemble_layouts: set[str] = set()
        for dependency in names:
            observed = self.metadata(dependency)
            incompatible = self.schema_identity(dependency) != self.schema_identity(
                reference_name
            ) or (observed[3] != "bool" and observed[3] != reference[3])
            if incompatible:
                raise ValueError(
                    f"statistics expression {name!r} mixes incompatible field metadata: {reference_name!r} has {reference}, but {dependency!r} has {observed}"
                )
            if self.selection.ensemble_size is not None:
                if observed[4] in {"state", "init_state"}:
                    definite_ensemble_layouts.add("batched")
                elif observed[4] in {"topology", "shared_state"}:
                    definite_ensemble_layouts.add("shared")
        if len(definite_ensemble_layouts) > 1:
            raise ValueError(
                f"statistics expression {name!r} mixes shared and member-batched fields"
            )
        coordinates = {
            self.schema_identity(dependency)[1]
            for dependency in names
            if self.schema_identity(dependency)[1] is not None
        }
        if len(coordinates) > 1:
            raise ValueError(
                f"statistics expression {name!r} mixes coordinate axes {sorted(coordinates)}"
            )
        target = None if target_metadata is None else self.schema_identity(name)[1]
        if (
            not isinstance(source, ScatterSource)
            and coordinates
            and (target is not None)
            and (target not in coordinates)
        ):
            raise ValueError(
                f"statistics field {name!r} declares dim_coords={target!r}, but its expression uses {next(iter(coordinates))!r}"
            )
        if target_metadata is not None:
            # A scatter declares its target domain; an expression its operands'.
            declared = self.schema_identity(name)[0]
            if isinstance(source, ScatterSource) and len(declared) != 1:
                raise ValueError(
                    f"scatter statistics field {name!r} declares shape {declared}; "
                    "a scatter target must be one-dimensional"
                )
            if (
                not isinstance(source, ScatterSource)
                and declared != self.schema_identity(reference_name)[0]
            ):
                raise ValueError(
                    f"statistics field {name!r} declares shape {declared}, but its "
                    f"expression has shape {reference[0]}"
                )
        if len(reference[0]) < 1:
            raise ValueError(
                f"statistics expression {name!r} must have at least one logical dimension"
            )
        shared_categories = {
            self.metadata(dependency)[4]
            for dependency in names
            if self.metadata(dependency)[4] in {"topology", "shared_state"}
        }
        if self.selection.ensemble_size is not None and shared_categories:
            raise ValueError(
                f"dynamic statistics expression {name!r} uses shared field categories {sorted(shared_categories)!r} in a multi-member model"
            )
        if isinstance(source, ScatterSource):
            index_tensor = self.fields[source.index].tensor
            index_coordinate = self.schema_identity(source.index)[1]
            if coordinates and index_coordinate not in coordinates:
                raise ValueError(
                    f"statistics scatter index {source.index!r} uses coordinate {index_coordinate!r}, but its values use {next(iter(coordinates))!r}"
                )
            if (
                len(index_tensor.shape) != 1
                or index_tensor.dtype not in {"idx", "int"}
                or index_tensor.category != "topology"
            ):
                raise ValueError(
                    f"statistics scatter index {source.index!r} must be a shared one-dimensional topology integer field"
                )
            if len(reference[0]) != 1:
                raise ValueError(
                    f"statistics scatter value {name!r} must be one-dimensional"
                )
            target_field = self.fields.get(name)
            target_tensor = None if target_field is None else target_field.tensor
            target_coord = None if target_tensor is None else target_tensor.dim_coords
            bare_target = bare(target_coord)
            if (
                target_tensor is None
                or target_tensor.output != "auto"
                or bare_target not in self.selection_targets
            ):
                raise ValueError(
                    f"scatter statistics field {name!r} requires an output selection on its declared coordinate"
                )
        value_expression = (
            source.value
            if isinstance(source, ScatterSource)
            else source.expression
            if isinstance(source, ExpressionSource)
            else None
        )
        if value_expression is not None:
            validate_expression_constants(
                name,
                value_expression,
                concrete_tensor_dtype(
                    reference[3] if target_metadata is None else target_metadata[3],
                    self.selection.precisions.field_dtype,
                    self.selection.precisions.storage_dtype,
                ),
            )
        return reference if target_metadata is None else target_metadata

    def validate_views(
        self,
        name: str,
        source: ValueSource,
        target_metadata: tuple[Any, ...] | None,
    ) -> tuple[Any, ...]:
        """Check an expression reading fields through slices or ``take``.

        Its dimensions are those of the computed field declaring it: a field
        read as it is has that shape; a slice keeps each axis it does not
        cut and maps each axis it cuts to the declared one (the extent is
        checked when the model is built); ``take(field, index)`` has the
        shape of ``index``, a ``grid_index`` table over the field's grid.
        The slab axis is cut over ranks, so a slice may cut it only as
        ``[1:-1]`` onto its interior axis, whose rows every rank holds whole;
        entities a ``take`` samples are each rank's own (see
        :class:`~hydroforge.contracts.SlabAxis`).
        """

        if isinstance(source, ScatterSource) or target_metadata is None:
            raise ValueError(
                f"statistics expression {name!r} slices or samples fields; "
                "declare it as a computed_tensor_field(expr=...) whose shape "
                "names the dimensions they produce (not a scatter or alias)"
            )
        expression = cast(ExpressionSource, source).expression
        target = self.schema_identity(name)[0]
        if self.fields[name].tensor.dim_coords is not None:
            raise ValueError(
                f"statistics field {name!r} slices or samples fields and cannot "
                "declare dim_coords"
            )
        forcing = [
            dependency
            for dependency in expression.dependencies
            if self.metadata(dependency)[4] == "forcing"
        ]
        if forcing:
            raise ValueError(
                f"statistics expression {name!r} depends on forcing fields {forcing}"
            )
        values = [*expression.operands, *(view.field for view in expression.views)]
        dtypes = {
            self.metadata(value)[3]
            for value in values
            if self.metadata(value)[3] != "bool"
        }
        if len(dtypes) > 1:
            raise ValueError(
                f"statistics expression {name!r} mixes field dtypes {sorted(dtypes)}"
            )
        shared = [
            value
            for value in values
            if self.metadata(value)[4] in {"topology", "shared_state"}
        ]
        if self.selection.ensemble_size is not None and shared:
            raise ValueError(
                f"dynamic statistics expression {name!r} uses shared fields "
                f"{shared} in a multi-member model"
            )
        for operand in expression.operands:
            if self.schema_identity(operand)[0] != target:
                raise ValueError(
                    f"statistics expression {name!r} reads {operand!r} at its own "
                    f"elements, so {operand!r} must have its shape {target}"
                )
        slabs = self.selection.spec.slabs
        tokens: dict[str, str] = {}
        for declared in slabs.values():
            tokens.update(slab_tokens(declared, self.selection.spec.grid_axes))
        interior = tuple(
            axis for declared in slabs.values() for axis in declared.interior
        )
        for view in expression.views:
            field = self.fields[view.field].tensor
            if field.category == "virtual" and field.expression:
                raise ValueError(
                    f"{view.key} in {name!r} reads an expression field; slices "
                    "and take() read stored fields"
                )
            shape = self.schema_identity(view.field)[0]
            if view.index is not None:
                index = self.fields[view.index].tensor
                grid = tuple(bare(item) for item in index.grid_index)
                if grid != shape:
                    raise ValueError(
                        f"{view.key} in {name!r}: {view.index!r} must locate "
                        f"entities on the grid {shape} of {view.field!r} "
                        f"(TensorField(grid_index=...)), not {grid or 'none'}"
                    )
                if target != (bare(index.shape[0]),):
                    raise ValueError(
                        f"{view.key} has the shape {(bare(index.shape[0]),)} of "
                        f"{view.index!r}, but {name!r} declares {target}"
                    )
                continue
            if len(shape) != len(target) or len(view.slices) > len(shape):
                raise ValueError(
                    f"{view.key} in {name!r} slices a field of shape {shape} "
                    f"into the declared shape {target}; a slice keeps the rank"
                )
            for axis, (have, want) in enumerate(zip(shape, target, strict=True)):
                cut = axis < len(view.slices) and view.slices[axis] != (None, None, 1)
                if cut and axis == 0 and field.dim_coords is not None:
                    raise ValueError(
                        f"{view.key} in {name!r} slices rows identified by "
                        "coordinate IDs; select them by ID instead"
                    )
                if have in tokens or want in tokens:
                    onto_interior = (
                        cut
                        and tokens.get(have) == CELL
                        and tokens.get(want) == INTERIOR
                        and view.slices[axis] == (1, -1, 1)
                    )
                    if (not cut and have == want) or onto_interior:
                        continue
                    raise ValueError(
                        f"{view.key} in {name!r}: the slab axis is cut over "
                        "ranks, so a slice may cut it only as [1:-1] onto its "
                        f"interior axis {interior}, not {have!r} "
                        f"onto {want!r}"
                    )
                if not cut and have != want:
                    raise ValueError(
                        f"axis {axis} of {view.key} is {have!r}, but {name!r} "
                        f"declares {want!r}"
                    )
        validate_expression_constants(
            name,
            expression,
            concrete_tensor_dtype(
                target_metadata[3],
                self.selection.precisions.field_dtype,
                self.selection.precisions.storage_dtype,
            ),
        )
        return target_metadata

    def compile_operation(
        self, output_name: str, operation: str, field_metadata: tuple[Any, ...]
    ) -> Any:
        parsed = parse_operation(operation)
        _shape, _output, _coordinate, dtype, _category = field_metadata
        if dtype not in {"float", "hpfloat"}:
            unsupported = (
                parsed.inner is None
                and parsed.outer in {Reduction.MEAN, Reduction.SUM}
                or (
                    parsed.inner is not None
                    and (
                        parsed.inner
                        in {Reduction.MEAN, Reduction.SUM, Reduction.MAX, Reduction.MIN}
                        or parsed.outer in {Reduction.MEAN, Reduction.SUM}
                        or parsed.k > 1
                    )
                )
            )
            if unsupported:
                raise ValueError(
                    f"statistics operation {operation!r} for non-floating field {output_name!r} is unsupported"
                )
        return parsed

    def compile_output_options(
        self,
        output_name: str,
        field_metadata: tuple[Any, ...],
        *,
        stores_index: bool = False,
    ) -> Mapping[str, Any]:
        shape, _output, _coordinate, dtype, category = field_metadata
        batched = bool(
            self.selection.ensemble_size is not None
            and category in {"state", "init_state"}
        )
        expected_rank = 1 + len(shape) + int(batched)
        dynamic_ensemble_rank = (
            self.selection.ensemble_size is not None
            and category not in {"state", "init_state", "topology", "shared_state"}
        )
        if self.config.sink == "zarr":
            for option in ("chunks", "shards"):
                extents = getattr(self.config.zarr, option)
                if extents is None:
                    continue
                if dynamic_ensemble_rank:
                    raise ValueError(
                        f"Zarr {option} for statistics output {output_name!r} cannot be fixed because its member batching depends on materialized parameter/expression storage"
                    )
                if len(extents) != expected_rank:
                    raise ValueError(
                        f"Zarr {option} for statistics output {output_name!r} have "
                        f"rank {len(extents)}, expected {expected_rank}"
                    )
            return MappingProxyType({})
        if self.config.sink == "adios2":
            return MappingProxyType({})
        netcdf_options = self.config.netcdf
        chunks = netcdf_options.get("chunksizes")
        if (
            chunks is not None
            and self.selection.ensemble_size is not None
            and (category in {"param", "derived_param", "virtual"})
        ):
            raise ValueError(
                f"NetCDF chunksizes for statistics output {output_name!r} cannot be fixed because its member batching depends on materialized parameter/expression storage"
            )
        dimensions = tuple(f"axis_{index}" for index in range(expected_rank))
        tensor_dtype = (
            torch.int64
            if stores_index
            else concrete_tensor_dtype(
                dtype,
                self.selection.precisions.field_dtype,
                self.selection.precisions.storage_dtype,
            )
        )
        precision = self.config.save_precision
        saved_dtype = saved_dtype_of(
            tensor_dtype, None if not precision else _SAVE_DTYPES[precision]
        )
        storage_dtype, logical_dtype = netcdf_dtype_encoding(
            torch_to_numpy_dtype(saved_dtype)
        )
        options = prepare_netcdf_variable_options(
            netcdf_options,
            dtype=storage_dtype,
            dimensions=dimensions,
            name=output_name,
            logical_dtype=logical_dtype,
        )
        return MappingProxyType(dict(options))

    def resolve_declared_source(self, name: str) -> Any:
        existing = self.compiled_sources.get(name)
        if existing is not None:
            return existing
        tensor = self.fields[name].tensor
        expression = (
            tensor.expression
            if tensor.category == "virtual" and tensor.expression
            else None
        )
        source = (
            TensorSource(name) if expression is None else self.parse_source(expression)
        )
        if expression is not None:
            self.validate_expression(
                name=name,
                expression=expression,
                target_metadata=self.metadata(name),
                allow_scatter=True,
            )
        self.compiled_sources[name] = source
        self.resolve_value_dependencies(source)
        return source

    def resolve_value_dependencies(self, source: ValueSource) -> None:
        """Materialize virtual value dependencies; scatter indices are topology."""
        source_dependencies = (
            source.value.dependencies
            if isinstance(source, ScatterSource)
            else source.expression.dependencies
            if isinstance(source, ExpressionSource)
            else ()
        )
        for dependency in source_dependencies:
            dependency_tensor = self.fields[dependency].tensor
            if dependency_tensor.category == "virtual" and dependency_tensor.expression:
                self.resolve_declared_source(dependency)

    def axis_names(self, metadata: tuple[Any, ...]) -> tuple[str, ...]:
        """Name every logical axis (see :mod:`hydroforge.contracts.views`)."""

        shape, _output, coordinate, _dtype, _category = metadata
        grid_axes = self.selection.spec.grid_axes
        names = []
        for position, token in enumerate(shape):
            if position == 0 and coordinate:
                names.append(coordinate)
            elif isinstance(token, str):
                axis = grid_axes.get(token)
                names.append(token if axis is None else axis.name)
            else:
                names.append(f"dim_{position}")
        return tuple(names)

    def compile_view(self, output: StatisticsOutput, metadata: tuple[Any, ...]) -> None:
        """Check one output's view against its axes; one view per variable."""

        axes = self.axis_names(metadata)
        self.variable_axes[output.name] = axes
        if output.view is None:
            return
        view = self.config.views[output.view]
        coordinate = metadata[2]
        points = view.axes if isinstance(view, OutputUnion) else tuple(view.points)
        if points:
            if coordinate or set(points) != set(axes):
                raise ValueError(
                    f"point view {output.view!r} must name every grid axis {axes} "
                    "and cannot select coordinate rows"
                )
            self.variable_views[output.name] = view
            return
        if coordinate and coordinate in view.axes:
            raise ValueError(
                f"view {output.view!r} selects coordinate {coordinate!r} by index; "
                "select coordinate rows by ID through its SelectionField"
            )
        staggered = {
            axis.name: axis.staggers for axis in self.selection.spec.grid_axes.values()
        }
        if not any(
            axis in view.axes or staggered.get(axis) in view.axes for axis in axes
        ):
            raise ValueError(
                f"view {output.view!r} selects none of the axes {axes} of "
                f"statistics output {output.name!r}"
            )
        self.variable_views[output.name] = view

    def compile_dynamic_output(
        self, output: StatisticsOutput, metadata: tuple[Any, ...]
    ) -> None:
        self.compile_view(output, metadata)
        key = (output.name, output.operation)
        operation = self.compile_operation(output.name, output.operation, metadata)
        self.compiled_operations[key] = operation
        self.compiled_output_metadata[key] = metadata
        name = f"{output.name}_{output.operation}"
        view = self.variable_views.get(output.name)
        saved_metadata = (
            ((view.point_dimension,), *metadata[1:])
            if view is not None and (isinstance(view, OutputUnion) or view.points)
            else metadata
        )
        self.compiled_netcdf_options[name] = self.compile_output_options(
            name, saved_metadata, stores_index=operation.stores_index
        )

    def collect_fields(self) -> None:
        # OutputConfig already rejected repeated field/operation pairs,
        # conflicting alias expressions and declarations without a dynamic
        # output; only the canonical output records are built here.
        self.outputs: list[StatisticsOutput] = []
        for operation, items in self.config.variables.items():
            for item in items:
                self.outputs.append(
                    StatisticsOutput(
                        name=item.name,
                        operation=operation,
                        expression=item.expression,
                        view=item.view,
                    )
                )
        # Inactive output-only fields stay visible so an alias can shadow them.
        field_names: FieldNameResolver[FieldEntry] = FieldNameResolver()
        for entry in self.field_plan.entries.values():
            if entry.active or entry.tensor.output_only:
                field_names.install(
                    entry.module,
                    entry.name,
                    entry,
                    expression_virtual=entry.expression_virtual,
                )
        self.fields = field_names.entries
        self.known = set(self.fields)
        self.selection_targets = {
            bare(field.tensor.selects)
            for field in self.fields.values()
            if field.tensor.selects
        }

    def compile_outputs(self) -> None:
        self.compiled_operations: dict[tuple[str, str], Any] = {}
        self.compiled_output_metadata: dict[tuple[str, str], tuple[Any, ...]] = {}
        self.compiled_netcdf_options: dict[str, Mapping[str, Any]] = {}
        self.variable_axes: dict[str, tuple[str, ...]] = {}
        self.variable_views: dict[str, OutputView] = {}
        for output in self.outputs:
            if output.operation == "static":
                operation = None
            else:
                operation = output.operation
            if output.expression is not None and (
                not self.active_declared_field(output.name)
                or self.fields[output.name].tensor.output == "disabled"
            ):
                if (field := self.fields.get(output.name)) is not None and not (
                    field.tensor.depends_on
                    or field.tensor.required_by
                    or field.tensor.output_only
                ):
                    raise ValueError(
                        f"statistics alias {output.name!r} shadows an unconditional model field"
                    )
                expression_metadata = self.validate_expression(
                    name=output.name,
                    expression=output.expression,
                    target_metadata=None,
                    allow_scatter=False,
                )
                self.compile_dynamic_output(output, expression_metadata)
                continue
            field = self.fields.get(output.name)
            if field is None:
                raise ValueError(
                    f"statistics output {output.name!r} is unknown, ambiguous, or inactive"
                )
            tensor = field.tensor
            if output.expression is not None and (
                not (tensor.depends_on or tensor.required_by or tensor.output_only)
            ):
                raise ValueError(
                    f"statistics alias {output.name!r} shadows an unconditional model field"
                )
            if tensor.output == "disabled" and output.expression is None:
                raise ValueError(
                    f"statistics field {output.name!r} is disabled for output"
                )
            if output.operation == "static" and (
                len(tensor.shape) != 1 or tensor.dim_coords is None
            ):
                raise ValueError(
                    f"static statistics field {output.name!r} must be one-dimensional and declare dim_coords"
                )
            if output.operation != "static" and tensor.category not in {
                "state",
                "shared_state",
                "init_state",
                "param",
                "virtual",
            }:
                raise ValueError(
                    f"statistics field {output.name!r} has unsupported category {tensor.category!r}"
                )
            if output.operation != "static" and (not tensor.shape):
                raise ValueError(
                    f"statistics field {output.name!r} must have at least one logical dimension"
                )
            if (
                output.operation != "static"
                and self.selection.ensemble_size is not None
                and (tensor.category in {"topology", "shared_state"})
            ):
                raise ValueError(
                    f"dynamic statistics field {output.name!r} is shared in a multi-member model"
                )
            if operation is not None:
                self.compile_dynamic_output(output, self.metadata(output.name))

    def validate_dependencies(self) -> None:
        self.virtual_graph: dict[str, tuple[str, ...]] = {}
        inactive = {
            name
            for module, spec in self.selection.spec.modules.items()
            for field in (*spec.fields, *spec.reference_indices)
            for name in (field, f"{module}.{field}")
        }
        inactive.difference_update(self.known)
        for name, field in self.fields.items():
            tensor = field.tensor
            if tensor.category != "virtual" or not tensor.expression:
                continue
            # An output activates the fields it reads; a virtual field that no
            # output reads may depend on one this specialization leaves out.
            reads = source_dependencies(parse_value_source(tensor.expression, None))
            if not inactive.isdisjoint(reads):
                continue
            self.virtual_graph[name] = source_dependencies(
                self.parse_source(tensor.expression)
            )
        graph = self.virtual_graph
        dependency_order(
            graph,
            lambda name: (item for item in graph.get(name, ()) if item in graph),
            cycle_message=lambda cycle: (
                f"cyclic statistics dependency involving {cycle[0]!r}"
            ),
        )

    def compile_program(self) -> StatisticsDeclaration:
        self.grouped_operations: dict[str, list[Any]] = {}
        self.compiled_sources: dict[str, Any] = {}
        self.kernel_inputs: set[str] = set()
        self.safe_outputs: dict[str, tuple[str, str]] = {}
        self.generated_output_names: set[str] = set()
        for output in self.outputs:
            if output.operation == "static":
                continue
            self.grouped_operations.setdefault(output.name, []).append(
                self.compiled_operations[output.name, output.operation]
            )
            if output.expression is None or (
                self.active_declared_field(output.name)
                and self.fields[output.name].tensor.output != "disabled"
            ):
                source = self.resolve_declared_source(output.name)
            else:
                source = self.parse_source(output.expression)
                self.compiled_sources[output.name] = source
                self.resolve_value_dependencies(source)
            self.kernel_inputs.update(source_dependencies(source))
            output_name = f"{output.name}_{output.operation}"
            safe_name = sanitize_symbol(output_name)
            if not safe_name:
                raise ValueError(
                    f"statistics output {output_name!r} has no valid NetCDF characters"
                )
            # Output file names must also stay distinct on case-insensitive
            # file systems; field/operation pairs are already unique.
            file_key = safe_name.casefold()
            previous = self.safe_outputs.get(file_key)
            if previous is not None:
                raise ValueError(
                    f"statistics outputs {previous[1]!r} of {previous[0]!r} and "
                    f"{output.operation!r} of {output.name!r} both map to NetCDF "
                    f"variable {safe_name!r} (compared case-insensitively)"
                )
            self.safe_outputs[file_key] = (output.name, output.operation)
            operation = self.compiled_operations[output.name, output.operation]
            if operation.k > 1:
                output_storage_names = {
                    f"{safe_name}_{index}" for index in range(operation.k)
                }
            else:
                output_storage_names = {safe_name}
            self.generated_output_names.update(output_storage_names)
            output_metadata = self.compiled_output_metadata[
                output.name, output.operation
            ]
            coordinate = output_metadata[2]
            if (
                coordinate is not None
                and sanitize_symbol(coordinate) in output_storage_names
            ):
                raise ValueError(
                    f"statistics output {output_name!r} conflicts with its NetCDF coordinate {coordinate!r}"
                )
        for static_name in (
            output.name for output in self.outputs if output.operation == "static"
        ):
            safe_static = sanitize_symbol(static_name)
            if safe_static == "time":
                raise ValueError(
                    f"static statistics field {static_name!r} conflicts with the reserved NetCDF time variable"
                )
            if safe_static in self.generated_output_names:
                raise ValueError(
                    f"static statistics field {static_name!r} conflicts with a generated NetCDF output variable"
                )
        storage_names: set[str] = set()
        for name, source in self.compiled_sources.items():
            self.kernel_inputs.update(source_dependencies(source))
            if isinstance(source, ScatterSource):
                storage_names.add(StoragePlan.scatter_buffer(name))
                if source.reduction is Reduction.MEAN:
                    storage_names.add(StoragePlan.scatter_count(name))
        for name, operations in self.grouped_operations.items():
            # The runtime checks the carries of float32 variables: value types
            # are not resolved yet.
            storage = variable_slots(name, operations, (), torch.float64)
            storage_names.update(slot.name for slot in storage)
        reserved_collision = self.kernel_inputs.intersection(RESERVED_CONTROLS)
        if reserved_collision:
            raise ValueError(
                f"statistics input names collide with reserved control state: {sorted(reserved_collision)}"
            )
        storage_collision = self.kernel_inputs.intersection(storage_names)
        if storage_collision:
            raise ValueError(
                f"statistics inputs collide with generated accumulator state: {sorted(storage_collision)}"
            )
        symbols: dict[str, str] = {}
        for name in sorted(
            self.kernel_inputs | storage_names | set(self.grouped_operations)
        ):
            symbol = sanitize_symbol(name)
            previous = symbols.get(symbol)
            if previous is not None and previous != name:
                raise ValueError(
                    f"statistics names {previous!r} and {name!r} both map to generated symbol {symbol!r}"
                )
            symbols[symbol] = name
        return StatisticsDeclaration(
            program=StatisticsProgram(
                operations=MappingProxyType(
                    {
                        name: tuple(operations)
                        for name, operations in self.grouped_operations.items()
                    }
                ),
                sources=MappingProxyType(dict(self.compiled_sources)),
            ),
            static_names=tuple(
                output.name for output in self.outputs if output.operation == "static"
            ),
            netcdf_options=MappingProxyType(dict(self.compiled_netcdf_options)),
            axes=MappingProxyType(dict(self.variable_axes)),
            views=MappingProxyType(dict(self.variable_views)),
        )

    def compile(self) -> StatisticsDeclaration:
        self.collect_fields()
        self.compile_outputs()
        self.validate_dependencies()
        return self.compile_program()


def _windows(declaration: ModelDeclaration) -> StatisticsPlan | None:
    """Resolve statistics windows and bind them to the schedule calendar."""

    config = declaration.output
    if not config.variables:
        return None
    configured = config.statistics_plan
    plan = StatisticsPlan() if configured is None else configured
    schedule = declaration.simulation_schedule
    if schedule is None and plan.point_clock is not None:
        raise ValueError("a statistics point_clock requires simulation_schedule")
    if schedule is None:
        if not (
            isinstance(plan.inner, EveryStep)
            and isinstance(plan.effective_outer, EveryStep)
        ):
            raise ValueError(
                "calendar or explicit statistics windows require simulation_schedule"
            )
        if plan.partial_period == "drop":
            raise ValueError(
                'partial_period="drop" requires simulation_schedule to tell '
                "whether the last outer window is complete"
            )
        return plan
    if plan.point_clock is not None:
        # The kernels fold every whole step into one local date per point;
        # the timeline validates the schedule (whole seconds, steps of at
        # most a day) and the runtime publishes dates instead of host
        # windows, which are checked here on the run's local dates.
        local_window_plan(plan, PointClockTimeline(plan.point_clock, schedule))
        return plan
    plan = bind_statistics_plan_schedule(plan, schedule)
    validate_statistics_window_schedule(plan, schedule)
    return plan


_POINT_CLOCK_REDUCTIONS = frozenset(
    {
        Reduction.MEAN,
        Reduction.SUM,
        Reduction.MAX,
        Reduction.MIN,
        Reduction.FIRST,
        Reduction.LAST,
    }
)


def _require_point_clock_operations(statistics: StatisticsDeclaration) -> None:
    """A point clock builds local windows from local days: simple statistics
    fold one of the day reductions, compound ones fold any of them."""

    for name, operations in statistics.program.operations.items():
        for operation in operations:
            simple = operation.inner is None
            reduction = operation.outer if simple else operation.inner
            if (
                reduction not in _POINT_CLOCK_REDUCTIONS
                or simple
                and (operation.stores_index or operation.k > 1)
            ):
                raise ValueError(
                    f"statistics output {name!r} uses {operation.spelling!r}; a "
                    "point_clock supports the simple statistics mean, sum, max, "
                    "min, first and last and compound statistics over them"
                )


def plan_output(
    selection: Selection, fields: FieldPlan, declaration: ModelDeclaration
) -> OutputPlan:
    """Compile the statistics program and resolve where output is written."""

    config = declaration.output
    windows = _windows(declaration)
    compiler = StatisticsDeclarationCompiler(selection, fields, config)
    statistics = None if windows is None else compiler.compile()
    if windows is not None and windows.point_clock is not None:
        _require_point_clock_operations(statistics)
    directory = None
    if config.dir is not None:
        directory = config.dir / config.experiment
        parallel = selection.parallel
        if parallel is not None and parallel.ensemble_partitions > 1:
            directory /= f"ensemble_{parallel.ensemble_rank:04d}"
    precision = config.save_precision
    return OutputPlan(
        config=config,
        directory=directory,
        windows=windows,
        outputs=() if statistics is None else tuple(compiler.outputs),
        declaration=statistics,
        save_dtype=None if precision is None else _SAVE_DTYPES[precision],
    )
