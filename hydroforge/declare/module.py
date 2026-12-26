# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""
Abstract base class for hydroforge physics modules using Pydantic v2.
This is the highest level abstraction that all modules inherit from.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC
from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeVar,
    get_args,
    get_origin,
    overload,
)

import torch
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationInfo,
    model_validator,
    validate_call,
)
from pydantic import (
    computed_field as pydantic_computed_field,
)

from hydroforge.contracts.coupling import Port
from hydroforge.contracts.fields import TensorDependencies, TensorMetadata
from hydroforge.contracts.options import OptionsConfig
from hydroforge.contracts.precision import resolve_precisions, tier_of
from hydroforge.contracts.runtime import MODEL_OWNED_MODULE_FIELDS
from hydroforge.core.arrays import find_indices_in_torch
from hydroforge.core.errors import UnknownFieldError, error_message
from hydroforge.core.events import ModelEvent
from hydroforge.core.naming import Identifier
from hydroforge.core.validation import HydroForgeModel, require_unique
from hydroforge.declare.computed_cache import ComputedCache
from hydroforge.declare.initial import AfterInitProperty
from hydroforge.declare.kernel_field import _KernelField
from hydroforge.declare.spec import (
    FieldSpec,
    ModuleBinding,
    ModuleRefSpec,
    ModuleSchema,
    ModuleSpec,
    ReferenceIndexSpec,
)
from hydroforge.declare.tensors import ModuleTensors

_NO_FIELD_DEFAULT = object()
_MODULE_BINDING = "hydroforge_module_binding"
_STORED_CATEGORIES = frozenset({"topology", "param", "forcing", "init_state", "state"})
_COMPUTED_CATEGORIES = frozenset(
    {"topology", "derived_param", "state", "shared_state", "virtual"}
)
_TENSOR_METADATA = "__hydroforge_tensor__"
_SPEC = "__hydroforge_spec__"


_STRICT = ConfigDict(strict=True)
_IDENTIFIER = TypeAdapter(Identifier, config=_STRICT)
_DESCRIPTION = TypeAdapter(Annotated[str, Field(min_length=1)], config=_STRICT)
_UNIQUE_IDENTIFIERS = TypeAdapter(
    Annotated[tuple[Identifier, ...], AfterValidator(require_unique)],
    config=_STRICT,
)


_INTEGER_DEFAULT_LIMITS = {
    "int": torch.iinfo(torch.int64),
    "idx": torch.iinfo(torch.int32),
}


def _validate_scalar_default(value: bool | int | float, dtype: str) -> None:
    """Reject scalar defaults that ``torch.full`` would silently convert."""

    if dtype == "bool":
        if type(value) is not bool:
            raise ValueError("TensorField default for dtype 'bool' must be a bool")
        return
    if type(value) is bool:
        raise ValueError(f"TensorField default for dtype {dtype!r} must not be a bool")
    limits = _INTEGER_DEFAULT_LIMITS.get(dtype)
    if limits is None:
        return
    if type(value) is not int:
        raise ValueError(f"TensorField default for dtype {dtype!r} must be an int")
    if not limits.min <= value <= limits.max:
        raise ValueError(
            f"TensorField default {value} is outside the {dtype!r} range "
            f"[{limits.min}, {limits.max}]"
        )


def TensorField(
    description: str,
    shape: tuple[str | int, ...],
    dtype: Literal["float", "int", "idx", "bool", "hpfloat"] = "float",
    dim_coords: str | None = None,
    category: Literal["topology", "param", "forcing", "init_state", "state"] = "param",
    mode: Literal["device", "cpu", "discard"] = "device",
    is_key: bool = False,
    is_coordinate: bool = False,
    partition_by: str | None = None,
    references: str | None = None,
    selects: str | None = None,
    replicated: bool = False,
    output: Literal["auto", "full", "disabled"] | None = None,
    depends_on: TensorDependencies = None,
    required_by: TensorDependencies = None,
    default: Any = _NO_FIELD_DEFAULT,
    *,
    units: str | None = None,
    finite: bool | None = None,
    ge: float | None = None,
    gt: float | None = None,
    le: float | None = None,
    lt: float | None = None,
    halo: bool = False,
    grid_index: tuple[str, ...] = (),
) -> Any:
    """
    Create a tensor field with shape information directly in AbstractModule.

    ``is_key=True`` marks the field as a unique 1D integer key. Such
    fields are validated at startup (1D, int dtype, all values unique)
    and are the only fields that ``PlanItem`` may use for ``target_ids``
    lookup (either via ``dim_coords`` or ``target_id_field``).

    Args:
        description: Human-readable description of the variable
        shape: Tuple of dimension names (scalar variable names)
        dtype: Data type ('float', 'int', 'idx', 'bool', 'hpfloat')
        dim_coords: Variable name that provides coordinates (IDs) for the 0th dimension.
                    Useful for selecting elements by ID (e.g. for parameter changes).
        replicated: Coordinate ownership exception.  ``True`` means every rank
                    receives the complete coordinate and its aligned fields.
                    Valid only for CoordinateField declarations.
        output: Output policy. ``auto`` inherits the default SelectionField for
                ``dim_coords``; ``full`` writes the full local axis; ``disabled``
                rejects explicit output requests. Omitted, it is ``disabled``
                for forcing and ``mode='discard'`` fields and ``auto`` otherwise.
        depends_on: A condition (``hydroforge.contracts.module``/``opt``
                    expressions), a module identifier, a reserved
                    ``options.<bool_path>`` string, or a tuple of them (AND).
                    It must hold for loading, allocation and compiler binding.
                    Options resolve once at model construction; changing them
                    requires a new model.
        required_by: Consumer conditions (usually module names). The field is
                     active when at least one of them holds (OR).
        category: Category of the variable:
                  - 'topology': Static structure (NEVER batched)
                  - 'param': Input parameter (can be batched)
                  - 'forcing': Transient per-step input; shared unless listed
                    in the model's construction-time ensemble_forcing_fields
                  - 'init_state': Initializable restart state (persisted in model
                    checkpoints, which currently require a non-ensemble model;
                    ALWAYS batched if ensemble_size > 1)
        mode: Handling of variables after initialization:
                  - 'device': Keep on current device (default)
                  - 'cpu': Move to CPU memory to save GPU memory
                  - 'discard': Set to None after initialization to maximize memory saving
        default: Scalar default (bool, int, float or None) expanded to the
                 declared shape when the module is constructed. It must match
                 ``dtype`` exactly: bool for ``bool``, an in-range int for
                 ``int``/``idx``, and an int or float for floating dtypes.
        units: Physical units of the values (e.g. ``"kg m-2 s-1"``);
                 declaration metadata only.
        finite: Reject NaN and infinities. Defaults to True for floating
                 dtypes, except fields whose default is NaN (an unset
                 placeholder); declare ``finite=False`` for other fields that
                 hold NaN. Invalid for other dtypes.
        ge, gt, le, lt: Inclusive/exclusive value bounds (at most one lower
                 and one upper). NaN violates a bound.
        halo: ``True`` for a field halo exchanges carry: kernels read its
                 ghost rows across ranks (``KernelSpec.halo``) or contribute
                 to it. It names the slab axis, or its leading
                 axis holds the partition key's rows. Only such fields are
                 exchanged and size the halo's message slots; other fields
                 keep their ghost rows untouched.
        grid_index: The dimensions of a grid, e.g. ``("nrows", "ncols")``:
                 the field (a one-dimensional integer topology table) holds
                 flat row-major indices of that grid's cells, so its entries
                 are entities located on the grid (point sources, gauges).
                 Every field naming its dimension describes the same
                 entities. With a slab axis among the grid's dimensions each
                 rank keeps the entities in its own rows, renumbered to its
                 stored grid; ``prepare_model_input`` still sees the complete
                 tables with global indices (it may also compute them), and
                 checkpoints save them complete (see
                 :class:`hydroforge.contracts.SlabAxis`). The table comes
                 from the input: ``default=None`` makes it optional, a fill
                 value is rejected.

    ``finite`` and the bounds are checked once, when the model materializes,
    for stored non-forcing fields.
    """
    if category not in _STORED_CATEGORIES:
        raise ValueError(
            f"TensorField category must be one of {sorted(_STORED_CATEGORIES)}, "
            f"got {category!r}"
        )
    if default is not _NO_FIELD_DEFAULT and type(default) not in (
        bool,
        int,
        float,
        type(None),
    ):
        raise ValueError("TensorField default must be a bool, int, float or None")
    if default is not _NO_FIELD_DEFAULT and default is not None:
        _validate_scalar_default(default, dtype)
    if grid_index and default is not _NO_FIELD_DEFAULT and default is not None:
        # Its cells are checked and cut per rank where inputs are read;
        # ``default=None`` only leaves an optional table absent.
        raise ValueError(
            "a grid_index table is read from the model input; it cannot "
            "have a fill default (default=None leaves it absent)"
        )
    if output is None:
        output = "disabled" if category == "forcing" or mode == "discard" else "auto"
    bounds = {"ge": ge, "gt": gt, "le": le, "lt": lt}
    for name, bound in bounds.items():
        if bound is not None and type(bound) not in (int, float):
            raise ValueError(f"TensorField {name} must be an int or float")
    nan_default = type(default) is float and math.isnan(default)
    if finite is None:
        finite = dtype in {"float", "hpfloat"} and not nan_default
    metadata = TensorMetadata(
        shape=shape,
        dtype=dtype,
        dim_coords=dim_coords,
        category=category,
        mode=mode,
        is_key=is_key,
        is_coordinate=is_coordinate,
        partition_by=partition_by,
        references=references,
        selects=selects,
        replicated=replicated,
        output=output,
        depends_on=depends_on,
        required_by=required_by,
        units=units,
        finite=finite,
        halo=halo,
        grid_index=tuple(grid_index),
        **{
            name: None if bound is None else float(bound)
            for name, bound in bounds.items()
        },
    )
    # A NaN default fills an unset placeholder; its bounds are not checked.
    if default is not _NO_FIELD_DEFAULT and default is not None and not nan_default:
        # The precision a field takes is chosen with the model, not here.
        violated = metadata.value_violations(
            torch.tensor(
                default, dtype=torch.float64 if type(default) is float else None
            )
        )
        if violated:
            raise ValueError(
                f"TensorField default {default!r} violates "
                f"{', '.join(label for label, _mask in violated)}"
            )
    info = (
        Field(description=description)
        if default is _NO_FIELD_DEFAULT
        else Field(default, description=description)
    )
    info.metadata.append(metadata)
    return info


def CoordinateField(
    description: str,
    shape: tuple[str | int, ...],
    dtype: Literal["int", "idx"] = "int",
    partition_by: str | None = None,
    references: str | None = None,
    replicated: bool = False,
    default: Any = _NO_FIELD_DEFAULT,
):
    """Declare an axis coordinate; ownership is inferred from its relations."""
    return TensorField(
        description=description,
        shape=shape,
        dtype=dtype,
        dim_coords=None,
        category="topology",
        mode="cpu",
        is_key=True,
        is_coordinate=True,
        partition_by=partition_by,
        references=references,
        replicated=replicated,
        default=default,
    )


def SelectionField(
    description: str,
    shape: tuple[str | int, ...],
    selects: str,
    dtype: Literal["int", "idx"] = "int",
    default: Any = _NO_FIELD_DEFAULT,
):
    """Declare a unique coordinate subset used as the default output view."""
    return TensorField(
        description=description,
        shape=shape,
        dtype=dtype,
        dim_coords=None,
        category="topology",
        mode="cpu",
        is_key=True,
        is_coordinate=True,
        references=selects,
        selects=selects,
        output="disabled",
        default=default,
    )


def ReferenceField(
    description: str,
    shape: tuple[str | int, ...],
    references: str,
    dim_coords: str,
    dtype: Literal["int", "idx"] = "int",
    is_key: bool = False,
    default: Any = _NO_FIELD_DEFAULT,
):
    """Declare a globally valid foreign key to another coordinate: a
    one-dimensional ``shape``, one target ID per row."""
    return TensorField(
        description=description,
        shape=shape,
        dtype=dtype,
        dim_coords=dim_coords,
        category="topology",
        mode="cpu",
        is_key=is_key,
        references=references,
        default=default,
    )


class _ReferenceIndexDescriptor:
    """Address-stable, lazily derived local index for a reference field."""

    def __init__(self, reference: str, *, inverse: bool, device: bool) -> None:
        self.reference = reference
        self.inverse = inverse
        self.device = device
        self.name = ""

    def __set_name__(self, owner, name: str) -> None:
        self.name = name

    @property
    def cache_name(self) -> str:
        return f"__derived_reference_index_{self.name}"

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        cached = instance.__dict__.get(self.cache_name)
        if cached is None:
            if self.name not in instance._binding.plan.active:
                return None
            cached = self.derive(instance)
            instance.__dict__[self.cache_name] = cached
        return cached

    def derive(
        self,
        instance,
        values: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the index from explicit or live source and target tensors."""
        if self.inverse:
            index = instance._inverse_reference_index(
                self.reference, target, values=values
            )
        else:
            index = instance._reference_index(self.reference, target, values=values)
        return index.to(instance.device if self.device else torch.device("cpu"))


@validate_call(config=_STRICT)
def ReferenceIndexField(
    reference: str,
    *,
    inverse: bool = False,
    device: bool = True,
) -> Any:
    """Declare an automatically derived local index for a reference field.

    ``inverse=False`` maps every relation row to its referenced local row;
    ``inverse=True`` maps every target row back to its unique relation row,
    using ``-1`` when it is not referenced.
    """
    return _ReferenceIndexDescriptor(reference, inverse=inverse, device=device)


def check_module_conflicts(
    module_name: str, conflicts: tuple[str, ...], opened: tuple[str, ...]
) -> None:
    """Reject an opened module selection that contains a declared conflict."""

    present = [name for name in conflicts if name in opened and name != module_name]
    if present:
        raise ValueError(
            f"Module '{module_name}' conflicts with modules present in "
            f"opened_modules: {present}. These modules cannot be enabled together."
        )


_TModule = TypeVar("_TModule", bound="AbstractModule")
_TReference = TypeVar("_TReference", covariant=True)


class ModuleReference(HydroForgeModel, Generic[_TReference]):
    """Typed module declaration shared by models and sibling modules."""

    module_type: type[AbstractModule]
    optional: bool

    @property
    def module_name(self) -> str:
        return self.module_type.module_name

    def __set_name__(self, owner: type, name: str) -> None:
        if name != self.module_name:
            raise ValueError(
                f"module reference attribute {name!r} must match "
                f"{self.module_type.__name__}.module_name "
                f"{self.module_name!r}"
            )

    @overload
    def __get__(self, instance: None, owner: type | None = None) -> Self: ...

    @overload
    def __get__(
        self,
        instance: object,
        owner: type | None = None,
    ) -> _TReference: ...

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        if isinstance(instance, AbstractModule):
            return instance.__pydantic_private__["_binding"].references.get(
                self.module_name
            )
        runtime = instance.__pydantic_private__["_runtime"]
        links = runtime.module_links
        if links is None:
            raise runtime.unavailable(f"{type(instance).__name__}.{self.module_name}")
        return links.get(self.module_name)

    def __set__(self, instance: Any, value: Any) -> None:
        del value
        raise AttributeError(
            f"Module reference {type(instance).__name__}."
            f"{self.module_name} is read-only"
        )


@overload
def module_ref(
    module_type: type[_TModule],
) -> ModuleReference[_TModule]: ...


def module_ref(
    module_type: type[AbstractModule],
) -> ModuleReference[AbstractModule]:
    """Declare a required module of this class or a subclass, on a model or sibling."""

    return ModuleReference(module_type=module_type, optional=False)


@overload
def optional_module_ref(
    module_type: type[_TModule],
) -> ModuleReference[_TModule | None]: ...


def optional_module_ref(
    module_type: type[AbstractModule],
) -> ModuleReference[AbstractModule | None]:
    """Declare this class or a subclass, or ``None`` when the module is closed."""

    return ModuleReference(module_type=module_type, optional=True)


def _property_function(prop: Any) -> Any:
    """Return the function that carries a computed field's tensor metadata."""
    if isinstance(prop, cached_property):
        return prop.func
    if isinstance(prop, property):
        return prop.fget
    return prop


def computed_field(description: str):
    """Declare a derived scalar cached on first read per module instance.

    Use for dimensions and other values fixed for the module's lifetime.
    Decorate the getter itself; no ``cached_property`` is needed. The field
    keeps Pydantic's computed-field discovery and serialization metadata.
    Dependencies are not tracked and do not invalidate this cache.
    """

    def decorate(getter: Any) -> Any:
        if isinstance(getter, (property, cached_property)):
            raise TypeError(
                "computed_field caches its getter; decorate the function "
                "itself, not a property or cached_property"
            )
        return pydantic_computed_field(cached_property(getter), description=description)

    return decorate


def computed_tensor_field(
    description: str,
    shape: tuple[str | int, ...],
    dtype: Literal["float", "int", "idx", "bool", "hpfloat"] = "float",
    dim_coords: str | None = None,
    category: Literal[
        "topology", "derived_param", "state", "shared_state", "virtual"
    ] = "derived_param",
    expr: str | None = None,
    depends_on: TensorDependencies = None,
    required_by: TensorDependencies = None,
    output: Literal["auto", "full", "disabled"] = "auto",
    output_only: bool = False,
    units: str | None = None,
    contiguous: bool = True,
    materialize: TensorDependencies = None,
    after_init: bool = False,
    halo: bool = False,
    errors: Mapping[int, str] | None = None,
    error_info: tuple[str, ...] = (),
):
    """
    Create a computed tensor field with shape information for AbstractModule.

    Decorate the getter itself; the field caches it (as
    ``functools.cached_property``), so it runs once per module: stored
    categories while the module is constructed (``after_init``: once the
    state is initialized), a virtual on first use. A virtual's getter returns
    an existing field or a stable view of one, never a value computed from
    the current state; an expression virtual's outputs follow ``expr``.

    Args:
        description: Human-readable description of the variable
        shape: Tuple of dimension names (scalar variable names)
        dtype: Data type ('float', 'int', 'idx', 'bool', 'hpfloat')
        dim_coords: Variable name that provides coordinates (IDs) for the 0th dimension.
        output: Output policy (``auto``, ``full``, or ``disabled``).
        category: Category of the variable:
                  - 'topology': Static structure (NEVER batched)
                  - 'derived_param': Computed parameter (can be batched)
                  - 'state': Reconstructed runtime state (ALWAYS batched if
                    ensemble_size > 1; never checkpointed)
                  - 'shared_state': Reconstructed runtime state (NEVER batched
                    or checkpointed)
                  - 'virtual': Allocated on demand or evaluated as an output
                    expression; buffer fields may be shared or member-batched
                  All but virtuals are evaluated while the module is
                  constructed (see :mod:`hydroforge.declare.initial`).
        expr: Expression string for virtual variables
        depends_on: A condition, module identifier or ``options.<bool_path>``
            string, or a tuple of them (AND), resolved before this tensor is
            evaluated.
        required_by: Consumer conditions (usually module names). At least one
            must hold before this computed tensor is evaluated or validated.
        output_only: Keep this computed tensor unmaterialized unless it is
            directly requested by statistics. This is an output-storage
            policy; it does not introduce a new checkpoint/state lifecycle
            category. HydroForge exposes an inactive computed tensor as
            ``None`` after specialization, so field implementations do not
            need an activation guard.
        units: Physical units of the values (e.g. ``"km3"``), recorded in the
            metadata like ``TensorField`` units.
        contiguous: Make the evaluated tensor contiguous (default). With
            ``False`` a non-contiguous result is an error instead, for a
            tensor that must stay a view of another one.
        materialize: For a buffer virtual, conditions (as ``depends_on``, or
            ``True``) under which it is allocated at construction instead of
            on first use, for buffers kernels write.
        after_init: For computed state, evaluate it from the state that
            ``initialize_model_state`` initialized instead of at construction.
        halo: ``True`` for a field halo exchanges carry (as ``TensorField``).
        errors, error_info: The codes of a device error status, their
            meanings and its info values; see :func:`ErrorField`, which
            declares one.
    """
    if category not in _COMPUTED_CATEGORIES:
        raise ValueError(
            "computed_tensor_field category must be one of "
            f"{sorted(_COMPUTED_CATEGORIES)}, got {category!r}"
        )
    metadata = TensorMetadata(
        shape=shape,
        dtype=dtype,
        dim_coords=dim_coords,
        category=category,
        expression="" if expr is None else expr,
        depends_on=depends_on,
        required_by=required_by,
        output=output,
        output_only=output_only,
        units=units,
        contiguous=contiguous,
        materialize=materialize,
        after_init=after_init,
        halo=halo,
        errors=() if errors is None else tuple(sorted(errors.items())),
        error_info=tuple(error_info),
    )
    declare = pydantic_computed_field(description=description)

    def decorate(getter: Any) -> Any:
        if isinstance(getter, property):
            raise TypeError(
                f"{getattr(getter.fget, '__qualname__', 'a computed tensor field')}: "
                "computed_tensor_field caches its getter; decorate the function "
                "itself, not a property"
            )
        # An explicit cached_property (the former spelling) is the same field.
        if not isinstance(getter, cached_property):
            getter = cached_property(getter)
        setattr(getter.func, _TENSOR_METADATA, metadata)
        if metadata.after_init:
            getter = AfterInitProperty(getter.func)
        return declare(getter)

    return decorate


def ErrorField(
    description: str,
    errors: Mapping[int, str],
    *,
    info: tuple[str, ...] = (),
    depends_on: TensorDependencies = None,
    required_by: TensorDependencies = None,
) -> Any:
    """Declare a device error status the module's kernels report through.

    ``errors`` maps every code (a positive int32) to its meaning; ``info``
    names the values the first failure records with its code, one int32
    word each (where it happened, say a cell index). The field is one int32
    tensor, zero when the module is built: ``[failures, code, *info]``.
    Kernels bind it by name like any field (``<name>_ptr: "read_write"``).
    A failing thread counts itself, and the one that finds the count zero
    is the first failure, which stores the code and the info::

        // CUDA
        if (failed && atomicAdd(status, 1) == 0) {
            status[1] = CODE;
            status[2] = cell;
        }

        # Triton
        report_error(status_ptr, failed, CODE, cells)  # triton_errors

    No step waits for the device to read it
    (:mod:`hydroforge.execution.status`): each output window carries the
    status behind it, and a window after a failure is never published (to
    ``model.results`` or a NetCDF file). The failure surfaces at the next
    window close, results read, checkpoint save or ``close`` (and at
    initialization), on every rank, as a
    :class:`~hydroforge.core.errors.DeviceStatusError` naming the first
    failure, its info values and how many failures followed. Models neither
    clear nor read the status themselves.
    """

    words = 2 + len(info)

    def status(self) -> torch.Tensor | None:
        return torch.zeros(words, dtype=torch.int32, device=self.device)

    return computed_tensor_field(
        description,
        (words,),
        dtype="idx",
        category="shared_state",
        output="disabled",
        depends_on=depends_on,
        required_by=required_by,
        errors=errors,
        error_info=tuple(info),
    )(status)


def _declared_attributes(owner: type) -> dict[str, Any]:
    """Return class attributes by name, resolved in normal MRO order."""

    attributes: dict[str, Any] = {}
    for base in owner.__mro__:
        for name, value in vars(base).items():
            attributes.setdefault(name, value)
    return attributes


def _field_spec(
    module_name: str,
    name: str,
    info: Any,
    *,
    computed: bool,
    excluded_names: tuple[str, ...],
) -> FieldSpec:
    if computed:
        tensor = getattr(
            _property_function(info.wrapped_property), _TENSOR_METADATA, None
        )
        annotation = info.return_type
    else:
        tensor = next(
            (item for item in info.metadata if isinstance(item, TensorMetadata)),
            None,
        )
        annotation = info.annotation
    if tensor is not None and tensor.category != "virtual":
        declared = annotation
        while get_origin(declared) is Annotated:
            declared = get_args(declared)[0]
        types = get_args(declared) or (declared,)
        if declared not in {Any, None} and any(
            item is not type(None)
            and (not isinstance(item, type) or not issubclass(item, torch.Tensor))
            for item in types
        ):
            raise ValueError(
                f"{module_name}.{name}: physical tensor fields must be annotated as torch.Tensor or torch.Tensor | None"
            )
        may_be_inactive = bool(
            tensor.depends_on
            or tensor.required_by
            or tensor.output_only
            or tensor.mode == "discard"
        )
        if (
            may_be_inactive
            and annotation is not Any
            and annotation is not None
            and annotation is not type(None)
            and type(None) not in get_args(annotation)
        ):
            raise ValueError(
                f"{module_name}.{name} may be None because of its tensor "
                "lifecycle metadata; annotate it as torch.Tensor | None"
            )
    return FieldSpec(
        module_name=module_name,
        name=name,
        tensor=tensor,
        computed=computed,
        required=not computed and info.is_required(),
        excluded=getattr(info, "exclude", None) is True or name in excluded_names,
        annotation=annotation,
        description=info.description or "",
    )


def _module_spec(cls: type[AbstractModule]) -> ModuleSpec:
    """Validate and freeze one module class declaration."""

    module_name = _IDENTIFIER.validate_python(cls.module_name)
    description = _DESCRIPTION.validate_python(cls.description)
    conflicts = _UNIQUE_IDENTIFIERS.validate_python(cls.conflicts)
    # Model-owned fields stay excluded even when a module adds its own names.
    # Repeating a model-owned name (e.g. ``(*base, "options")``) is harmless.
    declared_excluded = _UNIQUE_IDENTIFIERS.validate_python(
        tuple(dict.fromkeys(cls.nc_excluded_fields))
    )
    excluded_names = (
        *declared_excluded,
        *(name for name in MODEL_OWNED_MODULE_FIELDS if name not in declared_excluded),
    )
    fields = {
        name: _field_spec(
            module_name, name, info, computed=False, excluded_names=excluded_names
        )
        for name, info in cls.model_fields.items()
    }
    fields.update(
        {
            name: _field_spec(
                module_name, name, info, computed=True, excluded_names=excluded_names
            )
            for name, info in cls.model_computed_fields.items()
        }
    )
    tensor_fields = {
        name: field for name, field in fields.items() if field.tensor is not None
    }
    attributes = _declared_attributes(cls)
    reference_indices: dict[str, ReferenceIndexSpec] = {}
    references: dict[str, ModuleRefSpec] = {}
    kernel_fields: list[str] = []
    computed_caches: list[str] = []
    for name, value in attributes.items():
        if isinstance(value, _ReferenceIndexDescriptor):
            source = tensor_fields.get(value.reference)
            if source is None:
                raise ValueError(
                    f"ReferenceIndexField {value.reference!r} in module "
                    f"{module_name!r} does not name a tensor field"
                )
            if not source.tensor.references:
                raise ValueError(
                    f"ReferenceIndexField {value.reference!r} in module "
                    f"{module_name!r} refers to a field without reference metadata"
                )
            if len(source.tensor.shape) != 1 or source.tensor.dtype not in {
                "int",
                "idx",
            }:
                raise ValueError(
                    "ReferenceIndexField requires a one-dimensional integer reference source"
                )
            reference_indices[name] = ReferenceIndexSpec(
                name=name,
                reference=value.reference,
                inverse=value.inverse,
                device=value.device,
            )
        elif isinstance(value, ModuleReference):
            references[name] = ModuleRefSpec(
                name=name, module_type=value.module_type, optional=value.optional
            )
        elif isinstance(value, _KernelField):
            kernel_fields.append(name)
        elif isinstance(value, ComputedCache):
            computed_caches.append(name)
    return ModuleSpec(
        module_type=cls,
        name=module_name,
        description=description,
        conflicts=conflicts,
        fields=MappingProxyType(fields),
        tensor_fields=MappingProxyType(tensor_fields),
        reference_indices=MappingProxyType(reference_indices),
        references=MappingProxyType(references),
        required_modules=tuple(
            name for name, reference in references.items() if not reference.optional
        ),
        kernel_fields=tuple(kernel_fields),
        computed_caches=tuple(computed_caches),
    )


class AbstractModule(HydroForgeModel, ABC):
    """
    Abstract base class for all hydroforge physics modules.

    This class provides the fundamental framework that all modules must follow:
    - Field discovery and validation using Pydantic v2
    - Shape information for tensor fields
    - Type safety for variables
    - Distinction between input variables and computed fields
    - Integration with PyTorch tensors
    - Device and precision management
    - Support for distributed data splitting

    All specific modules (base, bifurcation, reservoir, etc.) inherit from this class.
    """

    # Pydantic configuration
    model_config = ConfigDict(
        ignored_types=(
            _ReferenceIndexDescriptor,
            ModuleReference,
            _KernelField,
            ComputedCache,
        ),
    )

    # Module metadata - must be overridden in subclasses
    module_name: ClassVar[str] = "abstract"
    description: ClassVar[str] = "Abstract base module"
    conflicts: ClassVar[tuple[str, ...]] = ()
    spatial_domain: ClassVar[str | None] = None
    """The model's spatial domain this module's fields are decomposed over
    (``"partition"`` for the partition key's); ``None`` leaves it to each
    field's shape."""
    exports: ClassVar[Mapping[str, Port]] = MappingProxyType({})
    """Fields this module offers to others, by port name."""
    imports: ClassVar[Mapping[str, Port]] = MappingProxyType({})
    """Fields this module receives, by port name; each names its ``source``."""
    nc_excluded_fields: ClassVar[tuple[str, ...]] = MODEL_OWNED_MODULE_FIELDS
    """Fields owned by the model runtime rather than module input data."""
    opened_modules: tuple[str, ...] = Field(
        default_factory=tuple,
    )
    rank: int = Field(
        default=0,
        ge=0,
        strict=True,
        description="Current process rank in distributed setup",
    )
    device: torch.device = Field(
        default=torch.device("cpu"),
        description="Device for tensors (e.g., 'cuda:0', 'cpu')",
    )
    precision: torch.dtype = Field(
        default=torch.float32,
        description="Elements of float tensors (the compute tier)",
    )
    storage_precision: torch.dtype | None = Field(
        default=None,
        description=(
            "Elements of hpfloat tensors (the storage tier); omitted, it is "
            "resolved at construction from precision as mixed_precision says"
        ),
    )
    matmul_tf32: bool = Field(
        default=False,
        strict=True,
        description="Torch matrix products and convolutions run on TF32",
    )
    metal_emulation: Literal["native", "float32x2"] = "native"
    mixed_precision: bool = Field(
        default=True,
        strict=True,
        description=(
            "Whether hpfloat tensors hold more than float tensors. Without "
            "storage_precision they are promoted one level above the compute "
            "tier: 16-bit → float32, float32 → float64, float64 → float64."
        ),
    )
    ensemble_size: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Number of parallel simulations (ensemble members)",
    )
    options: OptionsConfig = Field(
        default_factory=OptionsConfig,
        exclude=True,
        description=(
            "The model's root options, supplied by the model. Modules derive "
            "kernel flags and constants from them; re-annotate the field "
            "(``options: MyOptions``) for typed access"
        ),
    )

    _binding: ModuleBinding = PrivateAttr()
    _tensors: ModuleTensors = PrivateAttr()

    @property
    def storage_dtype(self) -> torch.dtype:
        """Elements of this module's hpfloat tensors (resolved at
        construction, see ``storage_precision``)."""

        return self.storage_precision

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        # An incomplete class (unresolved forward references) builds its spec
        # on the first ``spec()`` call instead.
        if cls.__pydantic_complete__:
            setattr(cls, _SPEC, _module_spec(cls))

    @classmethod
    def spec(cls) -> ModuleSpec:
        """Return the frozen declaration of this module class."""

        spec = cls.__dict__.get(_SPEC)
        if spec is None:
            cls.model_rebuild()
            spec = _module_spec(cls)
            setattr(cls, _SPEC, spec)
        return spec

    def validate_parameters(self) -> Self:
        """Check live physical parameters after a scheduled refresh.

        Override with a read-only ``@model_validator(mode="after")`` to reuse
        the same checks at construction. Keep initial-state validation separate.
        """
        return self

    def _tensor_metadata(self, name: str) -> TensorMetadata | None:
        """Declared metadata, or resolved metadata of an active reference index."""

        field = self.spec().tensor_fields.get(name)
        if field is not None:
            return field.tensor
        return self._binding.plan.reference_indices.get(name)

    @property
    def missing_inputs(self) -> frozenset[str]:
        """Active input tensor fields the model input lacks.

        Each holds its declared default until ``initialize_model_state``
        initializes it.
        """

        return self._binding.missing

    @property
    def slab(self) -> Any:
        """This rank's rows of this module's slab axis, or ``None``.

        A :class:`~hydroforge.parallel.slab.Slab`: the owned and ghost rows
        and the global row each stored row holds, for kernels whose logic
        depends on the position in the whole domain.
        """

        return self._binding.slab

    def owned_rows(self, coordinate: str) -> int:
        """Rows of ``coordinate`` this rank owns, before its halo ghost rows.

        Size scalars of a halo coordinate return this count, the extent
        kernels iterate; fields aligned to the coordinate hold the ghost
        rows after it (see :mod:`hydroforge.parallel.halo`).
        """

        name = coordinate.rsplit(".", 1)[-1]
        owner = self
        if "." in coordinate:
            owner = getattr(self, coordinate.split(".", 1)[0])
        return getattr(owner, name).shape[0] - self._binding.ghosts.get(name, 0)

    def _is_tensor_field_active(self, name: str) -> bool:
        """Return whether a tensor field belongs to this module specialization."""

        return name in self._binding.plan.active

    def _is_field_requested_for_output(self, field: str) -> bool:
        """Return whether statistics observes this declared field directly."""

        return field in self._binding.plan.observed

    def _emit(self, level: str, name: str, message: str, **fields: Any) -> None:
        self._binding.event_sink.emit(
            ModelEvent(
                level=level,
                name=name,
                message=message,
                fields=fields,
            )
        )

    def update_structure(self, context: Any) -> None:
        """Stage rare between-step storage changes in module order.

        Implementations call ``context.stage`` when their declared tensor
        dimensions must change. The model commits every staged module
        atomically after the ordered pass completes. Registered kernels may
        be called here, for instance to test on the device whether anything
        has to change.
        """

        del context

    @classmethod
    def prepare_module_input(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Normalize one module payload before declared tensors materialize."""

        return values

    @model_validator(mode="before")
    @classmethod
    def _complete_module_input(
        cls,
        values: Any,
        info: ValidationInfo,
    ) -> Any:
        """Complete the tensor payload as the first module validation step."""

        context = info.context
        binding = context.get(_MODULE_BINDING) if isinstance(context, Mapping) else None
        if not isinstance(binding, ModuleBinding):
            raise ValueError(
                f"module {cls.module_name!r} must be constructed by an "
                "AbstractModel or hydroforge.testing.build_module"
            )
        if not isinstance(values, Mapping):
            return values
        try:
            payload = (
                dict(values)
                if binding.prepared
                else cls.prepare_module_input(dict(values))
            )
            if not isinstance(payload, dict):
                raise TypeError(
                    f"module {cls.module_name!r} prepare_module_input must "
                    "return a dict"
                )
            if payload.get("storage_precision") is None:
                # A module built alone (a model always passes both tiers):
                # its storage tier resolves here, once, as a model's would.
                precision = payload.get("precision", torch.float32)
                mixed = payload.get("mixed_precision", True)
                if isinstance(precision, torch.dtype) and type(mixed) is bool:
                    payload["storage_precision"] = resolve_precisions(
                        tier_of(precision), None, mixed
                    ).storage_dtype
            unknown = sorted(set(payload).difference(cls.model_fields))
            if unknown:
                warnings.warn(
                    f"module {cls.module_name!r} ignores unknown fields: {unknown}",
                    UserWarning,
                    stacklevel=2,
                )
            return ModuleTensors._prepare_payload(cls, payload, binding)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(error_message(error)) from error

    @model_validator(mode="after")
    def _canonicalize_module_payload(self, info: ValidationInfo) -> Self:
        """Complete and validate tensor fields inside Pydantic validation.

        Base-class after validators execute before subclass after validators,
        preserving the model-author guarantee that downstream semantic
        validators observe canonical tensors rather than scalar declarations.
        """

        binding = info.context[_MODULE_BINDING]
        # Cheap selection checks run before any tensor is validated or computed.
        if self.module_name not in self.opened_modules:
            raise ValueError(
                f"`{self.module_name}` is not listed in `opened_modules`. "
                "All active modules must include themselves in that list."
            )
        check_module_conflicts(self.module_name, self.conflicts, self.opened_modules)
        try:
            self._binding = binding
            self._tensors = ModuleTensors(
                self,
                batched_fields=binding.plan.batched_forcing,
            )
            self._tensors._validate_declared()
            self._tensors._finalize_computed()
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(error_message(error)) from error
        return self

    def _reference_target(self, field_name: str) -> torch.Tensor:
        """Return the construction-time-resolved local target tensor."""

        target = self._binding.plan.reference_targets[field_name]
        owner = (
            self
            if target.module == self.module_name
            else self._binding.references[target.module]
        )
        return getattr(owner, target.field)

    def _reference_index(
        self,
        field_name: str,
        target: torch.Tensor | None = None,
        *,
        values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Resolve a validated ReferenceField to rank-local indices."""
        if values is None:
            values = getattr(self, field_name)
        if target is None:
            target = self._reference_target(field_name)
        # Source and target residencies are declared independently.
        return find_indices_in_torch(values, target.to(values.device))

    def _inverse_reference_index(
        self,
        field_name: str,
        target: torch.Tensor | None = None,
        *,
        values: torch.Tensor | None = None,
        fill_value: int = -1,
    ) -> torch.Tensor:
        """Return referencing-row indices aligned to the target coordinate.

        Relation rows whose target is not local (for example replicated
        relations over a partitioned target) leave no inverse entry.
        """
        if target is None:
            target = self._reference_target(field_name)
        indices = self._reference_index(field_name, target, values=values).reshape(-1)
        rows = torch.arange(indices.numel(), dtype=torch.int32, device=indices.device)
        hits = indices >= 0
        local = indices[hits].to(torch.int64)
        if local.numel() and torch.unique(local).numel() != local.numel():
            raise ValueError(
                f"Inverse reference field {self.module_name}.{field_name} must "
                "contain unique target references"
            )
        inverse = torch.full(
            (target.shape[0],),
            fill_value,
            dtype=torch.int32,
            device=indices.device,
        )
        inverse[local] = rows[hits]
        return inverse

    def _stale_reference_indices(
        self,
        replacements: Mapping[int, torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return materialized derived indices invalidated by staged storage.

        A derived index staged explicitly must equal its derived value; one
        whose source or target is replaced is returned with fresh contents.
        """
        stale: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name in self.spec().reference_indices:
            descriptor = getattr(type(self), name)
            cached = self.__dict__.get(descriptor.cache_name)
            if cached is None:
                continue
            values = getattr(self, descriptor.reference)
            target = self._reference_target(descriptor.reference)
            staged = replacements.get(id(cached))
            if (
                staged is None
                and id(values) not in replacements
                and id(target) not in replacements
            ):
                continue
            if not isinstance(values, torch.Tensor) or not isinstance(
                target, torch.Tensor
            ):
                raise ValueError(
                    f"derived reference index {self.module_name}.{name} cannot "
                    "be refreshed because its source or target was discarded"
                )
            fresh = descriptor.derive(
                self,
                replacements.get(id(values), values),
                replacements.get(id(target), target),
            )
            if staged is None:
                stale.append((cached, fresh))
            elif not torch.equal(staged, fresh.to(staged.device)):
                raise ValueError(
                    f"staged derived reference index {self.module_name}.{name} "
                    f"does not match {descriptor.reference!r} resolved against "
                    "its target coordinate"
                )
        return stale

    def get_expected_dtype(self, field_name: str) -> torch.dtype:
        """Return the concrete dtype of one declared tensor field."""

        return self._tensors._expected_dtype(field_name)

    def gather_tensor(
        self,
        tensor: torch.Tensor,
        indices: torch.Tensor,
        *,
        batched: bool,
    ) -> torch.Tensor:
        """
        Gather values along the declared coordinate axis.

        If tensor is (N, ...), returns (L, ...) where L = len(indices).
        If tensor is (T, N, ...), returns (T, L, ...).

        ``batched`` must come from field metadata (for example
        ``module.is_batched("field")``). Shape-only inference is ambiguous
        whenever a shared tensor's leading dimension equals ``ensemble_size``.
        """
        if type(batched) is not bool:
            raise TypeError("batched must be an exact bool")
        if not isinstance(tensor, torch.Tensor) or not isinstance(
            indices, torch.Tensor
        ):
            raise TypeError("gather requires tensors")
        if indices.ndim != 1 or indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("gather indices must be a one-dimensional integer tensor")
        axis = int(batched)
        if tensor.ndim <= axis:
            raise ValueError("gather tensor has no coordinate axis")
        if batched and (
            self.ensemble_size is None or tensor.shape[0] != self.ensemble_size
        ):
            raise ValueError("batched gather requires the declared leading member axis")
        if indices.numel() and int(indices.min().item()) < 0:
            raise ValueError("gather indices must be non-negative")
        if indices.numel() and int(indices.max().item()) >= tensor.shape[axis]:
            raise ValueError("gather indices exceed the coordinate axis")
        if batched:
            return tensor[:, indices]
        return tensor[indices]

    def is_batched(self, field: str | torch.Tensor) -> bool:
        """Return whether a tensor has HydroForge's leading member axis.

        Declared fields are decided from their schema rank, so a shared tensor
        whose first dimension happens to equal ``ensemble_size`` is never
        misclassified. Passing a raw tensor retains the shape-only behavior for
        callers that do not have field metadata.
        """
        if isinstance(field, str):
            metadata = self._tensor_metadata(field)
            if metadata is None:
                raise UnknownFieldError(
                    f"unknown tensor field {self.module_name}.{field}"
                )
            if self.ensemble_size is None or metadata.category == "topology":
                return False
            if metadata.category == "forcing":
                return field in self._tensors.batched_fields
            tensor = getattr(self, field)
            # An inactive field has no storage and therefore no member axis.
            return (
                isinstance(tensor, torch.Tensor)
                and tensor.ndim == len(metadata.shape) + 1
            )
        if self.ensemble_size is None:
            return False
        return field.ndim > 0 and field.shape[0] == self.ensemble_size

    def forcing_layout(
        self,
        field_name: str,
    ) -> Literal["shared", "batched"]:
        """Return the construction-time layout of one forcing field."""

        metadata = self._tensor_metadata(field_name)
        if metadata is None or metadata.category != "forcing":
            raise ValueError(f"{self.module_name}.{field_name} is not a forcing field")
        if not self._is_tensor_field_active(field_name):
            raise ValueError(
                f"forcing field {self.module_name}.{field_name} is inactive"
            )
        return "batched" if field_name in self._tensors.batched_fields else "shared"

    def materialize_fields(self, *field_names: str) -> None:
        """Materialize declared lazy fields needed by a module execution path.

        Computed virtual fields intentionally remain lazy so output selection
        does not allocate every diagnostic.  A model's
        ``initialize_model_state`` method can request a module's internal
        workspace through this small, schema-aware API instead of reaching
        through the controller with private ``_ = module.field`` accesses.
        Computed buffers are checked against their declared shape, dtype,
        device and contiguous layout. Modules do not receive an implicit
        initialization callback.
        """

        fields = self.spec().tensor_fields
        for field_name in field_names:
            field = fields.get(field_name)
            if field is None and self._tensor_metadata(field_name) is None:
                raise UnknownFieldError(
                    f"Unknown tensor field {self.module_name}.{field_name}"
                )
            if not self._is_tensor_field_active(field_name):
                raise ValueError(
                    f"Cannot materialize inactive field {self.module_name}.{field_name}"
                )
            value = getattr(self, field_name)
            if value is None:
                raise ValueError(
                    f"Active field {self.module_name}.{field_name} resolved to None"
                )
            if field is not None and field.computed:
                self._tensors._finish_computed(field, value)


def construct_module(
    module_type: type[AbstractModule],
    values: Mapping[str, Any],
    binding: ModuleBinding,
) -> AbstractModule:
    """Validate one module from its field values and model binding."""

    return module_type.model_validate(values, context={_MODULE_BINDING: binding})


@validate_call(config=ConfigDict(strict=True))
def module_schema(
    modules: Annotated[tuple[type[AbstractModule], ...], Field(min_length=1)],
    *,
    include_computed: bool = False,
) -> ModuleSchema:
    """Return the declared fields of these modules, grouped by module name."""

    schema: dict[str, tuple[FieldSpec, ...]] = {}
    for module in modules:
        spec = module.spec()
        if spec.name in schema:
            raise ValueError(f"Duplicate module name {spec.name!r}")
        schema[spec.name] = tuple(
            field
            for field in spec.fields.values()
            if include_computed or not field.computed
        )
    return ModuleSchema(MappingProxyType(schema))
