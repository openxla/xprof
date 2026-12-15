# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Device meshes for items that run on more than one device.

An item declares its mesh in two places. When both are set, they must agree:

  * `InputGenerationConfig.mesh`, a `MeshSpec` that tools can read without
    running code. `MeshAxis.size` is the total length of an axis, as the item
    code sees it (`mesh.shape[name]`). `MeshAxis.dcn_size` is the number of
    slices that the axis spans over the data-center network. 0 or 1 means
    that the axis stays within one slice.
  * Hooks in the input generation code:

        get_mesh_axes() -> {"x": 8}
        get_mesh_axis_types() -> (jax.sharding.AxisType.Auto,)
        get_input_shardings() -> {0: ("x", None), "scales": None}

    `get_input_shardings()` gives a `PartitionSpec` per positional index or
    keyword name of the generated inputs. Without `get_mesh_axis_types()`,
    the axis types come from `MeshAxis.type`, and unset types are Explicit.

This module turns the declaration into a `jax.sharding.Mesh` over every device
of the run, places the inputs that `get_input_shardings()` names on their
`NamedSharding`, and copies outputs to the host for the correctness check.

  * One slice, one or more hosts: `jax.make_mesh` over `jax.devices()`. On
    more than one host, `jax.distributed.initialize` must run first, so that
    `jax.devices()` lists the devices of every host.
  * More than one slice: the part of each axis within a slice
    (`size / dcn_size`) is laid out over the inter-chip links, and the rest
    over the data-center network, with
    `jax.experimental.mesh_utils.create_hybrid_device_mesh`.

The mesh is never inferred from the inputs. It must use exactly the devices of
the run: a mesh of 4 devices on a run with 8 devices is an error, because the
idle devices make the measurement wrong. A task whose mesh needs more than one
chip leases the whole host (see `multihost_lib.chips_to_lease`), so its mesh
must use every device of the host.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import functools
import json
import math
import os
from typing import Any

import jax
from jax.experimental import mesh_utils
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import compare_lib
from xprof.xloop import harness_utils
from xprof.xloop import multihost_lib

# Names of the mesh hooks in the input generation code.
MESH_AXES_HOOK = "get_mesh_axes"
MESH_AXIS_TYPES_HOOK = "get_mesh_axis_types"
INPUT_SHARDINGS_HOOK = "get_input_shardings"

# The positional index or keyword name of a generated input, mapped to the
# entries of its `PartitionSpec`, or to None to leave the input where it is.
# One entry of a `PartitionSpec`: a mesh axis name, several, or None.
PartitionEntry = str | tuple[str, ...] | None

# A value that `json.dumps` accepts.
Json = Any

InputShardings = Mapping[int | str, Sequence[PartitionEntry] | None]

# How many placement functions `place` keeps, one per sharding.
_PLACEMENT_CACHE_SIZE = 256


class MeshError(ValueError):
  """The declared mesh does not fit the item or the devices of the run."""


def initialize_distributed(environ: Mapping[str, str] | None = None) -> bool:
  """Joins the multi-host JAX run that the parent set up, if any.

  A child calls this first, before it touches a device. It reads the
  variables of `multihost_lib.jax_child_env`. Cluster auto-detection stays
  off, so the values of the parent win over those of the platform.

  Args:
    environ: The environment. Defaults to `os.environ`.

  Returns:
    True if the child joined a run, False if the variables are not set.

  Raises:
    MeshError: If the coordinator is set but the process count or the process
      ID is not, or a value is not an integer.
  """
  if environ is None:
    environ = os.environ
  coordinator = environ.get(multihost_lib.COORDINATOR_ENV, "").strip()
  if not coordinator:
    return False
  required = (multihost_lib.NUM_PROCESSES_ENV, multihost_lib.PROCESS_ID_ENV)
  missing = [name for name in required if not environ.get(name, "").strip()]
  if missing:
    raise MeshError(
        f"{multihost_lib.COORDINATOR_ENV} is set, but {' and '.join(missing)}"
        f" is not. Set {multihost_lib.COORDINATOR_ENV},"
        f" {' and '.join(required)} together, or none of them."
    )
  values = {}
  for name, default in (
      (multihost_lib.NUM_PROCESSES_ENV, ""),
      (multihost_lib.PROCESS_ID_ENV, ""),
      (multihost_lib.INIT_TIMEOUT_ENV, "300"),
  ):
    raw = environ.get(name, default)
    try:
      values[name] = int(raw)
    except ValueError:
      raise MeshError(f"{name} must be an integer, got {raw!r}.") from None
  jax.distributed.initialize(
      coordinator_address=coordinator,
      num_processes=values[multihost_lib.NUM_PROCESSES_ENV],
      process_id=values[multihost_lib.PROCESS_ID_ENV],
      initialization_timeout=values[multihost_lib.INIT_TIMEOUT_ENV],
      cluster_detection_method="deactivate",
  )
  return True


@dataclasses.dataclass(frozen=True)
class Axis:
  """One axis of a declared mesh.

  Attributes:
    name: The axis name.
    size: The total length of the axis, as the item code sees it.
    axis_type: How JAX shards over the axis.
    dcn_size: The number of slices that the axis spans. 1 means that the axis
      stays within one slice. Always divides `size`.
  """

  name: str
  size: int
  axis_type: jax.sharding.AxisType = jax.sharding.AxisType.Explicit
  dcn_size: int = 1

  @property
  def ici_size(self) -> int:
    """The length of the part of the axis within one slice."""
    return self.size // self.dcn_size


@dataclasses.dataclass(frozen=True)
class MeshDeclaration:
  """The mesh that an input generation config declares.

  Attributes:
    axes: The axes, in the order that fixes the device assignment.
  """

  axes: tuple[Axis, ...]

  @property
  def names(self) -> tuple[str, ...]:
    """The axis names."""
    return tuple(axis.name for axis in self.axes)

  @property
  def sizes(self) -> tuple[int, ...]:
    """The total length of each axis."""
    return tuple(axis.size for axis in self.axes)

  @property
  def axis_types(self) -> tuple[jax.sharding.AxisType, ...]:
    """The `jax.sharding.AxisType` of each axis."""
    return tuple(axis.axis_type for axis in self.axes)

  @property
  def device_count(self) -> int:
    """The number of devices that the mesh uses, over all hosts and slices."""
    return math.prod(self.sizes)

  @property
  def ici_shape(self) -> tuple[int, ...]:
    """The shape of the mesh within one slice."""
    return tuple(axis.ici_size for axis in self.axes)

  @property
  def dcn_shape(self) -> tuple[int, ...]:
    """The shape of the mesh over the slices."""
    return tuple(axis.dcn_size for axis in self.axes)

  @property
  def slice_count(self) -> int:
    """The number of slices that the mesh spans."""
    return math.prod(self.dcn_shape)


def _make_declaration(axes: Sequence[Axis], source: str) -> MeshDeclaration:
  """Checks the axes and returns them as a declaration.

  Args:
    axes: The axes.
    source: Where the axes come from, for error messages.

  Returns:
    The declaration.

  Raises:
    MeshError: If there is no axis, a name repeats, a size is not positive or
      a `dcn_size` does not divide its size.
  """
  if not axes:
    raise MeshError(f"{source} declares no mesh axis.")
  names = [axis.name for axis in axes]
  if len(set(names)) != len(names) or not all(names):
    raise MeshError(
        f"{source} declares the axes {names}. Each axis needs a unique,"
        " non-empty name."
    )
  for axis in axes:
    if axis.size < 1:
      raise MeshError(
          f"{source} gives axis {axis.name!r} the size {axis.size}. Sizes"
          " must be positive."
      )
    if axis.dcn_size < 1 or axis.size % axis.dcn_size:
      raise MeshError(
          f"{source} gives axis {axis.name!r} the size {axis.size} and the"
          f" DCN size {axis.dcn_size}. The DCN size must divide the size."
      )
  return MeshDeclaration(axes=tuple(axes))


def _proto_axis_type(value: int) -> jax.sharding.AxisType | None:
  """Returns the `jax.sharding.AxisType` of a `MeshAxis.Type` value.

  Args:
    value: A `MeshAxis.Type` value.

  Returns:
    The axis type, or None for `TYPE_UNSPECIFIED`, which states no type.

  Raises:
    MeshError: If the value is not a known `MeshAxis.Type`.
  """
  if value == xloop_item_pb2.MeshAxis.TYPE_UNSPECIFIED:
    return None
  if value == xloop_item_pb2.MeshAxis.TYPE_AUTO:
    return jax.sharding.AxisType.Auto
  if value == xloop_item_pb2.MeshAxis.TYPE_EXPLICIT:
    return jax.sharding.AxisType.Explicit
  raise MeshError(
      f"InputGenerationConfig.mesh has the unknown MeshAxis.Type {value}."
      " Use TYPE_AUTO or TYPE_EXPLICIT."
  )


def from_mesh_spec(
    mesh_spec: xloop_item_pb2.MeshSpec | None,
) -> MeshDeclaration | None:
  """Reads a `MeshSpec` message of the item proto.

  Args:
    mesh_spec: The `InputGenerationConfig.mesh` message, or None.

  Returns:
    The declaration, or None if `mesh_spec` is None or has no axis, which
    means that the config runs on one device. An unset axis type is Explicit,
    as in `jax.make_mesh`.

  Raises:
    MeshError: If the axes are not valid. A `dcn_size` of 0 means that the
      axis stays within one slice. A negative one is not valid.
  """
  if mesh_spec is None or not mesh_spec.axes:
    return None
  axes = []
  for axis in mesh_spec.axes:
    axis_type = _proto_axis_type(axis.type)
    axes.append(
        Axis(
            name=axis.name,
            size=axis.size,
            axis_type=(
                jax.sharding.AxisType.Explicit
                if axis_type is None
                else axis_type
            ),
            dcn_size=axis.dcn_size if axis.dcn_size else 1,
        )
    )
  return _make_declaration(axes, "InputGenerationConfig.mesh")


def _hook(namespace: Mapping[str, Any], name: str) -> Callable[[], Any] | None:
  """Returns a hook of the input generation code, or None if it is undefined.

  Args:
    namespace: The globals of the executed input generation code.
    name: The name of the hook.

  Raises:
    MeshError: If the name is bound to something that cannot be called.
  """
  hook = namespace.get(name)
  if hook is not None and not callable(hook):
    raise MeshError(
        f"{name} must be a function, but the input generation code binds it"
        f" to a {type(hook).__name__}."
    )
  return hook


def _call_hook(hook: Callable[[], Any], name: str) -> Any:
  """Calls a hook and turns its errors into `MeshError`."""
  try:
    return hook()
  except MeshError:
    raise
  except Exception as e:
    raise MeshError(f"{name}() raised {type(e).__name__}: {e}") from e


def _hook_axes(mesh_axes: Any) -> dict[str, int]:
  """Checks what `get_mesh_axes()` returns.

  Args:
    mesh_axes: The value that the hook returned.

  Returns:
    The size of each axis, by name, in order.

  Raises:
    MeshError: If the value is not a mapping of names to positive integers.
  """
  if not isinstance(mesh_axes, Mapping):
    raise MeshError(
        f"{MESH_AXES_HOOK}() must return a mapping of axis name to axis size,"
        f" got {mesh_axes!r}."
    )
  for name, size in mesh_axes.items():
    if not isinstance(name, str):
      raise MeshError(
          f"{MESH_AXES_HOOK}() names an axis {name!r}. Axis names must be"
          " strings."
      )
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, np.integer))
        or size < 1
    ):
      raise MeshError(
          f"{MESH_AXES_HOOK}() gives axis {name!r} the size {size!r}. Sizes"
          " must be positive integers."
      )
  return {name: int(size) for name, size in mesh_axes.items()}


def _hook_axis_types(
    axis_types: Any, names: tuple[str, ...]
) -> tuple[jax.sharding.AxisType, ...]:
  """Checks what `get_mesh_axis_types()` returns.

  Args:
    axis_types: The value that the hook returned.
    names: The axis names of `get_mesh_axes()`.

  Returns:
    One axis type per axis.

  Raises:
    MeshError: If the value is not a sequence of one Auto or Explicit
      `jax.sharding.AxisType` per axis.
  """
  allowed = (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Explicit)
  if not isinstance(axis_types, (tuple, list)) or not all(
      isinstance(t, jax.sharding.AxisType) and t in allowed for t in axis_types
  ):
    raise MeshError(
        f"{MESH_AXIS_TYPES_HOOK}() must return a tuple of"
        " jax.sharding.AxisType.Auto or .Explicit entries, got"
        f" {axis_types!r}."
    )
  if len(axis_types) != len(names):
    raise MeshError(
        f"{MESH_AXIS_TYPES_HOOK}() returned {len(axis_types)} types for the"
        f" {len(names)} mesh axes {names}."
    )
  return tuple(axis_types)


def from_hooks(namespace: Mapping[str, Any]) -> MeshDeclaration | None:
  """Reads the mesh hooks of the input generation code.

  Args:
    namespace: The globals of the executed input generation code.

  Returns:
    The declaration, or None if the code defines no mesh hook. Hooks cannot
    declare DCN axes. The DCN axes come from `InputGenerationConfig.mesh`.
    Without `get_mesh_axis_types()`, every axis is Explicit.

  Raises:
    MeshError: If `get_mesh_axis_types()` or `get_input_shardings()` is defined
      without `get_mesh_axes()`, if a hook is not a function or raises, or if
      the hooks return values that are not valid or do not fit together.
  """
  axes_hook = _hook(namespace, MESH_AXES_HOOK)
  types_hook = _hook(namespace, MESH_AXIS_TYPES_HOOK)
  shardings_hook = _hook(namespace, INPUT_SHARDINGS_HOOK)
  if axes_hook is None:
    if types_hook is not None or shardings_hook is not None:
      raise MeshError(
          f"The input generation code defines {MESH_AXIS_TYPES_HOOK}() or"
          f" {INPUT_SHARDINGS_HOOK}() but not {MESH_AXES_HOOK}(). Declare the"
          f' mesh axes, e.g. def {MESH_AXES_HOOK}(): return {{"x": 8}}.'
      )
    return None
  mesh_axes = _hook_axes(_call_hook(axes_hook, MESH_AXES_HOOK))
  names = tuple(mesh_axes)
  axis_types = (jax.sharding.AxisType.Explicit,) * len(names)
  if types_hook is not None:
    axis_types = _hook_axis_types(
        _call_hook(types_hook, MESH_AXIS_TYPES_HOOK), names
    )
  axes = [
      Axis(name=name, size=mesh_axes[name], axis_type=axis_type)
      for name, axis_type in zip(names, axis_types, strict=True)
  ]
  return _make_declaration(axes, f"{MESH_AXES_HOOK}()")


def resolve(
    mesh_spec: xloop_item_pb2.MeshSpec | None, namespace: Mapping[str, Any]
) -> MeshDeclaration | None:
  """Combines the declaration of the proto and of the hooks.

  The hooks give the axis names and sizes when they are defined, as the item
  code sees them. The proto gives the DCN size of each axis. When both are
  set, they must name the same axes with the same sizes.

  An axis type that the proto sets (`TYPE_AUTO` or `TYPE_EXPLICIT`) wins over
  the Explicit default of hooks without `get_mesh_axis_types()`. When both
  set the types, they must agree. When the proto leaves a type unset, the
  hooks decide it.

  Args:
    mesh_spec: The `InputGenerationConfig.mesh` message, or None.
    namespace: The globals of the executed input generation code.

  Returns:
    The declaration, or None if neither declares a mesh.

  Raises:
    MeshError: If the two declarations disagree, or either one is not valid.
  """
  from_proto = from_mesh_spec(mesh_spec)
  from_code = from_hooks(namespace)
  if from_code is None:
    return from_proto
  if from_proto is None or mesh_spec is None:
    return from_code
  if (from_proto.names, from_proto.sizes) != (
      from_code.names,
      from_code.sizes,
  ):
    raise MeshError(
        "InputGenerationConfig.mesh declares"
        f" {dict(zip(from_proto.names, from_proto.sizes))}, but"
        f" {MESH_AXES_HOOK}() returns"
        f" {dict(zip(from_code.names, from_code.sizes))}. Make them the same."
    )
  code_sets_types = namespace.get(MESH_AXIS_TYPES_HOOK) is not None
  axes = []
  mismatched = []
  for code_axis, proto_axis, spec_axis in zip(
      from_code.axes, from_proto.axes, mesh_spec.axes, strict=True
  ):
    axis_type = code_axis.axis_type
    proto_type = _proto_axis_type(spec_axis.type)
    if proto_type is not None:
      if code_sets_types and proto_type != axis_type:
        mismatched.append(code_axis.name)
      axis_type = proto_type
    axes.append(
        dataclasses.replace(
            code_axis, axis_type=axis_type, dcn_size=proto_axis.dcn_size
        )
    )
  if mismatched:
    raise MeshError(
        "InputGenerationConfig.mesh declares the axis types"
        f" {dict(zip(from_proto.names, from_proto.axis_types))}, but"
        f" {MESH_AXIS_TYPES_HOOK}() returns"
        f" {dict(zip(from_code.names, from_code.axis_types))} (they differ"
        f" for {mismatched}). Make them the same."
    )
  return _make_declaration(axes, "InputGenerationConfig.mesh")


def input_shardings_from_hooks(namespace: Mapping[str, Any]) -> InputShardings:
  """Returns what `get_input_shardings()` returns, or {} if it is undefined.

  Args:
    namespace: The globals of the executed input generation code.

  Raises:
    MeshError: If the hook is not a function, raises, or does not return a
      mapping.
  """
  hook = _hook(namespace, INPUT_SHARDINGS_HOOK)
  if hook is None:
    return {}
  shardings = _call_hook(hook, INPUT_SHARDINGS_HOOK)
  if not isinstance(shardings, Mapping):
    raise MeshError(
        f"{INPUT_SHARDINGS_HOOK}() must return a mapping of input to"
        f" PartitionSpec entries, got {shardings!r}."
    )
  return dict(shardings)


def _uses_slice_index(devices: Sequence[Any]) -> bool:
  """Returns whether the `slice_index` of `devices` names their TPU slice.

  Only TPU devices carry a meaningful slice index. Other platforms may give
  each process its own index, which does not mean a separate slice.

  Args:
    devices: JAX devices.

  Returns:
    True for TPU devices that have a `slice_index`.
  """
  return (
      bool(devices)
      and devices[0].platform == "tpu"
      and hasattr(devices[0], "slice_index")
  )


def slice_count(devices: Sequence[Any]) -> int:
  """Returns the number of TPU slices that `devices` belong to.

  Args:
    devices: JAX devices.

  Returns:
    The number of distinct `slice_index` values of TPU devices, else 1.
  """
  if not _uses_slice_index(devices):
    return 1
  return len({device.slice_index for device in devices})


def check_devices(
    declaration: MeshDeclaration, device_count: int, num_slices: int = 1
) -> None:
  """Checks that a declaration fits the devices of the run.

  Args:
    declaration: The declared mesh.
    device_count: The number of devices of the run, over all hosts.
    num_slices: The number of slices of the run.

  Raises:
    MeshError: If the mesh does not use exactly `device_count` devices, or if
      its DCN axes do not span exactly `num_slices` slices.
  """
  axes = dict(zip(declaration.names, declaration.sizes))
  if declaration.device_count != device_count:
    raise MeshError(
        f"The item declares a {axes} mesh ({declaration.device_count}"
        f" devices), but the run has {device_count} devices. The mesh must use"
        " exactly the devices of the run. Run it on"
        f" {declaration.device_count} devices."
    )
  if declaration.slice_count != num_slices:
    raise MeshError(
        f"The item declares DCN sizes {declaration.dcn_shape}"
        f" ({declaration.slice_count} slices) for the axes"
        f" {declaration.names}, but the run has {num_slices} slices. Set"
        " MeshAxis.dcn_size so that the DCN axes span every slice."
    )


def hybrid_device_array(
    declaration: MeshDeclaration, devices: Sequence[Any]
) -> np.ndarray:
  """Lays out `devices` in the shape of a mesh that spans several slices.

  TPU devices are grouped by slice. Devices of other platforms are grouped by
  process, so that a run of several local processes can stand in for a run
  of several slices in tests.

  Args:
    declaration: The declared mesh, with at least one axis over DCN.
    devices: Every device of the run, as `jax.devices()` lists them.

  Returns:
    An array of devices with the shape `declaration.sizes`. Along each axis,
    the devices of one slice are contiguous.

  Raises:
    MeshError: If the mesh does not fit the devices.
  """
  by_slice = _uses_slice_index(devices)
  if by_slice:
    num_slices = slice_count(devices)
  else:
    num_slices = len({device.process_index for device in devices})
  check_devices(declaration, len(devices), num_slices)
  return mesh_utils.create_hybrid_device_mesh(
      declaration.ici_shape,
      declaration.dcn_shape,
      devices,
      process_is_granule=not by_slice,
  )


def build_mesh(
    declaration: MeshDeclaration,
    devices: Sequence[Any] | None = None,
    physical_order: bool = True,
) -> jax.sharding.Mesh:
  """Builds the mesh of an item over the devices of the run.

  Args:
    declaration: The declared mesh.
    devices: The devices to use. Defaults to `jax.devices()`, which on more than
      one host lists every host's devices once `jax.distributed` is initialized.
    physical_order: Whether to order the devices of a mesh within one slice
      along the chip links, as `jax.make_mesh` does. False keeps the order of
      `devices`: the order of a mesh that item code builds itself over
      `jax.devices()`. A mesh over several slices is always a hybrid mesh.

  Returns:
    The mesh, with the declared axis names and types.

  Raises:
    MeshError: If the mesh does not fit the devices: a mesh within one slice
      on a run of several slices (declare `MeshAxis.dcn_size`), DCN axes on
      a run of one slice, or a device count that is not the run's.
  """
  if devices is None:
    devices = jax.devices()
  if declaration.slice_count > 1:
    array = hybrid_device_array(declaration, devices)
  else:
    check_devices(declaration, len(devices), slice_count(devices))
    if not physical_order:
      array = np.asarray(list(devices), dtype=object).reshape(declaration.sizes)
    elif _uses_slice_index(devices):
      # Orders the devices along the physical links of the chips.
      return jax.make_mesh(
          declaration.sizes,
          declaration.names,
          axis_types=declaration.axis_types,
          devices=devices,
      )
    else:
      array = mesh_utils.create_device_mesh(declaration.sizes, devices)
  return jax.sharding.Mesh(
      array, declaration.names, axis_types=declaration.axis_types
  )


def _project_spec(
    spec: jax.sharding.PartitionSpec,
    axis_types: Mapping[str, jax.sharding.AxisType],
    axis_type: jax.sharding.AxisType,
) -> jax.sharding.PartitionSpec:
  """Returns `spec`, keeping only the mesh axes of type `axis_type`."""
  entries = []
  for entry in spec:
    if entry is None:
      names = ()
    elif isinstance(entry, tuple):
      names = entry
    else:
      names = (entry,)
    kept = tuple(name for name in names if axis_types[name] == axis_type)
    entries.append(kept or None)
  return jax.sharding.PartitionSpec(*entries)


def _check_axis_order(
    mesh: jax.sharding.Mesh, sharding: jax.sharding.NamedSharding
) -> None:
  """Rejects a dimension sharded over an Auto axis before an Explicit one.

  Under jit, `place` lays out the Explicit axes with `reshard` and then the
  Auto axes with `with_sharding_constraint`, which merges them after the
  Explicit axes of each dimension. The other order cannot be built that way.

  Args:
    mesh: The mesh.
    sharding: The sharding to check.

  Raises:
    MeshError: If a dimension lists an Auto axis before an Explicit axis.
  """
  axis_types = dict(zip(mesh.axis_names, mesh.axis_types))
  for entry in sharding.spec:
    auto_axis = None
    for name in entry if isinstance(entry, tuple) else ():
      if mesh.shape[name] == 1:
        continue
      if axis_types[name] == jax.sharding.AxisType.Auto:
        auto_axis = name
      elif auto_axis is not None:
        raise MeshError(
            f"{INPUT_SHARDINGS_HOOK}() gives the spec {tuple(sharding.spec)},"
            f" which shards one dimension over the Auto axis {auto_axis!r}"
            f" before the Explicit axis {name!r}. List the Explicit axes of"
            " a dimension first."
        )


@functools.lru_cache(maxsize=_PLACEMENT_CACHE_SIZE)
def _placement_function(
    sharding: jax.sharding.NamedSharding,
) -> Callable[[Any], Any]:
  """Returns a jitted identity whose outputs are on `sharding`.

  `jax.jit` compiles it once per input structure, shape and dtype. One
  function per sharding thus keeps eager placement from compiling again for
  every sample.

  Args:
    sharding: The output sharding.
  """
  return jax.jit(lambda tree: tree, out_shardings=sharding)


def place(
    value: Any,
    mesh: jax.sharding.Mesh,
    spec: Sequence[PartitionEntry],
    traced: bool = False,
) -> Any:
  """Puts `value` on `NamedSharding(mesh, PartitionSpec(*spec))`.

  Outside jit, a jitted identity with that output sharding places `value`
  exactly. Inside jit, `jax.device_put` onto a `NamedSharding` can lower to
  nothing, so the compiler could lay the input out differently from the
  declaration. There, `jax.sharding.reshard` places the Explicit axes of the
  spec and `jax.lax.with_sharding_constraint` its Auto axes.

  Args:
    value: An array or a pytree of arrays. The spec applies to each leaf.
    mesh: The mesh.
    spec: The entries of the `PartitionSpec`.
    traced: Whether the caller runs under jit. A leaf that does not depend on
      the traced inputs (for example a NumPy constant) is then placed the jit
      way too, so that it gets the declared sharding inside the program.

  Returns:
    `value`, placed.

  Raises:
    MeshError: If the spec lists an Auto axis before an Explicit axis in one
      dimension.
  """
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))
  _check_axis_order(mesh, sharding)
  leaves = jax.tree.leaves(value)
  if not leaves:
    return value
  if not traced and not any(
      isinstance(leaf, jax.core.Tracer) for leaf in leaves
  ):
    return _placement_function(sharding)(value)
  value = jax.tree.map(jnp.asarray, value)
  axis_types = dict(zip(mesh.axis_names, mesh.axis_types))
  if jax.sharding.AxisType.Explicit in mesh.axis_types:
    value = jax.sharding.reshard(
        value,
        jax.sharding.NamedSharding(
            mesh,
            _project_spec(
                sharding.spec, axis_types, jax.sharding.AxisType.Explicit
            ),
        ),
    )
  if jax.sharding.AxisType.Auto in mesh.axis_types:
    value = jax.lax.with_sharding_constraint(
        value,
        jax.sharding.NamedSharding(
            mesh,
            _project_spec(
                sharding.spec, axis_types, jax.sharding.AxisType.Auto
            ),
        ),
    )
  return value


def place_inputs(
    mesh: jax.sharding.Mesh,
    input_shardings: InputShardings,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    traced: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
  """Places each generated input that `input_shardings` names.

  Args:
    mesh: The mesh.
    input_shardings: What `get_input_shardings()` returns.
    args: The positional inputs of one sample.
    kwargs: The keyword inputs of one sample.
    traced: See `place`.

  Returns:
    The inputs, with the named ones placed. Inputs that are not named, or that
    are named with a None spec, are returned unchanged.

  Raises:
    MeshError: If `input_shardings` names an input that the generator did not
      return, or names an input by a bool.
  """
  placed_args = list(args)
  placed_kwargs = dict(kwargs)
  for key, spec in input_shardings.items():
    if isinstance(key, bool):
      raise MeshError(
          f"{INPUT_SHARDINGS_HOOK}() names input {key!r}. Name inputs by"
          " positional index or by keyword, not by a bool."
      )
    if isinstance(key, int) and 0 <= key < len(placed_args):
      if spec is not None:
        placed_args[key] = place(placed_args[key], mesh, spec, traced=traced)
    elif isinstance(key, str) and key in placed_kwargs:
      if spec is not None:
        placed_kwargs[key] = place(
            placed_kwargs[key], mesh, spec, traced=traced
        )
    else:
      raise MeshError(
          f"{INPUT_SHARDINGS_HOOK}() names input {key!r}, which the input"
          f" generator does not return. It returned {len(placed_args)}"
          f" positional inputs and the keywords {sorted(placed_kwargs)}."
      )
  return placed_args, placed_kwargs


def with_placed_inputs(
    generator: Callable[..., tuple[Sequence[Any], Mapping[str, Any]]],
    mesh: jax.sharding.Mesh,
    input_shardings: InputShardings,
) -> Callable[..., tuple[list[Any], dict[str, Any]]]:
  """Wraps an input generator so that its named inputs come out placed.

  This is the input hook that puts sharded inputs on the mesh before timing
  starts.

  Args:
    generator: Returns `(args, kwargs)` for a random key, and optionally takes a
      `sample_index` keyword.
    mesh: The mesh.
    input_shardings: What `get_input_shardings()` returns.

  Returns:
    A generator with the same signature.
  """
  if harness_utils.accepts_kwarg(generator, "sample_index"):

    def placed_with_index(
        random_key: jax.Array, *, sample_index: int | jax.Array
    ) -> tuple[list[Any], dict[str, Any]]:
      args, kwargs = generator(random_key, sample_index=sample_index)
      traced = isinstance(random_key, jax.core.Tracer) or isinstance(
          sample_index, jax.core.Tracer
      )
      return place_inputs(mesh, input_shardings, args, kwargs, traced=traced)

    return placed_with_index

  def placed(random_key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    args, kwargs = generator(random_key)
    return place_inputs(
        mesh,
        input_shardings,
        args,
        kwargs,
        traced=isinstance(random_key, jax.core.Tracer),
    )

  return placed


def check_no_undeclared_multi_device_inputs(
    args: Sequence[Any], kwargs: Mapping[str, Any]
) -> None:
  """Rejects inputs on more than one device when no mesh is declared.

  Args:
    args: The positional inputs of one sample.
    kwargs: The keyword inputs of one sample.

  Raises:
    MeshError: If an input array is committed to more than one device.
  """
  for leaf in jax.tree.leaves((list(args), dict(kwargs))):
    if isinstance(leaf, jax.core.Tracer) or not isinstance(
        leaf, (jax.Array, jax.ShapeDtypeStruct)
    ):
      continue
    sharding = leaf.sharding
    if sharding is not None and len(sharding.device_set) > 1:
      raise MeshError(
          "The input generator returned an array on"
          f" {len(sharding.device_set)} devices, but the input generation code"
          f" declares no mesh. Declare {MESH_AXES_HOOK}() (and"
          f" {INPUT_SHARDINGS_HOOK}() to place inputs) instead of placing"
          " inputs on a mesh in the generator."
      )


def mesh_for_config(
    mesh_spec: xloop_item_pb2.MeshSpec | None,
    namespace: Mapping[str, Any],
    devices: Sequence[Any] | None = None,
) -> jax.sharding.Mesh | None:
  """Builds the mesh that an input generation config declares, if any.

  This is what a JAX child calls after it has executed the input generation
  code, and after `initialize_distributed` in a multi-host run.

  Args:
    mesh_spec: The `InputGenerationConfig.mesh` message, or None.
    namespace: The globals of the executed input generation code.
    devices: The devices of the run. Defaults to `jax.devices()`.

  Returns:
    The mesh over every device of the run, or None if the config declares no
    mesh. Without `get_input_shardings()`, the devices of a mesh within one
    slice stay in the order of `devices`, as in a mesh that the generator
    builds over `jax.devices()`. With it, they follow the chip links.

  Raises:
    MeshError: If the declaration is not valid or does not fit the devices.
      When only the hooks declare the mesh, the message also says to set
      `InputGenerationConfig.mesh`: the engine reads the chip count of a task
      from it, without running item code.
  """
  declaration = resolve(mesh_spec, namespace)
  if declaration is None:
    return None
  # Without `get_input_shardings()`, the generator may shard its own inputs
  # over `jax.devices()`. The context mesh then keeps that order, so that
  # `jax.jit` accepts the inputs with it.
  physical_order = INPUT_SHARDINGS_HOOK in namespace
  try:
    return build_mesh(declaration, devices, physical_order=physical_order)
  except MeshError as e:
    if mesh_spec is not None and mesh_spec.axes:
      raise
    raise MeshError(
        f"{e} The engine leases chips from InputGenerationConfig.mesh, which"
        f" this config does not set. Set it to the axes of {MESH_AXES_HOOK}()."
    ) from e


def guard_undeclared_inputs(
    generator: Callable[..., tuple[Sequence[Any], Mapping[str, Any]]],
) -> Callable[..., Any]:
  """Wraps the input generator of a config without a mesh.

  On a run with one device there is nothing to check, and `generator` is
  returned as it is. Otherwise the wrapper rejects inputs placed on more than
  one device (see `check_no_undeclared_multi_device_inputs`).

  Args:
    generator: Returns `(args, kwargs)` for a random key, and optionally takes a
      `sample_index` keyword.

  Returns:
    A generator with the same signature.
  """
  if jax.device_count() <= 1:
    return generator
  if harness_utils.accepts_kwarg(generator, "sample_index"):

    def checked_with_index(
        random_key: jax.Array, *, sample_index: int | jax.Array
    ) -> tuple[Sequence[Any], Mapping[str, Any]]:
      args, kwargs = generator(random_key, sample_index=sample_index)
      check_no_undeclared_multi_device_inputs(args, kwargs)
      return args, kwargs

    return checked_with_index

  def checked(
      random_key: jax.Array,
  ) -> tuple[Sequence[Any], Mapping[str, Any]]:
    args, kwargs = generator(random_key)
    check_no_undeclared_multi_device_inputs(args, kwargs)
    return args, kwargs

  return checked


def inputs_for_mesh(
    mesh: jax.sharding.Mesh | None,
    namespace: Mapping[str, Any],
    generator: Callable[..., tuple[Sequence[Any], Mapping[str, Any]]],
) -> Callable[..., Any]:
  """Returns the input generator that a JAX child times with.

  Args:
    mesh: The mesh of the config, from `mesh_for_config`, or None.
    namespace: The globals of the executed input generation code.
    generator: What `get_input_generator()` returned.

  Returns:
    With a mesh, `generator` with the inputs that `get_input_shardings()` names
    placed on the mesh, and inputs on another mesh moved onto it (see
    `move_inputs_to_mesh`). The generator itself runs with a context mesh in
    the order of `jax.devices()` (see `device_order_mesh`), so that it can
    place inputs on a mesh of its own over `jax.devices()`. Without a mesh,
    `guard_undeclared_inputs(generator)`.
  """
  if mesh is None:
    return guard_undeclared_inputs(generator)
  generator = _generated_in_device_order(generator, mesh)
  # First onto the item's mesh, so that the placement below never mixes the
  # generator's own device order with the item's.
  generator = _moved_to_mesh(generator, mesh)
  input_shardings = input_shardings_from_hooks(namespace)
  if input_shardings:
    generator = with_placed_inputs(generator, mesh, input_shardings)
  return generator


def move_inputs_to_mesh(
    args: Sequence[Any], kwargs: Mapping[str, Any], mesh: jax.sharding.Mesh
) -> tuple[list[Any], dict[str, Any]]:
  """Moves inputs that the generator placed on another mesh onto `mesh`.

  A generator may build a mesh of its own, for example over `jax.devices()`,
  with the devices of the item's mesh in another order. `jax.jit` refuses to
  mix the two, so such an input is put on the item's mesh with the same
  `PartitionSpec`, which keeps its values. The engine generates inputs before
  any timed region, so the move is never timed.

  Args:
    args: The positional inputs of one sample.
    kwargs: The keyword inputs of one sample.
    mesh: The item's mesh.

  Returns:
    The inputs, with the moved ones replaced.

  Raises:
    MeshError: If an input on several devices is not on a `NamedSharding`
      whose axes `mesh` has, with the same sizes.
  """
  moved_args, moved_kwargs = jax.tree.map(
      functools.partial(_move_leaf, mesh=mesh), (list(args), dict(kwargs))
  )
  return list(moved_args), dict(moved_kwargs)


def _move_leaf(leaf: Any, mesh: jax.sharding.Mesh) -> Any:
  """Moves one input onto `mesh`; see `move_inputs_to_mesh`."""
  if isinstance(leaf, jax.core.Tracer) or not isinstance(leaf, jax.Array):
    return leaf
  sharding = leaf.sharding
  if len(sharding.device_set) <= 1:
    return leaf
  if isinstance(sharding, jax.sharding.NamedSharding):
    own = sharding.mesh
    if (
        own.axis_names == mesh.axis_names
        and own.axis_types == mesh.axis_types
        and np.array_equal(own.devices, mesh.devices)
    ):
      return leaf
    if all(mesh.shape.get(name) == size for name, size in own.shape.items()):
      return jax.device_put(
          leaf, jax.sharding.NamedSharding(mesh, sharding.spec)
      )
  raise MeshError(
      "The input generator placed an input on devices that the engine cannot"
      f" map onto the item's mesh. Name the inputs in {INPUT_SHARDINGS_HOOK}(),"
      f" or place them on a mesh with the axes of {MESH_AXES_HOOK}()."
  )


def device_order_mesh(mesh: jax.sharding.Mesh) -> jax.sharding.Mesh | None:
  """Returns `mesh` with its devices in the order of `jax.devices()`.

  Args:
    mesh: The item's mesh.

  Returns:
    A mesh with the same axis names, sizes and types, or None if the devices
    of `mesh` are already in that order.
  """
  own = list(mesh.devices.flat)
  members = set(own)
  ordered = [device for device in jax.devices() if device in members]
  if len(ordered) != len(own) or ordered == own:
    return None
  return jax.sharding.Mesh(
      np.asarray(ordered, dtype=object).reshape(mesh.devices.shape),
      mesh.axis_names,
      axis_types=mesh.axis_types,
  )


def _generated_in_device_order(
    generator: Callable[..., Any], mesh: jax.sharding.Mesh
) -> Callable[..., Any]:
  """Runs a generator with a context mesh in the order of `jax.devices()`.

  The item's mesh may order its devices along the chip links. A generator that
  places inputs on a mesh of its own over `jax.devices()` would then fail in
  `jax.device_put`, which refuses a sharding whose devices are in another
  order than those of the context mesh. The inputs move onto the item's mesh
  afterwards, before any timed region.

  Args:
    generator: The input generator.
    mesh: The item's mesh.

  Returns:
    A generator with the same signature.
  """
  order = device_order_mesh(mesh)
  if order is None:
    return generator

  def context(*values: Any) -> Any:
    if any(isinstance(value, jax.core.Tracer) for value in values):
      return contextlib.nullcontext()
    return jax.set_mesh(order)

  def onto_order(value: Any) -> Any:
    # A key that is replicated over the item's mesh, for example because it
    # was made under that context mesh, is replicated over `order` instead.
    if (
        isinstance(value, jax.Array)
        and not isinstance(value, jax.core.Tracer)
        and len(value.sharding.device_set) > 1
        and value.sharding.is_fully_replicated
    ):
      return jax.device_put(
          value,
          jax.sharding.NamedSharding(order, jax.sharding.PartitionSpec()),
      )
    return value

  if harness_utils.accepts_kwarg(generator, "sample_index"):

    def ordered_with_index(
        random_key: jax.Array, *, sample_index: int | jax.Array
    ) -> Any:
      with context(random_key, sample_index):
        return generator(
            onto_order(random_key), sample_index=onto_order(sample_index)
        )

    return ordered_with_index

  def ordered(random_key: jax.Array) -> Any:
    with context(random_key):
      return generator(onto_order(random_key))

  return ordered


def _moved_to_mesh(
    generator: Callable[..., Any], mesh: jax.sharding.Mesh
) -> Callable[..., Any]:
  """Wraps a generator so that its inputs are on `mesh`."""
  if harness_utils.accepts_kwarg(generator, "sample_index"):

    def moved_with_index(
        random_key: jax.Array, *, sample_index: int | jax.Array
    ) -> tuple[list[Any], dict[str, Any]]:
      args, kwargs = generator(random_key, sample_index=sample_index)
      return move_inputs_to_mesh(args, kwargs, mesh)

    return moved_with_index

  def moved(random_key: jax.Array) -> tuple[list[Any], dict[str, Any]]:
    args, kwargs = generator(random_key)
    return move_inputs_to_mesh(args, kwargs, mesh)

  return moved


def _global_host_array(leaf: jax.Array) -> np.ndarray:
  """Returns a `jax.Array` as a NumPy array of its global value."""
  if leaf.is_fully_addressable:
    return np.asarray(leaf)
  return np.asarray(multihost_utils.process_allgather(leaf, tiled=True))


def _leaf_to_host(leaf: Any) -> Any:
  """Returns a `jax.Array` leaf on the host; see `gather_to_host`."""
  if not isinstance(leaf, jax.Array):
    return leaf
  if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
    return compare_lib.HostKeys(
        str(leaf.dtype), _global_host_array(jax.random.key_data(leaf))
    )
  return _global_host_array(leaf)


def gather_to_host(tree: Any) -> Any:
  """Copies every array leaf of `tree` to the host, whole.

  An array that spans devices of other hosts is gathered from all of them with
  `jax.experimental.multihost_utils.process_allgather`, so every host gets the
  global value. Every host must call this with the same tree.

  Args:
    tree: A pytree, for example the outputs of one sample.

  Returns:
    The tree with each `jax.Array` leaf replaced by a NumPy array of its global
    value. A leaf of typed PRNG keys becomes `compare_lib.HostKeys`, which
    keeps the key implementation. Other leaves are returned unchanged.
  """
  return jax.tree.map(_leaf_to_host, tree)


def process_allgather_json(payload: Json) -> list[Json]:
  """Gathers a small JSON value from every process.

  For small data such as fingerprints, input digests and statuses. Every
  process must call this at the same point.

  Args:
    payload: A value that `json.dumps` accepts.

  Returns:
    The payload of each process, indexed by `jax.process_index()`.
  """
  data = np.frombuffer(
      json.dumps(payload, sort_keys=True).encode("utf-8"), dtype=np.uint8
  )
  lengths = np.asarray(
      multihost_utils.process_allgather(np.array([data.size], np.int32))
  ).reshape(-1)
  padded = np.zeros(int(lengths.max()), np.uint8)
  padded[: data.size] = data
  gathered = np.asarray(multihost_utils.process_allgather(padded)).reshape(
      len(lengths), -1
  )
  return [
      json.loads(bytes(row[: int(length)]).decode("utf-8"))
      for row, length in zip(gathered, lengths, strict=True)
  ]
