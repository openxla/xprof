"""Shared XSpace and HloProto builders for op_category unit tests."""

from collections.abc import Mapping
from typing import Any

from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal.oss import xplane_proto


def new_space(hostname: str = "") -> Any:
  """Returns a new XSpace message with an optional hostname."""
  space = xplane_proto.xspace_class()()
  if hostname:
    space.hostnames.append(hostname)
  return space


def new_hlo(name: str, module_id: int = 1) -> Any:
  """Returns a new HloProto message with its module name and id set."""
  proto = hlo_op_loader.hlo_proto_class()()
  proto.hlo_module.name = name
  proto.hlo_module.id = module_id
  return proto


class PlaneBuilder:
  """Adds lines, metadata, and events to one XPlane message."""

  def __init__(self, plane: Any):
    """Initializes the instance."""
    self.plane = plane
    self._next_stat_id = 1
    self._next_event_id = 1
    self._stat_ids: dict[str, int] = {}

  def stat_id(self, name: str) -> int:
    """Returns or allocates a stat metadata id for `name`."""
    existing = self._stat_ids.get(name)
    if existing is not None:
      return existing
    sid = self._next_stat_id
    self._next_stat_id += 1
    meta = self.plane.stat_metadata[sid]
    meta.id = sid
    meta.name = name
    self._stat_ids[name] = sid
    return sid

  def set_stat(self, container: Any, name: str, value: Any) -> None:
    """Appends one typed XStat to `container`."""
    stat = container.add()
    stat.metadata_id = self.stat_id(name)
    if isinstance(value, bytes):
      stat.bytes_value = value
    elif isinstance(value, str):
      stat.str_value = value
    elif isinstance(value, float):
      stat.double_value = value
    elif isinstance(value, int):
      if value < 0:
        stat.int64_value = value
      else:
        stat.uint64_value = value

  def line(self, name: str, *, timestamp_ns: int = 0) -> Any:
    """Adds and returns a new XLine on the plane."""
    return self.plane.lines.add(name=name, timestamp_ns=timestamp_ns)

  def event(
      self,
      line: Any,
      name: str,
      *,
      offset_ps: int | None = 0,
      duration_ps: int = 1000,
      display_name: str = "",
      meta_stats: Mapping[str, Any] | None = None,
      stats: Mapping[str, Any] | None = None,
      num_occurrences: int | None = None,
  ) -> Any:
    """Adds one XEvent with fresh event metadata."""
    mid = self._next_event_id
    self._next_event_id += 1
    meta = self.plane.event_metadata[mid]
    meta.id = mid
    meta.name = name
    if display_name:
      meta.display_name = display_name
    for key, value in (meta_stats or {}).items():
      self.set_stat(meta.stats, key, value)
    ev = line.events.add(metadata_id=mid, duration_ps=duration_ps)
    if num_occurrences is not None:
      ev.num_occurrences = num_occurrences
    elif offset_ps is not None:
      ev.offset_ps = offset_ps
    for key, value in (stats or {}).items():
      self.set_stat(ev.stats, key, value)
    return ev
