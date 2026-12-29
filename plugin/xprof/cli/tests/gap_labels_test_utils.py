"""XSpace builders shared by the gap label tests."""

from collections.abc import Sequence
from typing import Any

from xprof.cli.internal.oss import xplane_proto

PS_PER_US = 1_000_000


class PlaneBuilder:
  """Adds lines and events with integer stats to one XPlane."""

  def __init__(self, plane: Any):
    self._plane = plane
    self._event_ids: dict[str, int] = {}
    self._stat_ids: dict[str, int] = {}

  def line(self, name: str) -> Any:
    return self._plane.lines.add(name=name, timestamp_ns=0)

  def _stat_id(self, name: str) -> int:
    if name not in self._stat_ids:
      stat_id = len(self._stat_ids) + 1
      self._stat_ids[name] = stat_id
      self._plane.stat_metadata[stat_id].id = stat_id
      self._plane.stat_metadata[stat_id].name = name
    return self._stat_ids[name]

  def event(
      self,
      line: Any,
      name: str,
      start_us: float,
      end_us: float,
      **stats: int | str,
  ) -> None:
    """Adds an event on `line` from `start_us` to `end_us` with `stats`."""
    if name not in self._event_ids:
      event_id = len(self._event_ids) + 1
      self._event_ids[name] = event_id
      self._plane.event_metadata[event_id].id = event_id
      self._plane.event_metadata[event_id].name = name
    event = line.events.add(
        metadata_id=self._event_ids[name],
        offset_ps=int(start_us * PS_PER_US),
        duration_ps=int((end_us - start_us) * PS_PER_US),
    )
    for stat_name, value in stats.items():
      stat = event.stats.add(metadata_id=self._stat_id(stat_name))
      if isinstance(value, str):
        stat.str_value = value
      else:
        stat.int64_value = value


def new_space() -> Any:
  return xplane_proto.xspace_class()()


def add_plane_stat(plane: Any, name: str, **value: int | bytes) -> None:
  """Adds one plane-level stat, for example `uint64_value=5`."""
  stat_id = len(plane.stat_metadata) + 1
  plane.stat_metadata[stat_id].id = stat_id
  plane.stat_metadata[stat_id].name = name
  plane.stats.add(metadata_id=stat_id, **value)


def space() -> tuple[Any, PlaneBuilder, PlaneBuilder]:
  """An XSpace with a /host:CPU plane and a /device:TPU:0 plane."""
  xspace = new_space()
  host = PlaneBuilder(xspace.planes.add(name="/host:CPU"))
  device = PlaneBuilder(xspace.planes.add(name="/device:TPU:0"))
  return xspace, host, device


def tpu_runs(
    device: PlaneBuilder, runs: Sequence[tuple[float, float, int]]
) -> None:
  """Adds 'XLA Modules' runs (start_us, end_us, run_id) and busy ops."""
  modules = device.line("XLA Modules")
  ops = device.line("XLA Ops")
  for start, end, run_id in runs:
    device.event(modules, "jit_step(7)", start, end, run_id=run_id)
    device.event(ops, "%fusion.1 = f32[8] fusion(%p)", start, end)
