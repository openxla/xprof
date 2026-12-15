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
"""Shared pieces of the multi-host tests and their worker processes.

The tests start copies of `multihost_test_worker` as local "hosts". This
module holds what both sides need: the names of the modules in synthetic
traces, a writer of synthetic per-host traces, the protocol between a test
and its workers, and stand-ins for a chip lease.

The traces are written as serialized `XSpace` messages in the layout of the
device planes of a real TPU trace. They are encoded here, field by field, so
that the tests need no profiler proto library.
"""

from collections.abc import Mapping, Sequence
import os

# Module base names in the synthetic traces.
SEPARATOR = "jit_xloop_sep_n0nce"
ROLE_MODULE = "jit_kernel"
INPUT_MOVE = "jit__multi_slice"

# Set in the environment of a worker: which worker to run, and its arguments
# as JSON.
WORKER_MODE_ENV = "XLOOP_TEST_WORKER_MODE"
WORKER_ARGS_ENV = "XLOOP_TEST_WORKER_ARGS"

# A worker prints its result as JSON on one line that starts with this.
RESULT_PREFIX = "XLOOP_TEST_RESULT="

# One module execution: `(module base name, duration in microseconds)`.
Execution = tuple[str, float]

# Protobuf wire types.
_VARINT = 0
_LENGTH_DELIMITED = 2

_PICOSECONDS_PER_MICROSECOND = 1_000_000

# The gap between two executions on a device line.
_GAP_PS = 1_000_000


class BusyError(Exception):
  """No chip is free. Stands in for the broker's error."""


class FakeLease:
  """A lease that records whether it was given back.

  Attributes:
    released: Whether `release` was called.
  """

  def __init__(self) -> None:
    """Initializes the instance."""
    self.released = False

  def release(self) -> None:
    """Records that the lease was given back."""
    self.released = True


def _varint(value: int) -> bytes:
  """Encodes a non-negative integer as a protobuf varint."""
  encoded = bytearray()
  while True:
    low_bits = value & 0x7F
    value >>= 7
    if not value:
      encoded.append(low_bits)
      return bytes(encoded)
    encoded.append(low_bits | 0x80)


def _int_field(number: int, value: int) -> bytes:
  return _varint(number << 3 | _VARINT) + _varint(value)


def _bytes_field(number: int, data: bytes) -> bytes:
  return _varint(number << 3 | _LENGTH_DELIMITED) + _varint(len(data)) + data


def _device_plane(
    device: str, executions: Sequence[Execution], timestamp_ns: int
) -> bytes:
  """Encodes one `XPlane` whose `XLA Modules` line holds `executions`.

  Args:
    device: The device id, the part of the plane name after `/device:TPU:`.
    executions: The module executions, in order.
    timestamp_ns: The start of the line, on the clock of the host.

  Returns:
    The serialized plane.
  """
  ids: dict[str, int] = {}
  events = b""
  offset_ps = 0
  for name, duration_us in executions:
    metadata_id = ids.setdefault(name, len(ids) + 1)
    duration_ps = int(duration_us * _PICOSECONDS_PER_MICROSECOND)
    # XEvent: metadata_id = 1, offset_ps = 2, duration_ps = 3.
    event = (
        _int_field(1, metadata_id)
        + _int_field(2, offset_ps)
        + _int_field(3, duration_ps)
    )
    events += _bytes_field(4, event)
    offset_ps += duration_ps + _GAP_PS
  # XLine: name = 2, timestamp_ns = 3, events = 4.
  line = _bytes_field(2, b"XLA Modules") + _int_field(3, timestamp_ns) + events
  # XPlane: name = 2, lines = 3, event_metadata = 4 (map from id to
  # XEventMetadata, whose id = 1 and name = 2). A map entry has key = 1 and
  # value = 2.
  plane = _bytes_field(2, f"/device:TPU:{device}".encode())
  plane += _bytes_field(3, line)
  for name, metadata_id in ids.items():
    metadata = _int_field(1, metadata_id) + _bytes_field(
        2, f"{name}({metadata_id})".encode()
    )
    entry = _int_field(1, metadata_id) + _bytes_field(2, metadata)
    plane += _bytes_field(4, entry)
  return plane


def write_host_trace(
    directory: str,
    windows_by_device: Mapping[str, Sequence[Sequence[Execution]]],
    *,
    extra_separator: str = "",
    timestamp_ns: int = 1_000,
) -> None:
  """Writes one host's trace with N + 1 separators per device.

  Args:
    directory: The trace directory of the host.
    windows_by_device: For each device id, the module executions of each window.
    extra_separator: A device id that gets one extra separator.
    timestamp_ns: Where the trace starts on the clock of the host. Hosts with
      different values stand for hosts whose clocks differ.
  """
  space = b""
  for device, device_windows in windows_by_device.items():
    executions: list[Execution] = [(SEPARATOR, 1.0)]
    for window in device_windows:
      executions.extend(window)
      executions.append((SEPARATOR, 1.0))
    if device == extra_separator:
      executions.append((SEPARATOR, 1.0))
    # XSpace: planes = 1.
    space += _bytes_field(1, _device_plane(device, executions, timestamp_ns))
  run_dir = os.path.join(directory, "plugins", "profile", "run0")
  os.makedirs(run_dir, exist_ok=True)
  with open(os.path.join(run_dir, "host.xplane.pb"), "wb") as f:
    f.write(space)


def windows(*durations_us: float) -> list[list[Execution]]:
  """Returns one role execution per window, and an input move in the first."""
  result = [[(ROLE_MODULE, duration)] for duration in durations_us]
  result[0].insert(0, (INPUT_MOVE, 500.0))
  return result
