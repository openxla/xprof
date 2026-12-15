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
"""Unit tests for PCI discovery, flock leasing, and FIFO queue ordering."""

from collections.abc import Callable, Sequence
import fcntl
import json
import os
import pathlib
import signal
import stat
import subprocess
import tempfile
import threading
import time
from unittest import mock

from absl.testing import absltest

from xprof.xloop import chip_broker

# Variables that discovery and the lease environment read. Tests start with
# none of them set.
_ENV_TO_CLEAR = (
    "XLOOP_NUM_CHIPS",
    "XLOOP_TPU_PCI_DEVICE_IDS",
    "XLOOP_LEASE_DIR",
    "XLOOP_LEASE_FDS",
    "XLOOP_SLICE_HOST",
    "TPU_WORKER_HOSTNAMES",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    chip_broker.CUDA_SELECTION_ENV,
    chip_broker.CUDA_ORDER_ENV,
    *chip_broker.SELECTION_ENV_VARS,
)

# The environment of a host that is one of two hosts of a slice.
_SLICE_HOST_ENVIRON = {
    "TPU_WORKER_HOSTNAMES": "host-0,host-1",
    "TPU_WORKER_ID": "1",
    "MEGASCALE_NUM_SLICES": "2",
    "MEGASCALE_COORDINATOR_ADDRESS": "host-0:8080",
}


def _clear_env(test: absltest.TestCase) -> None:
  test.enter_context(mock.patch.dict(os.environ))
  for name in list(os.environ):
    if name in _ENV_TO_CLEAR or name.startswith("MEGASCALE_"):
      del os.environ[name]


def _write_pci_device(
    root: pathlib.Path,
    address: str,
    *,
    vendor: str = "0x1ae0",
    device: str = "0x0076",
    iommu_group: str | None = "12",
    numa_node: str | None = None,
    cdev: str | None = None,
) -> None:
  """Materializes one fake PCI device under a fake sysfs root.

  Args:
    root: The fake PCI device tree.
    address: The PCI function, e.g. `0000:00:05.0`.
    vendor: The vendor ID.
    device: The device ID.
    iommu_group: The IOMMU group, or None for none.
    numa_node: The NUMA node file's contents, or None for no file.
    cdev: The name of a per-device VFIO node (iommufd), e.g. `vfio0`.
  """
  device_dir = root / address
  device_dir.mkdir(parents=True)
  (device_dir / "vendor").write_text(f"{vendor}\n")
  (device_dir / "device").write_text(f"{device}\n")
  if numa_node is not None:
    (device_dir / "numa_node").write_text(f"{numa_node}\n")
  if iommu_group is not None:
    group_dir = root / ".iommu_groups" / iommu_group
    group_dir.mkdir(parents=True, exist_ok=True)
    (device_dir / "iommu_group").symlink_to(group_dir)
  if cdev is not None:
    (device_dir / "vfio-dev" / cdev).mkdir(parents=True)


def _write_accel_device(
    class_root: pathlib.Path,
    name: str,
    address: str,
    *,
    with_pci_address_file: bool = True,
    pci_root: pathlib.Path | None = None,
) -> None:
  """Materializes one fake `accel` class entry pointing at a PCI function."""
  entry = class_root / name
  entry.mkdir(parents=True)
  if with_pci_address_file:
    (entry / "pci_address").write_text(f"{address}\n")
  if pci_root is not None:
    (entry / "device").symlink_to(pci_root / address)


def _add_node(dev_root: pathlib.Path, relative: str) -> None:
  """Creates a stand-in for a device node, e.g. `vfio/12`, under `dev_root`.

  The stand-in is a symlink to `/dev/null`, a character device that every
  user can read and write, as a real node that the process may use.

  Args:
    dev_root: Directory that stands for `/dev`.
    relative: The node's path under `/dev`.
  """
  node = dev_root / relative
  node.parent.mkdir(parents=True, exist_ok=True)
  node.symlink_to(os.devnull)


def _add_placeholder_node(dev_root: pathlib.Path, relative: str) -> None:
  """Creates an empty regular file where a device node would be.

  Sandboxes put such placeholders at the paths of chips that they do not give
  to the process.

  Args:
    dev_root: Directory that stands for `/dev`.
    relative: The node's path under `/dev`.
  """
  node = dev_root / relative
  node.parent.mkdir(parents=True, exist_ok=True)
  node.write_text("")


def _dead_pid() -> int:
  """Returns a pid that is certainly not running.

  Probes above the usual `pid_max` (2^22 on modern Linux). The kernel reports
  ESRCH both for an out-of-range pid and for an unused in-range one, so this
  works whatever `pid_max` is set to.

  Returns:
    An unused pid.
  """
  for candidate in range(4_000_000, 4_000_100):
    try:
      os.kill(candidate, 0)
    except ProcessLookupError:
      return candidate
    except PermissionError:
      continue
  raise AssertionError("could not find an unused pid")


def _fork(target: Callable[[], None]) -> int:
  """Runs `target` in a forked child and returns the child's pid.

  The child exits with 0 if `target` returns, else with 1. It never returns
  into the test runner.

  Args:
    target: What the child runs.

  Returns:
    The child's pid.
  """
  pid = os.fork()
  if pid == 0:
    code = 1
    try:
      target()
      code = 0
    finally:
      os._exit(code)  # pylint: disable=protected-access
  return pid


def _wait_for(condition: Callable[[], bool], timeout_sec: float = 10.0) -> bool:
  deadline = time.monotonic() + timeout_sec
  while time.monotonic() < deadline:
    if condition():
      return True
    time.sleep(0.01)
  return condition()


def _synthetic_chips(n: int) -> list[chip_broker.Chip]:
  return [
      chip_broker.Chip(index=i, pci_slot=f"slot{i}", device_path=None)
      for i in range(n)
  ]


def _device_chips(
    n: int, numa_nodes: Sequence[int | None] | None = None
) -> list[chip_broker.Chip]:
  """Returns `n` chips with PCI slots and vfio nodes, as on a TPU VM."""
  return [
      chip_broker.Chip(
          index=i,
          pci_slot=f"0000:00:{i + 4:02x}",
          device_path=f"/dev/vfio/{i}",
          numa_node=None if numa_nodes is None else numa_nodes[i],
      )
      for i in range(n)
  ]


class DiscoverChipsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.create_tempdir().full_path)
    self.dev = pathlib.Path(self.create_tempdir().full_path)
    self.accel = pathlib.Path(self.create_tempdir().full_path)
    _clear_env(self)

  def _discover(self) -> list[chip_broker.Chip]:
    return chip_broker.discover_chips(
        str(self.root), dev_root=str(self.dev), accel_class_root=str(self.accel)
    )

  def _write_vfio_chip(self, address: str, group: str, **kwargs) -> None:
    _write_pci_device(self.root, address, iommu_group=group, **kwargs)
    _add_node(self.dev, f"vfio/{group}")

  def test_collapses_functions_of_one_chip(self):
    # Sibling cores share a slot and differ only in function index.
    _write_pci_device(self.root, "0000:00:05.0", iommu_group="7")
    _write_pci_device(self.root, "0000:00:05.1", iommu_group="7")
    _add_node(self.dev, "vfio/7")
    chips = self._discover()
    self.assertLen(chips, 1)
    self.assertEqual(chips[0].pci_slot, "0000:00:05")
    self.assertEqual(chips[0].device_path, "/dev/vfio/7")

  def test_indices_are_dense_and_follow_the_libtpu_device_order(self):
    # libtpu numbers devices in sorted path order, so "/dev/vfio/10" comes
    # before "/dev/vfio/9" even though its slot is later. Torch ranks map to
    # devices by these numbers.
    self._write_vfio_chip("0000:00:04.0", "9", device="0x006f")
    self._write_vfio_chip("0000:00:05.0", "10", device="0x006f")
    chips = self._discover()
    self.assertEqual(
        [(c.index, c.pci_slot, c.device_indices) for c in chips],
        [(0, "0000:00:05", (0,)), (1, "0000:00:04", (1,))],
    )

  def test_device_indices_count_every_device_of_a_two_core_chip(self):
    # One node per chip and two devices per chip: each node gives two.
    self._write_vfio_chip("0000:00:04.0", "9")
    self._write_vfio_chip("0000:00:05.0", "10")
    chips = self._discover()
    self.assertEqual(
        [(c.pci_slot, c.device_indices) for c in chips],
        [("0000:00:05", (0, 1)), ("0000:00:04", (2, 3))],
    )

  def test_device_indices_count_chips_that_the_platform_drops(self):
    # A worker that clears the platform selection and names a device by index
    # sees every chip that this process can open.
    self._write_vfio_chip("0000:00:04.0", "9", device="0x006f")
    self._write_vfio_chip("0000:00:05.0", "10", device="0x006f")
    with mock.patch.dict(
        os.environ, {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/9"}
    ):
      [chip] = self._discover()
    self.assertEqual((chip.index, chip.device_indices), (0, (1,)))

  def test_a_two_function_chip_keeps_the_node_of_each_function(self):
    # TPU7x: one PCI function and one IOMMU group per TensorCore.
    self._write_vfio_chip("0000:10:01.0", "20")
    self._write_vfio_chip("0000:10:01.1", "21")
    [chip] = self._discover()
    self.assertEqual(chip.pci_slot, "0000:10:01")
    self.assertEqual(chip.device_path, "/dev/vfio/20")
    self.assertEqual(chip.device_paths, ("/dev/vfio/20", "/dev/vfio/21"))
    self.assertEqual(chip.devices_per_chip, 2)
    self.assertEqual(chip.device_indices, (0, 1))

  def test_a_two_function_chip_is_found_through_its_second_function(self):
    # A container that holds only the `.1` function of the chip.
    _write_pci_device(self.root, "0000:10:01.0", iommu_group="20")
    self._write_vfio_chip("0000:10:01.1", "21")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/21")
    self.assertEqual(chip.device_paths, ("/dev/vfio/21",))

  def test_device_indices_follow_the_nodes_of_two_function_chips(self):
    # Sorted node paths interleave the chips: 10, 11 (slot 05), 12, 9 (slot
    # 04). Each node is one device.
    self._write_vfio_chip("0000:00:04.0", "9")
    self._write_vfio_chip("0000:00:04.1", "12")
    self._write_vfio_chip("0000:00:05.0", "10")
    self._write_vfio_chip("0000:00:05.1", "11")
    chips = self._discover()
    self.assertEqual(
        [(c.index, c.pci_slot, c.device_indices) for c in chips],
        [(0, "0000:00:05", (0, 1)), (1, "0000:00:04", (2, 3))],
    )

  def test_platform_paths_can_select_one_function_of_a_chip(self):
    self._write_vfio_chip("0000:10:01.0", "20")
    self._write_vfio_chip("0000:10:01.1", "21")
    with mock.patch.dict(
        os.environ, {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/21"}
    ):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/21")
    self.assertEqual(chip.device_paths, ("/dev/vfio/21",))
    self.assertEqual(chip.device_indices, (1,))

  def test_a_regular_file_at_the_node_path_is_not_a_node(self):
    # A sandbox can put an empty readable file at the path of a chip that it
    # does not give to the process.
    _write_pci_device(self.root, "0000:00:04.0", iommu_group="20")
    _add_placeholder_node(self.dev, "vfio/20")
    self._write_vfio_chip("0000:00:05.0", "21")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/21")

  def test_a_node_without_write_access_is_not_usable(self):
    self._write_vfio_chip("0000:00:04.0", "20")
    self._write_vfio_chip("0000:00:05.0", "21")
    real_access = os.access

    def access(path, mode, **kwargs):
      if str(path).endswith("vfio/20") and mode & os.W_OK:
        return False
      return real_access(path, mode, **kwargs)

    with mock.patch.object(os, "access", side_effect=access):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/21")

  def test_a_per_device_vfio_node_pins_the_chip(self):
    # The iommufd interface: /dev/vfio/devices/vfioN instead of a group node.
    _write_pci_device(self.root, "0000:00:05.0", iommu_group=None, cdev="vfio0")
    _add_node(self.dev, "vfio/devices/vfio0")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/devices/vfio0")

  def test_the_group_node_is_preferred_over_the_per_device_node(self):
    _write_pci_device(self.root, "0000:00:05.0", iommu_group="7", cdev="vfio0")
    _add_node(self.dev, "vfio/7")
    _add_node(self.dev, "vfio/devices/vfio0")
    [chip] = self._discover()
    self.assertEqual(chip.device_paths, ("/dev/vfio/7",))

  def test_an_explicit_environ_replaces_os_environ(self):
    self._write_vfio_chip("0000:00:04.0", "20")
    with mock.patch.dict(
        os.environ,
        {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/99", "XLOOP_NUM_CHIPS": "0"},
    ):
      chips = chip_broker.discover_chips(
          str(self.root),
          dev_root=str(self.dev),
          accel_class_root=str(self.accel),
          environ={},
      )
      synthetic = chip_broker.discover_chips(
          "/nonexistent/pci", environ={"XLOOP_NUM_CHIPS": "3"}
      )
    self.assertEqual([c.device_path for c in chips], ["/dev/vfio/20"])
    self.assertLen(synthetic, 3)

  def test_ignores_other_vendors(self):
    self._write_vfio_chip("0000:00:05.0", "7", vendor="0x8086")
    self.assertEmpty(self._discover())

  def test_ignores_google_devices_that_are_not_tpus(self):
    # Hosts without accelerators still enumerate other Google-vendor devices,
    # some with an IOMMU group; only known TPU device IDs count.
    self._write_vfio_chip("0000:00:05.0", "7", device="0x0042")
    self.assertEmpty(self._discover())

  def test_every_known_tpu_generation_is_found(self):
    ids = ["0x0027", "0x0056", "0x005e", "0x0062", "0x0063", "0x006f", "0x0076"]
    for i, device_id in enumerate(ids):
      self._write_vfio_chip(f"0000:00:{i + 4:02x}.0", str(i), device=device_id)
    self.assertLen(self._discover(), len(ids))

  def test_devices_per_chip_follows_the_generation(self):
    self._write_vfio_chip("0000:00:05.0", "7", device="0x0076")  # TPU7x
    self._write_vfio_chip("0000:00:06.0", "8", device="0x006f")  # v6e
    chips = self._discover()
    self.assertEqual([c.devices_per_chip for c in chips], [2, 1])

  def test_synthetic_chips_have_one_device(self):
    with mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "2"}):
      chips = self._discover()
    self.assertEqual([c.devices_per_chip for c in chips], [1, 1])

  def test_keeps_only_chips_whose_node_is_present(self):
    # A container that holds 4 of the host's 8 chips: sysfs lists all 8, but
    # only 4 nodes are in this process's /dev.
    for i in range(8):
      _write_pci_device(
          self.root, f"0000:00:{i + 4:02x}.0", iommu_group=str(20 + i)
      )
    for group in ("21", "23", "24", "26"):
      _add_node(self.dev, f"vfio/{group}")
    chips = self._discover()
    self.assertEqual([c.index for c in chips], [0, 1, 2, 3])
    self.assertEqual(
        [c.device_path for c in chips],
        ["/dev/vfio/21", "/dev/vfio/23", "/dev/vfio/24", "/dev/vfio/26"],
    )

  def test_no_chip_is_kept_when_no_node_is_present(self):
    for i in range(4):
      _write_pci_device(
          self.root, f"0000:00:{i + 4:02x}.0", iommu_group=str(20 + i)
      )
    self.assertEmpty(self._discover())

  def test_an_accel_chip_is_pinned_by_its_accel_node(self):
    _write_pci_device(self.root, "0000:00:05.0", iommu_group=None)
    _write_accel_device(self.accel, "accel0", "0000:00:05.0")
    _add_node(self.dev, "accel0")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/accel0")

  def test_an_accel_chip_with_an_iommu_group_uses_its_accel_node(self):
    # A host with an IOMMU gives every device a group, also one that is not
    # bound to vfio. Then there is no /dev/vfio node, and the accel node is
    # the one that works.
    _write_pci_device(self.root, "0000:00:05.0", iommu_group="7")
    _write_accel_device(self.accel, "accel3", "0000:00:05.0")
    _add_node(self.dev, "accel3")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/accel3")

  def test_accel_mapping_falls_back_to_the_device_link(self):
    _write_pci_device(self.root, "0000:00:05.0", iommu_group=None)
    _write_accel_device(
        self.accel,
        "accel1",
        "0000:00:05.0",
        with_pci_address_file=False,
        pci_root=self.root,
    )
    _add_node(self.dev, "accel1")
    [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/accel1")

  def test_accel_chips_in_a_container_subset(self):
    for i in range(4):
      address = f"0000:00:{i + 4:02x}.0"
      _write_pci_device(self.root, address, iommu_group=None)
      _write_accel_device(self.accel, f"accel{i}", address)
    _add_node(self.dev, "accel2")
    _add_node(self.dev, "accel3")
    chips = self._discover()
    self.assertEqual(
        [(c.index, c.device_path) for c in chips],
        [(0, "/dev/accel2"), (1, "/dev/accel3")],
    )

  def test_a_chip_without_any_device_node_is_skipped(self):
    # No vfio group and no accel entry: nothing can pin a worker to it.
    _write_pci_device(self.root, "0000:00:05.0", iommu_group=None)
    self.assertEmpty(self._discover())

  def test_platform_device_paths_are_intersected(self):
    for i, group in enumerate(("21", "22", "23")):
      self._write_vfio_chip(f"0000:00:{i + 4:02x}.0", group)
    with mock.patch.dict(
        os.environ,
        # /dev/vfio/99 is not present and must not appear.
        {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/23,/dev/vfio/21,/dev/vfio/99"},
    ):
      chips = self._discover()
    self.assertEqual(
        [(c.index, c.device_path) for c in chips],
        [(0, "/dev/vfio/21"), (1, "/dev/vfio/23")],
    )

  def test_platform_index_follows_the_libtpu_scanner_order(self):
    # libtpu counts readable nodes in sorted path order, so "/dev/vfio/10"
    # comes before "/dev/vfio/9" even though its slot is later.
    self._write_vfio_chip("0000:00:04.0", "9")
    self._write_vfio_chip("0000:00:05.0", "10")
    with mock.patch.dict(os.environ, {"TPU_VISIBLE_CHIPS": "0"}):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/10")
    self.assertEqual(chip.index, 0)

  def test_platform_device_paths_take_precedence_over_indices(self):
    self._write_vfio_chip("0000:00:04.0", "21")
    self._write_vfio_chip("0000:00:05.0", "22")
    with mock.patch.dict(
        os.environ,
        {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/22", "TPU_VISIBLE_CHIPS": "0"},
    ):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/22")

  def test_platform_chips_take_precedence_over_devices(self):
    self._write_vfio_chip("0000:00:04.0", "21")
    self._write_vfio_chip("0000:00:05.0", "22")
    with mock.patch.dict(
        os.environ, {"TPU_VISIBLE_CHIPS": "1", "TPU_VISIBLE_DEVICES": "0"}
    ):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/22")

  def test_an_empty_platform_variable_is_ignored(self):
    self._write_vfio_chip("0000:00:04.0", "21")
    with mock.patch.dict(os.environ, {"TPU_VISIBLE_DEVICE_PATHS": " "}):
      self.assertLen(self._discover(), 1)

  def test_a_malformed_platform_index_selects_nothing(self):
    self._write_vfio_chip("0000:00:04.0", "21")
    with mock.patch.dict(os.environ, {"TPU_VISIBLE_DEVICES": "first"}):
      self.assertEmpty(self._discover())

  def test_allowlist_restricts_by_device_id(self):
    self._write_vfio_chip("0000:00:05.0", "7", device="0x0076")
    self._write_vfio_chip("0000:00:06.0", "8", device="0x00ff")
    with mock.patch.dict(os.environ, {"XLOOP_TPU_PCI_DEVICE_IDS": "0x0076"}):
      chips = self._discover()
    self.assertLen(chips, 1)
    self.assertEqual(chips[0].pci_slot, "0000:00:05")

  def test_allowlist_admits_a_new_device_id(self):
    self._write_vfio_chip("0000:00:05.0", "7", device="0x00ff")
    with mock.patch.dict(os.environ, {"XLOOP_TPU_PCI_DEVICE_IDS": "0x00FF"}):
      chips = self._discover()
    self.assertLen(chips, 1)

  def test_chip_count_limits_the_discovered_chips(self):
    # The cap keeps real chips, with their device nodes, so that its locks
    # are the same files as those of a process without the cap.
    for i in range(4):
      self._write_vfio_chip(f"0000:00:{i + 4:02x}.0", str(20 + i))
    with mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "2"}):
      chips = self._discover()
    self.assertEqual(
        [(c.index, c.pci_slot, c.device_path) for c in chips],
        [(0, "0000:00:04", "/dev/vfio/20"), (1, "0000:00:05", "/dev/vfio/21")],
    )

  def test_chip_count_above_the_discovered_count_keeps_every_chip(self):
    self._write_vfio_chip("0000:00:04.0", "20")
    with mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "8"}):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/20")

  def test_chip_count_is_applied_after_the_platform_selection(self):
    for i in range(4):
      self._write_vfio_chip(f"0000:00:{i + 4:02x}.0", str(20 + i))
    with mock.patch.dict(
        os.environ,
        {
            "XLOOP_NUM_CHIPS": "1",
            "TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/22,/dev/vfio/23",
        },
    ):
      [chip] = self._discover()
    self.assertEqual(chip.device_path, "/dev/vfio/22")

  def test_chip_count_makes_synthetic_chips_when_none_are_found(self):
    with mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "4"}):
      chips = self._discover()
    self.assertEqual([c.index for c in chips], [0, 1, 2, 3])
    self.assertTrue(all(c.device_path is None for c in chips))
    self.assertEqual(chips[2].pci_slot, "synthetic:2")

  def test_malformed_chip_count_is_ignored(self):
    self._write_vfio_chip("0000:00:05.0", "7")
    with mock.patch.dict(os.environ, {"XLOOP_NUM_CHIPS": "many"}):
      chips = self._discover()
    self.assertLen(chips, 1)

  def test_numa_node_is_read_from_sysfs(self):
    self._write_vfio_chip("0000:00:04.0", "20", numa_node="0")
    self._write_vfio_chip("0000:00:05.0", "21", numa_node="1")
    # The kernel writes -1 when the platform does not say.
    self._write_vfio_chip("0000:00:06.0", "22", numa_node="-1")
    self._write_vfio_chip("0000:00:07.0", "23")
    chips = self._discover()
    self.assertEqual([c.numa_node for c in chips], [0, 1, None, None])

  def test_missing_pci_root_yields_no_chips(self):
    self.assertEmpty(
        chip_broker.discover_chips("/nonexistent/pci", dev_root=str(self.dev))
    )

  def test_unreadable_pci_root_yields_no_chips(self):
    # Sandboxes can deny even a stat of the PCI tree.
    with mock.patch.object(
        pathlib.Path, "is_dir", side_effect=PermissionError("denied")
    ):
      self.assertEmpty(self._discover())

  def test_unlistable_pci_root_yields_no_chips(self):
    self._write_vfio_chip("0000:00:05.0", "7")
    with mock.patch.object(
        pathlib.Path, "iterdir", side_effect=PermissionError("denied")
    ):
      self.assertEmpty(self._discover())

  def test_an_unreadable_device_is_skipped(self):
    self._write_vfio_chip("0000:00:05.0", "7")
    self._write_vfio_chip("0000:00:06.0", "8")
    real_iommu_group = chip_broker._iommu_group

    def flaky_iommu_group(device_path):
      if device_path.name == "0000:00:06.0":
        raise PermissionError("denied")
      return real_iommu_group(device_path)

    with mock.patch.object(
        chip_broker, "_iommu_group", side_effect=flaky_iommu_group
    ):
      chips = self._discover()
    self.assertEqual([c.pci_slot for c in chips], ["0000:00:05"])

  def test_a_device_without_permissions_does_not_break_discovery(self):
    self._write_vfio_chip("0000:00:05.0", "7")
    self._write_vfio_chip("0000:00:06.0", "8")
    locked = self.root / "0000:00:06.0"
    locked.chmod(0)
    self.addCleanup(locked.chmod, 0o755)
    chips = self._discover()
    # The readable chip is always found; the locked one only if the test runs
    # with privileges that ignore the mode.
    self.assertIn("0000:00:05", [c.pci_slot for c in chips])

  def test_undecodable_sysfs_contents_are_skipped(self):
    self._write_vfio_chip("0000:00:05.0", "7")
    self._write_vfio_chip("0000:00:06.0", "8")
    (self.root / "0000:00:06.0" / "vendor").write_bytes(b"\xff\xfe\xfa")
    chips = self._discover()
    self.assertEqual([c.pci_slot for c in chips], ["0000:00:05"])


class DiscoverGpusTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.create_tempdir().full_path)
    self.dev = pathlib.Path(self.create_tempdir().full_path)
    self.proc = pathlib.Path(self.create_tempdir().full_path)
    _clear_env(self)

  def _discover(self) -> list[chip_broker.Chip]:
    return chip_broker.discover_chips(
        str(self.root),
        dev_root=str(self.dev),
        accel_class_root=str(self.create_tempdir().full_path),
        nvidia_proc_root=str(self.proc),
    )

  def _write_gpu(
      self,
      address: str,
      minor: int | None,
      *,
      pci_class: str = "0x030200",
      with_node: bool = True,
  ) -> None:
    """Writes an NVIDIA PCI function, its driver entry and its node.

    Args:
      address: The PCI function, e.g. `0000:04:00.0`.
      minor: The device minor in the driver entry. None writes no entry.
      pci_class: The PCI class of the function.
      with_node: Whether to create `/dev/nvidia<minor>`.
    """
    _write_pci_device(
        self.root,
        address,
        vendor="0x10de",
        device="0x2330",
        iommu_group=None,
        numa_node="0",
    )
    (self.root / address / "class").write_text(f"{pci_class}\n")
    if minor is None:
      return
    entry = self.proc / address
    entry.mkdir()
    # The layout of the driver's file, as on an H100 host.
    (entry / "information").write_text(
        "Model: \t\t NVIDIA H100 80GB HBM3\n"
        "GPU UUID: \t GPU-00000000-0000-0000-0000-000000000000\n"
        f"Bus Location: \t {address}\n"
        f"Device Minor: \t {minor}\n"
    )
    if with_node:
      _add_node(self.dev, f"nvidia{minor}")

  def test_finds_a_gpu_by_its_driver_minor(self):
    self._write_gpu("0000:04:00.0", minor=0)
    chips = self._discover()
    self.assertEqual(
        chips,
        [
            chip_broker.Chip(
                index=0,
                pci_slot="0000:04:00",
                device_path="/dev/nvidia0",
                numa_node=0,
                device_paths=("/dev/nvidia0",),
                device_indices=(0,),
                platform=chip_broker.GPU_PLATFORM,
            )
        ],
    )

  def test_skips_nvidia_functions_that_are_not_gpus(self):
    # An NVSwitch bridge (0x0680) and an audio function (0x0403).
    self._write_gpu("0000:04:00.0", minor=0)
    self._write_gpu("0000:05:00.0", minor=None, pci_class="0x068000")
    self._write_gpu("0000:04:00.1", minor=None, pci_class="0x040300")
    self.assertEqual([c.pci_slot for c in self._discover()], ["0000:04:00"])

  def test_ordinals_follow_the_pci_order_of_the_usable_gpus(self):
    # The container holds GPUs 1 and 2 only. CUDA numbers them 0 and 1.
    self._write_gpu("0000:04:00.0", minor=0, with_node=False)
    self._write_gpu("0000:05:00.0", minor=1)
    self._write_gpu("0000:06:00.0", minor=2)
    chips = self._discover()
    self.assertEqual(
        [(c.index, c.device_path, c.device_indices) for c in chips],
        [(0, "/dev/nvidia1", (0,)), (1, "/dev/nvidia2", (1,))],
    )

  def test_without_the_driver_entry_the_minor_is_the_pci_position(self):
    self._write_gpu("0000:04:00.0", minor=None)
    self._write_gpu("0000:05:00.0", minor=None)
    _add_node(self.dev, "nvidia1")
    self.assertEqual(
        [c.device_path for c in self._discover()], ["/dev/nvidia1"]
    )

  def test_a_placeholder_node_is_not_a_gpu(self):
    self._write_gpu("0000:04:00.0", minor=0, with_node=False)
    _add_placeholder_node(self.dev, "nvidia0")
    self.assertEmpty(self._discover())

  def test_a_platform_cuda_selection_limits_the_gpus(self):
    for minor in range(3):
      self._write_gpu(f"0000:0{minor + 4}:00.0", minor=minor)
    os.environ[chip_broker.CUDA_SELECTION_ENV] = "2,0"
    self.assertEqual(
        [c.device_path for c in self._discover()],
        ["/dev/nvidia0", "/dev/nvidia2"],
    )

  def test_cuda_selection_stops_at_the_first_invalid_entry(self):
    for minor in range(3):
      self._write_gpu(f"0000:0{minor + 4}:00.0", minor=minor)
    os.environ[chip_broker.CUDA_SELECTION_ENV] = "1,7,2"
    self.assertEqual(
        [c.device_path for c in self._discover()], ["/dev/nvidia1"]
    )

  def test_an_empty_cuda_selection_hides_every_gpu(self):
    self._write_gpu("0000:04:00.0", minor=0)
    os.environ[chip_broker.CUDA_SELECTION_ENV] = ""
    self.assertEmpty(self._discover())

  def test_tpu_chips_win_over_gpus(self):
    self._write_gpu("0000:04:00.0", minor=0)
    _write_pci_device(self.root, "0000:00:05.0", iommu_group="7")
    _add_node(self.dev, "vfio/7")
    chips = self._discover()
    self.assertEqual(
        [(c.device_path, c.platform) for c in chips],
        [("/dev/vfio/7", chip_broker.TPU_PLATFORM)],
    )


class GpuLeaseEnvTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _clear_env(self)

  def _gpus(self, n: int) -> list[chip_broker.Chip]:
    return [
        chip_broker.Chip(
            index=i,
            pci_slot=f"0000:{i + 4:02x}:00",
            device_path=f"/dev/nvidia{i}",
            device_paths=(f"/dev/nvidia{i}",),
            device_indices=(i,),
            platform=chip_broker.GPU_PLATFORM,
        )
        for i in range(n)
    ]

  def test_env_pins_the_process_to_the_gpu_in_pci_order(self):
    self.assertEqual(
        self._gpus(2)[1].env(),
        {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )

  def test_env_sets_no_libtpu_variable(self):
    env = self._gpus(1)[0].env(environ=_SLICE_HOST_ENVIRON)
    self.assertEmpty([name for name in env if not name.startswith("CUDA_")])

  def test_a_lease_of_two_gpus_names_both_and_its_descriptors(self):
    broker = chip_broker.ChipBroker(
        lease_dir=self.create_tempdir().full_path, chips=self._gpus(2)
    )
    with broker.lease(n_chips=2) as claim:
      env = claim.env()
    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
    self.assertIn("XLOOP_LEASE_FDS", env)
    self.assertNotIn("TPU_VISIBLE_DEVICE_PATHS", env)


class ChipEnvTest(absltest.TestCase):

  def test_env_pins_process_to_chip_by_device_path(self):
    env = chip_broker.Chip(
        index=3, pci_slot="s", device_path="/dev/vfio/9"
    ).env(environ={})
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/9")
    # Without this libtpu refuses a second load, which is what would otherwise
    # prevent concurrent workers entirely.
    self.assertEqual(env["ALLOW_MULTIPLE_LIBTPU_LOAD"], "1")

  def test_env_clears_every_selection_variable_it_does_not_set(self):
    # Omitting them is not enough. The worker inherits the caller's
    # environment, and libtpu applies the first of the three that is set, so
    # an exported TPU_VISIBLE_CHIPS would outrank a lease expressed as
    # TPU_VISIBLE_DEVICES and send the worker to the wrong chip.
    env = chip_broker.Chip(index=2, pci_slot="s", device_path=None).env(
        environ={}
    )
    self.assertEqual(env["TPU_VISIBLE_DEVICES"], "2")
    self.assertIsNone(env["TPU_VISIBLE_DEVICE_PATHS"])
    self.assertIsNone(env["TPU_VISIBLE_CHIPS"])

  def test_env_clears_the_index_when_pinning_by_path(self):
    env = chip_broker.Chip(
        index=3, pci_slot="s", device_path="/dev/vfio/9"
    ).env(environ={})
    self.assertIsNone(env["TPU_VISIBLE_DEVICES"])
    self.assertIsNone(env["TPU_VISIBLE_CHIPS"])

  def test_every_known_selection_variable_is_accounted_for(self):
    env = chip_broker.Chip(
        index=0, pci_slot="s", device_path="/dev/vfio/1"
    ).env(environ={})
    for name in chip_broker.SELECTION_ENV_VARS:
      self.assertIn(name, env, f"{name} is neither set nor cleared")

  def test_env_does_not_inject_libtpu_flags(self):
    # libtpu aborts on an unknown flag and the flag set varies between builds,
    # so the engine must not add any of its own. Regression test for a flag
    # that killed every worker on a Cloud TPU v6e.
    env = chip_broker.Chip(
        index=0, pci_slot="s", device_path="/dev/vfio/1"
    ).env(environ={})
    self.assertNotIn("LIBTPU_INIT_ARGS", env)

  def test_env_pins_an_accel_chip_by_its_node(self):
    env = chip_broker.Chip(
        index=5, pci_slot="s", device_path="/dev/accel1"
    ).env(environ={})
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/accel1")
    self.assertIsNone(env["TPU_VISIBLE_DEVICES"])

  def test_env_overrides_a_platform_selection(self):
    # Discovery already intersected with the platform variable, so the lease
    # is inside the platform's set. The worker must get exactly the lease.
    env = chip_broker.Chip(
        index=1, pci_slot="s", device_path="/dev/vfio/22"
    ).env(environ={"TPU_VISIBLE_CHIPS": "0,1"})
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/22")
    self.assertIsNone(env["TPU_VISIBLE_CHIPS"])

  def test_single_chip_env_sets_single_process_bounds(self):
    # GKE injects bounds for the whole 4-chip TPU7x node (2,2,1). A worker
    # that holds one chip must say so, or libtpu expects 4 chips.
    chip = chip_broker.Chip(
        index=0, pci_slot="0000:00:04", device_path="/dev/vfio/0"
    )
    env = chip.env(environ={"TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1"})
    self.assertEqual(env["TPU_CHIPS_PER_PROCESS_BOUNDS"], "1,1,1")
    self.assertEqual(env["TPU_PROCESS_BOUNDS"], "1,1,1")
    self.assertEqual(env["TPU_PROCESS_PORT"], str(chip.process_port))
    self.assertEqual(
        env["TPU_PROCESS_ADDRESSES"], f"localhost:{chip.process_port}"
    )

  def test_chips_of_one_host_get_distinct_ports(self):
    ports = {chip.process_port for chip in _device_chips(8)}
    self.assertLen(ports, 8)

  def test_a_synthetic_chip_sets_no_runtime_topology(self):
    # Synthetic chips stand for chips the broker cannot see, often on a host
    # with no accelerator, where a framework may reject runtime flags.
    env = chip_broker.Chip(index=1, pci_slot="s", device_path=None).env(
        environ=_SLICE_HOST_ENVIRON
    )
    self.assertCountEqual(
        env, ["ALLOW_MULTIPLE_LIBTPU_LOAD", *chip_broker.SELECTION_ENV_VARS]
    )


class LeaseKeyTest(absltest.TestCase):

  def test_is_derived_from_the_pci_slot(self):
    chip = chip_broker.Chip(index=0, pci_slot="0000:00:05", device_path=None)
    self.assertEqual(chip.lease_key, "0000_00_05")

  def test_ignores_the_index(self):
    first = chip_broker.Chip(index=0, pci_slot="0000:00:05", device_path=None)
    second = chip_broker.Chip(index=3, pci_slot="0000:00:05", device_path=None)
    self.assertEqual(first.lease_key, second.lease_key)


class BoundsTest(absltest.TestCase):

  def test_one_chip_is_a_single_chip_box(self):
    self.assertEqual(
        chip_broker.chips_per_process_bounds(1, (2, 2, 1)), "1,1,1"
    )

  def test_two_chips_fill_the_x_axis_first(self):
    self.assertEqual(
        chip_broker.chips_per_process_bounds(2, (2, 2, 1)), "2,1,1"
    )

  def test_four_chips_of_a_four_chip_host(self):
    self.assertEqual(
        chip_broker.chips_per_process_bounds(4, (2, 2, 1)), "2,2,1"
    )

  def test_four_chips_of_an_eight_chip_host(self):
    self.assertEqual(
        chip_broker.chips_per_process_bounds(4, (2, 4, 1)), "2,2,1"
    )

  def test_a_block_that_does_not_fit_is_refused(self):
    with self.assertRaisesRegex(ValueError, "no box of 3 chip"):
      chip_broker.chips_per_process_bounds(3, (2, 2, 1))

  def test_host_layout_of_standard_hosts(self):
    self.assertEqual(chip_broker.host_chip_bounds(1, environ={}), (1, 1, 1))
    self.assertEqual(chip_broker.host_chip_bounds(4, environ={}), (2, 2, 1))
    self.assertEqual(chip_broker.host_chip_bounds(8, environ={}), (2, 4, 1))

  def test_host_layout_from_the_platform_wins(self):
    environ = {"TPU_CHIPS_PER_HOST_BOUNDS": "1,4,1"}
    self.assertEqual(chip_broker.host_chip_bounds(4, environ), (1, 4, 1))


class SliceHostTest(absltest.TestCase):

  def test_a_single_host_is_not_a_slice_host(self):
    self.assertFalse(chip_broker.is_slice_host({}))
    self.assertFalse(
        chip_broker.is_slice_host({"TPU_WORKER_HOSTNAMES": "localhost"})
    )

  def test_several_worker_hostnames_make_a_slice_host(self):
    self.assertTrue(chip_broker.is_slice_host({"TPU_WORKER_HOSTNAMES": "a,b"}))

  def test_a_megascale_variable_makes_a_slice_host(self):
    self.assertTrue(chip_broker.is_slice_host({"MEGASCALE_SLICE_ID": "0"}))

  def test_the_override_wins(self):
    self.assertTrue(chip_broker.is_slice_host({"XLOOP_SLICE_HOST": "1"}))
    self.assertFalse(
        chip_broker.is_slice_host(
            {"XLOOP_SLICE_HOST": "0", "TPU_WORKER_HOSTNAMES": "a,b"}
        )
    )


class ChipBrokerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.lease_dir = self.create_tempdir().full_path
    # Waiters poll; a short interval keeps the queue tests fast.
    self.enter_context(
        mock.patch.object(chip_broker, "_POLL_INTERVAL_SEC", 0.01)
    )

  def _broker(
      self,
      n: int = 2,
      num_chips: int | None = None,
      chips: Sequence[chip_broker.Chip] | None = None,
  ) -> chip_broker.ChipBroker:
    return chip_broker.ChipBroker(
        num_chips=num_chips,
        lease_dir=self.lease_dir,
        chips=_synthetic_chips(n) if chips is None else chips,
    )

  def _lock_path(self, key: str | int) -> pathlib.Path:
    name = f"slot{key}" if isinstance(key, int) else key
    return pathlib.Path(self.lease_dir) / f"chip_{name}.lock"

  def _hold_lock(self, key: str | int) -> int:
    """Holds a chip's lock as another process would, until cleanup."""
    fd = os.open(self._lock_path(key), os.O_CREAT | os.O_RDWR, 0o666)
    self.addCleanup(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd

  def _hold_ticket(
      self, number: int, record: dict[str, object] | None = None
  ) -> int:
    """Places a live waiter's ticket in the queue, until cleanup."""
    path = pathlib.Path(self.lease_dir) / f"ticket_{number:020d}"
    path.write_text(json.dumps(record or {}))
    fd = os.open(path, os.O_RDONLY)
    self.addCleanup(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd

  def _tickets(self) -> list[str]:
    return sorted(p.name for p in pathlib.Path(self.lease_dir).glob("ticket_*"))

  def test_one_chip_seen_at_different_indices_is_leased_once(self):
    # Two processes that see different subsets of the host's chips give one
    # chip different indices. The lease must still be exclusive.
    first = self._broker(
        chips=[
            chip_broker.Chip(index=1, pci_slot="0000:00:05", device_path=None)
        ]
    )
    second = self._broker(
        chips=[
            chip_broker.Chip(index=0, pci_slot="0000:00:05", device_path=None)
        ]
    )
    with first.lease():
      with self.assertRaises(chip_broker.NoCapacityError):
        second.acquire(timeout_sec=0.0)

  def test_is_chip_leased_reports_a_held_lease(self):
    broker = self._broker(n=2)
    chip, other = broker.chips
    with broker.lease() as claim:
      self.assertEqual(claim.chip, chip)
      self.assertTrue(chip_broker.is_chip_leased(self.lease_dir, chip))
      self.assertFalse(chip_broker.is_chip_leased(self.lease_dir, other))
    self.assertFalse(chip_broker.is_chip_leased(self.lease_dir, chip))

  def test_raises_when_no_chips_present(self):
    with self.assertRaisesRegex(
        chip_broker.NoChipsFoundError, "no accelerators found"
    ):
      self._broker(chips=[])

  def test_other_broker_errors_are_not_no_chips_found(self):
    # Callers may run without a broker only when no chip exists.
    marker = self.create_tempfile().full_path
    with mock.patch.dict(os.environ, {"XLOOP_FOREIGN_MANAGER_PATHS": marker}):
      with self.assertRaises(chip_broker.ChipBrokerError) as foreign:
        self._broker(n=1)
    with self.assertRaises(chip_broker.ChipBrokerError) as bad_count:
      self._broker(n=2, num_chips=0)
    link = os.path.join(self.create_tempdir().full_path, "leases")
    os.symlink(self.lease_dir, link)
    with self.assertRaises(chip_broker.ChipBrokerError) as bad_dir:
      chip_broker.ChipBroker(lease_dir=link, chips=_synthetic_chips(1))
    for raised in (foreign, bad_count, bad_dir):
      self.assertNotIsInstance(raised.exception, chip_broker.NoChipsFoundError)

  def test_num_chips_caps_capacity(self):
    self.assertEqual(self._broker(n=8, num_chips=3).capacity, 3)

  def test_num_chips_above_available_is_clamped(self):
    self.assertEqual(self._broker(n=2, num_chips=8).capacity, 2)

  def test_num_chips_must_be_positive(self):
    with self.assertRaisesRegex(chip_broker.ChipBrokerError, ">= 1"):
      self._broker(n=2, num_chips=0)

  def test_leases_are_exclusive(self):
    broker = self._broker(n=1)
    with broker.lease():
      with self.assertRaisesRegex(
          chip_broker.NoCapacityError, "no chip available"
      ):
        broker.acquire(timeout_sec=0.0)

  def test_lease_is_released_on_exit(self):
    broker = self._broker(n=1)
    with broker.lease() as first:
      pass
    with broker.lease() as second:
      self.assertEqual(second.chip.index, first.chip.index)

  def test_lease_is_released_on_exception(self):
    broker = self._broker(n=1)
    with self.assertRaisesRegex(ValueError, "boom"):
      with broker.lease():
        raise ValueError("boom")
    # Capacity must come back; otherwise one crash wedges the host.
    with broker.lease():
      pass

  def test_distinct_chips_are_handed_out(self):
    broker = self._broker(n=2)
    with broker.lease() as a, broker.lease() as b:
      self.assertNotEqual(a.chip.index, b.chip.index)

  def test_separate_broker_instances_share_state(self):
    # Two brokers over one directory stand in for two processes.
    first = self._broker(n=1)
    second = self._broker(n=1)
    with first.lease():
      with self.assertRaises(chip_broker.NoCapacityError):
        second.acquire(timeout_sec=0.0)

  def test_double_release_is_harmless(self):
    broker = self._broker(n=1)
    claim = broker.acquire(timeout_sec=1.0)
    broker.release(claim)
    broker.release(claim)
    with broker.lease():
      pass

  def test_lock_file_without_a_held_lock_is_claimable(self):
    # The critical case: a SIGKILLed worker runs no atexit handler and leaves
    # its lock file behind. The kernel dropped its flock when it died, so the
    # chip must come straight back into service.
    broker = self._broker(n=1)
    self._lock_path(0).write_text(f"{_dead_pid()}\n")
    with broker.lease() as claim:
      self.assertEqual(claim.chip.index, 0)

  def test_lock_held_by_another_process_blocks_acquisition(self):
    broker = self._broker(n=1)
    self._hold_lock(0)
    with self.assertRaises(chip_broker.NoCapacityError):
      broker.acquire(timeout_sec=0.0)

  def test_a_recycled_pid_does_not_keep_a_dead_lease_alive(self):
    # The file names a live pid, but that process holds no lock. Judging
    # liveness from the recorded pid would strand the chip indefinitely.
    broker = self._broker(n=1)
    self._lock_path(0).write_text(f"{os.getpid()}\n")
    with broker.lease() as claim:
      self.assertEqual(claim.chip.index, 0)

  def test_corrupt_lock_file_is_claimable(self):
    broker = self._broker(n=1)
    self._lock_path(0).write_text("not-a-pid\n")
    with broker.lease():
      pass

  def test_a_lease_has_an_id_a_grant_time_and_a_resource(self):
    broker = self._broker(n=2)
    before = time.time()
    with broker.lease() as first, broker.lease() as second:
      self.assertNotEqual(first.lease_id, second.lease_id)
      self.assertEqual(first.resource_id, first.chip.pci_slot)
      self.assertBetween(first.granted_at, before, time.time())

  def test_a_lease_goes_from_active_to_released(self):
    broker = self._broker(n=1)
    claim = broker.acquire(timeout_sec=1.0)
    self.assertEqual(claim.state, chip_broker.LeaseState.ACTIVE)
    claim.release()
    self.assertEqual(claim.state, chip_broker.LeaseState.RELEASED)
    self.assertEmpty(claim.fds)
    claim.release()
    with broker.lease():
      pass

  def test_chip_states_report_free_and_leased(self):
    broker = self._broker(n=2)
    free = {
        "slot0": chip_broker.ChipState.FREE,
        "slot1": chip_broker.ChipState.FREE,
    }
    self.assertEqual(broker.chip_states(), free)
    with broker.lease() as claim:
      self.assertEqual(
          broker.chip_states(),
          free | {claim.resource_id: chip_broker.ChipState.LEASED},
      )
    self.assertEqual(broker.chip_states(), free)

  def test_lock_file_is_open_to_other_users_despite_the_umask(self):
    self.addCleanup(os.umask, os.umask(0o022))
    broker = self._broker(n=1)
    with broker.lease():
      pass
    self.assertEqual(self._lock_path(0).stat().st_mode & 0o777, 0o666)

  def test_lock_file_without_write_access_can_still_be_claimed(self):
    # Another user's lock file that kept a umask-masked mode. `flock` needs
    # only a read-only descriptor.
    broker = self._broker(n=1)
    self._lock_path(0).write_text("")
    real_open = os.open

    def open_without_write_access(path, flags, *args):
      if str(path).endswith(".lock") and flags & (os.O_WRONLY | os.O_RDWR):
        raise PermissionError(13, "Permission denied", path)
      return real_open(path, flags, *args)

    with mock.patch.object(os, "open", side_effect=open_without_write_access):
      with broker.lease() as claim:
        self.assertEqual(claim.chip.index, 0)
        self.assertTrue(chip_broker.is_chip_leased(self.lease_dir, claim.chip))

  def test_a_symlinked_lock_file_is_not_followed(self):
    # A link planted in the shared lease directory must not redirect the
    # create and `fchmod` to another file.
    broker = self._broker(n=1)
    target = pathlib.Path(self.create_tempfile(content="keep").full_path)
    target.chmod(0o600)
    self._lock_path(0).symlink_to(target)
    with self.assertRaises(chip_broker.NoCapacityError):
      broker.acquire(timeout_sec=0.0)
    self.assertEqual(target.read_text(), "keep")
    self.assertEqual(target.stat().st_mode & 0o777, 0o600)

  def test_an_unopenable_lock_file_skips_only_that_chip(self):
    broker = self._broker(n=2)
    target = pathlib.Path(self.create_tempfile().full_path)
    self._lock_path(0).symlink_to(target)
    with self.assertLogs(chip_broker.logger, level="WARNING") as logs:
      with broker.lease(timeout_sec=0.0) as claim:
        self.assertEqual(claim.chip.pci_slot, "slot1")
    self.assertIn("skipping chip slot0", "\n".join(logs.output))

  def test_a_symlinked_lock_file_reads_as_leased(self):
    [chip] = _synthetic_chips(1)
    target = pathlib.Path(self.create_tempfile().full_path)
    self._lock_path(0).symlink_to(target)
    self.assertTrue(chip_broker.is_chip_leased(self.lease_dir, chip))

  def test_only_the_lock_and_the_counter_are_left_behind(self):
    broker = self._broker(n=1)
    with broker.lease():
      pass
    self.assertCountEqual(
        os.listdir(self.lease_dir), ["chip_slot0.lock", "queue.seq"]
    )

  def test_a_fifo_planted_as_a_lock_file_skips_only_that_chip(self):
    broker = self._broker(n=2)
    os.mkfifo(self._lock_path(0))
    with self.assertLogs(chip_broker.logger, level="WARNING") as logs:
      with broker.lease(timeout_sec=0.0) as claim:
        self.assertEqual(claim.chip.pci_slot, "slot1")
    self.assertIn("is not a regular file", "\n".join(logs.output))
    self.assertTrue(chip_broker.is_chip_leased(self.lease_dir, broker.chips[0]))

  def test_a_hard_linked_lock_file_is_refused_and_not_written(self):
    # A planted hard link would make the broker write its pid into another
    # file.
    broker = self._broker(n=2)
    other = pathlib.Path(self.lease_dir) / "other"
    other.mkdir()
    target = other / "keep"
    target.write_text("keep")
    os.link(target, self._lock_path(0))
    with self.assertLogs(chip_broker.logger, level="WARNING") as logs:
      with broker.lease(timeout_sec=0.0) as claim:
        self.assertEqual(claim.chip.pci_slot, "slot1")
    self.assertIn("has 2 hard links", "\n".join(logs.output))
    self.assertEqual(target.read_text(), "keep")


class SharedLeaseDirTest(absltest.TestCase):
  """The default lease directory, and the parents the broker creates."""

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.lease_dir = self.create_tempdir().full_path

  def _broker(self, lease_dir: str | None = None) -> chip_broker.ChipBroker:
    return chip_broker.ChipBroker(
        lease_dir=lease_dir or self.lease_dir, chips=_synthetic_chips(1)
    )

  def test_the_default_does_not_follow_tmpdir(self):
    # Two users with different TMPDIR values must share one directory.
    other_tmp = self.create_tempdir().full_path
    with mock.patch.dict(os.environ, {"TMPDIR": other_tmp}):
      with mock.patch.object(tempfile, "tempdir", other_tmp):
        self.assertEqual(chip_broker.default_lease_dir(), "/tmp/xloop_chips")

  def test_the_variable_overrides_the_default(self):
    with mock.patch.dict(os.environ, {"XLOOP_LEASE_DIR": self.lease_dir}):
      self.assertEqual(chip_broker.default_lease_dir(), self.lease_dir)
    self.assertEqual(
        chip_broker.default_lease_dir({"XLOOP_LEASE_DIR": "/x/y"}), "/x/y"
    )

  def test_new_parent_directories_are_open_to_other_users(self):
    self.addCleanup(os.umask, os.umask(0o077))
    top = pathlib.Path(self.lease_dir) / "a"
    leases = top / "b" / "leases"
    self._broker(str(leases))
    self.assertEqual(stat.S_IMODE(top.stat().st_mode), 0o755)
    self.assertEqual(stat.S_IMODE((top / "b").stat().st_mode), 0o755)
    self.assertEqual(stat.S_IMODE(leases.stat().st_mode), 0o1777)


class QueueTest(absltest.TestCase):
  """FIFO order, ticket numbers and waiter liveness."""

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.lease_dir = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(chip_broker, "_POLL_INTERVAL_SEC", 0.01)
    )

  def _broker(
      self, n: int = 1, chips: Sequence[chip_broker.Chip] | None = None
  ) -> chip_broker.ChipBroker:
    return chip_broker.ChipBroker(
        lease_dir=self.lease_dir,
        chips=_synthetic_chips(n) if chips is None else chips,
    )

  def _hold_ticket(
      self, number: int, record: dict[str, object] | None = None
  ) -> pathlib.Path:
    """Places a live waiter's ticket in the queue, until cleanup."""
    path = pathlib.Path(self.lease_dir) / f"ticket_{number:020d}"
    path.write_text(json.dumps(record or {}))
    fd = os.open(path, os.O_RDONLY)
    self.addCleanup(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return path

  def _tickets(self) -> list[str]:
    return sorted(p.name for p in pathlib.Path(self.lease_dir).glob("ticket_*"))

  def test_ticket_numbers_increase_and_are_never_reused(self):
    broker = self._broker()
    numbers = []
    for _ in range(3):
      with broker.lease() as claim:
        numbers.append(claim.ticket_number)
    self.assertEqual(numbers, sorted(set(numbers)))
    self.assertLen(set(numbers), 3)

  def test_ticket_numbers_increase_across_restarts(self):
    # A new broker instance stands in for a new process after a restart.
    with self._broker().lease() as first:
      pass
    with self._broker().lease() as second:
      pass
    self.assertGreater(second.ticket_number, first.ticket_number)

  def test_ticket_numbers_stay_above_live_tickets_without_the_counter(self):
    with self._broker().lease():
      pass
    (pathlib.Path(self.lease_dir) / "queue.seq").unlink()
    self._hold_ticket(50, {"chips": ["unrelated"]})
    with self._broker().lease() as claim:
      self.assertGreater(claim.ticket_number, 50)

  def test_an_unusable_counter_still_numbers_tickets_in_order(self):
    counter = pathlib.Path(self.lease_dir) / "queue.seq"
    counter.symlink_to(self.create_tempfile().full_path)
    self._hold_ticket(7, {"chips": ["unrelated"]})
    with self.assertLogs(chip_broker.logger, level="WARNING"):
      with self._broker().lease() as claim:
        self.assertGreater(claim.ticket_number, 7)

  def test_tickets_are_released_after_acquisition(self):
    broker = self._broker()
    with broker.lease():
      self.assertEmpty(self._tickets())

  def test_tickets_are_released_after_timeout(self):
    # A waiter that gives up must not leave a ticket behind blocking others.
    broker = self._broker()
    with broker.lease():
      with self.assertRaises(chip_broker.NoCapacityError):
        broker.acquire(timeout_sec=0.0)
    self.assertEmpty(self._tickets())

  def test_an_older_live_waiter_blocks_acquisition(self):
    # FIFO: a later arrival must not overtake a waiting earlier one.
    broker = self._broker()
    self._hold_ticket(1)
    with self.assertRaises(chip_broker.NoCapacityError) as raised:
      broker.acquire(timeout_sec=0.0)
    self.assertEqual(raised.exception.queue_position, 2)

  def test_a_live_pid_without_a_lock_does_not_block(self):
    # Liveness is the ticket's flock, not its pid: a recycled or stopped pid
    # must not hold up the queue.
    broker = self._broker()
    ticket = pathlib.Path(self.lease_dir) / f"ticket_{1:020d}"
    ticket.write_text(json.dumps({"pid": os.getpid()}))
    with broker.lease():
      pass
    self.assertFalse(ticket.exists())

  def test_a_locked_ticket_with_a_dead_pid_blocks(self):
    broker = self._broker()
    self._hold_ticket(1, {"pid": _dead_pid()})
    with self.assertRaises(chip_broker.NoCapacityError):
      broker.acquire(timeout_sec=0.0)

  def test_an_old_style_dead_ticket_does_not_block(self):
    broker = self._broker()
    (pathlib.Path(self.lease_dir) / "ticket_000000000000").write_text(
        f"{_dead_pid()}\n"
    )
    with broker.lease():
      pass

  def test_a_waiter_past_its_deadline_does_not_block(self):
    broker = self._broker()
    self._hold_ticket(1, {"deadline": time.time() - 1.0})
    with broker.lease():
      pass

  def test_a_waiter_for_other_chips_does_not_block(self):
    # One queue per host: a container that holds other chips is not a
    # competitor.
    broker = self._broker()
    self._hold_ticket(1, {"chips": ["0000_00_09"]})
    with broker.lease():
      pass

  def test_a_waiter_takes_a_chip_that_older_waiters_cannot_use(self):
    # The older waiter's broker manages slot0 only. The newer waiter must
    # leave slot0 to it, but may take slot1.
    broker = self._broker(n=2)
    self._hold_ticket(1, {"chips": ["slot0"]})
    with broker.lease(timeout_sec=0.0) as claim:
      self.assertEqual(claim.chip.pci_slot, "slot1")

  def test_a_dead_ticket_that_cannot_be_removed_does_not_block(self):
    # The lease directory has the sticky bit, so another user's dead ticket
    # cannot be unlinked. It must not hold up the queue.
    broker = self._broker()
    stuck = pathlib.Path(self.lease_dir) / f"ticket_{1:020d}"
    stuck.write_text("{}")
    real_unlink = pathlib.Path.unlink

    def unlink(path, *args, **kwargs):
      if path == stuck:
        raise PermissionError(1, "Operation not permitted", str(path))
      return real_unlink(path, *args, **kwargs)

    with mock.patch.object(pathlib.Path, "unlink", autospec=True) as patched:
      patched.side_effect = unlink
      with broker.lease() as claim:
        self.assertEqual(claim.chip.index, 0)
    self.assertTrue(stuck.exists())

  def test_reap_all_removes_dead_tickets_and_spares_live_ones(self):
    broker = self._broker()
    live = self._hold_ticket(1)
    dead = pathlib.Path(self.lease_dir) / f"ticket_{2:020d}"
    dead.write_text(json.dumps({"pid": os.getpid()}))
    self.assertEqual(broker.reap_all(), 1)
    self.assertTrue(live.exists())
    self.assertFalse(dead.exists())

  def test_reap_all_leaves_chip_locks_alone(self):
    # Unlinking a lock file would detach any process already blocked on it.
    broker = self._broker()
    path = pathlib.Path(self.lease_dir) / "chip_slot0.lock"
    path.write_text(f"{_dead_pid()}\n")
    self.assertEqual(broker.reap_all(), 0)
    self.assertTrue(path.exists())

  def test_positions_are_one_based_everywhere(self):
    broker = self._broker()
    seen = []
    with broker.lease():
      with self.assertRaises(chip_broker.NoCapacityError) as raised:
        broker.acquire(
            timeout_sec=0.1, on_wait=lambda pos, cap: seen.append((pos, cap))
        )
    self.assertNotEmpty(seen)
    self.assertEqual(set(seen), {(1, 1)})
    self.assertEqual(raised.exception.queue_position, 1)

  def test_a_timeout_raises_no_capacity_with_a_full_record(self):
    broker = self._broker()
    with broker.lease():
      with self.assertRaises(chip_broker.NoCapacityError) as raised:
        broker.acquire(timeout_sec=0.0)
    self.assertEqual(
        raised.exception.to_dict(),
        {
            "timeout_sec": 0.0,
            "capacity": 1,
            "queue_position": 1,
            "n_chips": 1,
        },
    )

  def test_threads_are_served_in_arrival_order(self):
    broker = self._broker()
    holder = broker.acquire()
    order = []
    waiting = [threading.Event() for _ in range(4)]

    def wait_for_chip(i: int) -> None:
      claim = broker.acquire(
          timeout_sec=30.0, on_wait=lambda pos, cap: waiting[i].set()
      )
      order.append(i)
      time.sleep(0.02)
      claim.release()

    threads = []
    for i in range(4):
      thread = threading.Thread(target=wait_for_chip, args=(i,))
      thread.start()
      threads.append(thread)
      # The next thread starts only once this one holds its ticket.
      self.assertTrue(waiting[i].wait(10.0))
    holder.release()
    for thread in threads:
      thread.join(30.0)
    self.assertEqual(order, [0, 1, 2, 3])

  def test_processes_are_served_in_arrival_order(self):
    broker = self._broker()
    holder = broker.acquire()
    order_file = pathlib.Path(self.create_tempdir().full_path) / "order"
    lease_dir = self.lease_dir

    def wait_for_chip(i: int, ready_fd: int, inherited: Sequence[int]):
      # A forked child inherits the parent's lock descriptors. Close them,
      # or the parent's chip would stay leased until this child exits.
      for fd in inherited:
        os.close(fd)
      child = chip_broker.ChipBroker(
          lease_dir=lease_dir, chips=_synthetic_chips(1)
      )
      signalled = []

      def on_wait(position: int, capacity: int) -> None:
        del position, capacity
        if not signalled:
          signalled.append(True)
          os.write(ready_fd, b"w")

      claim = child.acquire(timeout_sec=30.0, on_wait=on_wait)
      with order_file.open("a") as f:
        f.write(f"{i}\n")
      time.sleep(0.02)
      claim.release()

    pids = []
    for i in range(3):
      read_fd, write_fd = os.pipe()
      pids.append(
          _fork(lambda i=i, w=write_fd: wait_for_chip(i, w, holder.fds))
      )
      os.close(write_fd)
      # The next child starts only once this one holds its ticket.
      self.assertEqual(os.read(read_fd, 1), b"w")
      os.close(read_fd)
    holder.release()
    for pid in pids:
      _, status = os.waitpid(pid, 0)
      self.assertEqual(os.waitstatus_to_exitcode(status), 0)
    self.assertEqual(order_file.read_text().split(), ["0", "1", "2"])

  def _start_whole_host_waiter(self) -> int:
    """Starts a process that waits for both chips while slot0 is held.

    Returns:
      The waiter's pid, once it holds its ticket. It is killed at cleanup.
    """
    held = os.open(
        pathlib.Path(self.lease_dir) / "chip_slot0.lock",
        os.O_CREAT | os.O_RDWR,
        0o666,
    )
    self.addCleanup(os.close, held)
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lease_dir = self.lease_dir
    read_fd, write_fd = os.pipe()

    def wait_for_both() -> None:
      waiter = chip_broker.ChipBroker(
          lease_dir=lease_dir, chips=_synthetic_chips(2)
      )
      signalled = []

      def on_wait(position: int, capacity: int) -> None:
        del position, capacity
        if not signalled:
          signalled.append(True)
          os.write(write_fd, b"w")

      waiter.acquire(n_chips=2, timeout_sec=60.0, on_wait=on_wait)

    pid = _fork(wait_for_both)

    def stop_waiter() -> None:
      os.kill(pid, signal.SIGKILL)
      os.waitpid(pid, 0)

    self.addCleanup(stop_waiter)
    os.close(write_fd)
    self.assertEqual(os.read(read_fd, 1), b"w")
    os.close(read_fd)
    return pid

  def test_a_stopped_older_waiter_does_not_block_free_chips(self):
    # Ctrl-Z on an older waiter for both chips must not keep slot1 idle until
    # that waiter's deadline.
    self.enter_context(mock.patch.object(chip_broker, "_STALE_TICKET_SEC", 0.3))
    pid = self._start_whole_host_waiter()
    os.kill(pid, signal.SIGSTOP)
    start = time.monotonic()
    with self._broker(n=2).lease(timeout_sec=20.0) as claim:
      self.assertEqual(claim.chip.pci_slot, "slot1")
    self.assertLess(time.monotonic() - start, 10.0)

  def test_a_live_older_waiter_for_several_chips_is_not_starved(self):
    self.enter_context(mock.patch.object(chip_broker, "_STALE_TICKET_SEC", 0.3))
    self._start_whole_host_waiter()
    with self.assertRaises(chip_broker.NoCapacityError) as raised:
      self._broker(n=2).acquire(timeout_sec=1.0)
    self.assertEqual(raised.exception.queue_position, 2)

  def test_a_fifo_planted_as_a_ticket_does_not_hang_the_queue(self):
    os.mkfifo(pathlib.Path(self.lease_dir) / f"ticket_{1:020d}")
    broker = self._broker()
    granted = []

    def lease() -> None:
      with broker.lease(timeout_sec=1.0) as claim:
        granted.append(claim.chip.pci_slot)

    thread = threading.Thread(target=lease, daemon=True)
    thread.start()
    thread.join(10.0)
    self.assertFalse(thread.is_alive())
    self.assertEqual(granted, ["slot0"])


class LivenessTest(absltest.TestCase):
  """The kernel frees a chip when the last holder of its lock exits."""

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.lease_dir = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(chip_broker, "_POLL_INTERVAL_SEC", 0.01)
    )
    self.broker = chip_broker.ChipBroker(
        lease_dir=self.lease_dir, chips=_synthetic_chips(1)
    )
    self.chip = self.broker.chips[0]

  def _leased(self) -> bool:
    return chip_broker.is_chip_leased(self.lease_dir, self.chip)

  def test_a_killed_holder_frees_its_chip(self):
    read_fd, write_fd = os.pipe()
    lease_dir = self.lease_dir

    def hold() -> None:
      broker = chip_broker.ChipBroker(
          lease_dir=lease_dir, chips=_synthetic_chips(1)
      )
      broker.acquire(timeout_sec=10.0)
      os.write(write_fd, b"l")
      signal.pause()

    pid = _fork(hold)
    os.close(write_fd)
    self.assertEqual(os.read(read_fd, 1), b"l")
    os.close(read_fd)
    self.assertTrue(self._leased())
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    with self.broker.lease(timeout_sec=0.0) as claim:
      self.assertEqual(claim.chip, self.chip)

  def test_a_worker_keeps_the_lease_after_its_orchestrator_is_killed(self):
    # The orchestrator takes the lease and starts a worker that inherits the
    # lock descriptors. Killing the orchestrator must not free the chip while
    # the worker still runs on it.
    read_fd, write_fd = os.pipe()
    lease_dir = self.lease_dir

    def orchestrate() -> None:
      broker = chip_broker.ChipBroker(
          lease_dir=lease_dir, chips=_synthetic_chips(1)
      )
      broker.acquire(timeout_sec=10.0)
      worker = os.fork()
      if worker == 0:
        try:
          signal.pause()
        finally:
          os._exit(0)  # pylint: disable=protected-access
      os.write(write_fd, f"{worker}\n".encode())
      signal.pause()

    orchestrator = _fork(orchestrate)
    os.close(write_fd)
    with os.fdopen(read_fd) as f:
      worker = int(f.readline())
    os.kill(orchestrator, signal.SIGKILL)
    os.waitpid(orchestrator, 0)
    self.assertTrue(self._leased())
    with self.assertRaises(chip_broker.NoCapacityError):
      self.broker.acquire(timeout_sec=0.0)
    os.kill(worker, signal.SIGKILL)
    # The worker was reparented, so this process cannot reap it. Its
    # descriptors close when it exits.
    self.assertTrue(_wait_for(lambda: not self._leased()))

  def test_a_subprocess_given_the_descriptors_shares_the_lease(self):
    sleep = "/bin/sleep"
    if not os.access(sleep, os.X_OK):
      self.skipTest(f"{sleep} is not available")
    claim = self.broker.acquire()
    worker = subprocess.Popen([sleep, "60"], pass_fds=claim.fds)
    self.addCleanup(worker.wait)
    self.addCleanup(worker.kill)
    claim.release()
    self.assertTrue(self._leased())
    worker.kill()
    worker.wait()
    self.assertFalse(self._leased())

  def test_the_lease_env_names_the_inherited_descriptors(self):
    claim = self.broker.acquire()
    self.addCleanup(claim.release)
    env = claim.env(environ={})
    self.assertEqual(chip_broker.inherited_lease_fds(env), claim.fds)

  def test_a_reused_descriptor_number_is_not_taken_for_a_lease(self):
    claim = self.broker.acquire()
    env = claim.env(environ={})
    claim.release()
    # The number may now name another file; the inode tells them apart.
    with open(self.create_tempfile().full_path) as other:
      del other
      self.assertEmpty(chip_broker.inherited_lease_fds(env))


class MultiChipLeaseTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.lease_dir = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(chip_broker, "_POLL_INTERVAL_SEC", 0.01)
    )

  def _broker(
      self, chips: Sequence[chip_broker.Chip]
  ) -> chip_broker.ChipBroker:
    return chip_broker.ChipBroker(lease_dir=self.lease_dir, chips=chips)

  def _hold_lock(self, chip: chip_broker.Chip) -> None:
    path = pathlib.Path(self.lease_dir) / f"chip_{chip.lease_key}.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    self.addCleanup(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

  def _sub_host(self) -> None:
    self.enter_context(
        mock.patch.object(chip_broker, "SUB_HOST_MULTICHIP", True)
    )

  def test_a_sub_host_request_leases_the_whole_host_by_default(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(2) as claim:
      self.assertEqual(claim.chips, tuple(broker.chips))
      self.assertEqual(claim.note, chip_broker.WHOLE_HOST_NOTE)
      env = claim.env(environ={})
    self.assertEqual(
        env["TPU_VISIBLE_DEVICE_PATHS"],
        "/dev/vfio/0,/dev/vfio/1,/dev/vfio/2,/dev/vfio/3",
    )
    # libtpu takes the host's own layout for a whole-host process.
    for name in (
        "TPU_CHIPS_PER_PROCESS_BOUNDS",
        "TPU_PROCESS_BOUNDS",
        "TPU_PROCESS_PORT",
        "TPU_PROCESS_ADDRESSES",
    ):
      self.assertNotIn(name, env)

  def test_a_whole_host_request_has_no_note(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(4) as claim:
      self.assertEqual(claim.note, "")
      self.assertLen(claim.chips, 4)

  def test_a_single_chip_lease_is_unchanged_by_the_whole_host_rule(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      env = claim.env(environ={})
    self.assertEqual(claim.note, "")
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/0")
    self.assertEqual(env["TPU_CHIPS_PER_PROCESS_BOUNDS"], "1,1,1")

  def test_a_whole_host_lease_waits_without_holding_free_chips(self):
    broker = self._broker(_device_chips(4))
    self._hold_lock(broker.chips[1])
    with self.assertRaises(chip_broker.NoCapacityError) as raised:
      broker.acquire(2, timeout_sec=0.05)
    self.assertEqual(raised.exception.n_chips, 4)
    for chip in broker.chips:
      if chip != broker.chips[1]:
        self.assertFalse(chip_broker.is_chip_leased(self.lease_dir, chip))

  def test_a_contiguous_lease_takes_an_aligned_free_block(self):
    self._sub_host()
    broker = self._broker(_device_chips(4))
    self._hold_lock(broker.chips[1])
    with broker.lease(2) as claim:
      self.assertEqual([c.index for c in claim.chips], [2, 3])

  def test_blocks_follow_pci_slots_not_the_device_order(self):
    # Discovery orders chips by device path, which need not be slot order.
    self._sub_host()
    chips = list(reversed(_device_chips(4)))
    broker = self._broker(chips)
    self._hold_lock(chips[3])  # Slot 0000:00:04.
    with broker.lease(2) as claim:
      self.assertEqual(
          [c.pci_slot for c in claim.chips], ["0000:00:06", "0000:00:07"]
      )

  def test_no_chip_is_held_after_a_failed_multi_chip_attempt(self):
    self._sub_host()
    broker = self._broker(_device_chips(4))
    self._hold_lock(broker.chips[1])
    self._hold_lock(broker.chips[2])
    with self.assertRaises(chip_broker.NoCapacityError):
      broker.acquire(2, timeout_sec=0.05)
    self.assertFalse(
        chip_broker.is_chip_leased(self.lease_dir, broker.chips[0])
    )
    self.assertFalse(
        chip_broker.is_chip_leased(self.lease_dir, broker.chips[3])
    )

  def test_two_chip_blocks_are_the_numa_pairs(self):
    self._sub_host()
    broker = self._broker(_device_chips(4, numa_nodes=[0, 0, 1, 1]))
    with broker.lease(2) as first, broker.lease(2) as second:
      self.assertEqual([c.index for c in first.chips], [0, 1])
      self.assertEqual([c.index for c in second.chips], [2, 3])
      self.assertEqual(first.numa_node, 0)
      self.assertEqual(second.numa_node, 1)
      self.assertEqual(second.numa_nodes, (1, 1))

  def test_single_numa_blocks_are_preferred(self):
    self._sub_host()
    broker = self._broker(_device_chips(4, numa_nodes=[0, 1, 1, 1]))
    with broker.lease(2) as claim:
      self.assertEqual([c.index for c in claim.chips], [2, 3])

  def test_a_non_contiguous_lease_prefers_one_numa_node(self):
    self._sub_host()
    broker = self._broker(_device_chips(4, numa_nodes=[0, 0, 1, 1]))
    self._hold_lock(broker.chips[1])
    with broker.lease(2, contiguous=False) as claim:
      self.assertEqual([c.index for c in claim.chips], [2, 3])

  def test_a_non_contiguous_lease_falls_back_across_numa_nodes(self):
    self._sub_host()
    broker = self._broker(_device_chips(4, numa_nodes=[0, 0, 1, 1]))
    self._hold_lock(broker.chips[1])
    self._hold_lock(broker.chips[3])
    with broker.lease(2, contiguous=False) as claim:
      self.assertEqual([c.index for c in claim.chips], [0, 2])
      self.assertIsNone(claim.numa_node)

  def test_a_block_size_that_cannot_be_aligned_is_refused(self):
    self._sub_host()
    broker = self._broker(_device_chips(4))
    with self.assertRaisesRegex(chip_broker.ChipBrokerError, "contiguous"):
      broker.acquire(3)

  def test_more_chips_than_managed_are_refused(self):
    broker = self._broker(_device_chips(2))
    with self.assertRaisesRegex(chip_broker.ChipBrokerError, "manages 2"):
      broker.acquire(4)

  def test_env_for_one_chip(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      env = claim.env(environ={})
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/0")
    self.assertEqual(env["TPU_CHIPS_PER_PROCESS_BOUNDS"], "1,1,1")
    self.assertEqual(env["TPU_PROCESS_BOUNDS"], "1,1,1")
    self.assertEqual(env["ALLOW_MULTIPLE_LIBTPU_LOAD"], "1")
    self.assertEqual(env["TPU_PROCESS_PORT"], str(claim.process_port))

  def test_env_for_two_chips(self):
    self._sub_host()
    broker = self._broker(_device_chips(4))
    with broker.lease(2) as claim:
      env = claim.env(environ={})
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/0,/dev/vfio/1")
    self.assertEqual(env["TPU_CHIPS_PER_PROCESS_BOUNDS"], "2,1,1")
    self.assertEqual(env["TPU_PROCESS_BOUNDS"], "1,1,1")
    self.assertEqual(env["ALLOW_MULTIPLE_LIBTPU_LOAD"], "1")

  def test_env_for_four_chips(self):
    self._sub_host()
    broker = self._broker(_device_chips(4))
    with broker.lease(4) as claim:
      env = claim.env(environ={})
    self.assertEqual(
        env["TPU_VISIBLE_DEVICE_PATHS"],
        "/dev/vfio/0,/dev/vfio/1,/dev/vfio/2,/dev/vfio/3",
    )
    self.assertEqual(env["TPU_CHIPS_PER_PROCESS_BOUNDS"], "2,2,1")
    self.assertEqual(env["TPU_PROCESS_BOUNDS"], "1,1,1")

  def test_concurrent_leases_get_distinct_ports(self):
    broker = self._broker(_device_chips(4))
    with broker.lease() as first, broker.lease() as second:
      self.assertNotEqual(
          first.env(environ={})["TPU_PROCESS_PORT"],
          second.env(environ={})["TPU_PROCESS_PORT"],
      )

  def test_env_on_a_slice_host_makes_the_host_a_single_box(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      env = claim.env(environ=_SLICE_HOST_ENVIRON)
    self.assertEqual(env["TPU_HOST_BOUNDS"], "1,1,1")
    self.assertEqual(env["TPU_WORKER_ID"], "0")
    self.assertEqual(env["TPU_WORKER_HOSTNAMES"], "localhost")
    self.assertEqual(env["TPU_SKIP_MDS_QUERY"], "true")
    self.assertIsNone(env["MEGASCALE_NUM_SLICES"])
    self.assertIsNone(env["MEGASCALE_COORDINATOR_ADDRESS"])
    self.assertEqual(env["TPU_VISIBLE_DEVICE_PATHS"], "/dev/vfio/0")

  def test_whole_host_env_on_a_slice_host_names_the_host_layout(self):
    # The metadata server is off, so the layout must come from the env.
    broker = self._broker(_device_chips(4))
    with broker.lease(4) as claim:
      env = claim.env(environ=_SLICE_HOST_ENVIRON)
    self.assertEqual(env["TPU_CHIPS_PER_HOST_BOUNDS"], "2,2,1")
    self.assertEqual(env["TPU_HOST_BOUNDS"], "1,1,1")
    self.assertNotIn("TPU_CHIPS_PER_PROCESS_BOUNDS", env)

  def test_env_on_a_single_host_leaves_the_slice_settings(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      env = claim.env(environ={"TPU_WORKER_HOSTNAMES": "localhost"})
    for name in ("TPU_HOST_BOUNDS", "TPU_WORKER_ID", "TPU_SKIP_MDS_QUERY"):
      self.assertNotIn(name, env)

  def test_multihost_env_keeps_only_the_chip_selection(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      env = claim.env(multihost=True, environ=_SLICE_HOST_ENVIRON)
    self.assertCountEqual(
        env,
        [
            "ALLOW_MULTIPLE_LIBTPU_LOAD",
            "XLOOP_LEASE_FDS",
            *chip_broker.SELECTION_ENV_VARS,
        ],
    )

  def test_single_box_keys_are_exactly_the_multihost_difference(self):
    broker = self._broker(_device_chips(4))
    with broker.lease(1) as claim:
      single_box = claim.env(environ=_SLICE_HOST_ENVIRON)
      multihost = claim.env(multihost=True, environ=_SLICE_HOST_ENVIRON)
    kept = {
        name: value
        for name, value in single_box.items()
        if not chip_broker.is_single_box_key(name)
    }
    self.assertEqual(kept, multihost)


class LeaseDirTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _clear_env(self)
    self.root = pathlib.Path(self.create_tempdir().full_path)

  def _broker(self, lease_dir: str | None) -> chip_broker.ChipBroker:
    return chip_broker.ChipBroker(
        lease_dir=lease_dir, chips=_synthetic_chips(1)
    )

  def test_default_is_a_fixed_path_shared_across_users(self):
    # Must not be keyed by user or by TMPDIR: chips are host-global, so a
    # per-user namespace would let two users each lease the same chip.
    self.assertEqual(chip_broker.default_lease_dir(), "/tmp/xloop_chips")

  def test_the_environment_variable_moves_the_lease_dir(self):
    custom = self.root / "shared" / "leases"
    with mock.patch.dict(os.environ, {"XLOOP_LEASE_DIR": str(custom)}):
      self.assertEqual(chip_broker.default_lease_dir(), str(custom))
      broker = self._broker(None)
    self.assertEqual(broker.lease_dir, str(custom))
    self.assertTrue(custom.is_dir())

  def test_a_new_directory_is_open_to_other_users_with_the_sticky_bit(self):
    self.addCleanup(os.umask, os.umask(0o022))
    directory = self.root / "chips"
    self._broker(str(directory))
    self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o1777)

  def test_an_own_directory_with_another_mode_is_fixed(self):
    directory = self.root / "chips"
    directory.mkdir(mode=0o755)
    self._broker(str(directory))
    self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o1777)

  def test_a_symlink_is_refused(self):
    target = self.root / "elsewhere"
    target.mkdir()
    link = self.root / "chips"
    link.symlink_to(target)
    with self.assertRaisesRegex(chip_broker.ChipBrokerError, "symlink"):
      self._broker(str(link))
    self.assertNotEqual(stat.S_IMODE(target.stat().st_mode), 0o1777)

  def test_a_file_is_refused(self):
    path = self.root / "chips"
    path.write_text("")
    with self.assertRaisesRegex(chip_broker.ChipBrokerError, "not a directory"):
      self._broker(str(path))

  def _as_another_user(self, directory: pathlib.Path) -> None:
    """Makes `directory` look like another user's directory."""
    # This process claims a uid that owns nothing. Root may own the
    # directory, so root makes it belong to another uid.
    if os.geteuid() == 0:
      os.chown(directory, 4242, -1)
    else:
      self.enter_context(
          mock.patch.object(
              os, "geteuid", autospec=True, return_value=os.geteuid() + 4242
          )
      )

  def test_a_shared_directory_of_another_user_is_used(self):
    # The first user to run creates the directory with mode 1777. A second
    # user must lease from the same directory, not fail.
    directory = self.root / "chips"
    directory.mkdir(mode=0o1777)
    directory.chmod(0o1777)
    self._as_another_user(directory)
    broker = self._broker(str(directory))
    with broker.lease(timeout_sec=0.0) as claim:
      self.assertTrue(chip_broker.is_chip_leased(str(directory), claim.chip))

  def test_a_private_directory_of_another_user_is_refused(self):
    directory = self.root / "chips"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    self._as_another_user(directory)
    with self.assertRaisesRegex(
        chip_broker.ChipBrokerError, "has mode 755.*belongs to uid"
    ):
      self._broker(str(directory))


class ForeignManagerTest(absltest.TestCase):

  def test_no_manager_on_an_ordinary_host(self):
    with mock.patch.dict(os.environ, {"XLOOP_FOREIGN_MANAGER_PATHS": ""}):
      self.assertIsNone(chip_broker.detect_foreign_manager())

  def test_absent_marker_is_not_a_manager(self):
    missing = os.path.join(self.create_tempdir().full_path, "runtime.sock")
    with mock.patch.dict(os.environ, {"XLOOP_FOREIGN_MANAGER_PATHS": missing}):
      self.assertIsNone(chip_broker.detect_foreign_manager())

  def test_foreign_runtime_socket_is_detected(self):
    tmpdir = self.create_tempdir()
    marker = tmpdir.create_file("runtime.sock").full_path
    missing = os.path.join(tmpdir.full_path, "absent.sock")
    with mock.patch.dict(
        os.environ,
        {"XLOOP_FOREIGN_MANAGER_PATHS": os.pathsep.join([missing, marker])},
    ):
      reason = chip_broker.detect_foreign_manager()
    self.assertIsNotNone(reason)
    self.assertIn(marker, reason)

  def test_broker_refuses_to_start_under_a_foreign_manager(self):
    with mock.patch.object(
        chip_broker,
        "detect_foreign_manager",
        autospec=True,
        return_value="daemon present",
    ):
      with self.assertRaisesRegex(chip_broker.ChipBrokerError, "daemon"):
        chip_broker.ChipBroker(chips=_synthetic_chips(1))


if __name__ == "__main__":
  absltest.main()
