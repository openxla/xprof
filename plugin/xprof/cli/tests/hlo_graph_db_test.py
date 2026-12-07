"""Unit tests for hlo_graph_db."""

from collections.abc import Sequence
import functools
import importlib.resources
import textwrap
from typing import Any

from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool
from google.protobuf import message_factory

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import hlo_graph_db
from xprof.cli.internal.oss import hlo_tools as oss_hlo_tools

# A module with an entry computation and one fused (non-entry) computation.
_HLO_TEXT = textwrap.dedent("""\
    HloModule m

    %fused (param_0: f32[8]) -> f32[8] {
      %param_0 = f32[8]{0} parameter(0)
      ROOT %add = f32[8]{0} add(%param_0, %param_0)
    }

    ENTRY %main (arg0: f32[8]) -> f32[8] {
      %arg0 = f32[8]{0} parameter(0)
      ROOT %fusion = f32[8]{0} fusion(%arg0), kind=kLoop, calls=%fused
    }
    """)

_F32_ELEMENT_TYPE = 11


@functools.cache
def _load_hlo_proto_class() -> type[Any]:
  """Builds the real xla.HloProto message class from the bundled descriptor."""
  package = oss_hlo_tools.__package__
  if not package:
    raise RuntimeError("Missing package name for oss hlo_tools.")
  raw_descriptor_set = (
      importlib.resources.files(package)
      .joinpath("hlo_descriptor_set.pb")
      .read_bytes()
  )
  # Protobuf stubs omit FileDescriptorSet on google.protobuf.descriptor_pb2.
  descriptor_set = descriptor_pb2.FileDescriptorSet()  # pyrefly: ignore[missing-attribute]
  descriptor_set.ParseFromString(raw_descriptor_set)
  pool = descriptor_pool.DescriptorPool()
  pending = {
      file_descriptor.name: file_descriptor
      for file_descriptor in descriptor_set.file
  }
  added: set[str] = set()
  while pending:
    ready = [
        name
        for name, file_descriptor in pending.items()
        if all(dependency in added for dependency in file_descriptor.dependency)
    ]
    if not ready:
      raise RuntimeError(
          f"Unresolved descriptor dependencies: {sorted(pending)}"
      )
    for name in ready:
      pool.AddSerializedFile(pending.pop(name).SerializeToString())
      added.add(name)
  descriptor = pool.FindMessageTypeByName("xla.HloProto")
  return message_factory.GetMessageClass(descriptor)


def _make_custom_call_proto(
    *,
    payloads: Sequence[bytes] = (),
    backend_config: bytes = b"",
    payload_id: int | None = None,
    payload_value: bytes | None = None,
    empty_payload: bool = False,
) -> Any:
  """Creates an xla.HloProto with one custom-call instruction.

  Args:
    payloads: Interned payload bytes to populate on HloModuleProto.payloads.
    backend_config: Legacy backend_config bytes to set when non-empty.
    payload_id: Interned payload index to set on backend_config_payload.id, or
      None to leave unset.
    payload_value: Inline payload bytes to set on backend_config_payload.value
      when payload_id is None, or None to leave unset.
    empty_payload: When True and both payload_id and payload_value are None,
      marks backend_config_payload present with no payload_source selected.

  Returns:
    Constructed xla.HloProto message instance.
  """
  hlo_proto = _load_hlo_proto_class()()
  module = hlo_proto.hlo_module
  module.name = "payload_test_module"
  module.entry_computation_id = 1
  module.payloads.extend(payloads)

  computation = module.computations.add()
  computation.id = 1
  computation.name = "main"
  computation.root_id = 2

  parameter = computation.instructions.add()
  parameter.id = 1
  parameter.name = "p0"
  parameter.opcode = "parameter"
  parameter.parameter_number = 0
  parameter.shape.element_type = _F32_ELEMENT_TYPE
  parameter.shape.dimensions.extend([4, 8])

  instruction = computation.instructions.add()
  instruction.id = 2
  instruction.name = "custom-call.1"
  instruction.opcode = "custom-call"
  instruction.custom_call_target = "tpu_custom_call"
  instruction.operand_ids.append(1)
  instruction.shape.element_type = _F32_ELEMENT_TYPE
  instruction.shape.dimensions.extend([4, 8])

  if backend_config:
    instruction.backend_config = backend_config
  if payload_id is not None:
    instruction.backend_config_payload.id = payload_id
  elif payload_value is not None:
    instruction.backend_config_payload.value = payload_value
  elif empty_payload:
    instruction.backend_config_payload.SetInParent()

  return hlo_proto


class HloGraphDbTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.db = hlo_graph_db.HloGraphDb.from_text(_HLO_TEXT)
    self.addCleanup(self.db.close)

  def test_ensure_all_indexed_indexes_non_entry_computation(self):
    self.assertCountEqual(self.db.comp_instr_ids, ["main"])

    self.db.ensure_all_indexed()

    self.assertCountEqual(self.db.comp_instr_ids, ["fused", "main"])

  def test_ensure_all_indexed_maps_non_entry_instructions(self):
    self.db.ensure_all_indexed()

    fused_ids = self.db.comp_instr_ids["fused"]
    self.assertEqual(
        [self.db.id_to_name[iid] for iid in fused_ids], ["param_0", "add"]
    )
    self.assertEqual(self.db.id_to_name[self.db.comp_root_id["fused"]], "add")

  def test_ensure_all_indexed_second_call_changes_nothing(self):
    self.db.ensure_all_indexed()
    names_after_first_call = dict(self.db.id_to_name)
    self.assertCountEqual(
        names_after_first_call.values(), ["arg0", "fusion", "param_0", "add"]
    )

    self.db.ensure_all_indexed()

    self.assertEqual(self.db.id_to_name, names_after_first_call)


class HloGraphDbBackendConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="interned_payload_id_zero",
          payloads=(b'{"flag": "from_id_0"}',),
          backend_config=b"",
          payload_id=0,
          payload_value=None,
          empty_payload=False,
          expected_config='{"flag": "from_id_0"}',
      ),
      dict(
          testcase_name="interned_payload_nonzero_id",
          payloads=(b'{"slot": 0}', b'{"slot": 1}'),
          backend_config=b"",
          payload_id=1,
          payload_value=None,
          empty_payload=False,
          expected_config='{"slot": 1}',
      ),
      dict(
          testcase_name="inline_payload_value",
          payloads=(),
          backend_config=b"",
          payload_id=None,
          payload_value=b'{"inline": true}',
          empty_payload=False,
          expected_config='{"inline": true}',
      ),
      dict(
          testcase_name="payload_takes_precedence_over_legacy_backend_config",
          payloads=(b'{"source": "payload"}',),
          backend_config=b'{"source": "legacy"}',
          payload_id=0,
          payload_value=None,
          empty_payload=False,
          expected_config='{"source": "payload"}',
      ),
      dict(
          testcase_name="legacy_backend_config_when_payload_unset",
          payloads=(),
          backend_config=b'{"source": "legacy"}',
          payload_id=None,
          payload_value=None,
          empty_payload=False,
          expected_config='{"source": "legacy"}',
      ),
      dict(
          testcase_name="empty_payload_falls_back_to_legacy_backend_config",
          payloads=(),
          backend_config=b'{"source": "legacy"}',
          payload_id=None,
          payload_value=None,
          empty_payload=True,
          expected_config='{"source": "legacy"}',
      ),
  )
  def test_format_instruction_resolves_backend_config(
      self,
      payloads: Sequence[bytes],
      backend_config: bytes,
      payload_id: int | None,
      payload_value: bytes | None,
      empty_payload: bool,
      expected_config: str,
  ):
    hlo_proto = _make_custom_call_proto(
        payloads=payloads,
        backend_config=backend_config,
        payload_id=payload_id,
        payload_value=payload_value,
        empty_payload=empty_payload,
    )
    db = hlo_graph_db.HloGraphDb.from_proto(hlo_proto)
    self.addCleanup(db.close)

    formatted = db.format_instruction(2)
    self.assertIn(f"backend_config={expected_config}", formatted)

  @parameterized.named_parameters(
      dict(
          testcase_name="negative_payload_id",
          payloads=(b'{"slot": 0}',),
          payload_id=-1,
      ),
      dict(
          testcase_name="out_of_range_payload_id",
          payloads=(b'{"slot": 0}',),
          payload_id=5,
      ),
      dict(
          testcase_name="empty_module_payloads",
          payloads=(),
          payload_id=0,
      ),
  )
  def test_format_instruction_ignores_invalid_payload_id(
      self,
      payloads: Sequence[bytes],
      payload_id: int,
  ):
    hlo_proto = _make_custom_call_proto(
        payloads=payloads,
        payload_id=payload_id,
    )
    db = hlo_graph_db.HloGraphDb.from_proto(hlo_proto)
    self.addCleanup(db.close)

    formatted = db.format_instruction(2)
    self.assertNotIn("backend_config=", formatted)

  @parameterized.named_parameters(
      dict(
          testcase_name="interned_cost_estimate_payload",
          payloads=(
              (
                  b'{"custom_call_config":{"cost_estimate":'
                  b'{"flops":"4096","bytes_accessed":"1024"}}}'
              ),
          ),
          payload_id=0,
          payload_value=None,
          expected_flops=4096.0,
          expected_bytes=1024.0,
      ),
      dict(
          testcase_name="inline_cost_estimate_payload",
          payloads=(),
          payload_id=None,
          payload_value=(
              b'{"custom_call_config":{"cost_estimate":'
              b'{"flops":"2048","bytes_accessed":"512"}}}'
          ),
          expected_flops=2048.0,
          expected_bytes=512.0,
      ),
  )
  def test_opcode_stats_parses_cost_estimate_from_backend_config_payload(
      self,
      payloads: Sequence[bytes],
      payload_id: int | None,
      payload_value: bytes | None,
      expected_flops: float,
      expected_bytes: float,
  ):
    hlo_proto = _make_custom_call_proto(
        payloads=payloads,
        payload_id=payload_id,
        payload_value=payload_value,
    )
    db = hlo_graph_db.HloGraphDb.from_proto(hlo_proto)
    self.addCleanup(db.close)

    stats = db.query(mode="opcode_stats")
    custom_call_rows = [
        row for row in stats["rows"] if row["opcode"] == "custom-call"
    ]
    self.assertLen(custom_call_rows, 1)
    self.assertAlmostEqual(custom_call_rows[0]["total_flops"], expected_flops)
    self.assertAlmostEqual(custom_call_rows[0]["total_bytes"], expected_bytes)


if __name__ == "__main__":
  absltest.main()
