"""Unit tests for hlo_shape_utils."""

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import hlo_shape_utils


class HloShapeUtilsTest(parameterized.TestCase):

  def test_parse_hlo_tensor_shapes_matmul(self):
    expr = (
        "%custom-call.1 = bf16[4,4096,4096]{2,1,0} custom-call("
        "bf16[4,4096,2048]{2,1,0} %p0, bf16[2048,4096]{1,0} %p1), "
        "custom_call_target=\"tpu_custom_call\""
    )
    out_shape, operand_shapes = hlo_shape_utils.parse_hlo_tensor_shapes(expr)
    self.assertEqual(out_shape, ("bf16", [4, 4096, 4096]))
    self.assertEqual(
        operand_shapes,
        [("bf16", [4, 4096, 2048]), ("bf16", [2048, 4096])],
    )

  def test_parse_and_derive_buffer_output_shape(self):
    expr = (
        "%custom-call.1 = b(bf16[4,4096,4096]) custom-call("
        "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
    )
    out_shape, operand_shapes = hlo_shape_utils.parse_hlo_tensor_shapes(expr)
    self.assertEqual(out_shape, ("bf16", [4, 4096, 4096]))
    self.assertEqual(
        operand_shapes,
        [("bf16", [4, 4096, 2048]), ("bf16", [2048, 4096])],
    )
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="%custom-call.1"
        )
    )
    self.assertEqual(provenance, "derived_from_shapes")
    self.assertEqual(flops, float(2 * 4 * 4096 * 4096 * 2048))
    self.assertEqual(
        bytes_acc,
        float(2 * (4 * 4096 * 4096 + 4 * 4096 * 2048 + 2048 * 4096)),
    )

  def test_parse_empty_buffer_output_shape(self):
    expr = "%custom-call.2 = b() custom-call(f32[8] %p0)"
    out_shape, operand_shapes = hlo_shape_utils.parse_hlo_tensor_shapes(expr)
    self.assertIsNone(out_shape)
    self.assertEqual(operand_shapes, [("f32", [8])])

  @parameterized.named_parameters(
      dict(
          testcase_name="attribute_with_equals_sign",
          expression=(
              "f32[8,128] custom-call(f32[8,64] %p0, f32[64,128] %p1),"
              ' custom_call_target="foo"'
          ),
      ),
      dict(
          testcase_name="no_attributes",
          expression="f32[8,128] custom-call(f32[8,64] %p0, f32[64,128] %p1)",
      ),
      dict(
          testcase_name="buffer_output",
          expression=(
              "b(f32[8,128]) custom-call(f32[8,64] %p0, f32[64,128] %p1)"
          ),
      ),
      dict(
          testcase_name="nameless_root_tuple_output",
          expression=(
              "ROOT (f32[8,128], s32[4]) custom-call(f32[8,64] %p0,"
              " f32[64,128] %p1)"
          ),
      ),
  )
  def test_parse_hlo_tensor_shapes_without_lhs(self, expression: str):
    out_shape, operand_shapes = hlo_shape_utils.parse_hlo_tensor_shapes(
        expression
    )
    self.assertEqual(out_shape, ("f32", [8, 128]))
    self.assertEqual(operand_shapes, [("f32", [8, 64]), ("f32", [64, 128])])

  @parameterized.named_parameters(
      dict(
          testcase_name="tiled_layout_before_opcode",
          expression=(
              "%matmul.1 = f32[8192,4096]{1,0:T(8,128)} custom-call("
              "f32[8192,1024]{1,0:T(8,128)} %x.1, "
              "f32[1024,4096]{1,0:T(8,128)} %y.1)"
          ),
          expected=True,
      ),
      dict(
          testcase_name="no_lhs_with_backend_config",
          expression='f32[8] custom-call(f32[8] %p0), backend_config="foo"',
          expected=True,
      ),
      dict(
          testcase_name="buffer_output",
          expression="%cc.1 = b(f32[8]) custom-call(f32[8] %p0)",
          expected=True,
      ),
      dict(
          testcase_name="nameless_root_tuple_output",
          expression="ROOT (f32[8], s32[]) custom-call(f32[8] %p0)",
          expected=True,
      ),
      dict(
          testcase_name="fusion_calling_custom_call_body",
          expression="f32[8] fusion(f32[8] %p0), calls=%custom_call_body",
          expected=False,
      ),
      dict(
          testcase_name="fusion_with_custom_call_metadata",
          expression=(
              "f32[8] fusion(f32[8] %p0), kind=kLoop,"
              ' metadata={op_name="custom_call_foo"}'
          ),
          expected=False,
      ),
  )
  def test_is_custom_call_op_reads_opcode_from_expression(
      self, expression: str, expected: bool
  ):
    self.assertEqual(
        hlo_shape_utils.is_custom_call_op("op.1", "other", expression),
        expected,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="name_percent_hyphen",
          op_name="%custom-call.5",
          expected=True,
      ),
      dict(
          testcase_name="name_upper_underscore",
          op_name="CUSTOM_CALL.3",
          expected=True,
      ),
      dict(
          testcase_name="name_embedded_underscore",
          op_name="my_custom_call_kernel",
          expected=True,
      ),
      dict(
          testcase_name="category_mixed_case",
          op_name="tpu_kernel",
          op_category="Custom-Call",
          expected=True,
      ),
      dict(
          testcase_name="category_substring",
          op_name="tpu_kernel",
          op_category="tpu custom-call",
          expected=True,
      ),
      dict(
          testcase_name="expression_custom_call_target",
          op_name="my_flash_attn",
          op_category="other",
          expr='custom_call_target="tpu_custom_call"',
          expected=True,
      ),
      dict(
          testcase_name="expression_tuple_output_with_lhs",
          op_name="my_tuple_cc",
          op_category="other",
          expr=(
              "%my_tuple_cc = (bf16[4,4096], s32[4])"
              " custom-call(bf16[4] %p0)"
          ),
          expected=True,
      ),
      dict(
          testcase_name="operand_underscore_custom_call",
          op_name="fusion.1",
          op_category="loop fusion",
          expr="%fusion.1 = f32[8] add(%custom_call_operand, %p0)",
          expected=False,
      ),
      dict(
          testcase_name="operand_hyphen_custom_call",
          op_name="fusion.1",
          op_category="loop fusion",
          expr=(
              "%fusion.1 = bf16[4,4096] fusion("
              "bf16[4,4096] %custom-call.1, bf16[4,4096] %p0)"
          ),
          expected=False,
      ),
  )
  def test_is_custom_call_op(
      self,
      op_name: str,
      expected: bool,
      op_category: str = "",
      expr: str = "",
  ):
    self.assertEqual(
        hlo_shape_utils.is_custom_call_op(op_name, op_category, expr),
        expected,
    )

  def test_derive_custom_call_flops_and_bytes_contraction(self):
    expr = (
        "%custom-call.1 = bf16[4,4096,4096] custom-call("
        "bf16[4,4096,2048] %p0, bf16[2048,4096] %p1)"
    )
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="%custom-call.1"
        )
    )
    # 2 * B * M * N * K = 2 * 4 * 4096 * 4096 * 2048 = 274877906944
    expected_flops = float(2 * 4 * 4096 * 4096 * 2048)
    # Bytes = 2 * (4*4096*4096 + 4*4096*2048 + 2048*4096)
    expected_bytes = float(
        2 * (4 * 4096 * 4096 + 4 * 4096 * 2048 + 2048 * 4096)
    )
    self.assertEqual(provenance, "derived_from_shapes")
    self.assertEqual(flops, expected_flops)
    self.assertEqual(bytes_acc, expected_bytes)

  def test_derive_custom_call_flops_and_bytes_opaque(self):
    expr = "%custom-call.2 = u32[128] custom-call(u32[128] %p0)"
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="%custom-call.2"
        )
    )
    self.assertEqual(provenance, "opaque_custom_call")
    self.assertIsNone(flops)
    self.assertIsNone(bytes_acc)

  def test_derive_standard_xla_op(self):
    expr = "%add.1 = f32[1024,1024] add(f32[1024,1024] %a, f32[1024,1024] %b)"
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="elementwise", name="%add.1"
        )
    )
    self.assertEqual(provenance, "xla_cost_model")
    self.assertIsNone(flops)
    self.assertIsNone(bytes_acc)

  def test_derive_single_operand_2d_pallas_returns_opaque(self):
    expr = (
        "%run_pallas.1 = f32[2048,2048] custom-call(f32[2048,2048] %x_ref.1),"
        " custom_call_target=\"tpu_custom_call\""
    )
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="%run_pallas.1"
        )
    )
    self.assertEqual(provenance, "opaque_custom_call")
    self.assertIsNone(flops)
    self.assertIsNone(bytes_acc)

  def test_derive_v7x_pallas_matmul_shape(self):
    expr = (
        "%matmul_optimized.1 = f32[8192,4096]{1,0:T(8,128)} custom-call("
        "f32[8192,1024]{1,0:T(8,128)} %x.1, f32[1024,4096]{1,0:T(8,128)} %y.1),"
        " custom_call_target=\"tpu_custom_call\""
    )
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="matmul_optimized.1"
        )
    )
    self.assertEqual(provenance, "derived_from_shapes")
    self.assertEqual(flops, 68719476736.0)
    self.assertEqual(bytes_acc, 184549376.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="excludes_transcendentals_from_flops",
          cost_json=(
              '{"flops":"17179869184","transcendentals":"33554432",'
              '"bytes_accessed":"19464192"}'
          ),
          expected_flops=17179869184.0,
          expected_bytes=19464192.0,
      ),
      dict(
          testcase_name="zero_flops_with_bytes_and_transcendentals",
          cost_json=(
              '{"flops":"0","transcendentals":"4096","bytes_accessed":"8192"}'
          ),
          expected_flops=0.0,
          expected_bytes=8192.0,
      ),
  )
  def test_derive_cost_estimate_excludes_transcendentals(
      self,
      cost_json: str,
      expected_flops: float,
      expected_bytes: float,
  ):
    expr = (
        "%attn.1 = bf16[32,1024,128] custom-call(bf16[32,1024,128] %q,"
        ' bf16[32,1024,128] %k, bf16[32,1024,128] %v),'
        ' custom_call_target="tpu_custom_call",'
        ' backend_config={"custom_call_config":'
        f'{{"cost_estimate":{cost_json}}}}}'
    )
    flops, bytes_acc, provenance = (
        hlo_shape_utils.derive_custom_call_flops_and_bytes(
            expr, category="custom-call", name="%attn.1"
        )
    )
    self.assertEqual(provenance, "xla_cost_model")
    self.assertEqual(flops, expected_flops)
    self.assertEqual(bytes_acc, expected_bytes)


if __name__ == "__main__":
  absltest.main()
