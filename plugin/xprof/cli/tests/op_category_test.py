"""Unit tests for op_category."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from xprof.cli.internal import hlo_op_loader
from xprof.cli.internal import op_category
try:
  from xprof.cli.tests import op_category_test_utils as test_utils
except ImportError:  # A wheel install: pytest puts tests/ on sys.path.
  import op_category_test_utils as test_utils


class OpCategoryTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="collective_opcode",
          features=op_category.OpFeatures(opcode="all-reduce"),
          expected="collective",
      ),
      dict(
          testcase_name="collective_nccl",
          features=op_category.OpFeatures(
              opcode="custom-call", kernel_name="ncclDevKernel_AllGather"
          ),
          expected="collective",
      ),
      dict(
          testcase_name="collective_triton",
          features=op_category.OpFeatures(
              opcode="fusion", backend_fusion_kind="__triton_collective"
          ),
          expected="collective",
      ),
      dict(
          testcase_name="fused_matmul_collective_guard",
          features=op_category.OpFeatures(
              opcode="fusion",
              fusion_kind="kOutput",
              fused_opcodes=frozenset({"all-gather", "convolution"}),
          ),
          expected="matmul_conv",
      ),
      dict(
          testcase_name="fused_ragged_dot_collective_guard",
          features=op_category.OpFeatures(
              opcode="fusion",
              fused_opcodes=frozenset({"all-to-all", "ragged-dot"}),
          ),
          expected="moe_grouped_matmul",
      ),
      dict(
          testcase_name="attention_rpad",
          features=op_category.OpFeatures(
              instruction_name="RPAd-p128.1", opcode="custom-call"
          ),
          expected="attention",
      ),
      dict(
          testcase_name="attention_scope",
          features=op_category.OpFeatures(
              opcode="fusion", op_name="jit(f)/multi_head_attention"
          ),
          expected="attention",
      ),
      dict(
          testcase_name="moe_grouped_matmul",
          features=op_category.OpFeatures(
              custom_call_target="__cublas$lt$groupedMatmul"
          ),
          expected="moe_grouped_matmul",
      ),
      dict(
          testcase_name="matmul_gpu_gemm",
          features=op_category.OpFeatures(kernel_name="ampere_sgemm_64"),
          expected="matmul_conv",
      ),
      dict(
          testcase_name="gemma_not_gemm",
          features=op_category.OpFeatures(kernel_name="gemma_embed"),
          expected="other",
      ),
      dict(
          testcase_name="kloop_gemm_fusion_with_proto",
          features=op_category.OpFeatures(
              instruction_name="gemm_fusion_dot_general.31",
              opcode="fusion",
              fusion_kind="kLoop",
              fused_opcodes=frozenset({"convert"}),
              has_proto=True,
          ),
          expected="elementwise",
      ),
      dict(
          testcase_name="norm_scope",
          features=op_category.OpFeatures(op_name="jit(f)/rms_norm_2"),
          expected="norm",
      ),
      dict(
          testcase_name="jit_normal_not_norm",
          features=op_category.OpFeatures(
              opcode="fusion", op_name="jit(_normal)", fusion_kind="kLoop"
          ),
          expected="elementwise",
      ),
      dict(
          testcase_name="reduction",
          features=op_category.OpFeatures(opcode="reduce"),
          expected="reduction",
      ),
      dict(
          testcase_name="gather_scatter",
          features=op_category.OpFeatures(opcode="scatter"),
          expected="gather_scatter",
      ),
      dict(
          testcase_name="sort_topk",
          features=op_category.OpFeatures(
              instruction_name="my_topk.1", opcode="custom-call"
          ),
          expected="sort_topk",
      ),
      dict(
          testcase_name="copy_transpose_bitcast_convert",
          features=op_category.OpFeatures(opcode="bitcast-convert"),
          expected="copy_transpose",
      ),
      dict(
          testcase_name="custom_other_cudnn_fusion",
          features=op_category.OpFeatures(
              opcode="fusion",
              fusion_kind="kCustom",
              backend_fusion_kind="__cudnn$fusion",
          ),
          expected="custom_other",
      ),
      dict(
          testcase_name="other_fallback",
          features=op_category.OpFeatures(opcode="while"),
          expected="other",
      ),
  )
  def test_classify_op(self, features: op_category.OpFeatures, expected: str):
    self.assertEqual(expected, op_category.classify_op(features))

  def test_coarse_category_unknown_kind_and_concatenate(self):
    fusion = hlo_op_loader.OpEvent(
        "%dot_f.1 = f32[] fusion(%a), kind=kUnknown", "dot_f.1", 0, 10
    )
    self.assertEqual(
        "matmul/convolution fusion", op_category.coarse_category(fusion)
    )
    concat = hlo_op_loader.OpEvent("%c = f32[] concatenate(%a, %b)", "c", 0, 10)
    self.assertEqual("other", op_category.coarse_category(concat))

  def test_compute_op_categories_keeps_zero_self_time_and_unrounded_ms(self):
    space = test_utils.new_space("h0")
    dev = test_utils.PlaneBuilder(space.planes.add(name="/device:TPU:0"))
    mods = dev.line("XLA Modules")
    dev.event(mods, "jit_step(7)", offset_ps=0, duration_ps=100_000)
    ops = dev.line("XLA Ops")
    dev.event(
        ops,
        "%while.1 = f32[] while(%p)",
        display_name="while.1",
        offset_ps=0,
        duration_ps=16_240,
    )
    dev.event(
        ops,
        "%copy-done.1 = f32[] copy-done(%x)",
        display_name="copy-done.1",
        offset_ps=0,
        duration_ps=16_240,
    )
    result = op_category.compute_op_categories([("h0.xplane.pb", space)])
    self.assertNotIn("meta", result)
    self.assertEqual(2, result["total_event_count"])
    self.assertEqual(16_240 / 1e9, result["total_self_time_ms"])
    self.assertEqual(1, result["categories"]["other"]["event_count"])
    self.assertEqual(1, result["categories"]["other"]["instruction_count"])
    self.assertEqual(0.0, result["categories"]["other"]["self_time_ms"])
    self.assertLen(result["by_category"], 2)
    self.assertEqual("copy_transpose", result["by_category"][0]["category"])
    self.assertEqual(0.0, result["unclassified_fraction"])

  def test_compute_op_categories_empty_sets_null_reasons(self):
    space = test_utils.new_space("h0")
    space.planes.add(name="/device:TPU:0")
    result = op_category.compute_op_categories([("h0.xplane.pb", space)])
    self.assertEqual(1, result["core_count"])
    self.assertIsNone(result["unclassified_fraction"])
    self.assertIsNone(result["custom_other_fraction"])
    self.assertEqual(
        {
            "custom_other_fraction": op_category.NO_BUSY_TIME_REASON,
            "unclassified_fraction": op_category.NO_BUSY_TIME_REASON,
        },
        result["meta"]["null_reasons"],
    )

  def test_compute_op_categories_memoizes_across_planes_and_traces(self):
    traces = []
    for host in ("h0", "h1"):
      space = test_utils.new_space(host)
      for core in (0, 1):
        dev = test_utils.PlaneBuilder(
            space.planes.add(name=f"/device:TPU:{core}")
        )
        ops = dev.line("XLA Ops")
        dev.event(
            ops,
            "%dot.1 = f32[] dot(%a, %b)",
            display_name="dot.1",
            offset_ps=0,
            duration_ps=1_000,
        )
      traces.append((f"{host}.xplane.pb", space))

    with mock.patch.object(
        op_category,
        "classify_event",
        autospec=True,
        wraps=op_category.classify_event,
    ) as spy:
      result = op_category.compute_op_categories(traces)

    self.assertEqual(1, spy.call_count)
    self.assertEqual(4, result["core_count"])
    self.assertEqual(4, result["categories"]["matmul_conv"]["event_count"])
    self.assertEqual(
        1, result["categories"]["matmul_conv"]["instruction_count"]
    )


if __name__ == "__main__":
  absltest.main()
