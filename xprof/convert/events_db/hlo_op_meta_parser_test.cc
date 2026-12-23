/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xprof/convert/events_db/hlo_op_meta_parser.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/performance_info_wrapper.h"

namespace xprof::events_db {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::tensorflow::profiler::HloCostAnalysisWrapper;
using ::tensorflow::profiler::PerformanceInfo;
using ::tensorflow::profiler::PerformanceInfoWrapper;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Ne;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;
using ::xprof::events_db::internal::HloOpMetaFieldIndices;

struct HloOpMetaRow {
  std::optional<std::string> module_name;
  std::optional<uint64_t> module_id;
  std::optional<uint64_t> op_fingerprint;
  std::optional<std::string> op_name;
  std::optional<std::string> dedup_op_name;
  std::optional<std::string> op_fulltext;
  std::optional<std::string> tf_op_name;
  std::optional<std::string> tf_op_type;
  std::optional<std::string> source_line;
  std::optional<std::string> op_category;
  std::optional<uint64_t> flops;
  std::optional<uint64_t> bytes_accessed;
  std::optional<uint64_t> hbm_bytes_read;
  std::optional<uint64_t> hbm_bytes_write;
  std::optional<uint64_t> cmem_bytes_read;
  std::optional<uint64_t> cmem_bytes_write;
  std::optional<uint64_t> vmem_bytes_read;
  std::optional<uint64_t> vmem_bytes_write;
  std::optional<uint32_t> precision_bits;
  std::optional<std::vector<std::string>> input_shapes;
  std::optional<std::vector<std::string>> output_shapes;
  std::optional<std::string> backend_config;
  std::optional<uint64_t> device_flops;
  std::optional<uint32_t> computational_primitive_bitwidth;
  std::optional<std::vector<uint32_t>> input_bitwidths;
};

template <typename T>
std::optional<T> CopyField(const Record& record, TypedFieldIndex<T> field) {
  if (const T* value = record.TryGet(field)) {
    return *value;
  }
  return std::nullopt;
}

class RowCollector {
 public:
  explicit RowCollector(const HloOpMetaFieldIndices& indices)
      : indices_(indices) {}

  absl::StatusOr<StepControl> Consume(Record& record) {
    HloOpMetaRow row;
    row.module_name = CopyField(record, indices_.module_name);
    row.module_id = CopyField(record, indices_.module_id);
    row.op_fingerprint = CopyField(record, indices_.op_fingerprint);
    row.op_name = CopyField(record, indices_.op_name);
    row.dedup_op_name = CopyField(record, indices_.dedup_op_name);
    row.op_fulltext = CopyField(record, indices_.op_fulltext);
    row.tf_op_name = CopyField(record, indices_.tf_op_name);
    row.tf_op_type = CopyField(record, indices_.tf_op_type);
    row.source_line = CopyField(record, indices_.source_line);
    row.op_category = CopyField(record, indices_.op_category);
    row.flops = CopyField(record, indices_.flops);
    row.bytes_accessed = CopyField(record, indices_.bytes_accessed);
    row.hbm_bytes_read = CopyField(record, indices_.hbm_bytes_read);
    row.hbm_bytes_write = CopyField(record, indices_.hbm_bytes_write);
    row.cmem_bytes_read = CopyField(record, indices_.cmem_bytes_read);
    row.cmem_bytes_write = CopyField(record, indices_.cmem_bytes_write);
    row.vmem_bytes_read = CopyField(record, indices_.vmem_bytes_read);
    row.vmem_bytes_write = CopyField(record, indices_.vmem_bytes_write);
    row.precision_bits = CopyField(record, indices_.precision_bits);
    row.input_shapes = CopyField(record, indices_.input_shapes);
    row.output_shapes = CopyField(record, indices_.output_shapes);
    row.backend_config = CopyField(record, indices_.backend_config);
    row.device_flops = CopyField(record, indices_.device_flops);
    row.computational_primitive_bitwidth =
        CopyField(record, indices_.computational_primitive_bitwidth);
    row.input_bitwidths = CopyField(record, indices_.input_bitwidths);

    absl::MutexLock lock(mu_);
    rows_.push_back(std::move(row));
    return StepControl::kContinue;
  }

  absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
    absl::MutexLock lock(mu_);
    ++finalize_calls_;
    last_finalize_result_ = result;
    return absl::OkStatus();
  }

  std::vector<HloOpMetaRow> rows() const {
    absl::MutexLock lock(mu_);
    return rows_;
  }

  absl::flat_hash_map<std::string, HloOpMetaRow> RowsByOpName() const {
    absl::MutexLock lock(mu_);
    absl::flat_hash_map<std::string, HloOpMetaRow> result;
    for (const HloOpMetaRow& row : rows_) {
      if (row.op_name.has_value()) {
        result.emplace(*row.op_name, row);
      }
    }
    return result;
  }

  int finalize_calls() const {
    absl::MutexLock lock(mu_);
    return finalize_calls_;
  }

  std::optional<absl::StatusOr<ParseStatus>> last_finalize_result() const {
    absl::MutexLock lock(mu_);
    return last_finalize_result_;
  }

 private:
  HloOpMetaFieldIndices indices_;
  mutable absl::Mutex mu_;
  std::vector<HloOpMetaRow> rows_;
  int finalize_calls_ = 0;
  std::optional<absl::StatusOr<ParseStatus>> last_finalize_result_;
};

class FailingHloCostAnalysis final : public xla::HloCostAnalysis {
 public:
  absl::Status Preprocess(const xla::HloInstruction* /*hlo*/) override {
    return absl::InternalError("synthetic cost analysis failure");
  }
};

class FakeHloCostAnalysisWrapper final : public HloCostAnalysisWrapper {
 public:
  explicit FakeHloCostAnalysisWrapper(
      std::unique_ptr<xla::HloCostAnalysis> cost_analysis =
          std::make_unique<xla::HloCostAnalysis>(),
      int64_t device_flops_adjustment = 0)
      : cost_analysis_(std::move(cost_analysis)),
        device_flops_adjustment_(device_flops_adjustment) {}

  xla::HloCostAnalysis* GetXlaCostAnalysis() const override {
    return cost_analysis_.get();
  }

 protected:
  MemorySpaceMap GetMemorySpaceMapping() const override {
    return {{PerformanceInfo::MemoryAccessed::HBM, 0},
            {PerformanceInfo::MemoryAccessed::CMEM, 1},
            {PerformanceInfo::MemoryAccessed::VMEM, 2}};
  }

  int64_t GetDeviceFlopsAdjustment(
      const xla::HloInstruction& /*hlo*/) const override {
    return device_flops_adjustment_;
  }

 private:
  std::unique_ptr<xla::HloCostAnalysis> cost_analysis_;
  int64_t device_flops_adjustment_;
};

xla::HloProto ParseHloTextToProto(absl::string_view hlo_text) {
  std::unique_ptr<xla::HloModule> module =
      xla::ParseAndReturnUnverifiedModule(hlo_text).value();
  xla::HloProto proto;
  *proto.mutable_hlo_module() = module->ToProto();
  return proto;
}

std::string SerializeHloText(absl::string_view hlo_text) {
  return ParseHloTextToProto(hlo_text).SerializeAsString();
}

void AddMetadataHloBytes(
    tensorflow::profiler::XPlane* plane, int64_t event_metadata_id,
    absl::string_view event_name, absl::string_view bytes,
    std::optional<uint64_t> program_id_override = std::nullopt) {
  tsl::profiler::XPlaneBuilder builder(plane);
  const tensorflow::profiler::XStatMetadata* hlo_proto_stat =
      builder.GetOrCreateStatMetadata(
          tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  tensorflow::profiler::XEventMetadata* event_meta =
      builder.GetOrCreateEventMetadata(event_metadata_id);
  event_meta->set_name(event_name);
  tensorflow::profiler::XStat* stat = event_meta->add_stats();
  stat->set_metadata_id(hlo_proto_stat->id());
  stat->set_bytes_value(bytes.data(), bytes.size());
  if (program_id_override.has_value()) {
    const tensorflow::profiler::XStatMetadata* program_id_stat =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kProgramId));
    tensorflow::profiler::XStat* id_stat = event_meta->add_stats();
    id_stat->set_metadata_id(program_id_stat->id());
    id_stat->set_uint64_value(*program_id_override);
  }
}

tensorflow::profiler::XPlane* AddMetadataPlane(
    tensorflow::profiler::XSpace& xspace) {
  tensorflow::profiler::XPlane* plane = xspace.add_planes();
  plane->set_name(tsl::profiler::kMetadataPlaneName);
  return plane;
}

constexpr absl::string_view kSimpleAddHlo = R"hlo(
HloModule add_mod
ENTRY main {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  ROOT add = f32[4]{0} add(p0, p1)
}
)hlo";

constexpr absl::string_view kSimpleSubHlo = R"hlo(
HloModule sub_mod
ENTRY main {
  x = f32[2]{0} parameter(0)
  ROOT neg = f32[2]{0} negate(x)
}
)hlo";

TEST(HloOpMetaParserTest, HloOpMetaColumnsHasTwentyFiveFields) {
  Schema schema;
  const std::vector<ColumnSpec> cols = HloOpMetaColumns(schema);
  EXPECT_EQ(schema.size(), 25);

  const HloOpMetaFieldIndices indices(schema);
  EXPECT_TRUE(indices.AllValid());
  EXPECT_THAT(
      cols,
      ElementsAre(
          ColumnSpec(indices.module_name.untyped(), "module_name",
                     FieldType::kString),
          ColumnSpec(indices.module_id.untyped(), "module_id",
                     FieldType::kUint64),
          ColumnSpec(indices.op_fingerprint.untyped(), "op_fingerprint",
                     FieldType::kUint64),
          ColumnSpec(indices.op_name.untyped(), "op_name", FieldType::kString),
          ColumnSpec(indices.dedup_op_name.untyped(), "dedup_op_name",
                     FieldType::kString),
          ColumnSpec(indices.op_fulltext.untyped(), "op_fulltext",
                     FieldType::kString),
          ColumnSpec(indices.tf_op_name.untyped(), "tf_op_name",
                     FieldType::kString),
          ColumnSpec(indices.tf_op_type.untyped(), "tf_op_type",
                     FieldType::kString),
          ColumnSpec(indices.source_line.untyped(), "source_line",
                     FieldType::kString),
          ColumnSpec(indices.op_category.untyped(), "op_category",
                     FieldType::kString),
          ColumnSpec(indices.flops.untyped(), "flops", FieldType::kUint64),
          ColumnSpec(indices.bytes_accessed.untyped(), "bytes_accessed",
                     FieldType::kUint64),
          ColumnSpec(indices.hbm_bytes_read.untyped(), "hbm_bytes_read",
                     FieldType::kUint64),
          ColumnSpec(indices.hbm_bytes_write.untyped(), "hbm_bytes_write",
                     FieldType::kUint64),
          ColumnSpec(indices.cmem_bytes_read.untyped(), "cmem_bytes_read",
                     FieldType::kUint64),
          ColumnSpec(indices.cmem_bytes_write.untyped(), "cmem_bytes_write",
                     FieldType::kUint64),
          ColumnSpec(indices.vmem_bytes_read.untyped(), "vmem_bytes_read",
                     FieldType::kUint64),
          ColumnSpec(indices.vmem_bytes_write.untyped(), "vmem_bytes_write",
                     FieldType::kUint64),
          ColumnSpec(indices.precision_bits.untyped(), "precision_bits",
                     FieldType::kUint32),
          ColumnSpec(indices.input_shapes.untyped(), "input_shapes",
                     FieldType::kStringSequence),
          ColumnSpec(indices.output_shapes.untyped(), "output_shapes",
                     FieldType::kStringSequence),
          ColumnSpec(indices.backend_config.untyped(), "backend_config",
                     FieldType::kString),
          ColumnSpec(indices.device_flops.untyped(), "device_flops",
                     FieldType::kUint64),
          ColumnSpec(indices.computational_primitive_bitwidth.untyped(),
                     "computational_primitive_bitwidth", FieldType::kUint32),
          ColumnSpec(indices.input_bitwidths.untyped(), "input_bitwidths",
                     FieldType::kUint32Sequence)));
}

TEST(HloOpMetaParserTest, PopulatesAllColumnsWithAndWithoutPerformanceInfo) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule conv_mod
ENTRY main {
  lhs = bf16[1,2,4]{2,1,0} parameter(0)
  rhs = s4[1,4,4]{2,1,0} parameter(1)
  ROOT conv = f32[1,2,4]{2,1,0} convolution(lhs, rhs), window={size=1}, dim_labels=b0f_0io->b0f,
    metadata={op_type="Conv2D" op_name="model/conv1" source_file="dir/model.py" source_line=42 deduplicated_name="conv_dedup"},
    backend_config="{\"flag\":true}"
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       xla::ParseAndReturnUnverifiedModule(kHlo));
  const xla::HloInstruction* conv =
      module->entry_computation()->root_instruction();
  const xla::HloInstruction* lhs = conv->operand(0);

  auto perf_proto = std::make_unique<PerformanceInfo>();
  perf_proto->set_flops(1000);
  perf_proto->set_bytes_accessed(2048);
  auto add_mem = [&](PerformanceInfo::MemoryAccessed::MemorySpace space,
                     bool is_read, int64_t bytes) {
    PerformanceInfo::MemoryAccessed* entry =
        perf_proto->add_memory_accessed_breakdown();
    entry->set_memory_space(space);
    entry->set_is_read(is_read);
    entry->set_bytes_accessed(bytes);
  };
  add_mem(PerformanceInfo::MemoryAccessed::HBM, /*is_read=*/true, 100);
  add_mem(PerformanceInfo::MemoryAccessed::HBM, /*is_read=*/true, 150);
  add_mem(PerformanceInfo::MemoryAccessed::HBM, /*is_read=*/false, 200);
  add_mem(PerformanceInfo::MemoryAccessed::CMEM, /*is_read=*/true, 300);
  add_mem(PerformanceInfo::MemoryAccessed::CMEM, /*is_read=*/false, 400);
  add_mem(PerformanceInfo::MemoryAccessed::VMEM, /*is_read=*/true, 500);
  add_mem(PerformanceInfo::MemoryAccessed::VMEM, /*is_read=*/false, 600);
  add_mem(PerformanceInfo::MemoryAccessed::UNKNOWN, /*is_read=*/true, 999);
  std::unique_ptr<PerformanceInfoWrapper> manual_perf =
      PerformanceInfoWrapper::Create(std::move(perf_proto));

  FakeHloCostAnalysisWrapper cost_wrapper;
  ASSERT_OK(
      module->entry_computation()->Accept(cost_wrapper.GetXlaCostAnalysis()));
  std::unique_ptr<PerformanceInfoWrapper> conv_perf =
      PerformanceInfoWrapper::Create(&cost_wrapper, conv);

  const HloOpMetaModule input_module{
      /*program_id=*/77,
      /*name=*/"conv_mod",
      {
          HloOpMetaInstruction{conv, "custom_conv", manual_perf.get()},
          HloOpMetaInstruction{lhs, "data", nullptr},
          HloOpMetaInstruction{conv, "analyzed_conv", conv_perf.get()},
      },
  };

  Schema schema;
  const HloOpMetaFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParseHloOpMetaModules({input_module}, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  EXPECT_EQ(collector.finalize_calls(), 1);
  const std::vector<HloOpMetaRow> rows = collector.rows();
  ASSERT_EQ(rows.size(), 3);

  const HloOpMetaRow& conv_row = rows[0];
  EXPECT_THAT(conv_row.module_name, Optional(Eq("conv_mod(77)")));
  EXPECT_THAT(conv_row.module_id, Optional(Eq(uint64_t{77})));
  EXPECT_THAT(conv_row.op_fingerprint,
              Optional(Eq(tsl::Fingerprint64(
                  conv->ToString(xla::HloPrintOptions::Fingerprint())))));
  EXPECT_THAT(conv_row.op_name, Optional(Eq("conv")));
  EXPECT_THAT(conv_row.dedup_op_name, Optional(Eq("conv_dedup")));
  EXPECT_THAT(conv_row.op_fulltext,
              Optional(Eq(conv->ToString(xla::HloPrintOptions::Canonical()))));
  EXPECT_THAT(conv_row.tf_op_name, Optional(Eq("model/conv1")));
  EXPECT_THAT(conv_row.tf_op_type, Optional(Eq("Conv2D")));
  EXPECT_THAT(conv_row.source_line, Optional(Eq("dir/model.py:42")));
  EXPECT_THAT(conv_row.op_category, Optional(Eq("custom_conv")));
  EXPECT_THAT(conv_row.flops, Optional(Eq(uint64_t{1000})));
  EXPECT_THAT(conv_row.bytes_accessed, Optional(Eq(uint64_t{2048})));
  EXPECT_THAT(conv_row.hbm_bytes_read, Optional(Eq(uint64_t{150})));
  EXPECT_THAT(conv_row.hbm_bytes_write, Optional(Eq(uint64_t{200})));
  EXPECT_THAT(conv_row.cmem_bytes_read, Optional(Eq(uint64_t{300})));
  EXPECT_THAT(conv_row.cmem_bytes_write, Optional(Eq(uint64_t{400})));
  EXPECT_THAT(conv_row.vmem_bytes_read, Optional(Eq(uint64_t{500})));
  EXPECT_THAT(conv_row.vmem_bytes_write, Optional(Eq(uint64_t{600})));
  EXPECT_THAT(conv_row.precision_bits, Optional(Eq(uint32_t{32})));
  EXPECT_THAT(conv_row.input_shapes,
              Optional(ElementsAre("bf16[1,2,4]", "s4[1,4,4]")));
  EXPECT_THAT(conv_row.output_shapes, Optional(ElementsAre("f32[1,2,4]")));
  EXPECT_THAT(conv_row.backend_config, Optional(Eq("{\"flag\":true}")));
  EXPECT_THAT(conv_row.device_flops, Optional(Eq(uint64_t{1000})));
  EXPECT_THAT(conv_row.computational_primitive_bitwidth,
              Optional(Eq(uint32_t{0})));
  EXPECT_EQ(conv_row.input_bitwidths, std::nullopt);

  const HloOpMetaRow& lhs_row = rows[1];
  EXPECT_THAT(lhs_row.op_name, Optional(Eq("lhs")));
  EXPECT_THAT(lhs_row.precision_bits, Optional(Eq(uint32_t{16})));
  EXPECT_EQ(lhs_row.input_shapes, std::nullopt);
  EXPECT_THAT(lhs_row.output_shapes, Optional(ElementsAre("bf16[1,2,4]")));
  EXPECT_EQ(lhs_row.flops, std::nullopt);
  EXPECT_EQ(lhs_row.bytes_accessed, std::nullopt);
  EXPECT_EQ(lhs_row.hbm_bytes_read, std::nullopt);
  EXPECT_EQ(lhs_row.hbm_bytes_write, std::nullopt);
  EXPECT_EQ(lhs_row.cmem_bytes_read, std::nullopt);
  EXPECT_EQ(lhs_row.cmem_bytes_write, std::nullopt);
  EXPECT_EQ(lhs_row.vmem_bytes_read, std::nullopt);
  EXPECT_EQ(lhs_row.vmem_bytes_write, std::nullopt);
  EXPECT_EQ(lhs_row.device_flops, std::nullopt);
  EXPECT_EQ(lhs_row.computational_primitive_bitwidth, std::nullopt);
  EXPECT_EQ(lhs_row.input_bitwidths, std::nullopt);

  const HloOpMetaRow& conv_analyzed_row = rows[2];
  EXPECT_THAT(conv_analyzed_row.computational_primitive_bitwidth,
              Optional(Eq(uint32_t{16})));
  EXPECT_THAT(conv_analyzed_row.input_bitwidths, Optional(ElementsAre(16, 4)));
}

TEST(HloOpMetaParserTest, NegativeOneCostsMapToZero) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       xla::ParseAndReturnUnverifiedModule(kSimpleAddHlo));
  const xla::HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);

  auto perf_proto = std::make_unique<PerformanceInfo>();
  perf_proto->set_flops(-1);
  perf_proto->set_bytes_accessed(-1);
  std::unique_ptr<PerformanceInfoWrapper> from_proto =
      PerformanceInfoWrapper::Create(std::move(perf_proto));

  // `xla::HloCostAnalysis::GetPropertyForHlo` returns 0 for unvisited
  // instructions; subtracting an adjustment of 1 produces -1 in
  // `GetDeviceFlops`, which `ValidHloCost` maps to 0.
  FakeHloCostAnalysisWrapper adjusted_wrapper(
      std::make_unique<xla::HloCostAnalysis>(),
      /*device_flops_adjustment=*/1);
  ASSERT_EQ(adjusted_wrapper.GetXlaCostAnalysis()->flop_count(*p0), 0);
  std::unique_ptr<PerformanceInfoWrapper> from_analysis =
      PerformanceInfoWrapper::Create(&adjusted_wrapper, p0);

  const HloOpMetaModule m1{
      1, "m1", {HloOpMetaInstruction{p0, "c", from_proto.get()}}};
  const HloOpMetaModule m2{
      2, "m2", {HloOpMetaInstruction{p0, "c", from_analysis.get()}}};

  Schema schema;
  const HloOpMetaFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(
      ParseHloOpMetaModules({m1, m2}, schema, collector, /*options=*/{},
                            tensorflow::profiler::InlineExecutorFactory),
      IsOkAndHolds(Eq(ParseStatus::kComplete)));
  const std::vector<HloOpMetaRow> rows = collector.rows();
  ASSERT_EQ(rows.size(), 2);
  EXPECT_THAT(rows[0].flops, Optional(Eq(uint64_t{0})));
  EXPECT_THAT(rows[0].bytes_accessed, Optional(Eq(uint64_t{0})));
  // The proto-backed wrapper stores raw `flops()` as device flops without
  // applying `ValidHloCost`, so -1 casts to `UINT64_MAX`.
  EXPECT_THAT(rows[0].device_flops,
              Optional(Eq(std::numeric_limits<uint64_t>::max())));
  EXPECT_THAT(rows[1].flops, Optional(Eq(uint64_t{0})));
  EXPECT_THAT(rows[1].bytes_accessed, Optional(Eq(uint64_t{0})));
  EXPECT_THAT(rows[1].device_flops, Optional(Eq(uint64_t{0})));
}

TEST(HloOpMetaParserTest, PrecisionBitsForSubByteAndNonArrayTypes) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule types_mod
ENTRY main {
  p_s4 = s4[4]{0} parameter(0)
  p_u4 = u4[4]{0} parameter(1)
  p_pred = pred[4]{0} parameter(2)
  p_f64 = f64[2]{0} parameter(3)
  tok = token[] after-all()
  ROOT tup = (s4[4]{0}, token[]) tuple(p_s4, tok)
}
)hlo";
  tensorflow::profiler::XSpace xspace;
  AddMetadataHloBytes(AddMetadataPlane(xspace), 1, "types",
                      SerializeHloText(kHlo));

  Schema schema;
  const HloOpMetaFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
      collector.RowsByOpName();
  EXPECT_THAT(by_name.at("p_s4").precision_bits, Optional(Eq(uint32_t{8})));
  EXPECT_THAT(by_name.at("p_u4").precision_bits, Optional(Eq(uint32_t{8})));
  EXPECT_THAT(by_name.at("p_pred").precision_bits, Optional(Eq(uint32_t{8})));
  EXPECT_THAT(by_name.at("p_f64").precision_bits, Optional(Eq(uint32_t{64})));
  EXPECT_THAT(by_name.at("tok").precision_bits, Optional(Eq(uint32_t{0})));
  EXPECT_THAT(by_name.at("tup").precision_bits, Optional(Eq(uint32_t{0})));
  EXPECT_THAT(by_name.at("tup").output_shapes,
              Optional(ElementsAre("(s4[4], token[])")));
}

TEST(HloOpMetaParserTest, TruncatesOpFulltextAtMaxSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       xla::ParseAndReturnUnverifiedModule(kSimpleAddHlo));
  const xla::HloInstruction* add =
      module->entry_computation()->root_instruction();
  const std::string canonical =
      add->ToString(xla::HloPrintOptions::Canonical());
  ASSERT_GT(canonical.size(), 10u);

  const HloOpMetaModule input{
      1, "m", {HloOpMetaInstruction{add, "c", nullptr}}};

  // Exact boundary: not truncated.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    HloOpMetaParseOptions options;
    options.max_fulltext_size = canonical.size();
    EXPECT_THAT(ParseHloOpMetaModules({input}, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    ASSERT_EQ(collector.rows().size(), 1);
    EXPECT_THAT(collector.rows()[0].op_fulltext, Optional(Eq(canonical)));
  }

  // One byte over limit: truncated with " [...]".
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    HloOpMetaParseOptions options;
    options.max_fulltext_size = canonical.size() - 1;
    EXPECT_THAT(ParseHloOpMetaModules({input}, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    ASSERT_EQ(collector.rows().size(), 1);
    EXPECT_THAT(collector.rows()[0].op_fulltext,
                Optional(Eq(absl::StrCat(
                    canonical.substr(0, canonical.size() - 1), " [...]"))));
  }
}

TEST(HloOpMetaParserTest, SourceLineUsesTopStackFrameWhenSourceFileEmpty) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> base_module,
                       xla::ParseAndReturnUnverifiedModule(kSimpleSubHlo));
  xla::HloModuleProto module_proto = base_module->ToProto();
  xla::StackFrameIndexProto* index = module_proto.mutable_stack_frame_index();
  index->add_file_names("outer.py");
  index->add_file_names("pkg/inner.py");
  index->add_function_names("outer_fn");
  index->add_function_names("inner_fn");

  xla::StackFrameIndexProto::FileLocation* loc1 = index->add_file_locations();
  loc1->set_file_name_id(1);
  loc1->set_function_name_id(1);
  loc1->set_line(10);
  loc1->set_column(1);

  xla::StackFrameIndexProto::FileLocation* loc2 = index->add_file_locations();
  loc2->set_file_name_id(2);
  loc2->set_function_name_id(2);
  loc2->set_line(25);
  loc2->set_column(4);

  xla::StackFrameIndexProto::StackFrame* frame1 = index->add_stack_frames();
  frame1->set_file_location_id(1);
  frame1->set_parent_frame_id(0);

  xla::StackFrameIndexProto::StackFrame* frame2 = index->add_stack_frames();
  frame2->set_file_location_id(2);
  frame2->set_parent_frame_id(1);

  for (xla::HloComputationProto& comp : *module_proto.mutable_computations()) {
    for (xla::HloInstructionProto& instr : *comp.mutable_instructions()) {
      if (instr.id() == comp.root_id()) {
        instr.mutable_metadata()->set_stack_frame_id(2);
      }
    }
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::HloModule> module,
      xla::HloModule::CreateFromProto(module_proto, base_module->config()));
  const xla::HloInstruction* root =
      module->entry_computation()->root_instruction();
  const HloOpMetaModule input{
      3, "sub_mod", {HloOpMetaInstruction{root, "elem", nullptr}}};

  Schema schema;
  const HloOpMetaFieldIndices indices(schema);
  RowCollector collector(indices);
  EXPECT_THAT(ParseHloOpMetaModules({input}, schema, collector),
              IsOkAndHolds(Eq(ParseStatus::kComplete)));
  ASSERT_EQ(collector.rows().size(), 1);
  EXPECT_THAT(collector.rows()[0].source_line, Optional(Eq("pkg/inner.py:25")));
}

TEST(HloOpMetaParserTest, HasHloOpMetasFiltersByPlaneStatAndSeenIds) {
  // Empty XSpace.
  tensorflow::profiler::XSpace empty;
  EXPECT_FALSE(HasHloOpMetas(empty));

  // Non-metadata plane containing kHloProto is ignored.
  tensorflow::profiler::XSpace non_meta;
  tensorflow::profiler::XPlane* gpu = non_meta.add_planes();
  gpu->set_name("/device:GPU:0");
  AddMetadataHloBytes(gpu, 1, "m", "bytes");
  EXPECT_FALSE(HasHloOpMetas(non_meta));

  // Metadata plane without kHloProto stat.
  tensorflow::profiler::XSpace no_stat;
  {
    tsl::profiler::XPlaneBuilder builder(AddMetadataPlane(no_stat));
    builder.GetOrCreateEventMetadata("m");
  }
  EXPECT_FALSE(HasHloOpMetas(no_stat));

  // Metadata plane with non-bytes kHloProto stat.
  tensorflow::profiler::XSpace wrong_type;
  {
    tsl::profiler::XPlaneBuilder builder(AddMetadataPlane(wrong_type));
    const tensorflow::profiler::XStatMetadata* stat_meta =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
    tensorflow::profiler::XEventMetadata* event_meta =
        builder.GetOrCreateEventMetadata(int64_t{1});
    event_meta->set_name("m");
    tensorflow::profiler::XStat* stat = event_meta->add_stats();
    stat->set_metadata_id(stat_meta->id());
    stat->set_str_value("not_bytes");
  }
  EXPECT_FALSE(HasHloOpMetas(wrong_type));

  // Program ID override and partial/full seen filtering.
  tensorflow::profiler::XSpace xspace;
  tensorflow::profiler::XPlane* meta = AddMetadataPlane(xspace);
  AddMetadataHloBytes(meta, /*event_metadata_id=*/1, "m1", "raw1",
                      /*program_id_override=*/99);
  AddMetadataHloBytes(meta, /*event_metadata_id=*/2, "m2", "raw2");

  EXPECT_TRUE(HasHloOpMetas(xspace));
  const absl::flat_hash_set<uint64_t> seen_event_id_only = {1, 2};
  EXPECT_TRUE(HasHloOpMetas(xspace, &seen_event_id_only));
  const absl::flat_hash_set<uint64_t> seen_partial = {99};
  EXPECT_TRUE(HasHloOpMetas(xspace, &seen_partial));
  const absl::flat_hash_set<uint64_t> seen_all = {99, 2};
  EXPECT_FALSE(HasHloOpMetas(xspace, &seen_all));
}

TEST(HloOpMetaParserTest, ParseHloOpMetasXSpaceAndFilePath) {
  constexpr uint64_t kLargeProgramId =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 42ULL;
  tensorflow::profiler::XSpace xspace;
  AddMetadataHloBytes(AddMetadataPlane(xspace), /*event_metadata_id=*/5, "add",
                      SerializeHloText(kSimpleAddHlo), kLargeProgramId);
  // Non-metadata plane is ignored.
  tensorflow::profiler::XPlane* other = xspace.add_planes();
  other->set_name("/other");
  AddMetadataHloBytes(other, 6, "sub", SerializeHloText(kSimpleSubHlo));

  // `kProgramId` stored as int64_t also overrides `event_metadata_id`.
  {
    tensorflow::profiler::XSpace int64_space;
    tensorflow::profiler::XPlane* meta = AddMetadataPlane(int64_space);
    tsl::profiler::XPlaneBuilder builder(meta);
    const tensorflow::profiler::XStatMetadata* hlo_stat =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
    const tensorflow::profiler::XStatMetadata* id_stat_meta =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kProgramId));
    tensorflow::profiler::XEventMetadata* event_meta =
        builder.GetOrCreateEventMetadata(int64_t{3});
    event_meta->set_name("sub_int64");
    const std::string sub_bytes = SerializeHloText(kSimpleSubHlo);
    tensorflow::profiler::XStat* payload = event_meta->add_stats();
    payload->set_metadata_id(hlo_stat->id());
    payload->set_bytes_value(sub_bytes.data(), sub_bytes.size());
    tensorflow::profiler::XStat* id_stat = event_meta->add_stats();
    id_stat->set_metadata_id(id_stat_meta->id());
    id_stat->set_int64_value(777);

    const absl::flat_hash_set<uint64_t> seen_event_id = {3};
    EXPECT_TRUE(HasHloOpMetas(int64_space, &seen_event_id));
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    EXPECT_THAT(ParseHloOpMetas(int64_space, schema, collector),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
        collector.RowsByOpName();
    ASSERT_EQ(by_name.size(), 2);
    EXPECT_THAT(by_name.at("neg").module_id, Optional(Eq(uint64_t{777})));
    EXPECT_THAT(by_name.at("neg").module_name, Optional(Eq("sub_mod(777)")));
  }

  // Non-integer `kProgramId` stat is ignored so `event_metadata_id` is kept
  // rather than collapsing to 0.
  {
    tensorflow::profiler::XSpace str_space;
    tensorflow::profiler::XPlane* meta = AddMetadataPlane(str_space);
    tsl::profiler::XPlaneBuilder builder(meta);
    const tensorflow::profiler::XStatMetadata* hlo_stat =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kHloProto));
    const tensorflow::profiler::XStatMetadata* id_stat_meta =
        builder.GetOrCreateStatMetadata(
            tsl::profiler::GetStatTypeStr(tsl::profiler::StatType::kProgramId));
    tensorflow::profiler::XEventMetadata* event_meta =
        builder.GetOrCreateEventMetadata(int64_t{42});
    event_meta->set_name("sub_str");
    const std::string sub_bytes = SerializeHloText(kSimpleSubHlo);
    tensorflow::profiler::XStat* payload = event_meta->add_stats();
    payload->set_metadata_id(hlo_stat->id());
    payload->set_bytes_value(sub_bytes.data(), sub_bytes.size());
    tensorflow::profiler::XStat* id_stat = event_meta->add_stats();
    id_stat->set_metadata_id(id_stat_meta->id());
    id_stat->set_str_value("999");

    absl::flat_hash_set<uint64_t> seen_zero = {0};
    EXPECT_TRUE(HasHloOpMetas(str_space, &seen_zero));
    absl::flat_hash_set<uint64_t> seen_event_id = {42};
    EXPECT_FALSE(HasHloOpMetas(str_space, &seen_event_id));

    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    HloOpMetaParseOptions seen_zero_options;
    seen_zero_options.seen_program_ids = &seen_zero;
    EXPECT_THAT(
        ParseHloOpMetas(str_space, schema, collector, seen_zero_options),
        IsOkAndHolds(Eq(ParseStatus::kComplete)));
    const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
        collector.RowsByOpName();
    ASSERT_EQ(by_name.size(), 2);
    EXPECT_THAT(by_name.at("neg").module_id, Optional(Eq(uint64_t{42})));
    EXPECT_THAT(by_name.at("neg").module_name, Optional(Eq("sub_mod(42)")));
    EXPECT_TRUE(seen_zero.contains(42));

    RowCollector skipped_collector(indices);
    HloOpMetaParseOptions seen_event_options;
    seen_event_options.seen_program_ids = &seen_event_id;
    EXPECT_THAT(ParseHloOpMetas(str_space, schema, skipped_collector,
                                seen_event_options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_TRUE(skipped_collector.rows().empty());
  }

  const std::string file_path =
      tsl::io::JoinPath(testing::TempDir(), "hlo_op_meta_test.xplane.pb");
  ASSERT_OK(xprof::WriteBinaryProto(file_path, xspace));

  // Default file_path overload.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    EXPECT_THAT(ParseHloOpMetas(file_path, schema, collector),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(collector.finalize_calls(), 1);
    const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
        collector.RowsByOpName();
    ASSERT_EQ(by_name.size(), 3);
    EXPECT_THAT(by_name.at("add").module_id, Optional(Eq(kLargeProgramId)));
    EXPECT_THAT(by_name.at("add").module_name,
                Optional(Eq(absl::StrCat("add_mod(", kLargeProgramId, ")"))));
  }

  // Custom executor_factory file_path overload.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    int factory_calls = 0;
    auto counting_factory =
        [&]() -> std::unique_ptr<tensorflow::profiler::Executor> {
      ++factory_calls;
      return tensorflow::profiler::InlineExecutorFactory();
    };
    EXPECT_THAT(ParseHloOpMetas(file_path, schema, collector, /*options=*/{},
                                counting_factory),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(factory_calls, 1);
    EXPECT_EQ(collector.rows().size(), 3);
  }

  // Missing file returns NotFound without invoking Finalize or factories.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    int cost_factory_calls = 0;
    int exec_factory_calls = 0;
    HloOpMetaParseOptions options;
    options.cost_analysis_factory = [&]() {
      ++cost_factory_calls;
      return std::make_unique<FakeHloCostAnalysisWrapper>();
    };
    auto exec_factory =
        [&]() -> std::unique_ptr<tensorflow::profiler::Executor> {
      ++exec_factory_calls;
      return tensorflow::profiler::InlineExecutorFactory();
    };
    EXPECT_THAT(ParseHloOpMetas("/nonexistent/path/missing.xplane.pb", schema,
                                collector, options),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_THAT(ParseHloOpMetas("/nonexistent/path/missing.xplane.pb", schema,
                                collector, options, exec_factory),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_EQ(collector.finalize_calls(), 0);
    EXPECT_EQ(cost_factory_calls, 0);
    EXPECT_EQ(exec_factory_calls, 0);
  }
}

TEST(HloOpMetaParserTest, SliceFallbackAndConvertFailureBehavior) {
  const std::string valid_bytes = SerializeHloText(kSimpleSubHlo);

  // Corrupt first slice falls back to second valid slice for same program_id.
  {
    tensorflow::profiler::XSpace xspace;
    AddMetadataHloBytes(AddMetadataPlane(xspace), 10, "bad", "\xff\xff\xff");
    AddMetadataHloBytes(AddMetadataPlane(xspace), 10, "good", valid_bytes);

    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(collector.rows().size(), 2);
    EXPECT_THAT(seen, UnorderedElementsAre(10));
  }

  // All slices corrupt: zero rows and program_id is not marked seen.
  {
    tensorflow::profiler::XSpace xspace;
    AddMetadataHloBytes(AddMetadataPlane(xspace), 11, "bad1", "\xff\xff\xff");

    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(collector.rows(), IsEmpty());
    EXPECT_THAT(seen, IsEmpty());
  }

  // Valid HloProto failing ConvertHloProtoToModule (empty proto without
  // hlo_module) stops trying later slices in the same XSpace, yet leaves
  // program_id unseen so a later call with a valid copy still succeeds.
  {
    tensorflow::profiler::XSpace first_space;
    AddMetadataHloBytes(AddMetadataPlane(first_space), 12, "empty_proto", "");
    AddMetadataHloBytes(AddMetadataPlane(first_space), 12, "good_later",
                        valid_bytes);

    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(first_space, schema,
                                RecordConsumerRef(collector).WithoutFinalize(),
                                options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(collector.rows(), IsEmpty());
    EXPECT_THAT(seen, IsEmpty());

    tensorflow::profiler::XSpace second_space;
    AddMetadataHloBytes(AddMetadataPlane(second_space), 12, "good",
                        valid_bytes);
    EXPECT_THAT(ParseHloOpMetas(second_space, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(collector.rows().size(), 2);
    EXPECT_THAT(seen, UnorderedElementsAre(12));
  }
}

TEST(HloOpMetaParserTest, MultiComputationAndDuplicateInstructionNameProto) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule multi_comp_mod

helper {
  h_p = f32[2]{0} parameter(0)
  ROOT shared_a = f32[2]{0} negate(h_p), backend_config="first"
}

ENTRY main {
  m_p = f32[2]{0} parameter(0)
  ROOT shared_b = f32[2]{0} call(m_p), to_apply=helper, backend_config="second"
}
)hlo";
  const xla::HloProto valid_proto = ParseHloTextToProto(kHlo);
  ASSERT_EQ(valid_proto.hlo_module().computations_size(), 2);

  // Instructions across all computations (not only entry) are emitted.
  {
    tensorflow::profiler::XSpace xspace;
    AddMetadataHloBytes(AddMetadataPlane(xspace), 20, "multi",
                        valid_proto.SerializeAsString());
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
        collector.RowsByOpName();
    ASSERT_EQ(by_name.size(), 4);
    EXPECT_THAT(by_name.at("shared_a").backend_config, Optional(Eq("first")));
    EXPECT_THAT(by_name.at("shared_b").backend_config, Optional(Eq("second")));
  }

  // `xla::HloModule::CreateFromProto` enforces globally unique instruction
  // names within a module, so a proto with duplicate instruction names fails
  // conversion, emits no rows, and leaves `program_id` unseen.
  {
    xla::HloProto dup_proto = valid_proto;
    for (xla::HloComputationProto& comp :
         *dup_proto.mutable_hlo_module()->mutable_computations()) {
      for (xla::HloInstructionProto& instr : *comp.mutable_instructions()) {
        if (instr.name() == "shared_a" || instr.name() == "shared_b") {
          instr.set_name("dup_op");
        }
      }
    }
    tensorflow::profiler::XSpace xspace;
    AddMetadataHloBytes(AddMetadataPlane(xspace), 21, "dup",
                        dup_proto.SerializeAsString());

    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(collector.rows(), IsEmpty());
    EXPECT_THAT(seen, IsEmpty());
  }
}

TEST(HloOpMetaParserTest, CostAnalysisFactoryCallerThreadSeenAndFailure) {
  constexpr absl::string_view kConcatHlo = R"hlo(
HloModule concat_mod
ENTRY main {
  x = bf16[4]{0} parameter(0)
  y = bf16[4]{0:S(1)} parameter(1)
  ROOT concat = bf16[8]{0:S(2)} concatenate(x, y), dimensions={0}
}
)hlo";
  tensorflow::profiler::XSpace xspace;
  AddMetadataHloBytes(AddMetadataPlane(xspace), 100, "m100",
                      SerializeHloText(kConcatHlo));
  AddMetadataHloBytes(AddMetadataPlane(xspace), 101, "m101",
                      SerializeHloText(kSimpleAddHlo));
  AddMetadataHloBytes(AddMetadataPlane(xspace), 102, "m102",
                      SerializeHloText(kSimpleSubHlo));

  // Runs factory strictly on caller thread, skips seen ID 102, populates costs.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen = {102};
    const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();
    std::vector<int64_t> factory_threads;

    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    options.cost_analysis_factory = [&]() {
      factory_threads.push_back(tsl::Env::Default()->GetCurrentThreadId());
      return std::make_unique<FakeHloCostAnalysisWrapper>();
    };

    auto pool_factory = []() {
      return tensorflow::profiler::CreateXprofThreadPoolExecutor(
          "hlo_op_meta_test_pool", 2);
    };
    EXPECT_THAT(
        ParseHloOpMetas(xspace, schema, collector, options, pool_factory),
        IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(factory_threads, ElementsAre(caller_thread, caller_thread));
    EXPECT_THAT(seen, UnorderedElementsAre(100, 101, 102));

    const absl::flat_hash_map<std::string, HloOpMetaRow> by_name =
        collector.RowsByOpName();
    EXPECT_FALSE(by_name.contains("neg"));
    EXPECT_THAT(by_name.at("add").flops, Optional(Eq(uint64_t{4})));
    EXPECT_THAT(by_name.at("add").device_flops, Optional(Eq(uint64_t{4})));
    EXPECT_THAT(by_name.at("add").computational_primitive_bitwidth,
                Optional(Eq(uint32_t{0})));
    EXPECT_THAT(by_name.at("add").input_bitwidths,
                Optional(ElementsAre(32, 32)));
    EXPECT_THAT(by_name.at("concat").hbm_bytes_read, Optional(Eq(uint64_t{8})));
    EXPECT_THAT(by_name.at("concat").cmem_bytes_read,
                Optional(Eq(uint64_t{8})));
    EXPECT_THAT(by_name.at("concat").vmem_bytes_write,
                Optional(Eq(uint64_t{16})));
  }

  // InitializeHloCostAnalysis failure, nullptr wrapper, and nullptr underlying
  // XLA cost analysis all fall back to unset cost columns and still mark seen.
  struct FallbackResult {
    absl::StatusOr<ParseStatus> status;
    std::vector<HloOpMetaRow> rows;
    absl::flat_hash_set<uint64_t> seen;
  };
  auto run_fallback_case = [](HloCostAnalysisFactory factory) {
    tensorflow::profiler::XSpace single;
    AddMetadataHloBytes(AddMetadataPlane(single), 200, "m200",
                        SerializeHloText(kSimpleAddHlo));
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    options.cost_analysis_factory = std::move(factory);
    absl::StatusOr<ParseStatus> status =
        ParseHloOpMetas(single, schema, collector, options);
    return FallbackResult{std::move(status), collector.rows(), std::move(seen)};
  };

  {
    const FallbackResult result = run_fallback_case([]() {
      return std::make_unique<FakeHloCostAnalysisWrapper>(
          std::make_unique<FailingHloCostAnalysis>());
    });
    EXPECT_THAT(result.status, IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(result.seen, UnorderedElementsAre(200));
    ASSERT_EQ(result.rows.size(), 3);
    EXPECT_EQ(result.rows[0].flops, std::nullopt);
    EXPECT_EQ(result.rows[0].computational_primitive_bitwidth, std::nullopt);
    EXPECT_EQ(result.rows[0].input_bitwidths, std::nullopt);
  }
  {
    const FallbackResult result = run_fallback_case(
        []() -> std::unique_ptr<HloCostAnalysisWrapper> { return nullptr; });
    EXPECT_THAT(result.status, IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(result.seen, UnorderedElementsAre(200));
    ASSERT_EQ(result.rows.size(), 3);
    EXPECT_EQ(result.rows[0].flops, std::nullopt);
  }
  {
    const FallbackResult result = run_fallback_case(
        []() { return std::make_unique<FakeHloCostAnalysisWrapper>(nullptr); });
    EXPECT_THAT(result.status, IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_THAT(result.seen, UnorderedElementsAre(200));
    ASSERT_EQ(result.rows.size(), 3);
    EXPECT_EQ(result.rows[0].flops, std::nullopt);
  }
}

TEST(HloOpMetaParserTest, CrossCallDedupEarlyStopErrorsAndParallelExecution) {
  tensorflow::profiler::XSpace xspace;
  AddMetadataHloBytes(AddMetadataPlane(xspace), 1, "m1",
                      SerializeHloText(kSimpleSubHlo));
  AddMetadataHloBytes(AddMetadataPlane(xspace), 2, "m2",
                      SerializeHloText(kSimpleAddHlo));

  // Cross-call dedup.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema,
                                RecordConsumerRef(collector).WithoutFinalize(),
                                options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(collector.rows().size(), 5);
    EXPECT_EQ(collector.finalize_calls(), 0);
    EXPECT_THAT(seen, UnorderedElementsAre(1, 2));

    EXPECT_THAT(ParseHloOpMetas(xspace, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(collector.rows().size(), 5);
    EXPECT_EQ(collector.finalize_calls(), 1);
  }

  // Early stop during module 2: module 1 is marked seen, module 2 is not.
  {
    Schema schema;
    std::atomic<int> count{0};
    std::optional<absl::StatusOr<ParseStatus>> finalized;
    struct StopOnThird {
      std::atomic<int>& count;
      std::optional<absl::StatusOr<ParseStatus>>& finalized;
      absl::StatusOr<StepControl> Consume(Record&) {
        return count.fetch_add(1) == 2 ? StepControl::kStop
                                       : StepControl::kContinue;
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
        finalized = result;
        return absl::OkStatus();
      }
    } consumer{count, finalized};

    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, consumer, options,
                                tensorflow::profiler::InlineExecutorFactory),
                IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
    EXPECT_THAT(seen, UnorderedElementsAre(1));
    ASSERT_TRUE(finalized.has_value());
    EXPECT_THAT(*finalized, IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
  }

  // Early stop on the very last instruction of a module leaves it unseen.
  {
    tensorflow::profiler::XSpace single;
    AddMetadataHloBytes(AddMetadataPlane(single), 9, "m9",
                        SerializeHloText(kSimpleSubHlo));
    Schema schema;
    int count = 0;
    auto stop_on_second = [&](Record&) -> absl::StatusOr<StepControl> {
      return ++count == 2 ? StepControl::kStop : StepControl::kContinue;
    };
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(single, schema, stop_on_second, options),
                IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
    EXPECT_THAT(seen, IsEmpty());
  }

  // Consume error leaves failing module unseen and passes status to Finalize.
  {
    Schema schema;
    int count = 0;
    std::optional<absl::StatusOr<ParseStatus>> finalized;
    struct FailOnThird {
      int& count;
      std::optional<absl::StatusOr<ParseStatus>>& finalized;
      absl::StatusOr<StepControl> Consume(Record&) {
        if (++count == 3) return absl::InternalError("boom");
        return StepControl::kContinue;
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>& result) {
        finalized = result;
        return absl::OkStatus();
      }
    } consumer{count, finalized};
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, consumer, options,
                                tensorflow::profiler::InlineExecutorFactory),
                StatusIs(absl::StatusCode::kInternal, "boom"));
    EXPECT_THAT(seen, UnorderedElementsAre(1));
    ASSERT_TRUE(finalized.has_value());
    EXPECT_THAT(*finalized, StatusIs(absl::StatusCode::kInternal, "boom"));
  }

  // Finalize error propagates.
  {
    Schema schema;
    struct FailFinalize {
      absl::StatusOr<StepControl> Consume(Record&) {
        return StepControl::kContinue;
      }
      absl::Status Finalize(const absl::StatusOr<ParseStatus>&) {
        return absl::DataLossError("finalize failed");
      }
    } consumer;
    EXPECT_THAT(ParseHloOpMetas(xspace, schema, consumer),
                StatusIs(absl::StatusCode::kDataLoss, "finalize failed"));
  }

  // Null executor_factory and schema exhaustion return without Finalize.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    int cost_factory_calls = 0;
    HloOpMetaParseOptions options;
    options.cost_analysis_factory = [&]() {
      ++cost_factory_calls;
      return std::make_unique<FakeHloCostAnalysisWrapper>();
    };
    auto null_factory =
        []() -> std::unique_ptr<tensorflow::profiler::Executor> {
      return nullptr;
    };
    EXPECT_THAT(
        ParseHloOpMetas(xspace, schema, collector, options, null_factory),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(collector.finalize_calls(), 0);
    EXPECT_EQ(cost_factory_calls, 0);

    Schema small_schema(/*max_field_count=*/10);
    EXPECT_THAT(ParseHloOpMetas(xspace, small_schema, collector, options),
                StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_EQ(collector.finalize_calls(), 0);
    EXPECT_EQ(cost_factory_calls, 0);
  }
}

TEST(HloOpMetaParserTest, ParseHloOpMetaModulesValidationAndDeduplication) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> mod_a,
                       xla::ParseAndReturnUnverifiedModule(kSimpleSubHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> mod_b,
                       xla::ParseAndReturnUnverifiedModule(kSimpleAddHlo));
  const xla::HloInstruction* instr_a =
      mod_a->entry_computation()->root_instruction();
  const xla::HloInstruction* instr_b =
      mod_b->entry_computation()->root_instruction();

  // Null instruction fails with InvalidArgument without Finalize, even when
  // program_id is already in seen_program_ids.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen = {42};
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    const HloOpMetaModule bad_module{
        42, "bad", {HloOpMetaInstruction{nullptr, "c", nullptr}}};
    EXPECT_THAT(ParseHloOpMetaModules({bad_module}, schema, collector, options),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(collector.finalize_calls(), 0);
    EXPECT_THAT(collector.rows(), IsEmpty());
  }

  // Empty-only module is skipped and not recorded in seen_program_ids. Empty
  // module before non-empty module with same program_id does not block it.
  // Duplicate non-empty program_id keeps first non-empty. Already-seen skipped.
  // cost_analysis_factory is ignored by ParseHloOpMetaModules.
  {
    const std::vector<HloOpMetaModule> modules = {
        HloOpMetaModule{5, "empty_only", {}},
        HloOpMetaModule{7, "empty_first", {}},
        HloOpMetaModule{7,
                        "first_non_empty",
                        {HloOpMetaInstruction{instr_a, "cat_a", nullptr}}},
        HloOpMetaModule{7,
                        "second_non_empty",
                        {HloOpMetaInstruction{instr_b, "cat_b", nullptr}}},
        HloOpMetaModule{8,
                        "already_seen",
                        {HloOpMetaInstruction{instr_b, "cat_seen", nullptr}}},
    };
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    absl::flat_hash_set<uint64_t> seen = {8};
    int cost_factory_calls = 0;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    options.cost_analysis_factory = [&]() {
      ++cost_factory_calls;
      return std::make_unique<FakeHloCostAnalysisWrapper>();
    };

    EXPECT_THAT(ParseHloOpMetaModules(modules, schema, collector, options),
                IsOkAndHolds(Eq(ParseStatus::kComplete)));
    EXPECT_EQ(cost_factory_calls, 0);
    EXPECT_EQ(collector.finalize_calls(), 1);
    EXPECT_THAT(seen, UnorderedElementsAre(7, 8));
    ASSERT_EQ(collector.rows().size(), 1);
    EXPECT_THAT(collector.rows()[0].module_name,
                Optional(Eq("first_non_empty(7)")));
    EXPECT_THAT(collector.rows()[0].op_category, Optional(Eq("cat_a")));
  }

  // Early stop in ParseHloOpMetaModules omits truncated module from seen set.
  {
    const std::vector<HloOpMetaModule> modules = {
        HloOpMetaModule{
            10, "first", {HloOpMetaInstruction{instr_a, "c", nullptr}}},
        HloOpMetaModule{
            11, "second", {HloOpMetaInstruction{instr_b, "c", nullptr}}},
    };
    Schema schema;
    int count = 0;
    auto stop_on_second = [&](Record&) -> absl::StatusOr<StepControl> {
      return ++count == 2 ? StepControl::kStop : StepControl::kContinue;
    };
    absl::flat_hash_set<uint64_t> seen;
    HloOpMetaParseOptions options;
    options.seen_program_ids = &seen;
    EXPECT_THAT(
        ParseHloOpMetaModules(modules, schema, stop_on_second, options,
                              tensorflow::profiler::InlineExecutorFactory),
        IsOkAndHolds(Eq(ParseStatus::kStoppedEarly)));
    EXPECT_THAT(seen, UnorderedElementsAre(10));
  }

  // Null executor_factory and schema exhaustion return without Finalize.
  {
    Schema schema;
    const HloOpMetaFieldIndices indices(schema);
    RowCollector collector(indices);
    const HloOpMetaModule valid{
        1, "m", {HloOpMetaInstruction{instr_a, "c", nullptr}}};
    auto null_factory =
        []() -> std::unique_ptr<tensorflow::profiler::Executor> {
      return nullptr;
    };
    EXPECT_THAT(ParseHloOpMetaModules({valid}, schema, collector,
                                      /*options=*/{}, null_factory),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_EQ(collector.finalize_calls(), 0);

    Schema small_schema(/*max_field_count=*/24);
    EXPECT_THAT(ParseHloOpMetaModules({valid}, small_schema, collector),
                StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_EQ(collector.finalize_calls(), 0);
  }
}

TEST(HloOpMetaParserTest,
     DefaultExecutorRunsSingleModuleInlineAndMultipleOnPool) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> mod_a,
                       xla::ParseAndReturnUnverifiedModule(kSimpleSubHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> mod_b,
                       xla::ParseAndReturnUnverifiedModule(kSimpleAddHlo));
  const HloOpMetaModule first{
      1,
      "first",
      {HloOpMetaInstruction{mod_a->entry_computation()->root_instruction(), "c",
                            nullptr}}};
  const HloOpMetaModule second{
      2,
      "second",
      {HloOpMetaInstruction{mod_b->entry_computation()->root_instruction(), "c",
                            nullptr}}};

  const auto record_consume_threads =
      [](const std::vector<HloOpMetaModule>& modules) {
        Schema schema;
        absl::Mutex mu;
        std::vector<int64_t> threads;
        auto consumer = [&](Record&) -> absl::StatusOr<StepControl> {
          absl::MutexLock lock(mu);
          threads.push_back(tsl::Env::Default()->GetCurrentThreadId());
          return StepControl::kContinue;
        };
        EXPECT_THAT(ParseHloOpMetaModules(modules, schema, consumer),
                    IsOkAndHolds(Eq(ParseStatus::kComplete)));
        return threads;
      };

  const int64_t caller_thread = tsl::Env::Default()->GetCurrentThreadId();
  EXPECT_THAT(record_consume_threads({first}), ElementsAre(caller_thread));
  EXPECT_THAT(record_consume_threads({first, second}),
              ElementsAre(Ne(caller_thread), Ne(caller_thread)));
}

}  // namespace
}  // namespace xprof::events_db
