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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/profiler/convert/xla_op_utils.h"
#include "xla/tsl/profiler/utils/tf_op_utils.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/parse_task_runner.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/convert/file_utils.h"
#include "plugin/xprof/protobuf/op_metrics.pb.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/hlo_module_map.h"
#include "xprof/utils/hlo_module_utils.h"
#include "xprof/utils/hlo_proto_to_module.h"
#include "xprof/utils/performance_info_wrapper.h"

namespace xprof::events_db {

namespace {

constexpr absl::string_view kModuleName = "module_name";
constexpr absl::string_view kModuleId = "module_id";
constexpr absl::string_view kOpFingerprint = "op_fingerprint";
constexpr absl::string_view kOpName = "op_name";
constexpr absl::string_view kDedupOpName = "dedup_op_name";
constexpr absl::string_view kOpFulltext = "op_fulltext";
constexpr absl::string_view kTfOpName = "tf_op_name";
constexpr absl::string_view kTfOpType = "tf_op_type";
constexpr absl::string_view kSourceLine = "source_line";
constexpr absl::string_view kOpCategory = "op_category";
constexpr absl::string_view kFlops = "flops";
constexpr absl::string_view kBytesAccessed = "bytes_accessed";
constexpr absl::string_view kHbmBytesRead = "hbm_bytes_read";
constexpr absl::string_view kHbmBytesWrite = "hbm_bytes_write";
constexpr absl::string_view kCmemBytesRead = "cmem_bytes_read";
constexpr absl::string_view kCmemBytesWrite = "cmem_bytes_write";
constexpr absl::string_view kVmemBytesRead = "vmem_bytes_read";
constexpr absl::string_view kVmemBytesWrite = "vmem_bytes_write";
constexpr absl::string_view kPrecisionBits = "precision_bits";
constexpr absl::string_view kInputShapes = "input_shapes";
constexpr absl::string_view kOutputShapes = "output_shapes";
constexpr absl::string_view kBackendConfig = "backend_config";
constexpr absl::string_view kDeviceFlops = "device_flops";
constexpr absl::string_view kComputationalPrimitiveBitwidth =
    "computational_primitive_bitwidth";
constexpr absl::string_view kInputBitwidths = "input_bitwidths";

constexpr absl::string_view kTruncatedSuffix = " [...]";
constexpr absl::string_view kExecutorName = "xprof_hlo_op_meta_executor";

}  // namespace

namespace internal {

static_assert(std::is_trivially_destructible_v<HloOpMetaFieldIndices>);
static_assert(std::is_trivially_copyable_v<HloOpMetaFieldIndices>);

HloOpMetaFieldIndices::HloOpMetaFieldIndices(Schema& schema) {
  schema.Register(module_name, kModuleName);
  schema.Register(module_id, kModuleId);
  schema.Register(op_fingerprint, kOpFingerprint);
  schema.Register(op_name, kOpName);
  schema.Register(dedup_op_name, kDedupOpName);
  schema.Register(op_fulltext, kOpFulltext);
  schema.Register(tf_op_name, kTfOpName);
  schema.Register(tf_op_type, kTfOpType);
  schema.Register(source_line, kSourceLine);
  schema.Register(op_category, kOpCategory);
  schema.Register(flops, kFlops);
  schema.Register(bytes_accessed, kBytesAccessed);
  schema.Register(hbm_bytes_read, kHbmBytesRead);
  schema.Register(hbm_bytes_write, kHbmBytesWrite);
  schema.Register(cmem_bytes_read, kCmemBytesRead);
  schema.Register(cmem_bytes_write, kCmemBytesWrite);
  schema.Register(vmem_bytes_read, kVmemBytesRead);
  schema.Register(vmem_bytes_write, kVmemBytesWrite);
  schema.Register(precision_bits, kPrecisionBits);
  schema.Register(input_shapes, kInputShapes);
  schema.Register(output_shapes, kOutputShapes);
  schema.Register(backend_config, kBackendConfig);
  schema.Register(device_flops, kDeviceFlops);
  schema.Register(computational_primitive_bitwidth,
                  kComputationalPrimitiveBitwidth);
  schema.Register(input_bitwidths, kInputBitwidths);
}

}  // namespace internal

namespace {

using ::tensorflow::profiler::PerformanceInfo;

struct HloProtoCandidates {
  uint64_t program_id = 0;
  // Views into the owning `XSpace` proto; valid while that `XSpace` is alive.
  std::vector<absl::string_view> serialized_protos;
};

// Invokes `callback(program_id, bytes)` for every bytes-valued `kHloProto` stat
// on a `kMetadataPlaneName` plane whose resolved `program_id` is absent from
// `seen_program_ids`. Stops scanning when `callback` returns false.
template <typename Callback>
void ForEachUnseenHloProtoStat(
    const tensorflow::profiler::XSpace& xspace,
    const absl::flat_hash_set<uint64_t>* seen_program_ids,
    Callback&& callback) {
  for (const tensorflow::profiler::XPlane& raw_plane : xspace.planes()) {
    if (raw_plane.name() != tsl::profiler::kMetadataPlaneName) continue;
    const tsl::profiler::XPlaneVisitor plane =
        tsl::profiler::CreateTfXPlaneVisitor(&raw_plane);
    const tensorflow::profiler::XStatMetadata* hlo_proto_stat_metadata =
        plane.GetStatMetadataByType(tsl::profiler::StatType::kHloProto);
    if (hlo_proto_stat_metadata == nullptr) continue;
    const tensorflow::profiler::XStatMetadata* program_id_stat_metadata =
        plane.GetStatMetadataByType(tsl::profiler::StatType::kProgramId);
    for (const auto& entry : raw_plane.event_metadata()) {
      const tsl::profiler::XEventMetadataVisitor event_metadata(&plane,
                                                                &entry.second);
      const std::optional<tsl::profiler::XStatVisitor> hlo_proto_stat =
          event_metadata.GetStat(tsl::profiler::StatType::kHloProto,
                                 *hlo_proto_stat_metadata);
      if (!hlo_proto_stat.has_value() ||
          hlo_proto_stat->ValueCase() !=
              tensorflow::profiler::XStat::kBytesValue) {
        continue;
      }
      uint64_t program_id = static_cast<uint64_t>(event_metadata.Id());
      if (program_id_stat_metadata != nullptr) {
        if (const std::optional<tsl::profiler::XStatVisitor> program_id_stat =
                event_metadata.GetStat(tsl::profiler::StatType::kProgramId,
                                       *program_id_stat_metadata);
            program_id_stat.has_value() &&
            (program_id_stat->ValueCase() ==
                 tensorflow::profiler::XStat::kInt64Value ||
             program_id_stat->ValueCase() ==
                 tensorflow::profiler::XStat::kUint64Value)) {
          program_id = program_id_stat->IntOrUintValue();
        }
      }
      if (seen_program_ids != nullptr &&
          seen_program_ids->contains(program_id)) {
        continue;
      }
      if (!callback(program_id, hlo_proto_stat->BytesValue())) {
        return;
      }
    }
  }
}

// Returns the executor for `task_count` module tasks, preferring
// `custom_executor_factory` when provided and running inline for `<= 1` task.
absl::StatusOr<std::unique_ptr<tensorflow::profiler::Executor>> CreateExecutor(
    size_t task_count,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  if (custom_executor_factory != nullptr) {
    std::unique_ptr<tensorflow::profiler::Executor> executor =
        (*custom_executor_factory)();
    if (executor == nullptr) {
      return absl::InvalidArgumentError("executor_factory returned nullptr.");
    }
    return executor;
  }
  if (task_count <= 1) {
    return tensorflow::profiler::InlineExecutorFactory();
  }
  const int max_threads = std::max(1, tsl::port::MaxParallelism());
  const int num_threads = static_cast<int>(
      std::min<size_t>(task_count, static_cast<size_t>(max_threads)));
  return tensorflow::profiler::CreateXprofThreadPoolExecutor(kExecutorName,
                                                             num_threads);
}

// Populates all 25 HLO op metadata columns for `entry` into `record` and
// forwards it to `consumer`.
absl::StatusOr<StepControl> EmitInstruction(
    absl::string_view module_name, uint64_t program_id,
    const HloOpMetaInstruction& entry, size_t max_fulltext_size,
    const internal::HloOpMetaFieldIndices& indices, Record& record,
    RecordConsumerRef consumer) {
  const xla::HloInstruction& instr = *entry.instruction;
  record.clear();
  record[indices.module_name] = module_name;
  record[indices.module_id] = program_id;
  record[indices.op_fingerprint] =
      tsl::Fingerprint64(instr.ToString(xla::HloPrintOptions::Fingerprint()));
  record[indices.op_name] = instr.name();

  const xla::OpMetadata& metadata = instr.metadata();
  record[indices.dedup_op_name] = metadata.deduplicated_name();

  std::string op_fulltext = instr.ToString(xla::HloPrintOptions::Canonical());
  if (op_fulltext.size() > max_fulltext_size) {
    op_fulltext.resize(max_fulltext_size);
    op_fulltext.append(kTruncatedSuffix.data(), kTruncatedSuffix.size());
  }
  record[indices.op_fulltext] = std::move(op_fulltext);

  // `tf_op_fullname` must outlive `tf_op`, whose fields are string views.
  const std::string tf_op_fullname =
      tsl::profiler::TfOpFullname(metadata.op_type(), metadata.op_name());
  const tsl::profiler::TfOp tf_op =
      tsl::profiler::ParseTfOpFullname(tf_op_fullname);
  record[indices.tf_op_name] = tf_op.name;
  record[indices.tf_op_type] = tf_op.type;
  record[indices.source_line] =
      tensorflow::profiler::GetSourceInfo(instr).GetSourceTopLine();
  record[indices.op_category] = entry.category;

  const xla::PrimitiveType element_type = instr.shape().element_type();
  record[indices.precision_bits] =
      xla::primitive_util::IsArrayType(element_type)
          ? static_cast<uint32_t>(
                xla::ShapeUtil::ByteSizeOfPrimitiveType(element_type) * 8)
          : uint32_t{0};

  if (instr.operand_count() > 0) {
    std::vector<std::string> input_shapes;
    input_shapes.reserve(static_cast<size_t>(instr.operand_count()));
    for (const xla::HloInstruction* operand : instr.operands()) {
      input_shapes.push_back(operand->shape().ToString());
    }
    record[indices.input_shapes] = std::move(input_shapes);
  }
  record[indices.output_shapes] =
      std::vector<std::string>{instr.shape().ToString()};
  record[indices.backend_config] = instr.raw_backend_config_string();

  if (const tensorflow::profiler::PerformanceInfoWrapper* perf =
          entry.performance_info;
      perf != nullptr) {
    record[indices.flops] = static_cast<uint64_t>(perf->ModelFlops());
    record[indices.bytes_accessed] =
        static_cast<uint64_t>(perf->BytesAccessed());
    record[indices.device_flops] = static_cast<uint64_t>(perf->DeviceFlops());
    record[indices.computational_primitive_bitwidth] =
        static_cast<uint32_t>(perf->ComputationalPrimitiveBitwidth());
    std::vector<uint32_t> input_bitwidths = perf->InputBitwidths();
    if (!input_bitwidths.empty()) {
      record[indices.input_bitwidths] = std::move(input_bitwidths);
    }
    for (const PerformanceInfo::MemoryAccessed& breakdown :
         perf->MemoryAccessedBreakdown()) {
      const uint64_t bytes = static_cast<uint64_t>(breakdown.bytes_accessed());
      switch (breakdown.memory_space()) {
        case PerformanceInfo::MemoryAccessed::HBM:
          record[breakdown.is_read() ? indices.hbm_bytes_read
                                     : indices.hbm_bytes_write] = bytes;
          break;
        case PerformanceInfo::MemoryAccessed::CMEM:
          record[breakdown.is_read() ? indices.cmem_bytes_read
                                     : indices.cmem_bytes_write] = bytes;
          break;
        case PerformanceInfo::MemoryAccessed::VMEM:
          record[breakdown.is_read() ? indices.vmem_bytes_read
                                     : indices.vmem_bytes_write] = bytes;
          break;
        default:
          break;
      }
    }
  }
  return consumer.Consume(record);
}

// Emits all instructions in `module`; sets `completed` only when every
// instruction is consumed with `StepControl::kContinue`.
absl::StatusOr<ParseStatus> EmitModule(
    const HloOpMetaModule& module, size_t max_fulltext_size,
    const internal::HloOpMetaFieldIndices& indices, RecordConsumerRef consumer,
    uint8_t& completed) {
  const std::string module_name =
      tsl::profiler::HloModuleNameWithProgramId(module.name, module.program_id);
  Record record;
  for (const HloOpMetaInstruction& entry : module.instructions) {
    const absl::StatusOr<StepControl> step =
        EmitInstruction(module_name, module.program_id, entry,
                        max_fulltext_size, indices, record, consumer);
    if (!step.ok()) return step.status();
    if (*step == StepControl::kStop) return ParseStatus::kStoppedEarly;
  }
  completed = 1;
  return ParseStatus::kComplete;
}

// Decodes the first parseable `HloProto` slice and converts it to an
// `HloModule`, destroying the `HloProto` before returning. Returns `nullptr` if
// no slice parses or if converting the first parseable slice fails.
std::unique_ptr<xla::HloModule> ParseAndConvertFirstModule(
    absl::Span<const absl::string_view> serialized_protos) {
  xla::HloProto hlo_proto;
  bool parsed = false;
  for (absl::string_view bytes : serialized_protos) {
    if (hlo_proto.ParseFromString(bytes)) {
      parsed = true;
      break;
    }
  }
  if (!parsed) {
    return nullptr;
  }

  absl::StatusOr<std::unique_ptr<xla::HloModule>> module =
      tensorflow::profiler::ConvertHloProtoToModule(hlo_proto);
  if (!module.ok()) {
    LOG(ERROR) << module.status();
    return nullptr;
  }
  return std::move(*module);
}

// Parses, optionally runs cost analysis on, and emits instructions for
// `candidate`; sets `completed` only when every instruction is consumed with
// `StepControl::kContinue`.
absl::StatusOr<ParseStatus> ParseCandidateModule(
    const HloProtoCandidates& candidate,
    const tensorflow::profiler::HloCostAnalysisWrapper* cost_analysis,
    size_t max_fulltext_size, const internal::HloOpMetaFieldIndices& indices,
    RecordConsumerRef consumer, uint8_t& completed) {
  std::unique_ptr<xla::HloModule> module =
      ParseAndConvertFirstModule(candidate.serialized_protos);
  if (module == nullptr) {
    return ParseStatus::kComplete;
  }

  if (cost_analysis != nullptr) {
    xla::HloCostAnalysis* xla_cost_analysis =
        cost_analysis->GetXlaCostAnalysis();
    if (xla_cost_analysis == nullptr) {
      LOG(ERROR) << "HloCostAnalysisWrapper returned nullptr for module: "
                 << module->name();
      cost_analysis = nullptr;
    } else if (const absl::Status status =
                   tensorflow::profiler::InitializeHloCostAnalysis(
                       *module, *xla_cost_analysis);
               !status.ok()) {
      LOG(ERROR) << "Failed to initialize xla::HloCostAnalysis for module: "
                 << module->name() << " with status: " << status;
      cost_analysis = nullptr;
    }
  }

  const std::string module_name = tsl::profiler::HloModuleNameWithProgramId(
      module->name(), candidate.program_id);
  // Defensive first-wins deduplication; current proto conversion enforces
  // unique instruction names within a module.
  absl::flat_hash_set<absl::string_view> seen_names;
  Record record;
  for (const xla::HloComputation* computation : module->computations()) {
    for (const xla::HloInstruction* instr : computation->instructions()) {
      if (!seen_names.insert(instr->name()).second) continue;
      std::unique_ptr<tensorflow::profiler::PerformanceInfoWrapper> perf_info;
      if (cost_analysis != nullptr) {
        perf_info = tensorflow::profiler::PerformanceInfoWrapper::Create(
            cost_analysis, instr);
      }
      const std::string category = instr->ToCategory();
      const HloOpMetaInstruction entry{instr, category, perf_info.get()};
      const absl::StatusOr<StepControl> step =
          EmitInstruction(module_name, candidate.program_id, entry,
                          max_fulltext_size, indices, record, consumer);
      if (!step.ok()) return step.status();
      if (*step == StepControl::kStop) return ParseStatus::kStoppedEarly;
    }
  }
  completed = 1;
  return ParseStatus::kComplete;
}

absl::StatusOr<ParseStatus> ParseHloOpMetaModulesImpl(
    absl::Span<const HloOpMetaModule> modules, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  const internal::HloOpMetaFieldIndices indices(schema);
  if (!indices.AllValid()) {
    return absl::ResourceExhaustedError(
        "Schema max_field_count exceeded while registering HLO op metadata "
        "fields.");
  }

  for (const HloOpMetaModule& module : modules) {
    for (const HloOpMetaInstruction& entry : module.instructions) {
      if (entry.instruction == nullptr) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HloOpMetaInstruction.instruction must not be null (program_id=",
            module.program_id, ")."));
      }
    }
  }

  std::vector<const HloOpMetaModule*> selected_modules;
  selected_modules.reserve(modules.size());
  absl::flat_hash_set<uint64_t> scheduled_program_ids;
  scheduled_program_ids.reserve(modules.size());
  for (const HloOpMetaModule& module : modules) {
    if (module.instructions.empty()) continue;
    if (options.seen_program_ids != nullptr &&
        options.seen_program_ids->contains(module.program_id)) {
      continue;
    }
    if (!scheduled_program_ids.insert(module.program_id).second) continue;
    selected_modules.push_back(&module);
  }

  absl::StatusOr<std::unique_ptr<tensorflow::profiler::Executor>> executor =
      CreateExecutor(selected_modules.size(), custom_executor_factory);
  if (!executor.ok()) return executor.status();

  // Use `uint8_t` instead of `bool` so concurrent writes to distinct elements
  // across worker tasks are race-free.
  std::vector<uint8_t> completed(selected_modules.size(), 0);
  std::vector<internal::ParseTask> tasks;
  tasks.reserve(selected_modules.size());
  const size_t max_fulltext_size = options.max_fulltext_size;
  for (size_t i = 0; i < selected_modules.size(); ++i) {
    const HloOpMetaModule* module = selected_modules[i];
    uint8_t* completed_flag = &completed[i];
    tasks.push_back([module, max_fulltext_size, indices,
                     completed_flag](RecordConsumerRef ref) {
      return EmitModule(*module, max_fulltext_size, indices, ref,
                        *completed_flag);
    });
  }

  absl::StatusOr<ParseStatus> result =
      internal::RunParseTasks(**executor, consumer, tasks);
  if (options.seen_program_ids != nullptr) {
    for (size_t i = 0; i < selected_modules.size(); ++i) {
      if (completed[i] != 0) {
        options.seen_program_ids->insert(selected_modules[i]->program_id);
      }
    }
  }
  TF_RETURN_IF_ERROR(consumer.Finalize(result));
  return result;
}

absl::StatusOr<ParseStatus> ParseHloOpMetasImpl(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    const tensorflow::profiler::ExecutorFactoryRef* custom_executor_factory) {
  const internal::HloOpMetaFieldIndices indices(schema);
  if (!indices.AllValid()) {
    return absl::ResourceExhaustedError(
        "Schema max_field_count exceeded while registering HLO op metadata "
        "fields.");
  }

  std::vector<HloProtoCandidates> candidates;
  absl::flat_hash_map<uint64_t, size_t> index_by_program_id;
  ForEachUnseenHloProtoStat(
      xspace, options.seen_program_ids,
      [&](uint64_t program_id, absl::string_view bytes) {
        const auto [it, inserted] =
            index_by_program_id.try_emplace(program_id, candidates.size());
        if (inserted) {
          candidates.push_back(HloProtoCandidates{program_id, {bytes}});
        } else {
          candidates[it->second].serialized_protos.push_back(bytes);
        }
        return true;
      });

  absl::StatusOr<std::unique_ptr<tensorflow::profiler::Executor>> executor =
      CreateExecutor(candidates.size(), custom_executor_factory);
  if (!executor.ok()) return executor.status();

  std::vector<std::unique_ptr<tensorflow::profiler::HloCostAnalysisWrapper>>
      cost_analyses;
  if (options.cost_analysis_factory) {
    cost_analyses.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
      cost_analyses.push_back(options.cost_analysis_factory());
    }
  }

  // Use `uint8_t` instead of `bool` so concurrent writes to distinct elements
  // across worker tasks are race-free.
  std::vector<uint8_t> completed(candidates.size(), 0);
  std::vector<internal::ParseTask> tasks;
  tasks.reserve(candidates.size());
  const size_t max_fulltext_size = options.max_fulltext_size;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const HloProtoCandidates* candidate = &candidates[i];
    const tensorflow::profiler::HloCostAnalysisWrapper* cost_analysis =
        cost_analyses.empty() ? nullptr : cost_analyses[i].get();
    uint8_t* completed_flag = &completed[i];
    tasks.push_back([candidate, cost_analysis, max_fulltext_size, indices,
                     completed_flag](RecordConsumerRef ref) {
      return ParseCandidateModule(*candidate, cost_analysis, max_fulltext_size,
                                  indices, ref, *completed_flag);
    });
  }

  absl::StatusOr<ParseStatus> result =
      internal::RunParseTasks(**executor, consumer, tasks);
  if (options.seen_program_ids != nullptr) {
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (completed[i] != 0) {
        options.seen_program_ids->insert(candidates[i].program_id);
      }
    }
  }
  TF_RETURN_IF_ERROR(consumer.Finalize(result));
  return result;
}

}  // namespace

std::vector<ColumnSpec> HloOpMetaColumns(Schema& schema) {
  const internal::HloOpMetaFieldIndices indices(schema);
  return {
      ColumnSpec(indices.module_name, kModuleName),
      ColumnSpec(indices.module_id, kModuleId),
      ColumnSpec(indices.op_fingerprint, kOpFingerprint),
      ColumnSpec(indices.op_name, kOpName),
      ColumnSpec(indices.dedup_op_name, kDedupOpName),
      ColumnSpec(indices.op_fulltext, kOpFulltext),
      ColumnSpec(indices.tf_op_name, kTfOpName),
      ColumnSpec(indices.tf_op_type, kTfOpType),
      ColumnSpec(indices.source_line, kSourceLine),
      ColumnSpec(indices.op_category, kOpCategory),
      ColumnSpec(indices.flops, kFlops),
      ColumnSpec(indices.bytes_accessed, kBytesAccessed),
      ColumnSpec(indices.hbm_bytes_read, kHbmBytesRead),
      ColumnSpec(indices.hbm_bytes_write, kHbmBytesWrite),
      ColumnSpec(indices.cmem_bytes_read, kCmemBytesRead),
      ColumnSpec(indices.cmem_bytes_write, kCmemBytesWrite),
      ColumnSpec(indices.vmem_bytes_read, kVmemBytesRead),
      ColumnSpec(indices.vmem_bytes_write, kVmemBytesWrite),
      ColumnSpec(indices.precision_bits, kPrecisionBits),
      ColumnSpec(indices.input_shapes, kInputShapes),
      ColumnSpec(indices.output_shapes, kOutputShapes),
      ColumnSpec(indices.backend_config, kBackendConfig),
      ColumnSpec(indices.device_flops, kDeviceFlops),
      ColumnSpec(indices.computational_primitive_bitwidth,
                 kComputationalPrimitiveBitwidth),
      ColumnSpec(indices.input_bitwidths, kInputBitwidths),
  };
}

bool HasHloOpMetas(const tensorflow::profiler::XSpace& xspace,
                   const absl::flat_hash_set<uint64_t>* seen_program_ids) {
  bool found = false;
  ForEachUnseenHloProtoStat(xspace, seen_program_ids,
                            [&](uint64_t, absl::string_view) {
                              found = true;
                              return false;
                            });
  return found;
}

absl::StatusOr<ParseStatus> ParseHloOpMetaModules(
    absl::Span<const HloOpMetaModule> modules, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options) {
  return ParseHloOpMetaModulesImpl(modules, schema, consumer, options,
                                   /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseHloOpMetaModules(
    absl::Span<const HloOpMetaModule> modules, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  return ParseHloOpMetaModulesImpl(modules, schema, consumer, options,
                                   &executor_factory);
}

absl::StatusOr<ParseStatus> ParseHloOpMetas(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options) {
  return ParseHloOpMetasImpl(xspace, schema, consumer, options,
                             /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseHloOpMetas(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  return ParseHloOpMetasImpl(xspace, schema, consumer, options,
                             &executor_factory);
}

absl::StatusOr<ParseStatus> ParseHloOpMetas(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const HloOpMetaParseOptions& options) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParseHloOpMetasImpl(xspace, schema, consumer, options,
                             /*custom_executor_factory=*/nullptr);
}

absl::StatusOr<ParseStatus> ParseHloOpMetas(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory) {
  tensorflow::profiler::XSpace xspace;
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(file_path, &xspace));
  return ParseHloOpMetasImpl(xspace, schema, consumer, options,
                             &executor_factory);
}

}  // namespace xprof::events_db
