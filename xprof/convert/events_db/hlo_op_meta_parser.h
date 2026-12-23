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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_HLO_OP_META_PARSER_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_HLO_OP_META_PARSER_H_

// Column specifications and streaming parsers for extracting per-instruction
// HLO operation metadata into Events DB records, either from serialized XSpace
// metadata planes or from caller-provided `HloInstruction` views.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/performance_info_wrapper.h"

namespace xprof::events_db {

// Default maximum length (in bytes) of `op_fulltext` before appending " [...]".
inline constexpr size_t kDefaultMaxHloFulltextSize = 10'000'000;

// Non-owning view of a single HLO instruction and its precomputed metadata.
// All pointed-to objects and viewed strings must remain alive for the duration
// of `ParseHloOpMetaModules`. If `instruction->metadata()` references a
// non-zero `stack_frame_id`, its owning `xla::HloModule` must also remain
// attached and alive.
struct HloOpMetaInstruction {
  const xla::HloInstruction* instruction = nullptr;  // must be non-null
  absl::string_view category;
  const tensorflow::profiler::PerformanceInfoWrapper* performance_info =
      nullptr;
};

// Non-owning view of an HLO module's instructions to emit via
// `ParseHloOpMetaModules`. `name` and all elements of `instructions` must
// remain alive for the duration of the call.
struct HloOpMetaModule {
  uint64_t program_id = 0;
  absl::string_view name;
  std::vector<HloOpMetaInstruction> instructions;
};

// Const-callable factory producing a fresh cost analysis wrapper per unseen
// HLO module when parsing from `XSpace` or a file path.
using HloCostAnalysisFactory = absl::AnyInvocable<
    std::unique_ptr<tensorflow::profiler::HloCostAnalysisWrapper>() const>;

// Options controlling HLO operation metadata parsing.
struct HloOpMetaParseOptions {
  // Optional set of already-emitted program IDs (read/mutated on caller thread
  // only). When non-null, must outlive the parse call; program IDs whose
  // instructions are completely emitted (and whose `HloProto` parsed and
  // converted in `XSpace`/`file_path` overloads) are inserted after tasks
  // finish.
  absl::flat_hash_set<uint64_t>* seen_program_ids = nullptr;
  // Used only by `XSpace` and `file_path` overloads. Invoked strictly on the
  // calling thread once per unseen program ID before worker tasks run;
  // empty (or returning `nullptr`) means no cost analysis (cost columns stay
  // unset).
  HloCostAnalysisFactory cost_analysis_factory;
  // Maximum length (in bytes) of `op_fulltext` before truncating and appending
  // " [...]". Setting this to `0` truncates any non-empty string to " [...]".
  size_t max_fulltext_size = kDefaultMaxHloFulltextSize;
};

// Registers the 25 HLO operation metadata fields in `schema` and returns their
// ordered column specifications for export.
std::vector<ColumnSpec> HloOpMetaColumns(Schema& schema);

// Returns true if `xspace` contains at least one metadata plane entry with a
// bytes-valued `hlo_proto` stat whose resolved program ID (from event metadata
// ID, overridden by an integer-valued `program_id` stat) is not in
// `seen_program_ids`.
//
// Only inspects metadata headers without parsing `HloProto` payloads, so a true
// return may still yield zero records if every matching payload fails to parse
// or convert to an `HloModule`.
bool HasHloOpMetas(
    const tensorflow::profiler::XSpace& xspace,
    const absl::flat_hash_set<uint64_t>* seen_program_ids = nullptr);

// Streams HLO operation metadata records for each non-empty, unseen module in
// `modules` to `consumer`, finalizing `consumer` upon completion.
//
// Empty modules are skipped (and not recorded in `options.seen_program_ids`).
// Duplicate `program_id`s within `modules` keep the first non-empty entry.
// `options.cost_analysis_factory` is ignored; per-instruction
// `performance_info` is used directly.
//
// Thread-safety: When at most one module is selected, parses inline without
// spawning a thread pool; otherwise parses modules concurrently across a thread
// pool sized to `min(num_modules, MaxParallelism())`, so `consumer` must be
// thread-safe whenever more than one module is selected (or when a
// multi-threaded `executor_factory` is supplied).
//
// Pre-parse errors: `consumer.Finalize` is not invoked if this function returns
// early before task execution begins (for example, when `schema` exhausts
// `max_field_count`, any `entry.instruction` is `nullptr`, or
// `executor_factory` returns `nullptr`).
absl::StatusOr<ParseStatus> ParseHloOpMetaModules(
    absl::Span<const HloOpMetaModule> modules, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options = {});

// Same as above, but always creates an executor via `executor_factory` to run
// the module parsing tasks.
absl::StatusOr<ParseStatus> ParseHloOpMetaModules(
    absl::Span<const HloOpMetaModule> modules, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Extracts HLO operation metadata from `xspace` metadata planes and streams
// each `Record` to `consumer`, finalizing `consumer` upon completion.
//
// Programs are keyed by `program_id` (event metadata ID overridden by an
// integer-valued `program_id` stat). Entries already present in
// `options.seen_program_ids` are skipped before parsing `HloProto` payloads.
// For each unseen `program_id`, serialized bytes that fail protobuf parsing are
// skipped, and the first parseable payload is converted to an `HloModule` (if
// conversion fails, later payloads for the same `program_id` in this `xspace`
// are not tried and the ID is not added to `seen_program_ids`). Instructions
// within each module are deduplicated by name (first occurrence wins).
//
// See `ParseHloOpMetaModules` for thread-safety and pre-parse error semantics;
// the `file_path` overloads also return without calling `Finalize` when
// reading the binary protobuf fails.
absl::StatusOr<ParseStatus> ParseHloOpMetas(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options = {});

// Same as above, but always creates an executor via `executor_factory` to run
// the module parsing tasks.
absl::StatusOr<ParseStatus> ParseHloOpMetas(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Reads a binary XSpace protobuf file at `file_path` and extracts HLO operation
// metadata into `consumer`, finalizing `consumer` upon completion.
absl::StatusOr<ParseStatus> ParseHloOpMetas(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const HloOpMetaParseOptions& options = {});

// Same as above, but always creates an executor via `executor_factory` to run
// the module parsing tasks.
absl::StatusOr<ParseStatus> ParseHloOpMetas(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const HloOpMetaParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

namespace internal {

// Pre-registered FieldIndex cache for HLO operation metadata records.
struct HloOpMetaFieldIndices final {
  explicit HloOpMetaFieldIndices(Schema& schema);

  TypedFieldIndex<std::string> module_name;
  TypedFieldIndex<uint64_t> module_id;
  TypedFieldIndex<uint64_t> op_fingerprint;
  TypedFieldIndex<std::string> op_name;
  TypedFieldIndex<std::string> dedup_op_name;
  TypedFieldIndex<std::string> op_fulltext;
  TypedFieldIndex<std::string> tf_op_name;
  TypedFieldIndex<std::string> tf_op_type;
  TypedFieldIndex<std::string> source_line;
  TypedFieldIndex<std::string> op_category;
  TypedFieldIndex<uint64_t> flops;
  TypedFieldIndex<uint64_t> bytes_accessed;
  TypedFieldIndex<uint64_t> hbm_bytes_read;
  TypedFieldIndex<uint64_t> hbm_bytes_write;
  TypedFieldIndex<uint64_t> cmem_bytes_read;
  TypedFieldIndex<uint64_t> cmem_bytes_write;
  TypedFieldIndex<uint64_t> vmem_bytes_read;
  TypedFieldIndex<uint64_t> vmem_bytes_write;
  TypedFieldIndex<uint32_t> precision_bits;
  TypedFieldIndex<std::vector<std::string>> input_shapes;
  TypedFieldIndex<std::vector<std::string>> output_shapes;
  TypedFieldIndex<std::string> backend_config;
  TypedFieldIndex<uint64_t> device_flops;
  TypedFieldIndex<uint32_t> computational_primitive_bitwidth;
  TypedFieldIndex<std::vector<uint32_t>> input_bitwidths;

  bool AllValid() const {
    return module_name.untyped().is_valid() && module_id.untyped().is_valid() &&
           op_fingerprint.untyped().is_valid() &&
           op_name.untyped().is_valid() && dedup_op_name.untyped().is_valid() &&
           op_fulltext.untyped().is_valid() &&
           tf_op_name.untyped().is_valid() && tf_op_type.untyped().is_valid() &&
           source_line.untyped().is_valid() &&
           op_category.untyped().is_valid() && flops.untyped().is_valid() &&
           bytes_accessed.untyped().is_valid() &&
           hbm_bytes_read.untyped().is_valid() &&
           hbm_bytes_write.untyped().is_valid() &&
           cmem_bytes_read.untyped().is_valid() &&
           cmem_bytes_write.untyped().is_valid() &&
           vmem_bytes_read.untyped().is_valid() &&
           vmem_bytes_write.untyped().is_valid() &&
           precision_bits.untyped().is_valid() &&
           input_shapes.untyped().is_valid() &&
           output_shapes.untyped().is_valid() &&
           backend_config.untyped().is_valid() &&
           device_flops.untyped().is_valid() &&
           computational_primitive_bitwidth.untyped().is_valid() &&
           input_bitwidths.untyped().is_valid();
  }
};

}  // namespace internal

}  // namespace xprof::events_db

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_HLO_OP_META_PARSER_H_
