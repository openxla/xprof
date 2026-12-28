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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_XSPACE_PARSER_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_XSPACE_PARSER_H_

#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional_ref.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor_factory.h"
#include "xprof/utils/hlo_module_map.h"

namespace xprof::events_db {

// Options configuring how `ParseXSpace` classifies planes in an `XSpace`.
struct XSpaceParseOptions {
  // Names of planes to parse with the generic custom-trace parser instead of
  // built-in plane classification (including planes that would otherwise be
  // ignored or sent to a built-in host, GPU, or TPU parser). Names must match
  // exactly; duplicate names and names that match no plane are ignored, and
  // every plane with a listed name is parsed. Matching planes are appended
  // after built-in custom planes, in the order they appear in the `XSpace`.
  std::vector<std::string> extra_custom_plane_names;
};

// Registers the standard trace-event fields in `schema` and returns their
// ordered column specifications for export.
std::vector<ColumnSpec> TraceEventColumns(Schema& schema);

// Ingests profiler trace events (host CPU, GPU/TPU devices, custom traces) from
// `xspace` and streams each parsed `Record` to `consumer`.
//
// Precondition:
// `xspace` must already be preprocessed. This function reads the XSpace as
// stored and deliberately performs no XSpace preprocessing of its own: it does
// not convert legacy context stats to TraceMe 2.0 semantics
// (`tsl::profiler::PreprocessXSpace`), synthesize flows (`AddFlowsToXplane`),
// or fix HLO metadata (`FixHloMetadataInXSpace`). Events that preprocessing
// would have synthesized (for example `ThreadpoolListener::Region`) are
// therefore emitted only if they are already present in `xspace`.
//
// Callers holding a raw XSpace -- for example one written directly by
// `ProfilerSession::CollectData` -- must first call
// `tensorflow::profiler::PreprocessSingleHostXSpace`, as the other xprof tool
// processors do.
//
// Preprocessing is intentionally left to the caller rather than performed here:
// it mutates the XSpace (this overload takes it by const reference), and it is
// not idempotent. In particular the line mutator installed by
// `tsl::profiler::ThreadpoolLineMutatorFactory` appends a
// `ThreadpoolListener::Region` event per Start/Stop pair without checking for
// events already present, so preprocessing an already-preprocessed XSpace
// duplicates those events.
//
// Discovered column names and metadata are registered in `schema`.
//
// `group_metadata_map` maps step/group IDs to step metadata (such as step
// names) to associate events with their corresponding execution steps.
//
// `hlo_module_map` (optional) provides pre-computed HLO module definitions. If
// omitted (std::nullopt), it is parsed and constructed from `xspace`.
//
// Thread-safety & Early Termination:
// When at most one plane is selected for parsing, parses inline without
// spawning a thread pool; otherwise parses selected planes concurrently across
// a thread pool sized to `min(num_planes, MaxParallelism())`, so `consumer`
// must be thread-safe whenever more than one plane is selected (or when a
// multi-threaded `executor_factory` is supplied). If `consumer` returns
// `StepControl::kStop` or an error status, in-flight worker threads will
// immediately terminate upon their next consumer invocation.
//
// Pre-parse errors:
// `consumer.Finalize` is not invoked if this function returns early before task
// execution begins (for example, when `executor_factory` returns `nullptr` or
// reading the binary protobuf fails in the `file_path` overloads).
absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap>
        hlo_module_map = std::nullopt);

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Same as the default-executor overload above, but applies `options` when
// classifying planes in `xspace` (see `XSpaceParseOptions`).
//
// `hlo_module_map` is required when calling this overload (pass `std::nullopt`
// to construct it from `xspace`).
absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    const XSpaceParseOptions& options);

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParseXSpace(
    const tensorflow::profiler::XSpace& xspace,
    const tsl::profiler::GroupMetadataMap& group_metadata_map, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    const XSpaceParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Ingests profiler trace events from `xspace` and streams each parsed `Record`
// to `consumer`.
//
// Convenience overload that automatically groups TensorFlow/XLA events in
// `xspace` when `group_metadata_map` is omitted (std::nullopt). Note that
// `xspace` is modified in-place during event grouping. If `group_metadata_map`
// is provided, in-place event grouping is skipped.
//
// The grouping performed here is not a substitute for preprocessing: the
// precondition of the overload above applies unchanged, and preprocessing is
// expected to have run before grouping. Callers that preprocess should obtain
// the group metadata map from `PreprocessSingleHostXSpace` and pass it in,
// which both skips a redundant grouping pass over the whole XSpace and lets
// them use the `const`-reference overload above.
//
// See the `const` `XSpace` overloads above for details on the preprocessing
// precondition, `hlo_module_map`, concurrency, thread-safety, early
// termination, pre-parse errors, and return values.
absl::StatusOr<ParseStatus> ParseXSpace(
    tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap>
        hlo_module_map = std::nullopt,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map = std::nullopt);

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParseXSpace(
    tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Ingests profiler trace events from the binary XSpace protobuf file at
// `file_path` and streams each parsed `Record` to `consumer`.
//
// See the overloads above for details on `hlo_module_map`,
// `group_metadata_map`, concurrency, thread-safety, early termination,
// pre-parse errors, and return values.
absl::StatusOr<ParseStatus> ParseXSpace(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap>
        hlo_module_map = std::nullopt,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map = std::nullopt);

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParseXSpace(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    absl::optional_ref<const tensorflow::profiler::HloModuleMap> hlo_module_map,
    absl::optional_ref<const tsl::profiler::GroupMetadataMap>
        group_metadata_map,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

}  // namespace xprof::events_db

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_XSPACE_PARSER_H_
