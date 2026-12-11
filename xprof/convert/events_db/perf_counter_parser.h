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

#ifndef THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PERF_COUNTER_PARSER_H_
#define THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PERF_COUNTER_PARSER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/record_consumer.h"
#include "xprof/convert/events_db/schema.h"
#include "xprof/convert/executor_factory.h"

namespace xprof::events_db {

// Options controlling which XSpace planes are parsed for performance counters.
struct PerfCounterParseOptions {
  struct ExtraPlane {
    std::string plane_name;
    std::string device_name;
  };

  // Extra planes to read, mapped to their output device names. Checked before
  // built-in plane rules; the first matching entry wins.
  std::vector<ExtraPlane> extra_planes;
};

// Registers the standard performance counter fields in `schema` and returns
// their ordered column specifications for export.
std::vector<ColumnSpec> PerfCounterColumns(Schema& schema);

// Returns true if `xspace` contains at least one selected plane with a
// non-empty counter events line (`_counters_`). Note that a non-empty counter
// line may still yield zero records if its events have empty names or no stats.
bool HasPerfCounterEvents(const tensorflow::profiler::XSpace& xspace,
                          const PerfCounterParseOptions& options = {});

// Extracts performance counter samples from `xspace` and streams each parsed
// `Record` to `consumer`, finalizing `consumer` upon completion.
//
// Selected planes include host CPU threads, GPU planes, TPU planes (including
// non-core chip planes), and any planes matched by `options.extra_planes`.
// Pass `consumer.WithoutFinalize()` to stream multiple `XSpace` profiles into
// the same consumer before finalizing once.
//
// Thread-safety: When at most one plane has counter events, parses inline
// without spawning a thread pool; otherwise parses planes concurrently across a
// thread pool sized to `min(num_planes, MaxParallelism())`, so `consumer` must
// be thread-safe whenever more than one plane has counter events (or when a
// multi-threaded `executor_factory` is supplied).
//
// Pre-parse errors: `consumer.Finalize` is not invoked if this function returns
// early before task execution begins (for example, when `schema` exhausts
// `max_field_count`, `executor_factory` returns `nullptr`, or
// `xprof::ReadBinaryProto` fails in the `file_path` overloads).
absl::StatusOr<ParseStatus> ParsePerfCounters(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const PerfCounterParseOptions& options = {});

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParsePerfCounters(
    const tensorflow::profiler::XSpace& xspace, Schema& schema,
    RecordConsumerRef consumer, const PerfCounterParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

// Reads a binary XSpace protobuf file at `file_path` and extracts performance
// counter samples into `consumer`, finalizing `consumer` upon completion.
// See the `XSpace` overloads above for thread-safety and pre-parse error
// semantics.
absl::StatusOr<ParseStatus> ParsePerfCounters(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const PerfCounterParseOptions& options = {});

// Same as above, but always creates an executor via `executor_factory` to run
// the plane parsing tasks.
absl::StatusOr<ParseStatus> ParsePerfCounters(
    absl::string_view file_path, Schema& schema, RecordConsumerRef consumer,
    const PerfCounterParseOptions& options,
    tensorflow::profiler::ExecutorFactoryRef executor_factory);

namespace internal {

// Pre-registered FieldIndex cache for performance counter records.
struct PerfCounterFieldIndices final {
  explicit PerfCounterFieldIndices(Schema& schema);

  TypedFieldIndex<std::string> device;
  TypedFieldIndex<std::string> counter_name;
  TypedFieldIndex<int64_t> timestamp_ns;
  TypedFieldIndex<double> self_time_ns;
  TypedFieldIndex<double> double_value;
  TypedFieldIndex<uint64_t> uint64_value;
  TypedFieldIndex<int64_t> int64_value;
  TypedFieldIndex<std::string> unit;

  bool AllValid() const {
    return device.untyped().is_valid() && counter_name.untyped().is_valid() &&
           timestamp_ns.untyped().is_valid() &&
           self_time_ns.untyped().is_valid() &&
           double_value.untyped().is_valid() &&
           uint64_value.untyped().is_valid() &&
           int64_value.untyped().is_valid() && unit.untyped().is_valid();
  }
};

}  // namespace internal

}  // namespace xprof::events_db

#endif  // THIRD_PARTY_XPROF_CONVERT_EVENTS_DB_PERF_COUNTER_PARSER_H_
