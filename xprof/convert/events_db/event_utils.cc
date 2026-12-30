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

#include "xprof/convert/events_db/event_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/tf_op_utils.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/dcn_utils.h"
#include "xprof/convert/events_db/schema.h"

namespace xprof::events_db::internal {

static_assert(std::is_trivially_destructible_v<FieldIndices>);
static_assert(std::is_trivially_copyable_v<FieldIndices>);

FieldIndices::FieldIndices(Schema& schema) {
  schema.Register(device, kDevice);
  schema.Register(stream_id, kStreamId);
  schema.Register(thread_id, kThreadId);
  schema.Register(thread_name, kThreadName);
  schema.Register(correlation_id, kCorrelationId);
  schema.Register(kernel_name, kKernelName);
  schema.Register(kernel_details, kKernelDetails);
  schema.Register(tf_op_name, kTfOpName);
  schema.Register(tf_op_type, kTfOpType);
  schema.Register(hlo_op, kHloOp);
  schema.Register(hlo_module, kHloModule);
  schema.Register(start_ns, kStartNs);
  schema.Register(end_ns, kEndNs);
  schema.Register(self_time_ns, kSelfTimeNs);
  schema.Register(step, kStep);
  schema.Register(category, kCategory);
  schema.Register(flops, kFlops);
  schema.Register(memory_accessed, kMemoryAccessed);
  schema.Register(input_tensors, kInputTensors);
  schema.Register(output_tensors, kOutputTensors);
  schema.Register(trace_args, kTraceArgs);
  schema.Register(hlo_fingerprint, kHloFingerprint);
  schema.Register(flow, kFlow);
  schema.Register(source_line, kSourceLine);
  schema.Register(dcn_src_slice_id, kDcnSrcSliceId);
  schema.Register(dcn_dst_slice_id, kDcnDstSliceId);
  schema.Register(dcn_src_logical_device_id, kDcnSrcLogicalDeviceId);
  schema.Register(dcn_dst_logical_device_id, kDcnDstLogicalDeviceId);
  schema.Register(dcn_collective_name, kDcnCollectiveName);
  schema.Register(dcn_duration_us, kDcnDurationUs);
  schema.Register(dcn_payload_size_bytes, kDcnPayloadSizeBytes);
}

PlaneKind ClassifyPlane(absl::string_view plane_name) {
  if (plane_name == tsl::profiler::kHostThreadsPlaneName) {
    return PlaneKind::kHost;
  }
  if (absl::StartsWith(plane_name, tsl::profiler::kCustomPlanePrefix)) {
    return PlaneKind::kCustom;
  }
  if (absl::StartsWith(plane_name, tsl::profiler::kTpuPlanePrefix) ||
      absl::StartsWith(plane_name, tsl::profiler::kTpuNonCorePlaneNamePrefix)) {
    return PlaneKind::kTpu;
  }
  if (absl::StartsWith(plane_name, tsl::profiler::kGpuPlanePrefix)) {
    return PlaneKind::kGpu;
  }
  return PlaneKind::kIgnored;
}

std::vector<ColumnSpec> TraceEventColumns(const FieldIndices& indices) {
  return {
      ColumnSpec(indices.device, kDevice),
      ColumnSpec(indices.stream_id, kStreamId),
      ColumnSpec(indices.thread_id, kThreadId),
      ColumnSpec(indices.thread_name, kThreadName),
      ColumnSpec(indices.correlation_id, kCorrelationId),
      ColumnSpec(indices.kernel_name, kKernelName),
      ColumnSpec(indices.kernel_details, kKernelDetails),
      ColumnSpec(indices.tf_op_name, kTfOpName),
      ColumnSpec(indices.tf_op_type, kTfOpType),
      ColumnSpec(indices.hlo_op, kHloOp),
      ColumnSpec(indices.hlo_module, kHloModule),
      ColumnSpec(indices.start_ns, kStartNs),
      ColumnSpec(indices.end_ns, kEndNs),
      ColumnSpec(indices.self_time_ns, kSelfTimeNs),
      ColumnSpec(indices.step, kStep),
      ColumnSpec(indices.category, kCategory),
      ColumnSpec(indices.flops, kFlops),
      ColumnSpec(indices.memory_accessed, kMemoryAccessed),
      ColumnSpec(indices.input_tensors, kInputTensors),
      ColumnSpec(indices.output_tensors, kOutputTensors),
      ColumnSpec(indices.trace_args, kTraceArgs),
      ColumnSpec(indices.hlo_fingerprint, kHloFingerprint),
      ColumnSpec(indices.flow, kFlow),
      ColumnSpec(indices.source_line, kSourceLine),
      ColumnSpec(indices.dcn_src_slice_id, kDcnSrcSliceId),
      ColumnSpec(indices.dcn_dst_slice_id, kDcnDstSliceId),
      ColumnSpec(indices.dcn_src_logical_device_id, kDcnSrcLogicalDeviceId),
      ColumnSpec(indices.dcn_dst_logical_device_id, kDcnDstLogicalDeviceId),
      ColumnSpec(indices.dcn_collective_name, kDcnCollectiveName),
      ColumnSpec(indices.dcn_duration_us, kDcnDurationUs),
      ColumnSpec(indices.dcn_payload_size_bytes, kDcnPayloadSizeBytes),
  };
}

absl::string_view GetTpuDeviceName(absl::string_view plane_name) {
  absl::string_view device_name = plane_name;
  absl::ConsumePrefix(&device_name, "/device:");
  return device_name;
}

std::optional<uint64_t> GetProgramIdFromHloModuleName(
    absl::string_view hlo_module_name) {
  // HLO module name is in the format "<module-name>(<program-id>)". We use
  // direct string search and `absl::SimpleAtoi` instead of
  // `RE2::FullMatch(..., ".*\\((\\d+)\\)")` for significantly better
  // performance in hot trace-parsing paths, avoiding regex compilation and
  // backtracking overhead.
  if (!absl::ConsumeSuffix(&hlo_module_name, ")")) return std::nullopt;
  const size_t open_paren = hlo_module_name.rfind('(');
  if (open_paren == absl::string_view::npos) return std::nullopt;
  uint64_t program_id = 0;
  if (absl::SimpleAtoi(hlo_module_name.substr(open_paren + 1), &program_id)) {
    return program_id;
  }
  return std::nullopt;
}

std::string FormatTraceArgs(
    absl::Span<const std::pair<absl::string_view, std::string>>
        key_value_pairs) {
  return absl::StrJoin(key_value_pairs, ",", absl::PairFormatter("="));
}

void ExtractDcnEvent(const tsl::profiler::XEventVisitor& event,
                     const FieldIndices& indices, Record& output) {
  if (!tensorflow::profiler::IsDcnEvent(event)) return;
  tensorflow::profiler::DcnMessage message =
      tensorflow::profiler::GetDcnMessageFromXEvent(event);
  if (message.validity_info != tensorflow::profiler::DCN_MESSAGE_VALID &&
      message.validity_info !=
          tensorflow::profiler::DCN_MESSAGE_VALID_LOOPBACK) {
    return;
  }
  output[indices.dcn_src_slice_id] = message.slice_src;
  output[indices.dcn_dst_slice_id] = message.slice_dst;
  output[indices.dcn_src_logical_device_id] = message.tpu_src;
  output[indices.dcn_dst_logical_device_id] = message.tpu_dst;
  output[indices.dcn_collective_name] = std::move(message.collective_name);
  output[indices.dcn_payload_size_bytes] = message.size_bytes;
  output[indices.dcn_duration_us] = message.duration_us;
}

void ExtractCommonInfo(absl::string_view device_name,
                       const tsl::profiler::XLineVisitor& line,
                       const tsl::profiler::XEventVisitor& event,
                       const FieldIndices& indices, Record& output) {
  output[indices.device] = device_name;
  output[indices.category] = line.Name();
  output[indices.stream_id] = static_cast<uint32_t>(line.Id());
  output[indices.start_ns] = static_cast<uint64_t>(event.TimestampNs());
  output[indices.end_ns] = static_cast<uint64_t>(event.EndTimestampNs());
  output[indices.self_time_ns] = static_cast<uint64_t>(event.DurationNs());

  std::vector<std::pair<absl::string_view, std::string>> key_value_pairs;
  // Duplicated keys are allowed in the final `trace_args` field.
  auto for_each_stat = [&](const tsl::profiler::XStatVisitor& stat) {
    if (stat.Type().has_value()) {
      // If recognized types are duplicated, the last one wins.
      switch (stat.Type().value()) {
        case tsl::profiler::StatType::kFlops:
          output[indices.flops] = stat.IntOrUintValue();
          return;
        case tsl::profiler::StatType::kBytesAccessed:
          output[indices.memory_accessed] = stat.IntOrUintValue();
          return;
        case tsl::profiler::StatType::kTfOp: {
          tsl::profiler::TfOp tf_op =
              tsl::profiler::ParseTfOpFullname(stat.StrOrRefValue());
          output[indices.tf_op_name] = tf_op.name;
          output[indices.tf_op_type] = tf_op.type;
          return;
        }
        case tsl::profiler::StatType::kSourceInfo:
          output[indices.source_line] = stat.StrOrRefValue();
          return;
      }
    }

    key_value_pairs.emplace_back(stat.Name(), stat.ToString());
  };

  event.Metadata().ForEachStat(for_each_stat);
  event.ForEachStat(for_each_stat);

  if (!key_value_pairs.empty()) {
    output[indices.trace_args] = FormatTraceArgs(key_value_pairs);
  }
}

namespace {

// Start and duration of an event as `ParentEventTracker::AddRecord` sees them.
struct TrackerTimes {
  uint64_t start_ns;
  uint64_t duration_ns;
};

TrackerTimes GetTrackerTimes(const tensorflow::profiler::XLine& line,
                             const tensorflow::profiler::XEvent& event) {
  // Same arithmetic as `XEventVisitor::TimestampNs()` and `DurationNs()`.
  const auto start_ns = static_cast<int64_t>(
      line.timestamp_ns() + tsl::profiler::PicoToNano(event.offset_ps()));
  return TrackerTimes{
      .start_ns = static_cast<uint64_t>(start_ns),
      .duration_ns =
          static_cast<uint64_t>(tsl::profiler::PicoToNano(event.duration_ps())),
  };
}

// Same values as `XEventVisitor::GetTimespan()`.
tsl::profiler::Timespan EventSpan(uint64_t line_start_ps,
                                  const tensorflow::profiler::XEvent& event) {
  return tsl::profiler::Timespan(
      line_start_ps + static_cast<uint64_t>(event.offset_ps()),
      static_cast<uint64_t>(event.duration_ps()));
}

}  // namespace

std::vector<int> TrackerEventOrder(const tensorflow::profiler::XLine& line) {
  const auto comes_before = [&line](int a, int b) {
    const TrackerTimes ta = GetTrackerTimes(line, line.events(a));
    const TrackerTimes tb = GetTrackerTimes(line, line.events(b));
    if (ta.start_ns != tb.start_ns) return ta.start_ns < tb.start_ns;
    return ta.duration_ns > tb.duration_ns;
  };
  const int num_events = line.events_size();
  // Checks the stored order against the same rule that
  // `ParentEventTracker::AddRecord` checks: an instant event does not change
  // the duration limit for later events with the same start time.
  bool sorted = true;
  uint64_t last_start_ns = 0;
  uint64_t last_duration_ns = 0;
  for (int i = 0; i < num_events && sorted; ++i) {
    const TrackerTimes t = GetTrackerTimes(line, line.events(i));
    if (i > 0) {
      sorted = t.start_ns > last_start_ns ||
               (t.start_ns == last_start_ns &&
                (last_duration_ns == 0 || t.duration_ns <= last_duration_ns));
    }
    if (i == 0 || t.start_ns != last_start_ns || t.duration_ns > 0) {
      last_duration_ns = t.duration_ns;
    }
    last_start_ns = t.start_ns;
  }
  if (sorted) return {};
  std::vector<int> order(num_events);
  std::iota(order.begin(), order.end(), 0);
  absl::c_stable_sort(order, comes_before);
  return order;
}

ContainingEventFinder::ContainingEventFinder(
    const tsl::profiler::XPlaneVisitor* plane,
    const tensorflow::profiler::XLine* line)
    : plane_(plane), line_(line) {
  if (line_ == nullptr) return;
  const uint64_t line_start_ps =
      tsl::profiler::NanoToPico(line_->timestamp_ns());
  uint64_t last_begin_ps = 0;
  uint64_t last_end_ps = 0;
  for (const tensorflow::profiler::XEvent& event : line_->events()) {
    const tsl::profiler::Timespan event_span = EventSpan(line_start_ps, event);
    if (event_span.begin_ps() < last_begin_ps ||
        event_span.end_ps() < last_end_ps) {
      BuildIndex(line_start_ps);
      return;
    }
    last_begin_ps = event_span.begin_ps();
    last_end_ps = event_span.end_ps();
  }
}

void ContainingEventFinder::BuildIndex(uint64_t line_start_ps) {
  by_begin_.reserve(line_->events_size());
  for (int i = 0; i < line_->events_size(); ++i) {
    const tsl::profiler::Timespan span =
        EventSpan(line_start_ps, line_->events(i));
    by_begin_.push_back({span.begin_ps(), span.end_ps(), i});
  }
  absl::c_stable_sort(by_begin_,
                      [](const IndexedEvent& a, const IndexedEvent& b) {
                        return a.begin_ps < b.begin_ps;
                      });
  for (size_t i = 1; i < by_begin_.size(); ++i) {
    by_begin_[i].max_end_ps =
        std::max(by_begin_[i].max_end_ps, by_begin_[i - 1].max_end_ps);
  }
}

std::optional<tsl::profiler::XEventVisitor>
ContainingEventFinder::GetContainingEvent(
    const tsl::profiler::Timespan& span) const {
  if (line_ == nullptr) return std::nullopt;
  // A span whose end wraps around before its begin matches no event.
  if (span.end_ps() < span.begin_ps()) return std::nullopt;
  const uint64_t line_start_ps =
      tsl::profiler::NanoToPico(line_->timestamp_ns());
  const auto& events = line_->events();
  if (!by_begin_.empty()) {
    // Only the events that start at or before the span can include it. Walk
    // them back while the largest end time so far reaches the span end, and
    // keep the lowest line index that includes the span.
    auto it = absl::c_partition_point(by_begin_, [&](const IndexedEvent& e) {
      return e.begin_ps <= span.begin_ps();
    });
    std::optional<int> first;
    while (it != by_begin_.begin() &&
           std::prev(it)->max_end_ps >= span.end_ps()) {
      --it;
      if ((!first.has_value() || it->index < *first) &&
          EventSpan(line_start_ps, events[it->index]).Includes(span)) {
        first = it->index;
      }
    }
    if (!first.has_value()) return std::nullopt;
    return tsl::profiler::XEventVisitor(plane_, line_, &events[*first]);
  }
  // The end times are sorted. Skip the events that end before the span
  // begins.
  auto it = absl::c_partition_point(
      events, [&](const tensorflow::profiler::XEvent& event) {
        return EventSpan(line_start_ps, event).end_ps() < span.begin_ps();
      });
  // The first event that is left can end exactly where the span begins. Then
  // the next event, which starts there, can contain the span. The start times
  // are sorted, so no event after one that starts after the span can contain
  // it.
  for (; it != events.end() &&
         EventSpan(line_start_ps, *it).begin_ps() <= span.begin_ps();
       ++it) {
    if (EventSpan(line_start_ps, *it).Includes(span)) {
      return tsl::profiler::XEventVisitor(plane_, line_, &*it);
    }
  }
  return std::nullopt;
}

}  // namespace xprof::events_db::internal
