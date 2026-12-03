#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_H_

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "tsl/profiler/lib/context_types.h"

namespace traceviewer {

// Type aliases for clarity
using ProcessId = uint64_t;
using ThreadId = uint64_t;
// EventId is a unique identifier for an event.
// Event timestamp, duration and its name are used to generate the event ID.
// See http://shortn/_lVpPbx16ZS for more details.
using EventId = uint64_t;
// Timestamps are in microseconds, as specified in go/trace-event-format.
// An example ts: 6845940.1418570001
// We are not using absl::Duration because the data source provides timestamps
// as doubles, converted from picoseconds, which are not always integer values.
using Microseconds = double;
using Milliseconds = double;

// Generates a stable event ID robust against sub-microsecond floating-point
// representation differences (e.g. string round-tripping vs integer division).
EventId GenerateEventId(absl::string_view name, Microseconds ts,
                        Microseconds dur);

// Parses a string flow or async ID into a 64-bit integer. Supports canonical
// non-padded unsigned decimal ("0" or [1-9][0-9]*) and "0x"/"0X" hexadecimal
// literals fitting in uint64_t; all other non-empty strings map to a non-zero
// 64-bit fingerprint hash. Empty strings return 0.
uint64_t ParseFlowIdString(absl::string_view id_str);

// The phase of the event.
// More phases are defined in:
// https://source.chromium.org/chromium/chromium/src/+/main:base/trace_event/common/trace_event_common.h;l=1070-1093;drc=3874c9832e2de7ebf55eb4cad2bf9683556fb5e9
// For XProf, we are only interested in metadata and complete events.
enum class Phase : char {
  kComplete = 'X',
  kCounter = 'C',
  kMetadata = 'M',
  kDurationBegin = 'B',
  kDurationEnd = 'E',
  // XProf-specific: cancels a streamed `kDurationBegin` span (same track, start
  // and name) that will never close, so it is removed.
  kDurationCancel = 'Z',
  kAsyncBegin = 'b',
  kAsyncEnd = 'e',
  kFlowStart = 's',
  kFlowEnd = 'f',
  // Instant events use the 'i' phase. Historically, 'I' was also used.
  // Since 'I' is deprecated, we use 'i' for default instant phase.
  // See
  // http://docs/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/preview?tab=t.0#heading=h.lenwiilchoxp
  kInstant = 'i',
  kInstantDeprecated = 'I',

  // Represents an unknown or unspecified event phase.
  // This makes the default state more explicit and type-safe.
  kUnknown = 0,
};

// Struct to hold parsed trace event data for trace viewer. This avoids repeated
// lookups and type conversions using emscripten::val.
// See go/trace-event-format for more details.
//
// This struct differs from the TraceEvent proto
// (google3/third_party/plugin/xprof/protobuf/trace_events.proto)
// used for storage.
struct TraceEvent {
  Phase ph = Phase::kUnknown;
  EventId event_id = 0;
  ProcessId pid = 0;
  ThreadId tid = 0;
  std::string name;
  Microseconds ts = 0.0;
  Microseconds dur = 0.0;
  std::string id;
  uint64_t flow_id = 0;
  tsl::profiler::ContextType category = tsl::profiler::ContextType::kGeneric;
  absl::flat_hash_map<std::string, std::string> args;
  uint64_t serial = 0;
  int64_t group_id = 0;
  // Authoritative indicator of whether this event carries a flow or async
  // correlation ID (including an explicit flow_id == 0).
  bool has_flow_id = false;
  bool has_serial = false;
  bool has_group_id = false;
  bool is_async = false;
};

// Returns `event.event_id` if already populated, or computes a stable
// fingerprint ID from `(name, ts, dur)` otherwise.
inline EventId GetEffectiveEventId(const TraceEvent& event) {
  return event.event_id != 0
             ? event.event_id
             : GenerateEventId(event.name, event.ts, event.dur);
}

// How a counter's values are displayed. An XProf extension of the `C` event,
// declared as `"unit": "fraction" | "bytes"` next to `"entries"`. The unit is a
// rendering hint only: it never changes the stored values, so other consumers
// of the same numbers (e.g. the Kernel Viewer's hover card) keep reading them
// unchanged.
enum class CounterUnit {
  // No unit; values are shown as plain numbers.
  kNone = 0,
  // Values are ratios in [0, 1], rendered as percentages (0.75 -> "75%").
  kFraction = 1,
  // Values are byte counts.
  kBytes = 2,
};

// Wire-format string names for CounterUnit values.
inline constexpr absl::string_view kCounterUnitFraction = "fraction";
inline constexpr absl::string_view kCounterUnitBytes = "bytes";

// Converts a CounterUnit enum to its wire string name, or empty for kNone.
constexpr absl::string_view CounterUnitToString(CounterUnit unit) {
  switch (unit) {
    case CounterUnit::kFraction:
      return kCounterUnitFraction;
    case CounterUnit::kBytes:
      return kCounterUnitBytes;
    case CounterUnit::kNone:
      return "";
  }
  return "";
}

struct CounterEvent {
  ProcessId pid = 0;
  std::string name;
  std::string event_stats;
  CounterUnit unit = CounterUnit::kNone;
  std::vector<Microseconds> timestamps;
  std::vector<double> values;
  double min_value = std::numeric_limits<double>::infinity();
  double max_value = -std::numeric_limits<double>::infinity();
};

// Enum to represent the status of trace parsing.
enum class ParsingStatus {
  kSuccess = 0,
  kFailed = 1,
};

// The unit of the timeline x-axis, which determines how the ruler is labeled.
enum class TimeAxisUnit {
  // Wall-clock time. Ruler labels are formatted as durations (e.g. "1.5 ms").
  kTime = 0,
  // An abstract, unitless sequence (e.g. compiler-scheduled bundle numbers of a
  // static kernel schedule). Ruler labels are plain integer positions.
  kUnitless = 1,
};

struct ParsedTraceEvents {
  std::vector<TraceEvent> flame_events;
  std::vector<CounterEvent> counter_events;
  std::vector<TraceEvent> flow_events;
  // The full timespan of the trace, from the earliest event timestamp to the
  // latest event timestamp, in milliseconds.
  std::optional<std::pair<Milliseconds, Milliseconds>> full_timespan;
  // The initial visible range in milliseconds.
  std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url;

  bool mpmd_pipeline_view = false;
  // The unit of the trace's x-axis.
  TimeAxisUnit time_axis_unit = TimeAxisUnit::kTime;
  ParsingStatus parsing_status = ParsingStatus::kSuccess;
};

// Constants for metadata events.
inline constexpr absl::string_view kThreadName = "thread_name";
inline constexpr absl::string_view kProcessName = "process_name";
// The name of the metadata event used to sort processes (e.g., device rows
// in trace viewer).
inline constexpr absl::string_view kProcessSortIndex = "process_sort_index";
// The name of the metadata event used to sort threads within a process (e.g.,
// resource rows in trace viewer).
inline constexpr absl::string_view kThreadSortIndex = "thread_sort_index";
// The argument name for sort index in process_sort_index and
// thread_sort_index metadata events.
inline constexpr absl::string_view kSortIndex = "sort_index";
inline constexpr absl::string_view kName = "name";

// LINT.IfChange
// Constants for trace event argument keys.
inline constexpr absl::string_view kHloOp = "hlo_op";
inline constexpr absl::string_view kHloModule = "hlo_module";
inline constexpr absl::string_view kHloModuleId = "hlo_module_id";
inline constexpr absl::string_view kProgramId = "program_id";
inline constexpr absl::string_view kKernelDetails = "kernel_details";

// Constants for thread names.
inline constexpr absl::string_view kXlaOps = "XLA Ops";
inline constexpr absl::string_view kXlaModules = "XLA Modules";
inline constexpr absl::string_view kComputeUtilization =
    "Compute Utilization/Roofline Efficiency";
inline constexpr absl::string_view kDataMotionLayersUtilization =
    "Data motion layers utilization";
inline constexpr absl::string_view kAsyncXlaOps = "Async XLA Ops";
inline constexpr absl::string_view kDma = "DMA";

// Other constants.
inline constexpr absl::string_view kHloModuleDefault = "default";
inline constexpr absl::string_view kModuleRegex = "module:.*_(\\d+)";
inline constexpr absl::string_view kUnknown = "Unknown";

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_EVENT_H_
