#include "xprof/convert/hierarchical_trace_viewer/htv_t0_builder.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/numeric/int128.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/hierarchical_trace_viewer/htv_track_classifier.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace htv {
namespace {

using ::tensorflow::profiler::XEvent;
using ::tensorflow::profiler::XEventMetadata;
using ::tensorflow::profiler::XLine;
using ::tensorflow::profiler::XPlane;
using ::tensorflow::profiler::XSpace;
using ::tensorflow::profiler::XStat;
using ::tensorflow::profiler::XStatMetadata;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XEventVisitor;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XLineVisitor;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatsBuilder;
using ::tsl::profiler::XStatVisitor;

constexpr absl::int128 kPicoPerNano = 1000;

int64_t ClampToInt64(absl::int128 value) {
  return static_cast<int64_t>(
      std::clamp<absl::int128>(value, std::numeric_limits<int64_t>::min(),
                               std::numeric_limits<int64_t>::max()));
}

int64_t AbsoluteLineNs(const XLineVisitor& line, int64_t profile_start_ns) {
  return ClampToInt64(absl::int128(line.TimestampNs()) +
                      HtvLineBaseNs(line.TimestampNs(), profile_start_ns));
}

int64_t RebaseOffsetPs(int64_t offset_ps, int64_t src_line_ns,
                       int64_t dst_line_ns) {
  const absl::int128 delta_ns =
      absl::int128(src_line_ns) - absl::int128(dst_line_ns);
  return ClampToInt64(absl::int128(offset_ps) + delta_ns * kPicoPerNano);
}

// Shifts `line`'s start timestamp to `new_start_ns` and rebases existing
// non-aggregated event offsets. Does not use
// `XLineBuilder::SetTimestampNsAndAdjustEventOffsets`, which writes `offset_ps`
// on aggregated (`num_occurrences`) events (corrupting the shared `data` oneof)
// and does not clamp 64-bit picosecond shifts.
void MoveLineStartAndRebaseEvents(XLineBuilder& line, int64_t new_start_ns) {
  const int64_t old_ns = line.TimestampNs();
  line.SetTimestampNs(new_start_ns);
  for (XEvent& existing : *line.GetLine()->mutable_events()) {
    if (existing.data_case() != XEvent::kNumOccurrences) {
      existing.set_offset_ps(
          RebaseOffsetPs(existing.offset_ps(), old_ns, new_start_ns));
    }
  }
}

std::optional<int64_t> ReadPositiveInt64(const XStat& stat) {
  if (stat.value_case() == XStat::kInt64Value) {
    return stat.int64_value() > 0 ? std::optional<int64_t>(stat.int64_value())
                                  : std::nullopt;
  }
  if (stat.value_case() == XStat::kUint64Value) {
    return stat.uint64_value() > 0
               ? std::optional<int64_t>(static_cast<int64_t>(std::min<uint64_t>(
                     stat.uint64_value(), std::numeric_limits<int64_t>::max())))
               : std::nullopt;
  }
  return std::nullopt;
}

// Returns true for thread-bearing host planes (`/host:CPU`, `/host:CPU [pid]`,
// `/host:python-tracer`, `/host:python-tracer [pid]`), excluding non-thread
// metadata/metric host planes such as `/host:metadata` or `/host:tfstreamz`.
bool IsHostThreadPlane(absl::string_view plane_name) {
  return absl::StartsWith(plane_name, tsl::profiler::kHostThreadsPlaneName) ||
         absl::StartsWith(plane_name, tsl::profiler::kPythonTracerPlaneName);
}

// Copies `event` into `dst_line`, translating its offset from `src_line_ns`
// (absolute) to `dst_line.TimestampNs()`. Skips events with empty names.
void CopyEvent(const XEventVisitor& event, int64_t src_line_ns,
               const XPlane& src_plane, XPlaneBuilder& dst_plane,
               XLineBuilder& dst_line) {
  if (event.Name().empty()) return;
  XEventMetadata* dst_metadata =
      dst_plane.GetOrCreateEventMetadata(event.Name());
  if (dst_metadata->display_name().empty() && event.HasDisplayName()) {
    dst_metadata->set_display_name(std::string(event.DisplayName()));
  }
  if (dst_metadata->metadata().empty() &&
      !event.metadata()->metadata().empty()) {
    dst_metadata->set_metadata(event.metadata()->metadata());
  }
  if (dst_metadata->stats().empty()) {
    XStatsBuilder<XEventMetadata> metadata_stats(dst_metadata, &dst_plane);
    event.Metadata().ForEachStat([&](const XStatVisitor& stat) {
      metadata_stats.AddStat(*dst_plane.GetOrCreateStatMetadata(stat.Name()),
                             stat.RawStat(), src_plane);
    });
  }
  XEventBuilder dst_event = dst_line.AddEvent(*dst_metadata);
  if (event.IsAggregatedEvent()) {
    dst_event.SetNumOccurrences(event.NumOccurrences());
  } else {
    dst_event.SetOffsetPs(
        RebaseOffsetPs(event.OffsetPs(), src_line_ns, dst_line.TimestampNs()));
  }
  dst_event.SetDurationPs(event.DurationPs());
  event.ForEachStat([&](const XStatVisitor& stat) {
    dst_event.AddStat(*dst_plane.GetOrCreateStatMetadata(stat.Name()),
                      stat.RawStat(), src_plane);
  });
}

}  // namespace

int64_t HtvProfileStartNs(const XSpace& space) {
  const XPlane* task_env =
      tsl::profiler::FindPlaneWithName(space, tsl::profiler::kTaskEnvPlaneName);
  if (task_env == nullptr) return 0;
  const XPlaneVisitor visitor(task_env, {},
                              {tsl::profiler::FindTaskEnvStatType});
  const std::optional<XStatVisitor> stat =
      visitor.GetStat(tsl::profiler::kEnvProfileStartTime);
  if (!stat.has_value()) return 0;
  return ReadPositiveInt64(stat->RawStat()).value_or(0);
}

XPlaneBuilder& HtvT0Builder::GetOrCreateOutputPlane(const XPlane& src) {
  std::unique_ptr<XPlaneBuilder>& builder = plane_builders_[src.name()];
  if (builder == nullptr) {
    XPlane* plane = space_.add_planes();
    plane->set_id(src.id());
    plane->set_name(src.name());
    builder = std::make_unique<XPlaneBuilder>(plane);
  }
  return *builder;
}

void HtvT0Builder::AddSpace(const XSpace& chunk) {
  for (const std::string& hostname : chunk.hostnames()) {
    if (!absl::c_linear_search(space_.hostnames(), hostname)) {
      space_.add_hostnames(hostname);
    }
  }
  const int64_t chunk_start_ns = HtvProfileStartNs(chunk);
  if (chunk_start_ns > 0) {
    const bool first_start = profile_start_ns_ == 0;
    profile_start_ns_ = first_start
                            ? chunk_start_ns
                            : std::min(profile_start_ns_, chunk_start_ns);
    if (first_start) {
      for (XPlane& plane : *space_.mutable_planes()) {
        for (XLine& line : *plane.mutable_lines()) {
          if (const int64_t base_ns =
                  HtvLineBaseNs(line.timestamp_ns(), profile_start_ns_);
              base_ns > 0) {
            line.set_timestamp_ns(
                ClampToInt64(absl::int128(line.timestamp_ns()) + base_ns));
          }
        }
      }
    }
  }
  const int64_t profile_start_ns =
      chunk_start_ns > 0 ? chunk_start_ns : profile_start_ns_;
  for (const XPlane& plane : chunk.planes()) {
    if (IsMacroStagesPlane(plane.name())) {
      continue;  // Derived plane; rebuilt across hosts during merging.
    }
    if (plane.name() == tsl::profiler::kTaskEnvPlaneName) {
      AddTaskEnvPlane(plane);
    } else if (tsl::profiler::IsDevicePlane(plane)) {
      AddDevicePlane(plane, profile_start_ns);
    } else if (IsHostThreadPlane(plane.name())) {
      AddHostPlane(plane);
    }
  }
}

void HtvT0Builder::AddTaskEnvPlane(const XPlane& src) {
  XPlaneBuilder& dst = GetOrCreateOutputPlane(src);
  const XPlaneVisitor visitor(&src, {}, {tsl::profiler::FindTaskEnvStatType});
  visitor.ForEachStat([&](const XStatVisitor& stat) {
    const bool is_start = stat.Type() == tsl::profiler::kEnvProfileStartTime;
    const bool is_stop = stat.Type() == tsl::profiler::kEnvProfileStopTime;
    const XStatMetadata& metadata = *dst.GetOrCreateStatMetadata(stat.Name());
    if (is_start || is_stop) {
      const std::optional<int64_t> incoming = ReadPositiveInt64(stat.RawStat());
      if (!incoming.has_value()) return;
      if (const XStat* existing = dst.GetStat(metadata); existing != nullptr) {
        if (const std::optional<int64_t> current = ReadPositiveInt64(*existing);
            current.has_value() &&
            (is_start ? *current <= *incoming : *current >= *incoming)) {
          return;
        }
      }
    }
    dst.SetOrAddStat(metadata, stat.RawStat(), src);
  });
}

void HtvT0Builder::AddDevicePlane(const XPlane& src, int64_t profile_start_ns) {
  XPlaneBuilder& dst = GetOrCreateOutputPlane(src);
  XPlaneVisitor visitor(&src);
  visitor.ForEachStat([&](const XStatVisitor& stat) {
    dst.SetOrAddStat(*dst.GetOrCreateStatMetadata(stat.Name()), stat.RawStat(),
                     src);
  });
  visitor.ForEachLine([&](const XLineVisitor& line) {
    if (line.NumEvents() == 0) return;
    if (ClassifyHtvTrackTier(src.name(), line.Name(),
                             HostThreadPinState::kUnpinned) != TRACK_TIER_T0) {
      deferred_device_lines_[src.name()].insert(line.Id());
      return;
    }
    const int64_t line_ns = AbsoluteLineNs(line, profile_start_ns);
    std::optional<XLineBuilder> dst_line;
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name().empty()) return;
      if (!dst_line.has_value()) {
        dst_line.emplace(dst.GetOrCreateLine(line.Id()));
        if (dst_line->NumEvents() == 0) {
          dst_line->SetNameIfEmpty(line.Name());
          dst_line->SetTimestampNs(line_ns);
        } else if (line_ns < dst_line->TimestampNs()) {
          MoveLineStartAndRebaseEvents(*dst_line, line_ns);
        }
      }
      CopyEvent(event, line_ns, src, dst, *dst_line);
    });
  });
}

void HtvT0Builder::AddHostPlane(const XPlane& src) {
  auto& line_ids = host_line_ids_[src.name()];
  XPlaneVisitor(&src).ForEachLine([&](const XLineVisitor& line) {
    if (line.NumEvents() == 0) return;
    if (line_ids.empty()) GetOrCreateOutputPlane(src);
    line_ids.insert(line.Id());
  });
}

void HtvT0Builder::FinishDevicePlanes() {
  for (const auto& [plane_name, line_ids] : deferred_device_lines_) {
    XPlaneBuilder& plane = *plane_builders_[plane_name];
    bool has_placeholder_id = false;
    plane.ForEachLine([&](const XLineBuilder& line) {
      if (line.Id() == kHtvPlaceholderLineId) has_placeholder_id = true;
    });
    if (has_placeholder_id) continue;
    plane.GetOrCreateLine(kHtvPlaceholderLineId)
        .SetName(absl::StrCat("+", line_ids.size(), " tracks"));
  }
}

void HtvT0Builder::FinishHostPlanes() {
  for (const auto& [plane_name, line_ids] : host_line_ids_) {
    if (line_ids.empty()) continue;
    plane_builders_[plane_name]
        ->GetOrCreateLine(kHtvPlaceholderLineId)
        .SetName(absl::StrCat("+", line_ids.size(), " threads"));
  }
}

XSpace HtvT0Builder::Finish() && {
  FinishDevicePlanes();
  FinishHostPlanes();
  tsl::profiler::SortXSpace(&space_);
  return std::move(space_);
}

}  // namespace htv
}  // namespace xprof
