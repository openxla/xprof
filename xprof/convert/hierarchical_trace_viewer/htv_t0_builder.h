#ifndef THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_
#define THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_

// Incremental per-host T0 builder for the Hierarchical Trace Viewer (HTV).

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/numeric/int128.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xprof {
namespace htv {

// Host event stats emitted by RL stage annotations. An event is an explicit RL
// stage event if it has both a non-empty `stage` and a numeric `rl_step`. When
// a host has no explicit RL stage events, `StepTraceAnnotation` roots
// (`sampler`, `train`, `sync_sampler_weights`) serve as a fallback if they form
// an RL loop (`sync_sampler_weights`, or both `sampler` and `train`).
inline constexpr absl::string_view kStageStatName = "stage";
inline constexpr absl::string_view kRlStepStatName = "rl_step";
inline constexpr absl::string_view kRlRoleStatName = "rl_role";
inline constexpr absl::string_view kRlPlacementStatName = "rl_placement";

// Synthetic XLine id for per-plane "+N tracks" / "+N threads" placeholders.
// INT32_MAX stays positive in signed/unsigned 32-bit Trace Viewer ids, avoids
// UINT32_MAX sentinels, and stays disjoint from device/Linux thread ids.
inline constexpr int64_t kHtvPlaceholderLineId =
    std::numeric_limits<int32_t>::max();

// Structural classification of a host inferred by `HtvT0Builder`, chosen in
// strict precedence order:
// 1. Any `/device:TPU:*` plane -> `kTpuWorker`.
// 2. Any `/device:GPU:*` plane -> `kUnknown` (non-TPU accelerator worker).
// 3. Any RL stage event or `/host:python-tracer*` plane -> `kCoordinator`.
//    In Pathways TPU RL clusters, the Python head process is the coordinator
//    while TPU workers carry `/device:TPU:*` and Pathways clients are C++
//    processes; downstream RL grouping gates on RL stages or TPU roles, so
//    standalone CPU-only traces with a python tracer remain ungrouped.
// 4. Any `/device:CUSTOM:Megascale Trace` plane -> `kPathwaysClient`.
// 5. Otherwise -> `kUnknown`.
enum class HtvHostKind {
  kUnknown,
  kTpuWorker,
  kCoordinator,
  kPathwaysClient,
};

// One RL stage span extracted from a host-thread event.
struct HtvStageEvent {
  // Offset in picoseconds relative to the enclosing
  // `HtvStageLine::timestamp_ns`. Clamped to `[INT64_MIN, INT64_MAX]` if chunk
  // timestamps are far apart.
  int64_t offset_ps = 0;
  int64_t duration_ps = 0;
  std::string stage;
  int64_t rl_step = 0;
  std::string role;
};

// One host thread's extracted RL stage events, keyed by `(plane_name, line_id)`
// so consumers can correlate it directly with the matching pinned T1 line.
struct HtvStageLine {
  std::string plane_name;
  int64_t line_id = 0;
  std::string name;
  // Earliest absolute epoch timestamp (ns) seen for this thread across all
  // chunks; matches the pinned T1 `XLine::timestamp_ns` in
  // `HtvT0Result::space`.
  int64_t timestamp_ns = 0;
  // Stage events sorted by absolute start time with offsets relative to
  // `timestamp_ns`.
  std::vector<HtvStageEvent> events;
};

// Typed RL metadata extracted across all chunks of one host.
struct HtvRlSummary {
  HtvHostKind host_kind = HtvHostKind::kUnknown;
  // Last non-empty `rl_placement` stat value seen across all chunks, or empty.
  std::string rl_placement;
  // Stage-bearing host lines, sorted by `(plane_name, line_id)`.
  std::vector<HtvStageLine> stage_lines;
};

// Condensed T0 trace and typed RL metadata returned by
// `HtvT0Builder::Finish()`.
struct HtvT0Result {
  tensorflow::profiler::XSpace space;
  HtvRlSummary rl_summary;
};

// Groups `summary.stage_lines` by host plane name into sorted, deduplicated
// pinned line IDs.
absl::flat_hash_map<std::string, std::vector<int64_t>> PinnedLineIdsByPlane(
    const HtvRlSummary& summary);

// Returns the `profile_start_time` stat of the Task Environment plane of
// `space` in nanoseconds since the epoch, or 0 if absent or invalid.
int64_t HtvProfileStartNs(const tensorflow::profiler::XSpace& space);

// Returns the base offset (ns) to add to `line_timestamp_ns` so it becomes an
// absolute Unix epoch timestamp. Profilers normalize line timestamps to small
// offsets from `profile_start_ns` (~1.7e18 ns), while unnormalized timestamps
// are already epoch values near `profile_start_ns`. Values below
// `profile_start_ns / 2` are treated as normalized; a relative offset at or
// above `profile_start_ns / 2` (~27 years for current epoch times) is treated
// as already absolute and left unshifted.
inline int64_t HtvLineBaseNs(int64_t line_timestamp_ns,
                             int64_t profile_start_ns) {
  return profile_start_ns > 0 && line_timestamp_ns < profile_start_ns / 2
             ? profile_start_ns
             : 0;
}

// Incrementally condenses streamed XSpace chunks of one host into a compact T0
// XSpace (Task Environment bounds, T0 device lines, pinned host threads, and
// "+N tracks" / "+N threads" deferred placeholders) plus typed RL host summary
// metadata. Malformed inputs are skipped.
class HtvT0Builder {
 public:
  HtvT0Builder() = default;
  HtvT0Builder(const HtvT0Builder&) = delete;
  HtvT0Builder& operator=(const HtvT0Builder&) = delete;

  // Merges one XSpace chunk by plane name and line id, making relative line
  // timestamps absolute (see `HtvLineBaseNs`).
  void AddSpace(const tensorflow::profiler::XSpace& chunk);

  // Finalizes placeholders and returns the merged T0 XSpace and typed metadata.
  HtvT0Result Finish() &&;

 private:
  struct RawStageEvent {
    int64_t line_timestamp_ns = 0;
    HtvStageEvent event;

    absl::int128 StartPs() const {
      return absl::int128(line_timestamp_ns) * 1000 + event.offset_ps;
    }
    absl::int128 EndPs() const { return StartPs() + event.duration_ps; }
  };

  struct HostLineState {
    std::string name;
    int64_t timestamp_ns = 0;
    // Raw line timestamps seen before Task Environment arrived
    // (`profile_start_ns_ == 0`). Folded into `timestamp_ns` and cleared once
    // `ShiftBufferedLinesToEpoch()` runs.
    std::vector<int64_t> pre_task_env_timestamps_ns;
    std::vector<RawStageEvent> stage_events;
    // Candidate fallback `StepTraceAnnotation` roots buffered until Finish() so
    // they activate only when no explicit RL stages exist and the host shows
    // an RL loop.
    std::vector<RawStageEvent> fallback_stage_events;
  };

  tsl::profiler::XPlaneBuilder& GetOrCreateOutputPlane(
      const tensorflow::profiler::XPlane& src);
  void AddTaskEnvPlane(const tensorflow::profiler::XPlane& src);
  void AddDevicePlane(const tensorflow::profiler::XPlane& src,
                      int64_t profile_start_ns);
  void AddHostPlane(const tensorflow::profiler::XPlane& src,
                    int64_t profile_start_ns);
  static void SortRawStageEvents(std::vector<RawStageEvent>& events);
  static std::vector<RawStageEvent> MergeFallbackStagesByRlStep(
      std::vector<RawStageEvent> events,
      const std::vector<absl::int128>& boundaries);
  static HtvStageLine TakeStageLine(absl::string_view plane_name,
                                    int64_t line_id, HostLineState state);
  std::optional<std::vector<absl::int128>> CollectFallbackRlStepBoundaries()
      const;
  void PromoteFallbackStagesIfNeeded();
  HtvHostKind ClassifyHostKind() const;
  void ShiftBufferedLinesToEpoch();
  void FinishDevicePlanes();
  void FinishHostPlanes(HtvT0Result& result);

  tensorflow::profiler::XSpace space_;
  absl::flat_hash_map<std::string,
                      std::unique_ptr<tsl::profiler::XPlaneBuilder>>
      plane_builders_;
  absl::flat_hash_map<std::string, absl::flat_hash_set<int64_t>>
      deferred_device_lines_;
  absl::btree_map<std::string, absl::btree_map<int64_t, HostLineState>>
      host_lines_;
  int64_t profile_start_ns_ = 0;
  std::string rl_placement_;
  bool has_tpu_plane_ = false;
  bool has_gpu_plane_ = false;
  bool has_megascale_plane_ = false;
  bool has_coordinator_signal_ = false;
  bool has_explicit_rl_stages_ = false;
};

}  // namespace htv
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_
