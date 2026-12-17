#ifndef THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_
#define THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_

// Incremental per-host T0 builder for the Hierarchical Trace Viewer (HTV).

#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xprof {
namespace htv {

// Synthetic XLine id for per-plane "+N tracks" / "+N threads" placeholders.
// INT32_MAX stays positive in signed/unsigned 32-bit Trace Viewer ids, avoids
// UINT32_MAX sentinels, and stays disjoint from device/Linux thread ids.
inline constexpr int64_t kHtvPlaceholderLineId =
    std::numeric_limits<int32_t>::max();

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
// XSpace (Task Environment bounds, T0 device lines, and "+N tracks" /
// "+N threads" deferred placeholders). Malformed inputs are skipped.
class HtvT0Builder {
 public:
  HtvT0Builder() = default;
  HtvT0Builder(const HtvT0Builder&) = delete;
  HtvT0Builder& operator=(const HtvT0Builder&) = delete;

  // Merges one XSpace chunk by plane name and line id, making relative line
  // timestamps absolute (see `HtvLineBaseNs`).
  void AddSpace(const tensorflow::profiler::XSpace& chunk);

  // Finalizes placeholders and returns the merged T0 XSpace.
  tensorflow::profiler::XSpace Finish() &&;

 private:
  tsl::profiler::XPlaneBuilder& GetOrCreateOutputPlane(
      const tensorflow::profiler::XPlane& src);
  void AddTaskEnvPlane(const tensorflow::profiler::XPlane& src);
  void AddDevicePlane(const tensorflow::profiler::XPlane& src,
                      int64_t profile_start_ns);
  void AddHostPlane(const tensorflow::profiler::XPlane& src);
  void FinishDevicePlanes();
  void FinishHostPlanes();

  tensorflow::profiler::XSpace space_;
  absl::flat_hash_map<std::string,
                      std::unique_ptr<tsl::profiler::XPlaneBuilder>>
      plane_builders_;
  absl::flat_hash_map<std::string, absl::flat_hash_set<int64_t>>
      deferred_device_lines_;
  absl::flat_hash_map<std::string, absl::btree_set<int64_t>> host_line_ids_;
  int64_t profile_start_ns_ = 0;
};

}  // namespace htv
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_HIERARCHICAL_TRACE_VIEWER_HTV_T0_BUILDER_H_
