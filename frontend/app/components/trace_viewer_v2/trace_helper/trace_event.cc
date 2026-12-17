#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/fingerprint.h"

namespace traceviewer {

EventId GenerateEventId(absl::string_view name, Microseconds ts,
                        Microseconds dur) {
  // We use Fingerprint64 for a stable event ID because absl::HashOf
  // does not guarantee stability across different executions or binaries,
  // and we need consistency for event associations.
  const int64_t ts_ps = static_cast<int64_t>(std::round(ts * 1000000.0));
  const int64_t dur_ps = static_cast<int64_t>(std::round(dur * 1000000.0));
  char buf[512];
  if (name.size() + 44 <= sizeof(buf)) {
    std::memcpy(buf, name.data(), name.size());
    char* p = buf + name.size();
    *p++ = ':';
    p = std::to_chars(p, buf + sizeof(buf), ts_ps).ptr;
    *p++ = ':';
    p = std::to_chars(p, buf + sizeof(buf), dur_ps).ptr;
    return tsl::Fingerprint64(
        absl::string_view(buf, static_cast<size_t>(p - buf)));
  }
  return tsl::Fingerprint64(absl::StrCat(name, ":", ts_ps, ":", dur_ps));
}

uint64_t ParseFlowIdString(absl::string_view id_str) {
  if (id_str.empty()) {
    return 0;
  }
  uint64_t flow_id = 0;
  const char* const begin = id_str.data();
  const char* const end = begin + id_str.size();
  if (id_str.size() > 2 && absl::StartsWithIgnoreCase(id_str, "0x")) {
    const std::from_chars_result res =
        std::from_chars(begin + 2, end, flow_id, 16);
    if (res.ec == std::errc{} && res.ptr == end) {
      return flow_id;
    }
  } else if (id_str[0] == '0' && id_str.size() == 1) {
    return 0;
  } else if (id_str[0] >= '1' && id_str[0] <= '9') {
    const std::from_chars_result res =
        std::from_chars(begin, end, flow_id, 10);
    if (res.ec == std::errc{} && res.ptr == end) {
      return flow_id;
    }
  }
  const uint64_t fp = tsl::Fingerprint64(id_str);
  return fp != 0 ? fp : 1;
}

bool ParseProcessId(double pid, std::optional<ProcessId>& out) {
  static_assert(std::is_same_v<ProcessId, uint64_t>);
  constexpr double kTwoPow64 = 0x1p64;
  if (!std::isfinite(pid) || std::trunc(pid) != pid || pid >= kTwoPow64) {
    return false;
  }
  if (pid < 0.0) {
    out = std::nullopt;
    return true;
  }
  out = static_cast<ProcessId>(pid);
  return true;
}

}  // namespace traceviewer
