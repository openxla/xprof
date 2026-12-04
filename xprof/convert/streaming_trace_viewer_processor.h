#ifndef THIRD_PARTY_XPROF_CONVERT_STREAMING_TRACE_VIEWER_PROCESSOR_H_
#define THIRD_PARTY_XPROF_CONVERT_STREAMING_TRACE_VIEWER_PROCESSOR_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/errors.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/profile_processor.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/trace_view_options.h"
#include "xprof/convert/trace_viewer/trace_events.h"
#include "xprof/convert/trace_viewer/trace_options.h"
#include "xprof/convert/xplane_to_trace_container.h"
#include "plugin/xprof/protobuf/op_stats.pb.h"

namespace xprof {

// Ensures that all three streaming trace LevelDB cache tables exist for
// `host_name`. When any table is missing, serializes generation per primary
// SSTable path, lazily invokes `load_preprocessed_xspace` to obtain a
// preprocessed `XSpace`, and atomically publishes all three tables while
// sanitizing filesystem write errors.
absl::Status EnsureTraceEventsSstables(
    absl::string_view host_name, absl::string_view trace_events_sstable_path,
    absl::string_view trace_events_metadata_sstable_path,
    absl::string_view trace_events_prefix_trie_sstable_path,
    absl::FunctionRef<absl::StatusOr<const tensorflow::profiler::XSpace*>(
        google::protobuf::Arena* arena)>
        load_preprocessed_xspace);

// Resolves the three streaming trace LevelDB cache paths for host `host_index`
// in `session_snapshot` and ensures all three tables exist on disk. When any
// table is missing, lazily loads and preprocesses the host's XSpace via
// `GetSanitizedXSpace` and atomically publishes all three tables while
// sanitizing filesystem write errors.
absl::StatusOr<tensorflow::profiler::TraceEventsLevelDbFilePaths>
EnsureTraceEventsSstablesForHost(
    const tensorflow::profiler::SessionSnapshot& session_snapshot,
    int host_index);

// A profile processor that generates trace viewer events from XSpace data
// and supports streaming them (e.g., via LevelDB tables).
class StreamingTraceViewerProcessor : public ProfileProcessor {
 public:
  explicit StreamingTraceViewerProcessor(
      const tensorflow::profiler::ToolOptions& options)
      : options_(options) {}

  absl::Status ProcessSession(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const tensorflow::profiler::ToolOptions& options) final;

  absl::StatusOr<std::string> Map(const std::string& xspace_path) override;

  absl::StatusOr<std::string> Map(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const std::string& hostname,
      const tensorflow::profiler::XSpace& xspace) override;

  absl::Status Reduce(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const std::vector<std::string>& map_output_files) override;

  bool ShouldUseWorkerService(
      const tensorflow::profiler::SessionSnapshot& session_snapshot,
      const tensorflow::profiler::ToolOptions& options) const override {
    return session_snapshot.XSpaceSize() > 1;
  }

 private:
  absl::Status SerializeAndSetOutput(
      const tensorflow::profiler::TraceEventsContainer& merged_trace_container,
      const tensorflow::profiler::TraceViewOption& trace_option,
      const tensorflow::profiler::TraceOptions& profiler_trace_options,
      absl::string_view session_id);

  tensorflow::profiler::ToolOptions options_;
};

}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_STREAMING_TRACE_VIEWER_PROCESSOR_H_
