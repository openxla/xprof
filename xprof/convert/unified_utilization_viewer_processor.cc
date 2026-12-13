/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xprof/convert/unified_utilization_viewer_processor.h"

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "google/protobuf/arena.h"
#include "xprof/convert/preprocess_single_host_xplane.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xplane_to_utilization_viewer.h"

namespace xprof {

absl::Status UnifiedUtilizationViewerProcessor::ProcessSession(
    const XprofSessionSnapshot& session_snapshot,
    const tensorflow::profiler::ToolOptions& options) {
  // TODO(b/537521030): Support multiple hosts properly if needed,
  // or unify the data aggregation logic across environments here.
  // For now, process the first host's XSpace to establish the structure.
  if (session_snapshot.XSpaceSize() == 0) {
    return absl::NotFoundError("No XSpace found in the session.");
  }

  google::protobuf::Arena arena;
  absl::StatusOr<tensorflow::profiler::XSpace*> xspace =
      session_snapshot.GetXSpace(0, &arena);
  if (!xspace.ok()) {
    return xspace.status();
  }

  tensorflow::profiler::XSpace* target_xspace = *xspace;
  // Only copy when GetXSpace returns a shared, preloaded XSpace not owned by
  // our local arena. File-backed sessions allocate a fresh XSpace on `arena`,
  // so skipping the copy avoids a full deep copy while preserving thread safety
  // for preloaded snapshots.
  if (target_xspace->GetArena() != &arena) {
    target_xspace =
        google::protobuf::Arena::Create<tensorflow::profiler::XSpace>(&arena);
    target_xspace->CopyFrom(**xspace);
  }

  // Preprocess single host XSpace (step grouping & derived timeline).
  tensorflow::profiler::PreprocessSingleHostXSpace(
      target_xspace, /*step_grouping=*/true, /*derived_timeline=*/true);

  absl::StatusOr<std::string> json_output =
      ConvertXSpaceToUtilizationViewer(*target_xspace);
  if (!json_output.ok()) {
    return json_output.status();
  }

  SetOutput(*std::move(json_output), "application/json");
  return absl::OkStatus();
}

}  // namespace xprof
