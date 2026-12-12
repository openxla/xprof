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

#include "xprof/convert/unified_graph_viewer_processor.h"

#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/statusor.h"
#include "xprof/convert/hlo_proto_to_graph_view.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xplane_to_hlo.h"
#include "xprof/utils/custom_call_utils.h"
#include "xprof/utils/hlo_module_utils.h"
#include "xprof/utils/hlo_proto_to_module.h"

namespace xprof {
namespace {

using ::tensorflow::profiler::ConvertHloProtoToGraph;
using ::tensorflow::profiler::ConvertHloProtoToModule;
using ::tensorflow::profiler::ConvertHloProtoToStringView;
using ::tensorflow::profiler::FindInstruction;
using ::tensorflow::profiler::GetAdjacentNodes;
using ::tensorflow::profiler::GraphViewerParams;
using ::tensorflow::profiler::kAdjacentNodes;
using ::tensorflow::profiler::kCustomCallGraphTypeName;
using ::tensorflow::profiler::kGraphStyles;
using ::tensorflow::profiler::kGraphTypeName;
using ::tensorflow::profiler::kJsonTypeName;
using ::tensorflow::profiler::kMeGraphTypeName;
using ::tensorflow::profiler::kProtoTypeName;
using ::tensorflow::profiler::ParseGraphViewerParams;
using ::tensorflow::profiler::ToolOptions;

absl::StatusOr<xla::HloProto> GetHloProto(
    const tensorflow::profiler::SessionSnapshot& session_snapshot,
    const tensorflow::profiler::ToolOptions& options) {
  absl::StatusOr<xla::HloProto> hlo_proto =
      tensorflow::profiler::GetHloProtoByOptions(session_snapshot, options);
  if (hlo_proto.ok()) return hlo_proto;

  // Fallback: If module not found/provided, try searching by node name.
  absl::StatusOr<GraphViewerParams> params = ParseGraphViewerParams(options);
  if (params.ok() && !params->node_name.empty()) {
    hlo_proto = tensorflow::profiler::GetHloProtoByNodeName(session_snapshot,
                                                            params->node_name);
  }
  return hlo_proto;
}

}  // namespace
absl::StatusOr<std::string> ConvertHloProtoToGraphViewer(
    const xla::HloProto& hlo_proto, const ToolOptions& options) {
  TF_ASSIGN_OR_RETURN(GraphViewerParams params,
                      ParseGraphViewerParams(options));
  if (params.type == kGraphTypeName) {
    return ConvertHloProtoToGraph(hlo_proto, params.node_name,
                                  params.graph_width, params.render_options,
                                  params.format);
  } else if (params.type == kCustomCallGraphTypeName) {
    TF_ASSIGN_OR_RETURN(std::unique_ptr<xla::HloModule> hlo_module,
                        ConvertHloProtoToModule(hlo_proto));
    const xla::HloInstruction* hlo_instruction =
        FindInstruction(*hlo_module, params.node_name);
    if (hlo_instruction == nullptr) {
      return absl::InvalidArgumentError("Hlo Instruction not found.");
    }
    return GetCustomCallText(*hlo_instruction);
  } else if (params.type == kAdjacentNodes) {
    return GetAdjacentNodes(hlo_proto, params.node_name);
  } else if (params.type == kMeGraphTypeName) {
    return tensorflow::profiler::ConvertHloProtoToMeGraph(
        hlo_proto, params.node_name, params.graph_width);
  } else if (params.type == kGraphStyles) {
    return tensorflow::profiler::GetNodeStyles();
  } else {
    // All other types are string view types
    return ConvertHloProtoToStringView(hlo_proto, params.type, params.verbose,
                                       params.show_metadata);
  }
}

absl::Status UnifiedGraphViewerProcessor::ProcessSession(
    const XprofSessionSnapshot& session_snapshot,
    const tensorflow::profiler::ToolOptions& options) {
  const tensorflow::profiler::SessionSnapshot* profiler_session_snapshot =
      dynamic_cast<const tensorflow::profiler::SessionSnapshot*>(
          &session_snapshot);
  if (!profiler_session_snapshot) {
    return absl::InvalidArgumentError(
        "session_snapshot is not a tensorflow::profiler::SessionSnapshot");
  }

  // Get HLO Proto.
  std::optional<std::string> options_type =
      ::tensorflow::profiler::GetParam<std::string>(options, "type");
  if (options_type == ::tensorflow::profiler::kGraphStyles) {
    return ProcessHlo(session_snapshot, xla::HloProto(), options);
  }

  TF_ASSIGN_OR_RETURN(xla::HloProto hlo_proto,
                      GetHloProto(*profiler_session_snapshot, options));

  return ProcessHlo(session_snapshot, hlo_proto, options);
}

absl::Status UnifiedGraphViewerProcessor::ProcessHlo(
    const XprofSessionSnapshot& /*session_snapshot*/,
    const xla::HloProto& hlo_proto,
    const tensorflow::profiler::ToolOptions& options) {
  TF_ASSIGN_OR_RETURN(std::string data,
                      ConvertHloProtoToGraphViewer(hlo_proto, options));
  std::optional<std::string> type =
      ::tensorflow::profiler::GetParam<std::string>(options, "type");
  std::optional<std::string> format =
      ::tensorflow::profiler::GetParam<std::string>(options, "format");
  if (type == kGraphTypeName && format.has_value() && *format == "html") {
    SetOutput(data, "text/html");
  } else if (type == kAdjacentNodes || type == kMeGraphTypeName ||
             type == kGraphStyles || type == kJsonTypeName) {
    SetOutput(data, "application/json");
  } else if (type == kProtoTypeName) {
    SetOutput(data, "application/octet-stream");
  } else {
    SetOutput(data, "text/plain");
  }
  return absl::OkStatus();
}

}  // namespace xprof
