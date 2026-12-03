/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/xplane_to_hlo.h"

#include <optional>
#include <string>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "google/protobuf/arena.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/file_system_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/utils/hlo_proto_map.h"

namespace tensorflow {
namespace profiler {

namespace {

using tsl::profiler::ProfilerJoinPath;

constexpr char kNoModuleIdentifier[] = "NO_MODULE";
constexpr char kHloProtoSuffix[] = ".hlo_proto.pb";

absl::Status WriteHloProtoFile(const SessionSnapshot& session_snapshot,
                               absl::string_view module_name,
                               const xla::HloProto& hlo_proto) {
  std::string file_name =
      ProfilerJoinPath(session_snapshot.GetSessionRunDir(),
                       absl::StrCat(module_name, kHloProtoSuffix));
  return xprof::SanitizeFilesystemStatus(
      xprof::WriteBinaryProto(file_name, hlo_proto),
      "Failed to write HLO proto file.");
}

absl::StatusOr<std::vector<std::string>> GetHloProtoDirFiles(
    const SessionSnapshot& session_snapshot) {
  std::vector<std::string> files;
  absl::Status status = tsl::Env::Default()->GetChildren(
      std::string(session_snapshot.GetSessionRunDir()), &files);
  if (!status.ok()) {
    return xprof::SanitizeFilesystemStatus(
        status, "HLO proto directory not found.",
        "Failed to list HLO proto directory.");
  }
  return files;
}

// Extracts and deduplicates the HLO protos from all the XSpaces.
// Stores the HLO protos as files in the same directory as the xspace files.
absl::StatusOr<bool> GetHloProtoFromMultiXSpaceAndSaveToFile(
    const SessionSnapshot& session_snapshot) {
  // Get all HLO protos from XSpaces and deduplicate.
  HloProtoMap hlo_proto_map;
  for (int i = 0; i < session_snapshot.XSpaceSize(); i++) {
    google::protobuf::Arena arena;
    TF_ASSIGN_OR_RETURN(XSpace * xspace,
                        GetSanitizedXSpace(session_snapshot, i, &arena));
    hlo_proto_map.AddHloProtosFromXSpace(*xspace);
  }

  std::vector<absl::string_view> module_list = hlo_proto_map.GetModuleList();
  // Skip unsafe module names so untrusted XSpace metadata cannot write outside
  // the session run directory, while preserving valid sibling HLO modules and
  // non-HLO tools.
  std::vector<absl::string_view> safe_module_list;
  safe_module_list.reserve(module_list.size());
  for (const absl::string_view module_name : module_list) {
    if (!xprof::IsSafeFilenameComponent(module_name)) {
      LOG(WARNING) << "Skipping unsafe HLO module name during export: "
                   << absl::CEscape(module_name);
      continue;
    }
    safe_module_list.push_back(module_name);
  }

  // Write an empty identifier if there is no valid HLO module.
  if (safe_module_list.empty()) {
    xla::HloProto empty_hlo;
    TF_RETURN_IF_ERROR(
        WriteHloProtoFile(session_snapshot, kNoModuleIdentifier, empty_hlo));
    // The profile does not have HLO proto.
    return false;
  }

  // Save HLO protos to session run directory.
  for (const absl::string_view module_name : safe_module_list) {
    absl::StatusOr<const xla::HloProto*> hlo_proto =
        hlo_proto_map.GetHloProtoByModuleName(module_name);
    if (!hlo_proto.ok()) {
      return absl::InternalError(hlo_proto.status().message());
    }
    TF_RETURN_IF_ERROR(
        WriteHloProtoFile(session_snapshot, module_name, **hlo_proto));
  }

  // The profile has HLO proto.
  return true;
}

}  // namespace

absl::StatusOr<xla::HloProto> GetHloProtoByModuleName(
    const SessionSnapshot& session_snapshot, absl::string_view module_name) {
  if (!xprof::IsSafeFilenameComponent(module_name)) {
    return absl::InvalidArgumentError("Invalid HLO module name.");
  }
  std::string file_name =
      ProfilerJoinPath(session_snapshot.GetSessionRunDir(),
                       absl::StrCat(module_name, kHloProtoSuffix));
  xla::HloProto hlo_proto;
  absl::Status status = xprof::ReadBinaryProto(file_name, &hlo_proto);
  if (!status.ok()) {
    // Keep the `.hlo_proto.pb` suffix only on NotFound so CLI callers can
    // classify missing HLO protos without misclassifying read/parse failures.
    return xprof::SanitizeFilesystemStatus(
        status,
        absl::StrCat("HLO proto file ", module_name, kHloProtoSuffix,
                     " not found."),
        absl::StrCat("Failed to read HLO proto for module ", module_name, "."));
  }
  return hlo_proto;
}

absl::StatusOr<xla::HloProto> GetHloProtoByNodeName(
    const SessionSnapshot& session_snapshot, absl::string_view node_name) {
  TF_ASSIGN_OR_RETURN(std::vector<std::string> files,
                      GetHloProtoDirFiles(session_snapshot));

  for (absl::string_view module_name : files) {
    if (!absl::ConsumeSuffix(&module_name, kHloProtoSuffix)) {
      continue;
    }
    absl::StatusOr<xla::HloProto> hlo_proto_or =
        GetHloProtoByModuleName(session_snapshot, module_name);
    if (!hlo_proto_or.ok()) continue;
    const xla::HloProto& hlo_proto = *hlo_proto_or;
    if (!hlo_proto.has_hlo_module()) continue;
    for (const xla::HloComputationProto& computation :
         hlo_proto.hlo_module().computations()) {
      for (const xla::HloInstructionProto& instruction :
           computation.instructions()) {
        if (instruction.name() == node_name) {
          return hlo_proto_or;
        }
      }
    }
  }
  return absl::NotFoundError(absl::StrCat(
      "HLO proto file containing node name ", node_name, " not found."));
}

absl::StatusOr<xla::HloProto> GetHloProtoByProgramId(
    const SessionSnapshot& session_snapshot, absl::string_view program_id_str) {
  TF_ASSIGN_OR_RETURN(std::vector<std::string> files,
                      GetHloProtoDirFiles(session_snapshot));

  std::string target_module_name = "";

  for (const std::string& file : files) {
    absl::string_view module_name = file;
    if (!absl::ConsumeSuffix(&module_name, kHloProtoSuffix)) {
      continue;
    }

    // Fuzzy search: Check if the module name contains the program_id string.
    if (absl::StrContains(module_name, program_id_str)) {
      // Assuming the first match is the desired one.
      target_module_name = std::string(module_name);
      break;
    }
  }

  if (target_module_name.empty()) {
    return absl::NotFoundError(
        absl::StrCat("HLO proto file containing program ID ", program_id_str,
                     " not found."));
  }

  return GetHloProtoByModuleName(session_snapshot, target_module_name);
}

// TODO(b/471848690): Revisit and consolidate the hlo proto processing logic.
absl::StatusOr<xla::HloProto> GetHloProtoByOptions(
    const SessionSnapshot& session_snapshot, const ToolOptions& options) {
  std::optional<std::string> hlo_module_name =
      GetParam<std::string>(options, tensorflow::profiler::kModuleNameOption);
  std::optional<std::string> program_id =
      GetParam<std::string>(options, tensorflow::profiler::kProgramIdOption);

  if (hlo_module_name.has_value() && !hlo_module_name->empty()) {
    return GetHloProtoByModuleName(session_snapshot, *hlo_module_name);
  } else if (program_id.has_value() && !program_id->empty()) {
    return GetHloProtoByProgramId(session_snapshot, *program_id);
  } else {
    return absl::InvalidArgumentError("Can not load hlo proto from options.");
  }
}

absl::StatusOr<bool> ConvertMultiXSpaceToHloProto(
    const SessionSnapshot& session_snapshot) {
  // Gets all the files in session run directory.
  // TODO(profiler): Move this glob to SessionSnapshot and build a map from file
  // type to file paths.
  TF_ASSIGN_OR_RETURN(std::vector<std::string> results,
                      GetHloProtoDirFiles(session_snapshot));

  // If the profiler finds a filename with hlo proto suffix, this means HLO
  // proto was already generated previously.
  for (const std::string& path : results) {
    if (absl::EndsWith(path, kHloProtoSuffix)) {
      if (absl::EndsWith(path,
                         absl::StrCat(kNoModuleIdentifier, kHloProtoSuffix))) {
        return false;
      } else {
        return true;
      }
    }
  }

  // Generate HLO proto.
  // TODO(jiesun): Maybe generate a tag file at profile collection time, so
  // don't need to read XSpace files for checking whether HLO proto exists or
  // not.
  return GetHloProtoFromMultiXSpaceAndSaveToFile(session_snapshot);
}

}  // namespace profiler
}  // namespace tensorflow
