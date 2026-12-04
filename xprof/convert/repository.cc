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

#include "xprof/convert/repository.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "google/protobuf/arena.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/records/record_reader.h"
#include "riegeli/records/skipped_region.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/file_system_utils.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/utils/xplane_hlo_fixer.h"

namespace tensorflow {
namespace profiler {
namespace {

static auto* kHostDataSuffixes =
    new std::vector<std::pair<StoredDataType, const char*>>(
        {{StoredDataType::DCN_COLLECTIVE_STATS, ".dcn_collective_stats.pb"},
         {StoredDataType::OP_STATS, ".op_stats_v2.pb"},
         {StoredDataType::FLAT_OP_STATS, ".flat_op_stats_v2.pb"},
         {StoredDataType::SMART_SUGGESTION, ".smart_suggestion.pb"},
         {StoredDataType::TRACE_EVENTS_METADATA_LEVELDB, ".metadata.SSTABLE"},
         {StoredDataType::TRACE_EVENTS_PREFIX_TRIE_LEVELDB, ".trie.SSTABLE"},
         {StoredDataType::TRACE_LEVELDB, ".SSTABLE"},
         {StoredDataType::RIEGELI_XSPACE, ".xplane.riegeli"},
         {StoredDataType::LLO_XPLANE, ".llo_xplane.pb"}});

}  // namespace

std::string SessionSnapshot::GetHostnameByPath(absl::string_view xspace_path) {
  absl::string_view file_name = tsl::io::Basename(xspace_path);
  // Priority-ordered list of suffixes to strip. Compound suffixes must come
  // before their individual components (e.g., ".xplane.pb" before ".pb").
  static constexpr absl::string_view kSuffixes[] = {".xplane.pb",
                                                    ".xplane.riegeli"};
  for (absl::string_view suffix : kSuffixes) {
    if (absl::ConsumeSuffix(&file_name, suffix)) break;
  }
  return std::string(file_name);
}

absl::StatusOr<SessionSnapshot> SessionSnapshot::Create(
    std::vector<std::string> xspace_paths,
    std::optional<std::vector<std::unique_ptr<XSpace>>> xspaces) {
  if (xspace_paths.empty()) {
    return absl::InvalidArgumentError("Can not find XSpace path.");
  }

  if (xspaces.has_value()) {
    if (xspaces->size() != xspace_paths.size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("The size of the XSpace paths: ", xspace_paths.size(),
                       " is not equal ",
                       "to the size of the XSpace proto: ", xspaces->size()));
    }
    for (size_t i = 0; i < xspace_paths.size(); ++i) {
      auto host_name = GetHostnameByPath(xspace_paths.at(i));
      if (xspaces->at(i)->hostnames_size() > 0 && !host_name.empty() &&
          !IsHostlessXSpaceBasename(tsl::io::Basename(xspace_paths.at(i)))) {
        if (!absl::StrContains(host_name, xspaces->at(i)->hostnames(0))) {
          return absl::InvalidArgumentError(absl::StrCat(
              "The hostname of xspace path and preloaded xpace don't match at "
              "index: ",
              i, ". \nThe host name of xpace path is ", host_name,
              " but the host name of preloaded xpace is ",
              xspaces->at(i)->hostnames(0), "."));
        }
      }
    }
  }

  return SessionSnapshot(std::move(xspace_paths), std::move(xspaces));
}

absl::StatusOr<XSpace*> SessionSnapshot::GetXSpaceFromRiegeli(
    absl::string_view path, google::protobuf::Arena* arena) const {
  std::string contents;
  TF_RETURN_IF_ERROR(
      tsl::ReadFileToString(tsl::Env::Default(), path, &contents));

  riegeli::RecordReaderBase::Options reader_options;
  reader_options.set_recovery([](const riegeli::SkippedRegion&,
                                 riegeli::RecordReaderBase&) { return true; });

  riegeli::RecordReader<riegeli::StringReader<>> reader{
      riegeli::StringReader<>(std::move(contents)), reader_options};
  XSpace* merged_xspace = google::protobuf::Arena::Create<XSpace>(arena);
  XSpace current_record;
  bool is_first_record = true;
  while (reader.ReadRecord(current_record)) {
    if (is_first_record) {
      merged_xspace->Swap(&current_record);
      is_first_record = false;
    } else {
      auto chunk_up = std::make_unique<XSpace>();
      chunk_up->Swap(&current_record);
      ::tsl::profiler::MergeXSpace(std::move(chunk_up), merged_xspace);
    }
    current_record.Clear();
  }
  if (!reader.Close()) return reader.status();
  xprof::FixHloMetadataInXSpace(merged_xspace);
  return merged_xspace;
}

absl::StatusOr<XSpace*> SessionSnapshot::GetXSpace(size_t index,
                                                   google::protobuf::Arena* arena) const {
  if (index >= xspace_paths_.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Can not get the ", index, "th XSpace. The total number of XSpace is ",
        xspace_paths_.size()));
  }

  // Return the pre-loaded XSpace proto.
  if (xspaces_.has_value()) {
    if (xspaces_->at(index) == nullptr) {
      return absl::InternalError("Preloaded XSpace is null");
    }
    return xspaces_->at(index).get();
  }

  // Return the XSpace proto from file.
  const std::string& path = xspace_paths_.at(index);
  absl::string_view basename = tsl::io::Basename(path);
  if (absl::EndsWith(basename, ".xplane.riegeli") ||
      (IsHostlessXSpaceBasename(basename) &&
       absl::EndsWith(basename, ".riegeli"))) {
    return GetXSpaceFromRiegeli(path, arena);
  }

  XSpace* xspace_from_file = google::protobuf::Arena::Create<XSpace>(arena);
  TF_RETURN_IF_ERROR(xprof::ReadBinaryProto(path, xspace_from_file));
  xprof::FixHloMetadataInXSpace(xspace_from_file);
  return xspace_from_file;
}

absl::StatusOr<XSpace*> SessionSnapshot::GetXSpaceByName(
    absl::string_view name, google::protobuf::Arena* arena) const {
  if (auto it = hostname_map_.find(name); it != hostname_map_.end()) {
    return GetXSpace(it->second, arena);
  }

  return absl::InvalidArgumentError(
      absl::StrCat("Can not find the XSpace by name: ", name,
                   ". The total number of XSpace is ", xspace_paths_.size()));
}

std::string SessionSnapshot::GetHostname(size_t index) const {
  return GetHostnameByPath(xspace_paths_.at(index));
}

std::string SessionSnapshot::ResolveHostName(absl::string_view hostname) const {
  if (hostname == kDefaultHostIdentifier && !HasHost(hostname)) {
    for (size_t i = 0; i < xspace_paths_.size(); ++i) {
      if (IsHostlessXSpaceBasename(tsl::io::Basename(xspace_paths_[i]))) {
        return GetHostname(i);
      }
    }
  }
  return std::string(hostname);
}

std::optional<std::string> SessionSnapshot::GetFilePath(
    absl::string_view toolname, absl::string_view hostname) const {
  if (!has_accessible_run_dir_) return std::nullopt;
  std::optional<std::string> file_name = std::nullopt;
  if (toolname == "trace_viewer@")
    file_name = MakeHostDataFilePath(StoredDataType::TRACE_LEVELDB, hostname);
  return file_name;
}

std::optional<std::string> SessionSnapshot::MakeHostDataFilePath(
    const StoredDataType data_type, absl::string_view host) const {
  if (!has_accessible_run_dir_) return std::nullopt;
  auto filename = GetHostDataFileName(data_type, std::string(host));
  if (!filename.ok()) return std::nullopt;
  return tsl::io::JoinPath(session_run_dir_, *filename);
}

absl::StatusOr<std::string> SessionSnapshot::GetHostDataFileName(
    const StoredDataType data_type, absl::string_view host) const {
  for (const auto& format : *kHostDataSuffixes) {
    if (data_type == format.first) return absl::StrCat(host, format.second);
  }
  return absl::InternalError(&"Unknown StoredDataType: "[data_type]);
}

absl::StatusOr<std::optional<std::string>> SessionSnapshot::GetHostDataFilePath(
    const StoredDataType data_type, const std::string host) const {
  // Gets all the files in session run directory.
  std::vector<std::string> results;
  TF_RETURN_IF_ERROR(::tsl::Env::Default()->GetChildren(
      std::string(GetSessionRunDir()), &results));

  TF_ASSIGN_OR_RETURN(std::string filename,
                      GetHostDataFileName(data_type, host));

  for (const std::string& path : results) {
    if (tsl::io::Basename(path) == filename) {
      return ::tsl::profiler::ProfilerJoinPath(GetSessionRunDir(), filename);
    }
  }

  return std::nullopt;
}

absl::StatusOr<std::pair<bool, std::string>> SessionSnapshot::HasCacheFile(
    const StoredDataType data_type) const {
  std::optional<std::string> filepath;
  TF_ASSIGN_OR_RETURN(filepath,
                      GetHostDataFilePath(data_type, kAllHostsIdentifier));
  if (filepath) {
    // cache file is present and file contains data_type events
    return std::pair<bool, std::string>(true, filepath.value());
  }

  TF_ASSIGN_OR_RETURN(filepath,
                      GetHostDataFilePath(data_type, kNoHostIdentifier));
  if (filepath) {
    // cache file is present but file contains no data_type events
    return std::pair<bool, std::string>(true, std::string());
  }

  // no cache file present
  return std::pair<bool, std::string>(false, std::string());
}

absl::Status SessionSnapshot::ClearCacheFiles() const {
  if (!has_accessible_run_dir_) return absl::OkStatus();

  // Delete all the cache files in session run directory for all cache types
  std::vector<std::string> results;
  TF_RETURN_IF_ERROR(::tsl::Env::Default()->GetChildren(
      std::string(GetSessionRunDir()), &results));

  std::stable_partition(
      results.begin(), results.end(), [](const std::string& path) {
        return absl::EndsWith(path, ".SSTABLE") &&
               !absl::EndsWith(path, ".metadata.SSTABLE") &&
               !absl::EndsWith(path, ".trie.SSTABLE");
      });

  for (const std::string& path : results) {
    std::string file_path = tsl::io::JoinPath(GetSessionRunDir(), path);
    for (const auto& format : *kHostDataSuffixes) {
      if (format.first == StoredDataType::RIEGELI_XSPACE) continue;
      if (absl::EndsWith(path, format.second)) {
        absl::Status status = tsl::Env::Default()->DeleteFile(file_path);
        if (!status.ok() && !absl::IsNotFound(status)) {
          return status;
        }
        break;
      }
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<XSpace* absl_nonnull> GetSanitizedXSpace(
    const xprof::XprofSessionSnapshot& session_snapshot, size_t index,
    google::protobuf::Arena* absl_nonnull arena) {
  absl::StatusOr<XSpace* absl_nonnull> xspace =
      session_snapshot.GetXSpace(index, arena);
  if (!xspace.ok()) {
    return xprof::SanitizeFilesystemStatus(xspace.status(),
                                           "XSpace file not found.",
                                           "Failed to read XSpace file.");
  }
  return xspace;
}

}  // namespace profiler
}  // namespace tensorflow
