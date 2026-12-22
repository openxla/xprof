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

#ifndef XPROF_CONVERT_REPOSITORY_H_
#define XPROF_CONVERT_REPOSITORY_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/file_system_utils.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/hlo_module_map.h"

namespace tensorflow {
namespace profiler {

constexpr char kAllHostsIdentifier[] = "ALL_HOSTS";
constexpr char kNoHostIdentifier[] = "NO_HOST";
// Serves both as the frontend's "unspecified host" sentinel and as the
// synthetic host name for hostless XPlane files (mirroring Python
// DEFAULT_HOST). In mixed named+hostless runs, kernel_viewer treats "default"
// as unspecified and prefers a named host, so it cannot select the hostless
// XPlane file directly.
inline constexpr absl::string_view kDefaultHostIdentifier = "default";

// Returns true if `basename` is one of the recognized hostless XPlane
// filenames (bare or dot-prefixed `.pb` / `.riegeli`).
inline bool IsHostlessXSpaceBasename(absl::string_view basename) {
  return basename == "xplane.pb" || basename == ".xplane.pb" ||
         basename == "xplane.riegeli" || basename == ".xplane.riegeli";
}

// File system directory snapshot of a profile session.
class SessionSnapshot : public xprof::XprofSessionSnapshot {
 public:
  // Performs validation and creates SessionSnapshot.
  // <xspace_paths> are the file paths to XSpace protos.
  // Optionally, <xspaces> can contain the XSpace protos pre-loaded by the
  // profiler plugin.
  static absl::StatusOr<SessionSnapshot> Create(
      std::vector<std::string> xspace_paths,
      std::optional<std::vector<std::unique_ptr<XSpace>>> xspaces);

  // Returns the number of XSpaces in the profile session.
  size_t XSpaceSize() const override { return xspace_paths_.size(); }

  // Gets XSpace proto.
  // The caller of this function will take ownership of the XSpace.
  absl::StatusOr<XSpace*> GetXSpace(size_t index,
                                    google::protobuf::Arena* arena) const override;

  // Gets XSpace proto.
  // The caller of this function will take ownership of the XSpace.
  absl::StatusOr<XSpace*> GetXSpaceByName(absl::string_view name,
                                          google::protobuf::Arena* arena) const;

  // Gets host name.
  std::string GetHostname(size_t index) const override;

  // Gets the original XSpace file path at `index`.
  absl::string_view GetXSpacePath(size_t index) const
      ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return xspace_paths_.at(index);
  }

  // Returns whether `name` is a host in the profile session.
  bool HasHost(absl::string_view name) const {
    return hostname_map_.contains(name);
  }

  // Resolves synthetic `kDefaultHostIdentifier` ("default") to the hostname key
  // of a hostless XSpace file in this session when no explicit "default" host
  // exists. Returns `hostname` unchanged otherwise.
  std::string ResolveHostName(absl::string_view hostname) const;

  static std::string GetHostnameByPath(absl::string_view xspace_path);

  // Gets the run directory of the profile session.
  absl::string_view GetSessionRunDir() const override {
    return session_run_dir_;
  }

  // Gets whether the session has an accessible run dir. If false, any
  // path-based file read will be disabled in this mode.
  bool HasAccessibleRunDir() const { return has_accessible_run_dir_; }

  // Gets the path of the fast file for a given tool.
  std::optional<std::string> GetFilePath(absl::string_view toolname,
                                         absl::string_view host) const;

  // Gets the path of the host data file for a given data type and host.
  std::optional<std::string> MakeHostDataFilePath(StoredDataType data_type,
                                                  absl::string_view host) const;

  // Gets the name of the host data file.
  absl::StatusOr<std::string> GetHostDataFileName(
      StoredDataType data_type, absl::string_view host) const override;

  // Gets the path of the host data file.
  absl::StatusOr<std::optional<std::string>> GetHostDataFilePath(
      StoredDataType data_type, std::string host) const;

  /* Gets whether the cache file is present in run dir. First value indicates
  whether cache file is present or not. Second value indicates the path of cache
  file. Possible cases are:
      1. <false, "">: If no cache file is present
      2. <true, "">: If cache file is present but file contains no data_type
     events
      3. <true, filepath>: If cache file is present and file contains data_type
     events
  */
  absl::StatusOr<std::pair<bool, std::string>> HasCacheFile(
      StoredDataType data_type) const;

  absl::Status ClearCacheFiles() const;

  template <typename T>
  absl::Status WriteBinaryProto(const StoredDataType data_type,
                                absl::string_view host, T& proto) const {
    // Gets name for host data file.
    TF_ASSIGN_OR_RETURN(std::string filename,
                        GetHostDataFileName(data_type, host));

    std::string filepath =
        tsl::profiler::ProfilerJoinPath(GetSessionRunDir(), filename);

    return xprof::WriteBinaryProto(filepath, proto);
  }

 private:
  absl::StatusOr<XSpace*> GetXSpaceFromRiegeli(absl::string_view path,
                                               google::protobuf::Arena* arena) const;

  SessionSnapshot(std::vector<std::string> xspace_paths,
                  std::optional<std::vector<std::unique_ptr<XSpace>>> xspaces)
      : xspace_paths_(std::move(xspace_paths)),
        // If the snapshot was initialized by xspaces, the file path and run dir
        // is a path tensorflow can't read from or write to so any file IO
        // encapsulated in this class will be disabled in this mode.
        has_accessible_run_dir_(!xspaces.has_value()),
        xspaces_(std::move(xspaces)) {
    session_run_dir_ = tsl::io::Dirname(xspace_paths_.at(0));
    for (size_t i = 0; i < xspace_paths_.size(); ++i) {
      std::string host_name = GetHostnameByPath(xspace_paths_.at(i));
      hostname_map_[host_name] = i;
    }
  }

  // File paths to XSpace protos.
  std::vector<std::string> xspace_paths_;
  // The run directory of the profile session.
  absl::string_view session_run_dir_;

  absl::flat_hash_map<std::string /*host_name*/, size_t /*index*/>
      hostname_map_;

  const bool has_accessible_run_dir_;

  // XSpace protos pre-loaded by the profiler plugin.
  // TODO(profiler): Use blobstore paths to initialize SessionSnapshot instead
  // of using pre-loaded XSpaces.
  mutable std::optional<std::vector<std::unique_ptr<XSpace>>> xspaces_;
};

// Loads the `index`-th XSpace from `session_snapshot` into `arena` and
// sanitizes all non-OK statuses after logging the underlying details
// server-side so callers do not receive raw paths. The returned `XSpace` is
// owned by `arena` when loaded from storage, or by `session_snapshot` when
// preloaded.
absl::StatusOr<XSpace* absl_nonnull> GetSanitizedXSpace(
    const xprof::XprofSessionSnapshot& session_snapshot
        ABSL_ATTRIBUTE_LIFETIME_BOUND,
    size_t index,
    google::protobuf::Arena* absl_nonnull arena ABSL_ATTRIBUTE_LIFETIME_BOUND);

// Returns the path of the host data file for a given data type and host.
inline absl::StatusOr<std::string> GetHostDataFilePath(
    const xprof::XprofSessionSnapshot& session_snapshot,
    const StoredDataType data_type, absl::string_view host) {
  TF_ASSIGN_OR_RETURN(std::string filename,
                      session_snapshot.GetHostDataFileName(data_type, host));
  return tsl::profiler::ProfilerJoinPath(session_snapshot.GetSessionRunDir(),
                                         filename);
}

// Returns true if the host data file exists.
inline absl::StatusOr<bool> HostDataFileExists(
    const xprof::XprofSessionSnapshot& session_snapshot,
    const StoredDataType data_type, absl::string_view host) {
  TF_ASSIGN_OR_RETURN(std::string filepath,
                      GetHostDataFilePath(session_snapshot, data_type, host));
  return tsl::Env::Default()->FileExists(filepath).ok();
}

// Writes binary proto format T for a host and data_type to a session.
template <typename T>
absl::Status WriteBinaryProto(
    const xprof::XprofSessionSnapshot& session_snapshot,
    const StoredDataType data_type, absl::string_view host, T& proto) {
  TF_ASSIGN_OR_RETURN(std::string filepath,
                      GetHostDataFilePath(session_snapshot, data_type, host));
  return xprof::WriteBinaryProto(filepath, proto);
}

// Reads binary proto format T for a host and data_type to a session.
template <typename T>
absl::Status ReadBinaryProto(
    const xprof::XprofSessionSnapshot& session_snapshot,
    const StoredDataType data_type, absl::string_view host,
    T* proto) {
  TF_ASSIGN_OR_RETURN(std::string filepath,
                      GetHostDataFilePath(session_snapshot, data_type, host));
  if (!tsl::Env::Default()->FileExists(filepath).ok()) {
    return absl::NotFoundError(
        absl::StrCat("No binary proto found for ", host, " and ", data_type));
  }
  return xprof::ReadBinaryProto(filepath, proto);
}

// TODO(b/408280338) Remove this function as 0 reference is found.
// Add a dummy cost_analysis factory function as a no-op now.
// Process HloModuleMap from all XSpaces in a session.
inline absl::StatusOr<HloModuleMap> ProcessHloModuleMap(
    const SessionSnapshot& session_snapshot) {
  HloModuleMap hlo_module_map;
  tensorflow::profiler::HloCostAnalysisWrapper::Factory create_cost_analysis =
      []() { return nullptr; };
  for (int i = 0; i < session_snapshot.XSpaceSize(); i++) {
    google::protobuf::Arena arena;
    TF_ASSIGN_OR_RETURN(XSpace * xspace, session_snapshot.GetXSpace(i, &arena));
    ProcessHloModuleMapFromXSpace(hlo_module_map, xspace, create_cost_analysis);
  }
  return hlo_module_map;
}

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_CONVERT_REPOSITORY_H_
