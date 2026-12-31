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

#ifndef XPROF_CONVERT_XPLANE_TO_DCN_COLLECTIVE_STATS_H_
#define XPROF_CONVERT_XPLANE_TO_DCN_COLLECTIVE_STATS_H_

#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xprof/convert/repository.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"

namespace tensorflow {
namespace profiler {

// Converts multiple XSpaces to dcn collective stats.
// Stores the dcn collective stats as files in the same directory
// as the xspace files.
absl::StatusOr<bool> ConvertMultiXSpaceToDcnCollectiveStats(
    const SessionSnapshot& session_snapshot);

// Returns whether there are dcn collective stats in the profile.
absl::StatusOr<bool> HasDcnCollectiveStatsInMultiXSpace(
    const SessionSnapshot& session_snapshot);

bool HasDcnCollectiveStatsInXSpace(const XSpace& xspace);

// Gets DcnSlackAnalysis proto for a host.
absl::StatusOr<DcnSlackAnalysis> GetDcnSlackAnalysisByHostName(
    const SessionSnapshot& session_snapshot, std::string hostname);

// Returns whether the cache files of this session hold the dcn collective stats
// of its hosts. Only checks the cache and never computes the stats.
bool HasCachedDcnSlackAnalysis(const SessionSnapshot& session_snapshot);

// Reads the DcnSlackAnalysis of the single host `hostname` from the cache.
// Callers must check HasCachedDcnSlackAnalysis(session_snapshot) once up front
// before calling this helper so partial or NO_HOST caches are not read.
// Returns std::nullopt if the snapshot has no accessible run directory, the
// host is not part of the snapshot, the name does not stand for one host, or
// the file cannot be read. Never computes the stats.
std::optional<DcnSlackAnalysis> ReadCachedDcnSlackAnalysis(
    const SessionSnapshot& session_snapshot, absl::string_view hostname);

}  // namespace profiler
}  // namespace tensorflow

#endif  // XPROF_CONVERT_XPLANE_TO_DCN_COLLECTIVE_STATS_H_
