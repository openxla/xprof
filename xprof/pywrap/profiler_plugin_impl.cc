/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/pywrap/profiler_plugin_impl.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_set.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/profiler/rpc/client/capture_profile.h"
#include "xla/tsl/profiler/utils/session_manager.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/xplane_to_tools_data.h"
#include "xprof/convert/xplane_to_tools_data_with_profile_processor.h"
#include "plugin/xprof/worker/grpc_server.h"
#include "plugin/xprof/worker/stub_factory.h"
#include "plugin/xprof/worker/worker_service.h"

ABSL_FLAG(bool, use_profile_processor, true,
          "Use ProfileProcessor for tool data conversion");
ABSL_DECLARE_FLAG(bool, enable_unified_xprof);

static const absl::NoDestructor<absl::flat_hash_set<std::string>>
    kProfileProcessorSupportedTools({
        "overview_page",
        "input_pipeline_analyzer",
        "kernel_stats",
        "pod_viewer",
        "hlo_stats",
        "roofline_model",
        "framework_op_stats",
        "megascale_stats",
        "memory_viewer",
        "inference_profile",
        "graph_viewer",
        "memory_profile",
        "trace_viewer",
        "trace_viewer@",
        "op_profile",
    });

namespace xprof {
namespace pywrap {

using ::tensorflow::profiler::ConvertMultiXSpacesToToolData;
using ::tensorflow::profiler::ConvertMultiXSpacesToToolDataWithProfileProcessor;
using ::tensorflow::profiler::GetParam;
using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::ToolOptions;
using ::tensorflow::profiler::XSpace;

namespace {

struct SessionCacheStripe {
  absl::Mutex io_mu;
  absl::Mutex state_mu;
  int active_uncached = 0;
  std::string cleared_wave_dir;
};

SessionCacheStripe& GetSessionCacheStripe(absl::string_view session_run_dir) {
  static absl::NoDestructor<std::array<SessionCacheStripe, 256>> stripes;
  const size_t idx =
      std::hash<absl::string_view>{}(session_run_dir) % stripes->size();
  return (*stripes)[idx];
}

class ScopedUncachedWave {
 public:
  explicit ScopedUncachedWave(SessionCacheStripe* stripe) : stripe_(stripe) {
    if (stripe_ != nullptr) {
      absl::MutexLock lock(stripe_->state_mu);
      ++stripe_->active_uncached;
    }
  }
  ScopedUncachedWave(const ScopedUncachedWave&) = delete;
  ScopedUncachedWave& operator=(const ScopedUncachedWave&) = delete;
  ~ScopedUncachedWave() {
    if (stripe_ != nullptr) {
      absl::MutexLock lock(stripe_->state_mu);
      if (--stripe_->active_uncached == 0) {
        stripe_->cleared_wave_dir = std::string();
      }
    }
  }

 private:
  SessionCacheStripe* stripe_;
};

}  // namespace

absl::StatusOr<ToolDataResult> SessionSnapshotToToolsDataWithStatus(
    const absl::StatusOr<SessionSnapshot>& status_or_session_snapshot,
    const std::string& tool_name, const ToolOptions& tool_options) {
  if (!status_or_session_snapshot.ok()) {
    LOG(ERROR) << status_or_session_snapshot.status().message();
    return ToolDataResult{
        /*data=*/"",
        /*status_code=*/status_or_session_snapshot.status().code(),
    };
  }

  absl::string_view session_run_dir =
      status_or_session_snapshot->GetSessionRunDir();
  if (::xprof::profiler::HasWorkerStubs() &&
      status_or_session_snapshot->HasAccessibleRunDir() &&
      !session_run_dir.empty()) {
    ::xprof::profiler::AddWorkerAllowedRootDir(session_run_dir);
  }
  SessionCacheStripe* stripe = session_run_dir.empty()
                                   ? nullptr
                                   : &GetSessionCacheStripe(session_run_dir);

  // If use_saved_result is False, clear the cache files before converting to
  // tool data under an exclusive lock so concurrent conversions on the same
  // session directory do not lose intermediate cache files mid-flight. Track
  // active uncached waves in memory so concurrent cold requests clear at most
  // once without writing sentinel files to read-only directories or suppressing
  // subsequent cache invalidations after the wave completes.
  std::optional<bool> use_saved_result =
      GetParam<bool>(tool_options, "use_saved_result");
  const bool clear_cache =
      use_saved_result.has_value() && !use_saved_result.value();
  ScopedUncachedWave uncached_wave(clear_cache ? stripe : nullptr);
  if (clear_cache) {
    if (stripe != nullptr) {
      absl::WriterMutexLock write_lock(stripe->io_mu);
      bool should_clear = false;
      {
        absl::MutexLock state_lock(stripe->state_mu);
        should_clear = (stripe->cleared_wave_dir != session_run_dir);
      }
      if (should_clear) {
        TF_RETURN_IF_ERROR(status_or_session_snapshot->ClearCacheFiles());
        absl::MutexLock state_lock(stripe->state_mu);
        stripe->cleared_wave_dir = std::string(session_run_dir);
      }
    } else {
      TF_RETURN_IF_ERROR(status_or_session_snapshot->ClearCacheFiles());
    }
  }

  std::optional<absl::ReaderMutexLock> read_lock;
  if (stripe != nullptr) {
    read_lock.emplace(stripe->io_mu);
  }

  absl::StatusOr<std::string> status_or_tool_data;
  bool use_profile_processor = absl::GetFlag(FLAGS_use_profile_processor);
  bool enable_unified_xprof = absl::GetFlag(FLAGS_enable_unified_xprof);

  if (enable_unified_xprof ||
      (use_profile_processor &&
       kProfileProcessorSupportedTools->contains(tool_name))) {
    status_or_tool_data = ConvertMultiXSpacesToToolDataWithProfileProcessor(
        status_or_session_snapshot.value(), tool_name, tool_options);
    if (!status_or_tool_data.ok() && (status_or_tool_data.status().code() ==
                                          absl::StatusCode::kInvalidArgument ||
                                      status_or_tool_data.status().code() ==
                                          absl::StatusCode::kUnimplemented)) {
      LOG(WARNING) << "ProfileProcessor not available for tool: " << tool_name
                   << " (" << status_or_tool_data.status().message()
                   << "), falling back to legacy "
                   << "ConvertMultiXSpacesToToolData.";
      status_or_tool_data = ConvertMultiXSpacesToToolData(
          status_or_session_snapshot.value(), tool_name, tool_options);
    }
  } else {
    status_or_tool_data = ConvertMultiXSpacesToToolData(
        status_or_session_snapshot.value(), tool_name, tool_options);
  }

  if (!status_or_tool_data.ok()) {
    LOG(ERROR) << status_or_tool_data.status().message();
    return ToolDataResult{
        /*data=*/std::string(status_or_tool_data.status().message()),
        /*status_code=*/status_or_tool_data.status().code(),
    };
  }
  return ToolDataResult{
      /*data=*/std::move(status_or_tool_data).value(),
      /*status_code=*/absl::StatusCode::kOk,
  };
}

absl::Status Monitor(const char* service_addr, int duration_ms,
                     int monitoring_level, bool display_timestamp,
                     std::string* result) {
  TF_RETURN_IF_ERROR(tsl::profiler::ValidateHostPortPair(service_addr));
  {
    TF_RETURN_IF_ERROR(tsl::profiler::Monitor(service_addr, duration_ms,
                                              monitoring_level,
                                              display_timestamp, result));
  }
  return absl::OkStatus();
}

absl::Status StartContinuousProfiling(const char* service_addr,
                                      const ToolOptions& tool_options) {
  LOG(INFO) << "StartContinuousProfiling";
  TF_RETURN_IF_ERROR(tsl::profiler::ValidateHostPortPair(service_addr));
  tensorflow::RemoteProfilerSessionManagerOptions options;
  ToolOptions mutable_tool_options = tool_options;
  mutable_tool_options["tpu_circular_buffer_tracing"] = true;
  mutable_tool_options["host_tracer_level"] = 0;
  mutable_tool_options["python_tracer_level"] = 0;
  for (const auto& [key, value] : mutable_tool_options) {
    std::visit(
        [&](const auto& arg) {
          using T = std::decay_t<decltype(arg)>;
          if constexpr (std::is_same_v<T, std::string> ||
                        std::is_same_v<T, int64_t> || std::is_same_v<T, bool> ||
                        std::is_same_v<T, double>) {
            LOG(INFO) << "ToolOption: " << key << " = " << arg;
          } else {
            LOG(INFO) << "ToolOption: " << key
                      << " = (vector elements not printed)";
          }
        },
        value);
  }
  bool is_cloud_tpu_session;
  // Even though the duration is set to 2 seconds, the profiling will continue
  // until GetSnapshot is called, it is only done since
  // GetRemoteSessionManagerOptionsLocked requires a duration.
  const int32_t kContinuousProfilingdurationMs = 2000;
  options = tsl::profiler::GetRemoteSessionManagerOptionsLocked(
      service_addr, "", "", false, kContinuousProfilingdurationMs,
      mutable_tool_options, &is_cloud_tpu_session);
  return tsl::profiler::StartContinuousProfiling(service_addr, options);
}

absl::Status StopContinuousProfiling(const char* service_addr) {
  LOG(INFO) << "StopContinuousProfiling";
  TF_RETURN_IF_ERROR(tsl::profiler::ValidateHostPortPair(service_addr));
  return tsl::profiler::StopContinuousProfiling(service_addr);
}

absl::Status GetSnapshot(const char* service_addr, const char* logdir) {
  LOG(INFO) << "GetSnapshot";
  TF_RETURN_IF_ERROR(tsl::profiler::ValidateHostPortPair(service_addr));
  return tsl::profiler::GetSnapshot(service_addr, logdir);
}

static absl::once_flag server_init_flag;

void StartGrpcServer(int port, int max_concurrent_requests,
                     absl::string_view logdir) {
  absl::call_once(server_init_flag, [port, max_concurrent_requests, logdir]() {
    const std::string instance_root_dir =
        ::xprof::profiler::RegisterAndResolveStartupWorkerRoot(logdir);
    ::xprof::profiler::InitializeGrpcServer(port, max_concurrent_requests,
                                            instance_root_dir);
  });
}

absl::StatusOr<ToolDataResult> XSpaceToToolsDataWithStatus(
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const ToolOptions& tool_options) {
  absl::StatusOr<SessionSnapshot> session_snapshot = SessionSnapshot::Create(
      std::move(xspace_paths), /*xspaces=*/std::nullopt);
  return SessionSnapshotToToolsDataWithStatus(session_snapshot, tool_name,
                                              tool_options);
}

absl::StatusOr<std::pair<std::string, bool>> XSpaceToToolsData(
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const ToolOptions& tool_options) {
  absl::StatusOr<ToolDataResult> result = XSpaceToToolsDataWithStatus(
      std::move(xspace_paths), tool_name, tool_options);
  if (!result.ok()) {
    return result.status();
  }
  return std::make_pair(std::move(result->data), result->ok());
}

absl::StatusOr<ToolDataResult> XSpaceToToolsDataFromByteStringWithStatus(
    std::vector<std::string> xspace_strings,
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const ToolOptions& tool_options) {
  std::vector<std::unique_ptr<XSpace>> xspaces;
  xspaces.reserve(xspace_strings.size());

  for (const auto& xspace_string : xspace_strings) {
    auto xspace = std::make_unique<XSpace>();
    if (!xspace->ParseFromString(xspace_string)) {
      return ToolDataResult{
          /*data=*/"",
          /*status_code=*/absl::StatusCode::kInvalidArgument,
      };
    }

    for (int i = 0; i < xspace->hostnames_size(); ++i) {
      std::string hostname = xspace->hostnames(i);
      std::replace(hostname.begin(), hostname.end(), ':', '_');
      xspace->mutable_hostnames(i)->swap(hostname);
    }
    xspaces.push_back(std::move(xspace));
  }

  absl::StatusOr<SessionSnapshot> session_snapshot =
      SessionSnapshot::Create(std::move(xspace_paths), std::move(xspaces));
  return SessionSnapshotToToolsDataWithStatus(session_snapshot, tool_name,
                                              tool_options);
}

absl::StatusOr<std::pair<std::string, bool>> XSpaceToToolsDataFromByteString(
    std::vector<std::string> xspace_strings,
    std::vector<std::string> xspace_paths, const std::string& tool_name,
    const ToolOptions& tool_options) {
  absl::StatusOr<ToolDataResult> result =
      XSpaceToToolsDataFromByteStringWithStatus(std::move(xspace_strings),
                                                std::move(xspace_paths),
                                                tool_name, tool_options);
  if (!result.ok()) {
    return result.status();
  }
  return std::make_pair(std::move(result->data), result->ok());
}

}  // namespace pywrap
}  // namespace xprof
