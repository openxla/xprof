#include "xprof/convert/trace_viewer/trace_options.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/trace_viewer/trace_events_filter_interface.h"
#include "xprof/convert/trace_viewer/trace_events_to_json.h"
#include "xprof/convert/trace_viewer/trace_filter_matcher.h"
#include "xprof/convert/trace_viewer/trace_utils.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace tensorflow {
namespace profiler {
namespace filter_internal {
namespace {

constexpr absl::string_view kTensorCoreOverlayLineName = "TC Overlay";

absl::flat_hash_set<int64_t> SelectedIds(absl::string_view option) {
  absl::flat_hash_set<int64_t> selected_ids;
  for (absl::string_view str : absl::StrSplit(option, absl::ByAnyChar(" ,"))) {
    int64_t id;
    if (!absl::SimpleAtoi(str, &id)) {
      continue;
    }
    selected_ids.insert(id);
  }
  return selected_ids;
}

}  // namespace

// TraceEventsFilter is used to filter trace events based on TraceOptions.
class TraceEventsFilter : public TraceEventsFilterInterface {
 public:
  explicit TraceEventsFilter(const TraceOptions& options) : options_(options) {}

  void SetUp(const Trace& trace) override;

  bool Filter(const TraceEvent& event) override;

 private:
  const TraceOptions options_;

  std::optional<TraceFilterMatcher> trace_filter_matcher_;

  absl::flat_hash_set<uint32_t /*device_id*/> host_threads_devices_;
  std::optional<absl::flat_hash_set<
      std::pair<uint32_t /*device_id*/, uint64_t /*resource_id*/>>>
      visible_host_threads_;

  absl::flat_hash_set<uint32_t /*device_id*/> tpu_noncore_devices_;
  absl::flat_hash_set<uint32_t /*device_id*/> tpu_core_devices_;
  absl::flat_hash_set<
      std::pair<uint32_t /*device_id*/, uint64_t /*resource_id*/>>
      filtered_tpu_resources_;

  absl::flat_hash_set<uint32_t /*device_id*/> gpu_devices_;
};

void TraceEventsFilter::SetUp(const Trace& trace) {
  if (options_.trace_filter_config) {
    trace_filter_matcher_.emplace(trace, *options_.trace_filter_config);
  }

  std::vector<
      std::pair<std::pair<uint32_t /*device_id*/, uint64_t /*resource_id*/>,
                uint32_t /*num_events*/>>
      threads;
  for (const auto& [device_id, device] : trace.devices()) {
    if (IsHostThreadsDeviceName(device.name())) {
      host_threads_devices_.insert(device_id);
      for (const auto& [resource_id, resource] : device.resources()) {
        threads.push_back({{device_id, resource_id}, resource.num_events()});
      }
    } else if (IsGpuDeviceName(device.name())) {
      gpu_devices_.insert(device_id);
    } else if (IsTpuCoreDeviceName(device.name())) {
      tpu_core_devices_.insert(device_id);
      for (const auto& [resource_id, resource] : device.resources()) {
        if (!options_.overlay &&
            resource.name() == kTensorCoreOverlayLineName) {
          filtered_tpu_resources_.insert({device_id, resource.resource_id()});
        }
      }
    } else if (MaybeTpuNonCoreDeviceName(device.name())) {
      tpu_noncore_devices_.insert(device_id);
    }
  }
  // Each host gets its own `max_host_threads` budget, matching per-host
  // filtering before multi-host merges, which place host `i`'s devices at
  // `device_id + i * kMaxDevicesPerHost`. Host threads and `/host:CPU [<pid>]`
  // devices of one host share that host's budget.
  const size_t max_host_threads =
      static_cast<size_t>(std::max(0, options_.max_host_threads));
  absl::btree_map<uint32_t /*host*/, decltype(threads)> threads_by_host;
  for (const auto& thread : threads) {
    threads_by_host[thread.first.first / kMaxDevicesPerHost].push_back(thread);
  }
  const bool any_host_over_limit = absl::c_any_of(
      threads_by_host,
      [&](const auto& entry) { return entry.second.size() > max_host_threads; });
  if (!any_host_over_limit) return;
  visible_host_threads_.emplace();
  for (auto& [host, host_threads] : threads_by_host) {
    if (host_threads.size() > max_host_threads) {
      absl::c_partial_sort(host_threads, host_threads.begin() + max_host_threads,
                           [](const auto& a, const auto& b) {
                             return a.second != b.second
                                        ? a.second > b.second
                                        : a.first < b.first;
                           });
      host_threads.resize(max_host_threads);
    }
    for (const auto& [device_resource_id, num_events] : host_threads) {
      visible_host_threads_->insert(device_resource_id);
    }
  }
}

bool TraceEventsFilter::Filter(const TraceEvent& event) {
  if (trace_filter_matcher_ && !trace_filter_matcher_->Match(event)) {
    return true;
  }

  if (!options_.selected_group_ids.empty() &&
      !options_.selected_group_ids.contains(event.group_id())) {
    return true;
  }

  if (host_threads_devices_.contains(event.device_id()) &&
      visible_host_threads_ && event.has_resource_id()) {
    return !visible_host_threads_->contains(
        {event.device_id(), event.resource_id()});
  }

  if (tpu_core_devices_.contains(event.device_id())) {
    if (event.has_resource_id() &&
        filtered_tpu_resources_.contains(
            {event.device_id(), event.resource_id()})) {
      return true;
    }
    // Filter intermediate DMA flow events unless "Full DMA" is checked.
    if (IsFlowMid(event)) {
      return !options_.full_dma;
    }
  } else if (tpu_noncore_devices_.contains(event.device_id())) {
    // Filter intermediate DMA flow events unless "Full DMA" is checked.
    if (IsFlowMid(event)) {
      return !options_.full_dma;
    }
  } else if (gpu_devices_.contains(event.device_id()) &&
             event.has_resource_id()) {
    const uint64_t rid = event.resource_id();
    // Derived-timeline thread IDs are negative int32_t values
    // (kThreadIdDerivedMin..kThreadIdDerivedMax) that producers write into the
    // 64-bit resource_id either zero-extended or sign-extended. Any other
    // 64-bit value with non-zero upper bits is a raw GPU stream ID.
    const bool is_32bit_or_sign_extended =
        rid <= std::numeric_limits<uint32_t>::max() ||
        (rid >> 32) == 0xffffffffULL;
    const bool is_derived =
        is_32bit_or_sign_extended &&
        tsl::profiler::IsDerivedThreadId(static_cast<int32_t>(rid));
    return is_derived ? !options_.derived_timeline : !options_.raw_gpu_streams;
  }
  return false;
}

}  // namespace filter_internal

TraceOptions TraceOptionsFromToolOptions(const ToolOptions& tool_options) {
  TraceOptions options;
  options.overlay =
      GetParamWithDefault<bool>(tool_options, kOverlay, options.overlay);
  options.full_dma =
      GetParamWithDefault<bool>(tool_options, kFullDma, options.full_dma);
  options.derived_timeline = GetParamWithDefault<bool>(
      tool_options, kDerivedTimeline, options.derived_timeline);
  options.raw_gpu_streams = GetParamWithDefault<bool>(
      tool_options, kRawGpuStreams, options.raw_gpu_streams);
  options.selected_group_ids = filter_internal::SelectedIds(
      GetParamWithDefault<std::string>(tool_options, kSelectedGroupIds, ""));

  std::optional<std::string> filter_config_param =
      GetParam<std::string>(tool_options, kTraceFilterConfig);
  TraceFilterConfig trace_filter_config;
  bool trace_filter_config_parsed = false;
  if (filter_config_param.has_value() && !filter_config_param->empty()) {
    tsl::protobuf::util::JsonParseOptions parse_options;
    parse_options.ignore_unknown_fields = true;
    trace_filter_config_parsed =
        tsl::protobuf::util::JsonStringToMessage(
            *filter_config_param, &trace_filter_config, parse_options)
            .ok();
    if (!trace_filter_config_parsed) {
      trace_filter_config.Clear();
      LOG(WARNING) << "Failed to parse trace_filter_config from tool options.";
    }
  }

  options.mpmd_pipeline_view = GetParamWithDefault<bool>(
      tool_options, kMpmdPipelineView, options.mpmd_pipeline_view);
  options.mpmd_single_device_per_stage =
      GetParamWithDefault<bool>(tool_options, kMpmdSingleDevicePerStage,
                                options.mpmd_single_device_per_stage);
  if (options.mpmd_pipeline_view) {
    trace_filter_config.mutable_mandatory_device_regexes()->Add(".*TPU:");
    trace_filter_config.mutable_mandatory_resource_regexes()->Add(
        std::string(tsl::profiler::kXlaModuleLineName));
  }
  if (trace_filter_config_parsed || options.mpmd_pipeline_view) {
    options.trace_filter_config = std::move(trace_filter_config);
  }

  options.max_host_threads = GetParamWithDefault<int>(
      tool_options, kMaxHostThreads, options.max_host_threads);
  options.perfetto_trace = GetParamWithDefault<bool>(tool_options, kPerfetto,
                                                     options.perfetto_trace);
  options.show_hlo_cost_model = GetParamWithDefault<bool>(
      tool_options, kShowHloCostModel, options.show_hlo_cost_model);
  options.use_xchunk =
      GetParamWithDefault<bool>(tool_options, kUseXChunk, options.use_xchunk);
  options.stream =
      GetParamWithDefault<bool>(tool_options, kStream, options.stream);
  return options;
}

JsonTraceOptions::Details TraceOptionsToDetails(TraceDeviceType device_type,
                                                const TraceOptions& options) {
  JsonTraceOptions::Details details = {
      {kMpmdPipelineView, options.mpmd_pipeline_view},
  };
  if (options.mpmd_pipeline_view) {
    details.push_back(
        {kMpmdSingleDevicePerStage, options.mpmd_single_device_per_stage});
  }
  switch (device_type) {
    case TraceDeviceType::kUnknownDevice:
      break;
    case TraceDeviceType::kTpu:
      details.push_back({kOverlay, options.overlay});
      details.push_back({kFullDma, options.full_dma});
      break;
    case TraceDeviceType::kGpu:
      details.push_back({kDerivedTimeline, options.derived_timeline});
      details.push_back({kRawGpuStreams, options.raw_gpu_streams});
      break;
  }
  return details;
}

std::unique_ptr<tensorflow::profiler::TraceEventsFilterInterface>
CreateTraceEventsFilterFromTraceOptions(const TraceOptions& options) {
  return std::make_unique<filter_internal::TraceEventsFilter>(options);
}

}  // namespace profiler
}  // namespace tensorflow
