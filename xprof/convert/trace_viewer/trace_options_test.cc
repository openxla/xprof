#include "xprof/convert/trace_viewer/trace_options.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/trace_viewer/trace_events_filter_interface.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(TraceOptionsTest, TraceOptionsFromToolOptionsTest) {
  ToolOptions tool_options;
  TraceOptions options = TraceOptionsFromToolOptions(tool_options);
  EXPECT_FALSE(options.overlay);
  EXPECT_FALSE(options.full_dma);
  EXPECT_TRUE(options.derived_timeline);
  EXPECT_TRUE(options.raw_gpu_streams);
  EXPECT_TRUE(options.selected_group_ids.empty());
  EXPECT_EQ(options.max_host_threads, 1000);
  EXPECT_FALSE(options.mpmd_pipeline_view);
  EXPECT_FALSE(options.mpmd_single_device_per_stage);
  EXPECT_FALSE(options.perfetto_trace);
  EXPECT_FALSE(options.show_hlo_cost_model);
  EXPECT_FALSE(options.use_xchunk);
  EXPECT_FALSE(options.stream);

  tool_options[std::string(kOverlay)] = true;
  tool_options[std::string(kFullDma)] = true;
  tool_options[std::string(kDerivedTimeline)] = false;
  tool_options[std::string(kRawGpuStreams)] = false;
  tool_options[std::string(kSelectedGroupIds)] = std::string("10, 20 30");
  tool_options[std::string(kMaxHostThreads)] = 50;
  tool_options[std::string(kMpmdPipelineView)] = true;
  tool_options[std::string(kMpmdSingleDevicePerStage)] = true;
  tool_options[std::string(kPerfetto)] = true;
  tool_options[std::string(kShowHloCostModel)] = true;
  tool_options[std::string(kUseXChunk)] = true;
  tool_options[std::string(kStream)] = true;
  tool_options[std::string(kTraceFilterConfig)] =
      std::string(R"({"device_regexes": ["GPU:0"]})");
  options = TraceOptionsFromToolOptions(tool_options);
  EXPECT_TRUE(options.overlay);
  EXPECT_TRUE(options.full_dma);
  EXPECT_FALSE(options.derived_timeline);
  EXPECT_FALSE(options.raw_gpu_streams);
  EXPECT_THAT(options.selected_group_ids, UnorderedElementsAre(10, 20, 30));
  EXPECT_EQ(options.max_host_threads, 50);
  EXPECT_TRUE(options.mpmd_pipeline_view);
  EXPECT_TRUE(options.mpmd_single_device_per_stage);
  EXPECT_TRUE(options.perfetto_trace);
  EXPECT_TRUE(options.show_hlo_cost_model);
  EXPECT_TRUE(options.use_xchunk);
  EXPECT_TRUE(options.stream);
  ASSERT_TRUE(options.trace_filter_config.has_value());
  EXPECT_THAT(options.trace_filter_config->device_regexes(),
              UnorderedElementsAre("GPU:0"));
  EXPECT_THAT(options.trace_filter_config->mandatory_device_regexes(),
              UnorderedElementsAre(".*TPU:"));
  EXPECT_THAT(options.trace_filter_config->mandatory_resource_regexes(),
              UnorderedElementsAre(tsl::profiler::kXlaModuleLineName));

  tool_options[std::string(kFullDma)] = false;
  tool_options[std::string(kMpmdPipelineView)] = false;
  tool_options[std::string(kMpmdSingleDevicePerStage)] = false;
  tool_options[std::string(kPerfetto)] = false;
  tool_options[std::string(kShowHloCostModel)] = false;
  tool_options[std::string(kUseXChunk)] = false;
  tool_options[std::string(kStream)] = false;
  options = TraceOptionsFromToolOptions(tool_options);
  EXPECT_FALSE(options.full_dma);
  EXPECT_FALSE(options.mpmd_pipeline_view);
  EXPECT_FALSE(options.mpmd_single_device_per_stage);
  EXPECT_FALSE(options.perfetto_trace);
  EXPECT_FALSE(options.show_hlo_cost_model);
  EXPECT_FALSE(options.use_xchunk);
  EXPECT_FALSE(options.stream);
}

TEST(TraceOptionsTest, TraceOptionsToDetailsTest) {
  TraceOptions options;
  options.full_dma = true;

  EXPECT_THAT(TraceOptionsToDetails(TraceDeviceType::kUnknownDevice, options),
              UnorderedElementsAre(Pair("mpmd_pipeline_view", false)));

  EXPECT_THAT(
      TraceOptionsToDetails(TraceDeviceType::kTpu, options),
      UnorderedElementsAre(Pair("overlay", false), Pair("full_dma", true),
                           Pair("mpmd_pipeline_view", false)));

  EXPECT_THAT(TraceOptionsToDetails(TraceDeviceType::kGpu, options),
              UnorderedElementsAre(Pair("mpmd_pipeline_view", false),
                                   Pair("derived_timeline", true),
                                   Pair("raw_gpu_streams", true)));

  options.full_dma = false;
  options.mpmd_pipeline_view = true;
  options.mpmd_single_device_per_stage = true;
  options.derived_timeline = false;
  EXPECT_THAT(TraceOptionsToDetails(TraceDeviceType::kUnknownDevice, options),
              UnorderedElementsAre(Pair("mpmd_pipeline_view", true),
                                   Pair("mpmd_single_device_per_stage", true)));
  EXPECT_THAT(
      TraceOptionsToDetails(TraceDeviceType::kTpu, options),
      UnorderedElementsAre(Pair("overlay", false), Pair("full_dma", false),
                           Pair("mpmd_pipeline_view", true),
                           Pair("mpmd_single_device_per_stage", true)));
  EXPECT_THAT(TraceOptionsToDetails(TraceDeviceType::kGpu, options),
              UnorderedElementsAre(Pair("mpmd_pipeline_view", true),
                                   Pair("mpmd_single_device_per_stage", true),
                                   Pair("derived_timeline", false),
                                   Pair("raw_gpu_streams", true)));

  options.mpmd_single_device_per_stage = false;
  EXPECT_THAT(
      TraceOptionsToDetails(TraceDeviceType::kUnknownDevice, options),
      UnorderedElementsAre(Pair("mpmd_pipeline_view", true),
                           Pair("mpmd_single_device_per_stage", false)));
  EXPECT_THAT(
      TraceOptionsToDetails(TraceDeviceType::kTpu, options),
      UnorderedElementsAre(Pair("overlay", false), Pair("full_dma", false),
                           Pair("mpmd_pipeline_view", true),
                           Pair("mpmd_single_device_per_stage", false)));
  EXPECT_THAT(TraceOptionsToDetails(TraceDeviceType::kGpu, options),
              UnorderedElementsAre(Pair("mpmd_pipeline_view", true),
                                   Pair("mpmd_single_device_per_stage", false),
                                   Pair("derived_timeline", false),
                                   Pair("raw_gpu_streams", true)));
}

TEST(TraceOptionsTest, IsTpuTraceTest) {
  Trace trace;
  EXPECT_FALSE(IsTpuTrace(trace));

  Device& device = (*trace.mutable_devices())[0];
  device.set_device_id(0);
  device.set_name("/device:TPU:0");
  EXPECT_TRUE(IsTpuTrace(trace));

  device.set_name("/device:GPU:0");
  EXPECT_FALSE(IsTpuTrace(trace));
}

TEST(TraceEventsFilterTest, TpuFlowMidFilterTest) {
  TraceOptions options;
  options.full_dma = false;
  std::unique_ptr<TraceEventsFilterInterface> filter =
      CreateTraceEventsFilterFromTraceOptions(options);

  Trace trace;
  Device& tpu_device = (*trace.mutable_devices())[0];
  tpu_device.set_device_id(0);
  tpu_device.set_name("/device:TPU:0");
  Device& tpu_noncore_device = (*trace.mutable_devices())[1];
  tpu_noncore_device.set_device_id(1);
  tpu_noncore_device.set_name("/device:TPU_COMPILER:0");
  Device& tpu_hbm_device = (*trace.mutable_devices())[2];
  tpu_hbm_device.set_device_id(2);
  tpu_hbm_device.set_name("#Chip TPU Non-Core HBM");

  filter->SetUp(trace);

  TraceEvent flow_event;
  flow_event.set_device_id(0);
  flow_event.set_flow_id(123);
  flow_event.set_flow_entry_type(TraceEvent::FLOW_MID);
  EXPECT_TRUE(filter->Filter(flow_event));

  TraceEvent non_flow_event;
  non_flow_event.set_device_id(0);
  EXPECT_FALSE(filter->Filter(non_flow_event));

  options.full_dma = true;
  std::unique_ptr<TraceEventsFilterInterface> full_dma_filter =
      CreateTraceEventsFilterFromTraceOptions(options);
  full_dma_filter->SetUp(trace);
  EXPECT_FALSE(full_dma_filter->Filter(flow_event));
  EXPECT_FALSE(full_dma_filter->Filter(non_flow_event));

  // Non-core TPU FLOW_MID is also controlled by full_dma.
  TraceEvent noncore_flow_event;
  noncore_flow_event.set_device_id(2);
  noncore_flow_event.set_flow_id(456);
  noncore_flow_event.set_flow_entry_type(TraceEvent::FLOW_MID);
  EXPECT_TRUE(filter->Filter(noncore_flow_event));
  EXPECT_FALSE(full_dma_filter->Filter(noncore_flow_event));
}

TEST(TraceEventsFilterTest, TpuOverlayFilterTest) {
  Trace trace;
  Device& tpu_device = (*trace.mutable_devices())[0];
  tpu_device.set_device_id(0);
  tpu_device.set_name("/device:TPU:0");
  Resource& overlay_res = (*tpu_device.mutable_resources())[10];
  overlay_res.set_resource_id(10);
  overlay_res.set_name("TC Overlay");
  Resource& other_res = (*tpu_device.mutable_resources())[11];
  other_res.set_resource_id(11);
  other_res.set_name("TensorCore");

  TraceEvent overlay_ev;
  overlay_ev.set_device_id(0);
  overlay_ev.set_resource_id(10);
  TraceEvent other_ev;
  other_ev.set_device_id(0);
  other_ev.set_resource_id(11);

  TraceOptions hide_overlay;
  hide_overlay.overlay = false;
  auto f_hide = CreateTraceEventsFilterFromTraceOptions(hide_overlay);
  f_hide->SetUp(trace);
  EXPECT_TRUE(f_hide->Filter(overlay_ev));
  EXPECT_FALSE(f_hide->Filter(other_ev));

  TraceOptions show_overlay;
  show_overlay.overlay = true;
  auto f_show = CreateTraceEventsFilterFromTraceOptions(show_overlay);
  f_show->SetUp(trace);
  EXPECT_FALSE(f_show->Filter(overlay_ev));
  EXPECT_FALSE(f_show->Filter(other_ev));
}

TEST(TraceEventsFilterTest, GpuStreamTogglesFilterTest) {
  Trace trace;
  Device& gpu = (*trace.mutable_devices())[1];
  gpu.set_device_id(1);
  gpu.set_name("host0 /device:GPU:0");

  TraceEvent derived_ev;
  derived_ev.set_device_id(1);
  derived_ev.set_resource_id(
      static_cast<uint32_t>(tsl::profiler::kThreadIdHloOp));
  TraceEvent sign_extended_derived_ev;
  sign_extended_derived_ev.set_device_id(1);
  sign_extended_derived_ev.set_resource_id(
      static_cast<uint64_t>(tsl::profiler::kThreadIdHloOp));
  TraceEvent high_bit_raw_ev;
  high_bit_raw_ev.set_device_id(1);
  high_bit_raw_ev.set_resource_id(
      (1ULL << 32) | static_cast<uint32_t>(tsl::profiler::kThreadIdHloOp));
  TraceEvent raw_ev;
  raw_ev.set_device_id(1);
  raw_ev.set_resource_id(7);

  TraceOptions hide_derived;
  hide_derived.derived_timeline = false;
  hide_derived.raw_gpu_streams = true;
  auto f1 = CreateTraceEventsFilterFromTraceOptions(hide_derived);
  f1->SetUp(trace);
  EXPECT_TRUE(f1->Filter(derived_ev));
  EXPECT_TRUE(f1->Filter(sign_extended_derived_ev));
  EXPECT_FALSE(f1->Filter(high_bit_raw_ev));
  EXPECT_FALSE(f1->Filter(raw_ev));

  TraceOptions hide_raw;
  hide_raw.derived_timeline = true;
  hide_raw.raw_gpu_streams = false;
  auto f2 = CreateTraceEventsFilterFromTraceOptions(hide_raw);
  f2->SetUp(trace);
  EXPECT_FALSE(f2->Filter(derived_ev));
  EXPECT_FALSE(f2->Filter(sign_extended_derived_ev));
  EXPECT_TRUE(f2->Filter(high_bit_raw_ev));
  EXPECT_TRUE(f2->Filter(raw_ev));

  // Async/counter GPU events without resource_id must not be dropped when
  // raw_gpu_streams is false.
  TraceEvent async_ev;
  async_ev.set_device_id(1);
  EXPECT_FALSE(f2->Filter(async_ev));
}

TEST(TraceEventsFilterTest, MultiHostMaxHostThreadsAndResourcelessFilterTest) {
  Trace trace;
  Device& host0 = (*trace.mutable_devices())[701];
  host0.set_device_id(701);
  host0.set_name("host0 /host:CPU");
  {
    Resource& r1 = (*host0.mutable_resources())[1];
    r1.set_resource_id(1);
    r1.set_name("h0_quiet");
    r1.set_num_events(5);
  }
  Device& host1 = (*trace.mutable_devices())[1701];
  host1.set_device_id(1701);
  host1.set_name("host1 /host:CPU");
  {
    Resource& r1 = (*host1.mutable_resources())[1];
    r1.set_resource_id(1);
    r1.set_name("h1_busy");
    r1.set_num_events(100);
  }

  TraceOptions options;
  options.max_host_threads = 1;
  TraceFilterConfig cfg;
  cfg.add_device_regexes("host");
  auto* ev_filter = cfg.add_trace_event_filters();
  ev_filter->set_field_name("name");
  ev_filter->set_op_id(TraceEventFilter::OP_REGEX);
  ev_filter->set_regex_value("^allowed");
  options.trace_filter_config = std::move(cfg);

  auto filter = CreateTraceEventsFilterFromTraceOptions(options);
  filter->SetUp(trace);

  TraceEvent h0_ev;
  h0_ev.set_device_id(701);
  h0_ev.set_resource_id(1);
  h0_ev.set_name("allowed_op");
  // Each host has its own budget, so host1's busier thread does not hide
  // host0's only thread.
  EXPECT_FALSE(filter->Filter(h0_ev));

  TraceEvent h1_ev = h0_ev;
  h1_ev.set_device_id(1701);
  EXPECT_FALSE(filter->Filter(h1_ev));

  // Resource-less event on matching device passes device+event filters.
  TraceEvent async_ok;
  async_ok.set_device_id(701);
  async_ok.set_name("allowed_async");
  EXPECT_FALSE(filter->Filter(async_ok));

  TraceEvent async_bad_name = async_ok;
  async_bad_name.set_name("blocked_async");
  EXPECT_TRUE(filter->Filter(async_bad_name));
}

TEST(TraceOptionsTest, MalformedFilterConfigClearedWithMpmdPipelineView) {
  ToolOptions tool_options;
  tool_options[std::string(kMpmdPipelineView)] = true;
  tool_options[std::string(kTraceFilterConfig)] =
      std::string(R"({"device_regexes": ["GPU:0"], invalid_json)");
  TraceOptions options = TraceOptionsFromToolOptions(tool_options);
  ASSERT_TRUE(options.trace_filter_config.has_value());
  EXPECT_TRUE(options.trace_filter_config->device_regexes().empty());
  EXPECT_THAT(options.trace_filter_config->mandatory_device_regexes(),
              UnorderedElementsAre(".*TPU:"));
}

TEST(TraceEventsFilterTest, MaxHostThreadsSelectedGroupIdsAndFilterConfig) {
  Trace trace;
  Device& host = (*trace.mutable_devices())[701];
  host.set_device_id(701);
  host.set_name("host0 /host:CPU");
  {
    Resource& r1 = (*host.mutable_resources())[1];
    r1.set_resource_id(1);
    r1.set_name("busy_thread");
    r1.set_num_events(100);
    Resource& r2 = (*host.mutable_resources())[2];
    r2.set_resource_id(2);
    r2.set_name("quiet_thread");
    r2.set_num_events(5);
  }

  TraceOptions options;
  options.max_host_threads = 1;
  options.selected_group_ids = {42};
  TraceFilterConfig cfg;
  auto* ev_filter = cfg.add_trace_event_filters();
  ev_filter->set_field_name("name");
  ev_filter->set_op_id(TraceEventFilter::OP_REGEX);
  ev_filter->set_regex_value("^allowed");
  options.trace_filter_config = std::move(cfg);

  auto filter = CreateTraceEventsFilterFromTraceOptions(options);
  filter->SetUp(trace);

  TraceEvent ev_ok;
  ev_ok.set_device_id(701);
  ev_ok.set_resource_id(1);
  ev_ok.set_name("allowed_op");
  ev_ok.set_group_id(42);
  EXPECT_FALSE(filter->Filter(ev_ok));

  TraceEvent ev_wrong_group = ev_ok;
  ev_wrong_group.set_group_id(99);
  EXPECT_TRUE(filter->Filter(ev_wrong_group));

  TraceEvent ev_quiet_thread = ev_ok;
  ev_quiet_thread.set_resource_id(2);
  EXPECT_TRUE(filter->Filter(ev_quiet_thread));

  TraceEvent ev_wrong_name = ev_ok;
  ev_wrong_name.set_name("blocked_op");
  EXPECT_TRUE(filter->Filter(ev_wrong_name));
}

TEST(TraceEventsFilterTest, NonPositiveMaxHostThreadsHidesThreadEvents) {
  Trace trace;
  Device& host = (*trace.mutable_devices())[701];
  host.set_device_id(701);
  host.set_name("host0 /host:CPU");
  Resource& r1 = (*host.mutable_resources())[1];
  r1.set_resource_id(1);
  r1.set_name("t1");
  r1.set_num_events(10);

  TraceEvent thread_ev;
  thread_ev.set_device_id(701);
  thread_ev.set_resource_id(1);
  TraceEvent resourceless_ev;
  resourceless_ev.set_device_id(701);

  for (int limit : {0, -1}) {
    TraceOptions options;
    options.max_host_threads = limit;
    auto filter = CreateTraceEventsFilterFromTraceOptions(options);
    filter->SetUp(trace);
    EXPECT_TRUE(filter->Filter(thread_ev));
    EXPECT_FALSE(filter->Filter(resourceless_ev));
  }
}

TEST(TraceEventsFilterTest, MaxHostThreadsBreaksTiesDeterministically) {
  Trace trace;
  Device& host0 = (*trace.mutable_devices())[701];
  host0.set_device_id(701);
  host0.set_name("host0 /host:CPU");
  for (uint64_t rid : {10ULL, 20ULL}) {
    Resource& r = (*host0.mutable_resources())[rid];
    r.set_resource_id(rid);
    r.set_name("t");
    r.set_num_events(10);
  }
  Device& host1 = (*trace.mutable_devices())[1701];
  host1.set_device_id(1701);
  host1.set_name("host1 /host:CPU");
  {
    Resource& r = (*host1.mutable_resources())[1];
    r.set_resource_id(1);
    r.set_name("t");
    r.set_num_events(10);
  }

  TraceOptions options;
  options.max_host_threads = 1;
  auto filter = CreateTraceEventsFilterFromTraceOptions(options);
  filter->SetUp(trace);

  // Within host0, the tie keeps the lowest resource ID.
  TraceEvent ev;
  ev.set_device_id(701);
  ev.set_resource_id(10);
  EXPECT_FALSE(filter->Filter(ev));

  ev.set_resource_id(20);
  EXPECT_TRUE(filter->Filter(ev));

  // host1 has its own budget.
  ev.set_device_id(1701);
  ev.set_resource_id(1);
  EXPECT_FALSE(filter->Filter(ev));
}

TEST(TraceEventsFilterTest, MaxHostThreadsAppliesPerHost) {
  // host0 has a host threads device and a subprocess device that share one
  // budget; host1 has a single host threads device under its own budget.
  Trace trace;
  auto add_device = [&trace](uint32_t device_id, absl::string_view name,
                             std::vector<std::pair<uint64_t, uint32_t>>
                                 resources) {
    Device& device = (*trace.mutable_devices())[device_id];
    device.set_device_id(device_id);
    device.set_name(std::string(name));
    for (const auto& [resource_id, num_events] : resources) {
      Resource& r = (*device.mutable_resources())[resource_id];
      r.set_resource_id(resource_id);
      r.set_name("t");
      r.set_num_events(num_events);
    }
  };
  add_device(1701, "host0 /host:CPU", {{1, 100}, {2, 50}});
  add_device(1702, "host0 /host:CPU [123]", {{3, 80}});
  add_device(2701, "host1 /host:CPU", {{1, 10}, {2, 5}});

  TraceOptions options;
  options.max_host_threads = 2;
  auto filter = CreateTraceEventsFilterFromTraceOptions(options);
  filter->SetUp(trace);

  auto hidden = [&filter](uint32_t device_id, uint64_t resource_id) {
    TraceEvent ev;
    ev.set_device_id(device_id);
    ev.set_resource_id(resource_id);
    return filter->Filter(ev);
  };
  EXPECT_FALSE(hidden(1701, 1));
  EXPECT_TRUE(hidden(1701, 2));
  EXPECT_FALSE(hidden(1702, 3));
  // host1's quieter threads are not crowded out by host0's busier ones.
  EXPECT_FALSE(hidden(2701, 1));
  EXPECT_FALSE(hidden(2701, 2));
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
