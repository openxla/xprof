/* Copyright 2026 The OpenXLA Authors.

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

#include "xprof/convert/trace_viewer/xchunk_trace_data_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xchunk/xchunk.h"
#include "xla/tsl/profiler/utils/xchunk/xplane_to_xchunk.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/lib/context_types.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/trace_viewer/delta_series/trace_data_to_compressed_delta_series_proto.h"
#include "xprof/convert/trace_viewer/delta_series/zstd_compression.h"
#include "xprof/convert/trace_viewer/trace_events_filter_interface.h"
#include "xprof/convert/trace_viewer/trace_options.h"
#include "xprof/convert/trace_viewer/trace_utils.h"
#include "xprof/convert/trace_viewer/trace_viewer_visibility.h"
#include "xprof/convert/xplane_to_trace_container.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"
#include "plugin/xprof/protobuf/trace_events.pb.h"
#include "plugin/xprof/protobuf/trace_filter_config.pb.h"

namespace xprof {
namespace xchunk {
namespace {

using ::absl_testing::StatusIs;
using ::tensorflow::profiler::ConvertTraceDataToCompressedDeltaSeriesProto;
using ::tensorflow::profiler::ConvertXSpaceToTraceEventsContainer;
using ::tensorflow::profiler::CreateTraceEventsFilterFromTraceOptions;
using ::tensorflow::profiler::DeltaSeriesProtoConversionOptions;
using ::tensorflow::profiler::DeltaSeriesStringTable;
using ::tensorflow::profiler::Device;
using ::tensorflow::profiler::IsGpuDeviceName;
using ::tensorflow::profiler::IsTpuCoreDeviceName;
using ::tensorflow::profiler::TraceDeviceType;
using ::tensorflow::profiler::TraceEvent;
using ::tensorflow::profiler::TraceEventsContainer;
using ::tensorflow::profiler::TraceEventsFilterInterface;
using ::tensorflow::profiler::TraceOptionsToDetails;
using ::tensorflow::profiler::TraceViewerVisibility;
using ::tensorflow::profiler::TraceVisibilityFilter;
using ::tensorflow::profiler::ZstdCompression;
using ::testing::ElementsAre;
using ::testing::EqualsProto;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::tsl::profiler::ContextType;
using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventBuilder;
using ::tsl::profiler::XFlow;
using ::tsl::profiler::XLineBuilder;
using ::tsl::profiler::XPlane;
using ::tsl::profiler::XPlaneBuilder;
using ::tsl::profiler::XSpace;
using ::tsl::profiler::xchunk::kDurationPhaseBeginBit;
using ::tsl::profiler::xchunk::kDurationPhaseCancel;
using ::tsl::profiler::xchunk::kDurationPhaseEndBit;
using ::tsl::profiler::xchunk::StreamingPlaneChunker;
using ::tsl::profiler::xchunk::StreamXSpaceToXChunks;
using ::tsl::profiler::xchunk::TraceViewerProcessId;
using ::tsl::profiler::xchunk::XChunk;
using ::tsl::profiler::xchunk::XChunkEvents;
using ::tsl::profiler::xchunk::XChunkLine;
using ::tsl::profiler::xchunk::XChunkOptions;
using ::tsl::profiler::xchunk::XChunkPlane;
using ::tsl::profiler::xchunk::XChunkStreamHeader;
using ::xprof::Process;
using ::xprof::TraceDataResponse;
using ::xprof::TraceEventSeries;

constexpr int kHostId = 3;

struct TracePid {
  uint32_t id = 0;
  static TracePid HostThreadsPid(int host_id) {
    return {tensorflow::profiler::HostThreadsProcessId(host_id)};
  }
  static TracePid DevicePid(int host_id, int device_id) {
    return {static_cast<uint32_t>(host_id) *
                tensorflow::profiler::kMaxDevicesPerHost +
            tsl::profiler::kFirstDeviceId + static_cast<uint32_t>(device_id)};
  }
  static constexpr uint32_t MaxThreadPoolsPerHost() {
    return tensorflow::profiler::MaxThreadPoolsPerHost();
  }
  uint32_t ToTraceEventDeviceId() const { return id; }
};

class FilteredTraceEventsContainer : public TraceEventsContainer {
 public:
  void CopyTraceMetadata(const tensorflow::profiler::Trace& trace) {
    MergeTrace(trace);
    for (const auto& [device_id, device] : trace.devices()) {
      *MutableDevice(device_id) = device;
    }
  }

  void AddFilteredEvent(const TraceEvent& event) {
    AddArenaEvent(CopyEventToArena(event));
  }
};

std::vector<XChunk> CollectXChunks(const XSpace& space,
                                   absl::string_view hostname, int host_id,
                                   const XChunkOptions& options) {
  std::vector<XChunk> chunks;
  StreamXSpaceToXChunks(space, hostname, host_id, options, [&](XChunk&& chunk) {
    chunks.push_back(std::move(chunk));
  });
  return chunks;
}

// Runs the 3P legacy conversion pipeline (ConvertXSpaceToTraceEventsContainer
// -> Merge -> filter -> ConvertTraceDataToCompressedDeltaSeriesProto) and
// decompresses the resulting TraceDataResponse.
absl::StatusOr<TraceDataResponse> BuildLegacyTraceDataResponse(
    const XSpace& space, absl::string_view hostname, int host_id,
    const XChunkTraceDataOptions& options) {
  TraceEventsContainer host_events;
  ConvertXSpaceToTraceEventsContainer(hostname, space, &host_events);
  TraceEventsContainer shifted_events;
  shifted_events.Merge(std::move(host_events), host_id);

  std::unique_ptr<TraceEventsFilterInterface> options_filter =
      CreateTraceEventsFilterFromTraceOptions(options.trace_options);
  options_filter->SetUp(shifted_events.trace());
  auto visibility_filter = std::make_unique<TraceVisibilityFilter>(
      TraceViewerVisibility::Window::FromEndPoints(options.start_time_ps,
                                                   options.end_time_ps),
      options.resolution, options.trace_options);
  visibility_filter->SetUp(shifted_events.trace());

  FilteredTraceEventsContainer filtered_events;
  filtered_events.CopyTraceMetadata(shifted_events.trace());
  shifted_events.ForAllEvents([&](const TraceEvent& event) {
    if (!options_filter->Filter(event) && !visibility_filter->Filter(event)) {
      filtered_events.AddFilteredEvent(event);
    }
  });

  DeltaSeriesProtoConversionOptions proto_options;
  proto_options.sparse_event_metadata = options.sparse_event_metadata;
  TraceDeviceType device_type = TraceDeviceType::kUnknownDevice;
  for (const auto& [device_id, device] : filtered_events.trace().devices()) {
    if (IsGpuDeviceName(device.name())) {
      device_type = TraceDeviceType::kGpu;
    } else if (IsTpuCoreDeviceName(device.name())) {
      device_type = TraceDeviceType::kTpu;
    } else {
      proto_options.sort_resources_by_name.insert(device_id);
    }
  }
  proto_options.details =
      TraceOptionsToDetails(device_type, options.trace_options);

  absl::StatusOr<std::string> compressed =
      ConvertTraceDataToCompressedDeltaSeriesProto(proto_options,
                                                   filtered_events);
  if (!compressed.ok()) return compressed.status();
  absl::StatusOr<std::string> decompressed =
      ZstdCompression::Decompress(*compressed);
  if (!decompressed.ok()) return decompressed.status();
  TraceDataResponse response;
  if (!response.ParseFromString(*decompressed)) {
    return absl::InternalError("Failed to parse legacy TraceDataResponse.");
  }
  return response;
}

// Canonicalizes a TraceDataResponse by sorting processes, threads, and series
// in a deterministic order and re-interning all string references into a fresh
// string table so two responses with different track traversal orders can be
// compared directly with EqualsProto.
TraceDataResponse CanonicalizeTraceDataResponse(const TraceDataResponse& in) {
  TraceDataResponse out = in;
  auto resolve = [&in](uint32_t ref) -> absl::string_view {
    if (ref < static_cast<uint32_t>(in.interned_strings_size())) {
      return in.interned_strings(ref);
    }
    return "";
  };

  auto* processes = out.mutable_metadata()->mutable_processes();
  std::sort(
      processes->pointer_begin(), processes->pointer_end(),
      [](const Process* a, const Process* b) { return a->id() < b->id(); });
  std::vector<Process> merged_processes;
  for (const Process& proc : *processes) {
    if (!merged_processes.empty() &&
        merged_processes.back().id() == proc.id()) {
      Process& dst = merged_processes.back();
      for (const Thread& t : proc.threads()) {
        *dst.add_threads() = t;
      }
    } else {
      merged_processes.push_back(proc);
    }
  }
  processes->Clear();
  for (Process& proc : merged_processes) {
    *processes->Add() = std::move(proc);
  }
  for (Process& proc : *processes) {
    auto* threads = proc.mutable_threads();
    std::sort(
        threads->pointer_begin(), threads->pointer_end(),
        [](const Thread* a, const Thread* b) { return a->id() < b->id(); });
  }

  // Merge split TraceEventSeries chunks sharing the same (process_id,
  // thread_id) or (process_id, name_ref) so multi-frame splits compare equal.
  absl::c_sort(*out.mutable_complete_events(),
               [](const TraceEventSeries& a, const TraceEventSeries& b) {
                 if (a.metadata().process_id() != b.metadata().process_id()) {
                   return a.metadata().process_id() < b.metadata().process_id();
                 }
                 if (a.metadata().thread_id() != b.metadata().thread_id()) {
                   return a.metadata().thread_id() < b.metadata().thread_id();
                 }
                 const uint64_t ts_a = a.deltas_size() > 0 ? a.deltas(0) : 0;
                 const uint64_t ts_b = b.deltas_size() > 0 ? b.deltas(0) : 0;
                 return ts_a < ts_b;
               });
  auto sort_named = [&resolve](const TraceEventSeries& a,
                               const TraceEventSeries& b) {
    if (a.metadata().process_id() != b.metadata().process_id()) {
      return a.metadata().process_id() < b.metadata().process_id();
    }
    if (resolve(a.metadata().name_ref()) != resolve(b.metadata().name_ref())) {
      return resolve(a.metadata().name_ref()) <
             resolve(b.metadata().name_ref());
    }
    const uint64_t ts_a = a.deltas_size() > 0 ? a.deltas(0) : 0;
    const uint64_t ts_b = b.deltas_size() > 0 ? b.deltas(0) : 0;
    return ts_a < ts_b;
  };
  absl::c_sort(*out.mutable_counter_events(), sort_named);
  absl::c_sort(*out.mutable_async_events(), sort_named);

  DeltaSeriesStringTable table;
  auto reintern_metadata = [&](xprof::TraceEventMetadata* meta) {
    if (meta->flow_category() != 0) {
      meta->set_flow_category(
          table.InternString(resolve(meta->flow_category())));
    }
  };
  for (TraceEventSeries& series : *out.mutable_complete_events()) {
    for (int i = 0; i < series.name_refs_size(); ++i) {
      series.set_name_refs(i, table.InternString(resolve(series.name_refs(i))));
    }
    for (xprof::TraceEventMetadata& meta : *series.mutable_event_metadata()) {
      reintern_metadata(&meta);
    }
  }
  for (TraceEventSeries& series : *out.mutable_counter_events()) {
    series.mutable_metadata()->set_name_ref(
        table.InternString(resolve(series.metadata().name_ref())));
    // XChunk encodes counter values directly in typed columns rather than
    // carrying the legacy stat name in event_stats_ref.
    series.mutable_metadata()->clear_event_stats_ref();
  }
  for (TraceEventSeries& series : *out.mutable_async_events()) {
    series.mutable_metadata()->set_name_ref(
        table.InternString(resolve(series.metadata().name_ref())));
    for (xprof::TraceEventMetadata& meta : *series.mutable_event_metadata()) {
      reintern_metadata(&meta);
    }
  }
  out.clear_interned_strings();
  std::move(table).MoveAllInternedStrings(&out);
  return out;
}

absl::StatusOr<TraceDataResponse> DecodeXchnStream(
    absl::string_view bytes, size_t* num_frames_out = nullptr,
    size_t* max_frame_events_out = nullptr) {
  if (bytes.size() < 4 || bytes.substr(0, 4) != "XCHN") {
    return absl::InvalidArgumentError("Missing XCHN magic header.");
  }
  TraceDataResponse merged;
  size_t offset = 4;
  size_t frame_count = 0;
  size_t max_frame_events = 0;
  bool saw_eos = false;
  while (offset + 4 <= bytes.size()) {
    const uint32_t frame_len =
        static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset])) |
        (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 1])) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 3])) << 24);
    offset += 4;
    if (frame_len == 0) {
      saw_eos = true;
      break;
    }
    if (offset + frame_len > bytes.size()) {
      return absl::InvalidArgumentError("Truncated XCHN frame.");
    }
    absl::StatusOr<std::string> decompressed =
        ZstdCompression::Decompress(bytes.substr(offset, frame_len));
    if (!decompressed.ok()) return decompressed.status();
    TraceDataResponse frame;
    if (!frame.ParseFromString(*decompressed)) {
      return absl::InternalError("Failed to parse frame TraceDataResponse.");
    }
    size_t frame_events = 0;
    for (const TraceEventSeries& s : frame.complete_events()) {
      frame_events += static_cast<size_t>(s.deltas_size());
    }
    for (const TraceEventSeries& s : frame.async_events()) {
      frame_events += static_cast<size_t>(s.deltas_size());
    }
    for (const TraceEventSeries& s : frame.counter_events()) {
      frame_events += static_cast<size_t>(s.deltas_size());
    }
    max_frame_events = std::max(max_frame_events, frame_events);
    merged.MergeFrom(frame);
    offset += frame_len;
    ++frame_count;
  }
  if (!saw_eos || offset != bytes.size()) {
    return absl::InvalidArgumentError("Missing or trailing bytes after EOS.");
  }
  if (num_frames_out != nullptr) {
    *num_frames_out = frame_count;
  }
  if (max_frame_events_out != nullptr) {
    *max_frame_events_out = max_frame_events;
  }
  return merged;
}

XSpace BuildTestXSpace() {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(2);
  plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, 2));
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* group_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kGroupId));
  tsl::profiler::XStatMetadata* step_name_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kStepName));
  tsl::profiler::XStatMetadata* bytes_stat =
      plane.GetOrCreateStatMetadata("bytes_accessed");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/10);
  ops.SetName("XLA Ops");
  ops.SetDisplayId(7);
  ops.SetTimestampNs(1000);
  tsl::profiler::XEventMetadata* fusion =
      plane.GetOrCreateEventMetadata("fusion.1");
  fusion->set_display_name("%fusion.1 = add(...)");
  tsl::profiler::XEventMetadata* copy =
      plane.GetOrCreateEventMetadata("copy.2");
  tsl::profiler::XEventMetadata* step = plane.GetOrCreateEventMetadata("step");
  // Added out of order on purpose: the producer must sort by offset.
  {
    XEventBuilder event = ops.AddEvent(*copy);
    event.SetOffsetPs(300);
    event.SetDurationPs(10);
    event.AddStatValue(*flow_stat, XFlow(42, XFlow::kFlowIn).ToStatValue());
  }
  {
    XEventBuilder event = ops.AddEvent(*fusion);
    event.SetOffsetPs(100);
    event.SetDurationPs(50);
    event.AddStatValue(*flow_stat, XFlow(42, XFlow::kFlowOut).ToStatValue());
    event.AddStatValue(*group_stat, int64_t{5});
    event.AddStatValue(*bytes_stat, int64_t{1024});
  }
  {
    XEventBuilder event = ops.AddEvent(*step);
    event.SetOffsetPs(200);
    event.SetDurationPs(20);
    event.AddStatValue(*step_name_stat, "train step 5");
  }

  XLineBuilder counters = plane.GetOrCreateLine(/*line_id=*/11);
  counters.SetName(tsl::profiler::kCounterEventsLineName);
  counters.SetTimestampNs(1000);
  tsl::profiler::XEventMetadata* memory =
      plane.GetOrCreateEventMetadata("memory_usage");
  tsl::profiler::XStatMetadata* value_stat =
      plane.GetOrCreateStatMetadata("value");
  for (int i = 0; i < 3; ++i) {
    XEventBuilder event = counters.AddEvent(*memory);
    event.SetOffsetPs(100 * i);
    event.AddStatValue(*value_stat, 1.5 * i);
  }
  // Counter event with two arguments: the legacy converter drops it.
  {
    XEventBuilder event = counters.AddEvent(*memory);
    event.SetOffsetPs(1000);
    event.AddStatValue(*value_stat, 9.0);
    event.AddStatValue(*bytes_stat, int64_t{1});
  }

  // An empty line is not announced at all.
  plane.GetOrCreateLine(/*line_id=*/12).SetName("empty");
  return space;
}

XSpace BuildMultiPlaneParityXSpace() {
  XSpace space;
  // 1. TPU device plane with ops, steps, overlay, DMA flows, async flows, and
  // counters.
  {
    XPlaneBuilder tpu(space.add_planes());
    tpu.SetId(0);
    tpu.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, 0));
    tsl::profiler::XStatMetadata* flow_stat = tpu.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kFlow));
    tsl::profiler::XStatMetadata* group_stat = tpu.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kGroupId));
    tsl::profiler::XStatMetadata* step_name_stat = tpu.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kStepName));
    tsl::profiler::XStatMetadata* is_async_stat = tpu.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
    tsl::profiler::XStatMetadata* value_stat =
        tpu.GetOrCreateStatMetadata("value");

    XLineBuilder ops = tpu.GetOrCreateLine(/*line_id=*/1);
    ops.SetName("XLA Ops");
    ops.SetDisplayId(1);
    ops.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* fusion =
        tpu.GetOrCreateEventMetadata("fusion.1");
    fusion->set_display_name("%fusion.1 = add(...)");
    tsl::profiler::XEventMetadata* step = tpu.GetOrCreateEventMetadata("step");
    tsl::profiler::XEventMetadata* async_op =
        tpu.GetOrCreateEventMetadata("async_collective");

    {
      XEventBuilder ev = ops.AddEvent(*fusion);
      ev.SetOffsetPs(100);
      ev.SetDurationPs(80);
      ev.AddStatValue(
          *flow_stat,
          XFlow(10, XFlow::kFlowOut, ContextType::kTfExecutor).ToStatValue());
      ev.AddStatValue(*group_stat, int64_t{5});
    }
    {
      XEventBuilder ev = ops.AddEvent(*step);
      ev.SetOffsetPs(200);
      ev.SetDurationPs(50);
      ev.AddStatValue(*step_name_stat, "train_step_1");
      ev.AddStatValue(*group_stat, int64_t{5});
    }
    {
      XEventBuilder ev = ops.AddEvent(*async_op);
      ev.SetOffsetPs(300);
      ev.SetDurationPs(120);
      ev.AddStatValue(*is_async_stat, int64_t{1});
      ev.AddStatValue(
          *flow_stat,
          XFlow(77, XFlow::kFlowOut, ContextType::kTfExecutor).ToStatValue());
      ev.AddStatValue(*group_stat, int64_t{5});
    }

    // Overlay line (filtered out unless overlay == true).
    XLineBuilder overlay = tpu.GetOrCreateLine(/*line_id=*/2);
    overlay.SetName("TC Overlay");
    overlay.SetDisplayId(2);
    overlay.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* dma_wait =
        tpu.GetOrCreateEventMetadata("dma_wait_op");
    {
      XEventBuilder ev = overlay.AddEvent(*dma_wait);
      ev.SetOffsetPs(150);
      ev.SetDurationPs(30);
      ev.AddStatValue(*group_stat, int64_t{5});
    }

    // DMA line with FLOW_START, FLOW_MID (filtered out by TraceVisibilityFilter
    // unless full_dma == true), and FLOW_END.
    XLineBuilder dma = tpu.GetOrCreateLine(/*line_id=*/3);
    dma.SetName("DMA");
    dma.SetDisplayId(3);
    dma.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* dma_start =
        tpu.GetOrCreateEventMetadata("DMA_start");
    tsl::profiler::XEventMetadata* dma_mid =
        tpu.GetOrCreateEventMetadata("Write");
    tsl::profiler::XEventMetadata* dma_end =
        tpu.GetOrCreateEventMetadata("DMA_done");
    {
      XEventBuilder ev = dma.AddEvent(*dma_start);
      ev.SetOffsetPs(400);
      ev.SetDurationPs(20);
      ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowOut).ToStatValue());
      ev.AddStatValue(*group_stat, int64_t{5});
    }
    {
      XEventBuilder ev = dma.AddEvent(*dma_mid);
      ev.SetOffsetPs(450);
      ev.SetDurationPs(20);
      ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowInOut).ToStatValue());
      ev.AddStatValue(*group_stat, int64_t{5});
    }
    {
      XEventBuilder ev = dma.AddEvent(*dma_end);
      ev.SetOffsetPs(500);
      ev.SetDurationPs(20);
      ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowIn).ToStatValue());
      ev.AddStatValue(*group_stat, int64_t{5});
    }

    // Counter line with both double and uint64 counters.
    XLineBuilder counters = tpu.GetOrCreateLine(/*line_id=*/4);
    counters.SetName(tsl::profiler::kCounterEventsLineName);
    counters.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* hbm_bw =
        tpu.GetOrCreateEventMetadata("hbm_bw");
    tsl::profiler::XEventMetadata* bytes_in_use =
        tpu.GetOrCreateEventMetadata("bytes_in_use");
    for (int i = 0; i < 3; ++i) {
      XEventBuilder ev = counters.AddEvent(*hbm_bw);
      ev.SetOffsetPs(100 * (i + 1));
      ev.AddStatValue(*value_stat, 2.5 * (i + 1));
    }
    for (int i = 0; i < 2; ++i) {
      XEventBuilder ev = counters.AddEvent(*bytes_in_use);
      ev.SetOffsetPs(150 * (i + 1));
      ev.AddStatValue(*value_stat, uint64_t{1024} * (i + 1));
    }
  }

  // 2. Host threads plane (/host:CPU) with 4 threads of varying event counts:
  // thread 10 has 1 event, thread 11 has 4 events, thread 12 has 2 events,
  // thread 13 has 3 events. Top-2 by event count are threads 11 and 13.
  {
    XPlaneBuilder host(space.add_planes());
    host.SetId(1);
    host.SetName(tsl::profiler::kHostThreadsPlaneName);
    tsl::profiler::XStatMetadata* group_stat = host.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kGroupId));
    const int kCounts[4] = {1, 4, 2, 3};
    for (int t = 0; t < 4; ++t) {
      XLineBuilder line = host.GetOrCreateLine(/*line_id=*/10 + t);
      line.SetDisplayId(10 + t);
      line.SetName(absl::StrCat("worker_thread_", 3 - t));
      line.SetTimestampNs(1000);
      tsl::profiler::XEventMetadata* host_op =
          host.GetOrCreateEventMetadata(absl::StrCat("host_op_", t));
      for (int e = 0; e < kCounts[t]; ++e) {
        XEventBuilder ev = line.AddEvent(*host_op);
        ev.SetOffsetPs(100 * (e + 1) + t * 10);
        ev.SetDurationPs(25);
        ev.AddStatValue(*group_stat, int64_t{t == 1 ? 5 : 6});
      }
    }
  }

  // 3. Custom plane.
  {
    XPlaneBuilder custom(space.add_planes());
    custom.SetId(0);
    custom.SetName(
        absl::StrCat(tsl::profiler::kCustomPlanePrefix, "MyCustomPlane"));
    tsl::profiler::XStatMetadata* group_stat = custom.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kGroupId));
    XLineBuilder line = custom.GetOrCreateLine(/*line_id=*/20);
    line.SetDisplayId(20);
    line.SetName("custom_line");
    line.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* custom_op =
        custom.GetOrCreateEventMetadata("custom_event");
    XEventBuilder ev = line.AddEvent(*custom_op);
    ev.SetOffsetPs(250);
    ev.SetDurationPs(40);
    ev.AddStatValue(*group_stat, int64_t{5});
  }
  return space;
}

// Builds a `/host:CPU` plane with one line per `(tid, thread name)` entry of
// `threads`, each carrying `events_per_line` events.
XPlane BuildHostThreadsPlane(
    const std::vector<std::pair<int64_t, std::string>>& threads,
    int events_per_line) {
  XPlane plane;
  XPlaneBuilder host(&plane);
  host.SetId(1);
  host.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XEventMetadata* ev_meta =
      host.GetOrCreateEventMetadata("host_op");
  for (const auto& [tid, name] : threads) {
    XLineBuilder line = host.GetOrCreateLine(tid);
    line.SetDisplayId(tid);
    line.SetName(name);
    line.SetTimestampNs(1);
    for (int e = 0; e < events_per_line; ++e) {
      XEventBuilder ev = line.AddEvent(*ev_meta);
      ev.SetOffsetPs(100 * (e + 1));
      ev.SetDurationPs(20);
    }
  }
  return plane;
}

TEST(XChunkTraceDataBuilderTest, BuildsTraceDataResponseFromXSpace) {
  const XSpace space = BuildTestXSpace();
  XChunkOptions options;
  options.max_events_per_chunk = 2;
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  std::vector<std::optional<TraceDataResponse>> increments;
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, options)) {
    ASSERT_OK(builder.Consume(chunk));
    if (chunk.has_events() && chunk.events().last_chunk()) {
      increments.push_back(builder.Flush());
    }
  }
  // Streaming: the ops thread was flushed as soon as its last chunk arrived,
  // before the counter line and the end of the stream. The process metadata
  // follows once every line of the plane is complete.
  ASSERT_THAT(increments, SizeIs(2));
  ASSERT_TRUE(increments[0].has_value());
  EXPECT_THAT(increments[0]->complete_events(), SizeIs(1));
  EXPECT_THAT(increments[0]->metadata().processes(), SizeIs(0));
  ASSERT_TRUE(increments[1].has_value());
  EXPECT_THAT(increments[1]->complete_events(), SizeIs(0));
  EXPECT_THAT(increments[1]->metadata().processes(), SizeIs(1));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse rest, builder.Finish());
  EXPECT_THAT(rest.complete_events(), SizeIs(0));  // already flushed
  ASSERT_THAT(rest.counter_events(), SizeIs(1));
  EXPECT_THAT(rest.metadata().processes(), SizeIs(0));  // already announced

  // A client appends the increments: interned string ids are global.
  TraceDataResponse response = *increments[0];
  response.MergeFrom(*increments[1]);
  response.MergeFrom(rest);
  const uint32_t pid = kHostId * tsl::profiler::kMaxDevicesPerHost +
                       tsl::profiler::kFirstDeviceId + 2;
  const Process& process = response.metadata().processes(0);
  EXPECT_EQ(process.id(), pid);
  EXPECT_EQ(process.name(), "myhost /device:TPU:2");
  ASSERT_THAT(process.threads(), SizeIs(1));
  EXPECT_EQ(process.threads(0).id(), 7);
  EXPECT_EQ(process.threads(0).name(), "XLA Ops");
  EXPECT_EQ(process.threads(0).sort_index(), 7);

  const TraceEventSeries& ops = response.complete_events(0);
  EXPECT_EQ(ops.metadata().process_id(), pid);
  EXPECT_EQ(ops.metadata().thread_id(), 7);
  EXPECT_THAT(ops.deltas(), ElementsAre(1000100, 100, 100));
  EXPECT_THAT(ops.durations(), ElementsAre(50, 20, 10));
  ASSERT_THAT(ops.name_refs(), SizeIs(3));
  EXPECT_EQ(response.interned_strings(ops.name_refs(0)),
            "%fusion.1 = add(...)");
  EXPECT_EQ(response.interned_strings(ops.name_refs(1)), "train step 5");
  EXPECT_EQ(response.interned_strings(ops.name_refs(2)), "copy.2");
  ASSERT_THAT(ops.event_metadata(), SizeIs(3));
  EXPECT_EQ(ops.event_metadata(0).flow_id(), 42);
  EXPECT_EQ(ops.event_metadata(0).group_id(), 5);
  EXPECT_EQ(ops.event_metadata(1).flow_id(), 0);
  EXPECT_EQ(ops.event_metadata(2).flow_id(), 42);

  const TraceEventSeries& memory = response.counter_events(0);
  EXPECT_EQ(memory.metadata().process_id(), pid);
  EXPECT_EQ(response.interned_strings(memory.metadata().name_ref()),
            "memory_usage");
  EXPECT_THAT(memory.deltas(), ElementsAre(1000000, 100, 100));
  EXPECT_THAT(memory.durations(), SizeIs(0));
  EXPECT_EQ(memory.event_metadata(1).counter_value_double(), 1.5);

  EXPECT_EQ(response.full_timespan_start_ps(), 1000000);
  EXPECT_EQ(response.full_timespan_end_ps(), 1000310);
}

TEST(XChunkTraceDataBuilderTest, DownsamplesWithResolution) {
  const XSpace space = BuildTestXSpace();
  XChunkTraceDataOptions options;
  options.resolution = 1;  // at most ~1 visible event per row and time bucket
  XChunkTraceDataBuilder builder(options);
  EXPECT_FALSE(builder.streaming());
  StreamXSpaceToXChunks(
      space, "myhost", kHostId, XChunkOptions{},
      [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  EXPECT_FALSE(builder.Flush().has_value());
  EXPECT_THAT(builder.FlushCompressedFrame(false),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse response, builder.Finish());
  ASSERT_THAT(response.complete_events(), SizeIs(1));
  EXPECT_LT(response.complete_events(0).deltas_size(), 3);
  // The metadata still lists every thread.
  ASSERT_THAT(response.metadata().processes(), SizeIs(1));
  EXPECT_THAT(response.metadata().processes(0).threads(), SizeIs(1));
}

TEST(XChunkTraceDataBuilderTest, FlushCompressedFrameProducesValidXchn) {
  XSpace space;
  for (int i = 0; i < 2; ++i) {
    XPlaneBuilder plane(space.add_planes());
    plane.SetId(i);
    plane.SetName(absl::StrCat("/device:TPU:", i));
    XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/10 + i);
    ops.SetDisplayId(10 + i);
    ops.SetName("XLA Ops");
    ops.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* meta =
        plane.GetOrCreateEventMetadata(absl::StrCat("op_", i));
    XEventBuilder event = ops.AddEvent(*meta);
    event.SetOffsetPs(1000 * (i + 1));
    event.SetDurationPs(500);
  }

  XChunkTraceDataBuilder framed_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder single_shot_builder(XChunkTraceDataOptions{});
  std::string streamed_bytes;
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(framed_builder.Consume(chunk));
    ASSERT_OK(single_shot_builder.Consume(chunk));
    if (chunk.has_events() && chunk.events().last_chunk()) {
      ASSERT_OK_AND_ASSIGN(std::string f,
                           framed_builder.FlushCompressedFrame(false));
      streamed_bytes.append(f);
    }
  }
  ASSERT_OK_AND_ASSIGN(std::string final_f,
                       framed_builder.FlushCompressedFrame(true));
  streamed_bytes.append(final_f);

  size_t frame_count = 0;
  ASSERT_OK_AND_ASSIGN(TraceDataResponse merged_response,
                       DecodeXchnStream(streamed_bytes, &frame_count));
  // Two intermediate event frames plus one final timespan frame.
  EXPECT_EQ(frame_count, 3u);
  EXPECT_THAT(merged_response.complete_events(), SizeIs(2));

  ASSERT_OK_AND_ASSIGN(const std::string compressed_single,
                       single_shot_builder.FinishCompressed());
  ASSERT_OK_AND_ASSIGN(const std::string decompressed_single,
                       ZstdCompression::Decompress(compressed_single));
  // FinishCompressed() must serialize header fields before field 1
  // (complete_events, wire tag 0x0a).
  ASSERT_FALSE(decompressed_single.empty());
  EXPECT_NE(static_cast<uint8_t>(decompressed_single[0]), 0x0a);
  TraceDataResponse single_response;
  ASSERT_TRUE(single_response.ParseFromString(decompressed_single));
  EXPECT_THAT(CanonicalizeTraceDataResponse(merged_response),
              EqualsProto(CanonicalizeTraceDataResponse(single_response)));
}

TEST(XChunkTraceDataBuilderTest, MatchesLegacyConversionAcrossTraceOptions) {
  const XSpace space = BuildMultiPlaneParityXSpace();
  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});

  auto run_xchunk = [&](const XChunkTraceDataOptions& opts)
      -> absl::StatusOr<TraceDataResponse> {
    XChunkTraceDataBuilder builder(opts);
    for (const XChunk& chunk : chunks) {
      if (absl::Status s = builder.Consume(chunk); !s.ok()) return s;
    }
    return builder.Finish();
  };

  // 1. Default TraceOptions (overlay = false, full_dma = false).
  {
    XChunkTraceDataOptions opts;
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse xchunk_resp, run_xchunk(opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy)));
  }

  // 2. full_dma = true retains the FLOW_MID DMA event that default filters out.
  {
    XChunkTraceDataOptions default_opts;
    XChunkTraceDataOptions full_dma_opts;
    full_dma_opts.trace_options.full_dma = true;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse default_resp,
                         run_xchunk(default_opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse full_dma_resp,
                         run_xchunk(full_dma_opts));
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy_full_dma,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, full_dma_opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(full_dma_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy_full_dma)));

    auto find_dma_count = [](const TraceDataResponse& resp) {
      for (const TraceEventSeries& s : resp.complete_events()) {
        if (s.metadata().thread_id() == 3) return s.deltas_size();
      }
      return 0;
    };
    EXPECT_EQ(find_dma_count(default_resp), 2);
    EXPECT_EQ(find_dma_count(full_dma_resp), 3);
  }

  // 3. overlay = true retains the TC Overlay track.
  {
    XChunkTraceDataOptions opts;
    opts.trace_options.overlay = true;
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse xchunk_resp, run_xchunk(opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy)));
  }

  // 4. max_host_threads = 2 keeps only the top-2 host threads by event count.
  {
    XChunkTraceDataOptions opts;
    opts.trace_options.max_host_threads = 2;
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse xchunk_resp, run_xchunk(opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy)));
  }

  // 5. selected_group_ids = {5} keeps only events with group_id == 5.
  {
    XChunkTraceDataOptions opts;
    opts.trace_options.selected_group_ids = {5};
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse xchunk_resp, run_xchunk(opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy)));
  }

  // 6. Downsampling (resolution = 2).
  {
    XChunkTraceDataOptions opts;
    opts.resolution = 2;
    ASSERT_OK_AND_ASSIGN(
        TraceDataResponse legacy,
        BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse xchunk_resp, run_xchunk(opts));
    EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
                EqualsProto(CanonicalizeTraceDataResponse(legacy)));
  }
}

TEST(XChunkTraceDataBuilderTest,
     StreamedFramesMatchNonStreamedWithMaxHostThreads) {
  const XSpace space = BuildMultiPlaneParityXSpace();
  XChunkTraceDataOptions opts;
  opts.trace_options.max_host_threads = 2;

  ASSERT_OK_AND_ASSIGN(
      TraceDataResponse expected_legacy,
      BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));

  // 1. Stream via CollectXChunks flushing after every completed line.
  {
    XChunkTraceDataBuilder builder(opts);
    std::string streamed_bytes;
    for (const XChunk& chunk :
         CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
      ASSERT_OK(builder.Consume(chunk));
      if (chunk.has_events() && chunk.events().last_chunk()) {
        ASSERT_OK_AND_ASSIGN(std::string frame,
                             builder.FlushCompressedFrame(false));
        streamed_bytes.append(frame);
      }
    }
    ASSERT_OK_AND_ASSIGN(std::string eos, builder.FlushCompressedFrame(true));
    streamed_bytes.append(eos);

    ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp,
                         DecodeXchnStream(streamed_bytes));
    EXPECT_THAT(CanonicalizeTraceDataResponse(streamed_resp),
                EqualsProto(CanonicalizeTraceDataResponse(expected_legacy)));
  }

  // 2. Stream via StreamingPlaneChunker (where plane header has no lines and
  // line.NumEvents() is accumulated dynamically as chunks arrive), calling
  // FlushCompressedFrame(false) after every single line!
  {
    XChunkTraceDataBuilder builder(opts);
    std::string streamed_bytes;
    {
      XChunk header;
      header.mutable_stream_header()->set_hostname("myhost");
      header.mutable_stream_header()->set_host_id(kHostId);
      ASSERT_OK(builder.Consume(header));
    }
    int next_custom_plane_index = 0;
    for (int p = 0; p < space.planes_size(); ++p) {
      const XPlane& plane = space.planes(p);
      const uint32_t pid =
          TraceViewerProcessId(plane, kHostId, &next_custom_plane_index);
      const std::string proc_name = absl::StrCat("myhost ", plane.name());
      XChunkOptions chunk_opts;
      chunk_opts.max_events_per_chunk = 2;
      StreamingPlaneChunker chunker(
          plane, /*plane_index=*/p, pid, proc_name, kHostId, chunk_opts,
          [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
      for (int l = 0; l < plane.lines_size(); ++l) {
        chunker.ChunkLine(
            plane.lines(l), /*start_time_ns=*/0,
            [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); },
            /*is_last_slice=*/true);
        ASSERT_OK_AND_ASSIGN(std::string frame,
                             builder.FlushCompressedFrame(false));
        streamed_bytes.append(frame);
      }
    }
    {
      XChunk end;
      end.mutable_end();
      ASSERT_OK(builder.Consume(end));
    }
    ASSERT_OK_AND_ASSIGN(std::string eos, builder.FlushCompressedFrame(true));
    streamed_bytes.append(eos);

    ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp,
                         DecodeXchnStream(streamed_bytes));
    EXPECT_THAT(CanonicalizeTraceDataResponse(streamed_resp),
                EqualsProto(CanonicalizeTraceDataResponse(expected_legacy)));
  }
}

TEST(XChunkTraceDataBuilderTest,
     FlushCompressedFrameHonorsOpenEndedStartTimeWindow) {
  XSpace space;
  for (int i = 0; i < 2; ++i) {
    XPlaneBuilder plane(space.add_planes());
    plane.SetId(i);
    plane.SetName(absl::StrCat("/device:TPU:", i));
    XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/10 + i);
    ops.SetDisplayId(10 + i);
    ops.SetName("XLA Ops");
    ops.SetTimestampNs(1);  // 1000 ps base
    tsl::profiler::XEventMetadata* meta =
        plane.GetOrCreateEventMetadata(absl::StrCat("op_", i));
    // Early event at 1100..1150 ps (before start_time_ps = 2000 ps).
    {
      XEventBuilder ev = ops.AddEvent(*meta);
      ev.SetOffsetPs(100);
      ev.SetDurationPs(50);
    }
    // Late event at (2500 + 1000*i) ps (after start_time_ps = 2000 ps).
    {
      XEventBuilder ev = ops.AddEvent(*meta);
      ev.SetOffsetPs(1500 + 1000 * i);
      ev.SetDurationPs(50);
    }
  }

  XChunkTraceDataOptions opts;
  opts.start_time_ps = 2000;
  opts.end_time_ps = std::nullopt;  // Open upper bound
  XChunkTraceDataBuilder builder(opts);
  std::string streamed_bytes;
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
    if (chunk.has_events() && chunk.events().last_chunk()) {
      ASSERT_OK_AND_ASSIGN(std::string frame,
                           builder.FlushCompressedFrame(false));
      streamed_bytes.append(frame);
    }
  }
  ASSERT_OK_AND_ASSIGN(std::string eos, builder.FlushCompressedFrame(true));
  streamed_bytes.append(eos);

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp,
                       DecodeXchnStream(streamed_bytes));
  ASSERT_THAT(resp.complete_events(), SizeIs(2));
  EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(2500));
  EXPECT_THAT(resp.complete_events(1).deltas(), ElementsAre(3500));
}

TEST(XChunkTraceDataBuilderTest, DeduplicatesPhasedSplitSpansAtSameTimestamp) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(100);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("phased_op");
    plane->add_event_names("other_op");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(1);  // 1000 ps
    line->set_num_events(4);
    ASSERT_OK(builder.Consume(plane_chunk));
  }

  // Chunk 0 (not last_chunk): phased_op BeginBit twice at offset
  // 500 ps.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(2);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(100 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(100 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(ev_chunk));
  }

  // Chunk 1 (last_chunk): phased_op EndBit and other_op BeginBit at the same
  // offset 500 ps.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(1);
    ev->set_last_chunk(true);
    ev->set_num_events(2);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(100 | kDurationPhaseEndBit);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(80 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string end_frame,
                       builder.FlushCompressedFrame(true));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(end_frame));
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  // Only 2 events should be emitted at timestamp 1500 ps: phased_op (with
  // kDurationPhaseEndBit winning over the begin pieces) and other_op.
  ASSERT_THAT(series.deltas(), ElementsAre(1500, 0));
  EXPECT_THAT(series.durations(), ElementsAre(100 | kDurationPhaseEndBit,
                                              80 | kDurationPhaseBeginBit));
}

TEST(XChunkTraceDataBuilderTest, CancelWinsOverOtherPiecesOfSplitSpan) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(100);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("phased_op");
    plane->add_event_names("other_op");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(1);  // 1000 ps
    line->set_num_events(4);
    ASSERT_OK(builder.Consume(plane_chunk));
  }

  // Chunk 0 (not last_chunk): phased_op BeginBit twice at offset
  // 500 ps.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(2);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(100 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(100 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(ev_chunk));
  }

  // Chunk 1 (last_chunk): phased_op cancellation, shorter than its begin
  // pieces, and other_op BeginBit at the same offset 500 ps.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(1);
    ev->set_last_chunk(true);
    ev->set_num_events(2);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(60 | kDurationPhaseCancel);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(80 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string end_frame,
                       builder.FlushCompressedFrame(true));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(end_frame));
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  // Only 2 events should be emitted at timestamp 1500 ps, longest first:
  // other_op and phased_op, with the cancellation winning over the longer
  // begin pieces.
  ASSERT_THAT(series.deltas(), ElementsAre(1500, 0));
  EXPECT_THAT(series.durations(), ElementsAre(80 | kDurationPhaseBeginBit,
                                              60 | kDurationPhaseCancel));
}

TEST(XChunkTraceDataBuilderTest,
     CancelIgnoresUpperDurationBoundOfCustomFilter) {
  // Keeps events shorter than 200 ps (the filter takes milliseconds).
  XChunkTraceDataOptions options;
  tensorflow::profiler::TraceFilterConfig filter_config;
  tensorflow::profiler::TraceEventFilter* duration_filter =
      filter_config.add_trace_event_filters();
  duration_filter->set_field_name("duration");
  duration_filter->set_op_id(tensorflow::profiler::TraceEventFilter::OP_LT);
  duration_filter->set_double_value(200 / 1e9);
  options.trace_options.trace_filter_config = filter_config;
  XChunkTraceDataBuilder builder(options);
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(100);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("phased_op");
    plane->add_event_names("other_op");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(1);  // 1000 ps
    line->set_num_events(4);
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  // The 300 ps cancellation of phased_op is kept over its shorter begin piece,
  // while other_op is dropped when 300 ps long and kept when 100 ps long.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(4);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(100 | kDurationPhaseBeginBit);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(300 | kDurationPhaseCancel);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(500);
    ev->add_duration_ps(300);
    ev->add_event_metadata_index(1);
    ev->add_offset_ps_deltas(1000);
    ev->add_duration_ps(100);
    ev->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string end_frame,
                       builder.FlushCompressedFrame(true));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(end_frame));
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  ASSERT_THAT(series.deltas(), ElementsAre(1500, 1500));
  EXPECT_THAT(series.durations(), ElementsAre(300 | kDurationPhaseCancel, 100));
}

TEST(XChunkTraceDataBuilderTest, CancelDoesNotWidenFullTimespan) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(100);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("phased_op");
    plane->add_event_names("other_op");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(1);  // 1000 ps
    line->set_num_events(2);
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  // The cancellation of phased_op over [1000, 6000] ps is emitted, but only
  // other_op over [3000, 3100] ps bounds the trace.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(2);
    ev->add_offset_ps_deltas(0);
    ev->add_duration_ps(5000 | kDurationPhaseCancel);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(2000);
    ev->add_duration_ps(100);
    ev->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  EXPECT_THAT(resp.complete_events(0).durations(),
              ElementsAre(5000 | kDurationPhaseCancel, 100));
  EXPECT_EQ(resp.full_timespan_start_ps(), 3000);
  EXPECT_EQ(resp.full_timespan_end_ps(), 3100);
}

TEST(XChunkTraceDataBuilderTest,
     MultiHostStreamingRebasesPlaneIndicesAndUpgradesDetailsDeviceType) {
  // Host 0 has only a /host:CPU plane (kUnknownDevice).
  XSpace host0_space;
  {
    XPlaneBuilder host(host0_space.add_planes());
    host.SetId(1);
    host.SetName(tsl::profiler::kHostThreadsPlaneName);
    XLineBuilder line = host.GetOrCreateLine(/*line_id=*/10);
    line.SetDisplayId(10);
    line.SetName("cpu_thread");
    line.SetTimestampNs(1);
    tsl::profiler::XEventMetadata* meta =
        host.GetOrCreateEventMetadata("cpu_op");
    XEventBuilder ev = line.AddEvent(*meta);
    ev.SetOffsetPs(100);
    ev.SetDurationPs(20);
  }

  // Host 1 has a /device:TPU:0 plane (kTpu).
  XSpace host1_space;
  {
    XPlaneBuilder tpu(host1_space.add_planes());
    tpu.SetId(0);
    tpu.SetName("/device:TPU:0");
    XLineBuilder line = tpu.GetOrCreateLine(/*line_id=*/20);
    line.SetDisplayId(20);
    line.SetName("XLA Ops");
    line.SetTimestampNs(1);
    tsl::profiler::XEventMetadata* meta =
        tpu.GetOrCreateEventMetadata("tpu_op");
    XEventBuilder ev = line.AddEvent(*meta);
    ev.SetOffsetPs(200);
    ev.SetDurationPs(30);
  }

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  std::string streamed_bytes;

  for (const XChunk& chunk :
       CollectXChunks(host0_space, "host0", /*host_id=*/0, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string host0_frame,
                       builder.FlushCompressedFrame(false));
  streamed_bytes.append(host0_frame);

  for (const XChunk& chunk :
       CollectXChunks(host1_space, "host1", /*host_id=*/1, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string host1_frame,
                       builder.FlushCompressedFrame(true));
  streamed_bytes.append(host1_frame);

  EXPECT_EQ(builder.num_planes(), 2u);
  ASSERT_OK_AND_ASSIGN(TraceDataResponse merged,
                       DecodeXchnStream(streamed_bytes));
  EXPECT_THAT(merged.metadata().processes(), SizeIs(2));
  EXPECT_THAT(merged.complete_events(), SizeIs(2));

  // Verify that TPU-specific details ("full_dma") were emitted when host 1
  // upgraded the device type from kUnknownDevice to kTpu.
  bool saw_full_dma_detail = false;
  for (const auto& d : merged.details()) {
    if (d.name() == "full_dma") {
      saw_full_dma_detail = true;
      break;
    }
  }
  EXPECT_TRUE(saw_full_dma_detail);
}

TEST(XChunkTraceDataBuilderTest,
     DynamicLineFlushAnnouncesLateThreadsAndRebasesLateTimestampNs) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(200);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("op_a");
    plane->add_event_names("op_b");
    ASSERT_OK(builder.Consume(plane_chunk));
  }

  // Dynamic line 1 arrives with timestamp_ns == 0 on chunk 0, and then
  // timestamp_ns == 5 (5000 ps) on chunk 1.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(20);
    ev->add_event_metadata_index(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("Line 1");
    li.set_display_name("Line 1");
    li.set_timestamp_ns(0);
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(1);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(200);
    ev->add_duration_ps(30);
    ev->add_event_metadata_index(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("Line 1");
    li.set_display_name("Line 1");
    li.set_timestamp_ns(5);  // 5000 ps base
    ASSERT_OK(builder.Consume(ev_chunk));
  }

  // First Flush() announces Process 200 with Thread 1 and emits Line 1 with
  // both chunks rebased to 5000 ps (5100 ps and 5200 ps).
  std::optional<TraceDataResponse> flush1 = builder.Flush();
  ASSERT_TRUE(flush1.has_value());
  ASSERT_THAT(flush1->metadata().processes(), SizeIs(1));
  ASSERT_THAT(flush1->metadata().processes(0).threads(), SizeIs(1));
  EXPECT_EQ(flush1->metadata().processes(0).threads(0).id(), 1);
  ASSERT_THAT(flush1->complete_events(), SizeIs(1));
  EXPECT_THAT(flush1->complete_events(0).deltas(), ElementsAre(5100, 100));

  // Dynamic line 2 arrives after Process 200 was already announced.
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(2);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(300);
    ev->add_duration_ps(40);
    ev->add_event_metadata_index(1);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(2);
    li.set_display_id(2);
    li.set_name("Line 2");
    li.set_display_name("Line 2");
    li.set_timestamp_ns(5);
    ASSERT_OK(builder.Consume(ev_chunk));
  }

  // Second Flush() incrementally announces Thread 2 on Process 200!
  std::optional<TraceDataResponse> flush2 = builder.Flush();
  ASSERT_TRUE(flush2.has_value());
  ASSERT_THAT(flush2->metadata().processes(), SizeIs(1));
  ASSERT_THAT(flush2->metadata().processes(0).threads(), SizeIs(1));
  EXPECT_EQ(flush2->metadata().processes(0).threads(0).id(), 2);
  ASSERT_THAT(flush2->complete_events(), SizeIs(1));
  EXPECT_THAT(flush2->complete_events(0).deltas(), ElementsAre(5300));

  // Finish() does not re-emit already-flushed tracks or threads, and reports
  // the rebased timespan [5100, 5340].
  ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp, builder.Finish());
  EXPECT_THAT(finish_resp.complete_events(), SizeIs(0));
  EXPECT_THAT(finish_resp.metadata().processes(), SizeIs(0));
  EXPECT_EQ(finish_resp.full_timespan_start_ps(), 5100);
  EXPECT_EQ(finish_resp.full_timespan_end_ps(), 5340);
}

TEST(XChunkTraceDataBuilderTest,
     FlushCompressedFrameFollowedByFinishDoesNotDuplicateTracks) {
  const XSpace space = BuildTestXSpace();
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  bool flushed_ops = false;
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
    if (!flushed_ops && chunk.has_events() && chunk.events().last_chunk()) {
      ASSERT_OK_AND_ASSIGN(std::string frame,
                           builder.FlushCompressedFrame(false));
      EXPECT_FALSE(frame.empty());
      flushed_ops = true;
    }
  }

  // Finish() emits only the remaining un-flushed counter events, not the
  // already-flushed complete_events or process metadata.
  ASSERT_OK_AND_ASSIGN(TraceDataResponse rest, builder.Finish());
  EXPECT_THAT(rest.complete_events(), SizeIs(0));
  EXPECT_THAT(rest.metadata().processes(), SizeIs(0));
  EXPECT_THAT(rest.counter_events(), SizeIs(1));
}

TEST(XChunkTraceDataBuilderTest,
     IncrementalNewEventDisplayNamesSyncWithSparsePlaneHeader) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(300);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("raw_op_0");
    plane->add_event_names("raw_op_1");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(1);
    line->set_num_events(2);
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(2);
    ev->new_event_names_vec = {"raw_op_2"};
    ev->new_event_display_names_vec = {"pretty_op_2"};
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(10);
    ev->add_event_metadata_index(0);
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(10);
    ev->add_event_metadata_index(2);  // refers to newly added raw_op_2
    ASSERT_OK(builder.Consume(ev_chunk));
  }

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  ASSERT_THAT(series.name_refs(), SizeIs(2));
  EXPECT_EQ(resp.interned_strings(series.name_refs(0)), "raw_op_0");
  EXPECT_EQ(resp.interned_strings(series.name_refs(1)), "pretty_op_2");
}

TEST(XChunkTraceDataBuilderTest, RejectsMalformedEventChunks) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(400);
    plane->set_process_name("myhost /device:TPU:0");
    plane->add_event_names("op_0");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_num_events(1);
    ASSERT_OK(builder.Consume(plane_chunk));
  }

  // 1. Out-of-bounds event_metadata_index.
  {
    XChunk bad_index;
    XChunkEvents* ev = bad_index.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(10);
    ev->add_event_metadata_index(5);  // plane only has 1 event name
    EXPECT_THAT(builder.Consume(bad_index),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 2. Truncated duration_ps column relative to offset_ps_deltas.
  {
    XChunk mismatched_cols;
    XChunkEvents* ev = mismatched_cols.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);
    ev->add_event_metadata_index(0);
    // duration_ps is missing!
    EXPECT_THAT(builder.Consume(mismatched_cols),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 3. Sparse columns with more event indices than values (only reachable by
  // writing the public `SparseColumn` vectors directly).
  auto make_sparse_mismatch = [](absl::FunctionRef<void(XChunkEvents*)> skew) {
    XChunk chunk;
    XChunkEvents* ev = chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(10);
    ev->add_event_metadata_index(0);
    skew(ev);
    return chunk;
  };
  EXPECT_THAT(builder.Consume(make_sparse_mismatch([](XChunkEvents* ev) {
    ev->mutable_flow()->event_indices.push_back(0);
  })),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(builder.Consume(make_sparse_mismatch([](XChunkEvents* ev) {
    ev->mutable_name_override()->event_indices.push_back(0);
  })),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(builder.Consume(make_sparse_mismatch([](XChunkEvents* ev) {
    ev->mutable_counter_double()->value_items.push_back(1.0);
  })),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(XChunkTraceDataBuilderTest,
     SeparatesCollidingCounterAndAsyncTrackNamesInFlushCompressedFrame) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XStatMetadata* value_stat =
      plane.GetOrCreateStatMetadata("value");

  tsl::profiler::XEventMetadata* shared =
      plane.GetOrCreateEventMetadata("shared_metric");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1);
  {
    XEventBuilder ev = ops.AddEvent(*shared);
    ev.SetOffsetPs(200);
    ev.SetDurationPs(50);
    ev.AddStatValue(*is_async_stat, int64_t{1});
    ev.AddStatValue(*flow_stat, XFlow(11, XFlow::kFlowOut).ToStatValue());
  }

  XLineBuilder counters = plane.GetOrCreateLine(/*line_id=*/2);
  counters.SetName(tsl::profiler::kCounterEventsLineName);
  counters.SetTimestampNs(1);
  {
    XEventBuilder ev = counters.AddEvent(*shared);
    ev.SetOffsetPs(100);
    ev.AddStatValue(*value_stat, 42.0);
  }

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string xchn, builder.FlushCompressedFrame(true));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(xchn));

  ASSERT_THAT(resp.counter_events(), SizeIs(1));
  ASSERT_THAT(resp.async_events(), SizeIs(1));
  EXPECT_EQ(resp.interned_strings(resp.counter_events(0).metadata().name_ref()),
            "shared_metric");
  EXPECT_THAT(resp.counter_events(0).deltas(), ElementsAre(1100));
  EXPECT_EQ(resp.counter_events(0).event_metadata(0).counter_value_double(),
            42.0);

  EXPECT_EQ(resp.interned_strings(resp.async_events(0).metadata().name_ref()),
            "shared_metric");
  EXPECT_THAT(resp.async_events(0).deltas(), ElementsAre(1200));
  EXPECT_THAT(resp.async_events(0).durations(), ElementsAre(50));
  EXPECT_EQ(resp.async_events(0).event_metadata(0).flow_id(), 11);
}

TEST(XChunkTraceDataBuilderTest, RemapTraceDataResponseStringsUnifiesShards) {
  TraceDataResponse shard_a;
  shard_a.add_interned_strings("");
  shard_a.add_interned_strings("op_a");
  shard_a.add_interned_strings("stats_a");
  shard_a.add_interned_strings("flow_cat");
  {
    TraceEventSeries* complete = shard_a.add_complete_events();
    complete->mutable_metadata()->set_name_ref(1);
    complete->mutable_metadata()->set_event_stats_ref(2);
    complete->add_name_refs(1);
    complete->add_event_metadata()->set_flow_category(3);
  }

  TraceDataResponse shard_b;
  shard_b.add_interned_strings("");
  shard_b.add_interned_strings("flow_cat");
  shard_b.add_interned_strings("counter_b");
  shard_b.add_interned_strings("async_b");
  {
    TraceEventSeries* counter = shard_b.add_counter_events();
    counter->mutable_metadata()->set_name_ref(2);
    TraceEventSeries* async = shard_b.add_async_events();
    async->mutable_metadata()->set_name_ref(3);
    async->add_name_refs(3);
    async->add_event_metadata()->set_flow_category(1);
  }

  DeltaSeriesStringTable string_table;
  RemapTraceDataResponseStrings(&shard_a, &string_table);
  RemapTraceDataResponseStrings(&shard_b, &string_table);
  EXPECT_THAT(shard_a.interned_strings(), IsEmpty());
  EXPECT_THAT(shard_b.interned_strings(), IsEmpty());

  TraceDataResponse merged;
  *merged.add_complete_events() = shard_a.complete_events(0);
  *merged.add_counter_events() = shard_b.counter_events(0);
  *merged.add_async_events() = shard_b.async_events(0);
  std::move(string_table).MoveAllInternedStrings(&merged);

  EXPECT_EQ(
      merged.interned_strings(merged.complete_events(0).metadata().name_ref()),
      "op_a");
  EXPECT_EQ(merged.interned_strings(
                merged.complete_events(0).metadata().event_stats_ref()),
            "stats_a");
  EXPECT_EQ(merged.interned_strings(merged.complete_events(0).name_refs(0)),
            "op_a");
  const uint32_t flow_cat_a =
      merged.complete_events(0).event_metadata(0).flow_category();
  const uint32_t flow_cat_b =
      merged.async_events(0).event_metadata(0).flow_category();
  EXPECT_EQ(flow_cat_a, flow_cat_b);
  EXPECT_EQ(merged.interned_strings(flow_cat_a), "flow_cat");
  EXPECT_EQ(
      merged.interned_strings(merged.counter_events(0).metadata().name_ref()),
      "counter_b");
  EXPECT_EQ(
      merged.interned_strings(merged.async_events(0).metadata().name_ref()),
      "async_b");
}

TEST(XChunkTraceDataBuilderTest,
     FlushCompressedFrameCapsHeldHostTrackEventsPerFrame) {
  // Emit a /host:CPU plane with 270,000 events (> kMaxEventsPerXchnFrame)
  // that are held until kEnd/is_final, and verify every XCHN frame stays within
  // the 262,144 event cap while preserving all events and timestamps.
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk header;
    header.mutable_stream_header()->set_hostname("myhost");
    header.mutable_stream_header()->set_host_id(0);
    ASSERT_OK(builder.Consume(header));
  }
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(tsl::profiler::kHostThreadsDeviceId);
    plane->set_process_name(
        absl::StrCat("myhost ", tsl::profiler::kHostThreadsPlaneName));
    plane->add_event_names("host_work");
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  constexpr size_t kTotalEvents = kMaxEventsPerXchnFrame + 10000;
  {
    XChunk ev_chunk;
    XChunkEvents* ev = ev_chunk.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(kTotalEvents);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("worker");
    li.set_display_name("worker");
    li.set_timestamp_ns(1);
    for (size_t i = 0; i < kTotalEvents; ++i) {
      ev->add_offset_ps_deltas(10);
      ev->add_duration_ps(5);
      ev->add_event_metadata_index(0);
    }
    ASSERT_OK(builder.Consume(ev_chunk));
  }
  // Because /host:CPU is held until stream end, FlushCompressedFrame(false)
  // must hold the complete track.
  ASSERT_OK_AND_ASSIGN(std::string pre_end,
                       builder.FlushCompressedFrame(false));
  EXPECT_THAT(pre_end, IsEmpty());

  {
    XChunk end;
    end.mutable_end();
    ASSERT_OK(builder.Consume(end));
  }
  ASSERT_OK_AND_ASSIGN(std::string final_bytes,
                       builder.FlushCompressedFrame(true));

  size_t frame_count = 0;
  size_t max_frame_events = 0;
  ASSERT_OK_AND_ASSIGN(
      TraceDataResponse merged,
      DecodeXchnStream(final_bytes, &frame_count, &max_frame_events));
  EXPECT_EQ(frame_count, 2u);
  EXPECT_LE(max_frame_events, kMaxEventsPerXchnFrame);
  ASSERT_THAT(merged.complete_events(), SizeIs(2));
  EXPECT_EQ(merged.complete_events(0).deltas_size(),
            static_cast<int>(kMaxEventsPerXchnFrame));
  EXPECT_EQ(merged.complete_events(1).deltas_size(), 10000);
  // Second slice must reset deltas(0) to its absolute timestamp (1000 +
  // (kMaxEventsPerXchnFrame + 1) * 10 ps).
  EXPECT_EQ(merged.complete_events(0).deltas(0), 1010u);
  EXPECT_EQ(merged.complete_events(1).deltas(0),
            1000ULL + (kMaxEventsPerXchnFrame + 1) * 10ULL);
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseByMaxEventsPreservesDeltasAcrossSlices) {
  TraceDataResponse input;
  input.add_interned_strings("");
  input.add_interned_strings("ev");
  input.add_interned_strings("async");
  input.add_interned_strings("counter");
  Process* proc = input.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("host /device:TPU:0");
  input.set_full_timespan_start_ps(100);
  input.set_full_timespan_end_ps(1000);

  TraceEventSeries* complete = input.add_complete_events();
  complete->mutable_metadata()->set_process_id(1);
  complete->mutable_metadata()->set_thread_id(7);
  for (int i = 0; i < 5; ++i) {
    complete->add_deltas(100);  // timestamps: 100, 200, 300, 400, 500
    complete->add_durations(10);
    complete->add_name_refs(1);
    complete->add_event_metadata()->set_group_id(i + 1);
  }
  TraceEventSeries* async = input.add_async_events();
  async->mutable_metadata()->set_process_id(1);
  async->mutable_metadata()->set_name_ref(2);
  for (int i = 0; i < 3; ++i) {
    async->add_deltas(200);  // timestamps: 200, 400, 600
    async->add_durations(20);
  }

  std::vector<TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(
      std::move(input), /*max_events_per_frame=*/3,
      [&](TraceDataResponse&& frame) { frames.push_back(std::move(frame)); });

  ASSERT_THAT(frames, SizeIs(3));
  EXPECT_THAT(frames[0].metadata().processes(), SizeIs(1));
  EXPECT_THAT(frames[1].metadata().processes(), IsEmpty());
  ASSERT_THAT(frames[0].complete_events(), SizeIs(1));
  EXPECT_THAT(frames[0].complete_events(0).deltas(),
              ElementsAre(100, 100, 100));
  ASSERT_THAT(frames[1].complete_events(), SizeIs(1));
  EXPECT_THAT(frames[1].complete_events(0).deltas(), ElementsAre(400, 100));
  // The async series fits in a frame, so it is kept whole in the next frame.
  EXPECT_THAT(frames[1].async_events(), IsEmpty());
  ASSERT_THAT(frames[2].async_events(), SizeIs(1));
  EXPECT_THAT(frames[2].async_events(0).deltas(), ElementsAre(200, 200, 200));
}

// Appends to `response` an async series with events at timestamps 100, 200, ...
// with the given durations and flow IDs.
void AddAsyncSeries(absl::Span<const uint64_t> durations,
                    absl::Span<const uint64_t> flow_ids,
                    TraceDataResponse* response) {
  TraceEventSeries* async = response->add_async_events();
  async->mutable_metadata()->set_process_id(1);
  async->mutable_metadata()->set_name_ref(1);
  for (size_t i = 0; i < durations.size(); ++i) {
    async->add_deltas(100);
    async->add_durations(durations[i]);
    async->add_event_metadata()->set_flow_id(flow_ids[i]);
  }
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseByMaxEventsKeepsZeroDurationAsyncPairsTogether) {
  // Zero-duration Begin/End pairs: flow 1 at [0, 1], flow 2 at [2, 4], flow 3
  // at [3, 5]. A cut at the soft cap (4) would split flows 2 and 3.
  constexpr uint64_t kFlowIds[] = {1, 1, 2, 3, 2, 3};
  TraceDataResponse input;
  input.add_interned_strings("");
  input.add_interned_strings("async");
  AddAsyncSeries({0, 0, 0, 0, 0, 0}, kFlowIds, &input);

  std::vector<TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(
      std::move(input), /*max_events_per_frame=*/4,
      [&](TraceDataResponse&& frame) { frames.push_back(std::move(frame)); });

  ASSERT_THAT(frames, SizeIs(1));
  ASSERT_THAT(frames[0].async_events(), SizeIs(1));
  EXPECT_THAT(frames[0].async_events(0).deltas(),
              ElementsAre(100, 100, 100, 100, 100, 100));
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseByMaxEventsCutsAsyncSeriesAtSoftCapWithoutPairs) {
  constexpr uint64_t kFlowIds[] = {1, 1, 2, 3, 2, 3};
  TraceDataResponse input;
  input.add_interned_strings("");
  input.add_interned_strings("async");
  AddAsyncSeries({10, 10, 10, 10, 10, 10}, kFlowIds, &input);

  std::vector<TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(
      std::move(input), /*max_events_per_frame=*/4,
      [&](TraceDataResponse&& frame) { frames.push_back(std::move(frame)); });

  ASSERT_THAT(frames, SizeIs(2));
  ASSERT_THAT(frames[0].async_events(), SizeIs(1));
  EXPECT_THAT(frames[0].async_events(0).deltas(),
              ElementsAre(100, 100, 100, 100));
  ASSERT_THAT(frames[1].async_events(), SizeIs(1));
  EXPECT_THAT(frames[1].async_events(0).deltas(), ElementsAre(500, 100));
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseByMaxEventsBoundsOpenAsyncPairsByHardCap) {
  // An unmatched zero-duration Begin keeps a pair open forever; the frame
  // stops growing at twice the soft cap.
  TraceDataResponse input;
  input.add_interned_strings("");
  input.add_interned_strings("async");
  AddAsyncSeries({0, 10, 10, 10, 10, 10, 10, 10, 10, 10},
                 {7, 0, 0, 0, 0, 0, 0, 0, 0, 0}, &input);

  std::vector<TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(
      std::move(input), /*max_events_per_frame=*/3,
      [&](TraceDataResponse&& frame) { frames.push_back(std::move(frame)); });

  ASSERT_THAT(frames, SizeIs(3));
  ASSERT_THAT(frames[0].async_events(), SizeIs(1));
  EXPECT_EQ(frames[0].async_events(0).deltas_size(), 6);
  ASSERT_THAT(frames[1].async_events(), SizeIs(1));
  EXPECT_THAT(frames[1].async_events(0).deltas(), ElementsAre(700, 100, 100));
  ASSERT_THAT(frames[2].async_events(), SizeIs(1));
  EXPECT_THAT(frames[2].async_events(0).deltas(), ElementsAre(1000));
}

TEST(XChunkTraceDataBuilderTest,
     RebasesDynamicLinePerLineWithoutShiftingOtherLinesSharingTid) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  // Plane 0 has line 1 on tid = 7 with timestamp_ns = 1 (1000 ps).
  {
    XChunk plane0;
    XChunkPlane* p = plane0.mutable_plane();
    p->set_plane_index(0);
    p->set_process_id(701);
    p->set_process_name("myhost /host:CPU");
    p->add_event_names("existing_op");
    XChunkLine* line = p->add_lines();
    line->set_line_id(1);
    line->set_display_id(7);
    line->set_name("thread_a");
    line->set_display_name("thread_a");
    line->set_timestamp_ns(1);
    line->set_num_events(1);
    ASSERT_OK(builder.Consume(plane0));
  }
  {
    XChunk ev0;
    XChunkEvents* ev = ev0.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);  // 1100 ps
    ev->add_duration_ps(20);
    ev->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(ev0));
  }

  // Plane 1 maps to the same process 701 and tid = 7, starting with
  // timestamp_ns = 0 and later rebasing to timestamp_ns = 5 (5000 ps).
  {
    XChunk plane1;
    XChunkPlane* p = plane1.mutable_plane();
    p->set_plane_index(1);
    p->set_process_id(701);
    p->set_process_name("myhost /host:CPU");
    p->add_event_names("late_op");
    ASSERT_OK(builder.Consume(plane1));
  }
  {
    XChunk ev1;
    XChunkEvents* ev = ev1.mutable_events();
    ev->set_plane_index(1);
    ev->set_line_id(2);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(200);
    ev->add_duration_ps(30);
    ev->add_event_metadata_index(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(2);
    li.set_display_id(7);
    li.set_name("thread_a");
    li.set_display_name("thread_a");
    li.set_timestamp_ns(0);
    ASSERT_OK(builder.Consume(ev1));
  }
  {
    XChunk ev2;
    XChunkEvents* ev = ev2.mutable_events();
    ev->set_plane_index(1);
    ev->set_line_id(2);
    ev->set_chunk_index(1);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(300);
    ev->add_duration_ps(40);
    ev->add_event_metadata_index(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(2);
    li.set_display_id(7);
    li.set_name("thread_a");
    li.set_display_name("thread_a");
    li.set_timestamp_ns(5);  // 5000 ps base
    ASSERT_OK(builder.Consume(ev2));
  }

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  // Existing event must remain at 1100 ps, while only plane 1's events shift
  // by 5000 ps to 5200 ps and 5300 ps.
  EXPECT_THAT(series.deltas(), ElementsAre(1100, 4100, 100));
  EXPECT_EQ(resp.full_timespan_start_ps(), 1100);
  EXPECT_EQ(resp.full_timespan_end_ps(), 5340);
}

constexpr int64_t kHighTidA = (int64_t{1} << 32) | 5;
constexpr int64_t kHighTidB = (int64_t{2} << 32) | 6;

void Build64BitThreadIdTrace(bool emit_64bit_thread_ids,
                             TraceDataResponse* resp) {
  XSpace space;
  XPlaneBuilder host(space.add_planes());
  host.SetId(1);
  host.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XEventMetadata* meta_a = host.GetOrCreateEventMetadata("op_a");
  tsl::profiler::XEventMetadata* meta_b = host.GetOrCreateEventMetadata("op_b");

  XLineBuilder line_a = host.GetOrCreateLine(/*line_id=*/kHighTidA);
  line_a.SetDisplayId(kHighTidA);
  line_a.SetName("thread_high_1");
  line_a.SetTimestampNs(1);
  {
    XEventBuilder ev = line_a.AddEvent(*meta_a);
    ev.SetOffsetPs(100);
    ev.SetDurationPs(10);
  }

  XLineBuilder line_b = host.GetOrCreateLine(/*line_id=*/kHighTidB);
  line_b.SetDisplayId(kHighTidB);
  line_b.SetName("thread_high_2");
  line_b.SetTimestampNs(1);
  {
    XEventBuilder ev = line_b.AddEvent(*meta_b);
    ev.SetOffsetPs(200);
    ev.SetDurationPs(20);
  }

  XChunkTraceDataOptions opts;
  opts.emit_64bit_thread_ids = emit_64bit_thread_ids;
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(*resp, builder.Finish());
}

TEST(XChunkTraceDataBuilderTest, Emits64BitThreadIdsWhenEnabled) {
  TraceDataResponse resp;
  ASSERT_NO_FATAL_FAILURE(
      Build64BitThreadIdTrace(/*emit_64bit_thread_ids=*/true, &resp));
  ASSERT_THAT(resp.metadata().processes(), SizeIs(1));
  ASSERT_THAT(resp.metadata().processes(0).threads(), SizeIs(2));
  EXPECT_EQ(resp.metadata().processes(0).threads(0).id(),
            static_cast<uint64_t>(kHighTidA));
  EXPECT_EQ(resp.metadata().processes(0).threads(1).id(),
            static_cast<uint64_t>(kHighTidB));
  ASSERT_THAT(resp.complete_events(), SizeIs(2));
  EXPECT_EQ(resp.complete_events(0).metadata().thread_id(),
            static_cast<uint64_t>(kHighTidA));
  EXPECT_EQ(resp.complete_events(1).metadata().thread_id(),
            static_cast<uint64_t>(kHighTidB));
}

TEST(XChunkTraceDataBuilderTest, TruncatesWireThreadIdsTo32BitsByDefault) {
  // Phase 1 of the 64-bit thread ID rollout: N-1 readers reject thread IDs
  // above UINT32_MAX, so the default keeps the pre-widening 32-bit wire values.
  ASSERT_FALSE(XChunkTraceDataOptions{}.emit_64bit_thread_ids);
  TraceDataResponse resp;
  ASSERT_NO_FATAL_FAILURE(
      Build64BitThreadIdTrace(/*emit_64bit_thread_ids=*/false, &resp));
  ASSERT_THAT(resp.metadata().processes(), SizeIs(1));
  std::vector<uint64_t> thread_ids;
  std::vector<uint64_t> sort_indices;
  for (const auto& t : resp.metadata().processes(0).threads()) {
    thread_ids.push_back(t.id());
    if (t.has_sort_index()) sort_indices.push_back(t.sort_index());
  }
  EXPECT_THAT(thread_ids, ::testing::UnorderedElementsAre(5u, 6u));
  for (const uint64_t sort_index : sort_indices) {
    EXPECT_LE(sort_index, std::numeric_limits<uint32_t>::max());
  }
  std::vector<uint64_t> series_tids;
  for (const auto& series : resp.complete_events()) {
    series_tids.push_back(series.metadata().thread_id());
  }
  EXPECT_THAT(series_tids, ::testing::UnorderedElementsAre(5u, 6u));
}

TEST(XChunkTraceDataBuilderTest,
     DynamicLineRebaseSaturatesOverflowAndClampsNegativeTimestampNs) {
  auto add_gpu_plane = [](XChunkTraceDataBuilder& builder) {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_plane_id(0);
    plane->set_plane_name("/device:GPU:0");
    plane->set_process_id(200);
    plane->set_process_name("GPU:0");
    plane->AddEventMetadata(1, "ev");
    ASSERT_OK(builder.Consume(plane_chunk));
  };

  // Overflowing late base saturates rebased timestamps to UINT64_MAX, preserves
  // non-zero duration without wrapping span bounds, and matches chunk 1+.
  {
    XChunkTraceDataBuilder sat_builder(XChunkTraceDataOptions{});
    add_gpu_plane(sat_builder);
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(1);
      ev->set_chunk_index(0);
      ev->set_last_chunk(false);
      ev->set_num_events(2);
      ev->add_offset_ps_deltas(100);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      ev->add_offset_ps_deltas(100);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(1);
      li.set_display_id(1);
      li.set_name("SatLine");
      li.set_timestamp_ns(0);
      ASSERT_OK(sat_builder.Consume(ev_chunk));
    }
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(1);
      ev->set_chunk_index(1);
      ev->set_last_chunk(true);
      ev->set_num_events(1);
      ev->add_offset_ps_deltas(300);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(1);
      li.set_display_id(1);
      li.set_name("SatLine");
      li.set_timestamp_ns(std::numeric_limits<int64_t>::max());
      ASSERT_OK(sat_builder.Consume(ev_chunk));
    }
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, sat_builder.Finish());
    EXPECT_FALSE(resp.has_full_timespan_end_ps());
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    const uint64_t kUint64Max = std::numeric_limits<uint64_t>::max();
    EXPECT_THAT(resp.complete_events(0).deltas(),
                ElementsAre(kUint64Max, 0, 0));
    EXPECT_THAT(resp.complete_events(0).durations(), ElementsAre(50, 50, 50));
  }

  // Negative chunk-0 offset unwraps correctly when rebased to positive ts_ns.
  {
    XChunkTraceDataBuilder neg_off_builder(XChunkTraceDataOptions{});
    add_gpu_plane(neg_off_builder);
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(3);
      ev->set_chunk_index(0);
      ev->set_last_chunk(false);
      ev->set_num_events(1);
      ev->add_offset_ps_deltas(-50);
      ev->add_duration_ps(0);
      ev->add_event_metadata_index(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(3);
      li.set_display_id(3);
      li.set_name("NegOffsetLine");
      li.set_timestamp_ns(0);
      ASSERT_OK(neg_off_builder.Consume(ev_chunk));
    }
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(3);
      ev->set_chunk_index(1);
      ev->set_last_chunk(true);
      ev->set_num_events(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(3);
      li.set_display_id(3);
      li.set_name("NegOffsetLine");
      li.set_timestamp_ns(5);
      ASSERT_OK(neg_off_builder.Consume(ev_chunk));
    }
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, neg_off_builder.Finish());
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(4950));
  }

  // Negative late base clamps timestamp_ns to 0 without clearing rebase_token,
  // so a subsequent positive chunk rebases both earlier chunks together.
  {
    XChunkTraceDataBuilder neg_builder(XChunkTraceDataOptions{});
    add_gpu_plane(neg_builder);
    const std::vector<std::tuple<int64_t, int64_t, bool>> chunks = {
        {0, 100, false},
        {-50, 200, false},
        {10, 300, true},
    };
    for (int chunk_idx = 0; chunk_idx < static_cast<int>(chunks.size());
         ++chunk_idx) {
      const auto [ts_ns, offset_ps, last_chunk] = chunks[chunk_idx];
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(2);
      ev->set_chunk_index(chunk_idx);
      ev->set_last_chunk(last_chunk);
      ev->set_num_events(1);
      ev->add_offset_ps_deltas(offset_ps);
      ev->add_duration_ps(0);
      ev->add_event_metadata_index(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(2);
      li.set_display_id(2);
      li.set_name("NegLine");
      li.set_timestamp_ns(ts_ns);
      ASSERT_OK(neg_builder.Consume(ev_chunk));
    }
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, neg_builder.Finish());
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(10100, 100, 100));
  }

  // Positive 0 < ts_ns <= INT64_MAX/1000 crossing INT64_MAX and negative
  // net timestamp (base_ps < neg_mag) must match between chunk 0 and chunk 1.
  {
    XChunkTraceDataBuilder mix_builder(XChunkTraceDataOptions{});
    add_gpu_plane(mix_builder);

    XChunk c0;
    XChunkEvents* e0 = c0.mutable_events();
    e0->set_plane_index(0);
    e0->set_line_id(2);
    e0->set_chunk_index(0);
    e0->set_last_chunk(false);
    e0->set_num_events(1);
    e0->add_offset_ps_deltas(-5000);
    e0->add_duration_ps(10);
    e0->add_event_metadata_index(0);
    XChunkLine& l0 = e0->line_info.emplace();
    l0.set_line_id(2);
    l0.set_display_id(2);
    l0.set_name("L2");
    l0.set_timestamp_ns(0);
    ASSERT_OK(mix_builder.Consume(c0));

    XChunk c1;
    XChunkEvents* e1 = c1.mutable_events();
    e1->set_plane_index(0);
    e1->set_line_id(2);
    e1->set_chunk_index(1);
    e1->set_last_chunk(true);
    e1->set_num_events(1);
    e1->add_offset_ps_deltas(-5000);
    e1->add_duration_ps(10);
    e1->add_event_metadata_index(0);
    XChunkLine& l1 = e1->line_info.emplace();
    l1.set_line_id(2);
    l1.set_display_id(2);
    l1.set_name("L2");
    l1.set_timestamp_ns(1);
    ASSERT_OK(mix_builder.Consume(c1));

    ASSERT_OK_AND_ASSIGN(TraceDataResponse mix_resp, mix_builder.Finish());
    ASSERT_THAT(mix_resp.complete_events(), SizeIs(1));
    EXPECT_THAT(mix_resp.complete_events(0).deltas(), ElementsAre(0, 0));
  }

  // Positive 0 < ts_ns <= INT64_MAX/1000 whose offset crosses INT64_MAX.
  {
    XChunkTraceDataBuilder cross_builder(XChunkTraceDataOptions{});
    add_gpu_plane(cross_builder);

    constexpr int64_t kNearInt64MaxNs =
        (std::numeric_limits<int64_t>::max() / 1000) - 1;
    XChunk c2;
    XChunkEvents* e2 = c2.mutable_events();
    e2->set_plane_index(0);
    e2->set_line_id(3);
    e2->set_chunk_index(0);
    e2->set_last_chunk(true);
    e2->set_num_events(1);
    e2->add_offset_ps_deltas(10000);
    e2->add_duration_ps(10);
    e2->add_event_metadata_index(0);
    XChunkLine& l2 = e2->line_info.emplace();
    l2.set_line_id(3);
    l2.set_display_id(3);
    l2.set_name("L3");
    l2.set_timestamp_ns(kNearInt64MaxNs);
    ASSERT_OK(cross_builder.Consume(c2));

    ASSERT_OK_AND_ASSIGN(TraceDataResponse cross_resp, cross_builder.Finish());
    ASSERT_THAT(cross_resp.complete_events(), SizeIs(1));
    const uint64_t expected_l3 =
        static_cast<uint64_t>(kNearInt64MaxNs) * 1000ULL + 10000ULL;
    EXPECT_THAT(cross_resp.complete_events(0).deltas(),
                ElementsAre(expected_l3));
  }
}

// Returns the number of events of `frame`.
int NumEvents(const TraceDataResponse& frame) {
  int num_events = 0;
  for (const TraceEventSeries& series : frame.complete_events()) {
    num_events += series.deltas_size();
  }
  for (const TraceEventSeries& series : frame.counter_events()) {
    num_events += series.deltas_size();
  }
  for (const TraceEventSeries& series : frame.async_events()) {
    num_events += series.deltas_size();
  }
  return num_events;
}

// The (pid, tid, timestamp, duration, name) of the complete events of
// `response`, a merge of stream frames (interned strings are global), sorted.
std::vector<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, std::string>>
SortedCompleteEvents(const TraceDataResponse& response) {
  std::vector<std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, std::string>>
      events;
  for (const TraceEventSeries& series : response.complete_events()) {
    uint64_t timestamp_ps = 0;
    for (int i = 0; i < series.deltas_size(); ++i) {
      timestamp_ps += series.deltas(i);
      events.emplace_back(series.metadata().process_id(),
                          series.metadata().thread_id(), timestamp_ps,
                          series.durations(i),
                          response.interned_strings(series.name_refs(i)));
    }
  }
  absl::c_sort(events);
  return events;
}

// Encodes `frames`, in order, as a complete "XCHN" stream.
absl::StatusOr<std::string> EncodeXchnStream(
    absl::Span<const XChunkTraceDataFrame> frames) {
  std::string stream;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (absl::Status s =
            AppendCompressedFrame(frames[i].response(),
                                  i == 0 ? FrameHeaderMode::kIncludeMagicHeader
                                         : FrameHeaderMode::kContinuation,
                                  /*zstd_ctx=*/nullptr, &stream);
        !s.ok()) {
      return s;
    }
  }
  AppendEndOfStreamFrame(&stream);
  return stream;
}

// Checks the wire invariants of the frames of a stream frame by frame, as the
// incremental trace viewer client reads them (rather than after merging them):
// interned string increments, details only in the first frame, the full
// timespan in every frame, parallel columns, and the event order within a
// series.
void ExpectValidFrameStream(absl::Span<const XChunkTraceDataFrame> frames) {
  size_t num_strings = 0;
  for (size_t f = 0; f < frames.size(); ++f) {
    SCOPED_TRACE(absl::StrCat("frame ", f));
    const TraceDataResponse& frame = frames[f].response();
    if (f > 0) {
      // An increment starting with an empty string would replace the table.
      if (frame.interned_strings_size() > 0) {
        EXPECT_FALSE(frame.interned_strings(0).empty());
      }
      EXPECT_THAT(frame.details(), IsEmpty());
    }
    num_strings += frame.interned_strings_size();
    EXPECT_TRUE(frame.has_full_timespan_start_ps());
    EXPECT_TRUE(frame.has_full_timespan_end_ps());
    for (const TraceEventSeries& series : frame.complete_events()) {
      ASSERT_EQ(series.durations_size(), series.deltas_size());
      ASSERT_EQ(series.name_refs_size(), series.deltas_size());
      ASSERT_EQ(series.event_metadata_size(), series.deltas_size());
      uint64_t timestamp_ps = 0;
      for (int i = 0; i < series.deltas_size(); ++i) {
        const uint64_t previous_timestamp_ps = timestamp_ps;
        timestamp_ps += series.deltas(i);
        EXPECT_LT(series.name_refs(i), num_strings);
        // Equal timestamps: longest event first.
        if (i > 0 && timestamp_ps == previous_timestamp_ps) {
          EXPECT_GE(series.durations(i - 1), series.durations(i));
        }
      }
    }
    for (const auto* named_series :
         {&frame.counter_events(), &frame.async_events()}) {
      for (const TraceEventSeries& series : *named_series) {
        EXPECT_LT(series.metadata().name_ref(), num_strings);
        EXPECT_EQ(series.event_metadata_size(), series.deltas_size());
      }
    }
  }
}

// Builds frames of at most `max_events_per_frame` events from `chunks`, with
// an intermediate flush after the first `num_chunks_before_flush` chunks.
absl::StatusOr<std::vector<XChunkTraceDataFrame>> BuildFrames(
    absl::Span<const XChunk> chunks, size_t num_chunks_before_flush,
    size_t max_events_per_frame) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  std::vector<XChunkTraceDataFrame> frames;
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (i == num_chunks_before_flush) {
      absl::StatusOr<std::vector<XChunkTraceDataFrame>> intermediate =
          builder.FlushFrames(FlushMode::kIntermediate, max_events_per_frame);
      if (!intermediate.ok()) return intermediate.status();
      for (XChunkTraceDataFrame& frame : *intermediate) {
        frames.push_back(std::move(frame));
      }
    }
    if (absl::Status s = builder.Consume(chunks[i]); !s.ok()) return s;
  }
  absl::StatusOr<std::vector<XChunkTraceDataFrame>> final_frames =
      builder.FlushFrames(FlushMode::kFinal, max_events_per_frame);
  if (!final_frames.ok()) return final_frames.status();
  for (XChunkTraceDataFrame& frame : *final_frames) {
    frames.push_back(std::move(frame));
  }
  return frames;
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesKeepsZeroDurationAsyncPairsInOneSeriesSlice) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XEventMetadata* async_op =
      plane.GetOrCreateEventMetadata("async_op");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1);
  // Zero-duration Begin/End pairs: flow 1 at 100/300 ps, flow 2 at 200/400 ps.
  // A cut at the soft cap (2 events) would split both pairs.
  const std::pair<int64_t, uint64_t> kEvents[] = {
      {100, 1}, {200, 2}, {300, 1}, {400, 2}};
  for (const auto& [offset_ps, flow_id] : kEvents) {
    XEventBuilder ev = ops.AddEvent(*async_op);
    ev.SetOffsetPs(offset_ps);
    ev.SetDurationPs(0);
    ev.AddStatValue(*is_async_stat, int64_t{1});
    ev.AddStatValue(*flow_stat, XFlow(flow_id, XFlow::kFlowOut).ToStatValue());
  }

  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> frames,
                       BuildFrames(chunks, /*num_chunks_before_flush=*/0,
                                   /*max_events_per_frame=*/2));
  int num_async_series = 0;
  for (const XChunkTraceDataFrame& frame : frames) {
    for (const TraceEventSeries& series : frame.response().async_events()) {
      ++num_async_series;
      EXPECT_EQ(series.deltas_size(), 4);
    }
  }
  EXPECT_EQ(num_async_series, 1);
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesBoundsOpenZeroDurationAsyncPairsByHardCap) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XEventMetadata* async_op =
      plane.GetOrCreateEventMetadata("async_op");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1);
  // An unmatched zero-duration Begin (flow 1) at 100 ps keeps a pair open
  // forever, followed by 7 non-zero-duration events at distinct timestamps.
  for (int i = 0; i < 8; ++i) {
    XEventBuilder ev = ops.AddEvent(*async_op);
    ev.SetOffsetPs(100 * (i + 1));
    ev.SetDurationPs(i == 0 ? 0 : 10);
    ev.AddStatValue(*is_async_stat, int64_t{1});
    ev.AddStatValue(*flow_stat, XFlow(i + 1, XFlow::kFlowOut).ToStatValue());
  }

  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> frames,
                       BuildFrames(chunks, /*num_chunks_before_flush=*/0,
                                   /*max_events_per_frame=*/2));
  // The open pair defers the cut until the frame reaches twice the soft cap
  // (4 events). The cut then forgets the open pair, so later frames split at
  // the soft cap again.
  std::vector<int> frame_sizes;
  for (const XChunkTraceDataFrame& frame : frames) {
    const int num_events = NumEvents(frame.response());
    if (num_events > 0) frame_sizes.push_back(num_events);
  }
  EXPECT_THAT(frame_sizes, ElementsAre(4, 2, 2));
  ExpectValidFrameStream(frames);
}

// The (name, timestamp, duration, flow id, counter value) of the counter or
// async events of `response`, a merge of stream frames, sorted.
std::vector<std::tuple<std::string, uint64_t, uint64_t, uint64_t, double>>
SortedNamedEvents(const TraceDataResponse& response, bool async) {
  std::vector<std::tuple<std::string, uint64_t, uint64_t, uint64_t, double>>
      events;
  for (const TraceEventSeries& series :
       async ? response.async_events() : response.counter_events()) {
    uint64_t timestamp_ps = 0;
    for (int i = 0; i < series.deltas_size(); ++i) {
      timestamp_ps += series.deltas(i);
      events.emplace_back(
          response.interned_strings(series.metadata().name_ref()), timestamp_ps,
          async ? series.durations(i) : 0, series.event_metadata(i).flow_id(),
          series.event_metadata(i).counter_value_double());
    }
  }
  absl::c_sort(events);
  return events;
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesSplitsLargeFlushesIntoBoundedFrames) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, 0));
  for (int l = 0; l < 3; ++l) {
    XLineBuilder line = plane.GetOrCreateLine(/*line_id=*/l + 1);
    line.SetDisplayId(l + 1);
    line.SetName(absl::StrCat("line_", l));
    line.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* metadata =
        plane.GetOrCreateEventMetadata(absl::StrCat("op_", l));
    for (int e = 0; e < 100; ++e) {
      XEventBuilder event = line.AddEvent(*metadata);
      // Pairs of events share a timestamp, so frames can't split them.
      event.SetOffsetPs(1000 * (e / 2));
      event.SetDurationPs(500 - e % 2);
    }
  }
  XChunkTraceDataBuilder split_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder whole_builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(split_builder.Consume(chunk));
    ASSERT_OK(whole_builder.Consume(chunk));
  }

  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> frames,
                       split_builder.FlushFrames(FlushMode::kFinal,
                                                 /*max_events_per_frame=*/65));
  // Each frame takes 65 events, plus the second event of the pair started by
  // the 65th.
  std::vector<int> frame_sizes;
  for (const XChunkTraceDataFrame& frame : frames) {
    frame_sizes.push_back(NumEvents(frame.response()));
  }
  EXPECT_THAT(frame_sizes, ElementsAre(66, 66, 66, 66, 36));
  ExpectValidFrameStream(frames);
  // A timestamp is never split across frames.
  absl::flat_hash_map<std::tuple<uint32_t, uint32_t, uint64_t>, size_t>
      frame_of_timestamp;
  for (size_t f = 0; f < frames.size(); ++f) {
    for (const TraceEventSeries& series :
         frames[f].response().complete_events()) {
      uint64_t timestamp_ps = 0;
      for (int i = 0; i < series.deltas_size(); ++i) {
        timestamp_ps += series.deltas(i);
        auto [it, inserted] = frame_of_timestamp.try_emplace(
            std::make_tuple(series.metadata().process_id(),
                            series.metadata().thread_id(), timestamp_ps),
            f);
        EXPECT_EQ(it->second, f);
      }
    }
  }

  ASSERT_OK_AND_ASSIGN(const std::string split_stream,
                       EncodeXchnStream(frames));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse split_response,
                       DecodeXchnStream(split_stream));
  ASSERT_OK_AND_ASSIGN(const std::string whole_stream,
                       whole_builder.FlushCompressedFrame(/*is_final=*/true));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse whole_response,
                       DecodeXchnStream(whole_stream));
  EXPECT_EQ(SortedCompleteEvents(split_response),
            SortedCompleteEvents(whole_response));
  EXPECT_THAT(split_response.metadata(),
              EqualsProto(whole_response.metadata()));
  EXPECT_THAT(split_response.details(),
              testing::Pointwise(EqualsProto(), whole_response.details()));
  EXPECT_EQ(split_response.full_timespan_start_ps(),
            whole_response.full_timespan_start_ps());
  EXPECT_EQ(split_response.full_timespan_end_ps(),
            whole_response.full_timespan_end_ps());
}

TEST(XChunkTraceDataBuilderTest, FlushFramesWithNothingToEmit) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> frames,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/10));
  EXPECT_THAT(frames, IsEmpty());
  // The final flush of an empty stream still has one (empty) frame.
  ASSERT_OK_AND_ASSIGN(frames,
                       builder.FlushFrames(FlushMode::kFinal,
                                           /*max_events_per_frame=*/10));
  EXPECT_THAT(frames, SizeIs(1));
  ASSERT_OK_AND_ASSIGN(frames,
                       builder.FlushFrames(FlushMode::kFinal,
                                           /*max_events_per_frame=*/10));
  EXPECT_THAT(frames, IsEmpty());

  XChunkTraceDataOptions downsampled;
  downsampled.resolution = 1;
  XChunkTraceDataBuilder downsampled_builder(downsampled);
  EXPECT_THAT(downsampled_builder.FlushFrames(FlushMode::kFinal,
                                              /*max_events_per_frame=*/0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

// Builds a TPU plane with `num_lines` lines of `events_per_line` events each.
void AddTpuPlane(int plane_id, int num_lines, int events_per_line,
                 XSpace* space) {
  XPlaneBuilder plane(space->add_planes());
  plane.SetId(plane_id);
  plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, plane_id));
  for (int l = 0; l < num_lines; ++l) {
    XLineBuilder line = plane.GetOrCreateLine(/*line_id=*/l + 1);
    line.SetDisplayId(l + 1);
    line.SetName(absl::StrCat("line_", l));
    line.SetTimestampNs(1000);
    tsl::profiler::XEventMetadata* metadata =
        plane.GetOrCreateEventMetadata(absl::StrCat("op_", plane_id, "_", l));
    for (int e = 0; e < events_per_line; ++e) {
      XEventBuilder event = line.AddEvent(*metadata);
      event.SetOffsetPs(1000 * e);
      event.SetDurationPs(500);
    }
  }
}

TEST(XChunkTraceDataBuilderTest,
     IntermediateAndFinalFlushFramesMatchSingleShotOutput) {
  XSpace space;
  AddTpuPlane(/*plane_id=*/0, /*num_lines=*/4, /*events_per_line=*/50, &space);
  XChunkOptions chunk_options;
  chunk_options.max_events_per_chunk = 20;
  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, chunk_options);
  ASSERT_GT(chunks.size(), 4);

  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> frames,
                       BuildFrames(chunks, chunks.size() / 2,
                                   /*max_events_per_frame=*/30));
  ASSERT_GE(frames.size(), 4);
  ExpectValidFrameStream(frames);

  XChunkTraceDataBuilder whole_builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk : chunks) ASSERT_OK(whole_builder.Consume(chunk));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse whole, whole_builder.Finish());
  ASSERT_OK_AND_ASSIGN(const std::string stream, EncodeXchnStream(frames));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse split, DecodeXchnStream(stream));
  EXPECT_EQ(SortedCompleteEvents(split), SortedCompleteEvents(whole));
  EXPECT_EQ(split.full_timespan_start_ps(), whole.full_timespan_start_ps());
  EXPECT_EQ(split.full_timespan_end_ps(), whole.full_timespan_end_ps());
}

TEST(XChunkTraceDataBuilderTest, FlushFramesSplitsCounterAndAsyncTracks) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XStatMetadata* value_stat =
      plane.GetOrCreateStatMetadata("value");
  tsl::profiler::XEventMetadata* async_metadata =
      plane.GetOrCreateEventMetadata("async_op");
  tsl::profiler::XEventMetadata* counter_metadata =
      plane.GetOrCreateEventMetadata("memory");
  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1);
  XLineBuilder counters = plane.GetOrCreateLine(/*line_id=*/2);
  counters.SetName(tsl::profiler::kCounterEventsLineName);
  counters.SetTimestampNs(1);
  // Add a stat-less counter event to exercise the non-double/non-uint64 path.
  counters.AddEvent(*counter_metadata).SetOffsetPs(500);
  for (int i = 0; i < 5; ++i) {
    XEventBuilder async_event = ops.AddEvent(*async_metadata);
    async_event.SetOffsetPs(1000 * (i + 1));
    async_event.SetDurationPs(100 + i);
    async_event.AddStatValue(*is_async_stat, int64_t{1});
    async_event.AddStatValue(*flow_stat,
                             XFlow(10 + i, XFlow::kFlowOut).ToStatValue());
    XEventBuilder counter_event = counters.AddEvent(*counter_metadata);
    counter_event.SetOffsetPs(1000 * (i + 1) + 1);
    if (i == 4) {
      counter_event.AddStatValue(*value_stat, uint64_t{4242});
    } else {
      counter_event.AddStatValue(*value_stat, 1.5 * i);
    }
  }
  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});

  // One event per frame: every series restarts its deltas at each frame.
  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> frames,
      BuildFrames(chunks, chunks.size(), /*max_events_per_frame=*/1));
  ASSERT_GE(frames.size(), 10);
  ExpectValidFrameStream(frames);
  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> whole_frames,
      BuildFrames(chunks, chunks.size(), /*max_events_per_frame=*/0));
  ASSERT_THAT(whole_frames, SizeIs(1));

  ASSERT_OK_AND_ASSIGN(const std::string split_stream,
                       EncodeXchnStream(frames));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse split, DecodeXchnStream(split_stream));
  ASSERT_OK_AND_ASSIGN(const std::string whole_stream,
                       EncodeXchnStream(whole_frames));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse whole, DecodeXchnStream(whole_stream));
  bool saw_uint64_counter = false;
  for (const TraceEventSeries& s : split.counter_events()) {
    for (const TraceEventMetadata& m : s.event_metadata()) {
      if (m.has_counter_value_uint64() && m.counter_value_uint64() == 4242u) {
        saw_uint64_counter = true;
      }
    }
  }
  EXPECT_TRUE(saw_uint64_counter);
  for (bool async : {false, true}) {
    SCOPED_TRACE(async ? "async" : "counter");
    EXPECT_THAT(SortedNamedEvents(split, async), SizeIs(5));
    EXPECT_EQ(SortedNamedEvents(split, async), SortedNamedEvents(whole, async));
  }

  // Also split async tracks under sparse_event_metadata=true so FlushRleGroupId
  // runs across async frame boundaries.
  XChunkTraceDataOptions sparse_opts;
  sparse_opts.resolution = 0;
  sparse_opts.sparse_event_metadata = true;
  XChunkTraceDataBuilder sparse_builder(sparse_opts);
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(sparse_builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> sparse_frames,
                       sparse_builder.FlushFrames(FlushMode::kFinal,
                                                  /*max_events_per_frame=*/1));
  ASSERT_GE(sparse_frames.size(), 10u);
  ExpectValidFrameStream(sparse_frames);
  std::vector<uint64_t> sparse_async_flow_ids;
  for (size_t f = 0; f < sparse_frames.size(); ++f) {
    SCOPED_TRACE(absl::StrCat("sparse_frame ", f));
    for (const TraceEventSeries& s :
         sparse_frames[f].response().async_events()) {
      EXPECT_THAT(s.group_id_run_values(), ElementsAre(-1));
      EXPECT_THAT(s.group_id_run_lengths(), ElementsAre(1));
      EXPECT_THAT(s.event_metadata_indices(), ElementsAre(0));
      ASSERT_THAT(s.event_metadata(), SizeIs(1));
      sparse_async_flow_ids.push_back(s.event_metadata(0).flow_id());
    }
  }
  EXPECT_THAT(sparse_async_flow_ids, ElementsAre(10u, 11u, 12u, 13u, 14u));
}

TEST(XChunkTraceDataBuilderTest, AnnouncesProcessInTheFrameOfItsFirstEvents) {
  XSpace space;
  AddTpuPlane(/*plane_id=*/0, /*num_lines=*/1, /*events_per_line=*/10, &space);
  AddTpuPlane(/*plane_id=*/1, /*num_lines=*/1, /*events_per_line=*/5, &space);
  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});
  // The 10 events of the first plane fill the first frame.
  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> frames,
      BuildFrames(chunks, chunks.size(), /*max_events_per_frame=*/10));
  ASSERT_THAT(frames, SizeIs(2));
  ExpectValidFrameStream(frames);
  for (size_t f = 0; f < frames.size(); ++f) {
    SCOPED_TRACE(absl::StrCat("frame ", f));
    const TraceDataResponse& frame = frames[f].response();
    ASSERT_THAT(frame.metadata().processes(), SizeIs(1));
    ASSERT_THAT(frame.complete_events(), SizeIs(1));
    EXPECT_EQ(frame.metadata().processes(0).id(),
              frame.complete_events(0).metadata().process_id());
  }
}

TEST(XChunkTraceDataBuilderTest, PlaneEndReleasesHeldHostThreadsTracks) {
  // A host threads plane streamed line by line, as from a Riegeli response:
  // its tracks are held (until all its lines are known, for max_host_threads)
  // until the plane ends.
  XSpace space;
  XPlaneBuilder host(space.add_planes());
  host.SetId(1);
  host.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XEventMetadata* op = host.GetOrCreateEventMetadata("host_op");
  XLineBuilder line = host.GetOrCreateLine(/*line_id=*/5);
  line.SetDisplayId(5);
  line.SetName("thread_5");
  line.SetTimestampNs(1000);
  for (int e = 0; e < 3; ++e) {
    XEventBuilder event = line.AddEvent(*op);
    event.SetOffsetPs(100 * (e + 1));
    event.SetDurationPs(10);
  }
  XPlane metadata_plane = space.planes(0);
  metadata_plane.clear_lines();
  std::vector<XChunk> chunks;
  auto sink = [&](XChunk&& chunk) { chunks.push_back(std::move(chunk)); };
  const uint32_t pid = TracePid::HostThreadsPid(kHostId).ToTraceEventDeviceId();
  StreamingPlaneChunker chunker(
      metadata_plane, /*plane_index=*/0, pid,
      absl::StrCat("myhost ", tsl::profiler::kHostThreadsPlaneName),
      /*host_id=*/-1, XChunkOptions{}, sink);
  chunker.ChunkLine(space.planes(0).lines(0), /*start_time_ns=*/0, sink);

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> held,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  EXPECT_THAT(held, IsEmpty());

  XChunk plane_end;
  plane_end.mutable_plane_end()->set_plane_index(0);
  ASSERT_OK(builder.Consume(plane_end));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> released,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  ASSERT_THAT(released, SizeIs(1));
  const TraceDataResponse& released_frame = released[0].response();
  EXPECT_EQ(NumEvents(released_frame), 3);
  ASSERT_THAT(released_frame.metadata().processes(), SizeIs(1));
  EXPECT_EQ(released_frame.metadata().processes(0).id(), pid);
  ASSERT_THAT(released_frame.metadata().processes(0).threads(), SizeIs(1));
  EXPECT_EQ(released_frame.metadata().processes(0).threads(0).id(), 5);

  XChunk unknown_plane_end;
  unknown_plane_end.mutable_plane_end()->set_plane_index(7);
  EXPECT_THAT(builder.Consume(unknown_plane_end),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

// Returns a host threads plane with one line per (thread id, number of events)
// of `events_per_thread`.
XPlane HostThreadsPlane(
    const std::vector<std::pair<int64_t, int>>& events_per_thread) {
  XPlane plane;
  XPlaneBuilder host(&plane);
  host.SetId(1);
  host.SetName(tsl::profiler::kHostThreadsPlaneName);
  tsl::profiler::XEventMetadata* op = host.GetOrCreateEventMetadata("host_op");
  for (const auto& [tid, num_events] : events_per_thread) {
    XLineBuilder line = host.GetOrCreateLine(tid);
    line.SetDisplayId(tid);
    line.SetName(absl::StrCat("thread_", tid));
    line.SetTimestampNs(1000);
    for (int e = 0; e < num_events; ++e) {
      XEventBuilder event = line.AddEvent(*op);
      event.SetOffsetPs(100 * (e + 1));
      event.SetDurationPs(10);
    }
  }
  return plane;
}

// Streams `plane`, a host threads plane of host `kHostId`, line by line as
// plane `plane_index`, as from a Riegeli response: a header without lines,
// then the chunks of each line (of a partial slice if `!complete_lines`).
std::vector<XChunk> StreamHostThreadsPlane(const XPlane& plane,
                                           uint32_t plane_index,
                                           bool complete_lines = true) {
  XPlane metadata_plane = plane;
  metadata_plane.clear_lines();
  std::vector<XChunk> chunks;
  auto sink = [&](XChunk&& chunk) { chunks.push_back(std::move(chunk)); };
  StreamingPlaneChunker chunker(
      metadata_plane, plane_index,
      TracePid::HostThreadsPid(kHostId).ToTraceEventDeviceId(),
      absl::StrCat("myhost ", tsl::profiler::kHostThreadsPlaneName),
      /*host_id=*/-1, XChunkOptions{}, sink);
  for (const tensorflow::profiler::XLine& line : plane.lines()) {
    chunker.ChunkLine(line, /*start_time_ns=*/0, sink, complete_lines);
  }
  return chunks;
}

XChunk PlaneEnd(uint32_t plane_index) {
  XChunk plane_end;
  plane_end.mutable_plane_end()->set_plane_index(plane_index);
  return plane_end;
}

// Returns the number of events of `frames`.
int NumEvents(absl::Span<const XChunkTraceDataFrame> frames) {
  int num_events = 0;
  for (const XChunkTraceDataFrame& frame : frames) {
    num_events += NumEvents(frame.response());
  }
  return num_events;
}

TEST(XChunkTraceDataBuilderTest, PlaneEndRejectsLaterChunksOfThePlane) {
  const std::vector<XChunk> chunks =
      StreamHostThreadsPlane(HostThreadsPlane({{5, 3}}), /*plane_index=*/0);
  ASSERT_THAT(chunks, SizeIs(2));
  ASSERT_TRUE(chunks[0].has_plane());
  ASSERT_TRUE(chunks[1].has_events());
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK(builder.Consume(PlaneEnd(0)));

  // A plane ends once, after all its chunks.
  EXPECT_THAT(builder.Consume(PlaneEnd(0)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(builder.Consume(chunks[1]),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(builder.Consume(chunks[0]),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(XChunkTraceDataBuilderTest, HostPlanesOfAProcessAreHeldUntilAllEnd) {
  // Two host planes of the same process (e.g. "/host:CPU" and the Python
  // tracer plane).
  std::vector<XChunk> chunks =
      StreamHostThreadsPlane(HostThreadsPlane({{5, 3}}), /*plane_index=*/0);
  const std::vector<XChunk> second_plane_chunks =
      StreamHostThreadsPlane(HostThreadsPlane({{6, 2}}), /*plane_index=*/1);
  chunks.insert(chunks.end(), second_plane_chunks.begin(),
                second_plane_chunks.end());
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(builder.Consume(chunk));
  }

  ASSERT_OK(builder.Consume(PlaneEnd(0)));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> held,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  EXPECT_THAT(held, IsEmpty());

  ASSERT_OK(builder.Consume(PlaneEnd(1)));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> released,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  EXPECT_EQ(NumEvents(released), 5);
}

TEST(XChunkTraceDataBuilderTest, PlaneEndReleasesUnfinishedLines) {
  // The line of the plane never gets its last chunk.
  const std::vector<XChunk> chunks =
      StreamHostThreadsPlane(HostThreadsPlane({{5, 3}}), /*plane_index=*/0,
                             /*complete_lines=*/false);
  ASSERT_THAT(chunks, SizeIs(2));
  ASSERT_FALSE(chunks[1].events().last_chunk());
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(builder.Consume(chunk));
  }

  ASSERT_OK(builder.Consume(PlaneEnd(0)));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> released,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  EXPECT_EQ(NumEvents(released), 3);
}

TEST(XChunkTraceDataBuilderTest, PlaneEndAppliesMaxHostThreadsToAllThreads) {
  // With max_host_threads = 2, only the 2 threads with the most events are
  // visible: the host threads are held until the plane ends, when the event
  // counts of all of them are known, even though the thread with the fewest
  // events is streamed first.
  XSpace space;
  *space.add_planes() = HostThreadsPlane({{3, 1}, {1, 5}, {2, 4}});
  XChunkTraceDataOptions options;
  options.trace_options.max_host_threads = 2;
  ASSERT_OK_AND_ASSIGN(
      const TraceDataResponse legacy,
      BuildLegacyTraceDataResponse(space, "myhost", kHostId, options));

  XChunkTraceDataBuilder builder(options);
  std::vector<XChunkTraceDataFrame> frames;
  XChunk header;
  header.mutable_stream_header()->set_hostname("myhost");
  header.mutable_stream_header()->set_host_id(kHostId);
  ASSERT_OK(builder.Consume(header));
  for (const XChunk& chunk :
       StreamHostThreadsPlane(space.planes(0), /*plane_index=*/0)) {
    ASSERT_OK(builder.Consume(chunk));
    ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> held,
                         builder.FlushFrames(FlushMode::kIntermediate,
                                             /*max_events_per_frame=*/0));
    EXPECT_EQ(NumEvents(held), 0);
    for (XChunkTraceDataFrame& frame : held) frames.push_back(std::move(frame));
  }
  ASSERT_OK(builder.Consume(PlaneEnd(0)));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> released,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  EXPECT_EQ(NumEvents(released), 9);
  for (XChunkTraceDataFrame& frame : released) {
    frames.push_back(std::move(frame));
  }
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));
  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> final_frames,
                       builder.FlushFrames(FlushMode::kFinal,
                                           /*max_events_per_frame=*/0));
  for (XChunkTraceDataFrame& frame : final_frames) {
    frames.push_back(std::move(frame));
  }

  ASSERT_OK_AND_ASSIGN(const std::string stream, EncodeXchnStream(frames));
  ASSERT_OK_AND_ASSIGN(const TraceDataResponse streamed,
                       DecodeXchnStream(stream));
  EXPECT_THAT(CanonicalizeTraceDataResponse(streamed),
              EqualsProto(CanonicalizeTraceDataResponse(legacy)));
}

TEST(XChunkTraceDataBuilderTest,
     SparseEventMetadataAndRleGroupIdEmitsCompactSeries) {
  XSpace space;
  {
    XPlaneBuilder plane(space.add_planes());
    plane.SetId(0);
    plane.SetName("/device:TPU:0");
    XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
    ops.SetDisplayId(1);
    ops.SetName("XLA Ops");
    ops.SetTimestampNs(0);
    tsl::profiler::XEventMetadata* meta = plane.GetOrCreateEventMetadata("op");
    const tsl::profiler::XStatMetadata* gid_stat =
        plane.GetOrCreateStatMetadata("group_id");
    // Events 0, 1: group_id = 7, no flow.
    // Event 2: unset group_id (-1), has flow_id = 99.
    // Event 3: group_id = 8, no flow.
    for (int i = 0; i < 4; ++i) {
      XEventBuilder ev = ops.AddEvent(*meta);
      ev.SetOffsetPs(1000 * (i + 1));
      ev.SetDurationPs(100);
      if (i < 2) {
        ev.AddStatValue(*gid_stat, int64_t{7});
      } else if (i == 2) {
        XFlow flow(99, XFlow::kFlowOut, tsl::profiler::ContextType::kGeneric);
        ev.AddStatValue(*plane.GetOrCreateStatMetadata("flow"),
                        flow.ToStatValue());
      } else {
        ev.AddStatValue(*gid_stat, int64_t{8});
      }
    }
  }

  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  opts.sparse_event_metadata = true;
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }

  ASSERT_OK_AND_ASSIGN(std::string xchn, builder.FlushCompressedFrame(true));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(xchn));
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  const TraceEventSeries& series = resp.complete_events(0);
  EXPECT_THAT(series.group_id_run_values(), ElementsAre(7, -1, 8));
  EXPECT_THAT(series.group_id_run_lengths(), ElementsAre(2, 1, 1));
  EXPECT_THAT(series.event_metadata_indices(), ElementsAre(2));
  ASSERT_THAT(series.event_metadata(), SizeIs(1));
  EXPECT_EQ(series.event_metadata(0).flow_id(), 99);
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesSplitsLargeSparseTrackIntoBoundedFrames) {
  XSpace space;
  {
    XPlaneBuilder plane(space.add_planes());
    plane.SetId(0);
    plane.SetName("/device:TPU:0");
    XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
    ops.SetDisplayId(1);
    ops.SetName("XLA Ops");
    ops.SetTimestampNs(0);
    tsl::profiler::XEventMetadata* meta = plane.GetOrCreateEventMetadata("op");
    const tsl::profiler::XStatMetadata* gid_stat =
        plane.GetOrCreateStatMetadata("group_id");
    const tsl::profiler::XStatMetadata* flow_stat =
        plane.GetOrCreateStatMetadata("flow");
    constexpr int kNumEvents = 140000;
    for (int i = 0; i < kNumEvents; ++i) {
      XEventBuilder ev = ops.AddEvent(*meta);
      ev.SetOffsetPs(static_cast<int64_t>(i + 1) * 1000);
      ev.SetDurationPs(100);
      // Span a group_id run across the 65,536-event frame boundary.
      ev.AddStatValue(*gid_stat, int64_t{i < 70000 ? 10 : 20});
      if (i == 0 || i == 65535 || i == 65536 || i == 131072) {
        const uint64_t flow_id = 1000 + static_cast<uint64_t>(i);
        XFlow flow(flow_id, XFlow::kFlowOut,
                   tsl::profiler::ContextType::kGeneric);
        ev.AddStatValue(*flow_stat, flow.ToStatValue());
      }
    }
  }

  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  opts.sparse_event_metadata = true;
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }

  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> frames,
      builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/65536));
  std::vector<std::string> emitted_frames;
  std::string combined;
  tensorflow::profiler::ZstdCompressorContext zstd_ctx;
  for (size_t i = 0; i < frames.size(); ++i) {
    std::string wire_frame;
    ASSERT_OK(AppendCompressedFrame(frames[i].response(),
                                    i == 0
                                        ? FrameHeaderMode::kIncludeMagicHeader
                                        : FrameHeaderMode::kContinuation,
                                    &zstd_ctx, &wire_frame));
    if (i + 1 == frames.size()) {
      AppendEndOfStreamFrame(&wire_frame);
    }
    combined.append(wire_frame);
    emitted_frames.push_back(std::move(wire_frame));
  }

  // 140,000 events with 65,536 events/frame cap must produce exactly 3 frames,
  // with kXChunkMagic only on frame 0 and 4-byte zero EOS on the last frame.
  ASSERT_EQ(emitted_frames.size(), 3u);
  EXPECT_TRUE(
      absl::StartsWith(emitted_frames[0], tensorflow::profiler::kXChunkMagic));
  EXPECT_FALSE(
      absl::StartsWith(emitted_frames[1], tensorflow::profiler::kXChunkMagic));
  ASSERT_GE(emitted_frames.back().size(), 4u);
  EXPECT_EQ(absl::string_view(emitted_frames.back())
                .substr(emitted_frames.back().size() - 4),
            absl::string_view("\0\0\0\0", 4));
  for (const std::string& frame : emitted_frames) {
    EXPECT_LT(frame.size(), 1U << 20);
  }
  ASSERT_OK_AND_ASSIGN(TraceDataResponse decoded, DecodeXchnStream(combined));
  ASSERT_THAT(decoded.complete_events(), SizeIs(3));
  size_t total_decoded_events = 0;
  for (const TraceEventSeries& s : decoded.complete_events()) {
    total_decoded_events += s.deltas_size();
    EXPECT_LE(s.deltas_size(), 65536);
    int64_t rle_sum = 0;
    for (int32_t rl : s.group_id_run_lengths()) {
      rle_sum += rl;
    }
    EXPECT_EQ(rle_sum, s.deltas_size());
  }
  EXPECT_EQ(total_decoded_events, 140000);

  // Frame 0: events [0, 65536) -> group_id 10 (65536), flows at 0 and 65535.
  const TraceEventSeries& s0 = decoded.complete_events(0);
  EXPECT_EQ(s0.deltas_size(), 65536);
  EXPECT_THAT(s0.group_id_run_values(), ElementsAre(10));
  EXPECT_THAT(s0.group_id_run_lengths(), ElementsAre(65536));
  EXPECT_THAT(s0.event_metadata_indices(), ElementsAre(0, 65535));
  ASSERT_THAT(s0.event_metadata(), SizeIs(2));
  EXPECT_EQ(s0.event_metadata(0).flow_id(), 1000u);
  EXPECT_EQ(s0.event_metadata(1).flow_id(), 66535u);

  // Frame 1: events [65536, 131072) -> group_id 10 (4464) then 20 (61072),
  // sparse event_metadata_indices reset to 0 at boundary 65536.
  const TraceEventSeries& s1 = decoded.complete_events(1);
  EXPECT_EQ(s1.deltas_size(), 65536);
  EXPECT_THAT(s1.group_id_run_values(), ElementsAre(10, 20));
  EXPECT_THAT(s1.group_id_run_lengths(), ElementsAre(4464, 61072));
  EXPECT_THAT(s1.event_metadata_indices(), ElementsAre(0));
  ASSERT_THAT(s1.event_metadata(), SizeIs(1));
  EXPECT_EQ(s1.event_metadata(0).flow_id(), 66536u);

  // Frame 2: events [131072, 140000) -> group_id 20 (8928), flow at index 0.
  const TraceEventSeries& s2 = decoded.complete_events(2);
  EXPECT_EQ(s2.deltas_size(), 8928);
  EXPECT_THAT(s2.group_id_run_values(), ElementsAre(20));
  EXPECT_THAT(s2.group_id_run_lengths(), ElementsAre(8928));
  EXPECT_THAT(s2.event_metadata_indices(), ElementsAre(0));
  ASSERT_THAT(s2.event_metadata(), SizeIs(1));
  EXPECT_EQ(s2.event_metadata(0).flow_id(), 132072u);
}

TEST(XChunkTraceDataBuilderTest, AsyncTrackWithSparseEventMetadata) {
  XSpace space;
  constexpr uint32_t kHostId = 0;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XStatMetadata* gid_stat =
      plane.GetOrCreateStatMetadata("group_id");
  tsl::profiler::XEventMetadata* async_meta =
      plane.GetOrCreateEventMetadata("async_dma");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1);
  for (int i = 0; i < 6; ++i) {
    XEventBuilder ev = ops.AddEvent(*async_meta);
    ev.SetOffsetPs((i + 1) * 1000);
    ev.SetDurationPs(200);
    ev.AddStatValue(*is_async_stat, int64_t{1});
    if (i < 2) {
      ev.AddStatValue(*gid_stat, int64_t{42});
    } else {
      ev.AddStatValue(*gid_stat, int64_t{99});
    }
    if (i == 1) {
      ev.AddStatValue(*flow_stat, XFlow(555, XFlow::kFlowOut,
                                        tsl::profiler::ContextType::kTfExecutor)
                                      .ToStatValue());
    } else if (i == 2) {
      ev.AddStatValue(*flow_stat, XFlow(0, XFlow::kFlowOut,
                                        tsl::profiler::ContextType::kLegacy)
                                      .ToStatValue());
    } else if (i == 3) {
      ev.AddStatValue(*flow_stat, XFlow(0, XFlow::kFlowOut,
                                        tsl::profiler::ContextType::kTfExecutor)
                                      .ToStatValue());
    } else {
      ev.AddStatValue(*flow_stat, XFlow(0, XFlow::kFlowOut,
                                        tsl::profiler::ContextType::kGeneric)
                                      .ToStatValue());
    }
  }

  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  opts.sparse_event_metadata = true;
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }

  // Verify sparse metadata + RLE group_id on async tracks.
  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> frames,
      builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/65536));
  ASSERT_OK_AND_ASSIGN(const std::string combined, EncodeXchnStream(frames));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(combined));
  ASSERT_THAT(resp.async_events(), SizeIs(1));
  const TraceEventSeries& async_series = resp.async_events(0);
  EXPECT_EQ(async_series.deltas_size(), 6);
  EXPECT_THAT(async_series.group_id_run_values(), ElementsAre(42, 99));
  EXPECT_THAT(async_series.group_id_run_lengths(), ElementsAre(2, 4));
  EXPECT_THAT(async_series.event_metadata_indices(), ElementsAre(1, 3));
  ASSERT_THAT(async_series.event_metadata(), SizeIs(2));
  EXPECT_EQ(async_series.event_metadata(0).flow_id(), 555u);
  const uint32_t cat_ref = async_series.event_metadata(0).flow_category();
  ASSERT_LT(cat_ref, static_cast<uint32_t>(resp.interned_strings_size()));
  EXPECT_EQ(resp.interned_strings(cat_ref),
            tsl::profiler::GetContextTypeString(
                tsl::profiler::ContextType::kTfExecutor));
  EXPECT_EQ(async_series.event_metadata(1).flow_id(), 0u);
  EXPECT_EQ(
      resp.interned_strings(async_series.event_metadata(1).flow_category()),
      tsl::profiler::GetContextTypeString(
          tsl::profiler::ContextType::kTfExecutor));
}

TEST(XChunkTraceDataBuilderTest, AppendCompressedFrameRejectsNullOutput) {
  TraceDataResponse frame;
  EXPECT_THAT(AppendCompressedFrame(frame, FrameHeaderMode::kIncludeMagicHeader,
                                    /*zstd_ctx=*/nullptr, /*out=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Compression error from an uninitialized ZstdCompressorContext must
  // propagate without appending partial header/length bytes to `out`.
  tensorflow::profiler::ZstdCompressorContext uninitialized_ctx = tensorflow::
      profiler::ZstdCompressorContext::CreateUninitializedForTesting();
  std::string out = "prefix";
  EXPECT_THAT(AppendCompressedFrame(frame, FrameHeaderMode::kIncludeMagicHeader,
                                    &uninitialized_ctx, &out),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(out, "prefix");
  // AppendEndOfStreamFrame(nullptr) is a safe no-op.
  AppendEndOfStreamFrame(/*out=*/nullptr);
}

TEST(XChunkTraceDataBuilderTest,
     AppendCompressedFrameMultiFrameAndEndOfStreamRoundTrip) {
  TraceDataResponse frame1;
  frame1.add_interned_strings("");
  frame1.add_interned_strings("op_one");
  frame1.set_full_timespan_start_ps(100);
  frame1.set_full_timespan_end_ps(500);
  Process* proc = frame1.mutable_metadata()->add_processes();
  proc->set_id(1);
  proc->set_name("TPU:0");

  TraceDataResponse frame2;
  frame2.set_full_timespan_start_ps(123);

  tensorflow::profiler::ZstdCompressorContext zstd_ctx;
  std::string xchn_frames;
  ASSERT_OK(AppendCompressedFrame(frame1, FrameHeaderMode::kIncludeMagicHeader,
                                  &zstd_ctx, &xchn_frames));
  ASSERT_OK(AppendCompressedFrame(frame2, FrameHeaderMode::kContinuation,
                                  &zstd_ctx, &xchn_frames));
  AppendEndOfStreamFrame(&xchn_frames);

  auto decode_le_u32 = [](absl::string_view bytes, size_t offset) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 1]))
            << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 2]))
            << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(bytes[offset + 3]))
            << 24);
  };

  constexpr absl::string_view kMagic = tensorflow::profiler::kXChunkMagic;
  ASSERT_GE(xchn_frames.size(), kMagic.size() + 4);
  EXPECT_EQ(absl::string_view(xchn_frames).substr(0, kMagic.size()), kMagic);

  // Frame 1: starts right after the 4-byte magic header.
  const size_t frame1_len_offset = kMagic.size();
  const uint32_t frame1_len = decode_le_u32(xchn_frames, frame1_len_offset);
  ASSERT_GT(frame1_len, 0u);
  const size_t frame1_payload_offset = frame1_len_offset + 4;
  const size_t frame1_end = frame1_payload_offset + frame1_len;
  ASSERT_LE(frame1_end + 4, xchn_frames.size());
  ASSERT_OK_AND_ASSIGN(const std::string frame1_decompressed,
                       ZstdCompression::Decompress(
                           absl::string_view(xchn_frames)
                               .substr(frame1_payload_offset, frame1_len)));
  TraceDataResponse frame1_rt;
  ASSERT_TRUE(frame1_rt.ParseFromString(frame1_decompressed));
  EXPECT_THAT(frame1_rt, EqualsProto(frame1));

  // Frame 2: immediately follows Frame 1 with no duplicate magic header.
  EXPECT_NE(absl::string_view(xchn_frames).substr(frame1_end, kMagic.size()),
            kMagic);
  const uint32_t frame2_len = decode_le_u32(xchn_frames, frame1_end);
  ASSERT_GT(frame2_len, 0u);
  const size_t frame2_payload_offset = frame1_end + 4;
  const size_t frame2_end = frame2_payload_offset + frame2_len;
  ASSERT_EQ(frame2_end + 4, xchn_frames.size());
  ASSERT_OK_AND_ASSIGN(const std::string frame2_decompressed,
                       ZstdCompression::Decompress(
                           absl::string_view(xchn_frames)
                               .substr(frame2_payload_offset, frame2_len)));
  TraceDataResponse frame2_rt;
  ASSERT_TRUE(frame2_rt.ParseFromString(frame2_decompressed));
  EXPECT_THAT(frame2_rt, EqualsProto(frame2));

  // End-of-stream sentinel: exact 4-byte little-endian 0 right after Frame 2.
  EXPECT_EQ(decode_le_u32(xchn_frames, frame2_end), 0u);
}

TEST(XChunkTraceDataBuilderTest, FlushDefersPendingLinesAndHoldsHostThreads) {
  XSpace space;
  {
    XPlaneBuilder tpu(space.add_planes());
    tpu.SetId(0);
    tpu.SetName("/device:TPU:0");
    tsl::profiler::XEventMetadata* op = tpu.GetOrCreateEventMetadata("op");
    XLineBuilder open_line = tpu.GetOrCreateLine(/*line_id=*/1);
    open_line.SetDisplayId(1);
    open_line.SetName("XLA Ops");
    open_line.SetTimestampNs(0);
    open_line.AddEvent(*op).SetOffsetPs(1000);
    open_line.AddEvent(*op).SetOffsetPs(2000);

    // Line 2 has an empty first slice so track.events is empty while dirty.
    XLineBuilder empty_line = tpu.GetOrCreateLine(/*line_id=*/2);
    empty_line.SetDisplayId(2);
    empty_line.SetName("EmptyLine");
    empty_line.SetTimestampNs(0);

    // Line 3 shares DisplayId=1 to cover already-announced track registration.
    XLineBuilder shared_tid_line = tpu.GetOrCreateLine(/*line_id=*/3);
    shared_tid_line.SetDisplayId(1);
    shared_tid_line.SetName("XLA Ops");
    shared_tid_line.SetTimestampNs(0);
    shared_tid_line.AddEvent(*op).SetOffsetPs(3000);
  }
  {
    XPlaneBuilder host(space.add_planes());
    host.SetId(1);
    host.SetName(tsl::profiler::kHostThreadsPlaneName);
    tsl::profiler::XEventMetadata* hop =
        host.GetOrCreateEventMetadata("host_op");
    XLineBuilder hline = host.GetOrCreateLine(/*line_id=*/10);
    hline.SetDisplayId(10);
    hline.SetName("Worker");
    hline.SetTimestampNs(0);
    hline.AddEvent(*hop).SetOffsetPs(1500);
  }

  auto feed_open_chunks = [&](XChunkTraceDataBuilder& builder,
                              bool include_host_end) {
    XChunk header;
    header.mutable_stream_header()->set_hostname("myhost");
    header.mutable_stream_header()->set_host_id(kHostId);
    EXPECT_OK(builder.Consume(header));

    int next_custom = 0;
    const XPlane& tpu_plane = space.planes(0);
    const uint32_t tpu_pid =
        TraceViewerProcessId(tpu_plane, kHostId, &next_custom);
    StreamingPlaneChunker tpu_chunker(
        tpu_plane, /*plane_index=*/0, tpu_pid, "myhost /device:TPU:0", kHostId,
        XChunkOptions{},
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
    // Feed line 1 as non-last slice (pending_lines > 0) and line 2 as empty.
    tpu_chunker.ChunkLine(
        tpu_plane.lines(0), /*start_time_ns=*/0,
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); },
        /*is_last_slice=*/false);
    tpu_chunker.ChunkLine(
        tpu_plane.lines(1), /*start_time_ns=*/0,
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); },
        /*is_last_slice=*/true);

    const XPlane& host_plane = space.planes(1);
    const uint32_t host_pid =
        TraceViewerProcessId(host_plane, kHostId, &next_custom);
    StreamingPlaneChunker host_chunker(
        host_plane, /*plane_index=*/1, host_pid,
        absl::StrCat("myhost ", host_plane.name()), kHostId, XChunkOptions{},
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
    host_chunker.ChunkLine(
        host_plane.lines(0), /*start_time_ns=*/0,
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); },
        /*is_last_slice=*/include_host_end);
  };

  // Exercise Flush() deferring pending TPU line, clearing empty dirty line,
  // and holding open Host Threads plane until end chunk arrives.
  {
    XChunkTraceDataOptions opts;
    opts.resolution = 0;
    XChunkTraceDataBuilder builder(opts);
    feed_open_chunks(builder, /*include_host_end=*/false);
    std::optional<TraceDataResponse> mid = builder.Flush();
    EXPECT_FALSE(mid.has_value());

    XChunk end_chunk;
    end_chunk.mutable_end();
    ASSERT_OK(builder.Consume(end_chunk));

    std::optional<TraceDataResponse> flushed = builder.Flush();
    ASSERT_TRUE(flushed.has_value());
    EXPECT_GE(flushed->complete_events_size(), 2);
    // Subsequent Flush() with no new data returns nullopt.
    EXPECT_FALSE(builder.Flush().has_value());

    // Feed line 3 sharing already-announced DisplayId=1.
    int next_custom = 0;
    const XPlane& tpu_plane = space.planes(0);
    StreamingPlaneChunker tpu_chunker(
        tpu_plane, /*plane_index=*/0,
        TraceViewerProcessId(tpu_plane, kHostId, &next_custom),
        "myhost /device:TPU:0", kHostId, XChunkOptions{},
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
    tpu_chunker.ChunkLine(
        tpu_plane.lines(2), /*start_time_ns=*/0,
        [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); },
        /*is_last_slice=*/true);
    std::optional<TraceDataResponse> second = builder.Flush();
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(second->complete_events_size(), 1);
  }

  // Exercise FlushFrames(kIntermediate) holding open Host Threads plane with
  // empty dirty_tids (both unannounced_tids and empty-lines cases).
  {
    XChunkTraceDataOptions opts;
    opts.resolution = 0;
    XChunkTraceDataBuilder builder(opts);
    XChunk header;
    header.mutable_stream_header()->set_hostname("myhost");
    header.mutable_stream_header()->set_host_id(kHostId);
    ASSERT_OK(builder.Consume(header));

    // Open Host Threads plane with 0 lines (!announced, empty dirty/unannounced
    // tids), then intermediate flush holds it in dirty_pids_.
    XChunk empty_host_plane;
    XChunkPlane* hp = empty_host_plane.mutable_plane();
    hp->set_plane_index(0);
    hp->set_process_id(99);
    hp->set_process_name(
        absl::StrCat("myhost ", tsl::profiler::kHostThreadsPlaneName));
    ASSERT_OK(builder.Consume(empty_host_plane));

    // Also add an open Host Threads plane with 1 line and 0 events so
    // unannounced_tids is non-empty while dirty_tids is empty.
    XChunk line_host_plane;
    XChunkPlane* hp2 = line_host_plane.mutable_plane();
    hp2->set_plane_index(1);
    hp2->set_process_id(100);
    hp2->set_process_name(
        absl::StrCat("myhost ", tsl::profiler::kHostThreadsPlaneName));
    XChunkLine* hl = hp2->add_lines();
    hl->set_line_id(1);
    hl->set_display_id(1);
    hl->set_name("T1");
    hl->set_display_name("T1");
    hl->set_num_events(1);
    ASSERT_OK(builder.Consume(line_host_plane));

    ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> inter_frames,
                         builder.FlushFrames(FlushMode::kIntermediate,
                                             /*max_events_per_frame=*/65536));
    EXPECT_THAT(inter_frames, IsEmpty());
    ASSERT_OK_AND_ASSIGN(
        std::vector<XChunkTraceDataFrame> final_frames,
        builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/65536));
    ASSERT_OK_AND_ASSIGN(const std::string final_bytes,
                         EncodeXchnStream(final_frames));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse decoded_final,
                         DecodeXchnStream(final_bytes));
    const TraceDataResponse canonical_final =
        CanonicalizeTraceDataResponse(decoded_final);
    ASSERT_THAT(canonical_final.metadata().processes(), SizeIs(2));
    EXPECT_EQ(canonical_final.metadata().processes(0).id(), 99u);
    EXPECT_THAT(canonical_final.metadata().processes(0).threads(), IsEmpty());
    EXPECT_EQ(canonical_final.metadata().processes(1).id(), 100u);
    ASSERT_THAT(canonical_final.metadata().processes(1).threads(), SizeIs(1));
    EXPECT_EQ(canonical_final.metadata().processes(1).threads(0).id(), 1u);
    EXPECT_EQ(canonical_final.metadata().processes(1).threads(0).name(), "T1");
  }

  // Exercise FlushFrames(kIntermediate) holding open Host Threads plane,
  // skipping empty dirty tracks, then releasing on kFinal.
  {
    XChunkTraceDataOptions opts;
    opts.resolution = 0;
    XChunkTraceDataBuilder builder(opts);
    feed_open_chunks(builder, /*include_host_end=*/false);
    ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> inter_frames,
                         builder.FlushFrames(FlushMode::kIntermediate,
                                             /*max_events_per_frame=*/65536));
    // TPU events emitted; Host Threads complete track held until kFinal.
    ASSERT_FALSE(inter_frames.empty());
    ASSERT_OK_AND_ASSIGN(
        std::vector<XChunkTraceDataFrame> final_frames,
        builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/65536));
    ASSERT_FALSE(final_frames.empty());
    std::vector<XChunkTraceDataFrame> all_frames;
    all_frames.reserve(inter_frames.size() + final_frames.size());
    for (XChunkTraceDataFrame& f : inter_frames) {
      all_frames.push_back(std::move(f));
    }
    for (XChunkTraceDataFrame& f : final_frames) {
      all_frames.push_back(std::move(f));
    }
    ASSERT_OK_AND_ASSIGN(const std::string combined,
                         EncodeXchnStream(all_frames));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse decoded, DecodeXchnStream(combined));
    EXPECT_GE(decoded.complete_events_size(), 2);
  }
}

TEST(XChunkTraceDataBuilderTest, FinalFlushAnnouncesEmptyDynamicCounterPlane) {
  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  XChunkTraceDataBuilder builder(opts);

  XChunk header;
  header.mutable_stream_header()->set_hostname("myhost");
  header.mutable_stream_header()->set_host_id(kHostId);
  ASSERT_OK(builder.Consume(header));

  // Plane with no upfront lines so AddPlane does not mark pid dirty.
  XChunk plane_chunk;
  XChunkPlane* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_process_id(7);
  plane->set_process_name("myhost /device:TPU:0");
  ASSERT_OK(builder.Consume(plane_chunk));

  // Dynamic counter line with 0 events registers the process in processes_ and
  // dirty_pids_, so FlushMode::kFinal announces it.
  XChunk events_chunk;
  XChunkEvents* events = events_chunk.mutable_events();
  events->set_plane_index(0);
  events->set_line_id(1);
  events->set_num_events(0);
  XChunkLine line_info;
  line_info.set_line_id(1);
  line_info.set_display_id(1);
  line_info.set_name(std::string(tsl::profiler::kCounterEventsLineName));
  line_info.set_display_name(
      std::string(tsl::profiler::kCounterEventsLineName));
  events->line_info = std::move(line_info);
  ASSERT_OK(builder.Consume(events_chunk));

  XChunk end_chunk;
  end_chunk.mutable_end();
  ASSERT_OK(builder.Consume(end_chunk));

  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> frames,
      builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/65536));
  ASSERT_THAT(frames, SizeIs(1));
  ASSERT_THAT(frames[0].response().metadata().processes(), SizeIs(1));
  EXPECT_EQ(frames[0].response().metadata().processes(0).name(),
            "myhost /device:TPU:0");
}

TEST(XChunkTraceDataBuilderTest, FlushAnnouncesEmptyDynamicCounterPlane) {
  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  XChunkTraceDataBuilder builder(opts);

  XChunk header;
  header.mutable_stream_header()->set_hostname("myhost");
  header.mutable_stream_header()->set_host_id(kHostId);
  ASSERT_OK(builder.Consume(header));

  XChunk plane_chunk;
  XChunkPlane* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_process_id(7);
  plane->set_process_name("myhost /device:TPU:0");
  ASSERT_OK(builder.Consume(plane_chunk));

  XChunk events_chunk;
  XChunkEvents* events = events_chunk.mutable_events();
  events->set_plane_index(0);
  events->set_line_id(1);
  events->set_num_events(0);
  events->set_last_chunk(true);
  XChunkLine line_info;
  line_info.set_line_id(1);
  line_info.set_display_id(1);
  line_info.set_name(std::string(tsl::profiler::kCounterEventsLineName));
  line_info.set_display_name(
      std::string(tsl::profiler::kCounterEventsLineName));
  events->line_info = std::move(line_info);
  ASSERT_OK(builder.Consume(events_chunk));

  const std::optional<TraceDataResponse> flushed = builder.Flush();
  ASSERT_TRUE(flushed.has_value());
  ASSERT_THAT(flushed->metadata().processes(), SizeIs(1));
  EXPECT_EQ(flushed->metadata().processes(0).id(), 7u);
  EXPECT_EQ(flushed->metadata().processes(0).name(), "myhost /device:TPU:0");
}

TEST(XChunkTraceDataBuilderTest, SparseAsyncFlowNoneParityWithLegacy) {
  XSpace space;
  {
    XPlaneBuilder plane(space.add_planes());
    plane.SetId(0);
    plane.SetName("/device:TPU:0");
    tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kFlow));
    tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
    tsl::profiler::XStatMetadata* gid_stat =
        plane.GetOrCreateStatMetadata("group_id");
    tsl::profiler::XEventMetadata* async_meta =
        plane.GetOrCreateEventMetadata("async_flow");

    XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
    ops.SetDisplayId(1);
    ops.SetName("XLA Ops");
    ops.SetTimestampNs(1);

    auto encode_unspecified_flow = [](uint64_t flow_id,
                                      ContextType category) -> uint64_t {
      const uint64_t encoded =
          XFlow(flow_id, XFlow::kFlowOut, category).ToStatValue() &
          ~uint64_t{0x3};
      const XFlow decoded = XFlow::FromStatValue(encoded);
      EXPECT_EQ(decoded.Direction(), XFlow::kFlowUnspecified);
      EXPECT_EQ(decoded.Id(), flow_id);
      EXPECT_EQ(decoded.Category(), category);
      return encoded;
    };

    // 0: FLOW_NONE, duration > 0, kGeneric -> flow_id suppressed, no metadata.
    {
      XEventBuilder ev = ops.AddEvent(*async_meta);
      ev.SetOffsetPs(1000);
      ev.SetDurationPs(50);
      ev.AddStatValue(*is_async_stat, int64_t{1});
      ev.AddStatValue(*gid_stat, int64_t{7});
      ev.AddStatValue(*flow_stat,
                      encode_unspecified_flow(42, ContextType::kGeneric));
    }
    // 1: FLOW_NONE, duration > 0, kTfExecutor -> category only, flow_id == 0.
    {
      XEventBuilder ev = ops.AddEvent(*async_meta);
      ev.SetOffsetPs(2000);
      ev.SetDurationPs(50);
      ev.AddStatValue(*is_async_stat, int64_t{1});
      ev.AddStatValue(*gid_stat, int64_t{7});
      ev.AddStatValue(*flow_stat,
                      encode_unspecified_flow(43, ContextType::kTfExecutor));
    }
    // 2: FLOW_NONE, duration == 0, kGeneric -> instant event keeps flow_id.
    {
      XEventBuilder ev = ops.AddEvent(*async_meta);
      ev.SetOffsetPs(3000);
      ev.SetDurationPs(0);
      ev.AddStatValue(*is_async_stat, int64_t{1});
      ev.AddStatValue(*gid_stat, int64_t{8});
      ev.AddStatValue(*flow_stat,
                      encode_unspecified_flow(44, ContextType::kGeneric));
    }
    // 3: FLOW_START (kFlowOut), duration > 0, kGeneric -> keeps flow_id.
    {
      XEventBuilder ev = ops.AddEvent(*async_meta);
      ev.SetOffsetPs(4000);
      ev.SetDurationPs(50);
      ev.AddStatValue(*is_async_stat, int64_t{1});
      ev.AddStatValue(*gid_stat, int64_t{8});
      ev.AddStatValue(
          *flow_stat,
          XFlow(45, XFlow::kFlowOut, ContextType::kGeneric).ToStatValue());
    }
  }

  XChunkTraceDataOptions opts;
  opts.resolution = 0;
  opts.sparse_event_metadata = true;
  ASSERT_OK_AND_ASSIGN(
      const TraceDataResponse legacy,
      BuildLegacyTraceDataResponse(space, "myhost", kHostId, opts));

  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(const TraceDataResponse xchunk_resp, builder.Finish());

  ASSERT_THAT(xchunk_resp.async_events(), SizeIs(1));
  const TraceEventSeries& async_series = xchunk_resp.async_events(0);
  EXPECT_THAT(async_series.group_id_run_values(), ElementsAre(7, 8));
  EXPECT_THAT(async_series.group_id_run_lengths(), ElementsAre(2, 2));
  EXPECT_THAT(async_series.event_metadata_indices(), ElementsAre(1, 2, 3));
  ASSERT_THAT(async_series.event_metadata(), SizeIs(3));
  EXPECT_EQ(async_series.event_metadata(0).flow_id(), 0u);
  EXPECT_EQ(xchunk_resp.interned_strings(
                async_series.event_metadata(0).flow_category()),
            tsl::profiler::GetContextTypeString(ContextType::kTfExecutor));
  EXPECT_EQ(async_series.event_metadata(1).flow_id(), 44u);
  EXPECT_EQ(async_series.event_metadata(2).flow_id(), 45u);

  EXPECT_THAT(CanonicalizeTraceDataResponse(xchunk_resp),
              EqualsProto(CanonicalizeTraceDataResponse(legacy)));
}

TEST(XChunkTraceDataBuilderTest,
     ThreadPoolGrouperSplitsHostThreadsAndSubprocessesIntoPoolProcesses) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XSpace space;
  *space.add_planes() = BuildHostThreadsPlane({{100, "main/100"},
                                               {101, "pool_b-1/101"},
                                               {102, "pool_b-2/102"},
                                               {201, "pool_a_1/201"},
                                               {202, "pool_a_2/202"},
                                               {203, "pool_a_3/203"}},
                                              /*events_per_line=*/1);
  XPlane sub_plane = BuildHostThreadsPlane(
      {{300, "submain/300"}, {301, "subpool-1/301"}, {302, "subpool-2/302"}},
      /*events_per_line=*/1);
  sub_plane.set_id(2);
  sub_plane.set_name("/host:CPU [42]");
  *space.add_planes() = std::move(sub_plane);

  auto make_chunks = [&](bool reversed) {
    std::vector<XChunk> chunks;
    XChunk header;
    header.mutable_stream_header()->set_hostname("host0");
    header.mutable_stream_header()->set_host_id(0);
    chunks.push_back(std::move(header));
    for (int idx = 0; idx < space.planes_size(); ++idx) {
      const int plane_i = reversed ? (space.planes_size() - 1 - idx) : idx;
      const XPlane& plane = space.planes(plane_i);
      ChunkXPlane(plane, /*plane_index=*/idx, host_pid,
                  absl::StrCat("host0 ", plane.name()), XChunkOptions{},
                  [&](XChunk&& chunk) { chunks.push_back(std::move(chunk)); });
    }
    XChunk end;
    end.mutable_end();
    chunks.push_back(std::move(end));
    return chunks;
  };

  const std::vector<XChunk> chunks = make_chunks(/*reversed=*/false);
  XChunkTraceDataBuilder finish_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder stream_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder flush_builder(XChunkTraceDataOptions{});
  std::string streamed_bytes;
  TraceDataResponse merged_flush_resp;
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(finish_builder.Consume(chunk));
    ASSERT_OK(stream_builder.Consume(chunk));
    ASSERT_OK(flush_builder.Consume(chunk));
    if (chunk.has_events() && chunk.events().last_chunk()) {
      ASSERT_OK_AND_ASSIGN(std::string frame,
                           stream_builder.FlushCompressedFrame(false));
      streamed_bytes.append(frame);
    }
    if (std::optional<TraceDataResponse> inc = flush_builder.Flush()) {
      merged_flush_resp.MergeFrom(*inc);
    }
  }
  ASSERT_OK_AND_ASSIGN(std::string eos,
                       stream_builder.FlushCompressedFrame(true));
  streamed_bytes.append(eos);
  ASSERT_OK_AND_ASSIGN(TraceDataResponse final_inc, flush_builder.Finish());
  merged_flush_resp.MergeFrom(final_inc);

  ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp, finish_builder.Finish());
  const TraceDataResponse canonical =
      CanonicalizeTraceDataResponse(finish_resp);
  ASSERT_OK_AND_ASSIGN(TraceDataResponse stream_resp,
                       DecodeXchnStream(streamed_bytes));
  EXPECT_THAT(CanonicalizeTraceDataResponse(stream_resp),
              EqualsProto(canonical));
  EXPECT_THAT(CanonicalizeTraceDataResponse(merged_flush_resp),
              EqualsProto(canonical));

  ASSERT_THAT(canonical.metadata().processes(), SizeIs(5));
  EXPECT_EQ(canonical.metadata().processes(0).id(), 701u);
  EXPECT_EQ(canonical.metadata().processes(0).name(), "host0 /host:CPU");
  ASSERT_THAT(canonical.metadata().processes(0).threads(), SizeIs(1));
  EXPECT_EQ(canonical.metadata().processes(0).threads(0).id(), 100u);
  EXPECT_EQ(canonical.metadata().processes(1).id(), 702u);
  EXPECT_EQ(canonical.metadata().processes(1).name(), "host0 pool_a");
  EXPECT_THAT(canonical.metadata().processes(1).threads(), SizeIs(3));
  EXPECT_EQ(canonical.metadata().processes(2).id(), 703u);
  EXPECT_EQ(canonical.metadata().processes(2).name(), "host0 pool_b");
  EXPECT_THAT(canonical.metadata().processes(2).threads(), SizeIs(2));
  EXPECT_EQ(canonical.metadata().processes(3).id(), 704u);
  EXPECT_EQ(canonical.metadata().processes(3).name(), "host0 /host:CPU [42]");
  ASSERT_THAT(canonical.metadata().processes(3).threads(), SizeIs(1));
  EXPECT_EQ(canonical.metadata().processes(3).threads(0).id(), 300u);
  EXPECT_EQ(canonical.metadata().processes(4).id(), 705u);
  EXPECT_EQ(canonical.metadata().processes(4).name(), "host0 subpool");
  EXPECT_THAT(canonical.metadata().processes(4).threads(), SizeIs(2));

  // Subprocess arriving and flushing before main `/host:CPU` produces the
  // exact same PID layout.
  XChunkTraceDataBuilder reversed_builder(XChunkTraceDataOptions{});
  std::string reversed_bytes;
  for (const XChunk& chunk : make_chunks(/*reversed=*/true)) {
    ASSERT_OK(reversed_builder.Consume(chunk));
    if (chunk.has_events() && chunk.events().last_chunk()) {
      ASSERT_OK_AND_ASSIGN(std::string frame,
                           reversed_builder.FlushCompressedFrame(false));
      reversed_bytes.append(frame);
    }
  }
  ASSERT_OK_AND_ASSIGN(std::string rev_eos,
                       reversed_builder.FlushCompressedFrame(true));
  reversed_bytes.append(rev_eos);
  ASSERT_OK_AND_ASSIGN(TraceDataResponse reversed_resp,
                       DecodeXchnStream(reversed_bytes));
  EXPECT_THAT(CanonicalizeTraceDataResponse(reversed_resp),
              EqualsProto(canonical));
}

TEST(XChunkTraceDataBuilderTest,
     HostCounterSeriesSurviveWhenAllHostThreadsMoveToPools) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XPlane plane = BuildHostThreadsPlane({{201, "pool_a_1/201"},
                                        {202, "pool_a_2/202"},
                                        {301, "pool_b_1/301"},
                                        {302, "pool_b_2/302"}},
                                       /*events_per_line=*/1);
  {
    XPlaneBuilder host(&plane);
    XLineBuilder counters = host.GetOrCreateLine(/*line_id=*/900);
    counters.SetName(tsl::profiler::kCounterEventsLineName);
    counters.SetTimestampNs(1);
    tsl::profiler::XEventMetadata* usage =
        host.GetOrCreateEventMetadata("cpu_usage");
    tsl::profiler::XStatMetadata* value_stat =
        host.GetOrCreateStatMetadata("value");
    for (int i = 0; i < 2; ++i) {
      XEventBuilder ev = counters.AddEvent(*usage);
      ev.SetOffsetPs(100 * (i + 1));
      ev.AddStatValue(*value_stat, 0.5 * (i + 1));
    }
  }
  std::vector<XChunk> chunks;
  ChunkXPlane(plane, /*plane_index=*/0, host_pid, "host0 /host:CPU",
              XChunkOptions{},
              [&](XChunk&& chunk) { chunks.push_back(std::move(chunk)); });
  XChunk end;
  end.mutable_end();
  chunks.push_back(std::move(end));

  XChunkTraceDataBuilder finish_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder stream_builder(XChunkTraceDataOptions{});
  std::string streamed_bytes;
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(finish_builder.Consume(chunk));
    ASSERT_OK(stream_builder.Consume(chunk));
    ASSERT_OK_AND_ASSIGN(std::string frame,
                         stream_builder.FlushCompressedFrame(false));
    streamed_bytes.append(frame);
  }
  ASSERT_OK_AND_ASSIGN(std::string eos,
                       stream_builder.FlushCompressedFrame(true));
  streamed_bytes.append(eos);

  ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp, finish_builder.Finish());
  const TraceDataResponse canonical =
      CanonicalizeTraceDataResponse(finish_resp);
  ASSERT_THAT(canonical.metadata().processes(), SizeIs(3));
  EXPECT_EQ(canonical.metadata().processes(0).id(), 701u);
  EXPECT_THAT(canonical.metadata().processes(0).threads(), IsEmpty());
  ASSERT_THAT(canonical.counter_events(), SizeIs(1));
  EXPECT_EQ(canonical.counter_events(0).metadata().process_id(), 701u);
  EXPECT_THAT(canonical.counter_events(0).deltas(), SizeIs(2));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse stream_resp,
                       DecodeXchnStream(streamed_bytes));
  EXPECT_THAT(CanonicalizeTraceDataResponse(stream_resp),
              EqualsProto(canonical));
}

TEST(XChunkTraceDataBuilderTest,
     HostPoolAsyncFlowEventsRelocateToPoolProcesses) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XPlane plane;
  {
    XPlaneBuilder host(&plane);
    host.SetId(1);
    host.SetName(tsl::profiler::kHostThreadsPlaneName);
    tsl::profiler::XEventMetadata* op_meta =
        host.GetOrCreateEventMetadata("pool_op");
    tsl::profiler::XEventMetadata* async_meta =
        host.GetOrCreateEventMetadata("async_rpc");
    tsl::profiler::XStatMetadata* is_async_stat = host.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
    tsl::profiler::XStatMetadata* flow_stat = host.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kFlow));

    auto add_pool_thread = [&](int64_t tid, absl::string_view name,
                               std::optional<uint64_t> async_flow_id,
                               int64_t async_offset_ps) {
      XLineBuilder line = host.GetOrCreateLine(tid);
      line.SetDisplayId(tid);
      line.SetName(name);
      line.SetTimestampNs(1);
      XEventBuilder op_ev = line.AddEvent(*op_meta);
      op_ev.SetOffsetPs(100);
      op_ev.SetDurationPs(20);
      if (async_flow_id.has_value()) {
        XEventBuilder async_ev = line.AddEvent(*async_meta);
        async_ev.SetOffsetPs(async_offset_ps);
        async_ev.SetDurationPs(40);
        async_ev.AddStatValue(*is_async_stat, int64_t{1});
        async_ev.AddStatValue(
            *flow_stat, XFlow(*async_flow_id, XFlow::kFlowOut).ToStatValue());
      }
    };
    add_pool_thread(201, "pool_a_1/201", /*async_flow_id=*/51, 200);
    add_pool_thread(301, "pool_b_1/301", /*async_flow_id=*/52, 300);
    add_pool_thread(202, "pool_a_2/202", /*async_flow_id=*/std::nullopt, 0);
    add_pool_thread(302, "pool_b_2/302", /*async_flow_id=*/std::nullopt, 0);
  }

  XChunkTraceDataBuilder stream_builder(XChunkTraceDataOptions{});
  auto consume_stream = [&](const XChunk& chunk) {
    EXPECT_OK(stream_builder.Consume(chunk));
  };
  StreamingPlaneChunker chunker(plane, /*plane_index=*/0, host_pid,
                                "host0 /host:CPU", /*host_id=*/0,
                                XChunkOptions{}, consume_stream);
  std::string streamed_bytes;
  for (const auto& line : plane.lines()) {
    chunker.ChunkLine(line, /*start_time_ns=*/0, consume_stream);
    ASSERT_OK_AND_ASSIGN(std::string f,
                         stream_builder.FlushCompressedFrame(false));
    EXPECT_THAT(f, IsEmpty());
  }
  XChunk end;
  end.mutable_end();
  consume_stream(end);
  ASSERT_OK_AND_ASSIGN(std::string eos,
                       stream_builder.FlushCompressedFrame(true));
  streamed_bytes.append(eos);
  ASSERT_OK_AND_ASSIGN(TraceDataResponse stream_resp,
                       DecodeXchnStream(streamed_bytes));
  const TraceDataResponse canonical_stream =
      CanonicalizeTraceDataResponse(stream_resp);

  ASSERT_THAT(canonical_stream.metadata().processes(), SizeIs(2));
  EXPECT_EQ(canonical_stream.metadata().processes(0).id(), 702u);
  EXPECT_EQ(canonical_stream.metadata().processes(1).id(), 703u);
  ASSERT_THAT(canonical_stream.async_events(), SizeIs(2));
  EXPECT_EQ(canonical_stream.async_events(0).metadata().process_id(), 702u);
  EXPECT_EQ(canonical_stream.async_events(0).event_metadata(0).flow_id(), 51u);
  EXPECT_EQ(canonical_stream.async_events(1).metadata().process_id(), 703u);
  EXPECT_EQ(canonical_stream.async_events(1).event_metadata(0).flow_id(), 52u);

  XChunkTraceDataBuilder finish_builder(XChunkTraceDataOptions{});
  ChunkXPlane(
      plane, /*plane_index=*/0, host_pid, "host0 /host:CPU", XChunkOptions{},
      [&](XChunk&& chunk) { EXPECT_OK(finish_builder.Consume(chunk)); });
  ASSERT_OK(finish_builder.Consume(end));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp, finish_builder.Finish());
  EXPECT_THAT(CanonicalizeTraceDataResponse(finish_resp),
              EqualsProto(canonical_stream));
}

TEST(XChunkTraceDataBuilderTest,
     SubprocessFallbackAtMaxPoolsMergesCollidingTidsAndRanksMaxHostThreads) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  const uint32_t max_pools = TracePid::MaxThreadPoolsPerHost();

  XPlane main_plane;
  {
    XPlaneBuilder host(&main_plane);
    host.SetId(1);
    host.SetName(tsl::profiler::kHostThreadsPlaneName);
    tsl::profiler::XEventMetadata* ev_meta =
        host.GetOrCreateEventMetadata("host_op");
    auto add_line = [&](int64_t tid, absl::string_view name, int num_events) {
      XLineBuilder line = host.GetOrCreateLine(tid);
      line.SetDisplayId(tid);
      line.SetName(name);
      line.SetTimestampNs(1);
      for (int e = 0; e < num_events; ++e) {
        XEventBuilder ev = line.AddEvent(*ev_meta);
        ev.SetOffsetPs(100 * (e + 1));
        ev.SetDurationPs(20);
      }
    };
    int64_t next_tid = 100;
    for (uint32_t p = 0; p < max_pools; ++p) {
      for (int i = 0; i < 5; ++i) {
        const int64_t tid = next_tid++;
        add_line(tid, absl::StrCat("early_", p, "-", i, "/", tid),
                 /*num_events=*/1);
      }
    }
    for (int64_t tid = 10; tid < 26; ++tid) {
      add_line(tid, absl::StrCat("competing", tid, "x/", tid),
               /*num_events=*/2);
    }
    // Colliding TIDs with unpooled names on main (2 events) + pool names on
    // subprocess (1 event) -> sum = 3 > 2, upgrading names to pool format.
    for (int64_t tid : {42, 43, 44}) {
      add_line(tid, absl::StrCat("unpooled_main_", tid), /*num_events=*/2);
    }
    add_line(45, "keep_main_unpooled", /*num_events=*/1);
    add_line(46, "keep_main_pool/46", /*num_events=*/1);
  }
  const XPlane subprocess_plane =
      BuildHostThreadsPlane({{42, "sub_worker-0/42"},
                             {43, "sub_worker-1/43"},
                             {44, "sub_worker-2/44"},
                             {45, "sub_also_unpooled"},
                             {46, "sub_other_pool/46"}},
                            /*events_per_line=*/1);

  XChunkTraceDataOptions opts;
  opts.trace_options.max_host_threads = 3;
  XChunkTraceDataBuilder builder(opts);
  ChunkXPlane(main_plane, /*plane_index=*/0, host_pid, "host0 /host:CPU",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  ChunkXPlane(subprocess_plane, /*plane_index=*/1, host_pid,
              "host0 /host:CPU [999]", XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  const TraceDataResponse canonical = CanonicalizeTraceDataResponse(resp);
  ASSERT_THAT(canonical.metadata().processes(), SizeIs(max_pools + 1));
  const Process& main_proc = canonical.metadata().processes(0);
  EXPECT_EQ(main_proc.id(), host_pid);
  EXPECT_EQ(main_proc.name(), "host0 /host:CPU");
  absl::flat_hash_map<uint64_t, std::string> thread_names;
  for (const Thread& thread : main_proc.threads()) {
    thread_names[thread.id()] = thread.name();
  }
  EXPECT_EQ(thread_names[42], "sub_worker-0/42");
  EXPECT_EQ(thread_names[43], "sub_worker-1/43");
  EXPECT_EQ(thread_names[44], "sub_worker-2/44");
  EXPECT_EQ(thread_names[45], "keep_main_unpooled");
  EXPECT_EQ(thread_names[46], "keep_main_pool/46");

  std::vector<std::pair<uint64_t, int>> host_series_counts;
  for (const TraceEventSeries& series : canonical.complete_events()) {
    if (series.metadata().process_id() == host_pid) {
      host_series_counts.emplace_back(series.metadata().thread_id(),
                                      series.deltas_size());
    }
  }
  EXPECT_THAT(host_series_counts, ElementsAre(std::make_pair(uint64_t{42}, 3),
                                              std::make_pair(uint64_t{43}, 3),
                                              std::make_pair(uint64_t{44}, 3)));
}

TEST(XChunkTraceDataBuilderTest,
     UpfrontNumEventsSumsMultipleLinesPerThreadForMaxHostThreadsFilter) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XChunk plane_chunk;
  XChunkPlane* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_plane_id(1);
  plane->set_plane_name(tsl::profiler::kHostThreadsPlaneName);
  plane->set_process_id(host_pid);
  plane->set_process_name("host0 /host:CPU");
  plane->AddEventMetadata(1, "work");
  for (int64_t line_id = 1; line_id <= 3; ++line_id) {
    XChunkLine* line = plane->add_lines();
    line->set_line_id(line_id);
    line->set_display_id(10);
    line->set_name("multi_line/10");
    line->set_display_name("multi_line/10");
    line->set_timestamp_ns(1);
    line->set_num_events(1);
  }
  {
    XChunkLine* line = plane->add_lines();
    line->set_line_id(4);
    line->set_display_id(20);
    line->set_name("single_line/20");
    line->set_display_name("single_line/20");
    line->set_timestamp_ns(1);
    line->set_num_events(2);
  }

  XChunkTraceDataOptions opts;
  opts.trace_options.max_host_threads = 1;
  XChunkTraceDataBuilder builder(opts);
  ASSERT_OK(builder.Consume(plane_chunk));
  auto emit_events = [&](int64_t line_id, int count, int64_t start_offset_ps) {
    XChunk ev_chunk;
    XChunkEvents* evs = ev_chunk.mutable_events();
    evs->set_plane_index(0);
    evs->set_line_id(line_id);
    evs->set_last_chunk(true);
    evs->set_num_events(count);
    for (int i = 0; i < count; ++i) {
      evs->add_offset_ps_deltas(i == 0 ? start_offset_ps : 50);
      evs->add_duration_ps(20);
      evs->add_event_metadata_index(0);
    }
    return builder.Consume(ev_chunk);
  };
  ASSERT_OK(emit_events(1, 1, 100));
  ASSERT_OK(emit_events(2, 1, 200));
  ASSERT_OK(emit_events(3, 1, 300));
  ASSERT_OK(emit_events(4, 2, 400));
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  EXPECT_EQ(resp.complete_events(0).metadata().thread_id(), 10u);
  EXPECT_THAT(resp.complete_events(0).deltas(), SizeIs(3));
}

TEST(XChunkTraceDataBuilderTest,
     MultipleSubprocessPlanesWithSameNameMergeIntoSingleStagingProcess) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  const XPlane plane_a =
      BuildHostThreadsPlane({{101, "worker_0/101"}}, /*events_per_line=*/1);
  const XPlane plane_b =
      BuildHostThreadsPlane({{102, "worker_1/102"}}, /*events_per_line=*/1);

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  ChunkXPlane(plane_a, /*plane_index=*/0, host_pid, "host0 /host:CPU [4242]",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  ChunkXPlane(plane_b, /*plane_index=*/1, host_pid, "host0 /host:CPU [4242]",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  const TraceDataResponse canonical = CanonicalizeTraceDataResponse(resp);
  ASSERT_THAT(canonical.metadata().processes(), SizeIs(1));
  EXPECT_EQ(canonical.metadata().processes(0).id(), 702u);
  EXPECT_EQ(canonical.metadata().processes(0).name(), "host0 /host:CPU [4242]");
  ASSERT_THAT(canonical.metadata().processes(0).threads(), SizeIs(2));
  EXPECT_EQ(canonical.metadata().processes(0).threads(0).id(), 101u);
  EXPECT_EQ(canonical.metadata().processes(0).threads(1).id(), 102u);
  ASSERT_THAT(canonical.complete_events(), SizeIs(2));
  EXPECT_EQ(canonical.complete_events(0).metadata().process_id(), 702u);
  EXPECT_EQ(canonical.complete_events(1).metadata().process_id(), 702u);
}

TEST(XChunkTraceDataBuilderTest,
     EmptyHostCpuDisplayNamePreservesSiblingResourceNameAndUpgradesProcess) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  {
    XPlane python_plane =
        BuildHostThreadsPlane({{101, "py_worker/101"}}, /*events_per_line=*/1);
    python_plane.set_name(tsl::profiler::kPythonTracerPlaneName);
    const XPlane main_plane =
        BuildHostThreadsPlane({{101, ""}}, /*events_per_line=*/1);

    XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
    ChunkXPlane(python_plane, /*plane_index=*/0, host_pid,
                "host0 /host:python-tracer", XChunkOptions{},
                [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
    ChunkXPlane(main_plane, /*plane_index=*/1, host_pid, "host0 /host:CPU",
                XChunkOptions{},
                [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });

    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
    ASSERT_THAT(resp.metadata().processes(), SizeIs(1));
    EXPECT_EQ(resp.metadata().processes(0).id(), 701u);
    EXPECT_EQ(resp.metadata().processes(0).name(), "host0 /host:CPU");
    ASSERT_THAT(resp.metadata().processes(0).threads(), SizeIs(1));
    EXPECT_EQ(resp.metadata().processes(0).threads(0).id(), 101u);
    EXPECT_EQ(resp.metadata().processes(0).threads(0).name(), "py_worker/101");
  }

  // Reverse arrival order: `/host:CPU`'s non-empty display name must not be
  // overwritten by a subsequent `/host:python-tracer` plane.
  {
    const XPlane main_plane =
        BuildHostThreadsPlane({{101, "cpu_worker/101"}}, /*events_per_line=*/1);
    XPlane python_plane =
        BuildHostThreadsPlane({{101, "py_worker/101"}}, /*events_per_line=*/1);
    python_plane.set_name(tsl::profiler::kPythonTracerPlaneName);

    XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
    ChunkXPlane(main_plane, /*plane_index=*/0, host_pid, "host0 /host:CPU",
                XChunkOptions{},
                [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
    ChunkXPlane(python_plane, /*plane_index=*/1, host_pid,
                "host0 /host:python-tracer", XChunkOptions{},
                [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });

    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
    ASSERT_THAT(resp.metadata().processes(), SizeIs(1));
    EXPECT_EQ(resp.metadata().processes(0).id(), 701u);
    EXPECT_EQ(resp.metadata().processes(0).name(), "host0 /host:CPU");
    ASSERT_THAT(resp.metadata().processes(0).threads(), SizeIs(1));
    EXPECT_EQ(resp.metadata().processes(0).threads(0).id(), 101u);
    EXPECT_EQ(resp.metadata().processes(0).threads(0).name(), "cpu_worker/101");
  }
}

TEST(XChunkTraceDataBuilderTest,
     FinishAndFinalFlushWithoutEndPruneEmptyMainHostProcess) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  const XPlane plane = BuildHostThreadsPlane({{101, "pool_a-0/101"},
                                              {102, "pool_a-1/102"},
                                              {201, "pool_b-0/201"},
                                              {202, "pool_b-1/202"}},
                                             /*events_per_line=*/1);

  XChunkTraceDataBuilder finish_builder(XChunkTraceDataOptions{});
  XChunkTraceDataBuilder frame_builder(XChunkTraceDataOptions{});
  auto consume_both = [&](const XChunk& chunk) {
    EXPECT_OK(finish_builder.Consume(chunk));
    EXPECT_OK(frame_builder.Consume(chunk));
  };
  // Dynamic host plane (`open_dynamic_planes == 1`) finalized WITHOUT
  // `XChunk::kEnd` must still close open planes and prune empty `main_pid`.
  StreamingPlaneChunker chunker(plane, /*plane_index=*/0, host_pid,
                                "host0 /host:CPU", /*host_id=*/0,
                                XChunkOptions{}, consume_both);
  for (const auto& line : plane.lines()) {
    chunker.ChunkLine(line, /*start_time_ns=*/0, consume_both);
  }
  EXPECT_FALSE(finish_builder.Flush().has_value());

  ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp, finish_builder.Finish());
  const TraceDataResponse canonical_finish =
      CanonicalizeTraceDataResponse(finish_resp);
  ASSERT_THAT(canonical_finish.metadata().processes(), SizeIs(2));
  EXPECT_EQ(canonical_finish.metadata().processes(0).id(), 702u);
  EXPECT_EQ(canonical_finish.metadata().processes(0).name(), "host0 pool_a");
  EXPECT_EQ(canonical_finish.metadata().processes(1).id(), 703u);
  EXPECT_EQ(canonical_finish.metadata().processes(1).name(), "host0 pool_b");

  ASSERT_OK_AND_ASSIGN(std::string eos,
                       frame_builder.FlushCompressedFrame(/*is_final=*/true));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse decoded, DecodeXchnStream(eos));
  EXPECT_THAT(CanonicalizeTraceDataResponse(decoded),
              EqualsProto(canonical_finish));
}

TEST(XChunkTraceDataBuilderTest,
     LineStartRebaseScopesToOriginLineAndPreservesFlushedTraceSpan) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});

  // 1. Flush a TPU plane whose event establishes min_timestamp_ps == 100.
  {
    XChunk tpu_plane;
    XChunkPlane* plane = tpu_plane.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(TracePid::DevicePid(0, 0).ToTraceEventDeviceId());
    plane->set_process_name("host0 /device:TPU:0");
    plane->AddEventMetadata(1, "tpu_op");
    XChunkLine* line = plane->add_lines();
    line->set_line_id(1);
    line->set_display_id(1);
    line->set_name("XLA Ops");
    line->set_display_name("XLA Ops");
    line->set_timestamp_ns(0);
    line->set_num_events(1);
    ASSERT_OK(builder.Consume(tpu_plane));

    XChunk tpu_ev;
    XChunkEvents* evs = tpu_ev.mutable_events();
    evs->set_plane_index(0);
    evs->set_line_id(1);
    evs->set_last_chunk(true);
    evs->set_num_events(1);
    evs->add_offset_ps_deltas(100);
    evs->add_duration_ps(20);
    evs->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(tpu_ev));
    ASSERT_TRUE(builder.Flush().has_value());
  }

  // 2. Two sibling dynamic host planes share `(host_pid, tid = 50)`:
  //    plane 1 already has `timestamp_ns == 5` (5000 ps), while plane 2 emits
  //    slice 0 with `timestamp_ns == 0` and rebases to `timestamp_ns == 5` on
  //    slice 1. Plane 1's buffered complete & async events must NOT be shifted.
  auto make_sibling_plane = [&](int64_t plane_id, absl::string_view plane_name,
                                absl::string_view op_name, int64_t ts_ns,
                                int64_t offset_ps, uint64_t flow_id) {
    XPlane plane;
    XPlaneBuilder b(&plane);
    b.SetId(plane_id);
    b.SetName(plane_name);
    tsl::profiler::XEventMetadata* op = b.GetOrCreateEventMetadata(op_name);
    tsl::profiler::XEventMetadata* async_op =
        b.GetOrCreateEventMetadata("shared_async");
    tsl::profiler::XStatMetadata* is_async = b.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
    tsl::profiler::XStatMetadata* flow = b.GetOrCreateStatMetadata(
        tsl::profiler::GetStatTypeStr(StatType::kFlow));
    XLineBuilder line = b.GetOrCreateLine(/*line_id=*/50);
    line.SetDisplayId(50);
    line.SetName("main/50");
    line.SetTimestampNs(ts_ns);
    XEventBuilder e0 = line.AddEvent(*op);
    e0.SetOffsetPs(offset_ps);
    e0.SetDurationPs(20);
    XEventBuilder e1 = line.AddEvent(*async_op);
    e1.SetOffsetPs(offset_ps + 10);
    e1.SetDurationPs(30);
    e1.AddStatValue(*is_async, int64_t{1});
    e1.AddStatValue(*flow, XFlow(flow_id, XFlow::kFlowOut).ToStatValue());
    return plane;
  };

  const XPlane py_plane =
      make_sibling_plane(/*plane_id=*/1, tsl::profiler::kPythonTracerPlaneName,
                         "py_op", /*ts_ns=*/5, /*offset_ps=*/100,
                         /*flow_id=*/11);
  const XPlane cpu_slice0 =
      make_sibling_plane(/*plane_id=*/2, tsl::profiler::kHostThreadsPlaneName,
                         "cpu_op", /*ts_ns=*/0, /*offset_ps=*/200,
                         /*flow_id=*/22);
  const XPlane cpu_slice1 =
      make_sibling_plane(/*plane_id=*/2, tsl::profiler::kHostThreadsPlaneName,
                         "cpu_op", /*ts_ns=*/5, /*offset_ps=*/300,
                         /*flow_id=*/23);

  auto consume = [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); };
  StreamingPlaneChunker py_chunker(
      py_plane, /*plane_index=*/1, host_pid,
      absl::StrCat("host0 ", tsl::profiler::kPythonTracerPlaneName),
      /*host_id=*/0, XChunkOptions{}, consume);
  StreamingPlaneChunker cpu_chunker(cpu_slice0, /*plane_index=*/2, host_pid,
                                    "host0 /host:CPU", /*host_id=*/0,
                                    XChunkOptions{}, consume);
  py_chunker.ChunkLine(py_plane.lines(0), /*start_time_ns=*/0, consume,
                       /*is_last_slice=*/true);
  cpu_chunker.ChunkLine(cpu_slice0.lines(0), /*start_time_ns=*/0, consume,
                        /*is_last_slice=*/false);
  // Rebases plane 2 from 0 to 5 ns (5000 ps): plane 2's slice-0 events move to
  // 5200/5210 ps while plane 1 stays at 5100/5110 ps (NOT double-shifted to
  // 10100 ps).
  cpu_chunker.ChunkLine(cpu_slice1.lines(0), /*start_time_ns=*/0, consume,
                        /*is_last_slice=*/true);

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(5100, 100, 100));
  ASSERT_THAT(resp.async_events(), SizeIs(1));
  EXPECT_THAT(resp.async_events(0).deltas(), ElementsAre(5110, 100, 100));
  // Flushed TPU bound (`100`) must survive `RecomputeTraceSpan()`.
  EXPECT_EQ(resp.full_timespan_start_ps(), 100u);
  EXPECT_EQ(resp.full_timespan_end_ps(), 5340u);
}

TEST(XChunkTraceDataBuilderTest,
     UnprefixedHostAndSubprocessNamesStripPlaneSuffixWhenSplittingPools) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  const XPlane main_plane = BuildHostThreadsPlane(
      {{100, "main/100"}, {101, "pool_a-1/101"}, {102, "pool_a-2/102"}},
      /*events_per_line=*/1);
  XPlane sub_plane = BuildHostThreadsPlane(
      {{200, "submain/200"}, {201, "subpool-1/201"}, {202, "subpool-2/202"}},
      /*events_per_line=*/1);
  sub_plane.set_id(2);
  sub_plane.set_name("/host:CPU [42]");

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  ChunkXPlane(main_plane, /*plane_index=*/0, host_pid, "Host Threads",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  ChunkXPlane(sub_plane, /*plane_index=*/1, host_pid, "/host:CPU [42]",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  const TraceDataResponse canonical = CanonicalizeTraceDataResponse(resp);
  ASSERT_THAT(canonical.metadata().processes(), SizeIs(4));
  EXPECT_EQ(canonical.metadata().processes(0).id(), 701u);
  EXPECT_EQ(canonical.metadata().processes(0).name(), "Host Threads");
  EXPECT_EQ(canonical.metadata().processes(1).id(), 702u);
  EXPECT_EQ(canonical.metadata().processes(1).name(), " pool_a");
  EXPECT_EQ(canonical.metadata().processes(2).id(), 703u);
  EXPECT_EQ(canonical.metadata().processes(2).name(), "/host:CPU [42]");
  EXPECT_EQ(canonical.metadata().processes(3).id(), 704u);
  EXPECT_EQ(canonical.metadata().processes(3).name(), " subpool");
}

TEST(XChunkTraceDataBuilderTest,
     RejectsHostThreadsPlaneAfterHostAlreadyRegrouped) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  const XPlane plane_a =
      BuildHostThreadsPlane({{101, "worker_0/101"}}, /*events_per_line=*/1);
  const XPlane plane_b =
      BuildHostThreadsPlane({{102, "worker_1/102"}}, /*events_per_line=*/1);

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  ChunkXPlane(plane_a, /*plane_index=*/0, host_pid, "host0 /host:CPU",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  XChunk header;
  header.mutable_stream_header()->set_hostname("host0");
  header.mutable_stream_header()->set_host_id(0);
  ASSERT_OK(builder.Consume(header));

  std::vector<XChunk> late_chunks;
  ChunkXPlane(plane_b, /*plane_index=*/0, host_pid, "host0 /host:CPU [42]",
              XChunkOptions{},
              [&](XChunk&& chunk) { late_chunks.push_back(std::move(chunk)); });
  ASSERT_FALSE(late_chunks.empty());
  EXPECT_THAT(builder.Consume(late_chunks[0]),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(XChunkTraceDataBuilderTest,
     HostCounterLineParticipatesInThreadPoolPartitionAndRelocates) {
  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XPlane plane = BuildHostThreadsPlane(
      {{100, "unpooled_main"}, {201, "worker-0/201"}, {202, "worker-1/202"}},
      /*events_per_line=*/1);
  {
    XPlaneBuilder host(&plane);
    XLineBuilder counters = host.GetOrCreateLine(/*line_id=*/900);
    counters.SetDisplayId(900);
    counters.SetName(tsl::profiler::kCounterEventsLineName);
    counters.SetTimestampNs(1);
    tsl::profiler::XEventMetadata* usage =
        host.GetOrCreateEventMetadata("cpu_usage");
    tsl::profiler::XStatMetadata* value_stat =
        host.GetOrCreateStatMetadata("value");
    XEventBuilder ev = counters.AddEvent(*usage);
    ev.SetOffsetPs(150);
    ev.AddStatValue(*value_stat, 0.75);
  }

  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  ChunkXPlane(plane, /*plane_index=*/0, host_pid, "host0 /host:CPU",
              XChunkOptions{},
              [&](XChunk&& chunk) { EXPECT_OK(builder.Consume(chunk)); });
  XChunk end;
  end.mutable_end();
  ASSERT_OK(builder.Consume(end));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  const TraceDataResponse canonical = CanonicalizeTraceDataResponse(resp);
  // `_counters_` + `unpooled_main` form the 2-line `""` pool (PID 702), while
  // `worker-0`/`worker-1` form the `worker` pool (PID 703).
  ASSERT_THAT(canonical.metadata().processes(), SizeIs(2));
  EXPECT_EQ(canonical.metadata().processes(0).id(), 702u);
  EXPECT_EQ(canonical.metadata().processes(0).name(), "host0 ");
  ASSERT_THAT(canonical.metadata().processes(0).threads(), SizeIs(1));
  EXPECT_EQ(canonical.metadata().processes(0).threads(0).id(), 100u);
  EXPECT_EQ(canonical.metadata().processes(1).id(), 703u);
  EXPECT_EQ(canonical.metadata().processes(1).name(), "host0 worker");
  EXPECT_THAT(canonical.metadata().processes(1).threads(), SizeIs(2));
  ASSERT_THAT(canonical.counter_events(), SizeIs(1));
  EXPECT_EQ(canonical.counter_events(0).metadata().process_id(), 702u);
  EXPECT_THAT(canonical.counter_events(0).deltas(), ElementsAre(1'150ULL));
}

TEST(XChunkTraceDataBuilderTest,
     DynamicDerivedTfNameScopeAndTfOpLinesResolveNamesAndDeduplicate) {
  XChunkTraceDataOptions options;
  options.resolution = 0;
  XChunkTraceDataBuilder builder(options);

  XChunk plane_chunk;
  XChunkPlane* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_plane_id(1);
  plane->set_plane_name("/device:TPU:0");
  plane->set_process_id(1);
  plane->set_process_name("/device:TPU:0");
  plane->AddEventMetadata(1, "train", "");
  plane->AddEventMetadata(2, "train/dense:MatMul", "MatMul");
  ASSERT_OK(builder.Consume(plane_chunk));

  // Pass 1: dynamic lines without upfront `line_info` and with
  // `kDurationPhaseBeginBit` previews.
  {
    XChunk scope_pass1;
    XChunkEvents* scope_events = scope_pass1.mutable_events();
    scope_events->set_plane_index(0);
    scope_events->set_line_id(tsl::profiler::kThreadIdTfNameScope);
    scope_events->set_chunk_index(0);
    scope_events->set_last_chunk(false);
    scope_events->set_num_events(1);
    scope_events->add_offset_ps_deltas(1000);
    scope_events->add_duration_ps(
        static_cast<int64_t>(4000ULL | kDurationPhaseBeginBit));
    scope_events->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(scope_pass1));

    XChunk op_pass1;
    XChunkEvents* op_events = op_pass1.mutable_events();
    op_events->set_plane_index(0);
    op_events->set_line_id(tsl::profiler::kThreadIdTfOp);
    op_events->set_chunk_index(0);
    op_events->set_last_chunk(false);
    op_events->set_num_events(1);
    op_events->add_offset_ps_deltas(1000);
    op_events->add_duration_ps(
        static_cast<int64_t>(4000ULL | kDurationPhaseBeginBit));
    op_events->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(op_pass1));
  }

  // Pass 2: `kDurationPhaseEndBit` closing events.
  {
    XChunk scope_pass2;
    XChunkEvents* scope_events = scope_pass2.mutable_events();
    scope_events->set_plane_index(0);
    scope_events->set_line_id(tsl::profiler::kThreadIdTfNameScope);
    scope_events->set_chunk_index(1);
    scope_events->set_last_chunk(true);
    scope_events->set_num_events(1);
    scope_events->add_offset_ps_deltas(1000);
    scope_events->add_duration_ps(
        static_cast<int64_t>(9000ULL | kDurationPhaseEndBit));
    scope_events->add_event_metadata_index(0);
    ASSERT_OK(builder.Consume(scope_pass2));

    XChunk op_pass2;
    XChunkEvents* op_events = op_pass2.mutable_events();
    op_events->set_plane_index(0);
    op_events->set_line_id(tsl::profiler::kThreadIdTfOp);
    op_events->set_chunk_index(1);
    op_events->set_last_chunk(true);
    op_events->set_num_events(1);
    op_events->add_offset_ps_deltas(1000);
    op_events->add_duration_ps(
        static_cast<int64_t>(9000ULL | kDurationPhaseEndBit));
    op_events->add_event_metadata_index(1);
    ASSERT_OK(builder.Consume(op_pass2));
  }

  ASSERT_OK_AND_ASSIGN(TraceDataResponse raw_response, builder.Finish());
  TraceDataResponse trace_response =
      CanonicalizeTraceDataResponse(raw_response);
  ASSERT_THAT(trace_response.metadata().processes(), SizeIs(1));
  const Process& process = trace_response.metadata().processes(0);
  ASSERT_THAT(process.threads(), SizeIs(2));
  EXPECT_EQ(process.threads(0).id(),
            static_cast<uint32_t>(tsl::profiler::kThreadIdTfNameScope));
  EXPECT_EQ(process.threads(0).name(),
            tsl::profiler::kTensorFlowNameScopeLineName);
  EXPECT_EQ(process.threads(1).id(),
            static_cast<uint32_t>(tsl::profiler::kThreadIdTfOp));
  EXPECT_EQ(process.threads(1).name(), tsl::profiler::kTensorFlowOpLineName);

  // Finish() collapses phase-split previews into single spans carrying
  // `kDurationPhaseEndBit`.
  ASSERT_THAT(trace_response.complete_events(), SizeIs(2));
  EXPECT_THAT(trace_response.complete_events(0).deltas(), ElementsAre(1000));
  EXPECT_THAT(trace_response.complete_events(0).durations(),
              ElementsAre(9000ULL | kDurationPhaseEndBit));
  EXPECT_EQ(trace_response.interned_strings(
                trace_response.complete_events(0).name_refs(0)),
            "train");
  EXPECT_THAT(trace_response.complete_events(1).deltas(), ElementsAre(1000));
  EXPECT_THAT(trace_response.complete_events(1).durations(),
              ElementsAre(9000ULL | kDurationPhaseEndBit));
  EXPECT_EQ(trace_response.interned_strings(
                trace_response.complete_events(1).name_refs(0)),
            "MatMul");
}

std::vector<XChunk> BuildZeroResolutionWindowTestChunks() {
  // Build a trace spanning [1000100, 1000500] ps with complete events without
  // flows (hitting EmitCompleteTrack's zero-resolution fast path), an async
  // event, and a counter event.
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  tsl::profiler::XStatMetadata* flow_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));
  tsl::profiler::XStatMetadata* is_async_stat = plane.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kIsAsync));
  tsl::profiler::XStatMetadata* value_stat =
      plane.GetOrCreateStatMetadata("value");

  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1000);  // 1000000 ps base
  tsl::profiler::XEventMetadata* op_meta =
      plane.GetOrCreateEventMetadata("plain_op");
  tsl::profiler::XEventMetadata* async_meta =
      plane.GetOrCreateEventMetadata("async_op");
  {
    XEventBuilder ev = ops.AddEvent(*op_meta);
    ev.SetOffsetPs(100);
    ev.SetDurationPs(100);
  }
  {
    XEventBuilder ev = ops.AddEvent(*op_meta);
    ev.SetOffsetPs(300);
    ev.SetDurationPs(100);
  }
  {
    XEventBuilder ev = ops.AddEvent(*async_meta);
    ev.SetOffsetPs(200);
    ev.SetDurationPs(300);
    ev.AddStatValue(*is_async_stat, int64_t{1});
    ev.AddStatValue(*flow_stat, XFlow(7, XFlow::kFlowOut).ToStatValue());
  }

  XLineBuilder counters = plane.GetOrCreateLine(/*line_id=*/2);
  counters.SetName(tsl::profiler::kCounterEventsLineName);
  counters.SetTimestampNs(1000);
  tsl::profiler::XEventMetadata* counter_meta =
      plane.GetOrCreateEventMetadata("hbm_usage");
  {
    XEventBuilder ev = counters.AddEvent(*counter_meta);
    ev.SetOffsetPs(150);
    ev.AddStatValue(*value_stat, 42.0);
  }

  return CollectXChunks(space, "myhost", kHostId, XChunkOptions{});
}

absl::StatusOr<TraceDataResponse> RunBuilderFinish(
    const std::vector<XChunk>& chunks, const XChunkTraceDataOptions& opts) {
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk : chunks) {
    if (absl::Status s = builder.Consume(chunk); !s.ok()) return s;
  }
  return builder.Finish();
}

TEST(XChunkTraceDataBuilderTest,
     StartTimePastTraceEndWithZeroResolutionEmitsNoEvents) {
  const std::vector<XChunk> chunks = BuildZeroResolutionWindowTestChunks();
  XChunkTraceDataOptions opts;
  opts.start_time_ps = 2000000;
  opts.end_time_ps = std::nullopt;
  opts.resolution = 0;

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, RunBuilderFinish(chunks, opts));
  EXPECT_THAT(resp.complete_events(), IsEmpty());
  EXPECT_THAT(resp.async_events(), IsEmpty());
  EXPECT_THAT(resp.counter_events(), IsEmpty());
  EXPECT_THAT(resp.metadata().processes(), SizeIs(1));
  EXPECT_EQ(resp.full_timespan_start_ps(), 1000100);
  EXPECT_EQ(resp.full_timespan_end_ps(), 1000500);
}

TEST(XChunkTraceDataBuilderTest,
     EndTimeBeforeTraceStartWithZeroResolutionEmitsNoEvents) {
  const std::vector<XChunk> chunks = BuildZeroResolutionWindowTestChunks();
  XChunkTraceDataOptions opts;
  opts.start_time_ps = 0;
  opts.end_time_ps = 500000;
  opts.resolution = 0;

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, RunBuilderFinish(chunks, opts));
  EXPECT_THAT(resp.complete_events(), IsEmpty());
  EXPECT_THAT(resp.async_events(), IsEmpty());
  EXPECT_THAT(resp.counter_events(), IsEmpty());
  EXPECT_THAT(resp.metadata().processes(), SizeIs(1));
}

TEST(
    XChunkTraceDataBuilderTest,
    InvertedExplicitWindowWithZeroResolutionEmitsNoEventsInFinishAndStreaming) {
  const std::vector<XChunk> chunks = BuildZeroResolutionWindowTestChunks();
  XChunkTraceDataOptions opts;
  opts.start_time_ps = 1000400;
  opts.end_time_ps = 1000200;
  opts.resolution = 0;

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, RunBuilderFinish(chunks, opts));
  EXPECT_THAT(resp.complete_events(), IsEmpty());
  EXPECT_THAT(resp.async_events(), IsEmpty());
  EXPECT_THAT(resp.counter_events(), IsEmpty());

  XChunkTraceDataBuilder streamed_builder(opts);
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(streamed_builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string frame,
                       streamed_builder.FlushCompressedFrame(true));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp,
                       DecodeXchnStream(frame));
  EXPECT_THAT(streamed_resp.complete_events(), IsEmpty());
  EXPECT_THAT(streamed_resp.async_events(), IsEmpty());
  EXPECT_THAT(streamed_resp.counter_events(), IsEmpty());
}

TEST(XChunkTraceDataBuilderTest, InvertedExplicitWindowEmitsNoEventsInFlush) {
  const std::vector<XChunk> chunks = BuildZeroResolutionWindowTestChunks();
  XChunkTraceDataOptions opts;
  opts.start_time_ps = 1000400;
  opts.end_time_ps = 1000200;
  opts.resolution = 0;

  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk : chunks) {
    ASSERT_OK(builder.Consume(chunk));
  }
  std::optional<TraceDataResponse> flushed = builder.Flush();
  ASSERT_TRUE(flushed.has_value());
  EXPECT_THAT(flushed->complete_events(), IsEmpty());
  EXPECT_THAT(flushed->async_events(), IsEmpty());
  EXPECT_THAT(flushed->counter_events(), IsEmpty());
  EXPECT_THAT(flushed->metadata().processes(), SizeIs(1));

  ASSERT_OK_AND_ASSIGN(TraceDataResponse finished, builder.Finish());
  EXPECT_THAT(finished.complete_events(), IsEmpty());
  EXPECT_THAT(finished.async_events(), IsEmpty());
  EXPECT_THAT(finished.counter_events(), IsEmpty());
}

TEST(XChunkTraceDataBuilderTest,
     ExactInstantVisibleSpanFiltersNonOverlappingCompleteEventsOnFastPath) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName("/device:TPU:0");
  XLineBuilder ops = plane.GetOrCreateLine(/*line_id=*/1);
  ops.SetDisplayId(1);
  ops.SetName("XLA Ops");
  ops.SetTimestampNs(1000);  // 1000000 ps base
  tsl::profiler::XEventMetadata* op_meta =
      plane.GetOrCreateEventMetadata("plain_op");
  // Event 1: [1000100, 1000200], Event 2: [1000400, 1000500].
  {
    XEventBuilder ev = ops.AddEvent(*op_meta);
    ev.SetOffsetPs(100);
    ev.SetDurationPs(100);
  }
  {
    XEventBuilder ev = ops.AddEvent(*op_meta);
    ev.SetOffsetPs(400);
    ev.SetDurationPs(100);
  }

  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});

  // Explicit exact-instant window at 1000150 overlaps only Event 1.
  {
    XChunkTraceDataOptions opts;
    opts.start_time_ps = 1000150;
    opts.end_time_ps = 1000150;
    opts.resolution = 0;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp,
                         RunBuilderFinish(chunks, opts));
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(1000100));
  }

  // Open-ended start_time_ps == trace.max_timestamp_ps() (1000500) overlaps
  // only Event 2, not Event 1.
  {
    XChunkTraceDataOptions opts;
    opts.start_time_ps = 1000500;
    opts.end_time_ps = std::nullopt;
    opts.resolution = 0;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp,
                         RunBuilderFinish(chunks, opts));
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(1000400));
  }
}

TEST(XChunkTraceDataBuilderTest,
     OpenEndedHighStartTimePreservesLaterEventsDuringStreamingAndFinish) {
  // Base timestamp 1e16 ns == 1e19 ps > UINT64_MAX / 2 (~9.22e18 ps),
  // exercising unclamped open-ended streaming queries (start_time_ps >=
  // UINT64_MAX / 2, end_time_ps == 0). Assumes all events in the trace exceed
  // UINT64_MAX / 2 so `has_max_timestamp_ps()` remains false; mixed normal
  // (`<= UINT64_MAX / 2`) and corrupt (`> UINT64_MAX / 2`) traces are
  // intentionally not required to match between unclamped streaming `Flush()`
  // and clamped `Finish()`.
  constexpr int64_t kHighTimestampNs = 10000000000000000LL;
  constexpr uint64_t kHighBasePs = 10000000000000000000ULL;
  auto feed_high_timestamp_chunks =
      [&](XChunkTraceDataBuilder& builder) -> absl::Status {
    {
      XChunk plane_chunk;
      XChunkPlane* plane = plane_chunk.mutable_plane();
      plane->set_plane_index(0);
      plane->set_process_id(500);
      plane->set_process_name("myhost /device:TPU:0");
      plane->add_event_names("high_ts_op");
      if (absl::Status s = builder.Consume(plane_chunk); !s.ok()) return s;
    }
    // Chunk 0 supplies 3 events at relative offsets 0, 500, 1500 ps.
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(1);
      ev->set_chunk_index(0);
      ev->set_last_chunk(false);
      ev->set_num_events(3);
      ev->add_offset_ps_deltas(0);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      ev->add_offset_ps_deltas(500);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      ev->add_offset_ps_deltas(1000);
      ev->add_duration_ps(50);
      ev->add_event_metadata_index(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(1);
      li.set_display_id(1);
      li.set_name("XLA Ops");
      li.set_display_name("XLA Ops");
      li.set_timestamp_ns(0);
      if (absl::Status s = builder.Consume(ev_chunk); !s.ok()) return s;
    }
    // Chunk 1 rebases all 3 events to kHighBasePs (> UINT64_MAX / 2) and ends
    // the line: [kHighBasePs, +50], [kHighBasePs + 500, +50],
    // [kHighBasePs + 1500, +50].
    {
      XChunk ev_chunk;
      XChunkEvents* ev = ev_chunk.mutable_events();
      ev->set_plane_index(0);
      ev->set_line_id(1);
      ev->set_chunk_index(1);
      ev->set_last_chunk(true);
      ev->set_num_events(0);
      XChunkLine& li = ev->line_info.emplace();
      li.set_line_id(1);
      li.set_display_id(1);
      li.set_name("XLA Ops");
      li.set_display_name("XLA Ops");
      li.set_timestamp_ns(kHighTimestampNs);
      if (absl::Status s = builder.Consume(ev_chunk); !s.ok()) return s;
    }
    return absl::OkStatus();
  };

  XChunkTraceDataOptions opts;
  opts.start_time_ps = kHighBasePs + 400;
  opts.end_time_ps = std::nullopt;  // Open-ended upper bound
  opts.resolution = 0;

  // 1. Flush() keeps both events starting after start_time_ps.
  {
    XChunkTraceDataBuilder builder(opts);
    ASSERT_OK(feed_high_timestamp_chunks(builder));
    std::optional<TraceDataResponse> flushed = builder.Flush();
    ASSERT_TRUE(flushed.has_value());
    ASSERT_THAT(flushed->complete_events(), SizeIs(1));
    EXPECT_THAT(flushed->complete_events(0).deltas(),
                ElementsAre(kHighBasePs + 500, 1000));
  }

  // 2. FlushCompressedFrame() keeps both events starting after start_time_ps.
  {
    XChunkTraceDataBuilder builder(opts);
    ASSERT_OK(feed_high_timestamp_chunks(builder));
    ASSERT_OK_AND_ASSIGN(std::string xchn, builder.FlushCompressedFrame(true));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, DecodeXchnStream(xchn));
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(),
                ElementsAre(kHighBasePs + 500, 1000));
  }

  // 3. Finish() also keeps both events even when trace max_timestamp_ps is
  // unset (events above UINT64_MAX / 2).
  {
    XChunkTraceDataBuilder builder(opts);
    ASSERT_OK(feed_high_timestamp_chunks(builder));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
    ASSERT_THAT(resp.complete_events(), SizeIs(1));
    EXPECT_THAT(resp.complete_events(0).deltas(),
                ElementsAre(kHighBasePs + 500, 1000));
  }
}

TEST(XChunkTraceDataBuilderTest,
     FullDmaFlowMidOutsideWindowMatchesBetweenStreamingAndFinish) {
  XSpace space;
  XPlaneBuilder tpu(space.add_planes());
  tpu.SetId(0);
  tpu.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, 0));
  tsl::profiler::XStatMetadata* flow_stat = tpu.GetOrCreateStatMetadata(
      tsl::profiler::GetStatTypeStr(StatType::kFlow));

  XLineBuilder dma = tpu.GetOrCreateLine(/*line_id=*/3);
  dma.SetDisplayId(3);
  dma.SetName("DMA");
  dma.SetTimestampNs(1000);  // 1000000 ps base
  tsl::profiler::XEventMetadata* dma_start =
      tpu.GetOrCreateEventMetadata("DMA_start");
  tsl::profiler::XEventMetadata* dma_mid =
      tpu.GetOrCreateEventMetadata("Write");
  tsl::profiler::XEventMetadata* dma_end =
      tpu.GetOrCreateEventMetadata("DMA_done");
  {
    XEventBuilder ev = dma.AddEvent(*dma_start);
    ev.SetOffsetPs(400);
    ev.SetDurationPs(20);
    ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowOut).ToStatValue());
  }
  {
    XEventBuilder ev = dma.AddEvent(*dma_mid);
    ev.SetOffsetPs(450);
    ev.SetDurationPs(20);
    ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowInOut).ToStatValue());
  }
  {
    XEventBuilder ev = dma.AddEvent(*dma_end);
    ev.SetOffsetPs(500);
    ev.SetDurationPs(20);
    ev.AddStatValue(*flow_stat, XFlow(99, XFlow::kFlowIn).ToStatValue());
  }

  const std::vector<XChunk> chunks =
      CollectXChunks(space, "myhost", kHostId, XChunkOptions{});

  auto run_streamed = [&](const XChunkTraceDataOptions& opts)
      -> absl::StatusOr<TraceDataResponse> {
    XChunkTraceDataBuilder builder(opts);
    for (const XChunk& chunk : chunks) {
      if (absl::Status s = builder.Consume(chunk); !s.ok()) return s;
    }
    ASSIGN_OR_RETURN(std::string xchn, builder.FlushCompressedFrame(true));
    return DecodeXchnStream(xchn);
  };

  // 1. Out-of-bounds open-ended start_time_ps > trace.max_timestamp_ps().
  {
    XChunkTraceDataOptions opts;
    opts.start_time_ps = 2000000;
    opts.end_time_ps = std::nullopt;
    opts.resolution = 0;
    opts.trace_options.full_dma = true;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp,
                         RunBuilderFinish(chunks, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp, run_streamed(opts));
    EXPECT_THAT(finish_resp.complete_events(), IsEmpty());
    EXPECT_THAT(streamed_resp.complete_events(), IsEmpty());
  }

  // 2. Out-of-bounds end_time_ps < trace.min_timestamp_ps().
  {
    XChunkTraceDataOptions opts;
    opts.start_time_ps = 0;
    opts.end_time_ps = 500000;
    opts.resolution = 0;
    opts.trace_options.full_dma = true;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp,
                         RunBuilderFinish(chunks, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp, run_streamed(opts));
    EXPECT_THAT(finish_resp.complete_events(), IsEmpty());
    EXPECT_THAT(streamed_resp.complete_events(), IsEmpty());
  }

  // 3. Partial window overlapping only FLOW_MID [1000450, 1000470].
  {
    XChunkTraceDataOptions opts;
    opts.start_time_ps = 1000440;
    opts.end_time_ps = 1000480;
    opts.resolution = 0;
    opts.trace_options.full_dma = true;
    ASSERT_OK_AND_ASSIGN(TraceDataResponse finish_resp,
                         RunBuilderFinish(chunks, opts));
    ASSERT_OK_AND_ASSIGN(TraceDataResponse streamed_resp, run_streamed(opts));
    ASSERT_THAT(finish_resp.complete_events(), SizeIs(1));
    ASSERT_THAT(streamed_resp.complete_events(), SizeIs(1));
    EXPECT_THAT(finish_resp.complete_events(0).deltas(), ElementsAre(1000450));
    EXPECT_THAT(streamed_resp.complete_events(0).deltas(),
                ElementsAre(1000450));
  }
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesUsesExpectedTimespanHintAndExactFinalBounds) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});

  XChunk header;
  auto* sh = header.mutable_stream_header();
  sh->set_hostname("host0");
  sh->set_host_id(0);
  sh->set_device_family(XChunkStreamHeader::TPU);
  sh->set_expected_start_ps(0);
  sh->set_expected_end_ps(10'000'000'000'000ULL);  // 10 s
  ASSERT_OK(builder.Consume(header));

  XChunk plane_chunk;
  auto* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_process_id(1);
  plane->set_process_name("host0 /device:TPU:0");
  plane->AddEventMetadata(/*metadata_id=*/1, "op");
  ASSERT_OK(builder.Consume(plane_chunk));

  // In-stream update header widens the hint without shifting
  // plane_index_offset.
  XChunk update_header;
  auto* uh = update_header.mutable_stream_header();
  uh->set_hostname("host0");
  uh->set_host_id(0);
  uh->set_device_family(XChunkStreamHeader::TPU);
  uh->set_expected_start_ps(0);
  uh->set_expected_end_ps(12'000'000'000'000ULL);  // 12 s
  uh->set_is_update(true);
  ASSERT_OK(builder.Consume(update_header));

  XChunk ev_chunk;
  auto* ev = ev_chunk.mutable_events();
  ev->set_plane_index(0);
  ev->set_line_id(1);
  ev->set_chunk_index(0);
  ev->set_last_chunk(false);
  ev->set_num_events(1);
  ev->add_offset_ps_deltas(30'000'000'000ULL);  // 30 ms
  ev->add_duration_ps(65'000'000'000ULL);       // 65 ms -> end 95 ms
  ev->add_event_metadata_index(0);
  ASSERT_OK(builder.Consume(ev_chunk));

  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> mid_frames,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  ASSERT_THAT(mid_frames, SizeIs(1));
  EXPECT_EQ(mid_frames[0].response().full_timespan_start_ps(), 0ULL);
  EXPECT_EQ(mid_frames[0].response().full_timespan_end_ps(),
            12'000'000'000'000ULL);

  // When all events were already flushed, kFinal emits a header-only frame
  // carrying exact observed bounds so the client drops the wider hint.
  XChunk end_chunk;
  end_chunk.mutable_end();
  ASSERT_OK(builder.Consume(end_chunk));
  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> final_frames,
      builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/0));
  ASSERT_THAT(final_frames, SizeIs(1));
  EXPECT_TRUE(final_frames[0].response().complete_events().empty());
  EXPECT_EQ(final_frames[0].response().full_timespan_start_ps(),
            30'000'000'000ULL);
  EXPECT_EQ(final_frames[0].response().full_timespan_end_ps(),
            95'000'000'000ULL);
}

TEST(XChunkTraceDataBuilderTest,
     FlushFramesExcludesHeldHostSpanWhenNoHintPresent) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});

  XChunk tpu_plane;
  tpu_plane.mutable_plane()->set_plane_index(0);
  tpu_plane.mutable_plane()->set_process_id(1);
  tpu_plane.mutable_plane()->set_process_name("host0 /device:TPU:0");
  tpu_plane.mutable_plane()->AddEventMetadata(/*metadata_id=*/1, "tpu_op");
  ASSERT_OK(builder.Consume(tpu_plane));

  const uint32_t host_pid =
      TracePid::HostThreadsPid(/*host_id=*/0).ToTraceEventDeviceId();
  XChunk host_plane;
  host_plane.mutable_plane()->set_plane_index(1);
  host_plane.mutable_plane()->set_process_id(host_pid);
  host_plane.mutable_plane()->set_process_name("host0 /host:CPU");
  host_plane.mutable_plane()->AddEventMetadata(/*metadata_id=*/1, "host_op");
  ASSERT_OK(builder.Consume(host_plane));

  XChunk tpu_ev;
  tpu_ev.mutable_events()->set_plane_index(0);
  tpu_ev.mutable_events()->set_line_id(1);
  tpu_ev.mutable_events()->set_num_events(1);
  tpu_ev.mutable_events()->add_offset_ps_deltas(30'000'000'000ULL);
  tpu_ev.mutable_events()->add_duration_ps(65'000'000'000ULL);
  tpu_ev.mutable_events()->add_event_metadata_index(0);
  ASSERT_OK(builder.Consume(tpu_ev));

  // Ingest held host event extending to 10 s while host plane stays open.
  XChunk host_ev;
  host_ev.mutable_events()->set_plane_index(1);
  host_ev.mutable_events()->set_line_id(101);
  host_ev.mutable_events()->set_num_events(1);
  host_ev.mutable_events()->add_offset_ps_deltas(0ULL);
  host_ev.mutable_events()->add_duration_ps(10'000'000'000'000ULL);
  host_ev.mutable_events()->add_event_metadata_index(0);
  ASSERT_OK(builder.Consume(host_ev));

  ASSERT_OK_AND_ASSIGN(std::vector<XChunkTraceDataFrame> mid_frames,
                       builder.FlushFrames(FlushMode::kIntermediate,
                                           /*max_events_per_frame=*/0));
  ASSERT_THAT(mid_frames, SizeIs(1));
  EXPECT_EQ(mid_frames[0].response().full_timespan_start_ps(),
            30'000'000'000ULL);
  EXPECT_EQ(mid_frames[0].response().full_timespan_end_ps(), 95'000'000'000ULL);

  ASSERT_OK_AND_ASSIGN(
      std::vector<XChunkTraceDataFrame> final_frames,
      builder.FlushFrames(FlushMode::kFinal, /*max_events_per_frame=*/0));
  ASSERT_THAT(final_frames, SizeIs(1));
  EXPECT_EQ(final_frames[0].response().full_timespan_start_ps(), 0ULL);
  EXPECT_EQ(final_frames[0].response().full_timespan_end_ps(),
            10'000'000'000'000ULL);
}

TEST(XChunkTraceDataBuilderTest,
     NormalizesNegative32BitDerivedThreadIdsWithoutSignExtension) {
  XSpace space;
  XPlaneBuilder plane(space.add_planes());
  plane.SetId(0);
  plane.SetName(absl::StrCat(tsl::profiler::kTpuPlanePrefix, 0));
  tsl::profiler::XEventMetadata* meta = plane.GetOrCreateEventMetadata("op");

  XLineBuilder name_scope =
      plane.GetOrCreateLine(tsl::profiler::kThreadIdTfNameScope);
  name_scope.SetDisplayId(tsl::profiler::kThreadIdTfNameScope);
  name_scope.SetName(tsl::profiler::kTensorFlowNameScopeLineName);
  name_scope.SetTimestampNs(1);
  name_scope.AddEvent(*meta).SetOffsetPs(100);

  XLineBuilder tf_op = plane.GetOrCreateLine(tsl::profiler::kThreadIdTfOp);
  tf_op.SetDisplayId(tsl::profiler::kThreadIdTfOp);
  tf_op.SetName(tsl::profiler::kTensorFlowOpLineName);
  tf_op.SetTimestampNs(1);
  tf_op.AddEvent(*meta).SetOffsetPs(200);

  constexpr int64_t kHighTid = (int64_t{3} << 32) | 9;
  XLineBuilder high_line = plane.GetOrCreateLine(kHighTid);
  high_line.SetDisplayId(kHighTid);
  high_line.SetName("worker/9");
  high_line.SetTimestampNs(1);
  high_line.AddEvent(*meta).SetOffsetPs(300);

  XChunkTraceDataOptions opts;
  opts.emit_64bit_thread_ids = true;
  XChunkTraceDataBuilder builder(opts);
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.metadata().processes(), SizeIs(1));
  std::vector<uint64_t> thread_ids;
  for (const auto& t : resp.metadata().processes(0).threads()) {
    thread_ids.push_back(t.id());
  }
  EXPECT_THAT(thread_ids, ::testing::UnorderedElementsAre(
                              static_cast<uint64_t>(static_cast<uint32_t>(
                                  tsl::profiler::kThreadIdTfNameScope)),
                              static_cast<uint64_t>(static_cast<uint32_t>(
                                  tsl::profiler::kThreadIdTfOp)),
                              static_cast<uint64_t>(kHighTid)));
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseByMaxEventsPreservesSparseMetadataAndRleGroupIds) {
  TraceDataResponse input;
  input.add_interned_strings("");
  input.add_interned_strings("op");
  input.add_interned_strings("XLA");

  TraceEventSeries* complete = input.add_complete_events();
  complete->mutable_metadata()->set_process_id(1);
  complete->mutable_metadata()->set_thread_id(7);
  for (int i = 0; i < 5; ++i) {
    complete->add_deltas(100);
    complete->add_durations(10);
    complete->add_name_refs(1);
  }
  // Sparse metadata at indices 1 (spans frame 0) and 4 (spans frame 1).
  complete->add_event_metadata_indices(1);
  complete->add_event_metadata()->set_flow_id(111);
  complete->add_event_metadata_indices(4);
  auto* m4 = complete->add_event_metadata();
  m4->set_flow_id(444);
  m4->set_flow_category(2);
  // RLE group_id runs: [10 x 2, -1 x 2, 20 x 1] split across take=3 and take=2.
  complete->add_group_id_run_values(10);
  complete->add_group_id_run_lengths(2);
  complete->add_group_id_run_values(-1);
  complete->add_group_id_run_lengths(2);
  complete->add_group_id_run_values(20);
  complete->add_group_id_run_lengths(1);

  std::vector<TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(
      std::move(input), /*max_events_per_frame=*/3,
      [&](TraceDataResponse&& frame) { frames.push_back(std::move(frame)); });

  ASSERT_THAT(frames, SizeIs(2));
  const TraceEventSeries& s0 = frames[0].complete_events(0);
  EXPECT_THAT(s0.event_metadata_indices(), ElementsAre(1));
  ASSERT_THAT(s0.event_metadata(), SizeIs(1));
  EXPECT_EQ(s0.event_metadata(0).flow_id(), 111u);
  EXPECT_THAT(s0.group_id_run_values(), ElementsAre(10, -1));
  EXPECT_THAT(s0.group_id_run_lengths(), ElementsAre(2, 1));

  const TraceEventSeries& s1 = frames[1].complete_events(0);
  EXPECT_THAT(s1.event_metadata_indices(), ElementsAre(1));
  ASSERT_THAT(s1.event_metadata(), SizeIs(1));
  EXPECT_EQ(s1.event_metadata(0).flow_id(), 444u);
  EXPECT_EQ(s1.event_metadata(0).flow_category(), 2u);
  EXPECT_THAT(s1.group_id_run_values(), ElementsAre(-1, 20));
  EXPECT_THAT(s1.group_id_run_lengths(), ElementsAre(1, 1));
}

TEST(XChunkTraceDataBuilderTest,
     FinishCompressedEmitsHeaderAndStringsBeforeEvents) {
  XSpace space = BuildTestXSpace();
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  for (const XChunk& chunk :
       CollectXChunks(space, "myhost", kHostId, XChunkOptions{})) {
    ASSERT_OK(builder.Consume(chunk));
  }
  ASSERT_OK_AND_ASSIGN(std::string compressed, builder.FinishCompressed());
  ASSERT_OK_AND_ASSIGN(std::string wire,
                       ZstdCompression::Decompress(compressed));
  TraceDataResponse resp;
  ASSERT_TRUE(resp.ParseFromString(wire));
  EXPECT_THAT(resp.complete_events(), SizeIs(1));

  // First wire field tag in header-first serialization must be metadata (4)
  // or interned_strings (2) before complete_events (1).
  ASSERT_FALSE(wire.empty());
  const uint8_t first_tag = static_cast<uint8_t>(wire[0]) >> 3;
  EXPECT_NE(first_tag, 1);
}

TEST(XChunkTraceDataBuilderTest,
     DynamicCounterLineLateTimestampNsRebasesBufferedCounters) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(200);
    plane->set_process_name("GPU:0");
    plane->AddEventMetadata(1, "hbm_bytes");
    plane->AddStatMetadata(1, "value");
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  {
    XChunk ev0;
    XChunkEvents* ev = ev0.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(9);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(100);
    ev->add_duration_ps(0);
    ev->add_event_metadata_index(0);
    ev->mutable_counter_uint64()->Add(0, 42);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(9);
    li.set_name(tsl::profiler::kCounterEventsLineName);
    li.set_timestamp_ns(0);
    ASSERT_OK(builder.Consume(ev0));
  }
  {
    XChunk ev1;
    XChunkEvents* ev = ev1.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(9);
    ev->set_chunk_index(1);
    ev->set_last_chunk(true);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(200);
    ev->add_duration_ps(0);
    ev->add_event_metadata_index(0);
    ev->mutable_counter_uint64()->Add(0, 84);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(9);
    li.set_name(tsl::profiler::kCounterEventsLineName);
    li.set_timestamp_ns(5);  // 5000 ps base
    ASSERT_OK(builder.Consume(ev1));
  }
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.counter_events(), SizeIs(1));
  EXPECT_THAT(resp.counter_events(0).deltas(), ElementsAre(5100, 100));
}

TEST(XChunkTraceDataBuilderTest,
     DynamicLineRebaseHandlesNegativeChunk0OffsetAndZeroClampBeforePositive) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  {
    XChunk plane_chunk;
    XChunkPlane* plane = plane_chunk.mutable_plane();
    plane->set_plane_index(0);
    plane->set_process_id(200);
    plane->set_process_name("GPU:0");
    plane->AddEventMetadata(1, "ev");
    ASSERT_OK(builder.Consume(plane_chunk));
  }
  // chunk 0: ts_ns=0, offset=-50; chunk 1: ts_ns=-50 (clamped to 0, keeps
  // rebase pending); chunk 2: ts_ns=5 -> 5000 - 50 = 4950 ps.
  {
    XChunk ev0;
    XChunkEvents* ev = ev0.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(0);
    ev->set_last_chunk(false);
    ev->set_num_events(1);
    ev->add_offset_ps_deltas(-50);
    ev->add_duration_ps(0);
    ev->add_event_metadata_index(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("L");
    li.set_timestamp_ns(0);
    ASSERT_OK(builder.Consume(ev0));
  }
  {
    XChunk ev1;
    XChunkEvents* ev = ev1.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(1);
    ev->set_last_chunk(false);
    ev->set_num_events(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("L");
    li.set_timestamp_ns(-50);
    ASSERT_OK(builder.Consume(ev1));
  }
  {
    XChunk ev2;
    XChunkEvents* ev = ev2.mutable_events();
    ev->set_plane_index(0);
    ev->set_line_id(1);
    ev->set_chunk_index(2);
    ev->set_last_chunk(true);
    ev->set_num_events(0);
    XChunkLine& li = ev->line_info.emplace();
    li.set_line_id(1);
    li.set_display_id(1);
    li.set_name("L");
    li.set_timestamp_ns(5);
    ASSERT_OK(builder.Consume(ev2));
  }
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  EXPECT_THAT(resp.complete_events(0).deltas(), ElementsAre(4950));
}

TEST(XChunkTraceDataBuilderTest, ExplicitZeroEndTimeCreatesClosedZeroWindow) {
  const std::vector<XChunk> chunks = BuildZeroResolutionWindowTestChunks();
  XChunkTraceDataOptions opts;
  opts.start_time_ps = 0;
  opts.end_time_ps = 0;
  opts.resolution = 0;

  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, RunBuilderFinish(chunks, opts));
  EXPECT_THAT(resp.complete_events(), IsEmpty());
  EXPECT_THAT(resp.async_events(), IsEmpty());
  EXPECT_THAT(resp.counter_events(), IsEmpty());
}

TEST(XChunkTraceDataBuilderTest,
     RemapTraceDataResponseStringsRemapsHloRefsAndClearsTable) {
  xprof::TraceDataResponse resp;
  resp.add_interned_strings("");
  resp.add_interned_strings("op_a");
  resp.add_interned_strings("mod_b");
  resp.add_interned_strings("cat_c");
  xprof::TraceEventSeries* series = resp.add_complete_events();
  series->add_deltas(100);
  xprof::TraceEventMetadata* meta = series->add_event_metadata();
  meta->set_flow_category(3);
  meta->set_hlo_op_ref(1);
  meta->set_hlo_module_ref(2);

  tensorflow::profiler::DeltaSeriesStringTable shared;
  shared.InternString("existing");
  RemapTraceDataResponseStrings(&resp, &shared);

  EXPECT_TRUE(resp.interned_strings().empty());
  const xprof::TraceEventMetadata& out_meta =
      resp.complete_events(0).event_metadata(0);
  EXPECT_EQ(shared.InternedString(out_meta.flow_category()), "cat_c");
  EXPECT_EQ(shared.InternedString(out_meta.hlo_op_ref()), "op_a");
  EXPECT_EQ(shared.InternedString(out_meta.hlo_module_ref()), "mod_b");
}

TEST(XChunkTraceDataBuilderTest,
     SplitTraceDataResponseClampsNegativeRleAndSkipsInvalidSparseIndices) {
  xprof::TraceDataResponse resp;
  xprof::TraceEventSeries* s = resp.add_complete_events();
  for (int i = 0; i < 4; ++i) {
    s->add_deltas(10);
  }
  s->add_event_metadata_indices(-1);
  s->add_event_metadata()->set_serial(999);
  s->add_event_metadata_indices(1);
  s->add_event_metadata()->set_serial(101);
  s->add_event_metadata_indices(2);
  s->add_event_metadata()->set_serial(202);
  s->add_event_metadata_indices(1);  // out of order (< offset=2 in frame 1)
  s->add_event_metadata()->set_serial(888);
  s->add_event_metadata_indices(3);
  s->add_event_metadata()->set_serial(303);

  s->add_group_id_run_values(99);
  s->add_group_id_run_lengths(-5);
  s->add_group_id_run_values(7);
  s->add_group_id_run_lengths(4);

  std::vector<xprof::TraceDataResponse> frames;
  SplitTraceDataResponseByMaxEvents(std::move(resp), /*max_events_per_frame=*/2,
                                    [&](xprof::TraceDataResponse&& frame) {
                                      frames.push_back(std::move(frame));
                                    });
  ASSERT_EQ(frames.size(), 2);
  EXPECT_THAT(frames[0].complete_events(0).event_metadata_indices(),
              ElementsAre(1));
  ASSERT_EQ(frames[0].complete_events(0).event_metadata_size(), 1);
  EXPECT_EQ(frames[0].complete_events(0).event_metadata(0).serial(), 101);
  EXPECT_THAT(frames[0].complete_events(0).group_id_run_values(),
              ElementsAre(7));
  EXPECT_THAT(frames[0].complete_events(0).group_id_run_lengths(),
              ElementsAre(2));

  EXPECT_THAT(frames[1].complete_events(0).event_metadata_indices(),
              ElementsAre(0, 1));
  ASSERT_EQ(frames[1].complete_events(0).event_metadata_size(), 2);
  EXPECT_EQ(frames[1].complete_events(0).event_metadata(0).serial(), 202);
  EXPECT_EQ(frames[1].complete_events(0).event_metadata(1).serial(), 303);
  EXPECT_THAT(frames[1].complete_events(0).group_id_run_values(),
              ElementsAre(7));
  EXPECT_THAT(frames[1].complete_events(0).group_id_run_lengths(),
              ElementsAre(2));
}

TEST(XChunkTraceDataBuilderTest,
     DuplicateLineIdInPlaneDoesNotLeakPendingLineCounters) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  XChunk header;
  header.mutable_stream_header()->set_device_family(XChunkStreamHeader::TPU);
  ASSERT_OK(builder.Consume(header));

  XChunk plane;
  XChunkPlane* p = plane.mutable_plane();
  p->set_plane_index(0);
  p->set_process_name("/device:TPU:0");
  p->set_process_id(200);
  p->add_event_names("ev");
  XChunkLine* l1 = p->add_lines();
  l1->set_line_id(10);
  l1->set_display_id(10);
  l1->set_name("Steps");
  l1->set_num_events(1);
  XChunkLine* l2 = p->add_lines();
  l2->set_line_id(10);
  l2->set_display_id(10);
  l2->set_name("StepsDup");
  l2->set_num_events(1);
  ASSERT_OK(builder.Consume(plane));

  XChunk ev;
  XChunkEvents* e = ev.mutable_events();
  e->set_plane_index(0);
  e->set_line_id(10);
  e->set_chunk_index(0);
  e->set_last_chunk(true);
  e->set_num_events(1);
  e->add_offset_ps_deltas(100);
  e->add_duration_ps(50);
  e->add_event_metadata_index(0);
  ASSERT_OK(builder.Consume(ev));

  // Intermediate Flush() must emit the track because the duplicate line_id did
  // not leak a second pending_lines count.
  std::optional<TraceDataResponse> flushed = builder.Flush();
  ASSERT_TRUE(flushed.has_value());
  EXPECT_THAT(flushed->complete_events(), SizeIs(1));
}

TEST(XChunkTraceDataBuilderTest, RejectsReservedStagingProcessId) {
  XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
  XChunk header;
  header.mutable_stream_header()->set_device_family(XChunkStreamHeader::TPU);
  ASSERT_OK(builder.Consume(header));

  XChunk plane;
  XChunkPlane* p = plane.mutable_plane();
  p->set_plane_index(0);
  p->set_process_name("/device:GPU:0");
  p->set_process_id(0x80000000u);
  EXPECT_THAT(builder.Consume(plane),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(XChunkTraceDataBuilderTest,
     RejectsProcessIdsWhoseHostPidBlockReachesStagingRange) {
  // Host 2147483 owns PIDs [2147483000, 2147483999]; its derived host threads
  // and thread-pool PIDs (e.g. 2147483701) are >= 0x80000000u.
  auto consume_plane = [](uint32_t process_id) {
    XChunkTraceDataBuilder builder(XChunkTraceDataOptions{});
    XChunk plane;
    XChunkPlane* p = plane.mutable_plane();
    p->set_plane_index(0);
    p->set_process_name("/device:GPU:0");
    p->set_process_id(process_id);
    return builder.Consume(plane);
  };
  EXPECT_THAT(consume_plane(2147483000u),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(consume_plane(2147483647u),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_OK(consume_plane(2147482999u));
}

TEST(XChunkTraceDataBuilderTest,
     WindowedQueryPreservesUint64MaxSaturatedEventWithNonZeroDuration) {
  XChunk plane_chunk;
  XChunkPlane* plane = plane_chunk.mutable_plane();
  plane->set_plane_index(0);
  plane->set_process_id(200);
  plane->set_process_name("/device:GPU:0");
  plane->add_event_names("ev");

  XChunk ev0;
  XChunkEvents* ev = ev0.mutable_events();
  ev->set_plane_index(0);
  ev->set_line_id(1);
  ev->set_chunk_index(0);
  ev->set_last_chunk(true);
  ev->set_num_events(1);
  ev->add_offset_ps_deltas(0);
  ev->add_duration_ps(50);
  ev->add_event_metadata_index(0);
  XChunkLine& li = ev->line_info.emplace();
  li.set_line_id(1);
  li.set_display_id(1);
  li.set_name("L");
  li.set_timestamp_ns(std::numeric_limits<int64_t>::max());

  XChunkTraceDataOptions win_opts;
  win_opts.start_time_ps = 100;
  win_opts.end_time_ps = std::numeric_limits<uint64_t>::max();
  win_opts.resolution = 10;
  XChunkTraceDataBuilder builder(win_opts);
  ASSERT_OK(builder.Consume(plane_chunk));
  ASSERT_OK(builder.Consume(ev0));
  ASSERT_OK_AND_ASSIGN(TraceDataResponse resp, builder.Finish());
  ASSERT_THAT(resp.complete_events(), SizeIs(1));
  EXPECT_THAT(resp.complete_events(0).deltas(),
              ElementsAre(std::numeric_limits<uint64_t>::max()));
}

}  // namespace
}  // namespace xchunk
}  // namespace xprof
