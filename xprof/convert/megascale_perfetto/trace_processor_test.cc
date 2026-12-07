#include "xprof/convert/megascale_perfetto/trace_processor.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xprof/convert/megascale_perfetto/xprof_trace.h"

namespace xprof::megascale {
namespace {

TEST(TraceProcessorTest, SortsEvents) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA Ops";

  // Unsorted events
  track.events.push_back(
      {"op 1", /*ts=*/100,
       /*duration=*/50});  // Below 1ns is ok (only 1 event, won't group)
  track.events.push_back({"op 2", /*ts=*/200, /*duration=*/1500});
  // If timestamps are the same, longer duration should come first.
  track.events.push_back({"op 3", /*ts=*/200, /*duration=*/2000});
  track.events.push_back({"op 4", /*ts=*/50, /*duration=*/1200});

  TraceProcessor processor(&trace);
  processor.Process();

  ASSERT_EQ(track.events.size(), 4);
  EXPECT_EQ(track.events[0].name, "op 4");
  EXPECT_EQ(track.events[1].name, "op 1");
  EXPECT_EQ(track.events[2].name, "op 3");
  EXPECT_EQ(track.events[3].name, "op 2");
}

TEST(TraceProcessorTest, AssignsRunIds) {
  XprofTrace trace;
  auto& tpu_tracks = trace.tpu_fragments[0];
  tpu_tracks.reserve(2);  // Prevent reallocation from invalidating references

  Track& modules = tpu_tracks.emplace_back();
  modules.name = "XLA Modules";

  // Add two runs. The first one already has a run_id. The second one
  // doesn't, so it should be assigned the next available run_id.
  Event m1{"module 1", /*ts=*/100, /*duration=*/1000};
  m1.args.push_back({trace.string_table.Intern("run_id"), uint64_t{123}});
  modules.events.push_back(std::move(m1));
  modules.events.push_back({"module 2", /*ts=*/2000, /*duration=*/1000});

  Track& ops = tpu_tracks.emplace_back();
  ops.name = "XLA Ops";
  ops.events.push_back({"op 1.1", /*ts=*/150, /*duration=*/10});
  ops.events.push_back({"op 2.1", /*ts=*/2100, /*duration=*/10});

  Track& ms0 = trace.megascale_fragments[0].emplace_back();
  ms0.name = "rendezvous";
  ms0.events.push_back({"DeviceToHost END", /*ts=*/160, /*duration=*/10});

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_EQ(modules.events[0].run_id, 123);
  EXPECT_EQ(modules.events[1].run_id, 1);
  EXPECT_EQ(ops.events[0].run_id, 123);
  EXPECT_EQ(ops.events[1].run_id, 1);
  EXPECT_EQ(ms0.events[0].run_id, 123);
}

TEST(TraceProcessorTest, MarksLastDmaEvents) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  // Execution event
  track.events.push_back(
      {"device_0_gid_rendezvous_0", /*ts=*/100, /*duration=*/1000});
  track.events.at(0).run_id = 1;

  // DMA events within execution
  track.events.push_back({"DeviceToHost END", /*ts=*/200, /*duration=*/10});
  track.events.back().run_id = 1;
  track.events.push_back({"DeviceToHost END", /*ts=*/300, /*duration=*/10});
  track.events.back().run_id = 1;
  track.events.push_back({"HostToDevice END", /*ts=*/400, /*duration=*/10});
  track.events.back().run_id = 1;

  TraceProcessor processor(&trace);
  processor.Process();

  auto find_is_last = [&](const Event& event) {
    for (const auto& arg : event.args) {
      if (trace.string_table.Get(arg.key) == "is_last_instance") {
        return std::get<int64_t>(arg.value) == 1;
      }
    }
    return false;
  };

  EXPECT_FALSE(find_is_last(track.events[1]));
  EXPECT_TRUE(find_is_last(track.events[2]));  // Last D2H
  EXPECT_TRUE(find_is_last(track.events[3]));  // Last H2D
}

TEST(TraceProcessorTest, AddsNetworkCounters) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  Event event;
  event.name = "NetworkReceive END";
  event.timestamp_ps = 2000000;  // 2us
  event.duration_ps = 1000000;   // 1us
  event.run_id = 1;
  event.args.push_back(
      {trace.string_table.Intern("network_transport_latency_us"), uint64_t{1}});
  event.args.push_back(
      {trace.string_table.Intern("buffer_sizes"),
       trace.string_table.Intern("s100001->200001d|$c0=1000")});
  track.events.push_back(std::move(event));

  TraceProcessor processor(&trace);
  processor.Process();

  // Check outstanding bytes counter.
  EXPECT_FALSE(trace.rx_counter.values.empty());
  EXPECT_EQ(trace.rx_counter.name, "Outstanding Bytes RX");
  // Start: +1000 bytes at 2us
  // End: -1000 bytes at 3us
  ASSERT_EQ(trace.rx_counter.timestamps_ps.size(), 2);
  EXPECT_EQ(trace.rx_counter.timestamps_ps[0], 2000000);
  EXPECT_EQ(trace.rx_counter.values[0], 1000);
  EXPECT_EQ(trace.rx_counter.timestamps_ps[1], 3000000);
  EXPECT_EQ(trace.rx_counter.values[1], 0);

  // Check network bandwidth counter.
  EXPECT_FALSE(trace.rx_bw_counter.values.empty());
  EXPECT_EQ(trace.rx_bw_counter.name, "Bandwidth RX (Gbps)");
  // Start: +8 Gbps at 2us
  // End: -8 Gbps at 3us
  ASSERT_EQ(trace.rx_bw_counter.timestamps_ps.size(), 2);
  EXPECT_EQ(trace.rx_bw_counter.timestamps_ps[0], 2000000);
  EXPECT_EQ(trace.rx_bw_counter.values[0], 8);
  EXPECT_EQ(trace.rx_bw_counter.timestamps_ps[1], 3000000);
  EXPECT_EQ(trace.rx_bw_counter.values[1], 0);
}

TEST(TraceProcessorTest,
     ClampsEarlyNetworkCounterTimestampsAndSkipsNegativeDuration) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  auto add_event = [&](const char* name, int64_t ts_ps, const char* dur_key,
                       ArgValue dur_val, const char* buf) {
    Event ev;
    ev.name = name;
    ev.timestamp_ps = ts_ps;
    ev.duration_ps = 100000000;
    ev.run_id = 1;
    ev.args.push_back({trace.string_table.Intern(dur_key), dur_val});
    ev.args.push_back({trace.string_table.Intern("buffer_sizes"),
                       trace.string_table.Intern(buf)});
    track.events.push_back(std::move(ev));
  };
  // Early RX/TX transfers ending at 0.6ms with 2.0ms duration (start = -1.4ms).
  add_event("NetworkReceive END", 500000000, "network_transport_latency_us",
            uint64_t{2000}, "s100001->200001d|$c0=16777216");
  add_event("NetworkSend END", 500000000, "action_duration_ns",
            int64_t{2000000}, "s100001->200001d|$c0=1000000");
  // Malformed negative action_duration_ns must be ignored.
  add_event("NetworkSend END", 700000000, "action_duration_ns", int64_t{-500},
            "s100001->200001d|$c0=500000");

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_EQ(trace.rx_counter.timestamps_ps,
            (std::vector<int64_t>{0, 600000000}));
  EXPECT_EQ(trace.rx_counter.values, (std::vector<int64_t>{16777216, 0}));
  EXPECT_EQ(trace.rx_bw_counter.timestamps_ps,
            (std::vector<int64_t>{0, 600000000}));
  ASSERT_EQ(trace.rx_bw_counter.values.size(), 2);
  EXPECT_GT(trace.rx_bw_counter.values[0], 0.0);
  EXPECT_NEAR(trace.rx_bw_counter.values[1], 0.0, 1e-9);

  EXPECT_EQ(trace.tx_counter.timestamps_ps,
            (std::vector<int64_t>{0, 600000000}));
  EXPECT_EQ(trace.tx_counter.values, (std::vector<int64_t>{1000000, 0}));
  EXPECT_EQ(trace.tx_bw_counter.timestamps_ps,
            (std::vector<int64_t>{0, 600000000}));
  ASSERT_EQ(trace.tx_bw_counter.values.size(), 2);
  EXPECT_DOUBLE_EQ(trace.tx_bw_counter.values[0], 4.0);
  EXPECT_NEAR(trace.tx_bw_counter.values[1], 0.0, 1e-9);
}

TEST(TraceProcessorTest, SaturatesStartTimeBoundaryAndZeroEndTime) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  auto add_send = [&](int64_t ts_ps, int64_t dur_ps, int64_t action_dur_ns,
                      const char* buf) {
    Event ev;
    ev.name = "NetworkSend END";
    ev.timestamp_ps = ts_ps;
    ev.duration_ps = dur_ps;
    ev.run_id = 1;
    ev.args.push_back(
        {trace.string_table.Intern("action_duration_ns"), action_dur_ns});
    ev.args.push_back({trace.string_table.Intern("buffer_sizes"),
                       trace.string_table.Intern(buf)});
    track.events.push_back(std::move(ev));
  };
  // Event whose end timestamp clamps to 0 exercises the end_time_ps <= 0 path.
  add_send(/*ts_ps=*/-500000000, /*dur_ps=*/100000000, /*action_dur_ns=*/1000,
           "s100001->200001d|$c0=256");
  // Exact max_duration boundary with non-zero remainder:
  // end_time_ps = 1000500, duration = 1000 == 1000500 / 1000 => start = 500.
  add_send(/*ts_ps=*/1000500, /*dur_ps=*/0, /*action_dur_ns=*/1000,
           "s100001->200001d|$c0=512");
  // One unit past max_duration (1001 > 1000500 / 1000) must saturate at 0
  // rather than underflowing to -500.
  add_send(/*ts_ps=*/1000500, /*dur_ps=*/0, /*action_dur_ns=*/1001,
           "s100001->200001d|$c0=128");

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_EQ(trace.tx_counter.timestamps_ps,
            (std::vector<int64_t>{0, 500, 1000500}));
  EXPECT_EQ(trace.tx_counter.values, (std::vector<int64_t>{128, 640, 0}));
}

TEST(TraceProcessorTest, ClampsInflightCollectiveCountersAndHandlesOverflow) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  auto add_collective = [&](const char* name, int64_t ts_ps, int64_t dur_ps,
                            int64_t input_size) {
    Event ev;
    ev.name = name;
    ev.timestamp_ps = ts_ps;
    ev.duration_ps = dur_ps;
    ev.run_id = 1;
    ev.args.push_back(
        {trace.string_table.Intern("input_size"), int64_t{input_size}});
    track.events.push_back(std::move(ev));
  };
  // Negative start, positive end: clamps start to 0, keeps end at 2000000.
  add_collective("device_0_gid_rendezvous_0", -1000000, 3000000, 2048);
  // Event ending before 0: both start and end collapse to 0 cleanly.
  add_collective("device_0_gid_rendezvous_1", -5000000, 1000000, 4096);
  // Overflowing end timestamp saturates at INT64_MAX without signed overflow.
  constexpr int64_t kNearMax = std::numeric_limits<int64_t>::max() - 1000;
  add_collective("device_0_gid_rendezvous_2", kNearMax, 5000, 512);

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_EQ(trace.inflight_collective_count.timestamps_ps,
            (std::vector<int64_t>{0, 2000000, kNearMax,
                                  std::numeric_limits<int64_t>::max()}));
  EXPECT_EQ(trace.inflight_collective_count.values,
            (std::vector<int64_t>{1, 0, 1, 0}));
  EXPECT_EQ(trace.inflight_collective_bytes.timestamps_ps,
            (std::vector<int64_t>{0, 2000000, kNearMax,
                                  std::numeric_limits<int64_t>::max()}));
  EXPECT_EQ(trace.inflight_collective_bytes.values,
            (std::vector<int64_t>{2048, 0, 512, 0}));
}

TEST(TraceProcessorTest, AddMegascaleCounters) {
  XprofTrace trace;
  Track& track = trace.megascale_fragments[0].emplace_back();
  track.name = "rendezvous";

  Event event;
  event.name = "device_0_gid_rendezvous_0";
  event.timestamp_ps = 2000000;  // 2us
  event.duration_ps = 1000000;   // 1us
  event.run_id = 1;
  event.args.push_back(
      {trace.string_table.Intern("input_size"), int64_t{1000}});
  track.events.push_back(std::move(event));

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_FALSE(trace.inflight_collective_count.values.empty());
  EXPECT_EQ(trace.inflight_collective_count.name, "Inflight Collectives");
  ASSERT_EQ(trace.inflight_collective_count.timestamps_ps.size(), 2);
  EXPECT_EQ(trace.inflight_collective_count.timestamps_ps[0], 2000000);
  EXPECT_EQ(trace.inflight_collective_count.values[0], 1);
  EXPECT_EQ(trace.inflight_collective_count.timestamps_ps[1], 3000000);
  EXPECT_EQ(trace.inflight_collective_count.values[1], 0);

  EXPECT_FALSE(trace.inflight_collective_bytes.values.empty());
  EXPECT_EQ(trace.inflight_collective_bytes.name,
            "Inflight Collective Payload");
  ASSERT_EQ(trace.inflight_collective_bytes.timestamps_ps.size(), 2);
  EXPECT_EQ(trace.inflight_collective_bytes.timestamps_ps[0], 2000000);
  EXPECT_EQ(trace.inflight_collective_bytes.values[0], 1000);
  EXPECT_EQ(trace.inflight_collective_bytes.timestamps_ps[1], 3000000);
  EXPECT_EQ(trace.inflight_collective_bytes.values[1], 0);
}

TEST(TraceProcessorTest, ModifiesTrackNames) {
  XprofTrace trace;
  trace.tpu_fragments[0].emplace_back(Track{"Steps", {}});
  trace.megascale_fragments[0].emplace_back(
      Track{"device_0_gid_rendezvous_0", {}});

  TraceProcessor processor(&trace);
  processor.Process();

  EXPECT_EQ(trace.tpu_fragments[0][0].name, "1. Steps");
  EXPECT_EQ(trace.megascale_fragments[0][0].name, "rendezvous_0 (0)");
}

std::string InferDoneName(absl::string_view name) {
  size_t dot_pos = name.find('.');
  if (dot_pos == absl::string_view::npos) {
    return absl::StrCat(name, "-done");
  }
  return absl::StrCat(name.substr(0, dot_pos), "-done", name.substr(dot_pos));
}

struct FlowResolutionParams {
  std::string test_name;
  std::string rendezvous_name;
  std::string send_name;
  std::string recv_name;
  std::string graph_key;
};

class FlowResolutionTest
    : public ::testing::TestWithParam<FlowResolutionParams> {};

TEST_P(FlowResolutionTest, ResolvesFlows) {
  const auto& params = GetParam();
  XprofTrace trace;
  constexpr int64_t kDeviceId = 100003;
  auto& tpu_tracks = trace.tpu_fragments[kDeviceId];
  tpu_tracks.reserve(2);

  Track& modules = tpu_tracks.emplace_back();
  modules.name = "XLA Modules";
  Event m1{"module 1", /*ts=*/50, /*duration=*/1000};
  m1.args.push_back({trace.string_table.Intern("run_id"), uint64_t{123}});
  modules.events.push_back(std::move(m1));

  Track& ops = tpu_tracks.emplace_back();
  ops.name = "XLA Ops";
  ops.events.reserve(5);

  Event send_event{params.send_name, /*ts=*/150, /*duration=*/10};
  send_event.args.push_back(
      {trace.string_table.Intern("long_name"),
       trace.string_table.Intern(absl::StrCat(
           "_xla_host_transfer_rendezvous=\"", params.rendezvous_name, "\""))});
  ops.events.push_back(std::move(send_event));
  Event& send_ref = ops.events.back();

  Event recv_event{params.recv_name, /*ts=*/160, /*duration=*/10};
  recv_event.args.push_back(
      {trace.string_table.Intern("long_name"),
       trace.string_table.Intern(absl::StrCat(
           "_xla_host_transfer_rendezvous=\"", params.rendezvous_name, "\""))});
  ops.events.push_back(std::move(recv_event));
  Event& recv_ref = ops.events.back();

  Event send_done_event{InferDoneName(params.send_name), /*ts=*/400,
                        /*duration=*/10};
  send_done_event.args.push_back(
      {trace.string_table.Intern("long_name"),
       trace.string_table.Intern(absl::StrCat(
           "_xla_host_transfer_rendezvous=\"", params.rendezvous_name, "\""))});
  ops.events.push_back(std::move(send_done_event));
  Event& send_done_ref = ops.events.back();

  std::string recv_done_name = InferDoneName(params.recv_name);
  Event recv_done_event{recv_done_name, /*ts=*/500, /*duration=*/10};
  recv_done_event.args.push_back(
      {trace.string_table.Intern("long_name"),
       trace.string_table.Intern(absl::StrCat(
           "_xla_host_transfer_rendezvous=\"", params.rendezvous_name, "\""))});
  ops.events.push_back(std::move(recv_done_event));
  Event& recv_done_ref = ops.events.back();

  Track& ms = trace.megascale_fragments[kDeviceId].emplace_back();
  ms.name = "rendezvous";
  ms.events.reserve(4);

  Event d2h_start{"DeviceToHost START", /*ts=*/200, /*duration=*/10};
  d2h_start.args.push_back({trace.string_table.Intern("graph_key"),
                            trace.string_table.Intern(params.graph_key)});
  d2h_start.args.push_back(
      {trace.string_table.Intern("action_index"), int64_t{0}});
  ms.events.push_back(std::move(d2h_start));
  Event& d2h_start_ref = ms.events.back();

  Event d2h_end{"DeviceToHost END", /*ts=*/250, /*duration=*/10};
  d2h_end.args.push_back({trace.string_table.Intern("graph_key"),
                          trace.string_table.Intern(params.graph_key)});
  d2h_end.args.push_back(
      {trace.string_table.Intern("is_last_instance"), int64_t{1}});
  ms.events.push_back(std::move(d2h_end));
  Event& d2h_end_ref = ms.events.back();

  Event h2d_start{"HostToDevice START", /*ts=*/300, /*duration=*/10};
  h2d_start.args.push_back({trace.string_table.Intern("graph_key"),
                            trace.string_table.Intern(params.graph_key)});
  h2d_start.args.push_back(
      {trace.string_table.Intern("action_index"), int64_t{0}});
  ms.events.push_back(std::move(h2d_start));
  Event& h2d_start_ref = ms.events.back();

  Event h2d_end{"HostToDevice END", /*ts=*/350, /*duration=*/10};
  h2d_end.args.push_back({trace.string_table.Intern("graph_key"),
                          trace.string_table.Intern(params.graph_key)});
  h2d_end.args.push_back(
      {trace.string_table.Intern("is_last_instance"), int64_t{1}});
  ms.events.push_back(std::move(h2d_end));
  Event& h2d_end_ref = ms.events.back();

  TraceProcessor processor(&trace);
  processor.Process();

  auto get_flow_ids = [&](const Event& event, FlowDirection dir) {
    std::vector<int64_t> ids;
    for (const auto& flow : event.flows) {
      if (flow.direction == dir) {
        ids.push_back(flow.id);
      }
    }
    return ids;
  };

  auto has_common_element = [](const std::vector<int64_t>& a,
                               const std::vector<int64_t>& b) {
    for (auto x : a) {
      for (auto y : b) {
        if (x == y) return true;
      }
    }
    return false;
  };

  // 1. send -> send-done
  std::vector<int64_t> send_out =
      get_flow_ids(send_ref, FlowDirection::kSource);
  std::vector<int64_t> send_done_in =
      get_flow_ids(send_done_ref, FlowDirection::kSink);
  EXPECT_TRUE(has_common_element(send_out, send_done_in));

  // 2. send -> recv-done
  std::vector<int64_t> recv_done_in =
      get_flow_ids(recv_done_ref, FlowDirection::kSink);
  EXPECT_TRUE(has_common_element(send_out, recv_done_in));

  // 3. send -> D2H start
  std::vector<int64_t> d2h_start_in =
      get_flow_ids(d2h_start_ref, FlowDirection::kSink);
  EXPECT_TRUE(has_common_element(send_out, d2h_start_in));

  // 4. recv -> recv-done
  std::vector<int64_t> recv_out =
      get_flow_ids(recv_ref, FlowDirection::kSource);
  EXPECT_TRUE(has_common_element(recv_out, recv_done_in));

  // 5. recv -> H2D start
  std::vector<int64_t> h2d_start_in =
      get_flow_ids(h2d_start_ref, FlowDirection::kSink);
  EXPECT_TRUE(has_common_element(recv_out, h2d_start_in));

  // 6. D2H END -> send-done
  std::vector<int64_t> d2h_end_out =
      get_flow_ids(d2h_end_ref, FlowDirection::kSource);
  EXPECT_TRUE(has_common_element(d2h_end_out, send_done_in));

  // 7. H2D END -> recv-done (recv-done END)
  std::vector<int64_t> h2d_end_out =
      get_flow_ids(h2d_end_ref, FlowDirection::kSource);

  // Verify that a recv-done END event is added and that it has the expected
  // inflows.
  ASSERT_EQ(ops.events.size(), 5);
  EXPECT_EQ(ops.events[4].name, absl::StrCat(recv_done_name, " END"));
  Event& recv_done_end_ref = ops.events[4];
  std::vector<int64_t> recv_done_end_in =
      get_flow_ids(recv_done_end_ref, FlowDirection::kSink);
  EXPECT_TRUE(has_common_element(h2d_end_out, recv_done_end_in));
}

INSTANTIATE_TEST_SUITE_P(
    TraceProcessorTests, FlowResolutionTest,
    ::testing::Values(
        FlowResolutionParams{
            .test_name = "Standard",
            .rendezvous_name = "myrendezvous_0",
            .send_name = "send.42",
            .recv_name = "recv.43",
            .graph_key = "device_100003_gid_myrendezvous_0$1^i0",
        },
        FlowResolutionParams{
            .test_name = "WithoutHloSuffix",
            .rendezvous_name = "myrendezvous_0",
            .send_name = "send",
            .recv_name = "recv",
            .graph_key = "device_100003_gid_myrendezvous_0$1^i0",
        },
        FlowResolutionParams{
            .test_name = "UnderscoreInRendezvous",
            .rendezvous_name = "op_name.123_0",
            .send_name = "send.42",
            .recv_name = "recv.43",
            .graph_key = "device_100003_gid_op_name.123_0$l456^i78",
        }),
    [](const ::testing::TestParamInfo<FlowResolutionParams>& info) {
      return info.param.test_name;
    });

TEST(TraceProcessorTest, GroupsTinyEvents) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA Ops";

  // Tiny events at the same truncated nanosecond (100ns -> 100,000ps)
  // ts=100.0ns, dur=0.2ns, run_id=-1
  track.events.push_back({"Fusion:op1", 100000, 200});
  // ts=100.3ns, dur=0.1ns, run_id=-1
  track.events.push_back({"Fusion:op2", 100300, 100});
  // ts=100.5ns, dur=0.3ns, run_id=-1
  track.events.push_back({"Fusion:op3", 100500, 300});

  // Non-colliding tiny event at another timestamp (201ns -> 201,000ps)
  // ts=201.0ns, dur=0.1ns, run_id=-1
  track.events.push_back({"Fusion:op4", 201000, 100});

  // Large compute event at the first timestamp (dur >= 1ns [1000ps])
  // ts=100.8ns, dur=1.5ns, run_id=-1
  track.events.push_back({"LargeOp", 100800, 1500});

  // Isolated tiny event mapping to a different nanosecond (ts/1000 = 8)
  // ts=800.0ns, dur=0.1ns, run_id=-1
  track.events.push_back({"Fusion:isolated", 800000, 100});

  TraceProcessor processor(&trace, /*group_tiny_events=*/true);
  processor.Process();

  // Ops 1, 2, and 3 should be grouped in-place.
  // LargeOp has duration >= 1ns, so remains raw.
  // Fusion:op4 is tiny but stands raw since it is alone at 201ns.
  // Expected track layout order after processing and sorting:
  // 1. SummaryBlock: ts=100,000ps, dur=800ps
  // 2. LargeOp: ts=100,800ps, dur=1500ps
  // 3. Fusion:op4: ts=201,000ps, dur=100ps
  // 4. Fusion:isolated: ts=800,000ps, dur=100ps
  ASSERT_EQ(track.events.size(), 4);

  EXPECT_EQ(track.events[0].name, "3 events are hidden");
  EXPECT_EQ(track.events[0].timestamp_ps, 100000);
  EXPECT_EQ(track.events[0].duration_ps, 800);

  auto get_arg_str = [&](const Event& ev,
                         absl::string_view key) -> std::string {
    for (const auto& arg : ev.args) {
      if (trace.string_table.Get(arg.key) == key) {
        return std::string(
            trace.string_table.Get(std::get<StringId>(arg.value)));
      }
    }
    return "";
  };

  // Wrapped string literals complying with 80-character maximum boundaries
  EXPECT_EQ(get_arg_str(track.events[0], "description"),
            "If you would like to see them, please add "
            "&group_tiny_events=false to the URL.");
  EXPECT_EQ(get_arg_str(track.events[0], "hidden_events"),
            "Fusion:op1, Fusion:op2, Fusion:op3");

  // Verify that redundant run_id is NOT in the args list!
  bool has_run_id_arg = false;
  for (const auto& arg : track.events[0].args) {
    if (trace.string_table.Get(arg.key) == "run_id") {
      has_run_id_arg = true;
    }
  }
  EXPECT_FALSE(has_run_id_arg);

  EXPECT_EQ(track.events[1].name, "LargeOp");
  EXPECT_EQ(track.events[2].name, "Fusion:op4");
  EXPECT_EQ(track.events[3].name, "Fusion:isolated");
}

TEST(TraceProcessorTest,
     ExemptSyncPrimitiveBreaksGroupingAndPreservesFlatLayout) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA Ops";

  // Intermixed tiny compute and sync primitives at the same truncated
  // timestamp:
  // ts=100.0ns, dur=0.2ns (tiny)
  track.events.push_back({"Fusion:op1", 100000, 200});
  // ts=100.3ns, dur=0.3ns (sync, exempt)
  track.events.push_back({"send.3", 100300, 300});
  // ts=100.7ns, dur=0.1ns (tiny)
  track.events.push_back({"Fusion:op2", 100700, 100});

  TraceProcessor processor(&trace, /*group_tiny_events=*/true);
  processor.Process();

  // Under "In-Place Contiguous Break" strategy, the sync primitive "send.3"
  // breaks grouping contiguity instantly. Active group [op1] is flushed
  // immediately (size=1 -> raw), "send.3" is pushed raw, and the new group
  // [op2] is flushed raw at the end (size=1 -> raw). Verification: Grouping is
  // entirely bypassed because no contiguous sequences of eligible tiny events
  // reach the trigger threshold (N >= 2). All three slices remain raw and flat
  // on the timeline.
  ASSERT_EQ(track.events.size(), 3);

  EXPECT_EQ(track.events[0].name, "Fusion:op1");
  EXPECT_EQ(track.events[0].timestamp_ps, 100000);
  EXPECT_EQ(track.events[0].duration_ps, 200);

  EXPECT_EQ(track.events[1].name, "send.3");
  EXPECT_EQ(track.events[1].timestamp_ps, 100300);
  EXPECT_EQ(track.events[1].duration_ps, 300);

  EXPECT_EQ(track.events[2].name, "Fusion:op2");
  EXPECT_EQ(track.events[2].timestamp_ps, 100700);
  EXPECT_EQ(track.events[2].duration_ps, 100);
}

TEST(TraceProcessorTest, GroupingEnforcesRunIdMatch) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA Ops";

  // Adjacent tiny events under the same truncated nanosecond
  // (100ns -> 100,000ps), but residing in completely separate execution
  // program run boundaries (run_id 1 vs run_id 2).
  Event e1{"Fusion:op1", 100000, 200};  // ts=100.0ns
  e1.run_id = 1;
  track.events.push_back(std::move(e1));

  Event e2{"Fusion:op2", 100400, 200};  // ts=100.4ns
  e2.run_id = 2;
  track.events.push_back(std::move(e2));

  TraceProcessor processor(&trace, /*group_tiny_events=*/true);
  processor.Process();

  // Folding tiny events across run boundaries must be prevented. Slices
  // remain raw!
  ASSERT_EQ(track.events.size(), 2);
  EXPECT_EQ(track.events[0].name, "Fusion:op1");
  EXPECT_EQ(track.events[1].name, "Fusion:op2");
}

TEST(TraceProcessorTest, GroupingToggleDisablesPass) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA Ops";

  track.events.push_back({"Fusion:op1", 100000, 200});
  track.events.push_back({"Fusion:op2", 100300, 100});

  // group_tiny_events = false -> Disables summary grouping layout
  // optimization!
  TraceProcessor processor(&trace, /*group_tiny_events=*/false);
  processor.Process();

  ASSERT_EQ(track.events.size(), 2);
  EXPECT_EQ(track.events[0].name, "Fusion:op1");
  EXPECT_EQ(track.events[1].name, "Fusion:op2");
}

TEST(TraceProcessorTest, GroupsTinyEventsOnTraceMe) {
  XprofTrace trace;
  Track& track = trace.tpu_fragments[0].emplace_back();
  track.name = "XLA TraceMe";

  // Tiny events at the same truncated nanosecond (100ns -> 100,000ps)
  track.events.push_back({"TraceMe:op1", 100000, 200});
  track.events.push_back({"TraceMe:op2", 100300, 100});
  track.events.push_back({"TraceMe:op3", 100500, 300});

  TraceProcessor processor(&trace, /*group_tiny_events=*/true);
  processor.Process();

  ASSERT_EQ(track.events.size(), 1);
  EXPECT_EQ(track.events[0].name, "3 events are hidden");
  EXPECT_EQ(track.events[0].timestamp_ps, 100000);
  EXPECT_EQ(track.events[0].duration_ps, 800);
  EXPECT_EQ(track.name, "4. XLA TraceMe");
}

}  // namespace
}  // namespace xprof::megascale
