/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "xprof/convert/xplane_to_trace_container.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/trace_viewer/lite_trace_events.h"
#include "xprof/convert/trace_viewer/trace_events.h"
#include "xprof/convert/trace_viewer/trace_events_test_utils.h"
#include "xprof/convert/trace_viewer/trace_events_util.h"
#include "xprof/utils/tensorflow_utils.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Field;
using ::testing::FieldsAre;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

TEST(XPlaneToTraceContainerTest, CounterLine) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      absl::Substitute(
          "planes {"
          "  name: \"/device:GPU:0\""
          "  lines {"
          "    name: \"_counters_\""
          "    events {"
          "      metadata_id: 100"
          "      offset_ps: $0"
          "      stats { metadata_id: 200 uint64_value: 100 }"
          "    }"
          "    events {"
          "      metadata_id: 100"
          "      offset_ps: $1"
          "      stats { metadata_id: 200 uint64_value: 200 }"
          "    }"
          "    events {"
          "      metadata_id: 101"
          "      offset_ps: $0"
          "      stats { metadata_id: 201 uint64_value: 300 }"
          "    }"
          "    events {"
          "      metadata_id: 101"
          "      offset_ps: $1"
          "      stats { metadata_id: 201 uint64_value: 400 }"
          "    }"
          "  }"
          "  lines {"
          "    id: 14"
          "    name: \"Stream #14(MemcpyH2D)\""
          "    timestamp_ns: $3"
          "    events {"
          "      metadata_id: 10"
          "      offset_ps: 0"
          "      duration_ps: $1"
          "      stats { metadata_id: 8 uint64_value: 100 }"
          "      stats { metadata_id: 9 str_value: \"$$1\" }"
          "    }"
          "    events {"
          "      metadata_id: 10"
          "      offset_ps: $0"
          "      duration_ps: $3"
          "      stats { metadata_id: 8 uint64_value: 200 }"
          "      stats { metadata_id: 9 str_value: \"abcd\" }"
          "    }"
          "  }"
          "  event_metadata {key: 10 value: { id: 10 name: \"MemcpyD2D\" }}"
          "  event_metadata {key: 100 value: { id: 100 name: \"Counter 1\" }}"
          "  event_metadata {key: 101 value: { id: 101 name: \"Counter 2\" }}"
          "  stat_metadata {key: 8 value: { id: 8 name: \"RemoteCall\"}}"
          "  stat_metadata {key: 9 value: { id: 8 name: \"context_id\"}}"
          "  stat_metadata {key: 200 value: { id: 200 name: \"counter_1\"}}"
          "  stat_metadata {key: 201 value: { id: 201 name: \"counter_2\"}}"
          "}",
          tsl::profiler::UniToPico(1), tsl::profiler::UniToPico(2),
          tsl::profiler::UniToNano(1), tsl::profiler::UniToNano(500)),
      &xspace));
  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);
  absl::flat_hash_map<std::string, absl::flat_hash_map<uint64_t, uint64_t>>
      counter_offset_to_values;
  container.ForAllEvents([&counter_offset_to_values](const TraceEvent& event) {
    if (absl::StrContains(event.name(), "Counter")) {
      uint64_t offset = event.timestamp_ps();
      RawData raw_data;
      raw_data.ParseFromString(event.raw_data());
      counter_offset_to_values[event.name()][offset] =
          raw_data.args().arg(0).uint_value();
    }
  });
  EXPECT_THAT(
      counter_offset_to_values,
      UnorderedElementsAre(
          Pair("Counter 1",
               UnorderedElementsAre(Pair(tsl::profiler::UniToPico(1), 100),
                                    Pair(tsl::profiler::UniToPico(2), 200))),
          Pair("Counter 2",
               UnorderedElementsAre(Pair(tsl::profiler::UniToPico(1), 300),
                                    Pair(tsl::profiler::UniToPico(2), 400)))));
}

TEST(XPlaneToTraceContainerTest, AsyncLine) {
  XSpace xspace;
  constexpr absl::string_view kAsyncOpEventName = "Async Op";
  CHECK_OK(ParseTextFormatFromString(
      absl::Substitute(
          "planes {"
          "  name: \"/device:GPU:0\""
          "  lines {"
          "    id: 15"
          "    name: \"$2\""
          "    timestamp_ns: $0"
          "    events {"
          "      metadata_id: 11"
          "      offset_ps: 0"
          "      duration_ps: $1"
          "    }"
          "  }"
          "  event_metadata {key: 11 value: { id: 11 name: \"$3\" }}"
          "}",
          tsl::profiler::UniToNano(2), tsl::profiler::UniToPico(1),
          tsl::profiler::kXlaAsyncOpLineName, kAsyncOpEventName),
      &xspace));
  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);
  bool async_event_found = false;
  container.ForAllEvents(
      [&async_event_found, &kAsyncOpEventName](const TraceEvent& event) {
        if (event.name() == kAsyncOpEventName) {
          async_event_found = true;
          EXPECT_EQ(event.timestamp_ps(), tsl::profiler::UniToPico(2));
          EXPECT_EQ(event.duration_ps(), tsl::profiler::UniToPico(1));
        }
      });
  EXPECT_TRUE(async_event_found);
}

TEST(XPlaneToTraceContainerTest, SubprocessHostTrace_ConvertsToTraceEvents) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/host:CPU [100]"
          lines {
            id: 2
            name: "Thread 2"
            timestamp_ns: 2000
            events { metadata_id: 2 offset_ps: 0 duration_ps: 200 }
          }
          event_metadata {
            key: 2
            value: { id: 2 name: "Event 2" }
          }
        }
        planes {
          name: "/host:CPU"
          lines {
            id: 1
            name: "Thread 1"
            timestamp_ns: 1000
            events { metadata_id: 1 offset_ps: 0 duration_ps: 100 }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "Event 1" }
          }
        }
      )pb",
      &xspace));
  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);

  bool event1_found = false;
  bool event2_found = false;
  container.ForAllEvents([&](const TraceEvent& event) {
    if (event.name() == "Event 1") {
      event1_found = true;
      EXPECT_EQ(event.device_id(), tsl::profiler::kHostThreadsDeviceId);
    } else if (event.name() == "Event 2") {
      event2_found = true;
      EXPECT_EQ(event.device_id(), tsl::profiler::kHostThreadsDeviceId + 1);
    }
  });
  EXPECT_TRUE(event1_found);
  EXPECT_TRUE(event2_found);
}

TEST(XPlaneToTraceContainerTest,
     LiteTraceEventsMultiLineAsyncAndSimultaneousEventsAreMonotonic) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/host:CPU"
          lines {
            id: 1
            name: "MegaScale Thread 1"
            events {
              metadata_id: 1
              offset_ps: 5000000
              duration_ps: 100000
              stats { metadata_id: 10 uint64_value: 1 }
              stats { metadata_id: 11 int64_value: 1 }
            }
            events {
              metadata_id: 1
              offset_ps: 5000000
              duration_ps: 300000
              stats { metadata_id: 10 uint64_value: 2 }
              stats { metadata_id: 11 int64_value: 1 }
            }
          }
          lines {
            id: 2
            name: "MegaScale Thread 2"
            events {
              metadata_id: 1
              offset_ps: 1000000
              duration_ps: 200000
              stats { metadata_id: 10 uint64_value: 3 }
              stats { metadata_id: 11 int64_value: 1 }
            }
            events {
              metadata_id: 1
              offset_ps: 5000000
              duration_ps: 200000
              stats { metadata_id: 10 uint64_value: 4 }
              stats { metadata_id: 11 int64_value: 1 }
            }
            events {
              metadata_id: 3
              offset_ps: 5000000
              duration_ps: 200000
              stats { metadata_id: 10 uint64_value: 5 }
              stats { metadata_id: 11 int64_value: 1 }
            }
          }
          event_metadata {
            key: 1
            value: {
              id: 1
              name: "MegaScale:NetworkSendDone_CollectiveChannel_Beta"
            }
          }
          event_metadata {
            key: 3
            value: {
              id: 3
              name: "MegaScale:NetworkSendDone_CollectiveChannel_Alpha"
            }
          }
          stat_metadata {
            key: 10
            value: { id: 10 name: "flow" }
          }
          stat_metadata {
            key: 11
            value: { id: 11 name: "is_async" }
          }
        }
      )pb",
      &xspace));

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  EXPECT_EQ(NumEvents(lite_container), 5);

  auto events_by_level = LiteTraceEventsByLevel(&lite_container);
  EXPECT_FALSE(events_by_level.empty());
  size_t total_events = 0;
  for (const auto& level_events : events_by_level) {
    total_events += level_events.size();
    for (size_t i = 1; i < level_events.size(); ++i) {
      const TraceEventLite* prev = level_events[i - 1];
      const TraceEventLite* curr = level_events[i];
      EXPECT_TRUE(prev->timestamp_ps < curr->timestamp_ps ||
                  (prev->timestamp_ps == curr->timestamp_ps &&
                   prev->serial < curr->serial));
    }
  }
  EXPECT_EQ(total_events, NumEvents(lite_container));
}

TEST(XPlaneToTraceContainerTest,
     LiteTraceEventsComparatorTieBreakersStayMonotonicAcrossLevels) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/host:CPU"
          lines {
            id: 0
            name: "_counters_"
            events {
              metadata_id: 1
              offset_ps: 4999999
              stats { metadata_id: 12 uint64_value: 1 }
            }
            events {
              metadata_id: 1
              offset_ps: 5000000
              stats { metadata_id: 12 uint64_value: 2 }
            }
          }
          lines {
            id: 1
            name: "Sync 1"
            events {
              metadata_id: 1
              offset_ps: 1000000
              duration_ps: 2000000000000
            }
          }
          lines {
            id: 2
            name: "Sync 2"
            events {
              metadata_id: 1
              offset_ps: 2000000
              duration_ps: 2000000000000
            }
            events { metadata_id: 1 offset_ps: 2000001 duration_ps: 1 }
            events { metadata_id: 1 offset_ps: 2000001 duration_ps: 1 }
          }
          lines {
            id: 3
            name: "Async 1"
            events {
              metadata_id: 1
              offset_ps: 4999999
              stats { metadata_id: 10 uint64_value: 33 }
              stats { metadata_id: 11 int64_value: 1 }
            }
            events {
              metadata_id: 1
              offset_ps: 5000000
              stats { metadata_id: 10 uint64_value: 37 }
              stats { metadata_id: 11 int64_value: 1 }
            }
          }
          lines {
            id: 4
            name: "Async 2"
            events {
              metadata_id: 1
              offset_ps: 5000000
              stats { metadata_id: 10 uint64_value: 41 }
              stats { metadata_id: 11 int64_value: 1 }
            }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "SameName" }
          }
          stat_metadata {
            key: 10
            value: { id: 10 name: "flow" }
          }
          stat_metadata {
            key: 11
            value: { id: 11 name: "is_async" }
          }
          stat_metadata {
            key: 12
            value: { id: 12 name: "val" }
          }
        }
      )pb",
      &xspace));

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  ASSERT_EQ(NumEvents(lite_container), 9);

  auto events_by_level = LiteTraceEventsByLevel(&lite_container);
  size_t total_events = 0;
  std::vector<std::pair<size_t, uint32_t>> forward_level_serials;
  for (size_t level = 0; level < events_by_level.size(); ++level) {
    const auto& level_events = events_by_level[level];
    total_events += level_events.size();
    for (size_t i = 0; i < level_events.size(); ++i) {
      forward_level_serials.emplace_back(level, level_events[i]->serial);
      if (i > 0) {
        const TraceEventLite* prev = level_events[i - 1];
        const TraceEventLite* curr = level_events[i];
        EXPECT_TRUE(prev->timestamp_ps < curr->timestamp_ps ||
                    (prev->timestamp_ps == curr->timestamp_ps &&
                     prev->serial < curr->serial));
      }
    }
  }
  EXPECT_EQ(total_events, NumEvents(lite_container));
  EXPECT_FALSE(events_by_level[0].empty());
  EXPECT_FALSE(events_by_level[12].empty());

  XSpace reversed_xspace = xspace;
  auto* mutable_lines = reversed_xspace.mutable_planes(0)->mutable_lines();
  for (int i = 0, j = mutable_lines->size() - 1; i < j; ++i, --j) {
    mutable_lines->SwapElements(i, j);
  }
  TraceEventLiteContainer reversed_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", reversed_xspace,
                                          &reversed_container);
  auto reversed_by_level = LiteTraceEventsByLevel(&reversed_container);
  std::vector<std::pair<size_t, uint32_t>> reversed_level_serials;
  for (size_t level = 0; level < reversed_by_level.size(); ++level) {
    for (const TraceEventLite* ev : reversed_by_level[level]) {
      reversed_level_serials.emplace_back(level, ev->serial);
    }
  }
  EXPECT_EQ(forward_level_serials, reversed_level_serials);
}

// TPU non-core planes such as "#Chip0 HBM 0" hold the periodic HBM (CMN)
// counters on TPU7x. "#Chip0 Misc" has no events and must be skipped.
constexpr char kTpuXSpaceWithNonCorePlanes[] = R"pb(
  planes {
    id: 2
    name: "/device:TPU:0"
    lines {
      id: 1
      name: "XLA Ops"
      events { metadata_id: 1 offset_ps: 0 duration_ps: 100 }
    }
    event_metadata {
      key: 1
      value: { id: 1 name: "fusion" }
    }
  }
  planes {
    id: 1
    name: "#Chip0 HBM 0"
    lines {
      name: "_counters_"
      events {
        metadata_id: 1
        offset_ps: 50
        stats { metadata_id: 1 double_value: 42 }
      }
    }
    event_metadata {
      key: 1
      value: { id: 1 name: "RD_RSP_BEAT_0" }
    }
    stat_metadata {
      key: 1
      value: { id: 1 name: "CMN Sample Stats (MB/sec)" }
    }
  }
  planes {
    id: 6
    name: "#Chip0 Misc"
    lines { name: "_counters_" }
  }
)pb";

constexpr uint32_t kHbmDeviceId = tsl::profiler::kFirstDeviceId + 1;
constexpr uint32_t kMiscDeviceId = tsl::profiler::kFirstDeviceId + 6;

TEST(XPlaneToTraceContainerTest, TpuNonCorePlaneWithEventsIsConverted) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(kTpuXSpaceWithNonCorePlanes, &xspace));
  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);

  ASSERT_EQ(container.trace().devices().count(kHbmDeviceId), 1);
  EXPECT_EQ(container.trace().devices().at(kHbmDeviceId).name(),
            "localhost #Chip0 HBM 0");
  EXPECT_EQ(container.trace().devices().count(kMiscDeviceId), 0);
  bool hbm_counter_found = false;
  container.ForAllEvents([&](const TraceEvent& event) {
    if (event.name() == "RD_RSP_BEAT_0") {
      hbm_counter_found = true;
      EXPECT_EQ(event.device_id(), kHbmDeviceId);
    }
  });
  EXPECT_TRUE(hbm_counter_found);
}

TEST(XPlaneToTraceContainerTest, TpuNonCorePlaneWithEventsIsConvertedToLite) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(kTpuXSpaceWithNonCorePlanes, &xspace));
  TraceEventLiteContainer container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &container);

  ASSERT_EQ(container.trace.devices().count(kHbmDeviceId), 1);
  EXPECT_EQ(container.trace.devices().at(kHbmDeviceId).name(),
            "localhost #Chip0 HBM 0");
  EXPECT_EQ(container.trace.devices().count(kMiscDeviceId), 0);
  size_t num_hbm_counter_events = 0;
  for (const auto& [metadata, events] : container.counter_events) {
    if (metadata.device_id == kHbmDeviceId) {
      num_hbm_counter_events += events.size();
    }
  }
  EXPECT_EQ(num_hbm_counter_events, 1);
}

TEST(XPlaneToTraceContainerTest,
     InvalidCounterEventsOnTpuNonCorePlaneAreSkipped) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          id: 2
          name: "/device:TPU:0"
          lines {
            id: 1
            name: "XLA Ops"
            events { metadata_id: 1 offset_ps: 0 duration_ps: 100 }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "fusion" }
          }
        }
        planes {
          id: 1
          name: "#Chip0 HBM 0"
          lines {
            name: "_counters_"
            events { metadata_id: 1 offset_ps: 10 }
            events {
              metadata_id: 2
              offset_ps: 20
              stats { metadata_id: 1 double_value: 10 }
            }
            events {
              metadata_id: 1
              offset_ps: 30
              stats { metadata_id: 2 str_value: "bad" }
            }
            events {
              metadata_id: 1
              offset_ps: 40
              stats { metadata_id: 1 double_value: 20 }
              stats { metadata_id: 3 uint64_value: 30 }
            }
            events {
              metadata_id: 1
              offset_ps: 50
              stats { metadata_id: 1 double_value: 42 }
            }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "RD_RSP_BEAT_0" }
          }
          event_metadata {
            key: 2
            value: {
              id: 2
              name: "RD_RSP_BEAT_1"
              display_name: "RD_RSP_BEAT_1_DISPLAY"
            }
          }
          stat_metadata {
            key: 1
            value: { id: 1 name: "CMN Sample Stats (MB/sec)" }
          }
          stat_metadata {
            key: 2
            value: { id: 2 name: "label" }
          }
          stat_metadata {
            key: 3
            value: { id: 3 name: "extra" }
          }
        }
      )pb",
      &xspace));

  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);
  size_t num_hbm_events = 0;
  container.ForAllEvents([&](const TraceEvent& event) {
    if (event.device_id() == kHbmDeviceId) {
      ++num_hbm_events;
      EXPECT_EQ(event.name(), "RD_RSP_BEAT_0");
      EXPECT_EQ(event.timestamp_ps(), 50);
    }
  });
  EXPECT_EQ(num_hbm_events, 1);

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  size_t num_lite_hbm_events = 0;
  google::protobuf::Arena arena;
  absl::flat_hash_map<uint64_t, std::string> local_name_table;
  for (const auto& [metadata, events] : lite_container.counter_events) {
    if (metadata.device_id != kHbmDeviceId) continue;
    for (const TraceEventLite& lite_event : events) {
      ++num_lite_hbm_events;
      tsl::profiler::XEventVisitor visitor(
          metadata.plane_visitor.get(), lite_event.line,
          &lite_event.line->events(lite_event.event_idx));
      TraceEvent full_event;
      ConvertLiteTraceEventToFullTraceEvent(visitor, lite_event, lite_container,
                                            &local_name_table, &full_event,
                                            &arena);
      EXPECT_EQ(full_event.name(), "RD_RSP_BEAT_0");
      EXPECT_EQ(full_event.timestamp_ps(), 50);
    }
  }
  EXPECT_EQ(num_lite_hbm_events, 1);
}

// Returns a 5.1 s trace with a counter that changes at 1 ms, 100 ms, 101 ms and
// 5000 ms: its third value follows the second one closely and is then held for
// most of the trace.
XSpace MakeHeldCounterXSpace() {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/device:GPU:0"
          lines {
            name: "_counters_"
            events {
              metadata_id: 100
              offset_ps: 1000000000
              stats { metadata_id: 200 uint64_value: 3 }
            }
            events {
              metadata_id: 100
              offset_ps: 100000000000
              stats { metadata_id: 200 uint64_value: 1 }
            }
            events {
              metadata_id: 100
              offset_ps: 101000000000
              stats { metadata_id: 200 uint64_value: 0 }
            }
            events {
              metadata_id: 100
              offset_ps: 5000000000000
              stats { metadata_id: 200 uint64_value: 1 }
            }
          }
          lines {
            id: 14
            name: "Stream #14"
            events { metadata_id: 10 offset_ps: 0 duration_ps: 5100000000000 }
          }
          event_metadata {
            key: 10
            value: { id: 10 name: "Run" }
          }
          event_metadata {
            key: 100
            value: { id: 100 name: "State" }
          }
          stat_metadata {
            key: 200
            value: { id: 200 name: "state" }
          }
        }
      )pb",
      &xspace));
  return xspace;
}

// The level at which a lite counter event is stored and the time for which its
// value is held, both as a lite event and once converted to a full event.
struct LiteCounterEventPlacement {
  uint64_t timestamp_ms;
  size_t level;
  uint64_t lite_hold_duration_ms;
  // Not set if the full event has no hold duration.
  std::optional<uint64_t> full_hold_duration_ms;
  // A counter event is an instant event, so the full event has no duration.
  bool full_event_has_duration;
};

// Converts `xspace` to lite trace events and returns the placement of each of
// its counter events.
std::vector<LiteCounterEventPlacement> PlaceLiteCounterEvents(
    const XSpace& xspace) {
  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  const std::vector<std::vector<const TraceEventLite*>> events_by_level =
      LiteTraceEventsByLevel(&lite_container);

  std::vector<LiteCounterEventPlacement> placements;
  google::protobuf::Arena arena;
  absl::flat_hash_map<uint64_t, std::string> local_name_table;
  for (size_t level = 0; level < events_by_level.size(); ++level) {
    for (const TraceEventLite* lite_event : events_by_level[level]) {
      const TraceTrackMetadata& metadata = *lite_event->metadata;
      // Counter events are the events without a resource.
      if (metadata.resource_id != UINT32_MAX) {
        continue;
      }
      tsl::profiler::XEventVisitor visitor(
          metadata.plane_visitor.get(), lite_event->line,
          &lite_event->line->events(lite_event->event_idx));
      TraceEvent full_event;
      ConvertLiteTraceEventToFullTraceEvent(visitor, *lite_event,
                                            lite_container, &local_name_table,
                                            &full_event, &arena);
      placements.push_back({
          .timestamp_ms = lite_event->timestamp_ps / kPicosPerMilli,
          .level = level,
          .lite_hold_duration_ms = lite_event->duration_ps / kPicosPerMilli,
          .full_hold_duration_ms =
              full_event.has_counter_hold_duration_ps()
                  ? std::make_optional(
                        static_cast<uint64_t>(
                            full_event.counter_hold_duration_ps()) /
                        kPicosPerMilli)
                  : std::nullopt,
          .full_event_has_duration = full_event.has_duration_ps(),
      });
    }
  }
  return placements;
}

TEST(XPlaneToTraceContainerTest, LiteCounterEventsAreHeldUntilNextEvent) {
  // The event at 101 ms is at the coarsest level because its value is held for
  // more than 1 s, although it is only 1 ms after the previous event. The last
  // event is held until the end of the trace.
  EXPECT_THAT(
      PlaceLiteCounterEvents(MakeHeldCounterXSpace()),
      UnorderedElementsAre(FieldsAre(1, 0, 99, Optional(99), false),
                           FieldsAre(100, 2, 1, Optional(1), false),
                           FieldsAre(101, 0, 4899, Optional(4899), false),
                           FieldsAre(5000, 0, 100, Optional(100), false)));
}

TEST(XPlaneToTraceContainerTest,
     LiteCounterEventsOutOfOrderAreHeldUntilNextEvent) {
  XSpace xspace = MakeHeldCounterXSpace();
  // Reverses the order in which the four counter events are recorded.
  XLine* counter_line = xspace.mutable_planes(0)->mutable_lines(0);
  ASSERT_EQ(counter_line->events_size(), 4);
  counter_line->mutable_events()->SwapElements(0, 3);
  counter_line->mutable_events()->SwapElements(1, 2);

  // Each value is held until the next event in time, whatever the order in
  // which the events are recorded.
  EXPECT_THAT(
      PlaceLiteCounterEvents(xspace),
      UnorderedElementsAre(FieldsAre(1, 0, 99, Optional(99), false),
                           FieldsAre(100, 2, 1, Optional(1), false),
                           FieldsAre(101, 0, 4899, Optional(4899), false),
                           FieldsAre(5000, 0, 100, Optional(100), false)));
}

TEST(XPlaneToTraceContainerTest,
     LiteCounterEventAtEndOfTraceHasNoHoldDuration) {
  XSpace xspace = MakeHeldCounterXSpace();
  // Moves the last counter event to the end of the trace.
  XLine* counter_line = xspace.mutable_planes(0)->mutable_lines(0);
  ASSERT_EQ(counter_line->events_size(), 4);
  counter_line->mutable_events(3)->set_offset_ps(5100 * kPicosPerMilli);

  EXPECT_THAT(
      PlaceLiteCounterEvents(xspace),
      UnorderedElementsAre(FieldsAre(1, 0, 99, Optional(99), false),
                           FieldsAre(100, 2, 1, Optional(1), false),
                           FieldsAre(101, 0, 4999, Optional(4999), false),
                           FieldsAre(5100, 0, 0, Eq(std::nullopt), false)));
}

TEST(XPlaneToTraceContainerTest,
     CounterEventsRecordedOutOfOrderHoldLastOfEqualTimestamps) {
  XSpace xspace = MakeHeldCounterXSpace();
  // Replaces the counter events with two events at each of 1000 timestamps,
  // values 0 then 1, recorded from the last timestamp to the first one. These
  // are enough events for an unstable sort to reorder the ones that have the
  // same timestamp.
  XLine* counter_line = xspace.mutable_planes(0)->mutable_lines(0);
  counter_line->clear_events();
  constexpr uint64_t kNumTimestamps = 1000;
  for (uint64_t timestamp_ms = kNumTimestamps; timestamp_ms > 0;
       --timestamp_ms) {
    for (const uint64_t value : {0, 1}) {
      XEvent* event = counter_line->add_events();
      event->set_metadata_id(100);
      event->set_offset_ps(timestamp_ms * kPicosPerMilli);
      XStat* stat = event->add_stats();
      stat->set_metadata_id(200);
      stat->set_uint64_value(value);
    }
  }

  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);
  const std::vector<std::vector<const TraceEvent*>> events_by_level =
      container.GetTraceEventsByLevel();

  // The second event recorded at each timestamp replaces the value of the
  // first one, so it is the one whose value is held.
  std::vector<uint64_t> held_values;
  std::vector<uint64_t> replaced_values;
  for (const std::vector<const TraceEvent*>& events : events_by_level) {
    for (const TraceEvent* event : events) {
      if (!IsCounterEvent(*event)) {
        continue;
      }
      RawData raw_data;
      ASSERT_TRUE(raw_data.ParseFromString(event->raw_data()));
      const uint64_t value = raw_data.args().arg(0).uint_value();
      if (event->has_counter_hold_duration_ps()) {
        held_values.push_back(value);
      } else {
        replaced_values.push_back(value);
      }
    }
  }
  EXPECT_THAT(held_values, AllOf(SizeIs(kNumTimestamps), Each(1)));
  EXPECT_THAT(replaced_values, AllOf(SizeIs(kNumTimestamps), Each(0)));
}

// The time for which the value of a lite counter event is held.
struct LiteCounterEventHold {
  // The index of the event in the line that records it.
  uint32_t event_idx;
  uint64_t hold_duration_ms;
};

TEST(XPlaneToTraceContainerTest,
     LiteCounterEventsWithEqualTimestampsHoldLastOne) {
  XSpace xspace = MakeHeldCounterXSpace();
  XLine* counter_line = xspace.mutable_planes(0)->mutable_lines(0);
  ASSERT_EQ(counter_line->events_size(), 4);
  // Moves the second counter event to the time of the first one, 1 ms, so that
  // it replaces the value of the first one.
  counter_line->mutable_events(1)->set_offset_ps(
      counter_line->events(0).offset_ps());
  // The counter events are recorded with a duration, which is not the time for
  // which their value is held.
  for (XEvent& event : *counter_line->mutable_events()) {
    event.set_duration_ps(7 * kPicosPerMilli);
  }

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  const std::vector<std::vector<const TraceEventLite*>> events_by_level =
      LiteTraceEventsByLevel(&lite_container);

  ASSERT_EQ(lite_container.counter_events.size(), 1);
  std::vector<LiteCounterEventHold> holds;
  for (const TraceEventLite& event :
       lite_container.counter_events.begin()->second) {
    holds.push_back({.event_idx = event.event_idx,
                     .hold_duration_ms = event.duration_ps / kPicosPerMilli});
  }
  // Only the second of the two events at 1 ms is held, until the event at
  // 101 ms.
  EXPECT_THAT(holds, ElementsAre(FieldsAre(0, 0), FieldsAre(1, 100),
                                 FieldsAre(2, 4899), FieldsAre(3, 100)));
  EXPECT_THAT(
      PlaceLiteCounterEvents(xspace),
      Each(Field("full_event_has_duration",
                 &LiteCounterEventPlacement::full_event_has_duration, false)));
}

// Returns MakeHeldCounterXSpace() with its counter events recorded with a
// duration of 500 ms. That of the last one, at 5000 ms, ends after the rest of
// the trace, which ends at 5100 ms.
XSpace MakeHeldCounterXSpaceWithCounterEventDurations() {
  XSpace xspace = MakeHeldCounterXSpace();
  for (XEvent& event :
       *xspace.mutable_planes(0)->mutable_lines(0)->mutable_events()) {
    event.set_duration_ps(500 * kPicosPerMilli);
  }
  return xspace;
}

TEST(XPlaneToTraceContainerTest,
     LiteCounterEventRecordedWithDurationIsAnInstant) {
  const XSpace xspace = MakeHeldCounterXSpaceWithCounterEventDurations();

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);

  // The duration with which a counter event is recorded is not the time for
  // which its value is held, which is not known until the events are assigned
  // to levels, and it does not extend the trace.
  ASSERT_EQ(lite_container.counter_events.size(), 1);
  EXPECT_THAT(lite_container.counter_events.begin()->second,
              Each(Field("duration_ps", &TraceEventLite::duration_ps, 0)));
  EXPECT_EQ(lite_container.trace.max_timestamp_ps(), 5100 * kPicosPerMilli);
}

TEST(XPlaneToTraceContainerTest,
     LiteCounterEventsRecordedWithDurationAreHeldUntilNextEvent) {
  // The events are placed as they are without their durations: the last one is
  // held until the end of the rest of the trace.
  EXPECT_THAT(
      PlaceLiteCounterEvents(MakeHeldCounterXSpaceWithCounterEventDurations()),
      UnorderedElementsAre(FieldsAre(1, 0, 99, Optional(99), false),
                           FieldsAre(100, 2, 1, Optional(1), false),
                           FieldsAre(101, 0, 4899, Optional(4899), false),
                           FieldsAre(5000, 0, 100, Optional(100), false)));
}

TEST(XPlaneToTraceContainerTest, LiteComparatorOrdersCounterEventsAsInstants) {
  TraceEventLiteContainer container;
  container.name_table[1] = "State";
  TraceTrackMetadata counter_track;
  counter_track.name_ref = 1;
  // Two events of a counter at the same time. The second one replaces the
  // value of the first one, so only the second one is held.
  TraceEventLite first;
  first.timestamp_ps = 1000;
  first.metadata = &counter_track;
  first.event_idx = 0;
  TraceEventLite second = first;
  second.event_idx = 1;
  second.duration_ps = 500;

  // The events stay in the order in which they are recorded: the time for which
  // a value is held is not a duration, which would order the second one first.
  const TraceEventLiteComparator comparator(container);
  EXPECT_TRUE(comparator(first, second));
  EXPECT_FALSE(comparator(second, first));
}

TEST(XPlaneToTraceContainerTest, LiteAsyncEventsKeepTheirDuration) {
  // Two async events and a counter that has their name.
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/host:CPU"
          lines {
            id: 1
            name: "Thread 1"
            events {
              metadata_id: 1
              offset_ps: 1000000000
              duration_ps: 2000000000
              stats { metadata_id: 10 uint64_value: 1 }
              stats { metadata_id: 11 int64_value: 1 }
            }
            events {
              metadata_id: 1
              offset_ps: 10000000000
              duration_ps: 3000000000
              stats { metadata_id: 10 uint64_value: 2 }
              stats { metadata_id: 11 int64_value: 1 }
            }
          }
          lines {
            name: "_counters_"
            events {
              metadata_id: 1
              offset_ps: 5000000000
              stats { metadata_id: 12 uint64_value: 3 }
            }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "Transfer" }
          }
          stat_metadata {
            key: 10
            value: { id: 10 name: "flow" }
          }
          stat_metadata {
            key: 11
            value: { id: 11 name: "_a" }
          }
          stat_metadata {
            key: 12
            value: { id: 12 name: "state" }
          }
        }
      )pb",
      &xspace));

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  const std::vector<std::vector<const TraceEventLite*>> events_by_level =
      LiteTraceEventsByLevel(&lite_container);

  // The async events last for their own duration. Only the value of the counter
  // event is held, until the end of the trace at 13 ms.
  std::vector<uint64_t> async_durations_ms;
  std::vector<uint64_t> counter_hold_durations_ms;
  for (const auto& [metadata, events] : lite_container.counter_events) {
    for (const TraceEventLite& event : events) {
      if (event.is_async) {
        async_durations_ms.push_back(event.duration_ps / kPicosPerMilli);
      } else {
        counter_hold_durations_ms.push_back(event.duration_ps / kPicosPerMilli);
      }
    }
  }
  EXPECT_THAT(async_durations_ms, ElementsAre(2, 3));
  EXPECT_THAT(counter_hold_durations_ms, ElementsAre(8));
}

TEST(XPlaneToTraceContainerTest,
     StoredLiteCounterEventsAreLoadedWhereTheirValueIsHeld) {
  const XSpace xspace = MakeHeldCounterXSpace();
  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);

  const std::string base =
      absl::StrCat(::testing::TempDir(), "/held_lite_counter");
  const TraceEventsLevelDbFilePaths file_paths = {
      .trace_events_file_path = absl::StrCat(base, "_events.ldb"),
      .trace_events_metadata_file_path = absl::StrCat(base, "_metadata.ldb"),
      .trace_events_prefix_trie_file_path = absl::StrCat(base, "_trie.ldb"),
  };
  std::unique_ptr<tsl::WritableFile> events_file;
  std::unique_ptr<tsl::WritableFile> metadata_file;
  std::unique_ptr<tsl::WritableFile> trie_file;
  tsl::Env* env = tsl::Env::Default();
  CHECK_OK(
      env->NewWritableFile(file_paths.trace_events_file_path, &events_file));
  CHECK_OK(env->NewWritableFile(file_paths.trace_events_metadata_file_path,
                                &metadata_file));
  CHECK_OK(env->NewWritableFile(file_paths.trace_events_prefix_trie_file_path,
                                &trie_file));
  CHECK_OK(StoreLiteEventsAsLevelDbTables(
      &lite_container,
      [&lite_container](
          const tsl::profiler::XEventVisitor& event_visitor,
          const TraceEventLite& lite_event,
          absl::flat_hash_map<uint64_t, std::string>* local_name_table,
          TraceEvent* full_event, google::protobuf::Arena* arena) {
        ConvertLiteTraceEventToFullTraceEvent(event_visitor, lite_event,
                                              lite_container, local_name_table,
                                              full_event, arena);
        return absl::OkStatus();
      },
      events_file, metadata_file, trie_file));

  // At 510 ms per sample, the event at 100 ms is too close to the first one,
  // and so is the event at 101 ms. But the latter sets the value for most of
  // the trace, so it is kept.
  EXPECT_THAT(LoadCounterTimestampsMs<TraceEventsContainer>(
                  file_paths, /*start_ms=*/0, /*end_ms=*/5100,
                  /*resolution=*/10),
              IsOkAndHolds(ElementsAre(1, 101, 5000)));
  EXPECT_THAT(LoadCounterTimestampsMs<TraceEventsContainer>(
                  file_paths, /*start_ms=*/0, /*end_ms=*/5100,
                  /*resolution=*/1000),
              IsOkAndHolds(ElementsAre(1, 100, 101, 5000)));
  // A window without counter events gets the event that set the value held in
  // the window.
  EXPECT_THAT(LoadCounterTimestampsMs<TraceEventsContainer>(
                  file_paths, /*start_ms=*/10, /*end_ms=*/50,
                  /*resolution=*/0),
              IsOkAndHolds(ElementsAre(1)));
  EXPECT_THAT(LoadCounterTimestampsMs<TraceEventsContainer>(
                  file_paths, /*start_ms=*/2000, /*end_ms=*/2001,
                  /*resolution=*/1000),
              IsOkAndHolds(ElementsAre(101)));
  // A window with a counter event also gets the value held when it begins.
  EXPECT_THAT(LoadCounterTimestampsMs<TraceEventsContainer>(
                  file_paths, /*start_ms=*/4999, /*end_ms=*/5001,
                  /*resolution=*/1000),
              IsOkAndHolds(ElementsAre(101, 5000)));
}

TEST(XPlaneToTraceContainerTest,
     EmitsUnsignedProgramIdStringOnlyWhenHloModuleIsPresent) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          name: "/device:GPU:0"
          lines {
            id: 50
            name: "Stream #50(Compute)"
            events {
              metadata_id: 1
              offset_ps: 1000
              duration_ps: 100
              stats { metadata_id: 10 str_value: "fusion.1" }
              stats {
                metadata_id: 11
                str_value: "p0_layer_60_64.local_recovery_prefill"
              }
              # static_cast<int64_t>(17991872812008296838ULL) ==
              # -454871261701254778
              stats { metadata_id: 12 int64_value: -454871261701254778 }
            }
            events {
              metadata_id: 2
              offset_ps: 2000
              duration_ps: 100
              stats { metadata_id: 10 str_value: "mpmd_map.3272" }
              stats { metadata_id: 11 str_value: "jit_generate" }
              stats { metadata_id: 12 uint64_value: 8623923867354161468 }
            }
            events {
              metadata_id: 3
              offset_ps: 3000
              duration_ps: 100
              stats { metadata_id: 10 str_value: "fusion.1" }
              stats { metadata_id: 12 uint64_value: 42 }
            }
            events {
              metadata_id: 4
              offset_ps: 4000
              duration_ps: 100
              stats { metadata_id: 11 str_value: "jit_prefill" }
              stats { metadata_id: 12 str_value: "9876543210" }
            }
            events {
              metadata_id: 5
              offset_ps: 5000
              duration_ps: 100
              stats { metadata_id: 11 str_value: "" }
              stats { metadata_id: 12 uint64_value: 99 }
            }
            events {
              metadata_id: 6
              offset_ps: 6000
              duration_ps: 100
              stats { metadata_id: 11 str_value: "standalone_module" }
            }
            events {
              metadata_id: 7
              offset_ps: 7000
              duration_ps: 100
              stats { metadata_id: 11 str_value: "jit_empty_pid" }
              stats { metadata_id: 12 str_value: "" }
            }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "gpu_kernel_msb" }
          }
          event_metadata {
            key: 2
            value: { id: 2 name: "gpu_kernel_uint" }
          }
          event_metadata {
            key: 3
            value: { id: 3 name: "tpu_xla_op" }
          }
          event_metadata {
            key: 4
            value: { id: 4 name: "gpu_kernel_str" }
          }
          event_metadata {
            key: 5
            value: { id: 5 name: "empty_hlo_module" }
          }
          event_metadata {
            key: 6
            value: { id: 6 name: "module_without_program_id" }
          }
          event_metadata {
            key: 7
            value: { id: 7 name: "empty_program_id" }
          }
          stat_metadata {
            key: 10
            value: { id: 10 name: "hlo_op" }
          }
          stat_metadata {
            key: 11
            value: { id: 11 name: "hlo_module" }
          }
          stat_metadata {
            key: 12
            value: { id: 12 name: "program_id" }
          }
        }
      )pb",
      &xspace));

  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);

  const auto& name_table = container.trace().name_table();
  absl::flat_hash_map<std::string,
                      absl::flat_hash_map<std::string, std::string>>
      args_by_event;
  container.ForAllEvents([&args_by_event,
                          &name_table](const TraceEvent& event) {
    auto& event_args = args_by_event[event.name()];
    if (!event.has_raw_data()) return;
    RawData raw_data;
    CHECK(raw_data.ParseFromString(event.raw_data()));
    for (const auto& arg : raw_data.args().arg()) {
      event_args[arg.name()] = arg.has_ref_value()
                                   ? name_table.at(arg.ref_value())
                                   : arg.str_value();
    }
  });

  ASSERT_TRUE(args_by_event.contains("gpu_kernel_msb"));
  EXPECT_EQ(args_by_event["gpu_kernel_msb"]["hlo_module"],
            "p0_layer_60_64.local_recovery_prefill");
  EXPECT_EQ(args_by_event["gpu_kernel_msb"]["program_id"],
            "17991872812008296838");

  ASSERT_TRUE(args_by_event.contains("gpu_kernel_uint"));
  EXPECT_EQ(args_by_event["gpu_kernel_uint"]["hlo_module"], "jit_generate");
  EXPECT_EQ(args_by_event["gpu_kernel_uint"]["program_id"],
            "8623923867354161468");

  ASSERT_TRUE(args_by_event.contains("tpu_xla_op"));
  EXPECT_EQ(args_by_event["tpu_xla_op"]["hlo_op"], "fusion.1");
  EXPECT_FALSE(args_by_event["tpu_xla_op"].contains("hlo_module"));
  EXPECT_FALSE(args_by_event["tpu_xla_op"].contains("program_id"));

  ASSERT_TRUE(args_by_event.contains("gpu_kernel_str"));
  EXPECT_EQ(args_by_event["gpu_kernel_str"]["hlo_module"], "jit_prefill");
  EXPECT_EQ(args_by_event["gpu_kernel_str"]["program_id"], "9876543210");

  ASSERT_TRUE(args_by_event.contains("empty_hlo_module"));
  EXPECT_EQ(args_by_event["empty_hlo_module"]["hlo_module"], "");
  EXPECT_FALSE(args_by_event["empty_hlo_module"].contains("program_id"));

  ASSERT_TRUE(args_by_event.contains("module_without_program_id"));
  EXPECT_EQ(args_by_event["module_without_program_id"]["hlo_module"],
            "standalone_module");
  EXPECT_FALSE(
      args_by_event["module_without_program_id"].contains("program_id"));

  ASSERT_TRUE(args_by_event.contains("empty_program_id"));
  EXPECT_EQ(args_by_event["empty_program_id"]["hlo_module"], "jit_empty_pid");
  EXPECT_FALSE(args_by_event["empty_program_id"].contains("program_id"));
}

TEST(XPlaneToTraceContainerTest, CountersPrefixLinesAreSkipped) {
  XSpace xspace;
  CHECK_OK(ParseTextFormatFromString(
      R"pb(
        planes {
          id: 0
          name: "/device:TPU:0"
          lines {
            id: 1
            name: "XLA Ops"
            events { metadata_id: 1 offset_ps: 100 duration_ps: 50 }
          }
          lines {
            id: 2
            name: "counters_0"
            events { metadata_id: 2 offset_ps: 1000 duration_ps: 0 }
          }
          lines {
            id: 3
            name: "counters_1"
            events { metadata_id: 2 offset_ps: 1100 duration_ps: 0 }
          }
          lines {
            id: 4
            name: "_counters_"
            events {
              metadata_id: 3
              offset_ps: 200
              stats { metadata_id: 1 uint64_value: 7 }
            }
          }
          event_metadata {
            key: 1
            value: { id: 1 name: "fusion" }
          }
          event_metadata {
            key: 2
            value: { id: 2 name: "PerfCounter_1" }
          }
          event_metadata {
            key: 3
            value: { id: 3 name: "TC Counter" }
          }
          stat_metadata {
            key: 1
            value: { id: 1 name: "value" }
          }
        }
      )pb",
      &xspace));

  auto collect_resource_names = [](const Trace& trace) {
    std::vector<std::string> names;
    for (const auto& device_entry : trace.devices()) {
      for (const auto& resource_entry : device_entry.second.resources()) {
        names.push_back(resource_entry.second.name());
      }
    }
    return names;
  };

  TraceEventsContainer container;
  ConvertXSpaceToTraceEventsContainer("localhost", xspace, &container);
  EXPECT_THAT(collect_resource_names(container.trace()),
              UnorderedElementsAre("XLA Ops"));
  EXPECT_EQ(container.trace().max_timestamp_ps(), 200);
  std::vector<std::string> legacy_event_names;
  container.ForAllEvents([&](const TraceEvent& event) {
    legacy_event_names.push_back(event.name());
  });
  EXPECT_THAT(legacy_event_names, UnorderedElementsAre("fusion", "TC Counter"));

  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer("localhost", xspace, &lite_container);
  EXPECT_THAT(collect_resource_names(lite_container.trace),
              UnorderedElementsAre("XLA Ops"));
  EXPECT_EQ(lite_container.trace.max_timestamp_ps(), 200);

  std::vector<std::string> lite_complete_event_names;
  google::protobuf::Arena arena;
  absl::flat_hash_map<uint64_t, std::string> local_name_table;
  for (const auto& [metadata, events] : lite_container.complete_events) {
    for (const TraceEventLite& lite_event : events) {
      tsl::profiler::XEventVisitor visitor(
          metadata.plane_visitor.get(), lite_event.line,
          &lite_event.line->events(lite_event.event_idx));
      TraceEvent full_event;
      ConvertLiteTraceEventToFullTraceEvent(visitor, lite_event, lite_container,
                                            &local_name_table, &full_event,
                                            &arena);
      lite_complete_event_names.push_back(full_event.name());
    }
  }
  EXPECT_THAT(lite_complete_event_names, UnorderedElementsAre("fusion"));

  std::vector<std::string> lite_counter_event_names;
  for (const auto& [metadata, events] : lite_container.counter_events) {
    for (const TraceEventLite& lite_event : events) {
      tsl::profiler::XEventVisitor visitor(
          metadata.plane_visitor.get(), lite_event.line,
          &lite_event.line->events(lite_event.event_idx));
      TraceEvent full_event;
      ConvertLiteTraceEventToFullTraceEvent(visitor, lite_event, lite_container,
                                            &local_name_table, &full_event,
                                            &arena);
      lite_counter_event_names.push_back(full_event.name());
    }
  }
  EXPECT_THAT(lite_counter_event_names, UnorderedElementsAre("TC Counter"));
}

}  // namespace

}  // namespace profiler
}  // namespace tensorflow
