/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xprof/convert/url_utils.h"

#include <cstdint>

#include <gtest/gtest.h>
#include "google/protobuf/repeated_field.h"

namespace tensorflow {
namespace profiler {
namespace {

TEST(OssUrlUtilsTest, GenerateTraceViewerUrlReturnsEmpty) {
  google::protobuf::RepeatedField<int64_t> empty_related_ids;
  EXPECT_EQ(GenerateTraceViewerUrl("", /*main_id=*/5, /*host_index=*/1,
                                   empty_related_ids),
            "");
  EXPECT_EQ(GenerateTraceViewerUrl("run_1", /*main_id=*/42, /*host_index=*/0,
                                   empty_related_ids),
            "");
  google::protobuf::RepeatedField<int64_t> related_ids;
  related_ids.Add(10);
  EXPECT_EQ(GenerateTraceViewerUrl("run_1", /*main_id=*/42, /*host_index=*/2,
                                   related_ids),
            "");
}

TEST(OssUrlUtilsTest, LinkifyHandlesEmptySafeAndUnsafeUrls) {
  EXPECT_EQ(Linkify("", "<link>"), "");
  EXPECT_EQ(Linkify("https://example.com/?tool=trace_viewer&run=r", "<link>"),
            "<a href=\"https://example.com/?tool=trace_viewer&amp;run=r\" "
            "target=\"_blank\" rel=\"noopener noreferrer\">&lt;link&gt;</a>");
  EXPECT_EQ(Linkify("javascript:alert(1)", "<link>"), "&lt;link&gt;");
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
