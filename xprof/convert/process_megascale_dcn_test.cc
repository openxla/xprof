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
#include "xprof/convert/process_megascale_dcn.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "xprof/convert/data_table_utils.h"
#include "plugin/xprof/protobuf/dcn_slack_analysis.pb.h"

namespace tensorflow {
namespace profiler {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

constexpr int kHostStallColIndex = 5;
constexpr int kRequiredBandwidthColIndex = 15;

TEST(ProcessMegascaleDcnTest,
     HostStallColumnIsNumericWithNullForMissingEvents) {
  DcnSlackAnalysis analysis;
  const int64_t kStallsUs[] = {-2000, -500, 500, 2000, 100000};
  for (int64_t stall_us : kStallsUs) {
    DcnSlackSummary* summary = analysis.add_dcn_slack_summary();
    summary->set_rendezvous("collective_with_host");
    summary->set_slack_us(1000);
    summary->set_occurrences(1);
    summary->set_host_events_count(1);
    summary->set_host_stall_us(stall_us);
  }
  DcnSlackSummary* missing_host = analysis.add_dcn_slack_summary();
  missing_host->set_rendezvous("collective_without_host");
  missing_host->set_slack_us(1000);
  missing_host->set_occurrences(1);
  missing_host->set_host_events_count(0);

  DataTable table = GetMegaScaleDataTable(analysis);
  const nlohmann::json json = nlohmann::json::parse(table.ToJson());

  ASSERT_GT(json["cols"].size(), kHostStallColIndex);
  EXPECT_EQ(json["cols"][kHostStallColIndex]["id"], "host_stall");
  EXPECT_EQ(json["cols"][kHostStallColIndex]["type"], "number");

  ASSERT_EQ(json["rows"].size(), 6);
  const double kExpectedMs[] = {-2.0, -0.5, 0.5, 2.0, 100.0};
  for (int i = 0; i < 5; ++i) {
    ASSERT_GT(json["rows"][i]["c"].size(), kHostStallColIndex);
    const nlohmann::json& cell = json["rows"][i]["c"][kHostStallColIndex];
    EXPECT_TRUE(cell["v"].is_number());
    EXPECT_DOUBLE_EQ(cell["v"].get<double>(), kExpectedMs[i]);
  }

  ASSERT_GT(json["rows"][5]["c"].size(), kHostStallColIndex);
  const nlohmann::json& missing_cell = json["rows"][5]["c"][kHostStallColIndex];
  EXPECT_TRUE(missing_cell["v"].is_null());
  EXPECT_EQ(missing_cell["f"], "-");
  const std::vector<const TableRow*> table_rows = table.GetRows();
  ASSERT_EQ(table_rows.size(), 6);
  const std::vector<const TableCell*> missing_cells = table_rows[5]->GetCells();
  ASSERT_GT(missing_cells.size(), kHostStallColIndex);
  EXPECT_EQ(missing_cells[kHostStallColIndex]->GetCellValueStr(), "-");
}

TEST(ProcessMegascaleDcnTest,
     ZeroSlackRequiredBandwidthHandlesZeroAndPositiveBytes) {
  DcnSlackAnalysis analysis;

  DcnSlackSummary* zero_bytes = analysis.add_dcn_slack_summary();
  zero_bytes->set_rendezvous("zero_slack_zero_bytes");
  zero_bytes->set_slack_us(0);
  zero_bytes->set_bytes_transmitted_over_network(0);

  DcnSlackSummary* positive_bytes = analysis.add_dcn_slack_summary();
  positive_bytes->set_rendezvous("zero_slack_positive_bytes");
  positive_bytes->set_slack_us(0);
  positive_bytes->set_bytes_transmitted_over_network(1000000);

  DcnSlackSummary* normal = analysis.add_dcn_slack_summary();
  normal->set_rendezvous("normal_slack");
  normal->set_slack_us(1000);
  normal->set_bytes_transmitted_over_network(1000000);

  std::string json_str = GenerateMegaScaleJson(analysis);
  EXPECT_THAT(json_str, Not(HasSubstr("2147483647")));

  const nlohmann::json arr = nlohmann::json::parse(json_str);
  ASSERT_TRUE(arr.is_array());
  ASSERT_EQ(arr.size(), 1);
  const nlohmann::json& rows = arr[0]["rows"];
  ASSERT_EQ(rows.size(), 3);

  ASSERT_GT(rows[0]["c"].size(), kRequiredBandwidthColIndex);
  const nlohmann::json& zero_bw = rows[0]["c"][kRequiredBandwidthColIndex];
  EXPECT_TRUE(zero_bw["v"].is_number());
  EXPECT_DOUBLE_EQ(zero_bw["v"].get<double>(), 0.0);

  ASSERT_GT(rows[1]["c"].size(), kRequiredBandwidthColIndex);
  const nlohmann::json& inf_bw = rows[1]["c"][kRequiredBandwidthColIndex];
  EXPECT_TRUE(inf_bw["v"].is_null());
  EXPECT_EQ(inf_bw["f"], "Infinity");

  DataTable table = GetMegaScaleDataTable(analysis);
  const std::vector<const TableRow*> table_rows = table.GetRows();
  ASSERT_EQ(table_rows.size(), 3);
  const std::vector<const TableCell*> inf_cells = table_rows[1]->GetCells();
  ASSERT_GT(inf_cells.size(), kRequiredBandwidthColIndex);
  EXPECT_EQ(inf_cells[kRequiredBandwidthColIndex]->GetCellValueStr(),
            "Infinity");

  ASSERT_GT(rows[2]["c"].size(), kRequiredBandwidthColIndex);
  const nlohmann::json& normal_bw = rows[2]["c"][kRequiredBandwidthColIndex];
  EXPECT_TRUE(normal_bw["v"].is_number());
  EXPECT_DOUBLE_EQ(normal_bw["v"].get<double>(), 8.0);
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
