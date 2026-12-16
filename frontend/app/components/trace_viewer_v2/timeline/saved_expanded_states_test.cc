#include "frontend/app/components/trace_viewer_v2/timeline/saved_expanded_states.h"

#include <cstddef>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/expanded_state_key.h"

namespace traceviewer {
namespace {

using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

// Returns the key of the process track `name`.
ExpandedStateKey ProcessKey(absl::string_view name) {
  return {{kProcessNestingLevel, std::string(name), ""}, /*is_async=*/false};
}

// Returns the key of the sync thread track `name` of the process
// `process_name`.
ExpandedStateKey ThreadKey(absl::string_view process_name,
                           absl::string_view name) {
  return {{kThreadNestingLevel, std::string(name), std::string(process_name)},
          /*is_async=*/false};
}

TEST(SavedExpandedStatesTest, HasNoStatesByDefault) {
  const SavedExpandedStates saved;

  EXPECT_THAT(saved.ToMap(), IsEmpty());
  EXPECT_EQ(saved.Serialize(), "");
}

TEST(SavedExpandedStatesTest, UpdateOfAnExistingStateEvictsNoOtherState) {
  SavedExpandedStates saved;
  for (size_t i = 0; i < SavedExpandedStates::kMaxStates; ++i) {
    saved.Update({{ProcessKey(absl::StrCat("Process ", i)), true}});
  }

  saved.Update({{ProcessKey("Process 1"), false}});

  const ExpandedStateMap states = saved.ToMap();
  EXPECT_THAT(states, SizeIs(SavedExpandedStates::kMaxStates));
  EXPECT_TRUE(states.contains(ProcessKey("Process 0")));
  EXPECT_FALSE(states.at(ProcessKey("Process 1")));
}

TEST(SavedExpandedStatesTest, UpdateOrdersStatesSetTogetherByKey) {
  SavedExpandedStates saved;
  ExpandedStateMap together;
  for (int i = 0; i < 8; ++i) {
    together[ProcessKey(absl::StrCat("Together ", i))] = true;
  }
  saved.Update(together);
  // Sets enough other states to drop four of the states that were set together.
  for (size_t i = 0; i + 4 < SavedExpandedStates::kMaxStates; ++i) {
    saved.Update({{ProcessKey(absl::StrCat("Process ", i)), true}});
  }

  const ExpandedStateMap states = saved.ToMap();
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(states.contains(ProcessKey(absl::StrCat("Together ", i))), i >= 4)
        << "Together " << i;
  }
}

TEST(SavedExpandedStatesTest, UpdateSetsNewStatesAndOverwritesExistingOnes) {
  SavedExpandedStates saved;
  saved.Update({{ProcessKey("TPU:0"), false}, {ProcessKey("CPU"), true}});

  saved.Update({{ProcessKey("TPU:0"), true}, {ProcessKey("TPU:1"), false}});

  EXPECT_THAT(saved.ToMap(),
              UnorderedElementsAre(Pair(ProcessKey("TPU:0"), true),
                                   Pair(ProcessKey("CPU"), true),
                                   Pair(ProcessKey("TPU:1"), false)));
}

TEST(SavedExpandedStatesTest, SerializeWritesOneLinePerTrack) {
  SavedExpandedStates saved;
  saved.Update({{ProcessKey("host TPU:0"), false}});
  saved.Update({{ThreadKey("host TPU:0", "XLA Ops"), true}});
  saved.Update(
      {{{{kThreadNestingLevel, "Requests", "host TPU:0"}, /*is_async=*/true},
        false}});

  EXPECT_EQ(saved.Serialize(),
            "1\t0\t0\thost TPU:0\t\n"
            "2\t0\t1\tXLA Ops\thost TPU:0\n"
            "2\t1\t0\tRequests\thost TPU:0\n");
}

TEST(SavedExpandedStatesTest, UpdatedTrackBecomesTheMostRecentlySetOne) {
  SavedExpandedStates saved;
  saved.Update({{ProcessKey("TPU:0"), false}});
  saved.Update({{ProcessKey("CPU"), false}});

  saved.Update({{ProcessKey("TPU:0"), true}});

  EXPECT_EQ(saved.Serialize(),
            "1\t0\t0\tCPU\t\n"
            "1\t0\t1\tTPU:0\t\n");
}

TEST(SavedExpandedStatesTest, UpdateKeepsOnlyTheMostRecentlySetStates) {
  SavedExpandedStates saved;
  for (size_t i = 0; i <= SavedExpandedStates::kMaxStates; ++i) {
    saved.Update({{ProcessKey(absl::StrCat("Process ", i)), true}});
  }

  const ExpandedStateMap states = saved.ToMap();

  EXPECT_THAT(states, SizeIs(SavedExpandedStates::kMaxStates));
  EXPECT_FALSE(states.contains(ProcessKey("Process 0")));
  EXPECT_TRUE(states.contains(ProcessKey("Process 1")));
  EXPECT_TRUE(states.contains(
      ProcessKey(absl::StrCat("Process ", SavedExpandedStates::kMaxStates))));
}

TEST(SavedExpandedStatesTest, DeserializeRestoresSerializedStates) {
  // Names with the field and line separators, escapes, and non-ASCII text.
  const ExpandedStateKey process = ProcessKey("host\tTPU:0\n\\t \"α\"");
  const ExpandedStateKey thread =
      ThreadKey("host\tTPU:0\n\\t \"α\"", "XLA Ops");
  // An async track with the name and the parent of `thread`.
  const ExpandedStateKey async_track = {thread.group, /*is_async=*/true};
  SavedExpandedStates saved;
  saved.Update({{process, false}});
  saved.Update({{thread, true}});
  saved.Update({{async_track, false}});

  SavedExpandedStates restored;
  EXPECT_TRUE(restored.Deserialize(saved.Serialize()));

  EXPECT_THAT(restored.ToMap(),
              UnorderedElementsAre(Pair(process, false), Pair(thread, true),
                                   Pair(async_track, false)));
  EXPECT_EQ(restored.Serialize(), saved.Serialize());
}

TEST(SavedExpandedStatesTest, DeserializeIgnoresFurtherFields) {
  SavedExpandedStates saved;

  EXPECT_TRUE(
      saved.Deserialize("1\t0\t1\tTPU:0\t\tfuture field\tanother one\n"));

  EXPECT_THAT(saved.ToMap(),
              UnorderedElementsAre(Pair(ProcessKey("TPU:0"), true)));
}

TEST(SavedExpandedStatesTest, DeserializeUsesTheLastStateOfATrackListedTwice) {
  SavedExpandedStates saved;

  EXPECT_TRUE(
      saved.Deserialize("1\t0\t0\tTPU:0\t\n"
                        "1\t0\t1\tCPU\t\n"
                        "1\t0\t1\tTPU:0\t\n"));

  // The track is kept once, as the most recently set one.
  EXPECT_EQ(saved.Serialize(),
            "1\t0\t1\tCPU\t\n"
            "1\t0\t1\tTPU:0\t\n");
}

TEST(SavedExpandedStatesTest, DeserializeCountsATrackListedTwiceOnce) {
  // `kMaxStates` tracks, the last of which is listed twice.
  std::string serialized;
  for (size_t i = 0; i < SavedExpandedStates::kMaxStates; ++i) {
    absl::StrAppend(&serialized, "1\t0\t1\tProcess ", i, "\t\n");
  }
  absl::StrAppend(&serialized, "1\t0\t0\tProcess ",
                  SavedExpandedStates::kMaxStates - 1, "\t\n");
  SavedExpandedStates saved;

  EXPECT_TRUE(saved.Deserialize(serialized));

  const ExpandedStateMap states = saved.ToMap();
  EXPECT_THAT(states, SizeIs(SavedExpandedStates::kMaxStates));
  EXPECT_TRUE(states.contains(ProcessKey("Process 0")));
}

TEST(SavedExpandedStatesTest, DeserializeKeepsOnlyTheMostRecentlySetStates) {
  std::string serialized;
  for (size_t i = 0; i <= SavedExpandedStates::kMaxStates; ++i) {
    absl::StrAppend(&serialized, "1\t0\t1\tProcess ", i, "\t\n");
  }
  SavedExpandedStates saved;

  EXPECT_TRUE(saved.Deserialize(serialized));

  const ExpandedStateMap states = saved.ToMap();
  EXPECT_THAT(states, SizeIs(SavedExpandedStates::kMaxStates));
  EXPECT_FALSE(states.contains(ProcessKey("Process 0")));
  EXPECT_TRUE(states.contains(ProcessKey("Process 1")));
  EXPECT_TRUE(states.contains(
      ProcessKey(absl::StrCat("Process ", SavedExpandedStates::kMaxStates))));
}

TEST(SavedExpandedStatesTest, DeserializeChecksTheStatesThatItDoesNotKeep) {
  // A malformed line, followed by `kMaxStates` more recently set states.
  std::string serialized = "malformed\n";
  for (size_t i = 0; i < SavedExpandedStates::kMaxStates; ++i) {
    absl::StrAppend(&serialized, "1\t0\t1\tProcess ", i, "\t\n");
  }
  SavedExpandedStates saved;

  EXPECT_FALSE(saved.Deserialize(serialized));

  EXPECT_THAT(saved.ToMap(), IsEmpty());
}

TEST(SavedExpandedStatesTest, DeserializeEmptyTextRemovesAllStates) {
  SavedExpandedStates saved;
  saved.Update({{ProcessKey("TPU:0"), true}});

  EXPECT_TRUE(saved.Deserialize(""));

  EXPECT_THAT(saved.ToMap(), IsEmpty());
}

class SavedExpandedStatesMalformedTest
    : public ::testing::TestWithParam<absl::string_view> {};

TEST_P(SavedExpandedStatesMalformedTest, DeserializeKeepsTheStates) {
  SavedExpandedStates saved;
  saved.Update({{ProcessKey("TPU:0"), true}});

  EXPECT_FALSE(saved.Deserialize(GetParam()));

  EXPECT_THAT(saved.ToMap(),
              UnorderedElementsAre(Pair(ProcessKey("TPU:0"), true)));
}

INSTANTIATE_TEST_SUITE_P(
    MalformedText, SavedExpandedStatesMalformedTest,
    ::testing::Values(
        // Not written by `Serialize()` at all.
        R"({"orders":[]})",
        // A field is missing.
        "1\t0\t1\tCPU\n",
        // The nesting level, async and expanded fields are not numbers.
        "process\t0\t1\tCPU\t\n", "1\tsync\t1\tCPU\t\n",
        "1\t0\texpanded\tCPU\t\n",
        // The async and expanded fields are not `0` or `1`.
        "1\t2\t1\tCPU\t\n", "1\t0\t-1\tCPU\t\n", "1\t 1\t1\tCPU\t\n",
        // The names end in the middle of an escape sequence.
        "1\t0\t1\tCPU\\\t\n", "1\t0\t1\tCPU\thost\\\n",
        // A good line followed by a malformed one.
        "1\t0\t1\tCPU\t\nmalformed\n"));

}  // namespace
}  // namespace traceviewer
