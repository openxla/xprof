#include "frontend/app/components/trace_viewer_v2/timeline/saved_expanded_states.h"

#include <cstddef>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/timeline/constants.h"
#include "frontend/app/components/trace_viewer_v2/timeline/timeline.h"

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

TEST(SavedExpandedStatesTest, HasNoStatesByDefault) {
  const SavedExpandedStates saved;

  EXPECT_THAT(saved.ToMap(), IsEmpty());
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

TEST(SavedExpandedStatesTest, UpdateKeepsOnlyTheMostRecentlySetStates) {
  SavedExpandedStates saved;
  for (size_t i = 0; i < SavedExpandedStates::kMaxStates; ++i) {
    saved.Update({{ProcessKey(absl::StrCat("Process ", i)), true}});
  }
  // Touch "Process 0" so "Process 1" becomes the oldest and gets evicted next.
  saved.Update({{ProcessKey("Process 0"), false}});
  saved.Update({{ProcessKey("Process Extra"), true}});

  const ExpandedStateMap states = saved.ToMap();

  EXPECT_THAT(states, SizeIs(SavedExpandedStates::kMaxStates));
  EXPECT_FALSE(states.contains(ProcessKey("Process 1")));
  EXPECT_THAT(states.at(ProcessKey("Process 0")), false);
  EXPECT_TRUE(states.contains(ProcessKey("Process Extra")));
}

}  // namespace
}  // namespace traceviewer
