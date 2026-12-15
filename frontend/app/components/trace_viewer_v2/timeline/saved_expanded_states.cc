#include "frontend/app/components/trace_viewer_v2/timeline/saved_expanded_states.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/strings/escaping.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "frontend/app/components/trace_viewer_v2/timeline/expanded_state_key.h"

namespace traceviewer {

namespace {

// The number of tab-separated fields that `Serialize()` writes per line.
constexpr size_t kNumFields = 5;

// Drops the least recently set states, which are at the front of `states`, so
// that at most `SavedExpandedStates::kMaxStates` are left.
void DropOldestStates(std::vector<std::pair<ExpandedStateKey, bool>>& states) {
  if (states.size() > SavedExpandedStates::kMaxStates) {
    states.erase(states.begin(),
                 states.end() - SavedExpandedStates::kMaxStates);
  }
}

// Removes the last line of `text` from it and returns the line, without its
// line break.
absl::string_view ConsumeLastLine(absl::string_view& text) {
  const size_t line_break = text.rfind('\n');
  if (line_break == absl::string_view::npos) {
    return std::exchange(text, absl::string_view());
  }
  const absl::string_view line = text.substr(line_break + 1);
  text = text.substr(0, line_break);
  return line;
}

// Returns true if `field` is `0` or `1`, the two values of a boolean field.
bool IsBoolField(absl::string_view field) {
  return field == "0" || field == "1";
}

}  // namespace

void SavedExpandedStates::Update(const ExpandedStateMap& states) {
  // The updated tracks move to the end, as the most recently set ones. This
  // does not use `std::erase_if()`, because the open-source build is C++17.
  states_.erase(
      std::remove_if(states_.begin(), states_.end(),
                     [&states](const std::pair<ExpandedStateKey, bool>& state) {
                       return states.contains(state.first);
                     }),
      states_.end());
  const auto first_new =
      states_.insert(states_.end(), states.begin(), states.end());
  // `states` has no order, so the states that are set together are sorted.
  // This keeps their order, and thus which of them are dropped first, the same
  // on every run.
  std::sort(first_new, states_.end(),
            [](const std::pair<ExpandedStateKey, bool>& a,
               const std::pair<ExpandedStateKey, bool>& b) {
              if (a.first.group != b.first.group) {
                return a.first.group < b.first.group;
              }
              return !a.first.is_async && b.first.is_async;
            });
  DropOldestStates(states_);
}

ExpandedStateMap SavedExpandedStates::ToMap() const {
  ExpandedStateMap states;
  states.reserve(states_.size());
  for (const auto& [key, expanded] : states_) {
    states.insert_or_assign(key, expanded);
  }
  return states;
}

std::string SavedExpandedStates::Serialize() const {
  std::string serialized;
  for (const auto& [key, expanded] : states_) {
    absl::StrAppend(&serialized, key.group.nesting_level, "\t",
                    key.is_async ? 1 : 0, "\t", expanded ? 1 : 0, "\t",
                    absl::CEscape(key.group.name), "\t",
                    absl::CEscape(key.group.parent_name), "\n");
  }
  return serialized;
}

bool SavedExpandedStates::Deserialize(absl::string_view serialized) {
  // Reads the lines from the last one, which holds the most recently set
  // state, to the first one. This way a track that is listed more than once
  // keeps its last state, and the states beyond the `kMaxStates` most recently
  // set ones are checked without being stored.
  std::vector<std::pair<ExpandedStateKey, bool>> states;
  absl::flat_hash_set<ExpandedStateKey> keys;
  while (!serialized.empty()) {
    const absl::string_view line = ConsumeLastLine(serialized);
    if (line.empty()) continue;
    // Any further fields stay together in the last piece.
    const std::vector<absl::string_view> fields =
        absl::StrSplit(line, absl::MaxSplits('\t', kNumFields));
    ExpandedStateKey key;
    if (fields.size() < kNumFields ||
        !absl::SimpleAtoi(fields[0], &key.group.nesting_level) ||
        !IsBoolField(fields[1]) || !IsBoolField(fields[2]) ||
        !absl::CUnescape(fields[3], &key.group.name) ||
        !absl::CUnescape(fields[4], &key.group.parent_name)) {
      return false;
    }
    key.is_async = fields[1] == "1";
    if (states.size() < kMaxStates && keys.insert(key).second) {
      states.emplace_back(std::move(key), fields[2] == "1");
    }
  }
  std::reverse(states.begin(), states.end());
  states_ = std::move(states);
  return true;
}

}  // namespace traceviewer
