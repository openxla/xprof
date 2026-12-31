#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"

namespace traceviewer {
namespace {

using ::testing::DoubleEq;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Optional;

// Moves `src` into `dst` without triggering use-after-move diagnostics when
// tests inspect moved-from invariants or self-move assignment.
template <typename T>
void MoveAssign(T& dst, T& src) {
  dst = std::move(src);
}

template <typename T>
T MoveConstruct(T& src) {
  return std::move(src);
}

void AppendShiftedMoved(SparseSelfTimes& dst, SparseSelfTimes& src,
                        size_t shift) {
  dst.AppendShifted(std::move(src), shift);
}

struct alignas(64) OverAlignedPod {
  uint64_t a = 0;
  uint64_t b = 0;
};

// Collects all set bit indices from `bitset` in ascending order.
std::vector<int> CollectSetBits(const EntryBitset& bitset) {
  std::vector<int> indices;
  indices.reserve(bitset.size());
  bitset.ForEachSetBit([&indices](int index) { indices.push_back(index); });
  return indices;
}

// Builds a sealed dense-mode SparseSelfTimes with every even index in
// `[0, count)` populated, optionally including overflow entries at 4 and 12.
SparseSelfTimes MakeSealedDenseSelfTimes(size_t count, bool with_overflow) {
  SparseSelfTimes st;
  for (size_t idx = 0; idx < count; idx += 2) {
    const uint64_t val =
        (with_overflow && (idx == 4 || idx == 12))
            ? (static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 77ULL +
               idx)
            : (1000ULL + idx);
    st.AppendPs(idx, val);
  }
  st.Seal(count);
  return st;
}

TEST(GroupIdRunsTest,
     AppendMergesAdjacentEqualIdsSplitsOnGapsAndFindsBoundaries) {
  GroupIdRuns runs;
  EXPECT_TRUE(runs.empty());
  EXPECT_EQ(runs.Find(0), std::nullopt);
  EXPECT_TRUE(runs.runs().empty());

  runs.Append(2, 10);
  runs.Append(3, 10);
  runs.Append(4, 20);
  runs.Append(7, 20);
  runs.Append(8, 20);

  EXPECT_FALSE(runs.empty());
  const std::vector<GroupIdRuns::Run> expected_runs = {
      {.begin = 2, .end = 4, .group_id = 10},
      {.begin = 4, .end = 5, .group_id = 20},
      {.begin = 7, .end = 9, .group_id = 20},
  };
  EXPECT_THAT(runs.runs(), ElementsAreArray(expected_runs));

  // Before first run.
  EXPECT_EQ(runs.Find(0), std::nullopt);
  EXPECT_EQ(runs.Find(1), std::nullopt);
  // First run [2, 4).
  EXPECT_EQ(runs.Find(2), 10);
  EXPECT_EQ(runs.Find(3), 10);
  // Second run [4, 5).
  EXPECT_EQ(runs.Find(4), 20);
  // Gap [5, 7).
  EXPECT_EQ(runs.Find(5), std::nullopt);
  EXPECT_EQ(runs.Find(6), std::nullopt);
  // Third run [7, 9).
  EXPECT_EQ(runs.Find(7), 20);
  EXPECT_EQ(runs.Find(8), 20);
  // After last run.
  EXPECT_EQ(runs.Find(9), std::nullopt);
  EXPECT_EQ(runs.Find(100), std::nullopt);

  runs.clear();
  EXPECT_TRUE(runs.empty());
  EXPECT_EQ(runs.Find(2), std::nullopt);
}

TEST(GroupIdRunsTest,
     SupportsInt64ExtremesUint32MaxMinusOneAndEqualityMatchesPerEntryValues) {
  constexpr int64_t kMinId = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMaxId = std::numeric_limits<int64_t>::max();
  constexpr size_t kMaxValidIndex =
      static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 1;

  GroupIdRuns a;
  a.Append(0, kMinId);
  a.Append(1, 0);
  a.Append(2, kMaxId);
  a.Append(3, kMaxId);

  EXPECT_EQ(a.Find(0), kMinId);
  EXPECT_EQ(a.Find(1), 0);
  EXPECT_EQ(a.Find(2), kMaxId);
  EXPECT_EQ(a.Find(3), kMaxId);

  GroupIdRuns b;
  b.Append(0, kMinId);
  b.Append(1, 0);
  b.Append(2, kMaxId);
  b.Append(3, kMaxId);

  GroupIdRuns c;
  c.Append(0, kMinId);
  c.Append(1, 0);
  c.Append(2, kMaxId);

  GroupIdRuns d;
  d.Append(0, kMinId);
  d.Append(2, kMaxId);
  d.Append(3, kMaxId);

  const auto per_entry_equal = [](const GroupIdRuns& lhs,
                                  const GroupIdRuns& rhs, size_t limit) {
    for (size_t i = 0; i < limit; ++i) {
      if (lhs.Find(i) != rhs.Find(i)) {
        return false;
      }
    }
    return true;
  };
  EXPECT_EQ(a == b, per_entry_equal(a, b, 5));
  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a != b);
  EXPECT_EQ(a == c, per_entry_equal(a, c, 5));
  EXPECT_FALSE(a == c);
  EXPECT_TRUE(a != c);
  EXPECT_EQ(a == d, per_entry_equal(a, d, 5));
  EXPECT_FALSE(a == d);
  EXPECT_TRUE(a.runs()[0] != a.runs()[1]);
  EXPECT_NE((GroupIdRuns::Run{.begin = 0, .end = 1, .group_id = 1}),
            (GroupIdRuns::Run{.begin = 0, .end = 1, .group_id = 2}));

  // Highest valid uint32_t entry index (UINT32_MAX - 1).
  GroupIdRuns boundary_runs;
  boundary_runs.Append(kMaxValidIndex, 42);
  EXPECT_EQ(boundary_runs.Find(kMaxValidIndex - 1), std::nullopt);
  EXPECT_EQ(boundary_runs.Find(kMaxValidIndex), 42);
  EXPECT_EQ(boundary_runs.Find(std::numeric_limits<uint32_t>::max()),
            std::nullopt);
}

TEST(GroupIdRunsTest, AppendRejectsInvalidIndicesAsNoOps) {
  GroupIdRuns runs;
  runs.Append(3, 10);
  runs.Append(3, 10);
  runs.Append(2, 10);
  runs.Append(std::numeric_limits<uint32_t>::max(), 10);
  const GroupIdRuns::Run expected_run{.begin = 3, .end = 4, .group_id = 10};
  EXPECT_THAT(runs.runs(), ElementsAre(expected_run));
  EXPECT_EQ(runs.Find(3), 10);
  EXPECT_EQ(runs.Find(2), std::nullopt);
}

TEST(GroupIdRunsTest, AppendRangeCoalescesAndRejectsInvalidRanges) {
  GroupIdRuns runs;
  // Empty and inverted ranges are no-ops.
  runs.AppendRange(5, 5, 10);
  runs.AppendRange(6, 5, 10);
  EXPECT_TRUE(runs.empty());

  // Valid range followed by contiguous same-group range coalesces in place.
  runs.AppendRange(2, 5, 10);
  runs.AppendRange(5, 9, 10);
  // Overlapping and out-of-order ranges are rejected as no-ops.
  runs.AppendRange(8, 12, 10);
  runs.AppendRange(0, 2, 10);
  // Contiguous distinct group stays separate; gapped same group stays separate.
  runs.AppendRange(9, 12, 20);
  runs.AppendRange(15, 18, 20);

  const std::vector<GroupIdRuns::Run> expected = {
      {.begin = 2, .end = 9, .group_id = 10},
      {.begin = 9, .end = 12, .group_id = 20},
      {.begin = 15, .end = 18, .group_id = 20},
  };
  EXPECT_THAT(runs.runs(), ElementsAreArray(expected));
  EXPECT_EQ(runs.Find(1), std::nullopt);
  EXPECT_EQ(runs.Find(2), 10);
  EXPECT_EQ(runs.Find(8), 10);
  EXPECT_EQ(runs.Find(9), 20);
  EXPECT_EQ(runs.Find(12), std::nullopt);
  EXPECT_EQ(runs.Find(15), 20);

  // Max-index boundary [UINT32_MAX - 2, UINT32_MAX) is valid; past UINT32_MAX
  // is rejected when size_t exceeds uint32_t.
  constexpr size_t kUint32Max = std::numeric_limits<uint32_t>::max();
  GroupIdRuns boundary_runs;
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    boundary_runs.AppendRange(kUint32Max - 1, kUint32Max + 1, 99);
    EXPECT_TRUE(boundary_runs.empty());
  }
  boundary_runs.AppendRange(kUint32Max - 2, kUint32Max, 42);
  EXPECT_EQ(boundary_runs.Find(kUint32Max - 3), std::nullopt);
  EXPECT_EQ(boundary_runs.Find(kUint32Max - 2), 42);
  EXPECT_EQ(boundary_runs.Find(kUint32Max - 1), 42);
  EXPECT_EQ(boundary_runs.Find(kUint32Max), std::nullopt);
}

TEST(GroupIdRunsTest, TruncateFromReleaseAndAllocatedBytesBehaveCorrectly) {
  GroupIdRuns runs;
  EXPECT_EQ(runs.AllocatedBytes(), 0u);
  runs.TruncateFrom(0);
  EXPECT_TRUE(runs.empty());

  runs.Append(1, 10);
  runs.Append(2, 10);
  runs.Append(5, 20);
  runs.Append(6, 20);
  runs.Append(7, 20);
  runs.Append(10, 30);
  EXPECT_GE(runs.AllocatedBytes(), 3u * sizeof(GroupIdRuns::Run));

  // Out-of-range uint32_t max, > UINT32_MAX (no 32-bit wrap to 0), and cut past
  // last run end are safe no-ops.
  runs.TruncateFrom(std::numeric_limits<uint32_t>::max());
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    runs.TruncateFrom(
        static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1u);
  }
  runs.TruncateFrom(12);
  EXPECT_EQ(runs.runs().size(), 3u);

  // Truncate at 6 drops [10, 11) completely and trims [5, 8) to [5, 6).
  runs.TruncateFrom(6);
  const std::vector<GroupIdRuns::Run> after_partial = {
      {.begin = 1, .end = 3, .group_id = 10},
      {.begin = 5, .end = 6, .group_id = 20},
  };
  EXPECT_THAT(runs.runs(), ElementsAreArray(after_partial));
  EXPECT_EQ(runs.Find(5), 20);
  EXPECT_EQ(runs.Find(6), std::nullopt);

  // Truncate at exact run.begin (5) pops [5, 6) rather than leaving [5, 5).
  runs.TruncateFrom(5);
  EXPECT_THAT(runs.runs(), ElementsAre(GroupIdRuns::Run{
                               .begin = 1, .end = 3, .group_id = 10}));

  // Truncate at 0 clears all runs; release() reclaims heap capacity.
  runs.TruncateFrom(0);
  EXPECT_TRUE(runs.empty());
  runs.release();
  EXPECT_EQ(runs.AllocatedBytes(), 0u);
}

TEST(EntryBitsetTest,
     ReserveInsertContainsAndSizeBehaveCorrectlyAcrossWordBoundaries) {
  EntryBitset bitset;
  EXPECT_TRUE(bitset.empty());
  EXPECT_THAT(bitset.size(), Eq(0u));
  EXPECT_FALSE(bitset.contains(0));
  EXPECT_FALSE(bitset.contains(-1));
  EXPECT_THAT(CollectSetBits(bitset), IsEmpty());

  // Reserving capacity on an empty bitset keeps size at 0 and ForEachSetBit
  // exits early without scanning reserved words.
  bitset.reserve(100000);
  EXPECT_TRUE(bitset.empty());
  EXPECT_THAT(bitset.size(), Eq(0u));
  int callback_invocations = 0;
  bitset.ForEachSetBit(
      [&callback_invocations](int) { ++callback_invocations; });
  EXPECT_THAT(callback_invocations, Eq(0));

  // Negative indices must be ignored without mutating size or words.
  bitset.insert(-1);
  bitset.insert(-65);
  EXPECT_TRUE(bitset.empty());
  EXPECT_THAT(bitset.size(), Eq(0u));

  // Grow dynamically across exact 64-bit word boundaries without prior reserve.
  EntryBitset unreserved;
  unreserved.insert(0);
  unreserved.insert(63);
  unreserved.insert(64);
  unreserved.insert(65);
  unreserved.insert(127);
  unreserved.insert(128);
  unreserved.insert(129);
  unreserved.insert(129);  // Duplicate insert must not increment size.

  // Reserving smaller, equal, or larger capacities preserves existing bits and
  // size.
  unreserved.reserve(64);
  unreserved.reserve(192);
  unreserved.reserve(320);
  EXPECT_FALSE(unreserved.empty());
  EXPECT_THAT(unreserved.size(), Eq(7u));
  EXPECT_TRUE(unreserved.contains(0));
  EXPECT_FALSE(unreserved.contains(1));
  EXPECT_FALSE(unreserved.contains(62));
  EXPECT_TRUE(unreserved.contains(63));
  EXPECT_TRUE(unreserved.contains(64));
  EXPECT_TRUE(unreserved.contains(65));
  EXPECT_TRUE(unreserved.contains(127));
  EXPECT_TRUE(unreserved.contains(128));
  EXPECT_TRUE(unreserved.contains(129));
  EXPECT_FALSE(unreserved.contains(130));
  EXPECT_FALSE(unreserved.contains(320));
  EXPECT_FALSE(unreserved.contains(-64));
  EXPECT_THAT(CollectSetBits(unreserved),
              ElementsAre(0, 63, 64, 65, 127, 128, 129));

  // Sparse multi-word bitset with word 0 == 0 and word 1 != 0.
  EntryBitset sparse;
  sparse.insert(65);
  EXPECT_THAT(CollectSetBits(sparse), ElementsAre(65));

  unreserved.clear();
  EXPECT_TRUE(unreserved.empty());
  EXPECT_THAT(unreserved.size(), Eq(0u));
  EXPECT_FALSE(unreserved.contains(0));
  EXPECT_THAT(CollectSetBits(unreserved), IsEmpty());

  // Re-inserting after clear() starts counting cleanly from zero.
  unreserved.insert(0);
  EXPECT_THAT(unreserved.size(), Eq(1u));
  EXPECT_THAT(CollectSetBits(unreserved), ElementsAre(0));

  // release() frees backing storage and resets dirty-word bounds cleanly.
  unreserved.insert(200);
  unreserved.release();
  EXPECT_TRUE(unreserved.empty());
  EXPECT_THAT(unreserved.size(), Eq(0u));
  EXPECT_THAT(unreserved.words(), IsEmpty());
  EXPECT_THAT(CollectSetBits(unreserved), IsEmpty());
  std::vector<size_t> released_range;
  unreserved.ForEachSetBitInRange(
      0, 64, [&](size_t idx) { released_range.push_back(idx); });
  EXPECT_THAT(released_range, IsEmpty());
  unreserved.insert(65);
  EXPECT_THAT(unreserved.size(), Eq(1u));
  EXPECT_THAT(CollectSetBits(unreserved), ElementsAre(65));
}

TEST(EntryBitsetTest, EraseRemovesOnlyPresentIndices) {
  EntryBitset bitset;
  bitset.erase(3);
  EXPECT_TRUE(bitset.empty());
  bitset.insert(3);
  bitset.insert(64);
  bitset.insert(200);

  bitset.erase(64);
  bitset.erase(64);
  bitset.erase(65);
  bitset.erase(-1);
  bitset.erase(100000);

  EXPECT_THAT(bitset.size(), Eq(2u));
  EXPECT_FALSE(bitset.contains(64));
  EXPECT_THAT(CollectSetBits(bitset), ElementsAre(3, 200));

  bitset.erase(3);
  bitset.erase(200);
  EXPECT_TRUE(bitset.empty());
  bitset.insert(64);
  EXPECT_THAT(CollectSetBits(bitset), ElementsAre(64));
}

TEST(EntryBitsetTest, ResizeZeroedInsertReservedRangeAndMoveSemantics) {
  EntryBitset empty_bs;
  empty_bs.reserve(128);
  empty_bs.clear();
  empty_bs.InsertRange(10, 10);
  std::vector<size_t> out;
  empty_bs.ForEachSetBitInRange(0, 64, [&](size_t idx) { out.push_back(idx); });
  EXPECT_THAT(out, IsEmpty());

  // ResizeZeroed + InsertReserved across word boundaries with duplicates, plus
  // grow-only no-op when called with a smaller or equal size.
  EntryBitset reserved;
  reserved.ResizeZeroed(256);
  reserved.InsertReserved(5);
  reserved.InsertReserved(70);
  reserved.InsertReserved(70);
  reserved.InsertReserved(130);
  reserved.ResizeZeroed(64);
  reserved.ResizeZeroed(256);
  EXPECT_EQ(reserved.size(), 3u);
  EXPECT_THAT(CollectSetBits(reserved), ElementsAre(5, 70, 130));
  std::vector<size_t> range_bits;
  reserved.ForEachSetBitInRange(
      6, 131, [&range_bits](size_t idx) { range_bits.push_back(idx); });
  EXPECT_THAT(range_bits, ElementsAre(70, 130));
  // Inverted/empty range, range past dirty words, and 64-aligned end boundary.
  range_bits.clear();
  reserved.ForEachSetBitInRange(
      10, 10, [&range_bits](size_t idx) { range_bits.push_back(idx); });
  reserved.ForEachSetBitInRange(
      20, 10, [&range_bits](size_t idx) { range_bits.push_back(idx); });
  reserved.ForEachSetBitInRange(
      1000, 1200, [&range_bits](size_t idx) { range_bits.push_back(idx); });
  EXPECT_THAT(range_bits, IsEmpty());
  reserved.ForEachSetBitInRange(
      64, 192, [&range_bits](size_t idx) { range_bits.push_back(idx); });
  EXPECT_THAT(range_bits, ElementsAre(70u, 130u));

  // Multi-word and single-word InsertRange: grows words_, covers non-zero and
  // zero end%64, partial + full inner words, and re-inserting over set words.
  EntryBitset bs;
  bs.InsertRange(5, 20);  // Single-word InsertRange.
  EXPECT_EQ(bs.size(), 15u);
  bs.InsertRange(5, 20);  // Re-insert single-word no-op.
  EXPECT_EQ(bs.size(), 15u);
  bs.clear();
  bs.InsertRange(60, 192);
  EXPECT_EQ(bs.size(), 132u);
  bs.InsertRange(60, 192);  // Re-insert over already-set words.
  EXPECT_EQ(bs.size(), 132u);
  bs.InsertRange(190, 260);  // end % 64 != 0.
  EXPECT_EQ(bs.size(), 200u);
  bs.ForEachSetBitInRange(0, 60, [&](size_t idx) { out.push_back(idx); });
  EXPECT_THAT(out, IsEmpty());

  EntryBitset sparse_bs;
  sparse_bs.insert(5);
  sparse_bs.insert(195);
  sparse_bs.ForEachSetBitInRange(0, 200,
                                 [&](size_t idx) { out.push_back(idx); });
  EXPECT_THAT(out, ElementsAre(5u, 195u));

  // Inserting a lower word after a higher word preserves higher words and
  // dirty-word upper bound.
  EntryBitset reverse_order;
  reverse_order.insert(200);
  reverse_order.insert(5);
  EXPECT_TRUE(reverse_order.contains(200));
  EXPECT_THAT(CollectSetBits(reverse_order), ElementsAre(5, 200));
  reverse_order.release();
  reverse_order.insert(5);
  EXPECT_THAT(CollectSetBits(reverse_order), ElementsAre(5));

  // Inverted range, partial inner-word InsertRange, high-then-low InsertRange,
  // and ForEachSetBitInRange(0, 0) on non-empty bitset.
  EntryBitset range_edge;
  range_edge.InsertRange(64, 64);
  range_edge.InsertRange(20, 10);
  EXPECT_TRUE(range_edge.empty());
  range_edge.InsertRange(200, 260);
  range_edge.InsertRange(5, 20);
  EXPECT_EQ(range_edge.size(), 75u);
  EXPECT_TRUE(range_edge.contains(259));
  EXPECT_TRUE(range_edge.contains(5));
  EXPECT_EQ(CollectSetBits(range_edge).size(), 75u);
  EntryBitset partial_inner;
  partial_inner.insert(70);
  partial_inner.insert(100);
  partial_inner.InsertRange(0, 200);  // Inner word 1 already has 2 bits set.
  EXPECT_EQ(partial_inner.size(), 200u);
  std::vector<size_t> zero_range;
  partial_inner.ForEachSetBitInRange(
      0, 0, [&zero_range](size_t idx) { zero_range.push_back(idx); });
  EXPECT_THAT(zero_range, IsEmpty());

  // Move construction, move assignment, and self-move assignment.
  EntryBitset a;
  a.insert(5);
  a.insert(250);
  EntryBitset moved_ctor = MoveConstruct(a);
  EXPECT_TRUE(a.empty());
  EXPECT_EQ(a.size(), 0u);
  a.clear();
  EXPECT_THAT(CollectSetBits(a), IsEmpty());
  EXPECT_THAT(CollectSetBits(moved_ctor), ElementsAre(5, 250));

  EntryBitset moved_assign;
  MoveAssign(moved_assign, moved_ctor);
  EXPECT_TRUE(moved_ctor.empty());
  moved_ctor.clear();
  MoveAssign(moved_assign, moved_assign);
  EXPECT_THAT(CollectSetBits(moved_assign), ElementsAre(5, 250));
  moved_assign.release();
  EXPECT_TRUE(moved_assign.empty());
  EXPECT_TRUE(moved_assign.words().empty());
}

TEST(IndexRunsTest, TruncateFromBoundaryEqualityAndReleaseBehaveCorrectly) {
  IndexRuns runs;
  EXPECT_TRUE(runs.empty());
  runs.Append(2, 10);
  runs.Append(3, 10);
  runs.Append(4, 10);
  runs.Append(8, 20);
  EXPECT_GT(runs.AllocatedBytes(), 0u);

  IndexRuns copy = runs;
  EXPECT_EQ(runs, copy);

  // Interior cut trims [2, 5) to [2, 4) and pops [8, 9).
  runs.TruncateFrom(4);
  EXPECT_NE(runs, copy);
  EXPECT_EQ(runs.Find(1), std::nullopt);
  EXPECT_EQ(runs.Find(2), 10u);
  EXPECT_EQ(runs.Find(3), 10u);
  EXPECT_EQ(runs.Find(4), std::nullopt);
  EXPECT_EQ(runs.Find(8), std::nullopt);

  // No-op cut at uint32_t::max.
  runs.TruncateFrom(std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(runs.runs().size(), 1u);

  runs.clear();
  EXPECT_TRUE(runs.empty());
  runs.release();
  EXPECT_EQ(runs.AllocatedBytes(), 0u);

  // Boundary & equality checks.
  IndexRuns ir;
  ir.Append(2, 10);
  ir.Append(3, 20);  // Adjacent index, distinct value -> new run.
  ir.Append(3, 20);  // Non-increasing -> no-op.
  ir.Append(std::numeric_limits<uint32_t>::max(), 30);  // OOB -> no-op.
  ir.TruncateFrom(10);  // Past last run end -> no-op.
  EXPECT_EQ(ir.runs().size(), 2u);
  EXPECT_NE((IndexRuns::Run{.begin = 0, .end = 1, .value = 1}),
            (IndexRuns::Run{.begin = 1, .end = 1, .value = 1}));
  EXPECT_NE((IndexRuns::Run{.begin = 0, .end = 1, .value = 1}),
            (IndexRuns::Run{.begin = 0, .end = 2, .value = 1}));
  EXPECT_NE((IndexRuns::Run{.begin = 0, .end = 1, .value = 1}),
            (IndexRuns::Run{.begin = 0, .end = 1, .value = 2}));
}

TEST(RunsEdgeCasesTest, ShiftOverflowOverlapRemapTruncateAndSelfAliasing) {
  constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();

  GroupIdRuns group_runs;
  group_runs.AppendRange(0, 4, 10);
  group_runs.AppendShiftedRuns(group_runs, /*shift=*/4);
  EXPECT_THAT(group_runs.runs(), ElementsAre(GroupIdRuns::Run{
                                     .begin = 0, .end = 8, .group_id = 10}));
  // Huge shift > UINT32_MAX is a safe no-op.
  group_runs.AppendShiftedRuns(group_runs, std::numeric_limits<size_t>::max());
  EXPECT_EQ(group_runs.runs().size(), 1u);

  GroupIdRuns g_src;
  g_src.AppendRange(0, 5, 10);
  g_src.AppendRange(10, 20, 20);
  GroupIdRuns g_dst;
  g_dst.AppendRange(0, 12, 1);
  // Shift=8 makes [0,5)->[8,13) overlap existing [0,12) (skipped) while
  // [10,20)->[18,28) appends cleanly.
  g_dst.AppendShiftedRuns(g_src, /*shift=*/8);
  EXPECT_THAT(
      g_dst.runs(),
      ElementsAre(GroupIdRuns::Run{.begin = 0, .end = 12, .group_id = 1},
                  GroupIdRuns::Run{.begin = 18, .end = 28, .group_id = 20}));
  // Shift causing shifted_end == UINT32_MAX is accepted; > UINT32_MAX skipped.
  GroupIdRuns exact_end_src;
  exact_end_src.AppendRange(0, 5, 42);
  GroupIdRuns exact_end_dst;
  exact_end_dst.AppendShiftedRuns(exact_end_src,
                                  static_cast<size_t>(kMaxU32) - 5u);
  EXPECT_THAT(exact_end_dst.runs(),
              ElementsAre(GroupIdRuns::Run{
                  .begin = kMaxU32 - 5u, .end = kMaxU32, .group_id = 42}));
  g_dst.AppendShiftedRuns(g_src, static_cast<size_t>(kMaxU32) - 10);
  EXPECT_EQ(g_dst.runs().size(), 3u);

  IndexRuns idx_runs;
  idx_runs.AppendRange(0, 3, 5);
  idx_runs.AppendShiftedRuns(idx_runs, /*shift=*/3);
  EXPECT_THAT(idx_runs.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 6, .value = 5}));
  idx_runs.AppendRemappedShiftedRuns(idx_runs, /*shift=*/10,
                                     [](uint32_t v) { return v + 1; });
  EXPECT_THAT(idx_runs.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 6, .value = 5},
                          IndexRuns::Run{.begin = 10, .end = 16, .value = 6}));
  EXPECT_EQ(idx_runs.Find(10), 6u);
  EXPECT_EQ(idx_runs.Find(15), 6u);

  IndexRuns idx_src;
  idx_src.AppendRange(5, 5, 1);  // Invalid empty range.
  idx_src.AppendRange(0, 4, 0);  // Value 0 ignored.
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    idx_src.AppendRange(static_cast<size_t>(kMaxU32) + 1,
                        static_cast<size_t>(kMaxU32) + 5, 1);  // Overflow.
  }
  idx_src.AppendRange(0, 4, 2);
  idx_src.AppendRange(4, 8, 2);  // Coalesce.
  idx_src.AppendRange(2, 6, 3);  // Non-monotonic overlap ignored.
  idx_src.AppendRange(10, 15, 3);
  EXPECT_THAT(idx_src.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 8, .value = 2},
                          IndexRuns::Run{.begin = 10, .end = 15, .value = 3}));

  IndexRuns idx_dst;
  idx_dst.AppendRange(0, 10, 9);
  // Overlap [0,8)+5=[5,13) skipped; [10,15)+5=[15,20) kept.
  idx_dst.AppendShiftedRuns(idx_src, /*shift=*/5);
  // Overflowing shift skips [10,15), keeps [0,8) if fits.
  idx_dst.AppendShiftedRuns(idx_src, static_cast<size_t>(kMaxU32) - 10);
  EXPECT_EQ(idx_dst.runs().size(), 3u);

  // AppendRemappedShiftedRuns: map to 0, coalesce, non-coalesce, overlap,
  // overflow, and huge shift.
  IndexRuns remapped;
  remapped.AppendRange(0, 8, 7);
  remapped.AppendRemappedShiftedRuns(
      idx_src, /*shift=*/8, [](uint32_t v) { return v == 2 ? 7u : 0u; });
  EXPECT_THAT(remapped.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 16, .value = 7}));
  remapped.AppendRemappedShiftedRuns(idx_src, /*shift=*/10,
                                     [](uint32_t v) { return v + 10u; });
  remapped.AppendRemappedShiftedRuns(idx_src, static_cast<size_t>(kMaxU32) - 10,
                                     [](uint32_t v) { return v + 20u; });
  remapped.AppendRemappedShiftedRuns(idx_src,
                                     std::numeric_limits<size_t>::max(),
                                     [](uint32_t v) { return v; });
  EXPECT_EQ(remapped.Find(24), 13u);

  // TruncateFrom mid-run and popping tail runs.
  idx_src.TruncateFrom(12);
  EXPECT_THAT(idx_src.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 8, .value = 2},
                          IndexRuns::Run{.begin = 10, .end = 12, .value = 3}));
  idx_src.TruncateFrom(5);
  EXPECT_THAT(idx_src.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 5, .value = 2}));
  idx_src.TruncateFrom(0);
  EXPECT_TRUE(idx_src.empty());

  // Empty source, exact UINT32_MAX shift, and contiguous run with distinct
  // value (must not coalesce).
  GroupIdRuns empty_group_src;
  GroupIdRuns group_target;
  group_target.AppendRange(0, 3, 10);
  group_target.AppendShiftedRuns(empty_group_src, /*shift=*/5);
  group_target.AppendShiftedRuns(group_target, kMaxU32);
  GroupIdRuns distinct_val_src;
  distinct_val_src.AppendRange(0, 2, 20);
  group_target.AppendShiftedRuns(distinct_val_src, /*shift=*/3);
  EXPECT_THAT(
      group_target.runs(),
      ElementsAre(GroupIdRuns::Run{.begin = 0, .end = 3, .group_id = 10},
                  GroupIdRuns::Run{.begin = 3, .end = 5, .group_id = 20}));
  group_target.TruncateFrom(3);
  EXPECT_GE(group_target.AllocatedBytes(), 2u * sizeof(GroupIdRuns::Run));
  group_target.shrink_to_fit();
  EXPECT_EQ(group_target.AllocatedBytes(), sizeof(GroupIdRuns::Run));
  EXPECT_THAT(group_target.runs(), ElementsAre(GroupIdRuns::Run{
                                       .begin = 0, .end = 3, .group_id = 10}));

  IndexRuns empty_idx_src;
  IndexRuns idx_target;
  idx_target.AppendRange(0, 3, 10);
  idx_target.AppendShiftedRuns(empty_idx_src, /*shift=*/5);
  idx_target.AppendShiftedRuns(idx_target, kMaxU32);
  IndexRuns distinct_idx_src;
  distinct_idx_src.AppendRange(0, 2, 20);
  idx_target.AppendShiftedRuns(distinct_idx_src, /*shift=*/3);
  EXPECT_THAT(idx_target.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 3, .value = 10},
                          IndexRuns::Run{.begin = 3, .end = 5, .value = 20}));
  idx_target.TruncateFrom(3);
  EXPECT_GE(idx_target.AllocatedBytes(), 2u * sizeof(IndexRuns::Run));
  idx_target.shrink_to_fit();
  EXPECT_EQ(idx_target.AllocatedBytes(), sizeof(IndexRuns::Run));
  EXPECT_THAT(idx_target.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 3, .value = 10}));

  // Self-aliasing coalescing regression: coalescing an earlier shifted run
  // into `runs_.back()` must not mutate the final unread source run.
  GroupIdRuns self_group;
  self_group.AppendRange(0, 1, 10);
  self_group.AppendRange(2, 3, 10);
  GroupIdRuns expected_group = self_group;
  const GroupIdRuns group_copy = self_group;
  expected_group.AppendShiftedRuns(group_copy, /*shift=*/3);
  self_group.AppendShiftedRuns(self_group, /*shift=*/3);
  EXPECT_EQ(self_group, expected_group);
  EXPECT_THAT(
      self_group.runs(),
      ElementsAre(GroupIdRuns::Run{.begin = 0, .end = 1, .group_id = 10},
                  GroupIdRuns::Run{.begin = 2, .end = 4, .group_id = 10},
                  GroupIdRuns::Run{.begin = 5, .end = 6, .group_id = 10}));

  IndexRuns self_idx;
  self_idx.AppendRange(0, 1, 10);
  self_idx.AppendRange(1, 2, 20);
  self_idx.AppendRange(2, 3, 10);
  IndexRuns expected_idx = self_idx;
  const IndexRuns idx_copy = self_idx;
  const auto remap = [](uint32_t v) { return v == 20u ? 30u : v; };
  expected_idx.AppendRemappedShiftedRuns(idx_copy, /*shift=*/3, remap);
  self_idx.AppendRemappedShiftedRuns(self_idx, /*shift=*/3, remap);
  EXPECT_EQ(self_idx, expected_idx);
  EXPECT_THAT(self_idx.runs(),
              ElementsAre(IndexRuns::Run{.begin = 0, .end = 1, .value = 10},
                          IndexRuns::Run{.begin = 1, .end = 2, .value = 20},
                          IndexRuns::Run{.begin = 2, .end = 4, .value = 10},
                          IndexRuns::Run{.begin = 4, .end = 5, .value = 30},
                          IndexRuns::Run{.begin = 5, .end = 6, .value = 10}));
}

TEST(CompactionRankDirectoryTest,
     HandlesEmptyAlignedEndpointsWithoutSentinelAndShortBitsets) {
  // Empty rank directory always returns 0 without reading words.
  EXPECT_EQ(CompactionRankDirectory::RankOf({}, {}, 0), 0u);
  const std::vector<uint64_t> one_word = {0xFFULL};
  EXPECT_EQ(CompactionRankDirectory::RankOf(one_word, {}, 5), 0u);

  // Aligned 512-bit endpoint (8 words) with and without a trailing sentinel.
  EntryBitset aligned;
  aligned.ResizeZeroed(512);
  aligned.insert(0);
  aligned.insert(63);
  aligned.insert(255);
  aligned.insert(511);
  const std::vector<uint32_t> no_sentinel = CompactionRankDirectory::Build(
      aligned.words(), /*num_words=*/8,
      CompactionRankDirectory::TotalSentinel::kOmit);
  const std::vector<uint32_t> with_sentinel = CompactionRankDirectory::Build(
      aligned.words(), /*num_words=*/8,
      CompactionRankDirectory::TotalSentinel::kInclude);
  EXPECT_EQ(no_sentinel.size(), 1u);
  EXPECT_EQ(with_sentinel.size(), 2u);
  EXPECT_EQ(CompactionRankDirectory::RankOf(aligned.words(), no_sentinel, 512),
            4u);
  EXPECT_EQ(
      CompactionRankDirectory::RankOf(aligned.words(), with_sentinel, 512), 4u);
  // Unaligned query past words.size() * 64 clamps safely without OOB reads.
  EXPECT_EQ(CompactionRankDirectory::RankOf(aligned.words(), no_sentinel, 515),
            4u);
  EXPECT_EQ(
      CompactionRankDirectory::RankOf(aligned.words(), with_sentinel, 515), 4u);

  // Lazily grown bitset whose `words().size() < num_words` across superblocks.
  EntryBitset lazy;
  lazy.insert(3);
  lazy.insert(70);  // Only 2 words allocated for a 16-word (1024-bit) domain.
  ASSERT_EQ(lazy.words().size(), 2u);
  const std::vector<uint32_t> lazy_dir =
      CompactionRankDirectory::Build(lazy.words(), /*num_words=*/16);
  for (size_t i = 0; i <= 1024; ++i) {
    const uint32_t expected = (i > 3 ? 1u : 0u) + (i > 70 ? 1u : 0u);
    EXPECT_EQ(CompactionRankDirectory::RankOf(lazy.words(), lazy_dir, i),
              expected)
        << "i=" << i;
  }
}

TEST(CompactionRankDirectoryTest, RankParityAcrossMultipleSuperblocks) {
  EntryBitset kept;
  constexpr size_t kN = 1600;
  kept.ResizeZeroed(kN);
  std::vector<uint32_t> expected_ranks(kN, 0);
  uint32_t running = 0;
  for (size_t i = 0; i < kN; ++i) {
    expected_ranks[i] = running;
    if (i % 7 == 0 || i == 511 || i == 512 || i == 1024 || i == 1599) {
      kept.insert(static_cast<int>(i));
      ++running;
    }
  }
  const size_t num_words = CeilDivPow2<6>(kN);
  const std::vector<uint32_t> rank_dir = CompactionRankDirectory::Build(
      kept.words(), num_words,
      CompactionRankDirectory::TotalSentinel::kInclude);
  EXPECT_EQ(rank_dir.back(), running);
  for (size_t i = 0; i < kN; ++i) {
    EXPECT_EQ(CompactionRankDirectory::RankOf(kept.words(), rank_dir, i),
              expected_ranks[i])
        << "i=" << i;
  }
}

TEST(PagedPodArrayTest, PageBoundariesAppendSpanAndShrinkToFitExactTail) {
  PagedPodArray<uint32_t, 16> arr;
  EXPECT_TRUE(arr.empty());
  EXPECT_EQ(arr.size(), 0u);
  EXPECT_EQ(arr.AllocatedBytes(), 0u);

  std::vector<uint32_t> chunk(65535);
  for (size_t i = 0; i < chunk.size(); ++i) {
    chunk[i] = static_cast<uint32_t>(i * 3 + 1);
  }
  arr.AppendSpan(chunk);
  EXPECT_EQ(arr.size(), 65535u);
  EXPECT_EQ(arr[0], 1u);
  EXPECT_EQ(arr[65534], static_cast<uint32_t>(65534 * 3 + 1));

  // Cross 65,536 boundary and 131,072 boundary via push_back + AppendSpan.
  arr.push_back(999999u);
  EXPECT_EQ(arr.size(), 65536u);
  EXPECT_EQ(arr[65535], 999999u);

  std::vector<uint32_t> chunk2(65537);
  for (size_t i = 0; i < chunk2.size(); ++i) {
    chunk2[i] = static_cast<uint32_t>(1000000 + i);
  }
  arr.AppendSpan(chunk2);
  ASSERT_EQ(arr.size(), 131073u);
  EXPECT_EQ(arr[65536], 1000000u);
  EXPECT_EQ(arr[131071], 1065535u);
  EXPECT_EQ(arr[131072], 1065536u);

  const size_t unshrunk_bytes = arr.AllocatedBytes();
  // Geometric tail growth allocates 64 slots (not a full 65,536-slot page) for
  // the 1-element 3rd page.
  EXPECT_GE(unshrunk_bytes, (2u * 65536u + 64u) * sizeof(uint32_t));
  EXPECT_LE(unshrunk_bytes, (2u * 65536u + 128u) * sizeof(uint32_t));

  arr.shrink_to_fit();
  const size_t shrunk_bytes = arr.AllocatedBytes();
  // Tail page shrinks from 64 elements down to 1 exact element.
  const uint32_t* const pre_shrink_tail = arr.PageData(2);
  EXPECT_LT(shrunk_bytes, unshrunk_bytes);
  EXPECT_LE(shrunk_bytes, (2u * 65536u + 16u) * sizeof(uint32_t));
  EXPECT_EQ(arr[131072], 1065536u);
  EXPECT_EQ(arr.capacity(), 2u * 65536u + 1u);

  // Copy and equality across shrunk pages preserve capacity & reserved_size.
  const PagedPodArray<uint32_t, 16> copy = arr;
  EXPECT_EQ(copy, arr);
  EXPECT_EQ(copy.capacity(), arr.capacity());
  EXPECT_EQ(copy.reserved_size(), arr.size());
  EXPECT_EQ(copy.AllocatedBytes(), arr.AllocatedBytes());
  // Overwriting a non-empty array with an empty copy releases pages cleanly.
  PagedPodArray<uint32_t, 16> overwrite_empty = arr;
  const PagedPodArray<uint32_t, 16> empty_arr;
  overwrite_empty = empty_arr;
  EXPECT_TRUE(overwrite_empty.empty());
  EXPECT_EQ(overwrite_empty.num_pages(), 0u);
  EXPECT_EQ(overwrite_empty.AllocatedBytes(), 0u);
  // Initializer-list assignment clears existing entries before appending.
  PagedPodArray<uint32_t, 4> init_assign = {1u, 2u, 3u, 4u};
  init_assign = {10u, 20u};
  ASSERT_EQ(init_assign.size(), 2u);
  EXPECT_EQ(init_assign[0], 10u);
  EXPECT_EQ(init_assign[1], 20u);
  EXPECT_NE(pre_shrink_tail, nullptr);

  // Verify geometric tail growth across 64 -> 256 -> 1024 boundaries.
  for (uint32_t v = 0; v < 300; ++v) {
    arr.push_back(2000000u + v);
  }
  EXPECT_EQ(arr.size(), 131373u);
  EXPECT_EQ(arr[131072], 1065536u);
  EXPECT_EQ(arr[131372], 2000299u);
  EXPECT_LE(arr.AllocatedBytes(), (2u * 65536u + 1088u) * sizeof(uint32_t));
}

TEST(PagedPodArrayTest, SelfAliasingMoveAndNullPageCopyAreMemorySafe) {
  PagedPodArray<uint32_t, 16> arr;
  // Fill to exact initial tail capacity (64) so the next push_back triggers
  // GrowTailPage (64 -> 256) while referencing arr.back().
  for (uint32_t i = 0; i < 64; ++i) {
    arr.push_back(i + 100u);
  }
  arr.push_back(arr.back());
  ASSERT_EQ(arr.size(), 65u);
  EXPECT_EQ(arr[64], 163u);

  // Resize across tail-page growth boundaries (256 -> 1024 -> 4096) with
  // fill_val aliasing an element inside the currently-growing tail page.
  arr.resize(2000, arr.back());
  ASSERT_EQ(arr.size(), 2000u);
  EXPECT_EQ(arr[64], 163u);
  EXPECT_EQ(arr[1999], 163u);

  // Move construction and move assignment reset moved-from size, capacity, and
  // reserved_size while transferring them to the destination.
  arr.reserve(3000);
  const size_t expected_cap = arr.capacity();
  PagedPodArray<uint32_t, 16> moved_ctor = MoveConstruct(arr);
  EXPECT_EQ(moved_ctor.size(), 2000u);
  EXPECT_EQ(moved_ctor.capacity(), expected_cap);
  EXPECT_EQ(moved_ctor.reserved_size(), 3000u);
  EXPECT_TRUE(arr.empty());
  EXPECT_EQ(arr.size(), 0u);
  EXPECT_EQ(arr.capacity(), 0u);
  EXPECT_EQ(arr.reserved_size(), 0u);
  EXPECT_EQ(arr.num_pages(), 0u);
  EXPECT_EQ(arr.AllocatedBytes(), 0u);

  PagedPodArray<uint32_t, 16> moved;
  MoveAssign(moved, moved_ctor);
  EXPECT_EQ(moved.size(), 2000u);
  EXPECT_EQ(moved.capacity(), expected_cap);
  EXPECT_EQ(moved.reserved_size(), 3000u);
  EXPECT_TRUE(moved_ctor.empty());
  EXPECT_EQ(moved_ctor.capacity(), 0u);
  EXPECT_EQ(moved_ctor.reserved_size(), 0u);
  EXPECT_EQ(moved_ctor.num_pages(), 0u);
  EXPECT_EQ(moved_ctor.AllocatedBytes(), 0u);
  // Non-empty release() resets size, capacity, and reserved_size to zero.
  moved.release();
  EXPECT_TRUE(moved.empty());
  EXPECT_EQ(moved.capacity(), 0u);
  EXPECT_EQ(moved.reserved_size(), 0u);
  EXPECT_EQ(moved.AllocatedBytes(), 0u);

  // Exact reserve == min_needed allocates exact tail capacity (not 64);
  // intra-page shrink preserves tail_page_cap_; shrink_to_fit reallocates tail.
  PagedPodArray<uint32_t, 16> exact_res;
  exact_res.reserve(10);
  const std::vector<uint32_t> ten(10, 4u);
  exact_res.AppendSpan(ten);
  EXPECT_EQ(exact_res.capacity(), 10u);
  exact_res.resize(5);
  EXPECT_EQ(exact_res.capacity(), 10u);
  const uint32_t* const before_exact_shrink = exact_res.PageData(0);
  exact_res.shrink_to_fit();
  EXPECT_NE(exact_res.PageData(0), before_exact_shrink);
  EXPECT_EQ(exact_res.capacity(), 5u);
  exact_res.clear();
  EXPECT_EQ(exact_res.num_pages(), 0u);
  EXPECT_EQ(exact_res.capacity(), 0u);
  EXPECT_EQ(exact_res.reserved_size(), 0u);
  EXPECT_EQ(exact_res.AllocatedBytes(), sizeof(void*));
  exact_res.push_back(77u);
  EXPECT_EQ(exact_res.size(), 1u);
  EXPECT_EQ(exact_res[0], 77u);

  // Full-page shrink_to_fit preserves tail page (tail_len == 0); copying a
  // multi-page array with shrunk tail page allocates full kPageSize for page 0
  // and exact tail_page_cap_ for the tail page.
  PagedPodArray<uint32_t, 4> full_page;
  full_page.resize(16, 42u);
  full_page.shrink_to_fit();
  EXPECT_EQ(full_page.capacity(), 16u);
  EXPECT_EQ(full_page[15], 42u);
  full_page.push_back(99u);
  full_page.shrink_to_fit();  // page 0 cap = 16, tail page 1 cap = 1.
  const PagedPodArray<uint32_t, 4> mp_copy = full_page;
  EXPECT_EQ(mp_copy, full_page);
  EXPECT_EQ(mp_copy.capacity(), 17u);

  // Prefix-equal arrays of different sizes compare unequal in both directions.
  const PagedPodArray<uint32_t, 4> pref_a = {1u, 2u, 3u};
  const PagedPodArray<uint32_t, 4> pref_b = {1u, 2u};
  EXPECT_NE(pref_a, pref_b);
  EXPECT_NE(pref_b, pref_a);

  // Over-aligned value type exercises aligned operator new[] / delete[].
  PagedPodArray<OverAlignedPod, 4> aligned_arr;
  for (uint64_t i = 0; i < 20; ++i) {
    aligned_arr.push_back(OverAlignedPod{.a = i, .b = i * 3});
  }
  EXPECT_EQ(reinterpret_cast<uintptr_t>(aligned_arr.PageData(0)) % 64u, 0u);
  EXPECT_EQ(aligned_arr[19].b, 57u);

  // Released pages stay null on copy without allocating uninitialized memory,
  // and copy preserves tail_page_cap_ instead of inflating to kPageSize.
  PagedPodArray<uint32_t, 16> lhs;
  EXPECT_EQ(lhs.capacity(), 0u);
  lhs.resize(100, 7u);
  const size_t bytes_before_shrink = lhs.AllocatedBytes();
  PagedPodArray<uint32_t, 16> rhs = lhs;
  EXPECT_EQ(lhs, rhs);
  EXPECT_EQ(rhs.capacity(), lhs.capacity());
  EXPECT_EQ(rhs.AllocatedBytes(), lhs.AllocatedBytes());
  lhs.shrink_to_fit();
  EXPECT_LT(lhs.AllocatedBytes(), bytes_before_shrink);
  lhs.ReleasePage(0);
  EXPECT_EQ(lhs.capacity(), 0u);
  EXPECT_NE(lhs, rhs);
  EXPECT_NE(rhs, lhs);
  const PagedPodArray<uint32_t, 16> copied_released = lhs;
  EXPECT_EQ(copied_released.size(), 100u);
  EXPECT_EQ(copied_released.PageData(0), nullptr);
  EXPECT_EQ(copied_released, lhs);
  lhs.shrink_to_fit();
  rhs.ReleasePage(0);
  EXPECT_EQ(lhs, rhs);

  // Releasing a non-tail page updates AllocatedBytes, and shrinking resize into
  // a released page zeroes tail_page_cap_ safely.
  PagedPodArray<uint32_t, 4> drained;
  drained.resize(20, 3u);
  const size_t full_bytes = drained.AllocatedBytes();
  drained.ReleasePage(0);
  EXPECT_EQ(drained.AllocatedBytes(), full_bytes - 16u * sizeof(uint32_t));
  drained.resize(10);
  EXPECT_EQ(drained.num_pages(), 1u);
  EXPECT_EQ(drained.capacity(), 0u);
  EXPECT_EQ(drained.AllocatedBytes(), full_bytes - 32u * sizeof(uint32_t));
  drained.shrink_to_fit();
  EXPECT_EQ(drained.capacity(), 0u);
  EXPECT_EQ(drained.AllocatedBytes(), sizeof(void*));

  // AppendSpan self-aliasing tail reallocation (single-page and cross-page),
  // empty span, logical size overflow guard, and non-aliasing lower/higher
  // addresses.
  PagedPodArray<uint32_t, 8> self_span;  // kPageSize = 256.
  self_span.reserve(200);
  for (uint32_t i = 0; i < 200; ++i) {
    self_span.push_back(i + 1u);
  }
  ASSERT_EQ(self_span.capacity(), 200u);
  self_span.AppendSpan(absl::MakeConstSpan(self_span.PageData(0), 200));
  ASSERT_EQ(self_span.size(), 400u);
  for (uint32_t i = 0; i < 200; ++i) {
    EXPECT_EQ(self_span[i], i + 1u);
    EXPECT_EQ(self_span[200 + i], i + 1u);
  }
  self_span.AppendSpan({});
  EXPECT_EQ(self_span.size(), 400u);
  // Synthetic huge span would overflow size_t; must be rejected as a no-op.
  const uint32_t dummy_elem = 42u;
  self_span.AppendSpan(absl::Span<const uint32_t>(
      &dummy_elem, std::numeric_limits<size_t>::max()));
  EXPECT_EQ(self_span.size(), 400u);

  // Exercise non-aliasing AppendSpan with source addresses both below and above
  // `pages_.back()` via 3-array pointer ordering (`lo < mid < hi` guarantees
  // both pointer comparisons evaluate false without relying on allocator or
  // ASLR layout).
  PagedPodArray<uint32_t, 4> addr_arrs[3];
  for (uint32_t i = 0; i < 3; ++i) {
    addr_arrs[i].push_back(10u + i);
  }
  PagedPodArray<uint32_t, 4>* ordered_arrs[3] = {&addr_arrs[0], &addr_arrs[1],
                                                 &addr_arrs[2]};
  const std::less<const uint32_t*> ptr_lt;
  std::sort(ordered_arrs, ordered_arrs + 3,
            [&](const PagedPodArray<uint32_t, 4>* a,
                const PagedPodArray<uint32_t, 4>* b) {
              return ptr_lt(a->PageData(0), b->PageData(0));
            });
  // `ordered_arrs[0]` < `ordered_arrs[1]` => `ptr_le(tail_begin, ptr)` false.
  ordered_arrs[1]->AppendSpan(
      absl::MakeConstSpan(ordered_arrs[0]->PageData(0), 1));
  EXPECT_EQ((*ordered_arrs[1])[1], (*ordered_arrs[0])[0]);
  // `ordered_arrs[2]` >= `ordered_arrs[0]` end => `ptr_le` true, `ptr_lt`
  // false.
  ordered_arrs[0]->AppendSpan(
      absl::MakeConstSpan(ordered_arrs[2]->PageData(0), 1));
  EXPECT_EQ((*ordered_arrs[0])[1], (*ordered_arrs[2])[0]);

  // PageBits == 0 (kPageSize = 1) and odd PageBits == 7 (kPageSize = 128) cover
  // clamp-before-multiply in RoundUpTailCap and NextTailCap.
  PagedPodArray<uint32_t, 0> unit_page;
  unit_page.push_back(11u);
  unit_page.push_back(22u);
  EXPECT_EQ(unit_page.num_pages(), 2u);
  EXPECT_EQ(unit_page[0], 11u);
  EXPECT_EQ(unit_page[1], 22u);

  PagedPodArray<uint32_t, 7> odd_page;  // kPageSize = 128, kPageSize / 4 = 32.
  for (uint32_t i = 0; i < 65; ++i) {
    odd_page.push_back(i);  // Grows 64 -> 128 via NextTailCap clamp.
  }
  EXPECT_EQ(odd_page.capacity(), 128u);
  EXPECT_EQ(odd_page[64], 64u);
  PagedPodArray<uint32_t, 7> odd_span;
  const std::vector<uint32_t> hundred(100, 5u);
  odd_span.AppendSpan(hundred);  // Allocates 128 via RoundUpTailCap clamp.
  EXPECT_EQ(odd_span.capacity(), 128u);
  EXPECT_EQ(odd_span[99], 5u);
}

struct UniqueRepCustomEq {
  uint32_t id = 0;
  uint32_t tag = 0;
  friend bool operator==(const UniqueRepCustomEq& a,
                         const UniqueRepCustomEq& b) {
    return a.id == b.id;
  }
};
static_assert(std::has_unique_object_representations_v<UniqueRepCustomEq>);

enum class CustomEqEnum : uint32_t { kA = 0, kB = 1, kAliasA = 2 };
bool operator==(CustomEqEnum a, CustomEqEnum b) {
  const auto normalize = [](CustomEqEnum v) {
    const uint32_t raw = static_cast<uint32_t>(v);
    return raw == static_cast<uint32_t>(CustomEqEnum::kAliasA)
               ? static_cast<uint32_t>(CustomEqEnum::kA)
               : raw;
  };
  return normalize(a) == normalize(b);
}
static_assert(std::has_unique_object_representations_v<CustomEqEnum>);

TEST(PagedPodArrayTest,
     EqualityHonorsCustomOperatorEqOnUniqueRepStructsAndEnums) {
  PagedPodArray<UniqueRepCustomEq, 4> sa = {
      {.id = 1, .tag = 10},
      {.id = 2, .tag = 20},
  };
  PagedPodArray<UniqueRepCustomEq, 4> sb = {
      {.id = 1, .tag = 99},
      {.id = 2, .tag = 88},
  };
  EXPECT_EQ(sa, sb);
  sb[1].id = 3;
  EXPECT_NE(sa, sb);

  PagedPodArray<CustomEqEnum, 4> ea = {CustomEqEnum::kA, CustomEqEnum::kB};
  PagedPodArray<CustomEqEnum, 4> eb = {CustomEqEnum::kAliasA, CustomEqEnum::kB};
  EXPECT_EQ(ea, eb);
  eb[0] = CustomEqEnum::kB;
  EXPECT_NE(ea, eb);
}

TEST(SparseSelfTimesTest,
     LosslessPicosecondRoundTripAcrossSparseDenseAndMultiBlock) {
  // Mode 0: Empty (M == 0) with prior heap capacity is reclaimed by Seal.
  SparseSelfTimes empty_st;
  empty_st.AppendPs(0, 1ULL);
  empty_st.clear();
  empty_st.Seal(10000);
  EXPECT_EQ(empty_st.AllocatedBytes(), 0u);
  EXPECT_EQ(empty_st.FindPs(0), std::nullopt);
  EXPECT_EQ(empty_st.Find(0), std::nullopt);

  // Mode 1: Sparse (0 < M < ceil(N / 28)).
  SparseSelfTimes sparse_st;
  sparse_st.AppendPs(5, 1ULL);
  sparse_st.AppendPs(70, 0xFFFFFFFEULL);
  sparse_st.AppendPs(140, 0xFFFFFFFFULL);
  sparse_st.AppendPs(200, 0x100000001ULL);
  sparse_st.AppendPs(300, 0x100000002ULL);
  sparse_st.AppendPs(400, 0x100000003ULL);
  sparse_st.AppendPs(900, 50'000'000'000ULL);
  // Sparse mode rejects UINT32_MAX and exact duplicate of last entry_index.
  EXPECT_EQ(sparse_st.AppendPs(std::numeric_limits<uint32_t>::max(), 42ULL),
            SparseSelfTimes::kNone);
  EXPECT_EQ(sparse_st.AppendPs(900, 42ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(sparse_st.size(), 7u);
  const size_t sparse_bytes_before_shrink = sparse_st.AllocatedBytes();
  sparse_st.shrink_to_fit();
  EXPECT_LT(sparse_st.AllocatedBytes(), sparse_bytes_before_shrink);
  EXPECT_EQ(sparse_st.AllocatedBytes(),
            sizeof(void*) + 7u * sizeof(SparseSelfTimes::SparseEntry) +
                5u * sizeof(SparseSelfTimes::OverflowEntry));
  // Unindexed FindPs past exact shrunk tail page catches `lo <= size_` under
  // ASan.
  EXPECT_EQ(sparse_st.FindPs(9999), std::nullopt);
  // Freshly-appended (un-shrunk) sparse table verifies sparse Seal() shrinks
  // both sparse_entries_ and overflow_ (capacity 8 -> 5).
  SparseSelfTimes sparse_seal_st;
  sparse_seal_st.AppendPs(5, 1ULL);
  sparse_seal_st.AppendPs(70, 0xFFFFFFFEULL);
  sparse_seal_st.AppendPs(140, 0xFFFFFFFFULL);
  sparse_seal_st.AppendPs(200, 0x100000001ULL);
  sparse_seal_st.AppendPs(300, 0x100000002ULL);
  sparse_seal_st.AppendPs(400, 0x100000003ULL);
  sparse_seal_st.AppendPs(900, 50'000'000'000ULL);
  sparse_seal_st.Seal(10000);
  EXPECT_EQ(sparse_seal_st.AllocatedBytes(),
            sizeof(void*) + 7u * sizeof(SparseSelfTimes::SparseEntry) +
                sizeof(uint32_t) + 5u * sizeof(SparseSelfTimes::OverflowEntry));
  sparse_seal_st.clear();
  sparse_seal_st.shrink_to_fit();
  EXPECT_EQ(sparse_seal_st.AllocatedBytes(), 0u);
  sparse_st.Seal(10000);
  EXPECT_EQ(sparse_st.FindPs(4), std::nullopt);
  EXPECT_EQ(sparse_st.FindPs(5), 1ULL);
  EXPECT_EQ(sparse_st.FindPs(70), 0xFFFFFFFEULL);
  EXPECT_EQ(sparse_st.FindPs(140), 0xFFFFFFFFULL);
  EXPECT_EQ(sparse_st.FindPs(900), 50'000'000'000ULL);
  EXPECT_THAT(sparse_st.Find(900), Optional(DoubleEq(50'000.0)));
  EXPECT_EQ(sparse_st.FindPs(901), std::nullopt);
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    // 2^32 + 5 must not truncate to 5 and match entry 5.
    EXPECT_EQ(
        sparse_st.FindPs(
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 6u),
        std::nullopt);
  }

  // Sealed sparse mode allows further monotonic appends (clearing block dir).
  sparse_st.shrink_to_fit();
  EXPECT_NE(sparse_st.AppendPs(2000, 300ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(sparse_st.FindPs(2000), 300ULL);

  // Mode 2: Dense rank-popcount (M >= ceil(N / 28)), with > 1024 entries to
  // exercise multi-chunk Seal conversion.
  SparseSelfTimes dense_st;
  constexpr size_t kTotal = 3500;
  for (size_t idx = 0; idx < kTotal; idx += 3) {
    uint64_t val_ps = idx * 17ULL + 1ULL;
    if (idx == 3) val_ps = 1ULL;
    if (idx == 6) val_ps = 0xFFFFFFFEULL;
    if (idx == 9) val_ps = 0xFFFFFFFFULL;
    if (idx == 12) val_ps = 50'000'000'000ULL;
    if (idx == 15) val_ps = 50'000'000'001ULL;
    if (idx == 18) val_ps = 50'000'000'002ULL;
    if (idx == 21) val_ps = 50'000'000'003ULL;
    dense_st.AppendPs(idx, val_ps);
  }
  // Verify dense Seal() directly on a freshly-appended (un-shrunk) table
  // shrinks overflow_ (capacity 8 -> 5) and frees sparse_entries_.
  SparseSelfTimes dense_fresh;
  for (size_t idx = 0; idx < 28; idx += 2) {
    dense_fresh.AppendPs(idx, idx < 10 ? (0x100000000ULL + idx) : (idx + 1ULL));
  }
  dense_fresh.Seal(28);
  EXPECT_EQ(dense_fresh.AllocatedBytes(),
            CeilDivPow2<6>(28) * sizeof(uint64_t) +
                CeilDivPow2<9>(28) * sizeof(uint32_t) + sizeof(void*) +
                14u * sizeof(uint32_t) +
                5u * sizeof(SparseSelfTimes::OverflowEntry));
  // Seal sparse first so block_max_entry_ is non-empty before converting to
  // dense mode (proves block_max_entry_ and sparse_entries_ are freed).
  dense_st.Seal(0);
  dense_st.Seal(kTotal);
  const size_t exact_dense_bytes = CeilDivPow2<6>(kTotal) * sizeof(uint64_t) +
                                   CeilDivPow2<9>(kTotal) * sizeof(uint32_t) +
                                   sizeof(void*) +
                                   dense_st.size() * sizeof(uint32_t) +
                                   5u * sizeof(SparseSelfTimes::OverflowEntry);
  EXPECT_EQ(dense_st.AllocatedBytes(), exact_dense_bytes);
  // Dense mode uses ~4 B/parent + 1 bit/event, strictly < 6 B/parent.
  EXPECT_LT(dense_st.AllocatedBytes(), dense_st.size() * 6u);
  dense_st.Seal(kTotal);  // Re-sealing already-dense table is idempotent.
  dense_st.shrink_to_fit();
  // Appending to a sealed dense table is a safe no-op returning kNone.
  const size_t sealed_bytes = dense_st.AllocatedBytes();
  EXPECT_EQ(dense_st.AppendPs(kTotal + 10, 42ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(dense_st.AppendPs(std::numeric_limits<uint32_t>::max(), 42ULL),
            SparseSelfTimes::kNone);
  EXPECT_EQ(dense_st.AllocatedBytes(), sealed_bytes);
  // Exact word boundary `presence_words_.size() * 64` must not read OOB.
  EXPECT_EQ(dense_st.FindPs(CeilDivPow2<6>(kTotal) * 64u), std::nullopt);
  EXPECT_EQ(dense_st.FindPs(10000), std::nullopt);
  EXPECT_EQ(dense_st.FindPs(std::numeric_limits<uint32_t>::max()),
            std::nullopt);
  for (size_t idx = 0; idx < kTotal; ++idx) {
    if (idx % 3 != 0) {
      EXPECT_EQ(dense_st.FindPs(idx), std::nullopt);
      continue;
    }
    uint64_t expected_ps = idx * 17ULL + 1ULL;
    if (idx == 3) expected_ps = 1ULL;
    if (idx == 6) expected_ps = 0xFFFFFFFEULL;
    if (idx == 9) expected_ps = 0xFFFFFFFFULL;
    if (idx == 12) expected_ps = 50'000'000'000ULL;
    if (idx == 15) expected_ps = 50'000'000'001ULL;
    if (idx == 18) expected_ps = 50'000'000'002ULL;
    if (idx == 21) expected_ps = 50'000'000'003ULL;
    EXPECT_EQ(dense_st.FindPs(idx), expected_ps);
  }
  // Reuse after dense clear() + shrink_to_fit() and dense release() confirms
  // all buffers (presence_words_, rank_l1_, dense_inline_self_ps_, overflow_)
  // are cleared and reclaimed.
  SparseSelfTimes dense_reuse = dense_st;
  dense_reuse.clear();
  EXPECT_TRUE(dense_reuse.empty());
  dense_reuse.shrink_to_fit();
  EXPECT_EQ(dense_reuse.AllocatedBytes(), 0u);
  // Also test clear() WITHOUT shrink_to_fit() followed by re-sealing into a
  // smaller dense table: verifies presence_words_.shrink_to_fit() reclaims
  // prior 55-word capacity down to 1 word and clears old overflow key 12.
  SparseSelfTimes dense_reuse_noshrink = dense_st;
  dense_reuse_noshrink.clear();
  EXPECT_NE(dense_reuse_noshrink.AppendPs(1, 77ULL), SparseSelfTimes::kNone);
  EXPECT_NE(dense_reuse_noshrink.AppendPs(12, 99'000'000'000ULL),
            SparseSelfTimes::kNone);
  dense_reuse_noshrink.Seal(20);  // Dense again (1 presence word, 1 L1 word).
  EXPECT_EQ(dense_reuse_noshrink.FindPs(1), 77ULL);
  EXPECT_EQ(dense_reuse_noshrink.FindPs(12), 99'000'000'000ULL);
  EXPECT_EQ(dense_reuse_noshrink.AllocatedBytes(),
            sizeof(uint64_t) + sizeof(uint32_t) + sizeof(void*) +
                2u * sizeof(uint32_t) + sizeof(SparseSelfTimes::OverflowEntry));
  dense_reuse_noshrink.release();
  EXPECT_EQ(dense_reuse_noshrink.AllocatedBytes(), 0u);
  EXPECT_NE(dense_reuse_noshrink.AppendPs(2, 88ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(dense_reuse_noshrink.FindPs(2), 88ULL);

  // Clearing a multi-page (>65,536 entry) dense table and re-sealing into a
  // 1-page dense table verifies dense_inline_self_ps_.shrink_to_fit() shrinks
  // outer pages_.capacity() back down to 1 pointer.
  SparseSelfTimes dense_mp_reuse =
      MakeSealedDenseSelfTimes(/*count=*/65540 * 2, /*with_overflow=*/false);
  dense_mp_reuse.clear();
  dense_mp_reuse.AppendPs(0, 123ULL);
  dense_mp_reuse.Seal(10);
  EXPECT_EQ(
      dense_mp_reuse.AllocatedBytes(),
      sizeof(uint64_t) + sizeof(uint32_t) + sizeof(void*) + sizeof(uint32_t));

  // Clearing a dense-sealed table and re-sealing into sparse mode must release
  // inactive dense buffers (`presence_words_`, `rank_l1_`, and
  // `dense_inline_self_ps_`).
  SparseSelfTimes dense_to_sparse =
      MakeSealedDenseSelfTimes(/*count=*/4096, /*with_overflow=*/false);
  dense_to_sparse.clear();
  dense_to_sparse.AppendPs(5, 321ULL);
  dense_to_sparse.Seal(1000);
  EXPECT_EQ(dense_to_sparse.FindPs(5), 321ULL);
  EXPECT_EQ(dense_to_sparse.FindPs(0), std::nullopt);
  EXPECT_EQ(
      dense_to_sparse.AllocatedBytes(),
      sizeof(void*) + sizeof(SparseSelfTimes::SparseEntry) + sizeof(uint32_t));

  // Exercise multi-page (>65,536 records) sparse storage, sealing, and
  // release().
  SparseSelfTimes multi_page;
  constexpr size_t kBlockBoundary = 65536;
  constexpr size_t kTotalRecords = kBlockBoundary + 3;
  for (size_t i = 0; i < kTotalRecords; ++i) {
    multi_page.AppendPs(i * 2, (100ULL + i) * 1'000'000ULL);
  }
  EXPECT_EQ(multi_page.size(), kTotalRecords);
  EXPECT_GT(multi_page.AllocatedBytes(), kTotalRecords * 8u);
  const size_t boundary_entry = kBlockBoundary * 2;
  EXPECT_THAT(multi_page.Find(boundary_entry),
              Optional(DoubleEq(100.0 + static_cast<double>(kBlockBoundary))));
  EXPECT_EQ(multi_page.Find(boundary_entry + 1), std::nullopt);
  // Unindexed FindPs past last entry exercises `lo == size_`.
  EXPECT_EQ(multi_page.FindPs(kTotalRecords * 2 + 10), std::nullopt);
  EXPECT_EQ(multi_page.AppendPs(boundary_entry, 1ULL), SparseSelfTimes::kNone);

  // Seal(0) and Seal(kTotalRecords * 30) keep sparse mode and verify
  // multi-block / multi-page `block_max_entry_` lookups across both pages.
  multi_page.Seal(0);
  EXPECT_EQ(multi_page.FindPs(0), 100ULL * 1'000'000ULL);
  EXPECT_EQ(multi_page.FindPs(boundary_entry - 2),
            (100ULL + kBlockBoundary - 1) * 1'000'000ULL);
  EXPECT_THAT(multi_page.Find(boundary_entry),
              Optional(DoubleEq(100.0 + static_cast<double>(kBlockBoundary))));
  EXPECT_EQ(multi_page.FindPs(boundary_entry + 1), std::nullopt);
  EXPECT_EQ(multi_page.FindPs(kTotalRecords * 2 + 10), std::nullopt);

  multi_page.Seal(kTotalRecords * 30);
  EXPECT_EQ(multi_page.FindPs(128), (100ULL + 64ULL) * 1'000'000ULL);
  EXPECT_EQ(multi_page.FindPs(boundary_entry + 4),
            (100ULL + kBlockBoundary + 2) * 1'000'000ULL);
  EXPECT_EQ(multi_page.FindPs(boundary_entry + 3), std::nullopt);

  multi_page.clear();
  EXPECT_TRUE(multi_page.empty());
  // Re-appending and re-sealing sparse after clearing a multi-block sparse
  // table verifies block_max_entry_.shrink_to_fit() shrinks capacity back to 1.
  EXPECT_NE(multi_page.AppendPs(0, 55ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(multi_page.FindPs(0), 55ULL);
  EXPECT_EQ(multi_page.FindPs(boundary_entry), std::nullopt);
  multi_page.Seal(1000);
  EXPECT_EQ(
      multi_page.AllocatedBytes(),
      sizeof(void*) + sizeof(SparseSelfTimes::SparseEntry) + sizeof(uint32_t));
  multi_page.release();
  EXPECT_EQ(multi_page.AllocatedBytes(), 0u);
}

TEST(SparseSelfTimesTest, SealUsesExactCeilingThreshold) {
  // Seal(0) stays sparse even when M == N.
  SparseSelfTimes zero_total;
  zero_total.AppendPs(0, 10ULL);
  zero_total.Seal(0);
  EXPECT_NE(zero_total.AppendPs(1, 20ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(zero_total.FindPs(1), 20ULL);

  // M = 1, N = 28 -> ceil(28/28) == 1 -> seals into immutable dense mode.
  SparseSelfTimes dense_28;
  dense_28.AppendPs(0, 10ULL);
  dense_28.Seal(28);
  EXPECT_EQ(dense_28.AppendPs(50, 20ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(dense_28.FindPs(0), 10ULL);

  // M = 1, N = 29 -> ceil(29/28) == 2 -> stays sparse and accepts appends.
  SparseSelfTimes sparse_29;
  sparse_29.AppendPs(0, 10ULL);
  sparse_29.Seal(29);
  EXPECT_NE(sparse_29.AppendPs(50, 20ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(sparse_29.FindPs(50), 20ULL);

  // M = 2, N = 56 -> ceil(56/28) == 2 -> seals into dense mode.
  SparseSelfTimes dense_56;
  dense_56.AppendPs(0, 10ULL);
  dense_56.AppendPs(1, 20ULL);
  dense_56.Seal(56);
  EXPECT_EQ(dense_56.AppendPs(100, 30ULL), SparseSelfTimes::kNone);

  // M = 2, N = 57 -> ceil(57/28) == 3 -> stays sparse.
  SparseSelfTimes sparse_57;
  sparse_57.AppendPs(0, 10ULL);
  sparse_57.AppendPs(1, 20ULL);
  sparse_57.Seal(57);
  EXPECT_NE(sparse_57.AppendPs(100, 30ULL), SparseSelfTimes::kNone);

  // max_idx_plus_one > total_events: entry_index = 27 -> n = max(1, 28) = 28,
  // ceil(28/28) == 1 -> seals into dense mode.
  SparseSelfTimes dense_from_max_idx;
  dense_from_max_idx.AppendPs(27, 10ULL);
  dense_from_max_idx.Seal(/*total_events=*/1);
  EXPECT_EQ(dense_from_max_idx.AppendPs(50, 20ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(dense_from_max_idx.FindPs(27), 10ULL);
}

TEST(SparseSelfTimesTest, MoveSemanticsResetMovedFromToValidEmptyState) {
  // Move from sealed dense mode resets dense_mode_ and size_ so moved-from
  // instance can be queried and reused cleanly.
  SparseSelfTimes dense =
      MakeSealedDenseSelfTimes(/*count=*/64, /*with_overflow=*/true);
  const size_t expected_size = dense.size();
  SparseSelfTimes moved_ctor = MoveConstruct(dense);
  EXPECT_TRUE(dense.empty());
  EXPECT_EQ(dense.size(), 0u);
  EXPECT_EQ(dense.FindPs(4), std::nullopt);
  EXPECT_EQ(dense.AllocatedBytes(), 0u);
  EXPECT_NE(dense.AppendPs(3, 999ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(dense.FindPs(3), 999ULL);

  EXPECT_EQ(moved_ctor.size(), expected_size);
  EXPECT_EQ(moved_ctor.FindPs(4),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 81ULL);

  SparseSelfTimes moved_assign;
  MoveAssign(moved_assign, moved_ctor);
  EXPECT_TRUE(moved_ctor.empty());
  EXPECT_EQ(moved_ctor.size(), 0u);
  EXPECT_EQ(moved_ctor.FindPs(4), std::nullopt);
  EXPECT_NE(moved_ctor.AppendPs(7, 123ULL), SparseSelfTimes::kNone);
  EXPECT_EQ(moved_ctor.FindPs(7), 123ULL);

  MoveAssign(moved_assign, moved_assign);
  EXPECT_EQ(moved_assign.size(), expected_size);
  EXPECT_EQ(moved_assign.FindPs(12),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 89ULL);

  // Move assignment of a sealed SPARSE table replaces stale block_max_entry_
  // and leaves moved-from AllocatedBytes at 0.
  SparseSelfTimes sparse_src;
  sparse_src.AppendPs(5, 100ULL);
  sparse_src.AppendPs(200, 200ULL);
  sparse_src.Seal(10000);
  const size_t sparse_src_bytes = sparse_src.AllocatedBytes();
  SparseSelfTimes sparse_dst;
  sparse_dst.AppendPs(1, 50ULL);
  sparse_dst.Seal(10000);  // Stale block_max_entry_ = {1}.
  MoveAssign(sparse_dst, sparse_src);
  EXPECT_TRUE(sparse_src.empty());
  EXPECT_EQ(sparse_src.AllocatedBytes(), 0u);
  EXPECT_EQ(sparse_dst.FindPs(5), 100ULL);
  EXPECT_EQ(sparse_dst.FindPs(200), 200ULL);
  EXPECT_EQ(sparse_dst.AllocatedBytes(), sparse_src_bytes);
}

TEST(SparseSelfTimesTest, AppendAndConsumeShiftedMatrixAndSelfAliasing) {
  constexpr uint64_t kBig =
      static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 42ULL;
  constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();

  // Self-aliasing AppendShifted (const& and &&) succeed safely.
  SparseSelfTimes self_st;
  self_st.AppendPs(1, 50ULL);
  self_st.AppendPs(4, 60ULL);
  self_st.AppendShifted(self_st, /*shift=*/10);
  EXPECT_EQ(self_st.size(), 4u);
  EXPECT_EQ(self_st.FindPs(1), 50ULL);
  EXPECT_EQ(self_st.FindPs(4), 60ULL);
  EXPECT_EQ(self_st.FindPs(11), 50ULL);
  EXPECT_EQ(self_st.FindPs(14), 60ULL);

  AppendShiftedMoved(self_st, self_st, /*shift=*/100);
  EXPECT_EQ(self_st.size(), 8u);
  EXPECT_EQ(self_st.FindPs(101), 50ULL);
  EXPECT_EQ(self_st.FindPs(114), 60ULL);

  // Direct rvalue temporary call exercises the `&&` overload directly.
  SparseSelfTimes rvalue_dst;
  rvalue_dst.AppendShifted(
      MakeSealedDenseSelfTimes(/*count=*/32, /*with_overflow=*/false),
      /*shift=*/10);
  EXPECT_EQ(rvalue_dst.size(), 16u);
  EXPECT_EQ(rvalue_dst.FindPs(10), 1000ULL);
  EXPECT_EQ(rvalue_dst.FindPs(40), 1030ULL);

  const auto make_src = [&](bool dense) {
    SparseSelfTimes s;
    if (dense) {
      s = MakeSealedDenseSelfTimes(/*count=*/64, /*with_overflow=*/true);
    } else {
      s.AppendPs(2, 500ULL);
      s.AppendPs(4, kBig);
      s.AppendPs(6, kBig + 10ULL);
      s.AppendPs(10, 700ULL);
    }
    return s;
  };

  // Exercise {dense_src, sparse_src} x {const&, &&} into a sparse destination
  // (fast bulk + non-monotonic + near-max overflow).
  for (const bool dense_src : {false, true}) {
    for (const bool consume : {false, true}) {
      SparseSelfTimes dst;
      dst.AppendPs(0, 11ULL);
      dst.AppendPs(1000, 22ULL);
      dst.Seal(100000);  // Populates block_max_entry_ in sparse mode.

      // Empty src is a safe no-op.
      SparseSelfTimes empty_src;
      if (consume) {
        AppendShiftedMoved(dst, empty_src, 10);
      } else {
        dst.AppendShifted(empty_src, 10);
      }

      SparseSelfTimes src = make_src(dense_src);
      const size_t shift = 2000;
      if (consume) {
        AppendShiftedMoved(dst, src, shift);
        EXPECT_TRUE(src.empty());
      } else {
        dst.AppendShifted(src, shift);
      }
      if (dense_src) {
        EXPECT_EQ(
            dst.FindPs(shift + 4),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 81ULL);
        EXPECT_EQ(
            dst.FindPs(shift + 12),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 89ULL);
        EXPECT_EQ(dst.FindPs(shift + 62), 1062ULL);
      } else {
        EXPECT_EQ(dst.FindPs(shift + 2), 500ULL);
        EXPECT_EQ(dst.FindPs(shift + 4), kBig);
        EXPECT_EQ(dst.FindPs(shift + 6), kBig + 10ULL);
        EXPECT_EQ(dst.FindPs(shift + 10), 700ULL);
      }

      // Non-monotonic fallback (first_shifted <= back) + UINT32_MAX skip.
      SparseSelfTimes fallback_src = make_src(false);
      if (consume) {
        AppendShiftedMoved(dst, fallback_src, /*shift=*/10);
        EXPECT_TRUE(fallback_src.empty());
      } else {
        dst.AppendShifted(fallback_src, /*shift=*/10);
      }
      SparseSelfTimes near_max = make_src(dense_src);
      dst.AppendShifted(near_max, static_cast<size_t>(kMaxU32) - 8);
      if (dense_src) {
        EXPECT_EQ(
            dst.FindPs(static_cast<size_t>(kMaxU32) - 4),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 81ULL);
      } else {
        EXPECT_EQ(dst.FindPs(static_cast<size_t>(kMaxU32) - 6), 500ULL);
        EXPECT_EQ(dst.FindPs(static_cast<size_t>(kMaxU32) - 4), kBig);
        EXPECT_EQ(dst.FindPs(static_cast<size_t>(kMaxU32) - 2), kBig + 10ULL);
      }
    }
  }

  // Fast-path boundary checks: multi-chunk (>1024 entries), exact
  // `last_shifted == UINT32_MAX` rejection, and exact
  // `first_shifted == dst.back()` duplicate rejection.
  SparseSelfTimes multi_chunk_src;
  for (size_t i = 0; i < 1500; ++i) {
    multi_chunk_src.AppendPs(i * 2, 100ULL + i);
  }
  SparseSelfTimes multi_chunk_dst;
  multi_chunk_dst.AppendShifted(multi_chunk_src, /*shift=*/10);
  EXPECT_EQ(multi_chunk_dst.size(), 1500u);
  EXPECT_EQ(multi_chunk_dst.FindPs(10 + 1499 * 2), 1599ULL);

  SparseSelfTimes boundary_src;
  boundary_src.AppendPs(0, 111ULL);
  boundary_src.AppendPs(10, 222ULL);
  SparseSelfTimes boundary_dst;
  boundary_dst.AppendPs(100, 999ULL);
  // first_shifted == 100 == dst.back(): must NOT duplicate entry 100!
  boundary_dst.AppendShifted(boundary_src, /*shift=*/100);
  EXPECT_EQ(boundary_dst.size(), 2u);
  EXPECT_EQ(boundary_dst.FindPs(100), 999ULL);
  EXPECT_EQ(boundary_dst.FindPs(110), 222ULL);
  // last_shifted == UINT32_MAX exactly: entry 10 + (UINT32_MAX - 10) must be
  // rejected while entry 0 + (UINT32_MAX - 10) is kept.
  boundary_dst.AppendShifted(boundary_src, static_cast<size_t>(kMaxU32) - 10u);
  EXPECT_EQ(boundary_dst.size(), 3u);
  EXPECT_EQ(boundary_dst.FindPs(static_cast<size_t>(kMaxU32) - 10u), 111ULL);

  // Entry index >= shift where entry_index + shift > UINT32_MAX must take the
  // slow path and skip the overflowing entry rather than wrapping on fast path.
  SparseSelfTimes wrap_src;
  wrap_src.AppendPs(static_cast<size_t>(kMaxU32) - 5u, 777ULL);
  SparseSelfTimes wrap_dst;
  wrap_dst.AppendShifted(wrap_src, /*shift=*/10);
  EXPECT_TRUE(wrap_dst.empty());
  EXPECT_EQ(wrap_dst.FindPs(4), std::nullopt);

  // Merging with shift >= UINT32_MAX is a safe no-op that releases consumed
  // sources.
  SparseSelfTimes shift_noop_dst;
  shift_noop_dst.AppendPs(1, 10ULL);
  SparseSelfTimes shift_noop_src = make_src(/*dense=*/false);
  shift_noop_dst.AppendShifted(shift_noop_src, kMaxU32);
  EXPECT_EQ(shift_noop_dst.size(), 1u);
  AppendShiftedMoved(shift_noop_dst, shift_noop_src, kMaxU32);
  EXPECT_TRUE(shift_noop_src.empty());
  EXPECT_EQ(shift_noop_dst.size(), 1u);

  // Multi-page (>65,536 entries) dense AppendShifted (non-consuming and
  // consuming) exercises page boundaries with both null and non-null
  // release_src.
  constexpr size_t kMultiDenseEntries = 65540;
  SparseSelfTimes multi_dense_src = MakeSealedDenseSelfTimes(
      /*count=*/kMultiDenseEntries * 2, /*with_overflow=*/true);
  ASSERT_EQ(multi_dense_src.size(), kMultiDenseEntries);
  SparseSelfTimes multi_dense_append_dst;
  multi_dense_append_dst.AppendShifted(multi_dense_src, /*shift=*/10);
  EXPECT_EQ(multi_dense_src.size(), kMultiDenseEntries);
  EXPECT_EQ(multi_dense_append_dst.size(), kMultiDenseEntries);
  EXPECT_EQ(multi_dense_append_dst.FindPs(10 + (kMultiDenseEntries - 1) * 2),
            1000ULL + (kMultiDenseEntries - 1) * 2);
  SparseSelfTimes multi_dense_dst;
  AppendShiftedMoved(multi_dense_dst, multi_dense_src, /*shift=*/10);
  EXPECT_TRUE(multi_dense_src.empty());
  EXPECT_EQ(multi_dense_src.AllocatedBytes(), 0u);
  EXPECT_EQ(multi_dense_dst.size(), kMultiDenseEntries);
  EXPECT_EQ(multi_dense_dst.FindPs(10 + 4),
            static_cast<uint64_t>(SparseSelfTimes::kEscapeSentinel) + 81ULL);
  EXPECT_EQ(multi_dense_dst.FindPs(10 + (kMultiDenseEntries - 1) * 2),
            1000ULL + (kMultiDenseEntries - 1) * 2);

  SparseSelfTimes multi_sparse_src;
  for (size_t i = 0; i < kMultiDenseEntries; ++i) {
    multi_sparse_src.AppendPs(i * 2, i == 65537 ? kBig : (500ULL + i));
  }
  SparseSelfTimes multi_sparse_dst;
  multi_sparse_dst.AppendPs(100, 1ULL);  // Forces non-monotonic fallback path.
  AppendShiftedMoved(multi_sparse_dst, multi_sparse_src, /*shift=*/0);
  EXPECT_TRUE(multi_sparse_src.empty());
  EXPECT_EQ(multi_sparse_src.AllocatedBytes(), 0u);
  EXPECT_EQ(multi_sparse_dst.FindPs(100), 1ULL);
  EXPECT_EQ(multi_sparse_dst.FindPs(102), 500ULL + 51ULL);
  EXPECT_EQ(multi_sparse_dst.FindPs(65537 * 2), kBig);

  // Merging into a sealed dense destination is a safe no-op that still
  // releases consumed sources.
  SparseSelfTimes dense_dst =
      MakeSealedDenseSelfTimes(/*count=*/64, /*with_overflow=*/false);
  const size_t dense_dst_size = dense_dst.size();
  SparseSelfTimes src = make_src(/*dense=*/false);
  AppendShiftedMoved(dense_dst, src, /*shift=*/500);
  EXPECT_TRUE(src.empty());
  EXPECT_EQ(dense_dst.size(), dense_dst_size);
}

TEST(PackedUint48ColumnTest, EscapeFidelityAndRebase) {
  PackedUint48Column col;
  EXPECT_TRUE(col.empty());
  EXPECT_EQ(col.size(), 0u);

  const std::vector<uint64_t> test_values = {
      0ULL,
      1'000'000ULL,
      100'000'000'000ULL,
      PackedUint48Column::kEscapeSentinel - 1ULL,
      PackedUint48Column::kEscapeSentinel,
      300ULL * 1'000'000'000'000ULL,
      10'000ULL * 1'000'000'000'000ULL,
  };
  col.Reserve(test_values.size());
  EXPECT_EQ(col.reserved_size(), test_values.size());
  for (uint64_t v : test_values) {
    col.PushBack(v);
  }
  EXPECT_EQ(col.size(), test_values.size());
  for (size_t i = 0; i < test_values.size(); ++i) {
    EXPECT_EQ(col.Get(i), test_values[i]) << "Mismatch at index " << i;
  }
  // Sentinels at or above 281.47 s are placed in overflow sidecar.
  EXPECT_EQ(col.overflow().size(), 3u);

  // Rebase promotes near-sentinel inline values into sorted overflow.
  PackedUint48Column rebased;
  rebased.PushBack(100ULL);
  rebased.PushBack(PackedUint48Column::kEscapeSentinel - 50ULL);
  rebased.PushBack(PackedUint48Column::kEscapeSentinel);
  rebased.PushBack(PackedUint48Column::kEscapeSentinel + 100ULL);
  EXPECT_EQ(rebased.overflow().size(), 2u);

  rebased.Rebase(100ULL);
  EXPECT_EQ(rebased.Get(0), 200ULL);
  EXPECT_EQ(rebased.Get(1), PackedUint48Column::kEscapeSentinel + 50ULL);
  EXPECT_EQ(rebased.Get(2), PackedUint48Column::kEscapeSentinel + 100ULL);
  EXPECT_EQ(rebased.Get(3), PackedUint48Column::kEscapeSentinel + 200ULL);
  EXPECT_EQ(rebased.overflow().size(), 3u);
  for (size_t i = 1; i < rebased.overflow().size(); ++i) {
    EXPECT_LT(rebased.overflow()[i - 1].index, rebased.overflow()[i].index);
  }

  // Large interleaved Rebase (>= 40 overflow entries: 20 pre-existing + 20
  // newly promoted) exercises introsort partitioning & strict weak ordering.
  PackedUint48Column large_rebase;
  for (size_t i = 0; i < 40; ++i) {
    if (i % 2 == 0) {
      large_rebase.PushBack(PackedUint48Column::kEscapeSentinel + 1000ULL + i);
    } else {
      large_rebase.PushBack(PackedUint48Column::kEscapeSentinel - 50ULL + i);
    }
  }
  ASSERT_EQ(large_rebase.overflow().size(), 20u);
  large_rebase.Rebase(100ULL);
  ASSERT_EQ(large_rebase.overflow().size(), 40u);
  for (size_t i = 0; i < 40; ++i) {
    EXPECT_EQ(large_rebase.overflow()[i].index, i);
    const uint64_t expected =
        (i % 2 == 0) ? (PackedUint48Column::kEscapeSentinel + 1100ULL + i)
                     : (PackedUint48Column::kEscapeSentinel + 50ULL + i);
    EXPECT_EQ(large_rebase.Get(i), expected);
  }
}

TEST(EscapeCodedPsColumnTest, DurationEscapeFidelity) {
  EscapeCodedPsColumn col;
  EXPECT_TRUE(col.empty());
  EXPECT_EQ(col.size(), 0u);

  const std::vector<uint64_t> test_values = {
      0ULL,
      100ULL,
      1'000'000ULL,
      EscapeCodedPsColumn::kEscapeSentinel - 1ULL,
      EscapeCodedPsColumn::kEscapeSentinel,
      5'000'000'000ULL,
      100'000'000'000ULL,
      10'000'000'000'000ULL,
  };
  col.Reserve(test_values.size());
  EXPECT_EQ(col.reserved_size(), test_values.size());
  for (uint64_t v : test_values) {
    col.PushBack(v);
  }
  EXPECT_EQ(col.size(), test_values.size());
  for (size_t i = 0; i < test_values.size(); ++i) {
    EXPECT_EQ(col.Get(i), test_values[i]) << "Mismatch at index " << i;
  }
  // Sentinels at or above 4.294 ms are placed in overflow sidecar.
  EXPECT_EQ(col.overflow().size(), 4u);
}

TEST(SparseUidColumnTest, AppendFindMaxUidTruncateAndMemoryLifecycle) {
  SparseUidColumn col;
  EXPECT_TRUE(col.empty());
  EXPECT_EQ(col.size(), 0u);
  EXPECT_EQ(col.max_uid(), 0u);
  EXPECT_EQ(col.Find(0), std::nullopt);
  EXPECT_FALSE(col.Contains(0));

  // Monotonic Append ignores uid == 0 and tracks max_uid.
  col.Reserve(16);
  EXPECT_GE(col.AllocatedBytes(), 2u * 16u * sizeof(uint32_t));
  col.Append(2, 0);
  EXPECT_TRUE(col.empty());
  col.Append(2, 100);
  col.Append(5, 500);
  col.Append(10, 300);
  // Duplicate append at exact `indices_.back()` updates in place without
  // creating duplicate indices.
  col.Append(10, 350);
  EXPECT_EQ(col.size(), 3u);
  EXPECT_EQ(col.Find(10), 350u);
  col.Append(10, 300);
  EXPECT_EQ(col.size(), 3u);
  EXPECT_EQ(col.max_uid(), 500u);
  EXPECT_EQ(col.Find(2), 100u);
  EXPECT_EQ(col.Find(5), 500u);
  EXPECT_EQ(col.Find(10), 300u);
  EXPECT_EQ(col.Find(4), std::nullopt);
  EXPECT_TRUE(col.Contains(5));

  // Non-monotonic Append maintains sorted order and preserves max_uid when
  // inserting a smaller UID.
  col.Append(1, 50);
  EXPECT_EQ(col.max_uid(), 500u);
  col.Append(7, 900);
  EXPECT_THAT(col.indices(), ElementsAre(1u, 2u, 5u, 7u, 10u));
  EXPECT_THAT(col.uids(), ElementsAre(50u, 100u, 500u, 900u, 300u));
  EXPECT_EQ(col.max_uid(), 900u);

  // Overwriting existing keys: lowering max recomputes max_uid, raising >= max
  // updates max_uid directly, and updating a non-max key keeps max_uid intact.
  col.Append(7, 250);
  EXPECT_EQ(col.Find(7), 250u);
  EXPECT_EQ(col.max_uid(), 500u);
  col.Append(2, 1200);
  EXPECT_EQ(col.Find(2), 1200u);
  EXPECT_EQ(col.max_uid(), 1200u);
  col.Append(5, 400);
  EXPECT_EQ(col.Find(5), 400u);
  EXPECT_EQ(col.max_uid(), 1200u);
  col.Append(2, 100);
  EXPECT_EQ(col.max_uid(), 400u);

  // AppendShifted: empty source is a no-op, empty destination takes monotonic
  // fast path, and non-monotonic merge runs in linear time with source-wins
  // overwrite on duplicate keys (including lowering max_uid).
  SparseUidColumn empty_src;
  col.AppendShifted(empty_src, /*offset=*/0);
  EXPECT_EQ(col.size(), 5u);

  SparseUidColumn into_empty;
  SparseUidColumn other;
  other.Append(0, 888);
  other.Append(3, 777);  // Smaller trailing UID must not lower max_uid.
  into_empty.AppendShifted(other, /*offset=*/10);
  EXPECT_THAT(into_empty.indices(), ElementsAre(10u, 13u));
  EXPECT_THAT(into_empty.uids(), ElementsAre(888u, 777u));
  EXPECT_EQ(into_empty.max_uid(), 888u);

  col.AppendShifted(other, /*offset=*/20);
  EXPECT_EQ(col.Find(20), 888u);
  EXPECT_EQ(col.Find(23), 777u);
  EXPECT_EQ(col.max_uid(), 888u);

  // Exact `first_shifted == indices_.back()` overwrites without duplicating.
  SparseUidColumn exact_tail;
  exact_tail.Append(0, 600);
  col.AppendShifted(exact_tail, /*offset=*/23);
  EXPECT_EQ(col.size(), 7u);
  EXPECT_EQ(col.Find(23), 600u);

  SparseUidColumn interleaved;
  interleaved.Append(0, 444);
  interleaved.Append(3, 555);
  col.AppendShifted(interleaved, /*offset=*/3);
  EXPECT_THAT(col.indices(),
              ElementsAre(1u, 2u, 3u, 5u, 6u, 7u, 10u, 20u, 23u));
  EXPECT_EQ(col.Find(3), 444u);
  EXPECT_EQ(col.Find(6), 555u);
  EXPECT_EQ(col.max_uid(), 888u);

  // Interleaved merge where max UID is emitted inside the main two-pointer loop
  // (followed by smaller trailing entries) and duplicate-key overwrite lowers
  // previous max_uid.
  SparseUidColumn dup_dst;
  dup_dst.Append(2, 50);
  dup_dst.Append(5, 999);
  dup_dst.Append(7, 450);
  dup_dst.Append(10, 400);
  dup_dst.Append(12, 100);
  SparseUidColumn dup_src;
  dup_src.Append(0, 300);  // Shifted -> 1 (< dst 2)
  dup_src.Append(4, 150);  // Shifted -> 5 (overwrites 999!)
  dup_src.Append(7, 120);  // Shifted -> 8 (after 7 so 450 is in main loop!)
  dup_dst.AppendShifted(dup_src, /*offset=*/1);
  EXPECT_THAT(dup_dst.indices(), ElementsAre(1u, 2u, 5u, 7u, 8u, 10u, 12u));
  EXPECT_THAT(dup_dst.uids(),
              ElementsAre(300u, 50u, 150u, 450u, 120u, 400u, 100u));
  EXPECT_EQ(dup_dst.max_uid(), 450u);

  // Interleaved merge with trailing source entries (both > and <= max_uid).
  SparseUidColumn tail_src;
  tail_src.Append(0, 10);    // Shifted -> 4 (interleaved before 12)
  tail_src.Append(16, 700);  // Shifted -> 20 (trailing > max)
  tail_src.Append(20, 250);  // Shifted -> 24 (trailing <= max)
  dup_dst.AppendShifted(tail_src, /*offset=*/4);
  EXPECT_THAT(dup_dst.indices(),
              ElementsAre(1u, 2u, 4u, 5u, 7u, 8u, 10u, 12u, 20u, 24u));
  EXPECT_EQ(dup_dst.Find(4), 10u);
  EXPECT_EQ(dup_dst.Find(20), 700u);
  EXPECT_EQ(dup_dst.Find(24), 250u);
  EXPECT_EQ(dup_dst.max_uid(), 700u);

  // TruncateFrom past all indices is a no-op; interior cut recomputes max_uid.
  col.TruncateFrom(100);
  EXPECT_EQ(col.size(), 9u);
  col.TruncateFrom(10);
  EXPECT_THAT(col.indices(), ElementsAre(1u, 2u, 3u, 5u, 6u, 7u));
  EXPECT_EQ(col.max_uid(), 555u);
  EXPECT_EQ(col.Find(10), std::nullopt);

  // Move construction, move assignment, and self-move reset moved-from max_uid
  // and transfer both indices and uids.
  SparseUidColumn moved_uid = MoveConstruct(col);
  EXPECT_TRUE(col.empty());
  EXPECT_EQ(col.max_uid(), 0u);
  EXPECT_EQ(col.AllocatedBytes(), 0u);
  col.Append(3, 42);
  EXPECT_EQ(col.max_uid(), 42u);
  SparseUidColumn assigned_uid;
  MoveAssign(assigned_uid, moved_uid);
  EXPECT_TRUE(moved_uid.empty());
  EXPECT_EQ(moved_uid.max_uid(), 0u);
  MoveAssign(assigned_uid, assigned_uid);
  EXPECT_EQ(assigned_uid.max_uid(), 555u);
  EXPECT_THAT(assigned_uid.uids(),
              ElementsAre(50u, 100u, 444u, 400u, 555u, 250u));

  // shrink_to_fit reclaims over-reserved capacity to exact `2 * size * 4`
  // bytes; clear() empties both parallel vectors and allows clean reuse;
  // release() drops all capacity.
  assigned_uid.Reserve(100);
  EXPECT_GE(assigned_uid.AllocatedBytes(), 2u * 100u * sizeof(uint32_t));
  assigned_uid.shrink_to_fit();
  EXPECT_EQ(assigned_uid.AllocatedBytes(),
            2u * assigned_uid.size() * sizeof(uint32_t));
  assigned_uid.clear();
  EXPECT_TRUE(assigned_uid.empty());
  EXPECT_THAT(assigned_uid.uids(), IsEmpty());
  EXPECT_EQ(assigned_uid.max_uid(), 0u);
  assigned_uid.Append(4, 77u);
  EXPECT_EQ(assigned_uid.Find(4), 77u);
  assigned_uid.release();
  EXPECT_EQ(assigned_uid.AllocatedBytes(), 0u);
  EXPECT_EQ(assigned_uid.max_uid(), 0u);
}

TEST(SparseUidColumnTest, RemapCompactedPreservesSurvivingAndReleasesEmpty) {
  constexpr size_t kOldN = 700;
  SparseUidColumn col;
  col.Reserve(200);
  col.Append(0, 2500);
  for (uint32_t i = 1; i < 200; ++i) {
    col.Append(i * 5, 1000 + i);
  }
  const size_t initial_bytes = col.AllocatedBytes();

  EntryBitset kept;
  kept.ResizeZeroed(kOldN + 1);
  // Drop index 0 (max UID 2500) so max_uid MUST decrease; set bit at exact
  // `kOldN` (which has an entry in `col` at index 700 = 140 * 5) to verify
  // strict `old_idx < old_n`.
  kept.insert(50);
  kept.insert(600);
  kept.insert(650);
  kept.insert(kOldN);
  const std::vector<uint32_t> rank_dir = CompactionRankDirectory::Build(
      kept.words(), CeilDivPow2<6>(kOldN),
      CompactionRankDirectory::TotalSentinel::kInclude);

  col.RemapCompacted(kept, rank_dir, kOldN);
  EXPECT_THAT(col.indices(), ElementsAre(0u, 1u, 2u));
  EXPECT_THAT(col.uids(), ElementsAre(1010u, 1120u, 1130u));
  EXPECT_EQ(col.max_uid(), 1130u);
  // Exact reserve(surviving) allocates 2 * 3 * 4 = 24 bytes (not 32).
  EXPECT_EQ(col.AllocatedBytes(), 2u * 3u * sizeof(uint32_t));
  EXPECT_LT(col.AllocatedBytes(), initial_bytes);

  // Zero survivors releases all backing capacity cleanly.
  EntryBitset none_kept;
  none_kept.ResizeZeroed(10);
  const std::vector<uint32_t> empty_rank_dir = CompactionRankDirectory::Build(
      none_kept.words(), CeilDivPow2<6>(10),
      CompactionRankDirectory::TotalSentinel::kInclude);
  col.RemapCompacted(none_kept, empty_rank_dir, 10);
  EXPECT_TRUE(col.empty());
  EXPECT_EQ(col.max_uid(), 0u);
  EXPECT_EQ(col.AllocatedBytes(), 0u);

  // Empty column with reserved capacity still reclaims memory on remap.
  col.Reserve(64);
  EXPECT_GT(col.AllocatedBytes(), 0u);
  col.RemapCompacted(none_kept, empty_rank_dir, 10);
  EXPECT_EQ(col.AllocatedBytes(), 0u);
}

TEST(SparseUidColumnTest, AppendShiftedHandlesSelfAliasingAndUint32Overflow) {
  SparseUidColumn col;
  for (uint32_t i = 0; i < 8; ++i) {
    col.Append(i * 2 + 1, (i + 1) * 10);
  }
  col.shrink_to_fit();  // Exact capacity so self-append forces reallocation.
  col.AppendShifted(col, /*offset=*/100);
  EXPECT_EQ(col.size(), 16u);
  EXPECT_EQ(col.Find(1), 10u);
  EXPECT_EQ(col.Find(15), 80u);
  EXPECT_EQ(col.Find(101), 10u);
  EXPECT_EQ(col.Find(115), 80u);

  // Interleaved and zero-offset self-append via two-pointer merge.
  SparseUidColumn self_interleave;
  self_interleave.Append(1, 10);
  self_interleave.Append(4, 40);
  self_interleave.AppendShifted(self_interleave, /*offset=*/1);
  EXPECT_THAT(self_interleave.indices(), ElementsAre(1u, 2u, 4u, 5u));
  EXPECT_THAT(self_interleave.uids(), ElementsAre(10u, 10u, 40u, 40u));
  self_interleave.AppendShifted(self_interleave, /*offset=*/0);
  EXPECT_THAT(self_interleave.indices(), ElementsAre(1u, 2u, 4u, 5u));
  EXPECT_EQ(self_interleave.max_uid(), 40u);

  // Shifting near UINT32_MAX skips overflowing entries instead of wrapping,
  // and does not include skipped tail UIDs in max_uid.
  SparseUidColumn near_max;
  near_max.Append(0, 100);
  near_max.Append(5, 200);
  near_max.Append(10, 300);
  col.AppendShifted(near_max, std::numeric_limits<uint32_t>::max() - 5u);
  EXPECT_EQ(col.Find(std::numeric_limits<uint32_t>::max() - 5u), 100u);
  EXPECT_EQ(col.Find(std::numeric_limits<uint32_t>::max()), 200u);
  EXPECT_EQ(col.max_uid(), 200u);
  // Index 10 + (UINT32_MAX - 5) would wrap to 4; index 4 must remain absent.
  EXPECT_EQ(col.Find(4u), std::nullopt);
  EXPECT_TRUE(std::is_sorted(col.indices().begin(), col.indices().end()));

  // first_shifted > UINT32_MAX returns immediately.
  SparseUidColumn overflow_src;
  overflow_src.Append(5, 200);
  const size_t size_before = col.size();
  col.AppendShifted(overflow_src, std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(col.size(), size_before);
}

TEST(PagedPodArrayTest, ReserveGrowthResizeAndOutOfBoundsEdgeCases) {
  PagedPodArray<uint32_t, 4> arr;  // Page size = 16.
  arr.reserve(0);
  arr.reserve(40);
  arr.reserve(10);  // Smaller reserve is a no-op.
  EXPECT_EQ(arr.reserved_size(), 40u);
  EXPECT_GE(arr.AllocatedBytes(), 3u * sizeof(void*));
  arr.shrink_to_fit();  // Empty shrink_to_fit releases outer page buffer.
  EXPECT_EQ(arr.AllocatedBytes(), 0u);
  EXPECT_EQ(arr.reserved_size(), 0u);

  // PrepareTailChunk capacity boundaries: AppendSpan within tail_page_cap_ (64)
  // and exact tail_page_cap_ must NOT grow; tail_page_cap_ + 1 grows 4x to 256.
  PagedPodArray<uint32_t, 16> tail_cap_arr;
  tail_cap_arr.push_back(1u);
  EXPECT_EQ(tail_cap_arr.capacity(), 64u);
  const uint32_t two_vals[] = {2u, 3u};
  tail_cap_arr.AppendSpan(two_vals);
  EXPECT_EQ(tail_cap_arr.capacity(), 64u);
  tail_cap_arr.resize(64, 5u);
  EXPECT_EQ(tail_cap_arr.capacity(), 64u);
  tail_cap_arr.push_back(6u);
  EXPECT_EQ(tail_cap_arr.capacity(), 256u);

  // NextTailCap 4x geometric growth from non-power-of-4 reserved tail cap
  // (100 -> 100 * 4 = 400 -> rounded up to 1024, not 256).
  PagedPodArray<uint32_t, 16> res_grow;
  res_grow.reserve(100);
  res_grow.resize(100, 1u);
  ASSERT_EQ(res_grow.capacity(), 100u);
  res_grow.push_back(2u);
  EXPECT_EQ(res_grow.capacity(), 1024u);

  // AppendSpan triggering GrowTailPage inside a single page.
  PagedPodArray<uint32_t, 16> grow_arr;
  grow_arr.push_back(1u);
  std::vector<uint32_t> span_vals(80, 9u);
  grow_arr.AppendSpan(span_vals);
  EXPECT_EQ(grow_arr.size(), 81u);
  EXPECT_EQ(grow_arr[0], 1u);
  EXPECT_EQ(grow_arr[80], 9u);

  // Self copy-assign & self move-assign & OOB PageCount/ReleasePage.
  arr.resize(40, 5u);
  ASSERT_EQ(arr.num_pages(), 3u);
  const PagedPodArray<uint32_t, 4>& self_alias = arr;
  arr = self_alias;
  EXPECT_EQ(arr.size(), 40u);
  MoveAssign(arr, arr);
  EXPECT_EQ(arr.size(), 40u);
  EXPECT_EQ(arr.PageCount(arr.num_pages()), 0u);
  EXPECT_EQ(arr.PageCount(99), 0u);
  arr.ReleasePage(arr.num_pages());
  arr.ReleasePage(99);

  // Multi-page shrink across page boundary and resize(0).
  arr.resize(20);
  EXPECT_EQ(arr.size(), 20u);
  EXPECT_EQ(arr.num_pages(), 2u);
  PagedPodArray<uint32_t, 4> diff_val = arr;
  diff_val[3] = 99u;
  EXPECT_NE(arr, diff_val);
  diff_val.resize(19);
  EXPECT_NE(arr, diff_val);
  arr.resize(0);
  EXPECT_TRUE(arr.empty());
}

TEST(ModuleIntervalTest, EqualityAndPagedPodArrayNonUniqueRepComparison) {
  const ModuleInterval m0;
  const ModuleInterval m1{.start = 1.0, .end = 5.0, .module_index = 2};
  const ModuleInterval m1_diff_end{.start = 1.0, .end = 6.0, .module_index = 2};
  EXPECT_NE(m0, m1);
  EXPECT_NE(m1, m1_diff_end);
  PagedPodArray<ModuleInterval, 4> mi_a;
  mi_a.push_back(m0);
  mi_a.push_back(m1);
  PagedPodArray<ModuleInterval, 4> mi_b = mi_a;
  EXPECT_EQ(mi_a, mi_b);
  mi_b[1].module_index = 3;
  EXPECT_NE(mi_a, mi_b);
}

TEST(PackedUint48ColumnTest, RebaseAppendSpanOverflowAndLifecycleEdgeCases) {
  // Reserve, Rebase across 2^32 hi16 carry, exact kEscapeSentinel promotion,
  // hi16 update from 0 -> 0xFFFF, multi-page Rebase base offset,
  // AppendSpanInline/Raw, shrink_to_fit, clear reuse, and AllocatedBytes
  // breakdown.
  PackedUint48Column u48_first_promote;
  u48_first_promote.Reserve(16);
  EXPECT_EQ(u48_first_promote.lo32().reserved_size(), 16u);
  EXPECT_EQ(u48_first_promote.hi16().reserved_size(), 16u);
  u48_first_promote.PushBack(0xFFFFFFF0ULL);
  u48_first_promote.PushBack(PackedUint48Column::kEscapeSentinel - 10ULL);
  u48_first_promote.PushBack(100ULL);
  u48_first_promote.shrink_to_fit();
  u48_first_promote.Rebase(10ULL);
  EXPECT_EQ(u48_first_promote.Get(0), 0xFFFFFFFAULL);
  EXPECT_EQ(u48_first_promote.Get(1), PackedUint48Column::kEscapeSentinel);
  EXPECT_EQ(u48_first_promote.Get(2), 110ULL);
  EXPECT_EQ(u48_first_promote.overflow().size(), 1u);
  u48_first_promote.Rebase(0x20ULL);
  EXPECT_EQ(u48_first_promote.Get(0), 0x10000001AULL);
  EXPECT_EQ(u48_first_promote.Get(1),
            PackedUint48Column::kEscapeSentinel + 0x20ULL);
  EXPECT_EQ(u48_first_promote.overflow().size(), 1u);
  u48_first_promote.Rebase(PackedUint48Column::kEscapeSentinel);
  EXPECT_EQ(u48_first_promote.Get(2),
            PackedUint48Column::kEscapeSentinel + 110ULL + 0x20ULL);

  // Multi-page (>65,536 rows) Rebase promotes a page-1 entry to verify
  // `base = p << kPageBits`.
  PackedUint48Column u48_mp;
  u48_mp.Reserve(65537);
  for (size_t i = 0; i < 65536; ++i) {
    u48_mp.PushBack(i);
  }
  u48_mp.PushBack(PackedUint48Column::kEscapeSentinel - 5ULL);
  u48_mp.Rebase(10ULL);
  EXPECT_EQ(u48_mp.Get(65536), PackedUint48Column::kEscapeSentinel + 5ULL);

  PackedUint48Column u48;
  u48.AppendSpanInline({}, {}, {}, 0);
  u48.AppendSpanRawWithPrebuiltOverflow({}, {}, {});
  const uint32_t lo_raw[] = {10u, 0xFFFFFFFFU};
  const uint16_t hi_raw[] = {0u, 0xFFFFU};
  const PackedUint48Column::OverflowEntry slice_ov[] = {
      {.index = 6, .rel_ps = PackedUint48Column::kEscapeSentinel + 100ULL}};
  u48.AppendSpanInline(lo_raw, hi_raw, slice_ov, /*slice_row_offset=*/5);
  EXPECT_EQ(u48.Get(0), 10ULL);
  EXPECT_EQ(u48.Get(1), PackedUint48Column::kEscapeSentinel + 100ULL);

  // Self-aliasing overflow span (>= 2 entries so iteration 0 reallocates and
  // iteration 1 would UAF without staging) in
  // PackedUint48Column::AppendSpanInline.
  PackedUint48Column u48_self;
  u48_self.PushBack(10ULL);
  u48_self.PushBack(PackedUint48Column::kEscapeSentinel + 55ULL);
  u48_self.PushBack(PackedUint48Column::kEscapeSentinel + 66ULL);
  u48_self.shrink_to_fit();
  const uint32_t lo3[] = {10u, 0xFFFFFFFFU, 0xFFFFFFFFU};
  const uint16_t hi3[] = {0u, 0xFFFFU, 0xFFFFU};
  u48_self.AppendSpanInline(lo3, hi3, u48_self.overflow(),
                            /*slice_row_offset=*/0);
  EXPECT_EQ(u48_self.size(), 6u);
  EXPECT_EQ(u48_self.Get(1), PackedUint48Column::kEscapeSentinel + 55ULL);
  EXPECT_EQ(u48_self.Get(2), PackedUint48Column::kEscapeSentinel + 66ULL);
  EXPECT_EQ(u48_self.Get(4), PackedUint48Column::kEscapeSentinel + 55ULL);
  EXPECT_EQ(u48_self.Get(5), PackedUint48Column::kEscapeSentinel + 66ULL);
  // Non-aliasing overflow probes both below and above `overflow_` via
  // 3-column pointer ordering (`lo < mid < hi` guarantees `lo` is below `mid`
  // and `hi` is above `lo` without relying on allocator or ASLR layout).
  PackedUint48Column ov_cols[3];
  for (int i = 0; i < 3; ++i) {
    ov_cols[i].PushBack(10ULL);
    ov_cols[i].PushBack(PackedUint48Column::kEscapeSentinel + 70ULL +
                        static_cast<uint64_t>(i));
  }
  PackedUint48Column* ordered_cols[3] = {&ov_cols[0], &ov_cols[1], &ov_cols[2]};
  const std::less<const PackedUint48Column::OverflowEntry*> ov_ptr_lt;
  std::sort(ordered_cols, ordered_cols + 3,
            [&](const PackedUint48Column* a, const PackedUint48Column* b) {
              return ov_ptr_lt(a->overflow().data(), b->overflow().data());
            });
  // `ordered_cols[0]` < `ordered_cols[1]` => `ptr_le(vec_begin, span_ptr)`
  // false.
  ordered_cols[1]->AppendSpanInline(lo_raw, hi_raw, ordered_cols[0]->overflow(),
                                    /*slice_row_offset=*/0);
  EXPECT_EQ(ordered_cols[1]->Get(3), ordered_cols[0]->Get(1));
  // `ordered_cols[2]` >= `ordered_cols[0]` end => `ptr_le` true, `ptr_lt`
  // false.
  ordered_cols[0]->AppendSpanInline(lo_raw, hi_raw, ordered_cols[2]->overflow(),
                                    /*slice_row_offset=*/0);
  EXPECT_EQ(ordered_cols[0]->Get(3), ordered_cols[2]->Get(1));

  const uint32_t lo_near[] = {0xFFFFFFF0U};
  const uint16_t hi_near[] = {0xFFFFU};
  u48.AppendSpanRawWithPrebuiltOverflow(lo_near, hi_near, {});
  const PackedUint48Column::OverflowEntry global_ov[] = {
      {.index = 3, .rel_ps = PackedUint48Column::kEscapeSentinel + 200ULL}};
  u48.AppendSpanRawWithPrebuiltOverflow(absl::MakeConstSpan(lo_raw + 1, 1),
                                        absl::MakeConstSpan(hi_raw + 1, 1),
                                        global_ov);
  u48.Rebase(0);
  // Delta=32 pushes index 2 past kEscapeSentinel while index 1 & 3 already
  // exist in overflow_, triggering sort of overflow_.
  u48.Rebase(32ULL);
  EXPECT_EQ(u48.Get(0), 42ULL);
  EXPECT_EQ(u48.Get(1), PackedUint48Column::kEscapeSentinel + 132ULL);
  EXPECT_EQ(u48.Get(2), PackedUint48Column::kEscapeSentinel + 17ULL);
  EXPECT_EQ(u48.Get(3), PackedUint48Column::kEscapeSentinel + 232ULL);
  EXPECT_EQ(u48.lo32().size(), 4u);
  EXPECT_EQ(u48.hi16().size(), 4u);
  EXPECT_EQ(u48.overflow().size(), 3u);
  EXPECT_GE(u48.capacity(), 4u);
  u48.PushBack(PackedUint48Column::kEscapeSentinel + 300ULL);
  u48.PushBack(PackedUint48Column::kEscapeSentinel + 400ULL);
  const size_t u48_bytes_before = u48.AllocatedBytes();
  EXPECT_GE(u48_bytes_before,
            u48.lo32().AllocatedBytes() + u48.hi16().AllocatedBytes() +
                5u * sizeof(PackedUint48Column::OverflowEntry));
  u48.shrink_to_fit();
  EXPECT_EQ(u48.AllocatedBytes(),
            u48.lo32().AllocatedBytes() + u48.hi16().AllocatedBytes() +
                5u * sizeof(PackedUint48Column::OverflowEntry));
  EXPECT_LT(u48.AllocatedBytes(), u48_bytes_before);
  EXPECT_EQ(u48.hi16().capacity(), 6u);
  EXPECT_EQ(u48.reserved_size(), 6u);
  u48.clear();
  EXPECT_TRUE(u48.empty());
  EXPECT_TRUE(u48.hi16().empty());
  EXPECT_TRUE(u48.overflow().empty());
  u48.PushBack(0x200000005ULL);
  EXPECT_EQ(u48.Get(0), 0x200000005ULL);
  u48.release();
  EXPECT_EQ(u48.AllocatedBytes(), 0u);
}

TEST(EscapeCodedPsColumnTest, AppendSpanSelfAliasingAndLifecycleEdgeCases) {
  EscapeCodedPsColumn dur;
  dur.AppendSpanInline({}, {}, 0);
  const uint32_t d_raw[] = {500u, EscapeCodedPsColumn::kEscapeSentinel};
  const EscapeCodedPsColumn::OverflowEntry d_ov[] = {
      {.index = 11,
       .duration_ps =
           static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 9ULL}};
  dur.AppendSpanInline(d_raw, d_ov, /*slice_row_offset=*/10);
  EXPECT_EQ(dur.Get(0), 500ULL);
  EXPECT_EQ(dur.Get(1),
            static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 9ULL);
  const uint32_t d_raw2[] = {10u, EscapeCodedPsColumn::kEscapeSentinel,
                             EscapeCodedPsColumn::kEscapeSentinel};
  const EscapeCodedPsColumn::OverflowEntry d_ov2[] = {
      {.index = 21,
       .duration_ps =
           static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 55ULL},
      {.index = 22,
       .duration_ps =
           static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) +
           66ULL}};
  dur.AppendSpanInline(d_raw2, d_ov2, /*slice_row_offset=*/20);
  EXPECT_EQ(
      dur.Get(3),
      static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 55ULL);
  EXPECT_EQ(
      dur.Get(4),
      static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 66ULL);
  dur.shrink_to_fit();
  // Self-aliasing 2-element overflow span from `dur.overflow()` (indices 3, 4
  // with slice_row_offset=2 -> offsets 1, 2 in d_raw2) forces reallocation
  // mid-loop and verifies staging prevents UAF under ASan.
  dur.AppendSpanInline(d_raw2, dur.overflow().subspan(1, 2),
                       /*slice_row_offset=*/2);
  EXPECT_EQ(
      dur.Get(6),
      static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 55ULL);
  EXPECT_EQ(
      dur.Get(7),
      static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 66ULL);
  dur.PushBack(static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) +
               99ULL);
  const size_t dur_bytes_before = dur.AllocatedBytes();
  EXPECT_GE(dur_bytes_before,
            dur.inline_ps().AllocatedBytes() +
                6u * sizeof(EscapeCodedPsColumn::OverflowEntry));
  dur.shrink_to_fit();
  EXPECT_EQ(dur.AllocatedBytes(),
            dur.inline_ps().AllocatedBytes() +
                6u * sizeof(EscapeCodedPsColumn::OverflowEntry));
  EXPECT_LT(dur.AllocatedBytes(), dur_bytes_before);
  EXPECT_EQ(dur.inline_ps().size(), 9u);
  EXPECT_EQ(dur.overflow().size(), 6u);
  EXPECT_GE(dur.capacity(), 9u);
  EXPECT_EQ(dur.reserved_size(), 9u);
  dur.clear();
  EXPECT_TRUE(dur.empty());
  EXPECT_TRUE(dur.overflow().empty());
  dur.PushBack(static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) +
               777ULL);
  EXPECT_EQ(
      dur.Get(0),
      static_cast<uint64_t>(EscapeCodedPsColumn::kEscapeSentinel) + 777ULL);
  dur.release();
  EXPECT_EQ(dur.AllocatedBytes(), 0u);
}

TEST(CeilDivPow2Test, ZeroAndBoundaryRounding) {
  EXPECT_EQ(CeilDivPow2<6>(0), 0u);
  EXPECT_EQ(CeilDivPow2<6>(65), 2u);
}

}  // namespace
}  // namespace traceviewer
