#include "frontend/app/components/trace_viewer_v2/timeline/packed_timeline_storage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {
namespace {

// Returns `span` unchanged unless it points into `vec`'s backing buffer, in
// which case it copies `span` into `staging` and returns a view of `staging`
// so subsequent mutations of `vec` cannot invalidate the input.
template <typename EntryT>
absl::Span<const EntryT> StageIfAliasing(absl::Span<const EntryT> span,
                                         const std::vector<EntryT>& vec,
                                         std::vector<EntryT>& staging) {
  // NOMUTANTS(LCR_FALSE): Fast-path skip for empty inputs; checking against an
  // empty range `[data, data)` yields identical output.
  if (span.empty() || vec.empty()) {
    return span;
  }
  const EntryT* const vec_begin = vec.data();
  // NOMUTANTS(AOR): For a 1-element span at the final element (`vec_end - 1`),
  // callers materialize the entry value before `push_back` can reallocate.
  const EntryT* const vec_end = vec_begin + vec.size();
  const EntryT* const span_ptr = span.data();
  const std::less_equal<const EntryT*> ptr_le;
  const std::less<const EntryT*> ptr_lt;
  // NOMUTANTS(LCR_TRUE): Unconditionally staging non-aliasing spans produces
  // identical entries; `false` (skipping alias copy) is killed under ASan.
  if (ptr_le(vec_begin, span_ptr) && ptr_lt(span_ptr, vec_end)) {
    staging.assign(span.begin(), span.end());
    return staging;
  }
  return span;
}

}  // namespace

std::vector<uint32_t> CompactionRankDirectory::Build(
    absl::Span<const uint64_t> words, size_t num_words,
    TotalSentinel total_sentinel) {
  const bool include_total_sentinel =
      (total_sentinel == TotalSentinel::kInclude);
  const size_t clamped_words = std::min(num_words, words.size());
  const size_t num_blocks = CeilDivPow2<kSuperblockWordShift>(num_words);
  std::vector<uint32_t> rank_dir(num_blocks + (include_total_sentinel ? 1 : 0),
                                 0);
  uint64_t running = 0;
  for (size_t b = 0; b < num_blocks; ++b) {
    DCHECK_LE(running, std::numeric_limits<uint32_t>::max());
    rank_dir[b] = static_cast<uint32_t>(running);
    const size_t w_begin = b << kSuperblockWordShift;
    const size_t w_end = std::min(clamped_words, w_begin + kWordsPerSuperblock);
    for (size_t w = w_begin; w < w_end; ++w) {
      running += static_cast<uint64_t>(absl::popcount(words[w]));
    }
  }
  if (include_total_sentinel) {
    DCHECK_LE(running, std::numeric_limits<uint32_t>::max());
    rank_dir[num_blocks] = static_cast<uint32_t>(running);
  }
  return rank_dir;
}

uint32_t SparseSelfTimes::AppendPs(size_t entry_index, uint64_t self_ps) {
  if (entry_index >= std::numeric_limits<uint32_t>::max() ||
      ABSL_PREDICT_FALSE(dense_mode_)) {
    return kNone;
  }
  if (size_ > 0 && entry_index <= sparse_entries_.back().entry_index) {
    return kNone;
  }
  block_max_entry_.clear();
  const uint32_t key = static_cast<uint32_t>(entry_index);
  if (ABSL_PREDICT_FALSE(self_ps >= kEscapeSentinel)) {
    sparse_entries_.push_back(
        SparseEntry{.entry_index = key, .inline_self_ps = kEscapeSentinel});
    overflow_.push_back(OverflowEntry{.key = key, .self_ps = self_ps});
  } else {
    sparse_entries_.push_back(SparseEntry{
        .entry_index = key,
        .inline_self_ps = static_cast<uint32_t>(self_ps),
    });
  }
  return static_cast<uint32_t>(size_++);
}

void SparseSelfTimes::AppendShifted(const SparseSelfTimes& src, size_t shift) {
  MergeShifted(/*release_src=*/nullptr, src, shift);
}

void SparseSelfTimes::AppendShifted(SparseSelfTimes&& src, size_t shift) {
  MergeShifted(&src, src, shift);
}

void SparseSelfTimes::MergeShifted(SparseSelfTimes* release_src,
                                   const SparseSelfTimes& src, size_t shift) {
  if (ABSL_PREDICT_FALSE(this == &src)) {
    const SparseSelfTimes copy = src;
    MergeShifted(/*release_src=*/nullptr, copy, shift);
    return;
  }
  // NOMUTANTS(ROR_BOUNDARY): At `shift == UINT32_MAX`, all shifted indices are
  // also rejected by the loop guard; `>=` avoids a wasm32 tautology.
  if (src.size_ == 0 || shift >= std::numeric_limits<uint32_t>::max() ||
      ABSL_PREDICT_FALSE(dense_mode_)) {
    if (release_src != nullptr) {
      release_src->release();
    }
    return;
  }
  block_max_entry_.clear();

  if (ABSL_PREDICT_FALSE(src.dense_mode_)) {
    MergeShiftedFromDense(release_src, src, shift);
  } else {
    const uint64_t first_shifted =
        static_cast<uint64_t>(src.sparse_entries_[0].entry_index) + shift;
    const uint64_t last_shifted =
        static_cast<uint64_t>(src.sparse_entries_.back().entry_index) + shift;
    // NOMUTANTS(LCR_FALSE): Falling back to the element-wise `else` path
    // produces identical entries; `last_shifted < UINT32_MAX` and
    // `first_shifted > back` ROR bounds are tested directly.
    if (ABSL_PREDICT_TRUE(
            last_shifted < std::numeric_limits<uint32_t>::max() &&
            (size_ == 0 ||
             first_shifted > sparse_entries_.back().entry_index))) {
      MergeShiftedFromSparseBulk(release_src, src,
                                 static_cast<uint32_t>(shift));
    } else {
      MergeShiftedFromSparseElementWise(release_src, src, shift);
    }
  }
  if (release_src != nullptr) {
    release_src->release();
  }
}

void SparseSelfTimes::MergeShiftedFromDense(SparseSelfTimes* release_src,
                                            const SparseSelfTimes& src,
                                            size_t shift) {
  size_t cur_page = 0;
  size_t page_pos = 0;
  const uint32_t* page_ptr = src.dense_inline_self_ps_.PageData(0);
  size_t ov_idx = 0;
  for (size_t w = 0; w < src.presence_words_.size(); ++w) {
    uint64_t word = src.presence_words_[w];
    while (word != 0) {
      if (page_pos == PagedPodArray<uint32_t>::kPageSize) {
        // NOMUTANTS(LCR_FALSE): Peak-heap incremental page release only;
        // `release_src->release()` in `MergeShifted` frees all pages
        // identically.
        if (release_src != nullptr) {
          // NOMUTANTS(SBR): Peak-heap incremental page release only.
          release_src->dense_inline_self_ps_.ReleasePage(cur_page);
        }
        ++cur_page;
        page_ptr = src.dense_inline_self_ps_.PageData(cur_page);
        page_pos = 0;
      }
      const int bit = absl::countr_zero(word);
      const uint32_t src_idx = static_cast<uint32_t>((w << 6) + bit);
      const uint64_t shifted = static_cast<uint64_t>(src_idx) + shift;
      const uint32_t inline_val = page_ptr[page_pos++];
      uint64_t full_ps = inline_val;
      if (inline_val == kEscapeSentinel) {
        DCHECK_LT(ov_idx, src.overflow_.size());
        DCHECK_EQ(src.overflow_[ov_idx].key, src_idx);
        full_ps = src.overflow_[ov_idx++].self_ps;
      }
      // NOMUTANTS(ROR_BOUNDARY,LCR_TRUE): Prevents 32-bit `size_t`
      // truncation before `AppendPs` on wasm32; `AppendPs` also rejects
      // `>= UINT32_MAX` on 64-bit.
      if (ABSL_PREDICT_TRUE(shifted < std::numeric_limits<uint32_t>::max())) {
        AppendPs(static_cast<size_t>(shifted), full_ps);
      }
      word &= (word - 1);
    }
  }
}

void SparseSelfTimes::MergeShiftedFromSparseBulk(SparseSelfTimes* release_src,
                                                 const SparseSelfTimes& src,
                                                 uint32_t shift32) {
  constexpr size_t kChunk = 1024;
  SparseEntry buf[kChunk];
  for (size_t p = 0; p < src.sparse_entries_.num_pages(); ++p) {
    const SparseEntry* page_ptr = src.sparse_entries_.PageData(p);
    const size_t page_cnt = src.sparse_entries_.PageCount(p);
    size_t pos = 0;
    while (pos < page_cnt) {
      const size_t take = std::min(kChunk, page_cnt - pos);
      for (size_t i = 0; i < take; ++i) {
        buf[i].entry_index = page_ptr[pos + i].entry_index + shift32;
        buf[i].inline_self_ps = page_ptr[pos + i].inline_self_ps;
      }
      sparse_entries_.AppendSpan(absl::Span<const SparseEntry>(buf, take));
      pos += take;
    }
    // NOMUTANTS(LCR_FALSE): Peak-heap incremental page release only;
    // `release_src->release()` in `MergeShifted` frees all pages identically.
    if (release_src != nullptr) {
      // NOMUTANTS(SBR): Peak-heap incremental page release only.
      release_src->sparse_entries_.ReleasePage(p);
    }
  }
  size_ = sparse_entries_.size();
  for (const OverflowEntry& ov : src.overflow_) {
    overflow_.push_back(
        OverflowEntry{.key = ov.key + shift32, .self_ps = ov.self_ps});
  }
}

void SparseSelfTimes::MergeShiftedFromSparseElementWise(
    SparseSelfTimes* release_src, const SparseSelfTimes& src, size_t shift) {
  size_t ov_idx = 0;
  for (size_t p = 0; p < src.sparse_entries_.num_pages(); ++p) {
    const SparseEntry* page_ptr = src.sparse_entries_.PageData(p);
    const size_t page_cnt = src.sparse_entries_.PageCount(p);
    for (size_t i = 0; i < page_cnt; ++i) {
      const SparseEntry& e = page_ptr[i];
      uint64_t full_ps = e.inline_self_ps;
      if (full_ps == kEscapeSentinel) {
        DCHECK_LT(ov_idx, src.overflow_.size());
        DCHECK_EQ(src.overflow_[ov_idx].key, e.entry_index);
        full_ps = src.overflow_[ov_idx++].self_ps;
      }
      const uint64_t shifted = static_cast<uint64_t>(e.entry_index) + shift;
      // NOMUTANTS(ROR_BOUNDARY,LCR_TRUE): Prevents 32-bit `size_t`
      // truncation before `AppendPs` on wasm32; `AppendPs` also rejects
      // `>= UINT32_MAX` on 64-bit.
      if (ABSL_PREDICT_TRUE(shifted < std::numeric_limits<uint32_t>::max())) {
        AppendPs(static_cast<size_t>(shifted), full_ps);
      }
    }
    // NOMUTANTS(LCR_FALSE): Peak-heap incremental page release only;
    // `release_src->release()` in `MergeShifted` frees all pages identically.
    if (release_src != nullptr) {
      // NOMUTANTS(SBR): Peak-heap incremental page release only.
      release_src->sparse_entries_.ReleasePage(p);
    }
  }
}

void SparseSelfTimes::Seal(size_t total_events) {
  if (size_ == 0) {
    release();
    return;
  }
  if (dense_mode_) {
    return;
  }
  const size_t max_idx_plus_one =
      static_cast<size_t>(sparse_entries_.back().entry_index) + 1;
  const size_t n = std::max(total_events, max_idx_plus_one);
  // Seal into dense mode when parent density reaches ceil(n / 28).
  if (total_events > 0 && size_ >= (n / 28) + ((n % 28) != 0 ? 1 : 0)) {
    const size_t num_words = CeilDivPow2<6>(n);
    presence_words_.assign(num_words, 0ULL);
    presence_words_.shrink_to_fit();
    // NOMUTANTS(SBR): Capacity preallocation hint only; stored values
    // identical.
    dense_inline_self_ps_.reserve(size_);
    constexpr size_t kChunk = 1024;
    uint32_t val_buf[kChunk];
    for (size_t p = 0; p < sparse_entries_.num_pages(); ++p) {
      const SparseEntry* page_ptr = sparse_entries_.PageData(p);
      const size_t page_cnt = sparse_entries_.PageCount(p);
      size_t pos = 0;
      while (pos < page_cnt) {
        const size_t take = std::min(kChunk, page_cnt - pos);
        for (size_t i = 0; i < take; ++i) {
          const uint32_t idx = page_ptr[pos + i].entry_index;
          presence_words_[idx >> 6] |= (uint64_t{1} << (idx & 63));
          val_buf[i] = page_ptr[pos + i].inline_self_ps;
        }
        dense_inline_self_ps_.AppendSpan(
            absl::Span<const uint32_t>(val_buf, take));
        pos += take;
      }
      // Release each 512 KiB SparseEntry page immediately after converting to
      // 256 KiB uint32_t inline storage so peak heap drops monotonically.
      // NOMUTANTS(SBR): Peak-heap incremental release only; `release()` below
      // frees all pages identically.
      sparse_entries_.ReleasePage(p);
    }
    sparse_entries_.release();
    std::vector<uint32_t>().swap(block_max_entry_);
    dense_inline_self_ps_.shrink_to_fit();

    rank_l1_ = CompactionRankDirectory::Build(presence_words_, num_words);
    // NOMUTANTS(SBR): Defensive compaction hint after exact-size Build().
    rank_l1_.shrink_to_fit();
    overflow_.shrink_to_fit();
    dense_mode_ = true;
    return;
  }

  std::vector<uint64_t>().swap(presence_words_);
  std::vector<uint32_t>().swap(rank_l1_);
  dense_inline_self_ps_.release();
  sparse_entries_.shrink_to_fit();
  overflow_.shrink_to_fit();
  const size_t num_blocks = CeilDivPow2<6>(size_);
  block_max_entry_.resize(num_blocks);
  for (size_t b = 0; b < num_blocks; ++b) {
    const size_t last = std::min(size_ - 1, (b << 6) + 63);
    block_max_entry_[b] = sparse_entries_[last].entry_index;
  }
  block_max_entry_.shrink_to_fit();
}

void SparseSelfTimes::shrink_to_fit() {
  sparse_entries_.shrink_to_fit();
  block_max_entry_.shrink_to_fit();
  presence_words_.shrink_to_fit();
  rank_l1_.shrink_to_fit();
  dense_inline_self_ps_.shrink_to_fit();
  overflow_.shrink_to_fit();
}

std::optional<uint64_t> SparseSelfTimes::FindPs(size_t entry_index) const {
  // NOMUTANTS(ROR_BOUNDARY): Valid entries have `entry_index < UINT32_MAX`, so
  // `>=` vs `>` at `UINT32_MAX` returns `nullopt`; `>=` avoids wasm32
  // tautology.
  if (size_ == 0 || entry_index >= std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  const uint32_t target = static_cast<uint32_t>(entry_index);
  if (dense_mode_) {
    const size_t word_idx = entry_index >> 6;
    if (word_idx >= presence_words_.size()) {
      return std::nullopt;
    }
    const uint64_t word = presence_words_[word_idx];
    const uint64_t bit = uint64_t{1} << (entry_index & 63);
    if ((word & bit) == 0) {
      return std::nullopt;
    }
    const uint32_t rank =
        CompactionRankDirectory::RankOf(presence_words_, rank_l1_, entry_index);
    const uint32_t val = dense_inline_self_ps_[rank];
    if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
      return LookupOverflow(target);
    }
    return static_cast<uint64_t>(val);
  }

  // NOMUTANTS(LCR_FALSE): Optional block-max lookup index; unindexed binary
  // search below returns identical results.
  if (!block_max_entry_.empty()) {
    const std::vector<uint32_t>::const_iterator it =
        absl::c_lower_bound(block_max_entry_, target);
    if (it == block_max_entry_.end()) {
      return std::nullopt;
    }
    const size_t blk = static_cast<size_t>(it - block_max_entry_.begin());
    const size_t lo = blk << 6;
    const size_t hi = std::min(size_, lo + 64);
    const SparseEntry* page_ptr =
        sparse_entries_.PageData(lo >> PagedPodArray<SparseEntry>::kPageBits);
    const size_t page_lo = lo & PagedPodArray<SparseEntry>::kPageMask;
    const size_t page_hi = page_lo + (hi - lo);
    size_t l = page_lo;
    size_t r = page_hi;
    while (l < r) {
      const size_t mid = l + ((r - l) >> 1);
      if (page_ptr[mid].entry_index < target) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    DCHECK_LT(l, page_hi);
    if (page_ptr[l].entry_index == target) {
      const uint32_t val = page_ptr[l].inline_self_ps;
      if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
        return LookupOverflow(target);
      }
      return static_cast<uint64_t>(val);
    }
    return std::nullopt;
  }

  size_t lo = 0;
  size_t hi = size_;
  while (lo < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    if (sparse_entries_[mid].entry_index < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < size_ && sparse_entries_[lo].entry_index == target) {
    const uint32_t val = sparse_entries_[lo].inline_self_ps;
    if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
      return LookupOverflow(target);
    }
    return static_cast<uint64_t>(val);
  }
  return std::nullopt;
}

std::optional<uint64_t> SparseSelfTimes::FindPsSequential(
    size_t entry_index, size_t& cursor) const {
  if (size_ == 0 || entry_index >= std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  if (dense_mode_) {
    return FindPs(entry_index);
  }
  const uint32_t target = static_cast<uint32_t>(entry_index);
  while (cursor < size_ && sparse_entries_[cursor].entry_index < target) {
    ++cursor;
  }
  if (cursor < size_ && sparse_entries_[cursor].entry_index == target) {
    const uint32_t val = sparse_entries_[cursor++].inline_self_ps;
    if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
      return LookupOverflow(target);
    }
    return static_cast<uint64_t>(val);
  }
  return std::nullopt;
}

std::optional<Microseconds> SparseSelfTimes::Find(size_t entry_index) const {
  const std::optional<uint64_t> ps = FindPs(entry_index);
  if (!ps.has_value()) {
    return std::nullopt;
  }
  return static_cast<double>(*ps) / 1e6;
}

void SparseSelfTimes::clear() {
  sparse_entries_.clear();
  block_max_entry_.clear();
  presence_words_.clear();
  rank_l1_.clear();
  dense_inline_self_ps_.clear();
  overflow_.clear();
  size_ = 0;
  dense_mode_ = false;
}

void SparseSelfTimes::release() {
  sparse_entries_.release();
  std::vector<uint32_t>().swap(block_max_entry_);
  std::vector<uint64_t>().swap(presence_words_);
  std::vector<uint32_t>().swap(rank_l1_);
  dense_inline_self_ps_.release();
  std::vector<OverflowEntry>().swap(overflow_);
  size_ = 0;
  dense_mode_ = false;
}

size_t SparseSelfTimes::AllocatedBytes() const {
  return sparse_entries_.AllocatedBytes() +
         block_max_entry_.capacity() * sizeof(uint32_t) +
         presence_words_.capacity() * sizeof(uint64_t) +
         rank_l1_.capacity() * sizeof(uint32_t) +
         dense_inline_self_ps_.AllocatedBytes() +
         overflow_.capacity() * sizeof(OverflowEntry);
}

uint64_t SparseSelfTimes::LookupOverflow(uint32_t key) const {
  const std::vector<OverflowEntry>::const_iterator it = absl::c_lower_bound(
      overflow_, key,
      [](const OverflowEntry& e, uint32_t k) { return e.key < k; });
  DCHECK(it != overflow_.end());
  DCHECK_EQ(it->key, key);
  return it->self_ps;
}

void EntryBitset::InsertRange(size_t begin, size_t end) {
  if (begin >= end) return;
  const size_t first_word = begin >> 6;
  const size_t last_word = (end - 1) >> 6;
  if (last_word >= words_.size()) {
    words_.resize(last_word + 1, 0);
  }
  min_dirty_word_ = std::min(min_dirty_word_, first_word);
  max_dirty_word_ = std::max(max_dirty_word_, last_word);
  const uint64_t low_mask = ~uint64_t{0} << (begin & 63);
  const size_t end_rem = end & 63;
  const uint64_t high_mask =
      (end_rem == 0) ? ~uint64_t{0} : ((uint64_t{1} << end_rem) - 1);
  if (first_word == last_word) {
    const uint64_t added = (low_mask & high_mask) & ~words_[first_word];
    words_[first_word] |= added;
    size_ += static_cast<size_t>(absl::popcount(added));
    return;
  }
  const uint64_t first_added = low_mask & ~words_[first_word];
  words_[first_word] |= first_added;
  size_ += static_cast<size_t>(absl::popcount(first_added));
  for (size_t w = first_word + 1; w < last_word; ++w) {
    size_ += 64 - static_cast<size_t>(absl::popcount(words_[w]));
    words_[w] = ~uint64_t{0};
  }
  const uint64_t last_added = high_mask & ~words_[last_word];
  words_[last_word] |= last_added;
  size_ += static_cast<size_t>(absl::popcount(last_added));
}

void EntryBitset::clear() {
  if (size_ != 0) {
    std::memset(words_.data() + min_dirty_word_, 0,
                (max_dirty_word_ - min_dirty_word_ + 1) * sizeof(uint64_t));
  }
  size_ = 0;
  // NOMUTANTS(SBR): Resets dirty-range lower bound to skip leading zero words.
  min_dirty_word_ = std::numeric_limits<size_t>::max();
  // NOMUTANTS(SBR): Resets dirty-range upper bound to skip trailing zero words.
  max_dirty_word_ = 0;
}

void EntryBitset::release() {
  std::vector<uint64_t>().swap(words_);
  size_ = 0;
  min_dirty_word_ = std::numeric_limits<size_t>::max();
  max_dirty_word_ = 0;
}

EntryBitset::WordRange EntryBitset::ComputeWordRange(size_t begin,
                                                     size_t end) const {
  // NOMUTANTS(AOR): Dirty lower-bound clamp skips leading zero words only;
  // scanning from word 0 produces identical set bits (when empty,
  // `min_dirty_word_ == SIZE_MAX` ensures `min_bit > max_bit`).
  const uint64_t min_bit = static_cast<uint64_t>(min_dirty_word_) << 6;
  const uint64_t max_bit = static_cast<uint64_t>(max_dirty_word_ + 1) << 6;
  const uint64_t clamped_begin =
      std::max(static_cast<uint64_t>(begin), min_bit);
  const uint64_t clamped_end = std::min(static_cast<uint64_t>(end), max_bit);
  if (clamped_begin >= clamped_end) return {};
  const size_t end_rem = static_cast<size_t>(clamped_end & 63);
  return {
      .first_word = static_cast<size_t>(clamped_begin >> 6),
      .last_word = static_cast<size_t>((clamped_end - 1) >> 6),
      .low_mask = ~uint64_t{0} << (clamped_begin & 63),
      .high_mask =
          (end_rem == 0) ? ~uint64_t{0} : ((uint64_t{1} << end_rem) - 1),
      .empty = false,
  };
}

void PackedUint48Column::AppendSpanInline(
    absl::Span<const uint32_t> lo_span, absl::Span<const uint16_t> hi_span,
    absl::Span<const OverflowEntry> slice_overflow, uint32_t slice_row_offset) {
  DCHECK_EQ(lo_span.size(), hi_span.size());
  DCHECK_LE(
      lo_span.size(),
      static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - lo32_.size());
  std::vector<OverflowEntry> staged_overflow;
  const absl::Span<const OverflowEntry> safe_overflow =
      StageIfAliasing(slice_overflow, overflow_, staged_overflow);
  const uint32_t global_base = static_cast<uint32_t>(lo32_.size());
  lo32_.AppendSpan(lo_span);
  hi16_.AppendSpan(hi_span);
  for (const OverflowEntry& ov : safe_overflow) {
    DCHECK_GE(ov.index, slice_row_offset);
    DCHECK_LT(static_cast<size_t>(ov.index - slice_row_offset), lo_span.size());
    const uint32_t global_idx = global_base + (ov.index - slice_row_offset);
    DCHECK(overflow_.empty() || global_idx > overflow_.back().index);
    DCHECK_EQ((static_cast<uint64_t>(hi16_[global_idx]) << 32) |
                  static_cast<uint64_t>(lo32_[global_idx]),
              kEscapeSentinel);
    overflow_.push_back(OverflowEntry{
        .index = global_idx,
        .rel_ps = ov.rel_ps,
    });
  }
}

void PackedUint48Column::AppendSpanRawWithPrebuiltOverflow(
    absl::Span<const uint32_t> lo_span, absl::Span<const uint16_t> hi_span,
    absl::Span<const OverflowEntry> global_overflow) {
  AppendSpanInline(lo_span, hi_span, global_overflow,
                   static_cast<uint32_t>(lo32_.size()));
}

void PackedUint48Column::shrink_to_fit() {
  lo32_.shrink_to_fit();
  hi16_.shrink_to_fit();
  overflow_.shrink_to_fit();
}

void PackedUint48Column::clear() {
  lo32_.clear();
  hi16_.clear();
  overflow_.clear();
}

void PackedUint48Column::release() {
  lo32_.release();
  hi16_.release();
  std::vector<OverflowEntry>().swap(overflow_);
}

size_t PackedUint48Column::AllocatedBytes() const {
  return lo32_.AllocatedBytes() + hi16_.AllocatedBytes() +
         overflow_.capacity() * sizeof(OverflowEntry);
}

void PackedUint48Column::Rebase(uint64_t delta_ps) {
  // NOMUTANTS(LCR_FALSE): Fast-path skip when `delta_ps == 0`; full pass adds 0
  // identically.
  if (delta_ps == 0) return;
  const size_t prev_overflow_size = overflow_.size();
  for (OverflowEntry& entry : overflow_) {
    DCHECK_LE(entry.rel_ps, std::numeric_limits<uint64_t>::max() - delta_ps);
    entry.rel_ps += delta_ps;
  }
  const size_t num_pages = lo32_.num_pages();
  for (size_t p = 0; p < num_pages; ++p) {
    uint32_t* lo_ptr = lo32_.MutablePageData(p);
    uint16_t* hi_ptr = hi16_.MutablePageData(p);
    const size_t cnt = lo32_.PageCount(p);
    const size_t base = p << PagedPodArray<uint32_t>::kPageBits;
    for (size_t j = 0; j < cnt; ++j) {
      // NOMUTANTS(BOR_DISJOINT): Disjoint bit ranges `[47..32]` and `[31..0]`,
      // so `|` and `^` are mathematically identical (`|` -> `&` stays killed).
      const uint64_t val = (static_cast<uint64_t>(hi_ptr[j]) << 32) | lo_ptr[j];
      if (val != kEscapeSentinel) {
        DCHECK_LE(val, std::numeric_limits<uint64_t>::max() - delta_ps);
        const uint64_t new_val = val + delta_ps;
        if (ABSL_PREDICT_FALSE(new_val >= kEscapeSentinel)) {
          lo_ptr[j] = 0xFFFFFFFFU;
          hi_ptr[j] = 0xFFFFU;
          overflow_.push_back(OverflowEntry{
              .index = static_cast<uint32_t>(base + j),
              .rel_ps = new_val,
          });
        } else {
          lo_ptr[j] = static_cast<uint32_t>(new_val & 0xFFFFFFFFU);
          hi_ptr[j] = static_cast<uint16_t>(new_val >> 32);
        }
      }
    }
  }
  // NOMUTANTS(ROR_BOUNDARY,LCR_TRUE): Fast-path skip when `overflow_` is
  // already sorted; sorting an already-sorted vector produces identical order.
  if (prev_overflow_size > 0 && overflow_.size() > prev_overflow_size) {
    absl::c_sort(overflow_, [](const OverflowEntry& a, const OverflowEntry& b) {
      return a.index < b.index;
    });
  }
}

uint64_t PackedUint48Column::LookupOverflow(uint32_t target_idx) const {
  const std::vector<OverflowEntry>::const_iterator it = absl::c_lower_bound(
      overflow_, target_idx,
      [](const OverflowEntry& e, uint32_t idx) { return e.index < idx; });
  DCHECK(it != overflow_.end());
  DCHECK_EQ(it->index, target_idx);
  return it->rel_ps;
}

void EscapeCodedPsColumn::AppendSpanInline(
    absl::Span<const uint32_t> dur_span,
    absl::Span<const OverflowEntry> slice_overflow, uint32_t slice_row_offset) {
  DCHECK_LE(dur_span.size(),
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()) -
                inline_ps_.size());
  std::vector<OverflowEntry> staged_overflow;
  const absl::Span<const OverflowEntry> safe_overflow =
      StageIfAliasing(slice_overflow, overflow_, staged_overflow);
  const uint32_t global_base = static_cast<uint32_t>(inline_ps_.size());
  inline_ps_.AppendSpan(dur_span);
  for (const OverflowEntry& ov : safe_overflow) {
    DCHECK_GE(ov.index, slice_row_offset);
    DCHECK_LT(static_cast<size_t>(ov.index - slice_row_offset),
              dur_span.size());
    const uint32_t global_idx = global_base + (ov.index - slice_row_offset);
    DCHECK(overflow_.empty() || global_idx > overflow_.back().index);
    DCHECK_EQ(inline_ps_[global_idx], kEscapeSentinel);
    overflow_.push_back(OverflowEntry{
        .index = global_idx,
        .duration_ps = ov.duration_ps,
    });
  }
}

void EscapeCodedPsColumn::shrink_to_fit() {
  inline_ps_.shrink_to_fit();
  overflow_.shrink_to_fit();
}

void EscapeCodedPsColumn::clear() {
  inline_ps_.clear();
  overflow_.clear();
}

void EscapeCodedPsColumn::release() {
  inline_ps_.release();
  std::vector<OverflowEntry>().swap(overflow_);
}

size_t EscapeCodedPsColumn::AllocatedBytes() const {
  return inline_ps_.AllocatedBytes() +
         overflow_.capacity() * sizeof(OverflowEntry);
}

uint64_t EscapeCodedPsColumn::LookupOverflow(uint32_t target_idx) const {
  const std::vector<OverflowEntry>::const_iterator it = absl::c_lower_bound(
      overflow_, target_idx,
      [](const OverflowEntry& e, uint32_t idx) { return e.index < idx; });
  DCHECK(it != overflow_.end());
  DCHECK_EQ(it->index, target_idx);
  return it->duration_ps;
}

void SparseUidColumn::Append(uint32_t event_index, uint32_t uid) {
  if (uid == 0) return;
  // NOMUTANTS(LCR_FALSE): O(1) monotonic append fast path; `InsertSorted`
  // requires `event_index <= indices_.back()` (verified by `DCHECK` / ASan).
  if (indices_.empty() || event_index > indices_.back()) {
    indices_.push_back(event_index);
    uids_.push_back(uid);
    max_uid_ = std::max(max_uid_, uid);
  } else {
    InsertSorted(event_index, uid);
  }
}

void SparseUidColumn::InsertSorted(uint32_t event_index, uint32_t uid) {
  const std::vector<uint32_t>::iterator it =
      absl::c_lower_bound(indices_, event_index);
  DCHECK(it != indices_.end());
  const size_t pos = static_cast<size_t>(it - indices_.begin());
  if (*it == event_index) {
    const uint32_t old_uid = uids_[pos];
    uids_[pos] = uid;
    // NOMUTANTS(ROR_BOUNDARY): When `uid == max_uid_`, `RecomputeMaxUid()`
    // also yields `max_uid_`.
    if (uid >= max_uid_) {
      max_uid_ = uid;
    } else if (old_uid == max_uid_) {  // NOMUTANTS(LCR_TRUE): Unnecessary
                                       // recompute yields identical `max_uid_`.
      RecomputeMaxUid();
    }
    return;
  }
  indices_.insert(it, event_index);
  uids_.insert(uids_.begin() + static_cast<std::ptrdiff_t>(pos), uid);
  max_uid_ = std::max(max_uid_, uid);
}

std::optional<uint32_t> SparseUidColumn::Find(uint32_t event_index) const {
  const std::vector<uint32_t>::const_iterator it =
      absl::c_lower_bound(indices_, event_index);
  if (it != indices_.end() && *it == event_index) {
    return uids_[static_cast<size_t>(it - indices_.begin())];
  }
  return std::nullopt;
}

void SparseUidColumn::RemapCompacted(const EntryBitset& kept,
                                     absl::Span<const uint32_t> rank_dir,
                                     size_t old_n) {
  size_t surviving = 0;
  for (const uint32_t old_idx : indices_) {
    if (old_idx < old_n && kept.ContainsIndex(old_idx)) {
      ++surviving;
    }
  }
  const absl::Span<const uint64_t> words = kept.words();
  std::vector<uint32_t> new_indices;
  std::vector<uint32_t> new_uids;
  new_indices.reserve(surviving);
  new_uids.reserve(surviving);
  uint32_t new_max_uid = 0;
  for (size_t i = 0; i < indices_.size(); ++i) {
    const uint32_t old_idx = indices_[i];
    if (old_idx < old_n && kept.ContainsIndex(old_idx)) {
      new_indices.push_back(
          CompactionRankDirectory::RankOf(words, rank_dir, old_idx));
      const uint32_t uid = uids_[i];
      new_uids.push_back(uid);
      new_max_uid = std::max(new_max_uid, uid);
    }
  }
  indices_.swap(new_indices);
  uids_.swap(new_uids);
  max_uid_ = new_max_uid;
}

void SparseUidColumn::TruncateFrom(uint32_t new_size) {
  const std::vector<uint32_t>::iterator it =
      absl::c_lower_bound(indices_, new_size);
  // NOMUTANTS(LCR_FALSE): Fast-path skip; resizing to current size and
  // recomputing `max_uid_` is a no-op.
  if (it == indices_.end()) return;
  const size_t keep_count = static_cast<size_t>(it - indices_.begin());
  indices_.resize(keep_count);
  uids_.resize(keep_count);
  RecomputeMaxUid();
}

void SparseUidColumn::AppendShifted(const SparseUidColumn& other,
                                    uint32_t offset) {
  constexpr uint32_t kMaxIndex = std::numeric_limits<uint32_t>::max();
  const uint32_t max_src_index = kMaxIndex - offset;
  const size_t valid_n =
      static_cast<size_t>(absl::c_upper_bound(other.indices_, max_src_index) -
                          other.indices_.begin());
  if (valid_n == 0) return;

  const uint32_t first_shifted = other.indices_[0] + offset;
  // NOMUTANTS(LCR_FALSE): O(K) monotonic append fast path; falling back to the
  // two-pointer merge below produces identical entries (`>` -> `>=` ROR is
  // tested directly).
  if (indices_.empty() || first_shifted > indices_.back()) {
    for (size_t i = 0; i < valid_n; ++i) {
      indices_.push_back(other.indices_[i] + offset);
      const uint32_t uid = other.uids_[i];
      uids_.push_back(uid);
      max_uid_ = std::max(max_uid_, uid);
    }
  } else {
    // O(M + K) two-pointer merge with source-wins replacement on duplicate
    // keys.
    std::vector<uint32_t> merged_indices;
    std::vector<uint32_t> merged_uids;
    // NOMUTANTS(SBR): Local merge buffer capacity hint only; merged output
    // identical.
    merged_indices.reserve(indices_.size() + valid_n);
    // NOMUTANTS(SBR): Local merge buffer capacity hint only; merged output
    // identical.
    merged_uids.reserve(uids_.size() + valid_n);
    uint32_t merged_max_uid = 0;
    size_t dst_i = 0;
    size_t src_i = 0;
    while (dst_i < indices_.size() && src_i < valid_n) {
      const uint32_t dst_idx = indices_[dst_i];
      const uint32_t src_idx = other.indices_[src_i] + offset;
      uint32_t out_idx = 0;
      uint32_t out_uid = 0;
      if (dst_idx < src_idx) {
        out_idx = dst_idx;
        out_uid = uids_[dst_i++];
      } else if (src_idx < dst_idx) {
        out_idx = src_idx;
        out_uid = other.uids_[src_i++];
      } else {
        out_idx = src_idx;
        out_uid = other.uids_[src_i++];
        ++dst_i;
      }
      merged_indices.push_back(out_idx);
      merged_uids.push_back(out_uid);
      merged_max_uid = std::max(merged_max_uid, out_uid);
    }
    while (dst_i < indices_.size()) {
      const uint32_t out_uid = uids_[dst_i];
      merged_indices.push_back(indices_[dst_i++]);
      merged_uids.push_back(out_uid);
      merged_max_uid = std::max(merged_max_uid, out_uid);
    }
    while (src_i < valid_n) {
      const uint32_t out_uid = other.uids_[src_i];
      merged_indices.push_back(other.indices_[src_i++] + offset);
      merged_uids.push_back(out_uid);
      merged_max_uid = std::max(merged_max_uid, out_uid);
    }
    indices_.swap(merged_indices);
    uids_.swap(merged_uids);
    max_uid_ = merged_max_uid;
  }
}

void SparseUidColumn::clear() {
  indices_.clear();
  uids_.clear();
  max_uid_ = 0;
}

void SparseUidColumn::release() {
  std::vector<uint32_t>().swap(indices_);
  std::vector<uint32_t>().swap(uids_);
  max_uid_ = 0;
}

void SparseUidColumn::shrink_to_fit() {
  indices_.shrink_to_fit();
  uids_.shrink_to_fit();
}

size_t SparseUidColumn::AllocatedBytes() const {
  return (indices_.capacity() + uids_.capacity()) * sizeof(uint32_t);
}

void SparseUidColumn::RecomputeMaxUid() {
  uint32_t m = 0;
  for (const uint32_t u : uids_) {
    m = std::max(m, u);
  }
  max_uid_ = m;
}

}  // namespace traceviewer
