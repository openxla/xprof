#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_PACKED_TIMELINE_STORAGE_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_PACKED_TIMELINE_STORAGE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/optimization.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/types/span.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

// Overflow-safe ceil(n / 2^Shift) that avoids `n + (2^Shift - 1)` wraparound
// on 32-bit targets such as wasm32.
template <size_t Shift>
constexpr size_t CeilDivPow2(size_t n) {
  return n == 0 ? 0 : ((n - 1) >> Shift) + 1;
}

// 512-bit (8 x 64-bit word) superblock rank directory for O(1) prefix popcount
// queries over bitset words.
struct CompactionRankDirectory {
  enum class TotalSentinel { kOmit, kInclude };

  static constexpr size_t kWordsPerSuperblock = 8;
  static constexpr size_t kSuperblockWordShift = 3;

  // Builds prefix popcount entries (one per 8 words, plus an optional trailing
  // total entry when `total_sentinel` is `TotalSentinel::kInclude`) over the
  // first `num_words` of `words`. Requires the total number of set bits across
  // the scanned words to be < 2^32.
  static std::vector<uint32_t> Build(
      absl::Span<const uint64_t> words, size_t num_words,
      TotalSentinel total_sentinel = TotalSentinel::kOmit);

  // Returns the number of set bits strictly before `idx` in `words`. Safe for
  // empty directories, endpoints at or past `words.size() * 64`, directories
  // without a trailing total sentinel, and lazily grown short bitsets.
  static uint32_t RankOf(absl::Span<const uint64_t> words,
                         absl::Span<const uint32_t> rank_dir, size_t idx) {
    if (rank_dir.empty()) {
      return 0;
    }
    const size_t w_idx = idx >> 6;
    const size_t sb = w_idx >> kSuperblockWordShift;
    const size_t clamped_sb = std::min(sb, rank_dir.size() - 1);
    uint32_t rank = rank_dir[clamped_sb];
    const size_t w_begin = clamped_sb << kSuperblockWordShift;
    const size_t w_end = std::min(w_idx, words.size());
    for (size_t w = w_begin; w < w_end; ++w) {
      rank += static_cast<uint32_t>(absl::popcount(words[w]));
    }
    const size_t bit = idx & 63;
    if (bit != 0 && w_idx < words.size()) {
      rank += static_cast<uint32_t>(
          absl::popcount(words[w_idx] & ((uint64_t{1} << bit) - 1)));
    }
    return rank;
  }
};

namespace internal {

// Shared sorted, disjoint, half-open run list keyed by `uint32_t` entry
// indices. Parameterized by the run struct type, its value member pointer, and
// whether zero values are omitted.
template <typename RunT, typename ValueT, ValueT RunT::* kValueField,
          bool kSkipZero>
class DisjointRunsStorage {
 public:
  void Append(size_t index, ValueT value) {
    AppendRange(index, index + 1, value);
  }

  void AppendRange(size_t begin, size_t end, ValueT value) {
    if constexpr (kSkipZero) {
      if (value == 0) {
        return;
      }
    }
    if (begin >= end || end > std::numeric_limits<uint32_t>::max() ||
        (!runs_.empty() && begin < runs_.back().end)) {
      return;
    }
    const uint32_t b = static_cast<uint32_t>(begin);
    const uint32_t e = static_cast<uint32_t>(end);
    if (!runs_.empty() && runs_.back().end == b &&
        runs_.back().*kValueField == value) {
      runs_.back().end = e;
      return;
    }
    RunT run;
    run.begin = b;
    run.end = e;
    run.*kValueField = value;
    runs_.push_back(run);
  }

  std::optional<ValueT> Find(size_t index) const {
    const typename std::vector<RunT>::const_iterator it = absl::c_upper_bound(
        runs_, index, [](size_t i, const RunT& run) { return i < run.begin; });
    if (it == runs_.begin()) {
      return std::nullopt;
    }
    const typename std::vector<RunT>::const_iterator prev_it = std::prev(it);
    if (index >= prev_it->end) {
      return std::nullopt;
    }
    return (*prev_it).*kValueField;
  }

  // Truncates runs at or after `start_index`. Valid runs satisfy
  // `end <= UINT32_MAX`, so `>=` vs `>` at `UINT32_MAX` is identical and `>=`
  // avoids a wasm32 tautology.
  void TruncateFrom(size_t start_index) {
    constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    if (start_index >= kMaxU32) return;  // NOMUTANTS(ROR_BOUNDARY): end<=max.
    const uint32_t cut = static_cast<uint32_t>(start_index);
    while (!runs_.empty() && runs_.back().begin >= cut) {
      runs_.pop_back();
    }
    if (!runs_.empty()) {
      runs_.back().end = std::min(runs_.back().end, cut);
    }
  }

  // Appends runs from `src` shifted by `shift` with values remapped via
  // `remap_fn`. Safe when `this == &src`: snapshots the pre-loop final run so
  // coalescing into `runs_.back()` cannot mutate the final unread source run.
  // Every valid run has `end >= 1`, so `shift == UINT32_MAX` is also skipped by
  // the loop overflow guard; `>=` avoids a wasm32 tautology.
  template <typename RemapFn>
  void AppendRemappedShiftedRuns(const DisjointRunsStorage& src, size_t shift,
                                 RemapFn&& remap_fn) {
    const size_t src_size = src.runs_.size();
    constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    if (src_size == 0 || shift >= kMaxU32) {  // NOMUTANTS(ROR_BOUNDARY).
      return;
    }
    const RunT orig_last = src.runs_.back();
    for (size_t i = 0; i < src_size; ++i) {
      const RunT run = (i + 1 == src_size) ? orig_last : src.runs_[i];
      const ValueT mapped_val = remap_fn(run.*kValueField);
      const uint64_t shifted_begin = static_cast<uint64_t>(run.begin) + shift;
      const uint64_t shifted_end = static_cast<uint64_t>(run.end) + shift;
      // NOMUTANTS(LCR_FALSE): Prevents 32-bit `size_t` truncation before
      // `AppendRange` on wasm32; `AppendRange` also rejects `> UINT32_MAX` on
      // 64-bit (`>` -> `>=` boundary stays tested).
      if (ABSL_PREDICT_FALSE(shifted_end > kMaxU32)) {
        continue;
      }
      AppendRange(static_cast<size_t>(shifted_begin),
                  static_cast<size_t>(shifted_end), mapped_val);
    }
  }

  void AppendShiftedRuns(const DisjointRunsStorage& src, size_t shift) {
    AppendRemappedShiftedRuns(src, shift, [](ValueT v) { return v; });
  }

  bool empty() const { return runs_.empty(); }
  void clear() { runs_.clear(); }
  void shrink_to_fit() { runs_.shrink_to_fit(); }
  void release() { std::vector<RunT>().swap(runs_); }
  size_t AllocatedBytes() const { return runs_.capacity() * sizeof(RunT); }
  absl::Span<const RunT> runs() const { return runs_; }

  friend bool operator==(const DisjointRunsStorage& a,
                         const DisjointRunsStorage& b) {
    return a.runs_ == b.runs_;
  }

 private:
  std::vector<RunT> runs_;
};

}  // namespace internal

// Group IDs of flame-chart entries, stored as sorted, disjoint, half-open
// runs of entry indices that share one group ID. An entry index outside
// every run has no group ID.
class GroupIdRuns {
 public:
  struct Run {
    uint32_t begin = 0;  // First entry index of the run.
    uint32_t end = 0;    // One past the last entry index of the run.
    int64_t group_id = 0;
    friend bool operator==(const Run& a, const Run& b) {
      return a.begin == b.begin && a.end == b.end && a.group_id == b.group_id;
    }
    friend bool operator!=(const Run& a, const Run& b) { return !(a == b); }
  };

  // Records `group_id` for entry `index`. Indices must strictly increase
  // across calls; gaps mean "no group ID".
  void Append(size_t index, int64_t group_id) {
    storage_.Append(index, group_id);
  }

  // Records `group_id` for the half-open entry range `[begin, end)`. Ranges
  // must be non-empty (`begin < end`), fit within `uint32_t` indices
  // (`end <= UINT32_MAX`), and start at or after the end of the previous run.
  void AppendRange(size_t begin, size_t end, int64_t group_id) {
    storage_.AppendRange(begin, end, group_id);
  }

  // Returns the group ID of entry `index`, or nullopt if it has none.
  std::optional<int64_t> Find(size_t index) const {
    return storage_.Find(index);
  }

  // Truncates all entries at or after `start_index` in-place.
  void TruncateFrom(size_t start_index) { storage_.TruncateFrom(start_index); }

  // Appends all runs from `src` with `begin + shift` and `end + shift`,
  // merging adjacent runs with matching `group_id`.
  void AppendShiftedRuns(const GroupIdRuns& src, size_t shift) {
    storage_.AppendShiftedRuns(src.storage_, shift);
  }

  bool empty() const { return storage_.empty(); }
  void clear() { storage_.clear(); }
  void shrink_to_fit() { storage_.shrink_to_fit(); }
  void release() { storage_.release(); }
  size_t AllocatedBytes() const { return storage_.AllocatedBytes(); }
  absl::Span<const Run> runs() const { return storage_.runs(); }

  friend bool operator==(const GroupIdRuns& a, const GroupIdRuns& b) {
    return a.storage_ == b.storage_;
  }
  friend bool operator!=(const GroupIdRuns& a, const GroupIdRuns& b) {
    return !(a == b);
  }

 private:
  internal::DisjointRunsStorage<Run, int64_t, &Run::group_id,
                                /*kSkipZero=*/false>
      storage_;
};
static_assert(sizeof(GroupIdRuns::Run) == 16);

// Non-zero table indices (such as HLO op or HLO module indices) of
// flame-chart entries, stored as sorted, disjoint, half-open runs of entry
// indices that share one uint32_t value. An entry index outside every run
// has value 0.
class IndexRuns {
 public:
  struct Run {
    uint32_t begin = 0;  // First entry index of the run.
    uint32_t end = 0;    // One past the last entry index of the run.
    uint32_t value = 0;
    friend bool operator==(const Run& a, const Run& b) {
      return a.begin == b.begin && a.end == b.end && a.value == b.value;
    }
    friend bool operator!=(const Run& a, const Run& b) { return !(a == b); }
  };

  void Append(size_t index, uint32_t value) { storage_.Append(index, value); }

  void AppendRange(size_t begin, size_t end, uint32_t value) {
    storage_.AppendRange(begin, end, value);
  }

  std::optional<uint32_t> Find(size_t index) const {
    return storage_.Find(index);
  }

  // Truncates all entries at or after `start_index` in-place.
  void TruncateFrom(size_t start_index) { storage_.TruncateFrom(start_index); }

  // Appends all runs from `src` with `begin + shift` and `end + shift`,
  // merging adjacent runs with matching `value`.
  void AppendShiftedRuns(const IndexRuns& src, size_t shift) {
    storage_.AppendShiftedRuns(src.storage_, shift);
  }

  // Appends runs from `src` shifted by `shift` with values transformed via
  // `remap_fn`, skipping runs that map to 0 and coalescing equal neighbors.
  template <typename RemapFn>
  void AppendRemappedShiftedRuns(const IndexRuns& src, size_t shift,
                                 RemapFn&& remap_fn) {
    storage_.AppendRemappedShiftedRuns(src.storage_, shift,
                                       std::forward<RemapFn>(remap_fn));
  }

  bool empty() const { return storage_.empty(); }
  void clear() { storage_.clear(); }
  void shrink_to_fit() { storage_.shrink_to_fit(); }
  void release() { storage_.release(); }
  size_t AllocatedBytes() const { return storage_.AllocatedBytes(); }
  absl::Span<const Run> runs() const { return storage_.runs(); }

  friend bool operator==(const IndexRuns& a, const IndexRuns& b) {
    return a.storage_ == b.storage_;
  }
  friend bool operator!=(const IndexRuns& a, const IndexRuns& b) {
    return !(a == b);
  }

 private:
  internal::DisjointRunsStorage<Run, uint32_t, &Run::value, /*kSkipZero=*/true>
      storage_;
};
static_assert(sizeof(IndexRuns::Run) == 12);

// Fixed-page-size (default 65,536 entries) array of trivially copyable POD
// values that eliminates contiguous doubling reallocations and realloc waste
// while preserving O(1) shift-mask random access and exact tail compaction.
template <typename T, size_t PageBits = 16>
class PagedPodArray {
  static_assert(std::is_trivially_copyable_v<T> &&
                    std::is_trivially_copy_constructible_v<T> &&
                    std::is_trivially_copy_assignable_v<T> &&
                    std::is_trivially_destructible_v<T>,
                "PagedPodArray requires a trivially copyable, assignable, and "
                "destructible value type.");
  static_assert(PageBits < std::numeric_limits<size_t>::digits,
                "PagedPodArray PageBits must be strictly less than size_t bit "
                "width.");

 public:
  static constexpr size_t kPageBits = PageBits;
  static constexpr size_t kPageSize = size_t{1} << kPageBits;
  static constexpr size_t kPageMask = kPageSize - 1;
  static_assert(kPageSize <= std::numeric_limits<size_t>::max() / sizeof(T),
                "PagedPodArray page byte size must not overflow size_t.");

  using value_type = T;

  struct RawPageDeleter {
    void operator()(T* ptr) const noexcept {
      if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
        ::operator delete[](ptr, std::align_val_t{alignof(T)});
      } else {
        ::operator delete[](ptr);
      }
    }
  };
  using PagePtr = std::unique_ptr<T[], RawPageDeleter>;

  PagedPodArray() = default;
  PagedPodArray(std::initializer_list<T> init) {
    AppendSpan(absl::Span<const T>(init.begin(), init.size()));
  }

  PagedPodArray(const PagedPodArray& other) { *this = other; }
  PagedPodArray& operator=(const PagedPodArray& other) {
    if (this == &other) return *this;
    release();
    pages_.reserve(other.pages_.size());
    for (size_t p = 0; p < other.pages_.size(); ++p) {
      if (other.pages_[p] == nullptr) {
        pages_.push_back(nullptr);
        continue;
      }
      // NOMUTANTS(AOR): Over-allocating the tail page to `kPageSize` while
      // preserving `tail_page_cap_` is observationally identical.
      const size_t cap =
          (p + 1 == other.pages_.size()) ? other.tail_page_cap_ : kPageSize;
      const size_t cnt = other.PageCount(p);
      PagePtr page = AllocRawPage(cap);
      std::memcpy(page.get(), other.pages_[p].get(), cnt * sizeof(T));
      pages_.push_back(std::move(page));
    }
    size_ = other.size_;
    tail_page_cap_ = other.tail_page_cap_;
    reserved_size_ = other.size_;
    return *this;
  }

  PagedPodArray(PagedPodArray&& other) noexcept
      : pages_(std::move(other.pages_)),
        size_(std::exchange(other.size_, 0)),
        tail_page_cap_(std::exchange(other.tail_page_cap_, 0)),
        reserved_size_(std::exchange(other.reserved_size_, 0)) {}

  PagedPodArray& operator=(PagedPodArray&& other) noexcept {
    if (this == &other) return *this;
    pages_ = std::move(other.pages_);
    size_ = std::exchange(other.size_, 0);
    tail_page_cap_ = std::exchange(other.tail_page_cap_, 0);
    reserved_size_ = std::exchange(other.reserved_size_, 0);
    return *this;
  }

  PagedPodArray& operator=(std::initializer_list<T> init) {
    clear();
    AppendSpan(absl::Span<const T>(init.begin(), init.size()));
    return *this;
  }

  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  size_t reserved_size() const { return reserved_size_; }
  size_t capacity() const {
    if (pages_.empty()) return 0;
    return ((pages_.size() - 1) << kPageBits) + tail_page_cap_;
  }

  // Reserves outer page-pointer slots and records target element count so
  // pages allocate at final size without upfront 64K block allocation.
  void reserve(size_t n) {
    reserved_size_ = std::max(reserved_size_, n);
    pages_.reserve(CeilDivPow2<kPageBits>(reserved_size_));
  }

  T& operator[](size_t index) {
    DCHECK_LT(index, size_);
    DCHECK(pages_[index >> kPageBits] != nullptr);
    return pages_[index >> kPageBits][index & kPageMask];
  }
  const T& operator[](size_t index) const {
    DCHECK_LT(index, size_);
    DCHECK(pages_[index >> kPageBits] != nullptr);
    return pages_[index >> kPageBits][index & kPageMask];
  }

  T& back() { return (*this)[size_ - 1]; }
  const T& back() const { return (*this)[size_ - 1]; }

  size_t num_pages() const { return pages_.size(); }
  T* MutablePageData(size_t page_idx) { return pages_[page_idx].get(); }
  const T* PageData(size_t page_idx) const { return pages_[page_idx].get(); }
  size_t PageCount(size_t page_idx) const {
    if (page_idx >= pages_.size()) return 0;
    if (page_idx + 1 < pages_.size()) return kPageSize;
    return size_ - (page_idx << kPageBits);
  }

  // Destructively drains `page_idx`, freeing its backing allocation while
  // keeping `size_` unchanged. After calling `ReleasePage()`, only live
  // `PageData()`/`PageCount()` reads, copy, equality, `AllocatedBytes()`,
  // `shrink_to_fit()`, `clear()`, and `release()` are supported; indexing into
  // a released page or growing a released tail page is unsupported.
  void ReleasePage(size_t page_idx) {
    if (page_idx < pages_.size()) {
      pages_[page_idx].reset();
      if (page_idx + 1 == pages_.size()) {
        tail_page_cap_ = 0;
      }
    }
  }

  void push_back(T val) {
    const size_t offset = size_ & kPageMask;
    // NOMUTANTS(LCR_TRUE): Fast-path guard skipping PrepareTailChunk(1) when
    // tail capacity already suffices; calling PrepareTailChunk(1) is a no-op.
    if (ABSL_PREDICT_FALSE(offset == 0 || offset >= tail_page_cap_)) {
      (void)PrepareTailChunk(1);
    }
    pages_.back()[offset] = val;
    ++size_;
  }

  void AppendSpan(absl::Span<const T> src) {
    size_t rem = src.size();
    // NOMUTANTS(ROR_BOUNDARY): Exact `rem == SIZE_MAX - size_` cannot be
    // allocated, so `>` vs `>=` is unobservable on real memory sizes.
    if (rem == 0 || rem > std::numeric_limits<size_t>::max() - size_) {
      return;
    }
    const T* ptr = src.data();
    std::vector<T> alias_copy;
    if ((size_ & kPageMask) != 0) {
      DCHECK(pages_.back() != nullptr);
      const T* const tail_begin = pages_.back().get();
      const T* const tail_end = tail_begin + tail_page_cap_;
      const std::less_equal<const T*> ptr_le;
      const std::less<const T*> ptr_lt;
      // NOMUTANTS(LCR_TRUE): Unconditionally staging non-aliasing spans
      // produces identical elements; `false` (skipping alias copy) is killed
      // under ASan.
      if (ptr_le(tail_begin, ptr) && ptr_lt(ptr, tail_end)) {
        alias_copy.assign(ptr, ptr + rem);
        ptr = alias_copy.data();
      }
    }
    while (rem > 0) {
      const size_t offset = size_ & kPageMask;
      const size_t take = PrepareTailChunk(rem);
      std::memcpy(pages_.back().get() + offset, ptr, take * sizeof(T));
      ptr += take;
      rem -= take;
      size_ += take;
    }
  }

  void resize(size_t new_size) { resize(new_size, T{}); }

  void resize(size_t new_size, T fill_val) {
    if (new_size == 0) {
      clear();
    } else if (new_size < size_) {  // NOMUTANTS(ROR_BOUNDARY): eq is no-op.
      const size_t needed_pages = CeilDivPow2<kPageBits>(new_size);
      if (needed_pages < pages_.size()) {
        pages_.resize(needed_pages);
        tail_page_cap_ = (pages_.back() != nullptr) ? kPageSize : 0;
      }
      size_ = new_size;
    } else {
      while (size_ < new_size) {
        const size_t offset = size_ & kPageMask;
        const size_t take = PrepareTailChunk(new_size - size_);
        std::fill_n(pages_.back().get() + offset, take, fill_val);
        size_ += take;
      }
    }
  }

  void shrink_to_fit() {
    const size_t tail_len = size_ & kPageMask;
    if (tail_len != 0) {
      // NOMUTANTS(ROR_BOUNDARY): When `tail_len == tail_page_cap_`,
      // reallocating exact same size preserves contents and capacity.
      if (tail_len < tail_page_cap_) {
        DCHECK(pages_.back() != nullptr);
        PagePtr exact = AllocRawPage(tail_len);
        std::memcpy(exact.get(), pages_.back().get(), tail_len * sizeof(T));
        pages_.back() = std::move(exact);
        tail_page_cap_ = tail_len;
      }
    }
    pages_.shrink_to_fit();
    reserved_size_ = size_;
  }

  void clear() {
    pages_.clear();
    size_ = 0;
    tail_page_cap_ = 0;
    reserved_size_ = 0;
  }

  void release() {
    std::vector<PagePtr>().swap(pages_);
    size_ = 0;
    tail_page_cap_ = 0;
    reserved_size_ = 0;
  }

  size_t AllocatedBytes() const {
    DCHECK(pages_.empty() ? tail_page_cap_ == 0
                          : (pages_.back() != nullptr || tail_page_cap_ == 0));
    size_t bytes =
        pages_.capacity() * sizeof(PagePtr) + tail_page_cap_ * sizeof(T);
    for (size_t p = 0; p + 1 < pages_.size(); ++p) {
      if (pages_[p] != nullptr) {
        bytes += kPageSize * sizeof(T);
      }
    }
    return bytes;
  }

  friend bool operator==(const PagedPodArray& a, const PagedPodArray& b) {
    if (a.size_ != b.size_) return false;
    DCHECK_EQ(a.pages_.size(), b.pages_.size());
    for (size_t p = 0; p < a.pages_.size(); ++p) {
      const size_t cnt = a.PageCount(p);
      const T* pa = a.pages_[p].get();
      const T* pb = b.pages_[p].get();
      if (pa == pb) continue;
      if (pa == nullptr || pb == nullptr) return false;
      if constexpr (std::is_arithmetic_v<T> &&
                    std::has_unique_object_representations_v<T>) {
        if (std::memcmp(pa, pb, cnt * sizeof(T)) != 0) return false;
      } else {
        for (size_t i = 0; i < cnt; ++i) {
          if (!(pa[i] == pb[i])) return false;
        }
      }
    }
    return true;
  }

  friend bool operator!=(const PagedPodArray& a, const PagedPodArray& b) {
    return !(a == b);
  }

 private:
  static PagePtr AllocRawPage(size_t count) {
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      return PagePtr(static_cast<T*>(
          ::operator new[](count * sizeof(T), std::align_val_t{alignof(T)})));
    } else {
      return PagePtr(static_cast<T*>(::operator new[](count * sizeof(T))));
    }
  }

  static constexpr size_t RoundUpTailCap(size_t needed) {
    DCHECK_LE(needed, kPageSize);
    size_t cap = std::min<size_t>(kPageSize, 64);
    while (cap < needed) {
      // NOMUTANTS(ROR_BOUNDARY): When `cap == kPageSize / 4`,
      // `cap * 4 == kPageSize`.
      cap = (cap > kPageSize / 4) ? kPageSize : cap * 4;
    }
    return cap;
  }

  size_t ReservedInPage(size_t page_idx) const {
    const size_t page_start = page_idx << kPageBits;
    // NOMUTANTS(ROR_BOUNDARY): When `reserved_size_ == page_start`, diff is 0.
    if (reserved_size_ <= page_start) return 0;
    return std::min<size_t>(kPageSize, reserved_size_ - page_start);
  }

  size_t InitialPageCap(size_t page_idx, size_t min_needed) const {
    const size_t res = ReservedInPage(page_idx);
    if (res >= min_needed) {
      return res;
    }
    return RoundUpTailCap(min_needed);
  }

  size_t NextTailCap(size_t page_idx, size_t min_needed) const {
    constexpr size_t kMinTailCap = std::min<size_t>(kPageSize, 64);
    // NOMUTANTS(ROR_BOUNDARY): When `tail_page_cap_ == kPageSize / 4`, both
    // ternary arms equal `kPageSize`.
    const size_t quad_cap =
        (tail_page_cap_ > kPageSize / 4) ? kPageSize : tail_page_cap_ * 4;
    const size_t grown_min =
        std::max(min_needed, std::max(kMinTailCap, quad_cap));
    return std::max(ReservedInPage(page_idx), RoundUpTailCap(grown_min));
  }

  // Ensures writable space at the current tail offset for up to `rem` elements
  // and returns how many contiguous elements can be written into the tail page.
  size_t PrepareTailChunk(size_t rem) {
    const size_t offset = size_ & kPageMask;
    const size_t want_in_page =
        offset + std::min<size_t>(kPageSize - offset, rem);
    if (offset == 0) {
      const size_t cap = InitialPageCap(pages_.size(), want_in_page);
      pages_.push_back(AllocRawPage(cap));
      tail_page_cap_ = cap;
    } else if (ABSL_PREDICT_FALSE(want_in_page > tail_page_cap_)) {
      GrowTailPage(NextTailCap(pages_.size() - 1, want_in_page));
    }
    return std::min(rem, tail_page_cap_ - offset);
  }

  void GrowTailPage(size_t new_cap) {
    DCHECK(!pages_.empty());
    DCHECK(pages_.back() != nullptr);
    const size_t cur_len = size_ & kPageMask;
    PagePtr grown = AllocRawPage(new_cap);
    std::memcpy(grown.get(), pages_.back().get(), cur_len * sizeof(T));
    pages_.back() = std::move(grown);
    tail_page_cap_ = new_cap;
  }

  std::vector<PagePtr> pages_;
  size_t size_ = 0;
  size_t tail_page_cap_ = 0;
  size_t reserved_size_ = 0;
};

// Lossless 1 ps adaptive build-then-seal self-time table for non-leaf
// flame-chart entries. Leaf entries have self_time == total_time and are
// omitted.
// Seal(total_events) selects between:
// - M == 0: 0 bytes.
// - 0 < M < ceil(N / 28) (< 3.57% parent density): 8 B SparseEntry
//   PagedPodArray + 64-entry block max directory + 0xFFFFFFFFU overflow
//   sidecar.
// - M >= ceil(N / 28): 1 bit/event presence bitset + L1 rank directory
//   (1 uint32 per 512 events) + 4 B/parent inline picoseconds + 0xFFFFFFFFU
//   overflow sidecar.
// Once sealed into dense mode, further appends are ignored as no-ops.
class SparseSelfTimes {
 public:
  struct SparseEntry {
    uint32_t entry_index = 0;
    uint32_t inline_self_ps = 0;
  };
  static_assert(sizeof(SparseEntry) == 8);

  struct OverflowEntry {
    uint32_t key = 0;
    uint64_t self_ps = 0;
  };

  static constexpr uint32_t kEscapeSentinel = 0xFFFFFFFFU;
  static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

  SparseSelfTimes() = default;
  SparseSelfTimes(const SparseSelfTimes&) = default;
  SparseSelfTimes& operator=(const SparseSelfTimes&) = default;
  SparseSelfTimes(SparseSelfTimes&& other) noexcept
      : sparse_entries_(std::move(other.sparse_entries_)),
        block_max_entry_(std::move(other.block_max_entry_)),
        presence_words_(std::move(other.presence_words_)),
        rank_l1_(std::move(other.rank_l1_)),
        dense_inline_self_ps_(std::move(other.dense_inline_self_ps_)),
        overflow_(std::move(other.overflow_)),
        size_(std::exchange(other.size_, 0)),
        dense_mode_(std::exchange(other.dense_mode_, false)) {}
  SparseSelfTimes& operator=(SparseSelfTimes&& other) noexcept {
    if (this == &other) return *this;
    sparse_entries_ = std::move(other.sparse_entries_);
    block_max_entry_ = std::move(other.block_max_entry_);
    presence_words_ = std::move(other.presence_words_);
    rank_l1_ = std::move(other.rank_l1_);
    dense_inline_self_ps_ = std::move(other.dense_inline_self_ps_);
    overflow_ = std::move(other.overflow_);
    size_ = std::exchange(other.size_, 0);
    dense_mode_ = std::exchange(other.dense_mode_, false);
    return *this;
  }

  // Appends (`entry_index`, `self_ps`) in strictly increasing `entry_index`
  // order. Returns `kNone` if `entry_index >= UINT32_MAX`, non-increasing, or
  // if this table has already been sealed into dense mode.
  uint32_t AppendPs(size_t entry_index, uint64_t self_ps);

  // Appends all entries from `src` shifted by `shift`.
  void AppendShifted(const SparseSelfTimes& src, size_t shift);

  // Consumes all entries from `src` shifted by `shift`, releasing source pages
  // incrementally as each page completes and leaving `src` empty on return
  // (including when entries are skipped due to overflow, non-monotonic keys, or
  // a sealed dense destination). Safe when `this == &src`: duplicates shifted
  // entries into `*this` without releasing `*this`.
  void AppendShifted(SparseSelfTimes&& src, size_t shift);

  // Finalizes internal layout for `total_events` entries.
  void Seal(size_t total_events);

  void shrink_to_fit();

  std::optional<uint64_t> FindPs(size_t entry_index) const;
  // Sequential variant of `FindPs()` for strictly increasing `entry_index`
  // queries, advancing `cursor` over unsealed `sparse_entries_` in O(1)
  // amortized time instead of binary-searching per lookup.
  std::optional<uint64_t> FindPsSequential(size_t entry_index,
                                           size_t& cursor) const;
  std::optional<Microseconds> Find(size_t entry_index) const;

  bool empty() const { return size_ == 0; }
  size_t size() const { return size_; }
  void clear();
  void release();
  size_t AllocatedBytes() const;

 private:
  void MergeShifted(SparseSelfTimes* release_src, const SparseSelfTimes& src,
                    size_t shift);
  void MergeShiftedFromDense(SparseSelfTimes* release_src,
                             const SparseSelfTimes& src, size_t shift);
  void MergeShiftedFromSparseBulk(SparseSelfTimes* release_src,
                                  const SparseSelfTimes& src, uint32_t shift32);
  void MergeShiftedFromSparseElementWise(SparseSelfTimes* release_src,
                                         const SparseSelfTimes& src,
                                         size_t shift);
  uint64_t LookupOverflow(uint32_t key) const;

  PagedPodArray<SparseEntry> sparse_entries_;
  std::vector<uint32_t> block_max_entry_;
  std::vector<uint64_t> presence_words_;
  std::vector<uint32_t> rank_l1_;
  PagedPodArray<uint32_t> dense_inline_self_ps_;
  std::vector<OverflowEntry> overflow_;
  size_t size_ = 0;
  bool dense_mode_ = false;
};

// Compact bitset of non-negative event indices used for search match
// highlighting and multi-event selection without per-entry heap allocations.
class EntryBitset {
 public:
  EntryBitset() = default;
  EntryBitset(const EntryBitset&) = default;
  EntryBitset& operator=(const EntryBitset&) = default;
  EntryBitset(EntryBitset&& other) noexcept
      : words_(std::move(other.words_)),
        size_(std::exchange(other.size_, 0)),
        min_dirty_word_(std::exchange(other.min_dirty_word_,
                                      std::numeric_limits<size_t>::max())),
        max_dirty_word_(std::exchange(other.max_dirty_word_, 0)) {}
  EntryBitset& operator=(EntryBitset&& other) noexcept {
    if (this == &other) return *this;
    words_ = std::move(other.words_);
    size_ = std::exchange(other.size_, 0);
    min_dirty_word_ = std::exchange(other.min_dirty_word_,
                                    std::numeric_limits<size_t>::max());
    max_dirty_word_ = std::exchange(other.max_dirty_word_, 0);
    return *this;
  }

  // Reserves backing word capacity for up to `max_entries` bits without
  // initializing words.
  void reserve(size_t max_entries) {
    const size_t needed_words = CeilDivPow2<6>(max_entries);
    // NOMUTANTS(SBR): Capacity preallocation hint only; bitset state identical.
    words_.reserve(needed_words);
  }

  // Grow-only helper ensuring backing words exist and are zero-initialized for
  // indices `[0, max_entries)`, enabling unchecked `InsertReserved()` calls.
  // Never shrinks existing words or clears previously set bits (`needed_words
  // == words_.size()` is a no-op).
  void ResizeZeroed(size_t max_entries) {
    const size_t needed_words = CeilDivPow2<6>(max_entries);
    if (needed_words > words_.size()) {  // NOMUTANTS(ROR_BOUNDARY).
      words_.resize(needed_words, 0);
    }
  }

  void insert(int index) {
    if (index < 0) return;
    const size_t word_idx = static_cast<size_t>(index) >> 6;
    const uint64_t mask = uint64_t{1} << (static_cast<size_t>(index) & 63);
    if (word_idx >= words_.size()) {
      words_.resize(word_idx + 1, 0);
    }
    const uint64_t prev = words_[word_idx];
    if ((prev & mask) == 0) {
      words_[word_idx] = prev | mask;  // NOMUTANTS(BOR_DISJOINT): disjoint.
      ++size_;
      MarkWordDirty(word_idx);
    }
  }

  void erase(int index) {
    if (!contains(index)) return;
    words_[static_cast<size_t>(index) >> 6] &=
        ~(uint64_t{1} << (static_cast<size_t>(index) & 63));
    // Without set bits, `clear()` only resets the dirty word range, so that
    // later iterations do not scan the stale one.
    if (--size_ == 0) clear();
  }

  // Marks `index` assuming `ResizeZeroed(max_entries)` has already been called
  // with `index < max_entries`.
  void InsertReserved(size_t index) {
    const size_t word_idx = index >> 6;
    DCHECK_LT(word_idx, words_.size());
    const size_t bit = index & 63;
    const uint64_t word = words_[word_idx];
    size_ += uint64_t{1} ^ ((word >> bit) & uint64_t{1});
    words_[word_idx] = word | (uint64_t{1} << bit);
    MarkWordDirty(word_idx);
  }

  bool ContainsIndex(size_t index) const {
    const size_t word_idx = index >> 6;
    if (word_idx >= words_.size()) return false;
    const uint64_t mask = uint64_t{1} << (index & 63);
    return (words_[word_idx] & mask) != 0;
  }

  bool contains(int index) const {
    // NOMUTANTS(LCR_FALSE): Negative `int` widens to `word_idx >=
    // words_.size()` in `ContainsIndex` anyway; fast negative guard avoids
    // shift/load.
    if (index < 0) return false;
    return ContainsIndex(static_cast<size_t>(index));
  }

  // Invokes `fn(int)` for every set bit in ascending order. Requires every set
  // bit index to satisfy `index <= std::numeric_limits<int>::max()`.
  template <typename Fn>
  void ForEachSetBit(Fn&& fn) const {
    for (size_t word_idx = min_dirty_word_; word_idx <= max_dirty_word_;
         ++word_idx) {
      uint64_t word = words_[word_idx];
      while (word != 0) {
        const int bit = absl::countr_zero(word);
        const size_t index = (word_idx << 6) + static_cast<size_t>(bit);
        DCHECK_LE(index, static_cast<size_t>(std::numeric_limits<int>::max()));
        fn(static_cast<int>(index));
        word &= (word - 1);
      }
    }
  }

  // Marks all indices in `[begin, end)` in O((end - begin) / 64) word ops.
  void InsertRange(size_t begin, size_t end);

  // Invokes `fn(size_t)` for every set bit in `[begin, end)` in ascending
  // order.
  template <typename Fn>
  void ForEachSetBitInRange(size_t begin, size_t end, Fn&& fn) const {
    const WordRange range = ComputeWordRange(begin, end);
    if (range.empty) return;
    for (size_t w = range.first_word; w <= range.last_word; ++w) {
      uint64_t word = words_[w];
      if (w == range.first_word) word &= range.low_mask;
      if (w == range.last_word) word &= range.high_mask;
      while (word != 0) {
        const int bit = absl::countr_zero(word);
        fn((w << 6) + static_cast<size_t>(bit));
        word &= (word - 1);
      }
    }
  }

  absl::Span<const uint64_t> words() const { return words_; }

  // Zeroes dirty words in place while retaining `words_` length and capacity
  // (so `words()` returns a zero-filled span).
  void clear();
  // Frees the backing `words_` buffer and resets `words()` to empty.
  void release();

  bool empty() const { return size_ == 0; }
  size_t size() const { return size_; }

 private:
  struct WordRange {
    size_t first_word = 0;
    size_t last_word = 0;
    uint64_t low_mask = 0;
    uint64_t high_mask = 0;
    bool empty = true;
  };

  WordRange ComputeWordRange(size_t begin, size_t end) const;

  void MarkWordDirty(size_t word_idx) {
    min_dirty_word_ = std::min(min_dirty_word_, word_idx);
    max_dirty_word_ = std::max(max_dirty_word_, word_idx);
  }

  std::vector<uint64_t> words_;
  size_t size_ = 0;
  size_t min_dirty_word_ = std::numeric_limits<size_t>::max();
  size_t max_dirty_word_ = 0;
};

// Represents a half-open [start, end) XLA module interval on a process.
struct ModuleInterval {
  Microseconds start = 0.0;
  Microseconds end = 0.0;
  uint32_t module_index = 0;

  friend bool operator==(const ModuleInterval& a, const ModuleInterval& b) {
    return a.start == b.start && a.end == b.end &&
           a.module_index == b.module_index;
  }
  friend bool operator!=(const ModuleInterval& a, const ModuleInterval& b) {
    return !(a == b);
  }
};

// Packed 48-bit unsigned column for event start timestamps (6.00 B/ev).
// Inline representation packs uint32_t lo and uint16_t hi. Values at or above
// 2^48 - 1 (281.47 s) store the escape sentinel 0xFFFFFFFFFFFFULL inline and
// record exact 64-bit picoseconds in a sorted overflow sidecar. Total stored
// rows must remain strictly below 2^32.
class PackedUint48Column {
 public:
  static constexpr uint64_t kEscapeSentinel = 0xFFFFFFFFFFFFULL;

  struct OverflowEntry {
    uint32_t index = 0;
    uint64_t rel_ps = 0;
  };

  void Reserve(size_t n) {
    lo32_.reserve(n);
    hi16_.reserve(n);
  }

  void PushBack(uint64_t rel_ps) {
    DCHECK_LT(lo32_.size(), std::numeric_limits<uint32_t>::max());
    const uint32_t idx = static_cast<uint32_t>(lo32_.size());
    if (ABSL_PREDICT_FALSE(rel_ps >= kEscapeSentinel)) {
      lo32_.push_back(0xFFFFFFFFU);
      hi16_.push_back(0xFFFFU);
      overflow_.push_back(OverflowEntry{.index = idx, .rel_ps = rel_ps});
    } else {
      lo32_.push_back(static_cast<uint32_t>(rel_ps & 0xFFFFFFFFU));
      hi16_.push_back(static_cast<uint16_t>(rel_ps >> 32));
    }
  }

  // Appends pre-encoded inline slices `lo_span` and `hi_span` (equal sizes,
  // total column rows staying < 2^32) along with `slice_overflow` whose
  // `index` fields are in slice-local coordinates `[slice_row_offset,
  // slice_row_offset + lo_span.size())`, strictly increasing, and in 1:1
  // correspondence with `kEscapeSentinel` slots in `(lo_span, hi_span)`.
  void AppendSpanInline(absl::Span<const uint32_t> lo_span,
                        absl::Span<const uint16_t> hi_span,
                        absl::Span<const OverflowEntry> slice_overflow,
                        uint32_t slice_row_offset);

  // Appends pre-encoded inline slices `lo_span` and `hi_span` (equal sizes,
  // total column rows staying < 2^32) along with `global_overflow` whose
  // `index` fields are already in destination global row coordinates
  // `[size(), size() + lo_span.size())`, strictly increasing, and in 1:1
  // correspondence with `kEscapeSentinel` slots in `(lo_span, hi_span)`.
  void AppendSpanRawWithPrebuiltOverflow(
      absl::Span<const uint32_t> lo_span, absl::Span<const uint16_t> hi_span,
      absl::Span<const OverflowEntry> global_overflow);

  // Returns the 64-bit picosecond value at `index`. Bit ranges `[47..32]` and
  // `[31..0]` are disjoint, so `|` and `^` are mathematically identical
  // (`|` -> `&` remains tested).
  uint64_t Get(size_t index) const {
    DCHECK_LT(index, lo32_.size());
    const uint64_t val =
        (static_cast<uint64_t>(hi16_[index]) << 32) |
        static_cast<uint64_t>(lo32_[index]);  // NOMUTANTS(BOR_DISJOINT).
    if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
      return LookupOverflow(static_cast<uint32_t>(index));
    }
    return val;
  }

  size_t size() const { return lo32_.size(); }
  size_t reserved_size() const { return lo32_.reserved_size(); }
  size_t capacity() const { return lo32_.capacity(); }
  bool empty() const { return lo32_.empty(); }

  void shrink_to_fit();
  void clear();
  void release();
  size_t AllocatedBytes() const;

  // Adds `delta_ps` to every stored value, promoting inline entries that reach
  // `kEscapeSentinel` into `overflow_`. Callers must guarantee `val + delta_ps`
  // does not overflow `uint64_t` for any stored entry.
  void Rebase(uint64_t delta_ps);

  const PagedPodArray<uint32_t>& lo32() const { return lo32_; }
  const PagedPodArray<uint16_t>& hi16() const { return hi16_; }
  absl::Span<const OverflowEntry> overflow() const { return overflow_; }

 private:
  uint64_t LookupOverflow(uint32_t target_idx) const;

  PagedPodArray<uint32_t> lo32_;
  PagedPodArray<uint16_t> hi16_;
  std::vector<OverflowEntry> overflow_;
};

// Compact escape-coded duration column (4.00-4.04 B/ev). Durations < 4.294 ms
// fit in 32-bit picoseconds inline. Durations >= 4.294 ms store sentinel
// 0xFFFFFFFFU inline and record exact 64-bit picoseconds in a sorted overflow
// sidecar. Total stored rows must remain strictly below 2^32.
class EscapeCodedPsColumn {
 public:
  static constexpr uint32_t kEscapeSentinel = 0xFFFFFFFFU;

  struct OverflowEntry {
    uint32_t index = 0;
    uint64_t duration_ps = 0;
  };

  void Reserve(size_t n) { inline_ps_.reserve(n); }

  void PushBack(uint64_t duration_ps) {
    DCHECK_LT(inline_ps_.size(), std::numeric_limits<uint32_t>::max());
    const uint32_t idx = static_cast<uint32_t>(inline_ps_.size());
    if (ABSL_PREDICT_FALSE(duration_ps >= kEscapeSentinel)) {
      inline_ps_.push_back(kEscapeSentinel);
      overflow_.push_back(
          OverflowEntry{.index = idx, .duration_ps = duration_ps});
    } else {
      inline_ps_.push_back(static_cast<uint32_t>(duration_ps));
    }
  }

  // Appends pre-encoded inline durations `dur_span` (total column rows staying
  // < 2^32) along with `slice_overflow` whose `index` fields are in slice-local
  // coordinates `[slice_row_offset, slice_row_offset + dur_span.size())`,
  // strictly increasing, and in 1:1 correspondence with `kEscapeSentinel` slots
  // in `dur_span`.
  void AppendSpanInline(absl::Span<const uint32_t> dur_span,
                        absl::Span<const OverflowEntry> slice_overflow,
                        uint32_t slice_row_offset);

  uint64_t Get(size_t index) const {
    DCHECK_LT(index, inline_ps_.size());
    const uint32_t val = inline_ps_[index];
    if (ABSL_PREDICT_FALSE(val == kEscapeSentinel)) {
      return LookupOverflow(static_cast<uint32_t>(index));
    }
    return static_cast<uint64_t>(val);
  }

  size_t size() const { return inline_ps_.size(); }
  size_t reserved_size() const { return inline_ps_.reserved_size(); }
  size_t capacity() const { return inline_ps_.capacity(); }
  bool empty() const { return inline_ps_.empty(); }

  void shrink_to_fit();
  void clear();
  void release();
  size_t AllocatedBytes() const;

  const PagedPodArray<uint32_t>& inline_ps() const { return inline_ps_; }
  absl::Span<const OverflowEntry> overflow() const { return overflow_; }

 private:
  uint64_t LookupOverflow(uint32_t target_idx) const;

  PagedPodArray<uint32_t> inline_ps_;
  std::vector<OverflowEntry> overflow_;
};

// Sorted parallel-vector sparse column mapping event index -> non-zero UID.
// Uses 8 bytes per populated entry with O(1) monotonic append, O(log K) lookup,
// zero hash-table overhead, and exact post-compaction memory reclamation.
class SparseUidColumn {
 public:
  SparseUidColumn() = default;
  SparseUidColumn(const SparseUidColumn&) = default;
  SparseUidColumn& operator=(const SparseUidColumn&) = default;
  SparseUidColumn(SparseUidColumn&& other) noexcept
      : indices_(std::move(other.indices_)),
        uids_(std::move(other.uids_)),
        max_uid_(std::exchange(other.max_uid_, 0)) {}
  SparseUidColumn& operator=(SparseUidColumn&& other) noexcept {
    if (this == &other) return *this;
    indices_ = std::move(other.indices_);
    uids_ = std::move(other.uids_);
    max_uid_ = std::exchange(other.max_uid_, 0);
    return *this;
  }

  void Reserve(size_t n) {
    indices_.reserve(n);
    uids_.reserve(n);
  }

  // Appends (`event_index`, `uid`) in O(1) when `event_index` is strictly
  // greater than the last stored index; maintains sorted order otherwise.
  // Ignores `uid == 0`.
  void Append(uint32_t event_index, uint32_t uid);

  // Returns the UID associated with `event_index`, or std::nullopt if absent.
  std::optional<uint32_t> Find(uint32_t event_index) const;

  bool Contains(uint32_t event_index) const {
    return Find(event_index).has_value();
  }

  // Rebuilds the column retaining only entries whose bit is set in `kept`,
  // remapping each surviving old index to its compacted rank via `rank_dir`
  // (one prefix popcount per 512-bit block of `kept`). Reserves only the exact
  // surviving entry count so post-compaction memory shrinks cleanly.
  void RemapCompacted(const EntryBitset& kept,
                      absl::Span<const uint32_t> rank_dir, size_t old_n);

  // Truncates all entries with `event_index >= new_size`.
  void TruncateFrom(uint32_t new_size);

  // Appends all entries from `other` shifted by `offset`, skipping any entries
  // whose shifted index would exceed `uint32_t::max()`.
  void AppendShifted(const SparseUidColumn& other, uint32_t offset);

  void clear();
  void release();
  void shrink_to_fit();

  bool empty() const { return indices_.empty(); }
  size_t size() const { return indices_.size(); }
  uint32_t max_uid() const { return max_uid_; }
  absl::Span<const uint32_t> indices() const { return indices_; }
  absl::Span<const uint32_t> uids() const { return uids_; }
  size_t AllocatedBytes() const;

  friend bool operator==(const SparseUidColumn& a, const SparseUidColumn& b) {
    return a.indices_ == b.indices_ && a.uids_ == b.uids_;
  }
  friend bool operator!=(const SparseUidColumn& a, const SparseUidColumn& b) {
    return !(a == b);
  }

 private:
  void InsertSorted(uint32_t event_index, uint32_t uid);
  void RecomputeMaxUid();

  std::vector<uint32_t> indices_;
  std::vector<uint32_t> uids_;
  uint32_t max_uid_ = 0;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_PACKED_TIMELINE_STORAGE_H_
