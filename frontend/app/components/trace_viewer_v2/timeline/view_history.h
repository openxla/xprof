#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_VIEW_HISTORY_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_VIEW_HISTORY_H_

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace traceviewer {

// The views that the user visited, in the order of the visits, with one of
// them being the current view. It works like the history of a browser tab: the
// user can go back and forward between the views, and visiting a new view
// after going back drops the views that were ahead.
//
// `View` is whatever its owner needs to show a view again. It must be movable.
template <typename View>
class ViewHistory {
 public:
  // The history keeps the `max_size` most recently visited views. Values
  // smaller than 1 are clamped to 1.
  explicit ViewHistory(size_t max_size)
      : max_size_(std::max<size_t>(1, max_size)) {}

  ViewHistory(const ViewHistory&) = default;
  ViewHistory& operator=(const ViewHistory&) = default;

  ViewHistory(ViewHistory&& other) noexcept
      : max_size_(other.max_size_),
        views_(std::move(other.views_)),
        position_(std::exchange(other.position_, 0)) {
    other.views_.clear();
  }

  ViewHistory& operator=(ViewHistory&& other) noexcept {
    if (this != &other) {
      max_size_ = other.max_size_;
      views_ = std::move(other.views_);
      position_ = std::exchange(other.position_, 0);
      other.views_.clear();
    }
    return *this;
  }

  // Makes `view` the current view, right after the view that was current
  // until now. Drops the views that were ahead of that one, and the oldest
  // view if the history is full.
  void Visit(View view) {
    if (!views_.empty()) {
      views_.erase(views_.begin() + position_ + 1, views_.end());
    }
    if (views_.size() == max_size_) views_.erase(views_.begin());
    views_.push_back(std::move(view));
    position_ = views_.size() - 1;
  }

  bool CanGoBack() const { return position_ > 0; }
  bool CanGoForward() const { return position_ + 1 < views_.size(); }

  // Makes the view before the current one the current view and returns it.
  // Returns nullptr and changes nothing if there is no such view. The pointer
  // is valid until the next call of `Visit()` or `Clear()`.
  const View* GoBack() {
    if (!CanGoBack()) return nullptr;
    return &views_[--position_];
  }

  // Like `GoBack()`, for the view after the current one.
  const View* GoForward() {
    if (!CanGoForward()) return nullptr;
    return &views_[++position_];
  }

  // Returns the current view, or nullptr if no view was visited. The pointer
  // is valid until the next call of `Visit()` or `Clear()`.
  const View* current() const {
    return views_.empty() ? nullptr : &views_[position_];
  }

  // Replaces the current view with `view`, without changing the views before
  // and after it. Does nothing if no view was visited.
  void ReplaceCurrent(View view) {
    if (!views_.empty()) views_[position_] = std::move(view);
  }

  // Forgets all views.
  void Clear() {
    views_.clear();
    position_ = 0;
  }

 private:
  size_t max_size_;
  // The visited views, oldest first.
  std::vector<View> views_;
  // The index of the current view in `views_`; 0 while `views_` is empty.
  size_t position_ = 0;
};

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TIMELINE_VIEW_HISTORY_H_
