#include "frontend/app/components/trace_viewer_v2/timeline/view_history.h"

#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace traceviewer {
namespace {

using ::testing::IsNull;
using ::testing::Pointee;

TEST(ViewHistoryTest, NewHistoryHasNoViews) {
  ViewHistory<int> history(/*max_size=*/3);

  EXPECT_THAT(history.current(), IsNull());
  EXPECT_FALSE(history.CanGoBack());
  EXPECT_FALSE(history.CanGoForward());
  EXPECT_THAT(history.GoBack(), IsNull());
  EXPECT_THAT(history.GoForward(), IsNull());
}

TEST(ViewHistoryTest, VisitMakesViewCurrent) {
  ViewHistory<int> history(/*max_size=*/3);

  history.Visit(1);

  EXPECT_THAT(history.current(), Pointee(1));
  EXPECT_FALSE(history.CanGoBack());
  EXPECT_FALSE(history.CanGoForward());

  history.Visit(2);

  EXPECT_THAT(history.current(), Pointee(2));
  EXPECT_TRUE(history.CanGoBack());
  EXPECT_FALSE(history.CanGoForward());
}

TEST(ViewHistoryTest, GoBackAndGoForwardWalkThroughViews) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);
  history.Visit(3);

  EXPECT_THAT(history.GoBack(), Pointee(2));
  EXPECT_THAT(history.current(), Pointee(2));
  EXPECT_TRUE(history.CanGoBack());
  EXPECT_TRUE(history.CanGoForward());

  EXPECT_THAT(history.GoBack(), Pointee(1));
  EXPECT_FALSE(history.CanGoBack());

  EXPECT_THAT(history.GoForward(), Pointee(2));
  EXPECT_THAT(history.GoForward(), Pointee(3));
  EXPECT_THAT(history.current(), Pointee(3));
  EXPECT_FALSE(history.CanGoForward());
}

TEST(ViewHistoryTest, GoBackAtOldestViewKeepsCurrentView) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);
  ASSERT_THAT(history.GoBack(), Pointee(1));

  EXPECT_THAT(history.GoBack(), IsNull());

  EXPECT_THAT(history.current(), Pointee(1));
  EXPECT_THAT(history.GoForward(), Pointee(2));
}

TEST(ViewHistoryTest, GoForwardAtNewestViewKeepsCurrentView) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);

  EXPECT_THAT(history.GoForward(), IsNull());

  EXPECT_THAT(history.current(), Pointee(2));
  EXPECT_THAT(history.GoBack(), Pointee(1));
}

TEST(ViewHistoryTest, VisitAfterGoBackDropsViewsAhead) {
  ViewHistory<int> history(/*max_size=*/5);
  history.Visit(1);
  history.Visit(2);
  history.Visit(3);
  ASSERT_THAT(history.GoBack(), Pointee(2));
  ASSERT_THAT(history.GoBack(), Pointee(1));

  history.Visit(4);

  EXPECT_THAT(history.current(), Pointee(4));
  EXPECT_FALSE(history.CanGoForward());
  EXPECT_THAT(history.GoBack(), Pointee(1));
  EXPECT_FALSE(history.CanGoBack());
}

TEST(ViewHistoryTest, FullHistoryDropsOldestView) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);
  history.Visit(3);

  history.Visit(4);

  EXPECT_THAT(history.current(), Pointee(4));
  EXPECT_THAT(history.GoBack(), Pointee(3));
  EXPECT_THAT(history.GoBack(), Pointee(2));
  EXPECT_FALSE(history.CanGoBack());
}

TEST(ViewHistoryTest, HistoryOfOneViewKeepsLastVisitedView) {
  ViewHistory<int> history(/*max_size=*/1);
  history.Visit(1);

  history.Visit(2);

  EXPECT_THAT(history.current(), Pointee(2));
  EXPECT_FALSE(history.CanGoBack());
  EXPECT_FALSE(history.CanGoForward());
}

TEST(ViewHistoryTest, ClearForgetsAllViews) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);

  history.Clear();

  EXPECT_THAT(history.current(), IsNull());
  EXPECT_FALSE(history.CanGoBack());
  EXPECT_FALSE(history.CanGoForward());

  history.Visit(3);

  EXPECT_THAT(history.current(), Pointee(3));
  EXPECT_FALSE(history.CanGoBack());
}

TEST(ViewHistoryTest, ZeroMaxSizeClampsToOne) {
  ViewHistory<int> history(/*max_size=*/0);
  history.Visit(1);
  EXPECT_THAT(history.current(), Pointee(1));
  EXPECT_FALSE(history.CanGoBack());

  history.Visit(2);
  EXPECT_THAT(history.current(), Pointee(2));
  EXPECT_FALSE(history.CanGoBack());
}

TEST(ViewHistoryTest, MovedFromHistoryIsEmptyAndSafe) {
  ViewHistory<int> source(/*max_size=*/3);
  source.Visit(1);
  source.Visit(2);

  ViewHistory<int> moved_constructed(std::move(source));
  EXPECT_THAT(moved_constructed.current(), Pointee(2));
  EXPECT_TRUE(moved_constructed.CanGoBack());
  EXPECT_THAT(source.current(), IsNull());
  EXPECT_FALSE(source.CanGoBack());
  EXPECT_FALSE(source.CanGoForward());
  EXPECT_THAT(source.GoBack(), IsNull());

  ViewHistory<int> moved_assigned(/*max_size=*/1);
  moved_assigned = std::move(moved_constructed);
  EXPECT_THAT(moved_assigned.current(), Pointee(2));
  EXPECT_THAT(moved_assigned.GoBack(), Pointee(1));
  EXPECT_THAT(moved_constructed.current(), IsNull());
  EXPECT_FALSE(moved_constructed.CanGoBack());
  EXPECT_THAT(moved_constructed.GoBack(), IsNull());
}

TEST(ViewHistoryTest, ReplaceCurrentKeepsViewsBeforeAndAfter) {
  ViewHistory<int> history(/*max_size=*/3);
  history.Visit(1);
  history.Visit(2);
  history.Visit(3);
  ASSERT_THAT(history.GoBack(), Pointee(2));

  history.ReplaceCurrent(20);

  EXPECT_THAT(history.current(), Pointee(20));
  EXPECT_THAT(history.GoBack(), Pointee(1));
  EXPECT_THAT(history.GoForward(), Pointee(20));
  EXPECT_THAT(history.GoForward(), Pointee(3));
}

TEST(ViewHistoryTest, ReplaceCurrentInNewHistoryAddsNoView) {
  ViewHistory<int> history(/*max_size=*/3);

  history.ReplaceCurrent(1);

  EXPECT_THAT(history.current(), IsNull());
}
TEST(ViewHistoryTest, HoldsMoveOnlyViews) {
  ViewHistory<std::unique_ptr<int>> history(/*max_size=*/2);
  history.Visit(std::make_unique<int>(1));
  history.Visit(std::make_unique<int>(2));
  history.Visit(std::make_unique<int>(3));

  EXPECT_THAT(history.current(), Pointee(Pointee(3)));
  EXPECT_THAT(history.GoBack(), Pointee(Pointee(2)));
  EXPECT_FALSE(history.CanGoBack());
}

}  // namespace
}  // namespace traceviewer
