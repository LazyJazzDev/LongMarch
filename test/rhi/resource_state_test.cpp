#include <gtest/gtest.h>

#include "grassland/rhi/backend/backend_resource_state.h"

namespace grassland::rhi::backend {
namespace {
constexpr ResourceAccess read{1, 2}, other{4, 8}, write{16, 32, AccessKind::Write};

TEST(RhiResourceState, ReadVisibilityAndWriteOrdering) {
  ResourceAccess state{};
  EXPECT_FALSE(TransitionAccess(state, read));
  EXPECT_FALSE(TransitionAccess(state, read));
  EXPECT_TRUE(TransitionAccess(state, other));
  EXPECT_EQ(state.stages, 5u);
  EXPECT_EQ(state.access, 10u);
  EXPECT_FALSE(TransitionAccess(state, read));
  EXPECT_TRUE(TransitionAccess(state, write));
  EXPECT_TRUE(TransitionAccess(state, write));
  EXPECT_TRUE(TransitionAccess(state, read));
  EXPECT_FALSE(TransitionAccess(state, read));
  constexpr ResourceAccess ordered{16, 32, AccessKind::OrderedWrite};
  EXPECT_TRUE(TransitionAccess(state, ordered));
  EXPECT_FALSE(TransitionAccess(state, ordered));
  EXPECT_TRUE(TransitionAccess(state, write));
}

TEST(RhiResourceState, CoalescesMipsWithoutCrossingUntouchedGaps) {
  TrackedImage image(8, 1, 1, {});
  std::vector<ImageBarrier> barriers;
  auto emit = [&](const ImageBarrier &barrier) { barriers.push_back(barrier); };
  EXPECT_TRUE(image.Transition({1, 3, 0, 1}, {1, write}, emit));
  ASSERT_EQ(barriers.size(), 1u);
  EXPECT_EQ(barriers[0].range.base_mip, 1u);
  EXPECT_EQ(barriers[0].range.mip_count, 3u);
  EXPECT_TRUE(image.Transition({6, 1, 0, 1}, {1, write}, emit));
  barriers.clear();
  image.Restore(emit);
  ASSERT_EQ(barriers.size(), 2u);
  EXPECT_EQ(barriers[0].range.mip_count, 3u);
  EXPECT_EQ(barriers[1].range.base_mip, 6u);
  EXPECT_EQ(barriers[1].range.mip_count, 1u);
  EXPECT_EQ(barriers[1].before.layout, 1u);
  EXPECT_EQ(barriers[1].after.layout, 0u);
  barriers.clear();
  image.Restore(emit);
  EXPECT_TRUE(barriers.empty());
}

TEST(RhiResourceState, AccessDependenciesAndRenderingScope) {
  TrackedImage image(2, 1, 1, {});
  std::vector<ImageBarrier> barriers;
  auto emit = [&](const ImageBarrier &barrier) { barriers.push_back(barrier); };
  auto all = image.FullRange();
  EXPECT_TRUE(image.Transition(all, {0, read}, emit, true));
  EXPECT_TRUE(image.Transition(all, {0, write}, emit, true));
  EXPECT_TRUE(barriers.empty());
  EXPECT_TRUE(image.Transition(all, {0, read}, emit));
  ASSERT_EQ(barriers.size(), 1u);
  EXPECT_EQ(barriers[0].before.scope.access, read.access | write.access);
  EXPECT_EQ(barriers[0].range.mip_count, 2u);
  EXPECT_FALSE(image.Transition(all, {2, write}, emit, true));
  EXPECT_EQ(barriers.size(), 1u);
}

TEST(RhiResourceState, FirstOverwriteAccountsForPlanes) {
  TrackedImage image(3, 1, 2, {});
  auto emit = [](const ImageBarrier &) {};
  EXPECT_TRUE(image.Transition(image.FullRange(), {1, write}, emit, false, 1));
  EXPECT_TRUE(image.Transition(image.FullRange(), {1, write}, emit, false, 3));
  EXPECT_FALSE(image.FullyInitialized());
  TrackedImage complete(3, 1, 2, {});
  EXPECT_TRUE(complete.Transition({1, 2, 0, 1, 0, 2}, {1, write}, emit, false, 3));
  EXPECT_FALSE(complete.FullyInitialized());
  EXPECT_TRUE(complete.Transition({0, 1, 0, 1, 0, 2}, {0, write}, emit, false, 3));
  EXPECT_TRUE(complete.FullyInitialized());
}
}  // namespace
}  // namespace grassland::rhi::backend
