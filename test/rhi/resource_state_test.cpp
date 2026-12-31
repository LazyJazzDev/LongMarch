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

TEST(RhiResourceState, RestoreTransfersSkipsActiveAttachmentLayers) {
  TrackedImage image(4, 2048, 1, {});
  std::vector<ImageBarrier> barriers;
  auto emit = [&](const ImageBarrier &barrier) { barriers.push_back(barrier); };
  ASSERT_TRUE(image.Transition({2, 1, 8, 6}, {1, write}, emit));
  ASSERT_TRUE(image.Transition({2, 1, 9, 2}, {2, write}, emit));
  barriers.clear();
  image.RestoreMatching({0, read}, [](uint32_t layout) { return layout == 1; }, emit);
  ASSERT_EQ(barriers.size(), 2u);
  EXPECT_EQ(barriers[0].range.base_layer, 8u);
  EXPECT_EQ(barriers[0].range.layer_count, 1u);
  EXPECT_EQ(barriers[1].range.base_layer, 11u);
  EXPECT_EQ(barriers[1].range.layer_count, 3u);
  ASSERT_TRUE(image.Transition({2, 1, 11, 3}, {0, read}, emit, true));
  barriers.clear();
  image.Restore(emit);
  ASSERT_EQ(barriers.size(), 1u);
  EXPECT_EQ(barriers.front().range.base_mip, 2u);
  EXPECT_EQ(barriers.front().range.base_layer, 9u);
  EXPECT_EQ(barriers.front().range.layer_count, 2u);
  EXPECT_EQ(barriers.front().before.layout, 2u);
}

TEST(RhiResourceState, VolumeUploadsOrderRepeatsRewindsAndInterveningReads) {
  TrackedImage image(1, 1, 1, {});
  unsigned count = 0;
  auto emit = [&](const ImageBarrier &) { ++count; };
  auto upload = [&](uint32_t z) { return image.Transition(image.FullRange(), {1, write, z}, emit); };
  EXPECT_TRUE(upload(0));
  EXPECT_TRUE(upload(3));
  EXPECT_EQ(count, 1u);
  EXPECT_TRUE(upload(3));
  EXPECT_TRUE(upload(1));
  EXPECT_EQ(count, 3u);
  EXPECT_TRUE(image.Transition(image.FullRange(), {1, read}, emit));
  EXPECT_TRUE(upload(2));
  EXPECT_EQ(count, 5u);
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
