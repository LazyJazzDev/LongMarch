#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "grassland/rhi/backend/backend_image_state.h"
#if defined(LONGMARCH_D3D12_ENABLED)
#include "grassland/rhi/backend/d3d12/d3d12_image_state.h"
#include "grassland/rhi/rhi.h"
#endif

namespace grassland::rhi::backend {
namespace {
using Tracker = ImageStateTracker<uint32_t>;

void Set(Tracker &tracker, const ImageStateRange &range, uint32_t state) {
  tracker.Update(range, [state](const ImageStateRange &, uint32_t) { return state; });
}

TEST(RhiImageState, UniformRangeAndPerMipState) {
  Tracker tracker(15, 2048, 2, 0);
  uint32_t visits = 0;
  tracker.Update(tracker.FullRange(), [&](const ImageStateRange &part, uint32_t before) {
    ++visits;
    EXPECT_EQ(before, 0u);
    EXPECT_EQ(part.plane_count, 2u);
    EXPECT_EQ(part.mip_count, 15u);
    EXPECT_EQ(part.layer_count, 2048u);
    return 1u;
  });
  EXPECT_EQ(visits, 1u);
  EXPECT_TRUE(tracker.IsUniform());

  Set(tracker, {2, 3, 0, 2048, 1, 1}, 2);
  EXPECT_FALSE(tracker.IsUniform());
  EXPECT_EQ(tracker.Get(2, 0, 0), 1u);
  EXPECT_EQ(tracker.Get(2, 0, 1), 2u);
  EXPECT_EQ(tracker.Get(4, 2047, 1), 2u);
  EXPECT_EQ(tracker.Get(5, 2047, 1), 1u);
  visits = 0;
  tracker.Update(tracker.FullRange(), [&](const ImageStateRange &part, uint32_t) {
    EXPECT_EQ(part.layer_count, 2048u);
    ++visits;
    return 3u;
  });
  EXPECT_LE(visits, 30u);
  EXPECT_TRUE(tracker.IsUniform());
  EXPECT_EQ(tracker.Get(14, 2047, 1), 3u);
}

TEST(RhiImageState, LayerIntervalsMergeAndClip) {
  Tracker tracker(7, 2016, 1, 0);
  for (uint32_t layer = 100; layer < 1900; ++layer)
    Set(tracker, {3, 1, layer, 1}, 1);
  EXPECT_FALSE(tracker.IsDense(3));
  Set(tracker, {3, 1, 300, 500}, 2);
  Set(tracker, {3, 1, 200, 1000}, 1);
  std::vector<uint32_t> parts;
  tracker.Update({3, 1, 90, 1820}, [&](const ImageStateRange &part, uint32_t before) {
    parts.insert(parts.end(), {part.base_layer, part.layer_count, before});
    return before;
  });
  EXPECT_EQ(parts, (std::vector<uint32_t>{90, 10, 0, 100, 1800, 1, 1900, 10, 0}));
  Set(tracker, {3, 1, 100, 1800}, 0);
  EXPECT_TRUE(tracker.IsUniform());
}

TEST(RhiImageState, OnlyFragmentedRowsExpandAndTheyRecompress) {
  Tracker tracker(4, 1024, 2, 0);
  for (uint32_t layer = 1; layer < 1024; layer += 2)
    Set(tracker, {2, 1, layer, 1, 1, 1}, 1);
  EXPECT_TRUE(tracker.IsDense(2, 1));
  EXPECT_FALSE(tracker.IsDense(2, 0));
  EXPECT_FALSE(tracker.IsDense(1, 1));
  for (uint32_t layer = 0; layer < 1024; ++layer)
    EXPECT_EQ(tracker.Get(2, layer, 1), layer % 2);
  Set(tracker, {2, 1, 1, 1022, 1, 1}, 0);
  EXPECT_FALSE(tracker.IsDense(2, 1));
  EXPECT_FALSE(tracker.IsUniform());
  EXPECT_EQ(tracker.Get(2, 1023, 1), 1u);
  Set(tracker, {2, 1, 1023, 1, 1, 1}, 0);
  EXPECT_TRUE(tracker.IsUniform());
}

TEST(RhiImageState, RandomRangeUpdatesMatchFlatState) {
  std::mt19937 random(130);
  auto sample = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };
  for (auto dimensions :
       {ImageStateRange{0, 1, 0, 1}, ImageStateRange{0, 1, 0, 17}, ImageStateRange{0, 7, 0, 73, 0, 2}}) {
    const uint32_t levels = dimensions.mip_count;
    const uint32_t layers = dimensions.layer_count;
    const uint32_t planes = dimensions.plane_count;
    Tracker tracker(levels, layers, planes, 0);
    std::vector<uint32_t> reference(planes * levels * layers);
    std::vector<uint32_t> visited(reference.size());
    auto index = [=](uint32_t mip, uint32_t layer, uint32_t plane) { return (plane * levels + mip) * layers + layer; };
    for (uint32_t iteration = 1; iteration <= 2000; ++iteration) {
      SCOPED_TRACE(iteration);
      const uint32_t m = sample(levels);
      const uint32_t l = sample(layers);
      const uint32_t p = sample(planes);
      ImageStateRange range{m, 1 + sample(levels - m), l, 1 + sample(layers - l), p, 1 + sample(planes - p)};
      const uint32_t value = sample(5);
      uint32_t count = 0;
      tracker.Update(range, [&](const ImageStateRange &part, uint32_t before) {
        auto check = [&] {
          ASSERT_GE(part.base_plane, p);
          ASSERT_GE(part.base_mip, m);
          ASSERT_GE(part.base_layer, l);
          ASSERT_LE(part.base_plane + part.plane_count, p + range.plane_count);
          ASSERT_LE(part.base_mip + part.mip_count, m + range.mip_count);
          ASSERT_LE(part.base_layer + part.layer_count, l + range.layer_count);
          for (uint32_t plane = part.base_plane; plane < part.base_plane + part.plane_count; ++plane)
            for (uint32_t mip = part.base_mip; mip < part.base_mip + part.mip_count; ++mip)
              for (uint32_t layer = part.base_layer; layer < part.base_layer + part.layer_count; ++layer) {
                const size_t i = index(mip, layer, plane);
                ASSERT_NE(visited[i], iteration);
                ASSERT_EQ(reference[i], before);
                visited[i] = iteration;
                reference[i] = value;
                ++count;
              }
        };
        check();
        return value;
      });
      ASSERT_EQ(count, range.mip_count * range.layer_count * range.plane_count);
      for (uint32_t plane = 0; plane < planes; ++plane)
        for (uint32_t mip = 0; mip < levels; ++mip)
          for (uint32_t layer = 0; layer < layers; ++layer)
            ASSERT_EQ(tracker.Get(mip, layer, plane), reference[index(mip, layer, plane)]);
    }
    Set(tracker, dimensions, 0);
    EXPECT_TRUE(tracker.IsUniform());
  }
}

#if defined(LONGMARCH_D3D12_ENABLED)
TEST(RhiImageState, D3D12EnhancedBarriersCoverOnlyChangedSubresources) {
  ObjPtr<ICore> core = rhi::CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  if (core->GetPhysicalDevices().empty())
    GTEST_SKIP() << "No D3D12 adapter supports enhanced barriers.";
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 64, 64, 2016, 7});
  ASSERT_TRUE(image);
  auto native = rhi::QueryInterfacePtr<d3d12::ID3D12Image>(image.Get());
  ASSERT_TRUE(native && native->SupportsStorage());
  d3d12::D3D12TrackedImage tracked(native->NativeImage());
  std::vector<D3D12_TEXTURE_BARRIER> barriers;
  auto check = [&](const ImageSubresourceRange &range, D3D12_BARRIER_ACCESS before, D3D12_BARRIER_ACCESS after,
                   D3D12_BARRIER_LAYOUT old_layout, D3D12_BARRIER_LAYOUT new_layout) {
    ASSERT_EQ(barriers.size(), 1u);
    const auto &barrier = barriers.front();
    EXPECT_EQ(barrier.pResource, native->NativeImage());
    EXPECT_NE(barrier.SyncBefore, D3D12_BARRIER_SYNC_NONE);
    EXPECT_NE(barrier.SyncAfter, D3D12_BARRIER_SYNC_NONE);
    EXPECT_EQ(barrier.AccessBefore, before);
    EXPECT_EQ(barrier.AccessAfter, after);
    EXPECT_EQ(barrier.LayoutBefore, old_layout);
    EXPECT_EQ(barrier.LayoutAfter, new_layout);
    EXPECT_EQ(barrier.Subresources.IndexOrFirstMipLevel, range.base_mip);
    EXPECT_EQ(barrier.Subresources.NumMipLevels, range.mip_count);
    EXPECT_EQ(barrier.Subresources.FirstArraySlice, range.base_layer);
    EXPECT_EQ(barrier.Subresources.NumArraySlices, range.layer_count);
    EXPECT_EQ(barrier.Subresources.FirstPlane, 0u);
    EXPECT_EQ(barrier.Subresources.NumPlanes, 1u);
    barriers.clear();
  };

  const ImageSubresourceRange slice{3, 1, 7, 1}, all{0, 7, 0, 2016};
  tracked.Transition(slice, D3D12_BARRIER_ACCESS_COPY_DEST, true, barriers);
  EXPECT_TRUE(barriers.empty());
  EXPECT_FALSE(tracked.FullyInitialized());
  tracked.Transition(all, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false, barriers);
  const auto reads = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE;
  check(slice, D3D12_BARRIER_ACCESS_COPY_DEST, reads, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COMMON);
  tracked.Transition(all, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false, barriers);
  EXPECT_TRUE(barriers.empty());

  const ImageSubresourceRange write{1, 3, 17, 1024};
  const auto uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
  const auto layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
  tracked.Transition(write, uav, false, barriers);
  check(write, reads, uav, D3D12_BARRIER_LAYOUT_COMMON, layout);
  tracked.Transition(write, uav, false, barriers);
  check(write, uav, uav, layout, layout);
  tracked.Restore(barriers);
  check(write, uav, D3D12_BARRIER_ACCESS_COMMON, layout, D3D12_BARRIER_LAYOUT_COMMON);

  // Repeated uploads cannot count the same subresource twice toward first-use coverage.
  d3d12::D3D12TrackedImage uploads(native->NativeImage());
  uploads.Transition(slice, D3D12_BARRIER_ACCESS_COPY_DEST, true, barriers);
  uploads.Transition(slice, D3D12_BARRIER_ACCESS_COPY_DEST, true, barriers);
  EXPECT_FALSE(uploads.FullyInitialized());
  uploads.Transition(all, D3D12_BARRIER_ACCESS_COPY_DEST, true, barriers);
  EXPECT_TRUE(uploads.FullyInitialized());
}
#endif
}  // namespace
}  // namespace grassland::rhi::backend
