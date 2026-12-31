#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstring>
#include <thread>

#include "format_support.h"
#include "grassland/rhi/rhi.h"

#if defined(LONGMARCH_D3D12_ENABLED)
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#endif
#if defined(LONGMARCH_METAL_ENABLED)
#include "grassland/rhi/backend/metal/metal_device.h"
#endif
#include "grassland/rhi/rhi.h"

namespace grassland::rhi {
class RhiDownload : public testing::TestWithParam<BackendAPI> {
 protected:
  ICore *CreateCore(BackendAPI api) {
    return grassland::rhi::CreateCore(api, {true});
  }
};

TEST_P(RhiDownload, BufferRangeSnapshotsAndRetainedLeases) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({256});
  ASSERT_TRUE(buffer);
  std::array<uint32_t, 64> source{};
  for (uint32_t i = 0; i < source.size(); ++i)
    source[i] = i * 137 + 19;
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, source.data(), sizeof(source)));
  ObjPtr<IDownloadToken> first = commands->CmdDownloadBuffer(buffer.Get(), 12, 100);
  ASSERT_TRUE(first);
  EXPECT_EQ(first->GetSize(), 100);
  ObjPtr<IDownloadToken> unaligned = commands->CmdDownloadBuffer(buffer.Get(), 7, 19);
  ASSERT_TRUE(unaligned);
  std::array<uint32_t, 25> output{};
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 19> unaligned_bytes{};
  ASSERT_TRUE(unaligned->CopyTo(unaligned_bytes.data(), unaligned_bytes.size()));
  EXPECT_EQ(std::memcmp(unaligned_bytes.data(), reinterpret_cast<const uint8_t *>(source.data()) + 7, 19), 0);
  ASSERT_TRUE(first->CopyTo(output.data(), sizeof(output)));
  EXPECT_EQ(std::memcmp(output.data(), source.data() + 3, sizeof(output)), 0);
  output.fill(0);
  EXPECT_FALSE(first->CopyTo(output.data(), sizeof(output) - 1));
  EXPECT_EQ(output[0], 0);
  EXPECT_FALSE(first->CopyTo(nullptr, sizeof(output)));
  // A completed token holds its snapshot across later uploads/downloads.
  for (int i = 0; i < 8; ++i) {
    commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    std::array<uint32_t, 64> replacement{};
    replacement.fill(900 + i);
    ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, replacement.data(), sizeof(replacement)));
    ObjPtr<IDownloadToken> next = commands->CmdDownloadBuffer(buffer.Get(), 0, 100);
    ASSERT_TRUE(next);
    if (i % 2)
      next.Release();  // Early release must not recycle in-flight storage.
    done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    if (next) {
      ASSERT_TRUE(next->CopyTo(output.data(), sizeof(output)));
      EXPECT_EQ(output[0], 900 + i);
    }
    ASSERT_TRUE(first->CopyTo(output.data(), sizeof(output)));
    EXPECT_EQ(std::memcmp(output.data(), source.data() + 3, sizeof(output)), 0);
  }
}

TEST_P(RhiDownload, AbandonedAndInvalidDownloads) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64});
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ObjPtr<IDownloadToken> token = commands->CmdDownloadBuffer(buffer.Get(), 0, 64);
  ASSERT_TRUE(token);
  commands.Release();
  // Abandonment is owned by the caller; release the unused download explicitly.
  token.Release();
  for (auto range : {std::pair<uint64_t, uint64_t>{64, 1}, {0, 0}, {UINT64_MAX, 16}, {1, 64}}) {
    commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    EXPECT_EQ(commands->CmdDownloadBuffer(buffer.Get(), range.first, range.second), nullptr);
  }
}

TEST_P(RhiDownload, D24S8ReadbackIsRejectedBeforeSubmission) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  if (!SupportsD24S8(device.Get(), GetParam()))
    GTEST_SKIP() << "Vulkan does not support D24S8 with the required image usage.";
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D24_UNORM_S8_UINT, 8, 8});
  ASSERT_TRUE(image);
  for (const auto &region : {ImageDownloadRegion{}, ImageDownloadRegion{1, 1, 2, 2}}) {
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), region);
    EXPECT_FALSE(token);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    EXPECT_FALSE(done);
  }
}

TEST_P(RhiDownload, ImageUploadsSnapshotTightAndPaddedRows) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  constexpr uint32_t width = 7, row = width * 4;
  for (uint32_t height : {1u, 3u}) {
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, width, height});
    ASSERT_TRUE(image);
    for (uint32_t pitch : {row, row + 3}) {
      SCOPED_TRACE(testing::Message() << "height=" << height << " pitch=" << pitch);
      // No padding is required after the last row.
      std::vector<uint8_t> source((height - 1) * pitch + row, 0xff);
      std::vector<uint8_t> expected(height * row);
      for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < row; ++x)
          source[y * pitch + x] = expected[y * row + x] = uint8_t(y * row + x + pitch);
      ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
      ASSERT_TRUE(commands && commands->CmdUploadImage(image.Get(), source.data(), pitch));
      std::memset(source.data(), 0, source.size());
      ObjPtr<IDownloadToken> read = commands->CmdDownloadImage(image.Get());
      ASSERT_TRUE(read);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      ASSERT_EQ(read->GetSize(), expected.size());
      std::vector<uint8_t> actual(expected.size());
      ASSERT_TRUE(read->CopyTo(actual.data(), actual.size()));
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST_P(RhiDownload, ImageSubrectangleIsTightlyPackedAndUnconverted) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  for (auto format : {IMAGE_FORMAT_R8G8B8A8_UNORM, IMAGE_FORMAT_B8G8R8A8_UNORM, IMAGE_FORMAT_R16G16B16A16_SFLOAT,
                      IMAGE_FORMAT_R10G10B10A2_UNORM, IMAGE_FORMAT_B10G10R10A2_UNORM}) {
    if (format == IMAGE_FORMAT_B10G10R10A2_UNORM && GetParam() == BACKEND_API_D3D12)
      continue;
    SCOPED_TRACE(ImageFormatName(format));
    const uint32_t pixel = ImageFormatSize(format), pitch = 11 * pixel + 16;
    std::vector<uint8_t> source(pitch * 7);
    for (size_t i = 0; i < source.size(); ++i)
      source[i] = uint8_t(i * 13 + 17);
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 11, 7});
    ASSERT_TRUE(image);
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), source.data(), pitch));
    ObjPtr<IDownloadToken> region = commands->CmdDownloadImage(image.Get(), {2, 1, 5, 3});
    ASSERT_TRUE(region);
    ObjPtr<IDownloadToken> edge = commands->CmdDownloadImage(image.Get(), {9, 5});
    ASSERT_TRUE(edge);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done);
    image.Release();
    commands.Release();
    ASSERT_TRUE(done->WaitHost());
    EXPECT_EQ(region->GetSize(), 5 * 3 * pixel);
    std::vector<uint8_t> actual(region->GetSize() + 8, 0xcd);
    ASSERT_TRUE(region->CopyTo(actual.data(), region->GetSize()));
    for (int y = 0; y < 3; ++y)
      EXPECT_EQ(std::memcmp(actual.data() + y * 5 * pixel, source.data() + (y + 1) * pitch + 2 * pixel, 5 * pixel), 0);
    EXPECT_EQ(actual.back(), 0xcd);
    EXPECT_EQ(edge->GetSize(), 2 * 2 * pixel);
    ASSERT_TRUE(edge->CopyTo(actual.data(), actual.size()));
    for (int y = 0; y < 2; ++y)
      EXPECT_EQ(std::memcmp(actual.data() + y * 2 * pixel, source.data() + (y + 5) * pitch + 9 * pixel, 2 * pixel), 0);
  }
}

TEST_P(RhiDownload, SmallImageTransfersSharePagesAndKeepIndependentSnapshots) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 17, 19});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 9, 7});
  ASSERT_TRUE(queue && image && depth);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  std::array<ObjPtr<IDownloadToken>, 72> reads;
  uint32_t pixels[19][20];
  for (uint32_t i = 0; i < reads.size(); ++i) {
    for (uint32_t y = 0; y < 19; ++y)
      for (uint32_t x = 0; x < 20; ++x)
        pixels[y][x] = i * 1000 + y * 20 + x;
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), pixels, sizeof(pixels[0])));
    reads[i] = commands->CmdDownloadImage(image.Get(), {1, 1, 15, 17});
    ASSERT_TRUE(reads[i]);
  }
  // The depth footprint starts inside a page and also has an XY crop.
  ASSERT_TRUE(commands->CmdClearImage(depth.Get(), ClearDepthStencilValue{0.25f, 0}));
  ObjPtr<IDownloadToken> cropped = commands->CmdDownloadImage(depth.Get(), {2, 1, 3, 3});
  ASSERT_TRUE(cropped);
  auto check = [](auto *owner) {
    for (auto *pool : {&owner->UploadPool(), &owner->DownloadPool()}) {
      const auto pages = pool->GetBufferCounts(1).second;
      EXPECT_GT(pages, 1u);
      EXPECT_LE(pages, 7u);
    }
  };
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12)
    check(QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get());
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (GetParam() == BACKEND_API_VULKAN)
    check(QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get()).Get());
#endif
#if defined(LONGMARCH_METAL_ENABLED)
  if (GetParam() == BACKEND_API_METAL) {
    auto owner = QueryInterfacePtr<backend::metal::IMetalDevice>(device.Get());
    ASSERT_TRUE(owner);
    // Both directions use the same pool. The 72 uploads and 73 readbacks need two pages each.
    EXPECT_EQ(owner->DownloadPool().GetBufferCounts(1).second, 4u);
  }
#endif
  reads.front().Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  commands.Release();
  ASSERT_TRUE(done && done->WaitHost());
  done.Release();
  std::array<float, 9> depths{};
  ASSERT_TRUE(cropped->CopyTo(depths.data(), sizeof(depths)));
  for (auto value : depths)
    EXPECT_FLOAT_EQ(value, 0.25f);
  for (uint32_t i = 1; i < reads.size(); ++i) {
    uint32_t actual[17][15]{};
    ASSERT_EQ(reads[i]->GetSize(), sizeof(actual));
    ASSERT_TRUE(reads[i]->CopyTo(actual, sizeof(actual)));
    for (uint32_t y = 0; y < 17; ++y)
      for (uint32_t x = 0; x < 15; ++x)
        ASSERT_EQ(actual[y][x], i * 1000 + (y + 1) * 20 + x + 1) << i;
  }
}

TEST_P(RhiDownload, InterleavedImagePagesSurviveAbandonmentAndLargeTransfers) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  std::array<ObjPtr<ICommandContext>, 3> commands;
  std::array<ObjPtr<IImage>, 3> images;
  ObjPtr<IDownloadToken> reads[3][3];
  for (int i = 0; i < 3; ++i) {
    commands[i] = queue->CreateCommandContext();
    images[i] = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 257, 129, 1, 3});
    ASSERT_TRUE(commands[i] && images[i]);
  }
  // Insert a dedicated transfer between two ranges on the same small page.
  for (int pass = 0; pass < 3; ++pass) {
    const uint32_t mip = pass == 1 ? 0 : 2;
    for (int i = 0; i < 3; ++i) {
      std::vector<uint32_t> source((257 >> mip) * (129 >> mip), 10 * i + pass);
      ASSERT_TRUE(commands[i]->CmdUploadImage(images[i].Get(), source.data(), (257 >> mip) * 4, mip));
      reads[i][pass] = commands[i]->CmdDownloadImage(images[i].Get(), {0, 0, 0, 0, mip});
      ASSERT_TRUE(reads[i][pass]);
    }
  }
  commands[0].Release();
  for (int i : {2, 1}) {
    ObjPtr<ISubmissionToken> done = commands[i]->Submit();
    ASSERT_TRUE(done);
    commands[i].Release();
  }
  for (int pass = 0; pass < 3; ++pass) {
    EXPECT_FALSE(reads[0][pass]->WaitHost());
    for (int i : {1, 2}) {
      auto &token = reads[i][pass];
      ASSERT_TRUE(token->WaitHost());
      std::vector<uint32_t> actual(pass == 1 ? 257 * 129 : 64 * 32);
      ASSERT_EQ(token->GetSize(), actual.size() * 4);
      ASSERT_TRUE(token->CopyTo(actual.data(), token->GetSize()));
      EXPECT_EQ(actual, std::vector<uint32_t>(actual.size(), 10 * i + pass));
    }
  }
}

TEST_P(RhiDownload, DepthSubrectangleIsTightlyPacked) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  const auto format = IMAGE_FORMAT_D32_SFLOAT;
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 13, 7});
  ASSERT_TRUE(image);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  RenderingInfo info;
  info.depth_stencil.image = image.Get();
  info.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  info.depth_stencil.clear_value.depth = 0.25f;
  ASSERT_TRUE(commands->CmdBeginRendering(info));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {3, 2, 5, 3});
  ASSERT_TRUE(token);
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  ASSERT_EQ(token->GetSize(), 60);
  std::array<uint32_t, 15> values{};
  ASSERT_TRUE(token->CopyTo(values.data(), sizeof(values)));
  for (auto value : values) {
    float depth;
    std::memcpy(&depth, &value, 4);
    EXPECT_FLOAT_EQ(depth, 0.25f);
  }
}

TEST_P(RhiDownload, RejectedSubmissionLeavesDownloadUnassociated) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64});
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ObjPtr<IDownloadToken> token = commands->CmdDownloadBuffer(buffer.Get(), 0, 64);
  ASSERT_TRUE(token);
  EXPECT_EQ(commands->CmdDownloadBuffer(buffer.Get(), 64, 1), nullptr);
  ObjPtr<ISubmissionToken> rejected = commands->Submit();
  EXPECT_FALSE(rejected);
  EXPECT_EQ(token->GetStatus(), SUBMISSION_STATUS_PENDING);
  EXPECT_FALSE(token->WaitHost());
}

TEST_P(RhiDownload, WaitHostSurvivesSubmissionHandleReleaseAndSupportsMultipleWaiters) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64});
  ASSERT_TRUE(buffer);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  std::array<uint32_t, 16> source{};
  source.fill(0x12345678);
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, source.data(), sizeof(source)));
  ObjPtr<IDownloadToken> token = commands->CmdDownloadBuffer(buffer.Get(), 0, sizeof(source));
  ASSERT_TRUE(token);
  ObjPtr<IDownloadToken> other = commands->CmdDownloadBuffer(buffer.Get(), 4, 8);
  ASSERT_TRUE(other);
  ObjPtr<ISubmissionToken> submitted = commands->Submit();
  ASSERT_TRUE(submitted);
  submitted.Release();
  commands.Release();
  buffer.Release();
  bool first = false, second = false;
  std::thread a([&] { first = token->WaitHost(); });
  std::thread b([&] { second = token->WaitHost(); });
  a.join();
  b.join();
  EXPECT_TRUE(first);
  EXPECT_TRUE(second);
  EXPECT_TRUE(other->WaitHost());
  grassland::rhi::ObjPtr<IDownloadToken> wrapped(token.Detach());
  EXPECT_TRUE(wrapped->WaitHost());
  std::array<uint32_t, 16> output{};
  ASSERT_TRUE(wrapped->CopyTo(output.data(), sizeof(output)));
  EXPECT_EQ(output, source);
}

TEST_P(RhiDownload, TemporalPoolRetainsTokenLeaseAndShrinksExpiredDemand) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64});
  ASSERT_TRUE(buffer);
  {
    ObjPtr<ICommandContext> upload = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    std::array<uint32_t, 16> data{};
    ASSERT_TRUE(upload->CmdUploadBuffer(buffer.Get(), 0, data.data(), sizeof(data)));
    ObjPtr<ISubmissionToken> submitted = upload->Submit();
    upload.Release();
    ASSERT_TRUE(submitted && submitted->WaitHost());
  }
  auto check = [&](auto *owner) {
    auto &pool = owner->DownloadPool();
    pool.Clear();
    EXPECT_EQ(&pool == &owner->UploadPool(), GetParam() == BACKEND_API_METAL);
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ObjPtr<IDownloadToken> token = commands->CmdDownloadBuffer(buffer.Get(), 0, 64);
    ASSERT_TRUE(token);
    EXPECT_EQ(pool.GetBufferCounts(64).second, 1u);
    ObjPtr<ISubmissionToken> submitted = commands->Submit();
    ASSERT_TRUE(submitted);
    commands.Release();
    submitted.Release();
    ASSERT_TRUE(token->WaitHost());
    EXPECT_EQ(pool.GetBufferCounts(64).second, 1u);
    auto other = pool.Acquire(64);
    ASSERT_TRUE(other);
    EXPECT_EQ(pool.GetBufferCounts(64).first, 2u);
    EXPECT_EQ(pool.GetBufferCounts(64).second, 2u);
    token.Release();
    EXPECT_EQ(pool.GetBufferCounts(64).second, 1u);
    auto reused = pool.Acquire(64);
    ASSERT_TRUE(reused);
    EXPECT_EQ(pool.GetBufferCounts(64).first, 2u);
    other.Reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    reused.Reset();
    EXPECT_EQ(pool.GetBufferCounts(64).first, 0u);
    EXPECT_EQ(pool.GetBufferCounts(64).second, 0u);
    if (GetParam() == BACKEND_API_METAL) {
      auto upload = owner->UploadPool().Acquire(64);
      ASSERT_TRUE(upload);
      auto native = upload->NativeBuffer();
      upload.Reset();
      auto download = pool.Acquire(64);
      ASSERT_TRUE(download);
      EXPECT_EQ(download->NativeBuffer(), native);
    }
  };
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12)
    check(rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get());
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (GetParam() == BACKEND_API_VULKAN)
    check(rhi::QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get()).Get());
#endif
#if defined(LONGMARCH_METAL_ENABLED)
  if (GetParam() == BACKEND_API_METAL)
    check(rhi::QueryInterfacePtr<backend::metal::IMetalDevice>(device.Get()).Get());
#endif
}

const BackendAPI download_backends[] = {
#if defined(LONGMARCH_D3D12_ENABLED)
    BACKEND_API_D3D12,
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
    BACKEND_API_VULKAN,
#endif
#if defined(LONGMARCH_METAL_ENABLED)
    BACKEND_API_METAL,
#endif
};
INSTANTIATE_TEST_SUITE_P(Backends, RhiDownload, testing::ValuesIn(download_backends));
}  // namespace grassland::rhi
