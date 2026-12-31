#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <glm/gtc/packing.hpp>
#include <memory>
#include <mutex>
#include <thread>

#include "format_support.h"
#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/backend_image_presenter.h"
#include "grassland/rhi/backend/backend_window.h"
#include "grassland/rhi/backend/backend_window_imgui.h"
#include "grassland/rhi/rhi.h"
#include "grassland/rhi/rhi_device.h"
#include "imgui.h"
#include "native_binding_test_util.h"
#include "native_image_test_util.h"
#if defined(LONGMARCH_METAL_ENABLED)
#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_image.h"
#include "grassland/rhi/backend/metal/metal_queue.h"
#include "grassland/rhi/backend/metal/metal_util.h"
#endif
#if defined(LONGMARCH_D3D12_ENABLED)
#include <d3d12sdklayers.h>

#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/rhi/backend/d3d12/d3d12_image.h"
#include "grassland/rhi/backend/d3d12/d3d12_queue.h"
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_queue.h"
#endif
#if defined(LONGMARCH_D3D12_ENABLED) || defined(LONGMARCH_VULKAN_ENABLED) || defined(LONGMARCH_METAL_ENABLED)
namespace grassland::rhi {
namespace {
uint64_t BufferArrayTestAlignment(IDevice *device) {
  // Keep float4 elements aligned, and honor stricter native descriptor limits.
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device)) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(native->NativePhysicalDevice(), &properties);
    return std::max<uint64_t>(16, properties.limits.minStorageBufferOffsetAlignment);
  }
#endif
  return 16;
}

template <size_t N>
void ReadPixel(IDevice *device, IImage *image, BackendAPI api, uint32_t x, uint32_t y, std::array<uint8_t, N> &output) {
#if defined(LONGMARCH_METAL_ENABLED)
  if (api == BACKEND_API_METAL) {
    using namespace backend::metal;
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto owner = rhi::QueryInterfacePtr<IMetalDevice>(device).Get();
    ObjPtr<IQueue> queue_owner = rhi::QueryInterfacePtr<IDevice>(owner)->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<IMetalQueue>(queue_owner.Get()).Get();
    auto readback = NS::TransferPtr(owner->NativeDevice()->newBuffer(256, MTL::ResourceStorageModeShared));
    ASSERT_TRUE(readback);
    std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
    auto commands = NS::RetainPtr(native_queue->NativeQueue()->commandBuffer());
    auto blit = commands->blitCommandEncoder();
    blit->copyFromTexture(rhi::QueryInterfacePtr<IMetalImage>(image).Get()->NativeImage(), 0, 0,
                          MTL::Origin::Make(x, y, 0), MTL::Size::Make(1, 1, 1), readback.get(), 0, 256, 256);
    blit->endEncoding();
    commands->commit();
    commands->waitUntilCompleted();
    ASSERT_EQ(commands->status(), MTL::CommandBufferStatusCompleted);
    std::memcpy(output.data(), readback->contents(), sizeof(output));
    return;
  }
#endif

#if defined(LONGMARCH_D3D12_ENABLED)
  if (api == BACKEND_API_D3D12) {
    using namespace backend::d3d12;
    auto owner = rhi::QueryInterfacePtr<ID3D12Device>(device).Get();
    ObjPtr<IQueue> queue_owner = rhi::QueryInterfacePtr<IDevice>(owner)->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<ID3D12Queue>(queue_owner.Get()).Get();
    auto source = rhi::QueryInterfacePtr<ID3D12Image>(image).Get()->NativeImage();
    auto native = owner->NativeDevice();
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> readback;
    ASSERT_TRUE(SUCCEEDED(native->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))));
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ASSERT_TRUE(SUCCEEDED(native->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))));
    ASSERT_TRUE(SUCCEEDED(
        native->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list))));
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = source;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1, &barrier);
    D3D12_TEXTURE_COPY_LOCATION destination{};
    destination.pResource = readback.Get();
    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    destination.PlacedFootprint.Footprint = {source->GetDesc().Format, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION origin{};
    origin.pResource = source;
    origin.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_BOX box{x, y, 0, x + 1, y + 1, 1};
    list->CopyTextureRegion(&destination, 0, 0, 0, &origin, &box);
    std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
    list->ResourceBarrier(1, &barrier);
    ASSERT_TRUE(SUCCEEDED(list->Close()));
    {
      std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
      ID3D12CommandList *lists[] = {list.Get()};
      native_queue->NativeQueue()->ExecuteCommandLists(1, lists);
      ASSERT_TRUE(native_queue->WaitIdle());
    }
    void *mapped{};
    D3D12_RANGE range{0, sizeof(output)};
    ASSERT_TRUE(SUCCEEDED(readback->Map(0, &range, &mapped)));
    std::memcpy(output.data(), mapped, sizeof(output));
    D3D12_RANGE written{0, 0};
    readback->Unmap(0, &written);
    return;
  }
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (api == BACKEND_API_VULKAN) {
    using namespace backend::vulkan;
    auto owner = rhi::QueryInterfacePtr<IVulkanDevice>(device).Get();
    ObjPtr<IQueue> queue_owner = rhi::QueryInterfacePtr<IDevice>(owner)->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<IVulkanQueue>(queue_owner.Get()).Get();
    auto native = owner->NativeDevice();
    auto source = rhi::QueryInterfacePtr<IVulkanImage>(image).Get()->NativeImage();
    VkBufferCreateInfo desc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    desc.size = sizeof(output);
    desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer readback{};
    ASSERT_EQ(vkCreateBuffer(native, &desc, nullptr, &readback), VK_SUCCESS);
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(native, readback, &requirements);
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(owner->NativePhysicalDevice(), &properties);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
      auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      if ((requirements.memoryTypeBits & (1u << i)) && (properties.memoryTypes[i].propertyFlags & flags) == flags) {
        type = i;
        break;
      }
    }
    ASSERT_NE(type, UINT32_MAX);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    VkDeviceMemory memory{};
    ASSERT_EQ(vkAllocateMemory(native, &allocate, nullptr, &memory), VK_SUCCESS);
    ASSERT_EQ(vkBindBufferMemory(native, readback, memory, 0), VK_SUCCESS);
    VkCommandPool pool{};
    VkCommandBuffer commands{};
    ASSERT_TRUE(owner->AcquireCommandResources(QUEUE_TYPE_MAIN, pool, commands));
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = source;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
    copy.imageExtent = {1, 1, 1};
    vkCmdCopyImageToBuffer(commands, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
    std::swap(barrier.oldLayout, barrier.newLayout);
    std::swap(barrier.srcAccessMask, barrier.dstAccessMask);
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
    VkBufferMemoryBarrier host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    host.srcQueueFamilyIndex = host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    host.buffer = readback;
    host.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &host,
                         0, nullptr);
    ASSERT_EQ(vkEndCommandBuffer(commands), VK_SUCCESS);
    uint64_t value{};
    {
      std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
      value = native_queue->NextSerial();
      auto semaphore = native_queue->GetTimeline()->NativeSemaphore();
      VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
      timeline.signalSemaphoreValueCount = 1;
      timeline.pSignalSemaphoreValues = &value;
      VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      submit.pNext = &timeline;
      submit.commandBufferCount = 1;
      submit.pCommandBuffers = &commands;
      submit.signalSemaphoreCount = 1;
      submit.pSignalSemaphores = &semaphore;
      ASSERT_EQ(vkQueueSubmit(native_queue->NativeQueue(), 1, &submit, {}), VK_SUCCESS);
    }
    ASSERT_EQ(native_queue->Wait(value), VK_SUCCESS);
    void *mapped{};
    ASSERT_EQ(vkMapMemory(native, memory, 0, sizeof(output), 0, &mapped), VK_SUCCESS);
    std::memcpy(output.data(), mapped, sizeof(output));
    vkUnmapMemory(native, memory);
    owner->RecycleCommandResources(QUEUE_TYPE_MAIN, pool, commands);
    vkDestroyBuffer(native, readback, nullptr);
    vkFreeMemory(native, memory, nullptr);
  }
#endif
}

class RhiImage : public testing::TestWithParam<BackendAPI> {
 protected:
  // Keep validation enabled for every image test, including newly added cases.
  ICore *CreateCore(BackendAPI api) {
    return grassland::rhi::CreateCore(api, {true});
  }

  void Track(IDevice *device) {
#if defined(LONGMARCH_D3D12_ENABLED)
    if (GetParam() == BACKEND_API_D3D12)
      ASSERT_TRUE(
          SUCCEEDED(rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device).Get()->NativeDevice()->QueryInterface(
              IID_PPV_ARGS(&messages_))));
#endif
  }

  void TearDown() override {
#if defined(LONGMARCH_D3D12_ENABLED)
    if (messages_)
      for (UINT64 i = 0; i < messages_->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
        SIZE_T size = 0;
        messages_->GetMessage(i, nullptr, &size);
        std::vector<uint8_t> storage(size);
        auto message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
        messages_->GetMessage(i, message, &size);
        if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
          ADD_FAILURE() << message->pDescription;
      }
    messages_.Reset();
#endif
  }
#if defined(LONGMARCH_D3D12_ENABLED)
  backend::d3d12::ComPtr<ID3D12InfoQueue> messages_;
#endif
};

TEST_P(RhiImage, HDRUploadUsesFullPixelStrideAndRenderingPreservesHighlights) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  for (auto format :
       {IMAGE_FORMAT_R16G16B16A16_SFLOAT, IMAGE_FORMAT_R10G10B10A2_UNORM, IMAGE_FORMAT_B10G10R10A2_UNORM}) {
    if (format == IMAGE_FORMAT_B10G10R10A2_UNORM && GetParam() == BACKEND_API_D3D12)
      continue;
    SCOPED_TRACE(ImageFormatName(format));
    const bool floating = format == IMAGE_FORMAT_R16G16B16A16_SFLOAT;
    const uint32_t bytes = ImageFormatSize(format), pitch = 5 * bytes + 16;
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 5, 3});
    ASSERT_TRUE(image);
    // Half floats 2, 4, .5, 1 must survive upload without UNORM clamping.
    const uint16_t half[] = {0x4000, 0x4400, 0x3800, 0x3c00};
    const uint32_t packed = 123 | (456u << 10) | (789u << 20) | (3u << 30);
    std::vector<uint8_t> pixels(pitch * 3, 0xab);
    for (uint32_t y = 0; y < 3; ++y)
      for (uint32_t x = 0; x < 5; ++x)
        std::memcpy(pixels.data() + y * pitch + x * bytes,
                    floating ? static_cast<const void *>(half) : static_cast<const void *>(&packed), bytes);
    ObjPtr<ICommandContext> upload = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(upload->CmdUploadImage(image.Get(), pixels.data(), pitch));
    ObjPtr<ISubmissionToken> uploaded = upload->Submit();
    ASSERT_TRUE(uploaded && uploaded->WaitHost());
    if (floating) {
      std::array<uint8_t, 8> actual{};
      ReadPixel(device.Get(), image.Get(), GetParam(), 4, 2, actual);
      EXPECT_EQ(std::memcmp(actual.data(), half, 8), 0);
    } else {
      std::array<uint8_t, 4> actual{};
      ReadPixel(device.Get(), image.Get(), GetParam(), 4, 2, actual);
      EXPECT_EQ(std::memcmp(actual.data(), &packed, 4), 0);
    }
    const std::string source = std::string(floating ? "#define FLOATING 1\n" : "#define FLOATING 0\n") + R"(
      float4 VSMain(uint id:SV_VertexID):SV_Position {
        float2 p[3] = {float2(-1,-1),float2(3,-1),float2(-1,3)};
        return float4(p[id],0,1);
      }
      float4 PSMain():SV_Target0 {
      #if FLOATING
        return float4(2,4,.5,1);
      #else
        return float4(.25,.5,.75,1);
      #endif
      }
    )";
    ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
    ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
    ASSERT_TRUE(vs && ps);
    ProgramDesc desc;
    desc.vertex_shader = vs.Get();
    desc.fragment_shader = ps.Get();
    desc.color_formats = {format};
    ObjPtr<IProgram> program = device->CreateProgram(desc);
    ASSERT_TRUE(program);
    ObjPtr<ICommandContext> draw = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(draw->CmdBindProgram(program.Get()));
    ASSERT_TRUE(draw->CmdBeginRendering({{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE}}}));
    ASSERT_TRUE(draw->CmdSetViewport({0, 0, 5, 3, 0, 1}));
    ASSERT_TRUE(draw->CmdSetScissor({0, 0, 5, 3}));
    ASSERT_TRUE(draw->CmdDraw(3));
    ASSERT_TRUE(draw->CmdEndRendering());
    ObjPtr<ISubmissionToken> done = draw->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    if (floating) {
      std::array<uint8_t, 8> actual{};
      ReadPixel(device.Get(), image.Get(), GetParam(), 2, 1, actual);
      EXPECT_EQ(std::memcmp(actual.data(), half, 8), 0);
    } else {
      std::array<uint8_t, 4> actual{};
      ReadPixel(device.Get(), image.Get(), GetParam(), 2, 1, actual);
      uint32_t value{};
      std::memcpy(&value, actual.data(), 4);
      EXPECT_NEAR(value & 1023u, format == IMAGE_FORMAT_B10G10R10A2_UNORM ? 767 : 256, 1);
      EXPECT_NEAR((value >> 10) & 1023u, 512, 1);
      EXPECT_NEAR((value >> 20) & 1023u, format == IMAGE_FORMAT_B10G10R10A2_UNORM ? 256 : 767, 1);
      EXPECT_EQ(value >> 30, 3u);
    }
  }
}

TEST_P(RhiImage, ExplicitViewNormalizesAndRetainsImage) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8, 7, 4});
  ObjPtr<IImage> volume = device->CreateImage({IMAGE_TYPE_3D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 3});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4, 4});
  ASSERT_TRUE(image && volume && depth);
  const auto sampled = IMAGE_VIEW_USAGE_SAMPLED;
  const auto storage = IMAGE_VIEW_USAGE_STORAGE;
  const auto color = IMAGE_VIEW_USAGE_COLOR_ATTACHMENT;
  const auto ds = IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT;
  auto rejects = [&](IImage *target, const ImageViewDesc &desc) {
    EXPECT_FALSE(ObjPtr<IImageView>(device->CreateImageView(target, desc)));
  };
  rejects(nullptr, {});
  rejects(image.Get(), {});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_CUBE, sampled, {0, 1, 0, 5}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_CUBE, storage, {0, 1, 1, 6}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_CUBE_ARRAY, sampled, {0, 1, 0, 7}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_2D, storage, {0, 2, 0, 1}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_2D, color, {0, 1, 0, 2}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_2D, ds, {0, 1, 0, 1}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_2D_ARRAY, sampled, {1, UINT32_MAX}});
  rejects(image.Get(), {IMAGE_VIEW_TYPE_2D_ARRAY, sampled, {0, 1, 2, UINT32_MAX}});
  rejects(volume.Get(), {IMAGE_VIEW_TYPE_3D, sampled, {0, 1, 1, 1}});
  rejects(volume.Get(), {IMAGE_VIEW_TYPE_3D, color});
  rejects(depth.Get(), {IMAGE_VIEW_TYPE_2D, color});
  rejects(depth.Get(), {IMAGE_VIEW_TYPE_2D, storage});
  ObjPtr<IImageView> view = device->CreateImageView(image.Get(), {IMAGE_VIEW_TYPE_CUBE, sampled, {1, 0, 1}});
  ObjPtr<IImageView> slice = device->CreateImageView(image.Get(), {IMAGE_VIEW_TYPE_2D, color, {1, 0, 6}});
  ObjPtr<IImageView> texture = device->CreateImageView(volume.Get(), {IMAGE_VIEW_TYPE_3D});
  ASSERT_TRUE(view && slice && texture);
  EXPECT_EQ(texture->GetDesc().range.layer_count, 1u);
  EXPECT_EQ(slice->GetDesc().range.mip_count, 1u);
  EXPECT_EQ(view->GetDesc().range.mip_count, 3u);
  EXPECT_EQ(view->GetDesc().range.layer_count, 6u);
  EXPECT_EQ(view->BorrowedImage(), image.Get());
  ObjPtr<IObject> identity = view->QueryInterface<IObject>();
  ASSERT_TRUE(identity);
  EXPECT_EQ(QueryInterfacePtr<IImageView>(identity.Get()).Get(), view.Get());
  EXPECT_FALSE(QueryInterfacePtr<IImage>(identity.Get()));
  identity.Release();
  slice.Release();
  image.Release();
  EXPECT_EQ(view->BorrowedImage()->GetDesc().depth_or_layers, 7u);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup({{{0, BINDING_TEXTURECUBE}}});
  ASSERT_TRUE(group && group->BindResource(0, view.Get()));
  EXPECT_FALSE(group->BindResource(0, texture.Get()));
}

TEST_P(RhiImage, ExplicitViewArraySnapshotsAndFailedUpdates) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ObjPtr<IDevice> other = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device && other);
  Track(device.Get());
  if (!device->GetPhysicalDevice().format_features[IMAGE_FORMAT_R32_UINT].storage)
    GTEST_SKIP() << "R32_UINT storage images are unavailable.";
  ObjPtr<IImage> source = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 1, 1, 2});
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 1, 1});
  ObjPtr<IImage> foreign = other->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 1, 1});
  ASSERT_TRUE(source && target && foreign);
  EXPECT_FALSE(ObjPtr<IImageView>(device->CreateImageView(foreign.Get())));
  ObjPtr<IImageView> a =
      device->CreateImageView(source.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_SAMPLED, {0, 1, 0, 1}});
  ObjPtr<IImageView> b =
      device->CreateImageView(source.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_SAMPLED, {0, 1, 1, 1}});
  ObjPtr<IImageView> out = device->CreateImageView(target.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_STORAGE});
  ObjPtr<IImageView> wrong = other->CreateImageView(foreign.Get());
  ASSERT_TRUE(a && b && out && wrong);
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D_ARRAY(0,0,uint,inputs);
    RHI_RW_TEXTURE2D(0,1,uint,outputImage);
    [numthreads(1,1,1)] void Main() {
      outputImage[uint2(0,0)] = inputs[0].Load(int3(0,0,0)) * 10 + inputs[1].Load(int3(0,0,0));
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 2, SHADER_VISIBILITY_COMPUTE}, {1, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(program && group && queue);
  auto *first = a.Get();
  auto *second = b.Get();
  using Views = std::vector<IImageView *>;
  ASSERT_TRUE(group->BindResource(0, Views{first, second}));
  ASSERT_TRUE(group->BindResource(1, out.Get()));
  EXPECT_FALSE(group->BindResource(0, Views{second, wrong.Get()}));
  EXPECT_FALSE(group->BindResource(0, Views{second, nullptr}));
  EXPECT_FALSE(group->BindResource(0, out.Get()));
  EXPECT_FALSE(group->BindResource(1, first));
  source.Release();
  a.Release();
  b.Release();
  // The two slots are now the only owners. Swap twice without losing either view.
  ASSERT_TRUE(group->BindResource(0, Views{second, first}));
  ASSERT_TRUE(group->BindResource(0, Views{first, second}));
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  const uint32_t x = 2, y = 7;
  ASSERT_TRUE(commands && commands->CmdUploadImage(first->BorrowedImage(), &x, sizeof(x), 0, 0));
  ASSERT_TRUE(commands->CmdUploadImage(second->BorrowedImage(), &y, sizeof(y), 0, 1));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(group->BindResource(0, Views{second}, 0));
  EXPECT_FALSE(group->BindResource(0, Views{first, wrong.Get()}));
  ASSERT_TRUE(commands->CmdDispatch(1));
  ObjPtr<IDownloadToken> before = commands->CmdDownloadImage(target.Get());
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()) && commands->CmdDispatch(1));
  ObjPtr<IDownloadToken> after = commands->CmdDownloadImage(target.Get());
  group.Release();
  out.Release();
  target.Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(before && after && done && done->WaitHost());
  uint32_t value{};
  ASSERT_TRUE(before->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 27u);
  ASSERT_TRUE(after->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 77u);
}

TEST_P(RhiImage, ExplicitViewAttachmentsSelectSingleSubresources) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 2, 2});
  ASSERT_TRUE(queue && image);
  ObjPtr<IImageView> color =
      device->CreateImageView(image.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT, {1, 1, 1, 1}});
  ObjPtr<IImageView> sampled =
      device->CreateImageView(image.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_SAMPLED, {1, 1, 1, 1}});
  ASSERT_TRUE(color && sampled);
  RenderingInfo info;
  auto &attachment = info.color_attachments.emplace_back();
  attachment.load_op = ATTACHMENT_LOAD_OP_CLEAR;
  attachment.clear_value = {1.f, 0.f, 0.f, 1.f};
  auto reject = [&] {
    ObjPtr<ICommandContext> invalid = queue->CreateCommandContext();
    ASSERT_TRUE(invalid);
    EXPECT_FALSE(invalid->CmdBeginRendering(info));
    EXPECT_FALSE(ObjPtr<ISubmissionToken>(invalid->Submit()));
  };
  attachment.view = sampled.Get();
  reject();
  attachment.view = color.Get();
  attachment.color_attachment = image.Get();
  reject();
  attachment.color_attachment = nullptr;
  attachment.slice = 1;
  reject();
  attachment.slice = 0;
  sampled.Release();
  image.Release();
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdClearImage(color->BorrowedImage(), {1, 1}, {0.f, 1.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdBeginRendering(info));
  auto *borrowed = color->BorrowedImage();
  color.Release();
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> selected = commands->CmdDownloadImage(borrowed, {0, 0, 1, 1, 1, 1});
  ObjPtr<IDownloadToken> sibling = commands->CmdDownloadImage(borrowed, {0, 0, 1, 1, 1, 0});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(selected && sibling && done && done->WaitHost());
  uint32_t value{};
  ASSERT_TRUE(selected->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 0xff0000ffu);
  ASSERT_TRUE(sibling->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 0xff00ff00u);
}

TEST_P(RhiImage, StorageUsageFollowsNativeFormatSupport) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  for (auto format : {IMAGE_FORMAT_R8G8B8A8_UNORM, IMAGE_FORMAT_B8G8R8A8_UNORM, IMAGE_FORMAT_R32_UINT,
                      IMAGE_FORMAT_D16_UNORM, IMAGE_FORMAT_D32_SFLOAT, IMAGE_FORMAT_D24_UNORM_S8_UINT}) {
    SCOPED_TRACE(ImageFormatName(format));
    if (format == IMAGE_FORMAT_D24_UNORM_S8_UINT && !SupportsD24S8(device.Get(), GetParam()))
      continue;
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 16, 16});
    ASSERT_TRUE(image);
    bool supported = false;
#if defined(LONGMARCH_D3D12_ENABLED)
    if (GetParam() == BACKEND_API_D3D12 && !IsDepthFormat(format)) {
      auto owner = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
      D3D12_FEATURE_DATA_FORMAT_SUPPORT support{backend::d3d12::NativeImageFormat(format)};
      ASSERT_TRUE(SUCCEEDED(
          owner->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))));
      supported = (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0;
    }
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (GetParam() == BACKEND_API_VULKAN && !IsDepthFormat(format)) {
      auto owner = rhi::QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get()).Get();
      VkFormatProperties properties{};
      vkGetPhysicalDeviceFormatProperties(owner->NativePhysicalDevice(), backend::vulkan::NativeImageFormat(format),
                                          &properties);
      supported = (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }
#endif
#if defined(LONGMARCH_METAL_ENABLED)
    if (GetParam() == BACKEND_API_METAL) {
      // Compare the enumerated capability with the actual texture and the RW binding.
      const auto &features = device->GetPhysicalDevice().format_features;
      supported = features[format].storage;
      auto native = rhi::QueryInterfacePtr<backend::metal::IMetalImage>(image.Get());
      ASSERT_TRUE(native && native->NativeImage());
      EXPECT_EQ((native->NativeImage()->usage() & MTL::TextureUsageShaderWrite) != 0, supported);
      EXPECT_FALSE(features[IMAGE_FORMAT_UNKNOWN].storage);
    }
#endif
    EXPECT_EQ(NativeImageSupportsStorage(image.Get()), supported);
    if (IsDepthFormat(format))
      EXPECT_FALSE(supported);
    BindingLayoutDesc layout{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}}};
    ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
    ASSERT_TRUE(group);
    EXPECT_EQ(group->BindResource(0, image.Get()), supported);
  }
}

#if defined(LONGMARCH_D3D12_ENABLED)
TEST(RhiD3D12Image, FirstUsePreservesMipsInSubmissionOrder) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> main = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(main && compute);
  auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
  auto direct = native->GetNativeQueue(QUEUE_TYPE_MAIN)->GetTimeline()->NativeFence();
  auto assist = native->GetNativeQueue(QUEUE_TYPE_ASSIST)->GetTimeline()->NativeFence();

  for (bool compute_first : {false, true}) {
    const auto before = direct->GetCompletedValue();
    ObjPtr<IImage> color = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 3});
    ASSERT_TRUE(color);
    // Record the consumer first. Only the producer may initialize the whole image.
    ObjPtr<ICommandContext> read = (compute_first ? main : compute)->CreateCommandContext();
    ASSERT_TRUE(read);
    if (compute_first) {
      RenderingInfo pass{{{color.Get(), ATTACHMENT_LOAD_OP_DISCARD, ATTACHMENT_STORE_OP_DISCARD}}};
      ASSERT_TRUE(read->CmdBeginRendering(pass) && read->CmdEndRendering());
    }
    ASSERT_TRUE(read->CmdClearImage(color.Get(), {0.f, 0.f, 1.f, 1.f}));
    ASSERT_TRUE(read->CmdGenerateMipmaps(color.Get(), 0, 2));
    ObjPtr<IDownloadToken> blue = read->CmdDownloadImage(color.Get(), {0, 0, 1, 1, 1});
    ObjPtr<IDownloadToken> red = read->CmdDownloadImage(color.Get(), {0, 0, 1, 1, 2});
    ASSERT_TRUE(blue && red);

    const uint32_t pixel = 0xff0000ffu;
    ObjPtr<ICommandContext> write = (compute_first ? compute : main)->CreateCommandContext();
    ASSERT_TRUE(write && write->CmdUploadImage(color.Get(), &pixel, sizeof(pixel), 2));
    ObjPtr<ISubmissionToken> initial = write->Submit();
    ASSERT_TRUE(initial);
    ObjPtr<ISubmissionToken> done = read->Submit({{initial->GetEvent()}});
    ASSERT_TRUE(done && done->WaitHost());
    // Both Main and Compute can discard this UAV texture in the original submission.
    EXPECT_EQ(direct->GetCompletedValue(), before + 1);
    EXPECT_EQ(assist->GetCompletedValue(), 0u);
    uint32_t value{};
    ASSERT_TRUE(blue->CopyTo(&value, sizeof(value)));
    EXPECT_EQ(value, 0xffff0000u);
    ASSERT_TRUE(red->CopyTo(&value, sizeof(value)));
    EXPECT_EQ(value, pixel);
  }
}

TEST(RhiD3D12Image, FirstComputeReadWaitsForAssistInitialization) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 7, 3});
  ASSERT_TRUE(compute && assist && depth);
  auto target = QueryInterfacePtr<backend::d3d12::ID3D12Image>(depth.Get());
  if (!target->NeedsInitialization())
    GTEST_SKIP() << "The allocator used a committed texture for this small depth target";
  {
    ObjPtr<ICommandContext> abandoned = assist->CreateCommandContext();
    ASSERT_TRUE(abandoned && abandoned->CmdClearImage(depth.Get(), ClearDepthStencilValue{.25f, 0}));
  }
  ObjPtr<IImage> cleared = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 7, 3});
  ObjPtr<ICommandContext> write = assist->CreateCommandContext();
  ASSERT_TRUE(cleared && write && write->CmdClearImage(cleared.Get(), ClearDepthStencilValue{.75f, 0}));
  ObjPtr<ISubmissionToken> initial = write->Submit();
  ASSERT_TRUE(initial && initial->WaitHost());
  ObjPtr<ICommandContext> read = compute->CreateCommandContext();
  ASSERT_TRUE(read);
  ObjPtr<IDownloadToken> first = read->CmdDownloadImage(depth.Get(), {0, 0, 1, 1});
  ObjPtr<IDownloadToken> result = read->CmdDownloadImage(cleared.Get(), {0, 0, 1, 1});
  ASSERT_TRUE(first && result && target->NeedsInitialization());

  // An explicit wait on an older Assist event must not hide the new dependency.
  auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
  auto queue = native->GetNativeQueue(QUEUE_TYPE_ASSIST);
  backend::d3d12::ComPtr<ID3D12Fence> gate;
  ASSERT_TRUE(SUCCEEDED(native->NativeDevice()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))));
  {
    std::lock_guard<std::mutex> lock(queue->QueueMutex());
    ASSERT_TRUE(SUCCEEDED(queue->NativeQueue()->Wait(gate.Get(), 1)));
  }
  ObjPtr<ISubmissionToken> done = read->Submit({{initial->GetEvent()}});
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const auto completed = native->GetNativeQueue(QUEUE_TYPE_COMPUTE)->GetTimeline()->NativeFence()->GetCompletedValue();
  ASSERT_TRUE(SUCCEEDED(gate->Signal(1)));
  ASSERT_TRUE(done);
  EXPECT_LT(completed, done->GetEvent().value);
  ASSERT_TRUE(done->WaitHost());
  EXPECT_EQ(queue->GetTimeline()->NativeFence()->GetCompletedValue(), initial->GetEvent().value + 1);
  EXPECT_FALSE(target->NeedsInitialization());
  float value{};
  ASSERT_TRUE(first->CopyTo(&value, sizeof(value)));
  ASSERT_TRUE(result->CopyTo(&value, sizeof(value)));
  EXPECT_FLOAT_EQ(value, .75f);
}

TEST(RhiD3D12Image, CommittedDepthDoesNotRequireDirectFirstUse) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  // Larger than the default D3D12MA block. Read only the smallest mip.
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4096, 4096, 1, 13});
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(depth && compute);
  ASSERT_FALSE(QueryInterfacePtr<backend::d3d12::ID3D12Image>(depth.Get())->NeedsInitialization());
  ObjPtr<ICommandContext> read = compute->CreateCommandContext();
  ASSERT_TRUE(read);
  ObjPtr<IDownloadToken> result = read->CmdDownloadImage(depth.Get(), {0, 0, 1, 1, 12});
  ASSERT_TRUE(result);
  ObjPtr<ISubmissionToken> done = read->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
  EXPECT_EQ(native->GetNativeQueue(QUEUE_TYPE_ASSIST)->GetTimeline()->NativeFence()->GetCompletedValue(), 0u);
  // Check that the operation is legal, without depending on the initial texel value.
  float value{};
  ASSERT_TRUE(result->CopyTo(&value, sizeof(value)));
}

TEST(RhiD3D12Image, OnlyFullFirstComputeUploadsBypassAssistWithoutUav) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  const auto adapters = core->GetPhysicalDevices();
  // RGB32 lacks a typed UAV but can be a render target on WARP.
  for (size_t i = 0; i < adapters.size(); ++i) {
    if (adapters[i].format_features[IMAGE_FORMAT_R32G32B32_UINT].max_mip_levels < 2)
      continue;
    SCOPED_TRACE(adapters[i].name);
    ObjPtr<IDevice> device = core->CreateDevice(static_cast<int32_t>(i));
    ASSERT_TRUE(device);
    auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{DXGI_FORMAT_R32G32B32_UINT};
    ASSERT_TRUE(SUCCEEDED(
        native->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))));
    if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET))
      continue;
    if (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
      continue;
    ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
    ASSERT_TRUE(compute);
    auto assist = native->GetNativeQueue(QUEUE_TYPE_ASSIST)->GetTimeline()->NativeFence();
    const std::array<uint32_t, 12> pixels{};
    const std::array<uint32_t, 3> pixel{5, 7, 11};
    enum class FirstUse { AllMips, OneMip, ReadBeforeUpload };
    for (auto use : {FirstUse::AllMips, FirstUse::OneMip, FirstUse::ReadBeforeUpload}) {
      const auto before = assist->GetCompletedValue();
      ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32_UINT, 2, 2, 1, 2});
      ASSERT_TRUE(image);
      auto target = QueryInterfacePtr<backend::d3d12::ID3D12Image>(image.Get());
      if (!target->NeedsInitialization())
        GTEST_SKIP() << "The allocator used a committed RGB32_UINT texture";
      ObjPtr<ICommandContext> upload = compute->CreateCommandContext();
      ASSERT_TRUE(upload);
      if (use == FirstUse::ReadBeforeUpload) {
        ObjPtr<IDownloadToken> early = upload->CmdDownloadImage(image.Get());
        ASSERT_TRUE(early);
      }
      if (use != FirstUse::OneMip)
        ASSERT_TRUE(upload->CmdUploadImage(image.Get(), pixels.data(), sizeof(pixels) / 2));
      ASSERT_TRUE(upload->CmdUploadImage(image.Get(), pixel.data(), sizeof(pixel), 1));
      ObjPtr<ISubmissionToken> done = upload->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      EXPECT_FALSE(target->NeedsInitialization());
      EXPECT_EQ(assist->GetCompletedValue(), before + (use != FirstUse::AllMips));

      // A later access to mip zero must not discard the previously uploaded mip one.
      ObjPtr<ICommandContext> read = compute->CreateCommandContext();
      ASSERT_TRUE(read);
      ObjPtr<IDownloadToken> base = read->CmdDownloadImage(image.Get());
      ObjPtr<IDownloadToken> mip = read->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 1});
      ASSERT_TRUE(base && mip);
      ObjPtr<ISubmissionToken> readback = read->Submit();
      ASSERT_TRUE(readback && readback->WaitHost());
      EXPECT_EQ(assist->GetCompletedValue(), before + (use != FirstUse::AllMips));
      std::array<uint32_t, 3> result{};
      ASSERT_TRUE(mip->CopyTo(result.data(), sizeof(result)));
      EXPECT_EQ(result, pixel);
    }
    return;
  }
  GTEST_SKIP() << "No RGB32_UINT render target without typed UAV support is available";
}

TEST(RhiD3D12Image, PartialDepthStencilClearInitializesTheWholeImage) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  for (bool depth_clear : {false, true}) {
    ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D24_UNORM_S8_UINT, 4, 4, 1, 2});
    ASSERT_TRUE(depth);
    auto target = QueryInterfacePtr<backend::d3d12::ID3D12Image>(depth.Get());
    const auto pending = target->NeedsInitialization();
    // The RHI upload API has no depth/stencil plane selection.
    const std::array<uint32_t, 16> pixels{};
    ObjPtr<ICommandContext> upload = queue->CreateCommandContext();
    ASSERT_TRUE(upload);
    EXPECT_FALSE(upload->CmdUploadImage(depth.Get(), pixels.data(), 4 * sizeof(uint32_t)));
    EXPECT_FALSE(ObjPtr<ISubmissionToken>(upload->Submit()));
    EXPECT_EQ(target->NeedsInitialization(), pending);

    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    RenderingInfo pass;
    pass.depth_stencil.image = depth.Get();
    pass.depth_stencil.depth_load_op = depth_clear ? ATTACHMENT_LOAD_OP_CLEAR : ATTACHMENT_LOAD_OP_DISCARD;
    pass.depth_stencil.stencil_load_op = depth_clear ? ATTACHMENT_LOAD_OP_DISCARD : ATTACHMENT_LOAD_OP_CLEAR;
    ASSERT_TRUE(commands && commands->CmdBeginRendering(pass) && commands->CmdEndRendering());
    EXPECT_EQ(target->NeedsInitialization(), pending);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    EXPECT_FALSE(target->NeedsInitialization());
  }
}

TEST(RhiD3D12Image, AttachmentLeasesFollowViewsRetainedByCommands) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  auto owner = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
  ObjPtr<IImage> color = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 8, 8});
  ASSERT_TRUE(color && depth);
  EXPECT_EQ(owner->RTVPool().GetPageCounts().second, 0u);
  EXPECT_EQ(owner->DSVPool().GetPageCounts().second, 0u);
  ObjPtr<IImageView> target =
      device->CreateImageView(color.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT});
  ObjPtr<IImageView> z =
      device->CreateImageView(depth.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT});
  ASSERT_TRUE(target && z);
  auto handle = rhi::QueryInterfacePtr<backend::d3d12::ID3D12ImageView>(target.Get())->Descriptor().ptr;
  EXPECT_NE(handle, 0u);
  EXPECT_EQ(owner->RTVPool().GetPageCounts().second, 1u);
  EXPECT_EQ(owner->DSVPool().GetPageCounts().second, 1u);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  RenderingInfo rendering;
  auto &attachment = rendering.color_attachments.emplace_back();
  attachment.view = target.Get();
  attachment.load_op = ATTACHMENT_LOAD_OP_CLEAR;
  rendering.depth_stencil.view = z.Get();
  rendering.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  ASSERT_TRUE(commands->CmdBeginRendering(rendering));
  ASSERT_TRUE(commands->CmdEndRendering());
  EXPECT_EQ(rhi::QueryInterfacePtr<backend::d3d12::ID3D12ImageView>(target.Get())->Descriptor().ptr, handle);
  target.Release();
  z.Release();
  // Images stay alive while the recording is abandoned. Only the recording owns the views.
  EXPECT_EQ(owner->RTVPool().GetPageCounts().second, 1u);
  EXPECT_EQ(owner->DSVPool().GetPageCounts().second, 1u);
  commands.Release();
  EXPECT_EQ(owner->RTVPool().GetPageCounts().second, 0u);
  EXPECT_EQ(owner->DSVPool().GetPageCounts().second, 0u);
}
#endif

TEST_P(RhiImage, UploadRowsPreservePixelsWithDifferentSourceAndDestinationPitch) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 3, 3});
  ASSERT_TRUE(image);
  // Twelve useful bytes per row, with eight bytes of caller-owned padding.
  // D3D12 uses a different, 256-byte destination pitch for this image.
  std::array<uint8_t, 60> source;
  source.fill(0xcd);
  for (uint32_t y = 0; y < 3; ++y)
    for (uint32_t x = 0; x < 3; ++x) {
      const std::array<uint8_t, 4> pixel{uint8_t(x * 70), uint8_t(y * 80), 37, 255};
      std::memcpy(source.data() + y * 20 + x * 4, pixel.data(), pixel.size());
    }
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadImage(image.Get(), source.data(), 20));
  source.fill(0);  // Recording must already own the uploaded bytes.
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  for (uint32_t y = 0; y < 3; ++y)
    for (uint32_t x = 0; x < 3; ++x) {
      std::array<uint8_t, 4> pixel{};
      ReadPixel(device.Get(), image.Get(), GetParam(), x, y, pixel);
      EXPECT_EQ(pixel, (std::array<uint8_t, 4>{uint8_t(x * 70), uint8_t(y * 80), 37, 255}));
    }
}

TEST_P(RhiImage, PresentationConvertsAllColorSpacesAndPreservesHDR) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  backend::ImagePresenter presenter(device.Get());
  ObjPtr<IImage> input = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 2, 2});
  ObjPtr<IImage> encoded = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 2, 2});
  ObjPtr<IImage> converted = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 2, 2});
  ObjPtr<IImage> decoded = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 2, 2});
  ASSERT_TRUE(input && encoded && converted && decoded);
  constexpr float white = 2.5f;
  for (int from = 0; from <= 3; ++from) {
    for (int to = 0; to <= 3; ++to) {
      SCOPED_TRACE(std::to_string(from) + " -> " + std::to_string(to));
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands->CmdClearImage(input.Get(), {0.1f, 0.3f, 0.7f, 0.6f}));
      ASSERT_TRUE(presenter.Record(commands.Get(), input.Get(), encoded.Get(), COLOR_SPACE_BT709_LINEAR,
                                   ColorSpace(from), 1.0f));
      ASSERT_TRUE(
          presenter.Record(commands.Get(), encoded.Get(), converted.Get(), ColorSpace(from), ColorSpace(to), white));
      ASSERT_TRUE(presenter.Record(commands.Get(), converted.Get(), decoded.Get(), ColorSpace(to),
                                   COLOR_SPACE_BT709_LINEAR, white));
      auto result = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(decoded.Get(), {0, 0, 1, 1}));
      auto done = ObjPtr<ISubmissionToken>(commands->Submit());
      ASSERT_TRUE(result && done && done->WaitHost());
      std::array<float, 4> pixel{};
      ASSERT_TRUE(result->CopyTo(pixel.data(), sizeof(pixel)));
      // Inputs use the nominal encoding, independent of window white. Only
      // scRGB/PQ output encoding scales RGB; decoding must not undo that scale.
      const float scale = to == COLOR_SPACE_EXTENDED_SRGB_LINEAR || to == COLOR_SPACE_HDR10_ST2084 ? white : 1.0f;
      const float expected[] = {0.1f * scale, 0.3f * scale, 0.7f * scale, 0.6f};
      for (int c = 0; c < 4; ++c)
        EXPECT_NEAR(pixel[c], expected[c], 0.0005f);
    }
  }
  for (auto space : {COLOR_SPACE_SRGB_NONLINEAR, COLOR_SPACE_EXTENDED_SRGB_LINEAR, COLOR_SPACE_HDR10_ST2084,
                     COLOR_SPACE_BT709_LINEAR}) {
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands->CmdClearImage(input.Get(), {4.0f, 2.0f, 1.0f, 1.0f}));
    ASSERT_TRUE(presenter.Record(commands.Get(), input.Get(), encoded.Get(), COLOR_SPACE_BT709_LINEAR, space, white));
    ASSERT_TRUE(presenter.Record(commands.Get(), encoded.Get(), decoded.Get(), space, COLOR_SPACE_BT709_LINEAR, white));
    auto result = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(decoded.Get(), {0, 0, 1, 1}));
    auto done = ObjPtr<ISubmissionToken>(commands->Submit());
    ASSERT_TRUE(result && done && done->WaitHost());
    std::array<float, 4> pixel{};
    ASSERT_TRUE(result->CopyTo(pixel.data(), sizeof(pixel)));
    const float scale = space == COLOR_SPACE_EXTENDED_SRGB_LINEAR || space == COLOR_SPACE_HDR10_ST2084 ? white : 1.0f;
    EXPECT_NEAR(pixel[0], space == COLOR_SPACE_SRGB_NONLINEAR ? 1.0f : 4.0f * scale, 0.004f);
    EXPECT_NEAR(pixel[1], space == COLOR_SPACE_SRGB_NONLINEAR ? 1.0f : 2.0f * scale, 0.004f);
  }
}

TEST_P(RhiImage, PresentImageUsesTheSelectedSwapChainEncoding) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP();
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "Present image color spaces"});
  ASSERT_TRUE(window);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> source = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 4, 4});
  ASSERT_TRUE(source);
  for (auto space : {COLOR_SPACE_SRGB_NONLINEAR, COLOR_SPACE_EXTENDED_SRGB_LINEAR, COLOR_SPACE_HDR10_ST2084,
                     COLOR_SPACE_BT709_LINEAR}) {
    if (!window->SetColorSpace(space))
      continue;
    SCOPED_TRACE(ColorSpaceName(space));
    ObjPtr<IImage> frame = window->GetNextImage();
    ASSERT_TRUE(frame);
    EXPECT_FALSE(ObjPtr<IImageView>(device->CreateImageView(frame.Get())));
    EXPECT_FALSE(ObjPtr<IImageView>(
        device->CreateImageView(frame.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT})));
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands->CmdClearImage(source.Get(), {0.1f, 0.3f, 0.7f, 1.0f}));
    ASSERT_TRUE(commands->CmdPresentImage(window.Get(), source.Get(), COLOR_SPACE_BT709_LINEAR));
    auto result = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(frame.Get(), {10, 10, 1, 1}));
    auto done = ObjPtr<ISubmissionToken>(commands->Submit());
    ASSERT_TRUE(result && done && done->WaitHost());
    std::array<uint8_t, 16> bytes{};
    ASSERT_TRUE(result->CopyTo(bytes.data(), bytes.size()));
    std::array<float, 3> pixel{};
    auto format = frame->GetDesc().format;
    if (format == IMAGE_FORMAT_R16G16B16A16_SFLOAT) {
      uint16_t half[4];
      std::memcpy(half, bytes.data(), sizeof(half));
      for (int c = 0; c < 3; ++c)
        pixel[c] = glm::unpackHalf1x16(half[c]);
    } else if (format == IMAGE_FORMAT_R10G10B10A2_UNORM || format == IMAGE_FORMAT_B10G10R10A2_UNORM) {
      uint32_t packed;
      std::memcpy(&packed, bytes.data(), sizeof(packed));
      for (int c = 0; c < 3; ++c)
        pixel[c] = float((packed >> (10 * c)) & 1023) / 1023;
      if (format == IMAGE_FORMAT_B10G10R10A2_UNORM)
        std::swap(pixel[0], pixel[2]);
    } else {
      for (int c = 0; c < 3; ++c)
        pixel[c] = bytes[c] / 255.0f;
      if (format == IMAGE_FORMAT_B8G8R8A8_UNORM)
        std::swap(pixel[0], pixel[2]);
    }
    std::array<float, 3> expected{0.1f, 0.3f, 0.7f};
    const float scale = window->GetHDRReferenceWhiteScale();
    if (space == COLOR_SPACE_SRGB_NONLINEAR) {
      for (auto &c : expected)
        c = 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    } else if (space == COLOR_SPACE_EXTENDED_SRGB_LINEAR) {
      for (auto &c : expected)
        c *= scale;
    } else if (space == COLOR_SPACE_HDR10_ST2084) {
      expected = {0.627404f * 0.1f + 0.329283f * 0.3f + 0.043313f * 0.7f,
                  0.069097f * 0.1f + 0.919540f * 0.3f + 0.011362f * 0.7f,
                  0.016391f * 0.1f + 0.088013f * 0.3f + 0.895595f * 0.7f};
#ifdef _WIN32
      const float unit = 80;
#elif defined(__APPLE__)
      const float unit = 100;
#else
      const float unit = 203;
#endif
      for (auto &c : expected) {
        const auto p = std::pow(c * scale * unit / 10000, 2610.0f / 16384);
        c = std::pow((3424.0f / 4096 + (2413.0f / 128) * p) / (1 + (2392.0f / 128) * p), 2523.0f / 32);
      }
    }
    for (int c = 0; c < 3; ++c)
      EXPECT_NEAR(pixel[c], expected[c], 0.003f);
  }
}

TEST_P(RhiImage, ExplicitImGuiAndPresentConsumeEachUpdateOnce) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP();
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "Linear ImGui consumption"});
  ASSERT_TRUE(window && window->EnableImGui());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 160, 120});
  ObjPtr<IImage> unused = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, 160, 120});
  ASSERT_TRUE(target && unused);
  auto update = [&] {
    return window->UpdateImGui([] {
      ImGui::GetForegroundDrawList()->AddRectFilled({0, 0}, ImGui::GetIO().DisplaySize, IM_COL32(128, 0, 0, 128));
    });
  };
  ASSERT_TRUE(update());
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands->CmdClearImage(target.Get(), {0.0f, 0.0f, 0.25f, 1.0f}));
  ASSERT_TRUE(commands->CmdClearImage(unused.Get(), {0.0f, 0.0f, 0.0f, 1.0f}));
  ASSERT_TRUE(commands->CmdDrawImGui(window.Get(), target.Get()));
  ASSERT_TRUE(commands->CmdDrawImGui(window.Get(), target.Get()));  // Does not blend twice.
  ObjPtr<IImage> frame = window->GetNextImage();
  ASSERT_TRUE(commands->CmdPresentImage(window.Get(), target.Get(), COLOR_SPACE_BT709_LINEAR));
  ASSERT_TRUE(commands->CmdDrawImGui(window.Get(), unused.Get()));
  auto linear = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(target.Get(), {10, 10, 1, 1}));
  auto output = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(frame.Get(), {10, 10, 1, 1}));
  auto blank = ObjPtr<IDownloadToken>(commands->CmdDownloadImage(unused.Get(), {10, 10, 1, 1}));
  auto done = ObjPtr<ISubmissionToken>(commands->Submit());
  ASSERT_TRUE(linear && output && blank && done && done->WaitHost());
  std::array<float, 4> pixel{};
  ASSERT_TRUE(linear->CopyTo(pixel.data(), sizeof(pixel)));
  const float alpha = 128.0f / 255;
  const float red = std::pow((128.0f / 255 + 0.055f) / 1.055f, 2.4f) * alpha;
  EXPECT_NEAR(pixel[0], red, 0.0001f);
  EXPECT_NEAR(pixel[2], 0.25f * (1 - alpha), 0.0001f);
  std::array<uint8_t, 4> screen{};
  ASSERT_TRUE(output->CopyTo(screen.data(), screen.size()));
  if (frame->GetDesc().format == IMAGE_FORMAT_B8G8R8A8_UNORM)
    std::swap(screen[0], screen[2]);
  EXPECT_NEAR(screen[0], (1.055f * std::pow(red, 1.0f / 2.4f) - 0.055f) * 255, 1.0f);
  ASSERT_TRUE(blank->CopyTo(pixel.data(), sizeof(pixel)));
  EXPECT_EQ(pixel[0], 0.0f);
  commands.Release();
  frame.Release();
  done.Release();
  // Conversely, ordinary Present consumes the update before an explicit draw.
  ASSERT_TRUE(update());
  commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  frame = window->GetNextImage();
  ASSERT_TRUE(frame && commands->CmdClearImage(frame.Get(), {0.0f, 0.0f, 0.0f, 1.0f}));
  ASSERT_TRUE(commands->CmdPresent(window.Get()));
  ASSERT_TRUE(commands->CmdDrawImGui(window.Get(), unused.Get()));
  blank = commands->CmdDownloadImage(unused.Get(), {10, 10, 1, 1});
  done = commands->Submit();
  ASSERT_TRUE(blank && done && done->WaitHost());
  ASSERT_TRUE(blank->CopyTo(pixel.data(), sizeof(pixel)));
  EXPECT_EQ(pixel[0], 0.0f);
}

TEST_P(RhiImage, ImGuiOverlayPreservesBackgroundClipsAndBlends) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop for the ImGui platform backend.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "ImGui pixel verification"});
  ASSERT_TRUE(window);
  ASSERT_TRUE(window->EnableImGui());
  ObjPtr<IImage> frame = window->GetNextImage();
  ASSERT_TRUE(frame);
  const auto width = frame->GetDesc().width;
  const auto height = frame->GetDesc().height;
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, width, height});
  ObjPtr<IImage> texture = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ASSERT_TRUE(target && texture);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ImVec2 framebuffer_scale;
  auto draw_window = [&] {
    framebuffer_scale = ImGui::GetIO().DisplayFramebufferScale;
    auto *draw = ImGui::GetForegroundDrawList();
    // Force 16-bit draw-index rollover and VtxOffset handling.
    for (int i = 0; i < 17000; ++i)
      draw->AddRectFilled({130, 90}, {140, 100}, IM_COL32_WHITE);
    draw->PushClipRect({10, 10}, {50, 50});
    draw->AddRectFilled({0, 0}, {80, 80}, IM_COL32(255, 0, 0, 128));
    draw->PopClipRect();
    draw->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
    draw->AddImage(static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(texture.Get())), {80, 10}, {110, 40});
  };
  ASSERT_TRUE(window->UpdateImGui(draw_window));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands->CmdClearImage(target.Get(), {0.0f, 0.0f, 1.0f, 1.0f}));
  const uint32_t green = 0xff00ff00;
  ASSERT_TRUE(commands->CmdUploadImage(texture.Get(), &green, 4));
  ASSERT_TRUE(RecordNativeImGui(window.Get(), commands.Get(), target.Get()));
  ASSERT_TRUE(window->EnableImGui(false));
  texture.Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  auto read = [&](int x, int y, std::array<uint8_t, 4> expected) {
    std::array<uint8_t, 4> pixel{};
    ReadPixel(device.Get(), target.Get(), GetParam(), uint32_t(x * framebuffer_scale.x),
              uint32_t(y * framebuffer_scale.y), pixel);
    for (int i = 0; i < 4; ++i)
      EXPECT_NEAR(pixel[i], expected[i], 1) << "pixel " << x << "," << y << " channel " << i;
  };
  read(20, 20, {128, 0, 127, 255});
  read(5, 5, {0, 0, 255, 255});
  read(60, 20, {0, 0, 255, 255});
  read(90, 20, {0, 255, 0, 255});
  read(135, 95, {255, 255, 255, 255});
}

TEST_P(RhiImage, ImGuiHDRPreservesSolidColorsAndBlendsInOutputSpace) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop for ImGui platform input.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  constexpr uint32_t width = 160, height = 120;
  // Exercise a viewport larger than the offscreen target even without an OS minimum window size.
  ObjPtr<IWindow> window = device->CreateGLFWWindow({320, 240, "HDR UI color verification"});
  ASSERT_TRUE(window);
  auto ui = backend::WindowImGui::Create(device.Get(), window->GLFWWindow(), nullptr, 13);
  ASSERT_TRUE(ui);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<IImage> texture = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ASSERT_TRUE(texture);
  ObjPtr<ICommandContext> upload = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  const uint8_t texel[] = {128, 64, 200, 128};
  ASSERT_TRUE(upload && upload->CmdUploadImage(texture.Get(), texel, 4));
  ObjPtr<ISubmissionToken> uploaded = upload->Submit();
  ASSERT_TRUE(uploaded && uploaded->WaitHost());
  auto linear = [](double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
#if defined(__APPLE__)
  constexpr double pq_unit = 100;
#elif defined(_WIN32)
  constexpr double pq_unit = 80;
#else
  constexpr double pq_unit = 203;
#endif
  auto encode = [&](std::array<double, 3> c, ColorSpace space, double white) {
    if (space == COLOR_SPACE_HDR10_ST2084) {
      c = {0.627404 * c[0] + 0.329283 * c[1] + 0.043313 * c[2], 0.069097 * c[0] + 0.919540 * c[1] + 0.011362 * c[2],
           0.016391 * c[0] + 0.088013 * c[1] + 0.895595 * c[2]};
      for (auto &v : c) {
        const double p = std::pow((std::max)(v, 0.0) * white * pq_unit / 10000, 2610.0 / 16384);
        v = std::pow((3424.0 / 4096 + (2413.0 / 128) * p) / (1 + (2392.0 / 128) * p), 2523.0 / 32);
      }
    } else if (space == COLOR_SPACE_EXTENDED_SRGB_LINEAR) {
      for (auto &v : c)
        v *= white;
    }
    return c;
  };
  auto draw = [&] {
    auto *list = ImGui::GetForegroundDrawList();
    // Map offscreen pixel coordinates into the actual ImGui viewport.
    const auto *viewport = ImGui::GetMainViewport();
    auto point = [&](float x, float y) {
      return ImVec2{viewport->Pos.x + x * viewport->Size.x / width, viewport->Pos.y + y * viewport->Size.y / height};
    };
    list->AddRectFilled(point(0, 0), point(30, 30), IM_COL32(128, 128, 128, 255));
    list->AddRectFilled(point(90, 0), point(120, 30), IM_COL32(180, 50, 100, 255));
    list->AddRectFilled(point(30, 0), point(60, 30), IM_COL32(220, 40, 80, 128));
    list->AddRectFilled(point(30, 0), point(60, 30), IM_COL32(40, 180, 200, 96));
    list->AddImage(static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(texture.Get())), point(60, 0), point(90, 30),
                   {0, 0}, {1, 1}, IM_COL32(180, 220, 255, 192));
  };
  // All output encodings are exercised even on an SDR-only desktop.
  ObjPtr<IImage> sdr = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, width, height});
  ASSERT_TRUE(sdr && ui->Update(draw));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdClearImage(sdr.Get(), {0.2f, 0.3f, 0.4f, 1.0f}));
  ASSERT_TRUE(ui->Record(commands.Get(), sdr.Get()));
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  std::array<uint8_t, 4> baseline{};
  ReadPixel(device.Get(), sdr.Get(), GetParam(), 10, 10, baseline);
  EXPECT_EQ(baseline, (std::array<uint8_t, 4>{128, 128, 128, 255}));
  for (auto space : {COLOR_SPACE_EXTENDED_SRGB_LINEAR, COLOR_SPACE_HDR10_ST2084, COLOR_SPACE_BT709_LINEAR,
                     COLOR_SPACE_EXTENDED_SRGB_LINEAR}) {
    for (float white : {1.0f, 2.5f}) {
      SCOPED_TRACE(int(space));
      SCOPED_TRACE(white);
      ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R16G16B16A16_SFLOAT, width, height});
      ASSERT_TRUE(target && ui->Update(draw));
      const auto bg = encode({linear(0.2), linear(0.3), linear(0.4)}, space, white);
      std::array<std::array<double, 3>, 5> expected{bg, bg, bg, bg, bg};
      expected[3] = encode({linear(180.0 / 255), linear(50.0 / 255), linear(100.0 / 255)}, space, white);
      expected[0] = encode({linear(128.0 / 255), linear(128.0 / 255), linear(128.0 / 255)}, space, white);
      auto blend = [&](size_t sample, std::array<double, 3> rgb, double alpha) {
        for (auto &v : rgb)
          v = linear(v);
        const auto encoded = encode(rgb, space, white);
        for (size_t c = 0; c < 3; ++c)
          expected[sample][c] = encoded[c] * alpha + expected[sample][c] * (1 - alpha);
      };
      blend(1, {220.0 / 255, 40.0 / 255, 80.0 / 255}, 128.0 / 255);
      blend(1, {40.0 / 255, 180.0 / 255, 200.0 / 255}, 96.0 / 255);
      blend(2, {128.0 * 180 / (255 * 255), 64.0 * 220 / (255 * 255), 200.0 / 255}, 128.0 * 192 / (255 * 255));
      commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands && commands->CmdClearImage(target.Get(), {float(bg[0]), float(bg[1]), float(bg[2]), 1.0f}));
      ASSERT_TRUE(ui->Record(commands.Get(), target.Get(), space, white));
      done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      for (size_t i = 0; i < expected.size(); ++i) {
        std::array<uint8_t, 8> bytes{};
        ReadPixel(device.Get(), target.Get(), GetParam(), uint32_t(i * 30 + 10), 10, bytes);
        uint16_t halves[4];
        std::memcpy(halves, bytes.data(), 8);
        for (int channel = 0; channel < 3; ++channel)
          EXPECT_NEAR(glm::unpackHalf1x16(halves[channel]), expected[i][channel], 0.002)
              << "sample " << i << " channel " << channel;
      }
      // Direct rendering must leave background highlights untouched.
      const auto highlight = encode({4, 2, 1}, space, white);
      ASSERT_TRUE(ui->Update(draw));
      commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands && commands->CmdClearImage(
                                  target.Get(), {float(highlight[0]), float(highlight[1]), float(highlight[2]), 1.0f}));
      ASSERT_TRUE(ui->Record(commands.Get(), target.Get(), space, white));
      done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::array<uint8_t, 8> bytes{};
      ReadPixel(device.Get(), target.Get(), GetParam(), 120, 90, bytes);
      uint16_t halves[4];
      std::memcpy(halves, bytes.data(), 8);
      for (int channel = 0; channel < 3; ++channel)
        EXPECT_NEAR(glm::unpackHalf1x16(halves[channel]), highlight[channel], 0.02);
    }
  }
}

TEST_P(RhiImage, ImGuiEmptyFrameDoesNotReplayPreviousDraws) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({320, 240, "ImGui empty frame"});
  ASSERT_TRUE(window);
  ASSERT_TRUE(window->EnableImGui());
  ObjPtr<IImage> frame = window->GetNextImage();
  ASSERT_TRUE(frame);
  ObjPtr<IImage> target = device->CreateImage(
      {IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, frame->GetDesc().width, frame->GetDesc().height});
  ASSERT_TRUE(target);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  bool record_ui = true;
  auto draw_window = [&] {
    if (!record_ui)
      return;
    ImGui::GetForegroundDrawList()->AddRectFilled({0, 0}, ImGui::GetIO().DisplaySize, IM_COL32_WHITE);
  };
  auto original_context = rhi::QueryInterfacePtr<backend::IBackendWindow>(window.Get()).Get()->GetImGuiContext();
  for (bool visible : {true, false, false, true, false}) {
    record_ui = visible;
    ASSERT_TRUE(window->UpdateImGui(draw_window));
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdClearImage(target.Get(), {0.0f, 0.0f, 1.0f, 1.0f}));
    ASSERT_TRUE(RecordNativeImGui(window.Get(), commands.Get(), target.Get()));
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done);
    ASSERT_TRUE(done->WaitHost());
    std::array<uint8_t, 4> pixel{};
    ReadPixel(device.Get(), target.Get(), GetParam(), 20, 20, pixel);
    const uint8_t channel = visible ? 255 : 0;
    EXPECT_EQ(pixel, (std::array<uint8_t, 4>{channel, channel, 255, 255}));
    EXPECT_EQ(rhi::QueryInterfacePtr<backend::IBackendWindow>(window.Get()).Get()->GetImGuiContext(), original_context);
  }
}

TEST_P(RhiImage, ImGuiBuffersPreserveQueuedFramesAcrossReuseAndGrowth) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({320, 240, "ImGui buffer reuse"});
  ASSERT_TRUE(window && window->EnableImGui());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  std::vector<ObjPtr<IImage>> targets;
  std::vector<ObjPtr<ICommandContext>> recordings;
  int frame = 0;
  for (int rectangles : {1, 1, 128, 2, 256, 1}) {
    ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 320, 240});
    ASSERT_TRUE(target);
    const auto color = frame++ % 2 ? IM_COL32(0, 255, 0, 255) : IM_COL32(255, 0, 0, 255);
    ASSERT_TRUE(window->UpdateImGui([&] {
      for (int i = 0; i < rectangles; ++i)
        ImGui::GetForegroundDrawList()->AddRectFilled({0, 0}, ImGui::GetIO().DisplaySize, color);
    }));
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdClearImage(target.Get(), {0.0f, 0.0f, 1.0f, 1.0f}));
    ASSERT_TRUE(RecordNativeImGui(window.Get(), commands.Get(), target.Get()));
    targets.push_back(target);
    recordings.push_back(commands);
  }
  // Release the owner's buffers before submitting any of the recorded uploads/draws.
  ASSERT_TRUE(window->EnableImGui(false));
  std::vector<ObjPtr<ISubmissionToken>> submissions;
  for (auto &commands : recordings) {
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done);
    submissions.push_back(done);
  }
  ASSERT_TRUE(submissions.back()->WaitHost());
  for (size_t i = 0; i < targets.size(); ++i) {
    std::array<uint8_t, 4> pixel{};
    ReadPixel(device.Get(), targets[i].Get(), GetParam(), 20, 20, pixel);
    EXPECT_EQ(pixel, (i % 2 ? std::array<uint8_t, 4>{0, 255, 0, 255} : std::array<uint8_t, 4>{255, 0, 0, 255}));
  }
}

TEST_P(RhiImage, ImGuiUpdateChangesSceneBeforeRecordingAndConsumesLatestFrameOnce) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IWindow> window = device->CreateGLFWWindow({320, 240, "ImGui explicit update"});
  ASSERT_TRUE(window);
  bool disabled_callback_ran = false;
  ASSERT_TRUE(window->UpdateImGui([&] { disabled_callback_ran = true; }));
  EXPECT_FALSE(disabled_callback_ran);
  ASSERT_TRUE(window->EnableImGui());
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 320, 240});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(target && queue);
  int updates = 0;
  ClearValue background{0.0f, 0.0f, 1.0f, 1.0f};
  ImVec2 target_scale{};
  auto draw_window = [&] {
    ++updates;
    background = {0.0f, 1.0f, 0.0f, 1.0f};
    // The renderer maps logical UI coordinates to this offscreen target, whose
    // extent need not match the window's Retina/high-DPI framebuffer.
    const auto display_size = ImGui::GetIO().DisplaySize;
    const auto extent = target->GetDesc();
    target_scale = {float(extent.width) / display_size.x, float(extent.height) / display_size.y};
    ImGui::GetForegroundDrawList()->AddRectFilled({0, 0}, {40, 40},
                                                  updates == 1 ? IM_COL32(255, 0, 0, 255) : IM_COL32_WHITE);
  };
  const auto previous = ImGui::GetCurrentContext();
  auto record = [&](bool overlay) {
    const auto before = updates;
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdClearImage(target.Get(), background));
    ASSERT_TRUE(RecordNativeImGui(window.Get(), commands.Get(), target.Get()));
    EXPECT_EQ(updates, before);  // Recording must not run UI logic.
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    std::array<uint8_t, 4> pixel{};
    ReadPixel(device.Get(), target.Get(), GetParam(), uint32_t(20 * target_scale.x), uint32_t(20 * target_scale.y),
              pixel);
    EXPECT_EQ(pixel, (overlay ? std::array<uint8_t, 4>{255, 255, 255, 255} : std::array<uint8_t, 4>{0, 255, 0, 255}));
    ReadPixel(device.Get(), target.Get(), GetParam(), 300, 220, pixel);
    EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 255, 0, 255}));
    EXPECT_EQ(ImGui::GetCurrentContext(), previous);
  };
  ASSERT_TRUE(window->UpdateImGui(draw_window));
  EXPECT_EQ(updates, 1);
  EXPECT_EQ(background.color.float32, (std::array<float, 4>{0, 1, 0, 1}));
  EXPECT_EQ(ImGui::GetCurrentContext(), previous);
  ASSERT_TRUE(window->UpdateImGui(draw_window));  // Replaces pending red UI with white UI.
  EXPECT_EQ(updates, 2);
  record(true);
  record(false);  // No update: never replay the previous overlay.
  ASSERT_TRUE(window->UpdateImGui({}));
  EXPECT_EQ(updates, 2);  // An empty callback does not reuse a previous callback.
  record(false);
  auto lifetime = std::make_shared<int>(0);
  std::weak_ptr<int> borrowed = lifetime;
  ASSERT_TRUE(window->UpdateImGui([lifetime] { ++*lifetime; }));
  EXPECT_EQ(*lifetime, 1);
  lifetime.reset();
  EXPECT_TRUE(borrowed.expired());  // Neither the callback nor its captures are retained.
  record(false);
  ASSERT_TRUE(window->UpdateImGui(draw_window));
  ASSERT_TRUE(window->EnableImGui(false));
  ASSERT_TRUE(window->EnableImGui());
  record(false);  // Disabling discards pending UI data.
}

TEST_P(RhiImage, OffscreenClearDrawReadbackAndReuse) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
#if !defined(NDEBUG)
  EXPECT_EQ(device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 0, 64}), nullptr);
#endif
  EXPECT_EQ(device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_UNKNOWN, 64, 64}), nullptr);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  const std::string source = R"(
    float4 VSMain(uint id : SV_VertexID) : SV_Position {
      float2 positions[3] = {float2(0,0.75),float2(-0.75,-0.75),float2(0.75,-0.75)};
      return float4(positions[id],0,1);
    }
    float4 PSMain() : SV_Target0 { return float4(1,0,0,1); }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs);
  ASSERT_TRUE(ps);
  for (auto format : {IMAGE_FORMAT_R8G8B8A8_UNORM, IMAGE_FORMAT_B8G8R8A8_UNORM}) {
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 64, 64});
    ASSERT_TRUE(image);
    ProgramDesc desc;
    desc.vertex_shader = vs.Get();
    desc.fragment_shader = ps.Get();
    desc.color_formats = {format};
    ObjPtr<IProgram> program = device->CreateProgram(desc);
    ASSERT_TRUE(program);
    for (int frame = 0; frame < 3; ++frame) {
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands);
      ASSERT_TRUE(commands->CmdClearImage(image.Get(), {0.6f, 0.7f, 0.8f, 1.0f}));
      ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
      ASSERT_TRUE(commands->CmdBeginRendering({{{image.Get(), ATTACHMENT_LOAD_OP_LOAD, ATTACHMENT_STORE_OP_STORE}}}));
      ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
      ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
      ASSERT_TRUE(commands->CmdDraw(3));
      ASSERT_TRUE(commands->CmdEndRendering());
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done);
      commands.Release();
      ASSERT_TRUE(done->WaitHost());
      std::array<uint8_t, 4> pixel{};
      ReadPixel(device.Get(), image.Get(), GetParam(), 32, 32, pixel);
      const size_t red = format == IMAGE_FORMAT_R8G8B8A8_UNORM ? 0 : 2;
      const size_t blue = 2 - red;
      EXPECT_EQ(pixel[red], 255);
      EXPECT_EQ(pixel[1], 0);
      EXPECT_EQ(pixel[blue], 0);
      EXPECT_EQ(pixel[3], 255);
      ReadPixel(device.Get(), image.Get(), GetParam(), 0, 0, pixel);
      EXPECT_NEAR(pixel[red], 153, 1);
      EXPECT_NEAR(pixel[1], 179, 1);
      EXPECT_NEAR(pixel[blue], 204, 1);
      EXPECT_EQ(pixel[3], 255);
    }
  }
}

TEST_P(RhiImage, FragmentRayQueriesRetainIndirectBlasResources) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  DeviceFeatureRequirement required;
  required.ray_query = true;
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection(required);
  if (!device)
    GTEST_SKIP() << "Ray query unavailable";
#if defined(LONGMARCH_METAL_ENABLED)
  if (GetParam() == BACKEND_API_METAL && !rhi::QueryInterfacePtr<backend::metal::IMetalDevice>(device.Get())
                                              .Get()
                                              ->NativeDevice()
                                              ->supportsRaytracingFromRender())
    GTEST_SKIP() << "Render-stage ray query unavailable";
#endif
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 16, 16});
  ASSERT_TRUE(queue && image);
  BottomLevelAccelerationStructureDesc bottom;
  bottom.geometries = {{3}};
  ObjPtr<IBottomLevelAccelerationStructure> blas = device->CreateBottomLevelAccelerationStructure(bottom);
  ObjPtr<ITopLevelAccelerationStructure> tlas = device->CreateTopLevelAccelerationStructure({1});
  const float positions[] = {-1, -1, 0, 0, 1, 0, 1, -1, 0};
  ObjPtr<IBuffer> vertices = device->CreateBuffer({sizeof(positions)});
  ASSERT_TRUE(blas && tlas && vertices);
  ObjPtr<ICommandContext> build = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(build);
  ASSERT_TRUE(build->CmdUploadBuffer(vertices.Get(), 0, positions, sizeof(positions)));
  ASSERT_TRUE(build->CmdBuildBottomLevelAccelerationStructure(blas.Get(), {{{vertices.Get()}, {}}}));
  RayTracingInstance instance;
  instance.blas = blas.Get();
  instance.disable_triangle_culling = true;
  ASSERT_TRUE(build->CmdBuildTopLevelAccelerationStructure(tlas.Get(), {instance}));
  ObjPtr<ISubmissionToken> built = build->Submit();
  ASSERT_TRUE(built);
  build.Release();
  ASSERT_TRUE(built->WaitHost());
  blas.Release();
  vertices.Release();
  const char *source = R"(
RHI_ACCELERATION_STRUCTURE(0,0,scene);
float4 VSMain(uint id:SV_VertexID):SV_Position {
 float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
 return float4(p[id],0,1);
}
float4 PSMain():SV_Target0 {
 RayDesc ray; ray.Origin=float3(0,0,-2); ray.Direction=float3(0,0,1); ray.TMin=0; ray.TMax=10;
 RayQuery<RAY_FLAG_NONE> query; query.TraceRayInline(scene,RAY_FLAG_NONE,255,ray);
 while(query.Proceed()) {}
 return query.CommittedStatus()==COMMITTED_TRIANGLE_HIT ? float4(0,1,0,1) : float4(1,0,0,1);
}
)";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_ACCELERATION_STRUCTURE, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, tlas.Get()));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 16, 16, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 16, 16}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  group.Release();
  tlas.Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), image.Get(), GetParam(), 8, 8, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 255, 0, 255}));
}

TEST_P(RhiImage, EightBindingGroupsDoNotOverlapVertexBuffers) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 16, 16});
  ASSERT_TRUE(queue && image);
  ProgramDesc desc;
  std::string source;
  std::string sum;
  for (uint32_t i = 0; i < 8; ++i) {
    source += "RHI_STRUCTURED_BUFFER(" + std::to_string(i) + ",0,float4,color" + std::to_string(i) + ");\n";
    sum += (i ? "+" : "") + std::string("color") + std::to_string(i) + "[0]";
    desc.pipeline_layout.groups.push_back({{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_ALL, 16}}});
  }
  source += "struct Input { RHI_INPUT(0,float2,position); };\n";
  source += "float4 VSMain(Input input):SV_Position { return float4(input.position,0,1); }\n";
  source += "float4 PSMain():SV_Target0 { return " + sum + "; }\n";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.vertex_bindings = {{8}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT2, 0}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  const float vertices[] = {-1, -1, 3, -1, -1, 3};
  ObjPtr<IBuffer> vertex = device->CreateBuffer({sizeof(vertices)});
  ASSERT_TRUE(vertex);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadBuffer(vertex.Get(), 0, vertices, sizeof(vertices)));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindVertexBuffer(0, vertex.Get()));
  for (uint32_t i = 0; i < 8; ++i) {
    ObjPtr<IBuffer> color = device->CreateBuffer({16});
    ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[i]);
    ASSERT_TRUE(color && group);
    const float value[] = {0.125f, 0, 0.125f, 0.125f};
    ASSERT_TRUE(commands->CmdUploadBuffer(color.Get(), 0, value, sizeof(value)));
    ASSERT_TRUE(group->BindResource(0, color.Get()));
    ASSERT_TRUE(commands->CmdBindGroup(i, group.Get()));
  }
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 16, 16, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 16, 16}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), image.Get(), GetParam(), 8, 8, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 255, 255}));
}

TEST_P(RhiImage, IndexedInstancedAttributesAndOffsetsProduceExpectedPixels) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ASSERT_TRUE(image);
  const std::string source = R"(
    struct Input { RHI_INPUT(3,float2,position); RHI_INPUT(5,float4,color); };
    struct Varying { float4 position : SV_Position; float4 color : COLOR0; };
    Varying VSMain(Input input) { Varying result; result.position=float4(input.position,0,1); result.color=input.color; return result; }
    float4 PSMain(Varying input) : SV_Target0 { return input.color; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.vertex_bindings = {{8, false}, {16, true}};
  desc.vertex_attributes = {{3, 0, INPUT_TYPE_FLOAT2, 0}, {5, 1, INPUT_TYPE_FLOAT4, 0}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  // Skip prefixes with binding/index offsets, then use base vertex and base instance.
  const float vertices[] = {9, 9, 9, 9, 0, .75f, -.75f, -.75f, .75f, -.75f};
  const float colors[] = {0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1};
  const uint16_t indices[] = {99, 99, 0, 1, 2};
  ObjPtr<IBuffer> vertex = device->CreateBuffer({sizeof(vertices)});
  ObjPtr<IBuffer> color = device->CreateBuffer({sizeof(colors)});
  ObjPtr<IBuffer> index = device->CreateBuffer({sizeof(indices)});
  ASSERT_TRUE(vertex);
  ASSERT_TRUE(color);
  ASSERT_TRUE(index);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands->CmdUploadBuffer(vertex.Get(), 0, vertices, sizeof(vertices)));
  ASSERT_TRUE(commands->CmdUploadBuffer(color.Get(), 0, colors, sizeof(colors)));
  ASSERT_TRUE(commands->CmdUploadBuffer(index.Get(), 0, indices, sizeof(indices)));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindVertexBuffer(0, vertex.Get(), 8));
  ASSERT_TRUE(commands->CmdBindVertexBuffer(1, color.Get(), 16));
  ASSERT_TRUE(commands->CmdBindIndexBuffer(index.Get(), INDEX_FORMAT_UINT16, 2));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdDrawIndexed(3, 1, 1, 1, 1));
  ASSERT_TRUE(commands->CmdEndRendering());
  // A smaller attachment must clip an inherited scissor before any rebinding.
  ObjPtr<IImage> smaller = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 32, 32});
  ASSERT_TRUE(smaller);
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{smaller.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 1, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), image.Get(), GetParam(), 32, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
  ReadPixel(device.Get(), image.Get(), GetParam(), 0, 0, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 0, 0, 255}));
}

TEST_P(RhiImage, MultipleTargetsAndDepthRejectOccludedFragments) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> first = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  // Keep an intervening view alive so MRT cannot assume contiguous handles.
  ObjPtr<IImage> spacer = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ASSERT_TRUE(spacer);
  ObjPtr<IImage> second = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 64, 64});
  ASSERT_TRUE(first && second && depth);
  const std::string source = R"(
    struct V { float4 position : SV_Position; float nearValue : COLOR0; };
    V VSMain(uint id : SV_VertexID) {
      float2 p[3] = {float2(0,.75), float2(-.75,-.75),float2(.75,-.75)};
      V v; v.nearValue = id < 3 ? 1 : 0; v.position=float4(p[id%3],id < 3 ? .2 : .8,1); return v;
    }
    struct P { float4 a : SV_Target0; float4 b : SV_Target1; };
    P PSMain(V v) { P p; p.a=float4(v.nearValue,1-v.nearValue,0,1); p.b=float4(0,1-v.nearValue,v.nearValue,1); return p; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {IMAGE_FORMAT_R8G8B8A8_UNORM, IMAGE_FORMAT_R8G8B8A8_UNORM};
  desc.depth_stencil.format = IMAGE_FORMAT_D32_SFLOAT;
  desc.depth_stencil.depth_test = true;
  desc.depth_stencil.depth_write = true;
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  for (int repeat = 0; repeat < 3; ++repeat) {
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
    RenderingInfo rendering;
    rendering.color_attachments = {{first.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}},
                                   {second.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}};
    rendering.depth_stencil.image = depth.Get();
    rendering.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
    ASSERT_TRUE(commands->CmdBeginRendering(rendering));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
    ASSERT_TRUE(commands->CmdDraw(6));
    ASSERT_TRUE(commands->CmdEndRendering());
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done);
    commands.Release();
    ASSERT_TRUE(done->WaitHost());
    std::array<uint8_t, 4> pixel{};
    ReadPixel(device.Get(), first.Get(), GetParam(), 32, 32, pixel);
    EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
    ReadPixel(device.Get(), second.Get(), GetParam(), 32, 32, pixel);
    EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 0, 255, 255}));
  }
}

TEST_P(RhiImage, BindingVersionsPreserveRangesAndArraysAcrossHeapPages) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IImage> red = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ObjPtr<IImage> green = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ObjPtr<IBuffer> uniform = device->CreateBuffer({512});
  const uint64_t factor_offset = BufferArrayTestAlignment(device.Get());
  ObjPtr<IBuffer> factors = device->CreateBuffer({std::max<uint64_t>(256, factor_offset + 16)});
  ASSERT_TRUE(target && red && green && uniform && factors);
  const std::string source = R"(
    struct Selection { uint textureIndex; };
    RHI_UNIFORM(0,3,Selection,selection);
    RHI_TEXTURE2D_ARRAY(1,7,float4,textures);
    RHI_SAMPLER(1,9,nearestSampler);
    RHI_SAMPLER(2,1,changingSampler);
    RHI_STRUCTURED_BUFFER_ARRAY(1,11,float4,factors);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 positions[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(positions[id],0,1);
    }
    float4 PSMain():SV_Target0 {return (selection.textureIndex==0?textures[0].Sample(nearestSampler,float2(.5,.5)):textures[1].Sample(changingSampler,float2(.5,.5)))*factors[1][0];}
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{3, BINDING_UNIFORM_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT}}},
                                 {{{7, BINDING_TEXTURE2D, 2, SHADER_VISIBILITY_FRAGMENT},
                                   {9, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {11, BINDING_STRUCTURED_BUFFER, 2, SHADER_VISIBILITY_FRAGMENT, 16}}},
                                 {{{1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  ObjPtr<IBindingGroup> selection = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ObjPtr<IBindingGroup> material = device->CreateBindingGroup(desc.pipeline_layout.groups[1]);
  ObjPtr<IBindingGroup> sampling = device->CreateBindingGroup(desc.pipeline_layout.groups[2]);
  ASSERT_TRUE(sampling);
  ASSERT_TRUE(selection);
  ASSERT_TRUE(material);
  ASSERT_TRUE(material->BindResource(7, std::vector<IImage *>{red.Get(), green.Get()}));
  ASSERT_TRUE(material->BindResource(9, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{})).Get()));
  if (16 % factor_offset != 0)
    EXPECT_FALSE(material->BindResource(11, std::vector<BufferView>{{factors.Get(), 0, 16}, {factors.Get(), 16, 16}}));
  ASSERT_TRUE(
      material->BindResource(11, std::vector<BufferView>{{factors.Get(), 0, 16}, {factors.Get(), factor_offset, 16}}));
  // Fork only the buffer binding, then destroy the source version. Copied image
  // and sampler descriptors must keep their native handles valid for GPU use.
  WithNativeBindingGroup(material.Get(), [&](auto *native) {
    auto original = RetainBindingVersion(native->CurrentVersion());
    ASSERT_TRUE(material->BindResource(11, std::vector<BufferView>{{factors.Get(), 0, 16}}, 0));
    EXPECT_NE(native->CurrentVersion(), original.Get());
    original.Reset();
  });
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  const uint32_t red_pixel = 0xff0000ff, green_pixel = 0xff00ff00;
  ASSERT_TRUE(commands->CmdUploadImage(red.Get(), &red_pixel, 4));
  ASSERT_TRUE(commands->CmdUploadImage(green.Get(), &green_pixel, 4));
  std::array<uint32_t, 128> constants{};
  constants[64] = 1;
  const float zero[] = {0, 0, 0, 0}, one[] = {1, 1, 1, 1};
  ASSERT_TRUE(commands->CmdUploadBuffer(uniform.Get(), 0, constants.data(), sizeof(constants)));
  ASSERT_TRUE(commands->CmdUploadBuffer(factors.Get(), 0, zero, sizeof(zero)));
  ASSERT_TRUE(commands->CmdUploadBuffer(factors.Get(), factor_offset, one, sizeof(one)));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(1, material.Get()));
  // Changes after binding must not affect this context, including render-pass restarts.
  ASSERT_TRUE(material->BindResource(7, std::vector<IImage *>{green.Get(), red.Get()}));
  ASSERT_TRUE(
      material->BindResource(9, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{SAMPLER_FILTER_NEAREST})).Get()));
  ASSERT_TRUE(material->BindResource(11, std::vector<BufferView>{{factors.Get(), 0, 16}, {factors.Get(), 0, 16}}));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
  // Resource-only and sampler-only groups change independently. The material
  // stays bound across both page rollovers and must be migrated from its old version.
  const int draws = GetParam() == BACKEND_API_D3D12 ? 4200 : 1100;
  for (int i = 0; i < draws; ++i) {
    if (i < 300) {
      SamplerDesc sampler{i % 2 ? SAMPLER_FILTER_LINEAR : SAMPLER_FILTER_NEAREST};
      ASSERT_TRUE(sampling->BindResource(1, ObjPtr<ISampler>(device->CreateSampler(sampler)).Get()));
      ASSERT_TRUE(commands->CmdBindGroup(2, sampling.Get()));
    }
    ASSERT_TRUE(selection->BindResource(3, BufferView{uniform.Get(), uint64_t(i % 2 ? 256 : 0), 256}));
    ASSERT_TRUE(commands->CmdBindGroup(0, selection.Get()));
    // D3D12 builds tables at Draw, but must use the version captured at BindGroup.
    if (i != draws - 1)
      ASSERT_TRUE(selection->BindResource(3, BufferView{uniform.Get(), uint64_t(i % 2 ? 0 : 256), 256}));
    ASSERT_TRUE(commands->CmdSetScissor({i % 2 ? 32 : 0, 0, 32, 64}));
    ASSERT_TRUE(commands->CmdDraw(3));
  }
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12) {
    auto native = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
    // Grow independently from 32: resources reach 4096, samplers reach 256.
    // Earlier recorded draws pin every smaller page until command retirement.
    EXPECT_EQ(native->ResourceDescriptors().GetPageCounts().second, 8u);
    EXPECT_EQ(native->SamplerDescriptors().GetPageCounts().second, 4u);
    for (uint32_t size = 32; size <= 4096; size *= 2)
      EXPECT_EQ(native->ResourceDescriptors().GetPageCounts(size).second, 1u);
    for (uint32_t size = 32; size <= 256; size *= 2)
      EXPECT_EQ(native->SamplerDescriptors().GetPageCounts(size).second, 1u);
  }
#endif
  ASSERT_TRUE(commands->CmdEndRendering());
  sampling.Release();
  material.Release();
  factors.Release();
  red.Release();
  green.Release();
  program.Release();
  // Hold the native queue so rebinding is tested while the submission is truly
  // pending, rather than relying on timing on a fast GPU. The guard also opens
  // the gate on assertion failure, before Device teardown waits for the queue.
  std::shared_ptr<void> gate;
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12) {
    auto native = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
    ObjPtr<IQueue> queue_owner = device->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Queue>(queue_owner.Get()).Get();
    backend::d3d12::ComPtr<ID3D12Fence> fence;
    ASSERT_TRUE(SUCCEEDED(native->NativeDevice()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
    gate = std::shared_ptr<void>(native, [native_queue, fence](void *) {
      EXPECT_TRUE(SUCCEEDED(fence->Signal(1)));
      std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
      EXPECT_TRUE(native_queue->WaitIdle());
    });
    std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
    ASSERT_TRUE(SUCCEEDED(native_queue->NativeQueue()->Wait(fence.Get(), 1)));
  }
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (GetParam() == BACKEND_API_VULKAN) {
    auto native = rhi::QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get()).Get();
    ObjPtr<IQueue> queue_owner = device->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<backend::vulkan::IVulkanQueue>(queue_owner.Get()).Get();
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    create.pNext = &type;
    VkSemaphore semaphore{};
    ASSERT_EQ(vkCreateSemaphore(native->NativeDevice(), &create, nullptr, &semaphore), VK_SUCCESS);
    gate = std::shared_ptr<void>(native, [native, native_queue, semaphore](void *) {
      VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
      signal.semaphore = semaphore;
      signal.value = 1;
      EXPECT_EQ(vkSignalSemaphore(native->NativeDevice(), &signal), VK_SUCCESS);
      std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
      EXPECT_EQ(vkQueueWaitIdle(native_queue->NativeQueue()), VK_SUCCESS);
      vkDestroySemaphore(native->NativeDevice(), semaphore, nullptr);
    });
    const uint64_t value = 1;
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timeline.waitSemaphoreValueCount = 1;
    timeline.pWaitSemaphoreValues = &value;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &timeline;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &semaphore;
    submit.pWaitDstStageMask = &stage;
    std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
    ASSERT_EQ(vkQueueSubmit(native_queue->NativeQueue(), 1, &submit, VK_NULL_HANDLE), VK_SUCCESS);
  }
#endif
#if defined(LONGMARCH_METAL_ENABLED)
  if (GetParam() == BACKEND_API_METAL) {
    auto native = rhi::QueryInterfacePtr<backend::metal::IMetalDevice>(device.Get()).Get();
    ObjPtr<IQueue> queue_owner = device->GetQueue(QUEUE_TYPE_MAIN);
    auto native_queue = rhi::QueryInterfacePtr<backend::metal::IMetalQueue>(queue_owner.Get()).Get();
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto event = NS::TransferPtr(native->NativeDevice()->newSharedEvent());
    ASSERT_TRUE(event);
    gate = std::shared_ptr<void>(native, [native_queue, event](void *) {
      event->setSignaledValue(1);
      std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
      EXPECT_TRUE(native_queue->WaitIdle());
    });
    std::lock_guard<std::mutex> lock(native_queue->QueueMutex());
    auto blocker = native_queue->NativeQueue()->commandBuffer();
    blocker->encodeWait(event.get(), 1);
    blocker->commit();
  }
#endif
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  EXPECT_EQ(done->GetStatus(), SUBMISSION_STATUS_PENDING);
  ASSERT_TRUE(selection->BindResource(3, BufferView{uniform.Get(), 0, 256}));
  selection.Release();
  uniform.Release();
  commands.Release();
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12) {
    auto native = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
    EXPECT_EQ(native->ResourceDescriptors().GetPageCounts().second, 8u);
    EXPECT_EQ(native->SamplerDescriptors().GetPageCounts().second, 4u);
  }
#endif
  gate.reset();
  ASSERT_TRUE(done->WaitHost());
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12) {
    auto native = rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get()).Get();
    EXPECT_EQ(native->ResourceDescriptors().GetPageCounts().second, 0u);
    EXPECT_EQ(native->SamplerDescriptors().GetPageCounts().second, 0u);
  }
#endif
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 16, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
  ReadPixel(device.Get(), target.Get(), GetParam(), 48, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 255, 0, 255}));
}

TEST_P(RhiImage, ExplicitStructuredStrideReadsSecondCompactElement) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 32, 32});
  ObjPtr<IBuffer> buffer = device->CreateBuffer({256});
  ASSERT_TRUE(queue);
  ASSERT_TRUE(target);
  ASSERT_TRUE(buffer);
  const std::string source = R"(
    struct Element { float4 color; float scale; };
    RHI_STRUCTURED_BUFFER(0,0,Element,values);
    RHI_STRUCTURED_BUFFER(0,1,float4,unusedValues);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],0,1);
    }
    float4 PSMain():SV_Target0 { return values[1].color*values[1].scale; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 20},
                                   {1, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);

  // Both backends use the same compact C++ element layout.
  struct Element {
    float color[4];
    float scale;
  };

  static_assert(sizeof(Element) == 20);
  const uint32_t stride = sizeof(Element);
  std::array<uint8_t, 256> data{};
  const float value[] = {1, 0, 0, 1, 1};
  std::memcpy(data.data() + stride, value, sizeof(value));
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, BufferView{buffer.Get(), 0, stride * 2}));
  EXPECT_FALSE(group->BindResource(1, BufferView{buffer.Get(), 0, 3}));
  ASSERT_TRUE(group->BindResource(1, buffer.Get()));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 4, stride * 2}));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 0, stride * 2 - 1}));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, data.data(), data.size()));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 32, 32, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 32, 32}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 16, 16, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
}

TEST_P(RhiImage, StructuredNestedArraysUseSameCppLayout) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 32, 32});
  ObjPtr<IBuffer> buffer = device->CreateBuffer({256});
  ASSERT_TRUE(queue);
  ASSERT_TRUE(target);
  ASSERT_TRUE(buffer);
  const std::string source = R"(
    struct Inner { float3 color; float weight; };
    struct Element { float scale; Inner samples[2]; float3 tail; };
    RHI_STRUCTURED_BUFFER(0,0,Element,values);
    RHI_STRUCTURED_BUFFER(0,1,float4,unusedValues);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],0,1);
    }
    float4 PSMain():SV_Target0 { return float4(values[1].samples[1].color * values[1].scale * values[1].samples[1].weight, values[1].tail.z); }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 48},
                                   {1, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);

  // Both backends use the same compact C++ element layout.
  struct Inner {
    float color[3];
    float weight;
  };

  struct Element {
    float scale;
    Inner samples[2];
    float tail[3];
  };

  static_assert(sizeof(Element) == 48);
  const uint32_t stride = sizeof(Element);
  std::array<Element, 2> data{};
  data[1].scale = 1;
  data[1].samples[1] = {{1, 0, 0}, 1};
  data[1].tail[2] = 1;
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, BufferView{buffer.Get(), 0, stride * 2}));
  EXPECT_FALSE(group->BindResource(1, BufferView{buffer.Get(), 0, 3}));
  ASSERT_TRUE(group->BindResource(1, buffer.Get()));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 4, stride * 2}));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 0, stride * 2 - 1}));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, data.data(), sizeof(data)));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 32, 32, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 32, 32}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 16, 16, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
}

TEST_P(RhiImage, StorageImageAndBufferBecomeReadableAfterRendering) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IImage> storage = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64 * 64 * 16});
  ASSERT_TRUE(target && storage && buffer);
  const std::string source = R"(
    #ifdef WRITE_PASS
    RHI_RW_TEXTURE2D(0,0,float4,outputImage);
    RHI_RW_STRUCTURED_BUFFER(0,1,float4,outputBuffer);
    #else
    RHI_TEXTURE2D(0,0,float4,inputImage);
    RHI_STRUCTURED_BUFFER(0,1,float4,inputBuffer);
    #endif
    float4 VSMain(uint id:SV_VertexID):SV_Position {float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],0,1);}
    #ifdef WRITE_PASS
    float4 WritePS(float4 pos:SV_Position):SV_Target0 {uint2 xy=uint2(pos.xy);outputImage[xy]=float4(1,0,0,1);outputBuffer[xy.y*64+xy.x]=float4(0,0,1,0);return 0;}
    #else
    float4 ReadPS(float4 pos:SV_Position):SV_Target0 {uint2 xy=uint2(pos.xy);return inputImage.Load(int3(xy,0))+inputBuffer[xy.y*64+xy.x];}
    #endif
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> write =
      device->CreateShaderFromSource("#define WRITE_PASS\n" + source, "WritePS", SHADER_STAGE_FRAGMENT);
  ObjPtr<IShader> read = device->CreateShaderFromSource(source, "ReadPS", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = write.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {1, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16}}},
                                 {{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {1, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16}}}};
  const auto write_layout = desc.pipeline_layout.groups[0], read_layout = desc.pipeline_layout.groups[1];
  desc.pipeline_layout.groups = {write_layout};
  // Each entry is compiled against its own authoritative layout.
  vs = device->CreateShaderFromSource("#define WRITE_PASS\n" + source, "VSMain", SHADER_STAGE_VERTEX);
  desc.vertex_shader = vs.Get();
  ObjPtr<IProgram> writer = device->CreateProgram(desc);
  vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = read.Get();
  desc.pipeline_layout.groups = {read_layout};
  ObjPtr<IProgram> reader = device->CreateProgram(desc);
  ASSERT_TRUE(writer && reader);
  ObjPtr<IBindingGroup> wg = device->CreateBindingGroup(write_layout);
  ObjPtr<IBindingGroup> rg = device->CreateBindingGroup(read_layout);
  ASSERT_TRUE(wg);
  ASSERT_TRUE(rg);
  for (auto group : {wg.Get(), rg.Get()}) {
    ASSERT_TRUE(group->BindResource(0, storage.Get()));
    ASSERT_TRUE(group->BindResource(1, BufferView{buffer.Get()}));
  }
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  for (auto program : {writer.Get(), reader.Get()}) {
    ASSERT_TRUE(commands->CmdBindProgram(program));
    ASSERT_TRUE(commands->CmdBindGroup(0, program == writer.Get() ? wg.Get() : rg.Get()));
    ASSERT_TRUE(commands->CmdBeginRendering(
        {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
  }
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 32, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 255, 255}));
}

TEST_P(RhiImage, RawBufferWritesBecomeReadableAfterRendering) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IImage> storage = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IBuffer> buffer = device->CreateBuffer({64 * 64 * 16});
  ASSERT_TRUE(target && storage && buffer);
  const std::string source = R"(
    #ifdef WRITE_PASS
    RHI_RW_TEXTURE2D(0,0,float4,outputImage);
    RHI_RW_BYTE_ADDRESS_BUFFER(0,1,outputBuffer);
    #else
    RHI_TEXTURE2D(0,0,float4,inputImage);
    RHI_BYTE_ADDRESS_BUFFER(0,1,inputBuffer);
    #endif
    float4 VSMain(uint id:SV_VertexID):SV_Position {float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],0,1);}
    #ifdef WRITE_PASS
    float4 WritePS(float4 pos:SV_Position):SV_Target0 {uint2 xy=uint2(pos.xy);outputImage[xy]=float4(1,0,0,1);outputBuffer.Store<float4>((xy.y*64+xy.x)*16,float4(0,0,1,0));return 0;}
    #else
    float4 ReadPS(float4 pos:SV_Position):SV_Target0 {uint2 xy=uint2(pos.xy);return inputImage.Load(int3(xy,0))+inputBuffer.Load<float4>((xy.y*64+xy.x)*16);}
    #endif
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> write =
      device->CreateShaderFromSource("#define WRITE_PASS\n" + source, "WritePS", SHADER_STAGE_FRAGMENT);
  ObjPtr<IShader> read = device->CreateShaderFromSource(source, "ReadPS", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = write.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {1, BINDING_RW_BYTE_ADDRESS_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT}}},
                                 {{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {1, BINDING_BYTE_ADDRESS_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  const auto write_layout = desc.pipeline_layout.groups[0], read_layout = desc.pipeline_layout.groups[1];
  desc.pipeline_layout.groups = {write_layout};
  // Each entry is compiled against its own authoritative layout.
  vs = device->CreateShaderFromSource("#define WRITE_PASS\n" + source, "VSMain", SHADER_STAGE_VERTEX);
  desc.vertex_shader = vs.Get();
  ObjPtr<IProgram> writer = device->CreateProgram(desc);
  vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = read.Get();
  desc.pipeline_layout.groups = {read_layout};
  ObjPtr<IProgram> reader = device->CreateProgram(desc);
  ASSERT_TRUE(writer && reader);
  ObjPtr<IBindingGroup> wg = device->CreateBindingGroup(write_layout);
  ObjPtr<IBindingGroup> rg = device->CreateBindingGroup(read_layout);
  ASSERT_TRUE(wg);
  ASSERT_TRUE(rg);
  for (auto group : {wg.Get(), rg.Get()}) {
    ASSERT_TRUE(group->BindResource(0, storage.Get()));
    ASSERT_TRUE(group->BindResource(1, BufferView{buffer.Get()}));
  }
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  for (auto program : {writer.Get(), reader.Get()}) {
    ASSERT_TRUE(commands->CmdBindProgram(program));
    ASSERT_TRUE(commands->CmdBindGroup(0, program == writer.Get() ? wg.Get() : rg.Get()));
    ASSERT_TRUE(commands->CmdBeginRendering(
        {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
  }
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 32, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 255, 255}));
}

TEST_P(RhiImage, SamplerArraysPreserveFilteringAcrossCapturedVersions) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8});
  ObjPtr<IImage> texture = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 2, 1});
  ObjPtr<ISampler> nearest = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ObjPtr<ISampler> linear = device->CreateSampler({SAMPLER_FILTER_LINEAR});
  ASSERT_TRUE(queue && target && texture && nearest && linear);
  const std::string source = R"(
    RHI_TEXTURE2D(0,0,float4,image);
    RHI_SAMPLER_ARRAY(0,3,samplers);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],0,1);
    }
    float4 PSMain():SV_Target0 {
      return image.Sample(samplers[1],float2(.375,.5));
    }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {
      {{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}, {3, BINDING_SAMPLER, 2, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, texture.Get()));
  ASSERT_TRUE(group->BindResource(3, std::vector<ISampler *>{linear.Get(), nearest.Get()}));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  const std::array<uint8_t, 8> pixels{255, 0, 0, 255, 0, 0, 255, 255};
  ASSERT_TRUE(commands->CmdUploadImage(texture.Get(), pixels.data(), pixels.size()));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  // The first draw must still use nearest; the second captures the partial update.
  ASSERT_TRUE(group->BindResource(3, std::vector<ISampler *>{linear.Get()}, 1));
  nearest.Release();
  linear.Release();
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 8, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 4, 8}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdSetScissor({4, 0, 4, 8}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  group.Release();
  texture.Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 2, 4, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
  ReadPixel(device.Get(), target.Get(), GetParam(), 6, 4, pixel);
  EXPECT_NEAR(pixel[0], 191, 1);
  EXPECT_EQ(pixel[1], 0);
  EXPECT_NEAR(pixel[2], 64, 1);
  EXPECT_EQ(pixel[3], 255);
}

TEST_P(RhiImage, BindingArraysExposeCapturedBufferViewLengths) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8});
  const uint64_t alignment = BufferArrayTestAlignment(device.Get());
  const uint64_t structured_offset = 512 + alignment, raw_offset = 768 + alignment;
  ObjPtr<IBuffer> buffer = device->CreateBuffer({std::max<uint64_t>(1024, raw_offset + 8)});
  ASSERT_TRUE(buffer && target && queue);
  const std::string source = R"(
    struct Color {float4 value;};
    RHI_UNIFORM_ARRAY(0,7,Color,colors);
    RHI_STRUCTURED_BUFFER_ARRAY(0,2,float4,structured);
    RHI_BYTE_ADDRESS_BUFFER_ARRAY(0,9,raw);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],colors[0].value.x,1);
    }
    float4 PSMain():SV_Target0 {
      uint n0,s0,n1,s1,b0,b1;
      structured[0].GetDimensions(n0,s0); structured[1].GetDimensions(n1,s1);
      raw[0].GetDimensions(b0);raw[1].GetDimensions(b1);
      return n0==1 && n1==2 && s0==16 && s1==16 && b0==4 && b1==8 ? colors[1].value : float4(0,1,0,1);
    }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{7, BINDING_UNIFORM_BUFFER, 2},
                                   {2, BINDING_STRUCTURED_BUFFER, 2, SHADER_VISIBILITY_FRAGMENT, 16},
                                   {9, BINDING_BYTE_ADDRESS_BUFFER, 2, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(7, std::vector<BufferView>{{buffer.Get(), 0, 256}, {buffer.Get(), 256, 256}}));
  if (528 % alignment != 0)
    EXPECT_FALSE(group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 512, 16}, {buffer.Get(), 528, 32}}));
  if (784 % alignment != 0)
    EXPECT_FALSE(group->BindResource(9, std::vector<BufferView>{{buffer.Get(), 768, 4}, {buffer.Get(), 784, 8}}));
  ASSERT_TRUE(
      group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 512, 16}, {buffer.Get(), structured_offset, 32}}));
  ASSERT_TRUE(group->BindResource(9, std::vector<BufferView>{{buffer.Get(), 768, 4}, {buffer.Get(), raw_offset, 8}}));
  std::array<float, 256> data{};
  data[64] = data[67] = 1;
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, data.data(), sizeof(data)));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  // Both the size table and uniform array must remain those captured at BindGroup.
  ASSERT_TRUE(
      group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 512, 32}, {buffer.Get(), structured_offset, 16}}));
  ASSERT_TRUE(group->BindResource(9, std::vector<BufferView>{{buffer.Get(), 768, 8}, {buffer.Get(), raw_offset, 4}}));
  ASSERT_TRUE(group->BindResource(7, std::vector<BufferView>{{buffer.Get(), 256, 256}, {buffer.Get(), 0, 256}}));
  group.Release();
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 8, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 8, 8}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 4, 4, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{255, 0, 0, 255}));
}

TEST_P(RhiImage, StencilSurvivesDepthOnlyPassAndMasksColorPass) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  if (!SupportsD24S8(device.Get(), GetParam()))
    GTEST_SKIP() << "Vulkan does not support D24S8 with the required image usage.";
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 64, 64});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D24_UNORM_S8_UINT, 64, 64});
  ASSERT_TRUE(target && depth);
  const std::string source = R"(
    float4 VSMain(uint id:SV_VertexID):SV_Position {float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],.5,1);}
    void MaskPS() {}
    float4 PSMain():SV_Target0 {return float4(0,1,0,1);}
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> mask = device->CreateShaderFromSource(source, "MaskPS", SHADER_STAGE_FRAGMENT);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = mask.Get();
  desc.color_formats.clear();
  desc.depth_stencil.format = IMAGE_FORMAT_D24_UNORM_S8_UINT;
  desc.depth_stencil.stencil_test = true;
  desc.depth_stencil.stencil_reference = 5;
  desc.depth_stencil.front.pass_op = desc.depth_stencil.back.pass_op = STENCIL_REPLACE;
  ObjPtr<IProgram> writer = device->CreateProgram(desc);
  desc.color_formats = {IMAGE_FORMAT_R8G8B8A8_UNORM};
  desc.fragment_shader = ps.Get();
  desc.depth_stencil.front.pass_op = desc.depth_stencil.back.pass_op = STENCIL_KEEP;
  desc.depth_stencil.front.compare = desc.depth_stencil.back.compare = COMPARE_EQUAL;
  ObjPtr<IProgram> reader = device->CreateProgram(desc);
  ASSERT_TRUE(writer && reader);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  RenderingInfo rendering;
  rendering.depth_stencil.image = depth.Get();
  rendering.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  rendering.depth_stencil.stencil_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  ASSERT_TRUE(commands->CmdBindProgram(writer.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(rendering));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 64, 64, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 32, 64}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  rendering.color_attachments = {{target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}};
  rendering.depth_stencil.depth_load_op = rendering.depth_stencil.stencil_load_op = ATTACHMENT_LOAD_OP_LOAD;
  ASSERT_TRUE(commands->CmdBindProgram(reader.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(rendering));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 64, 64}));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  commands.Release();
  ASSERT_TRUE(done->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), target.Get(), GetParam(), 16, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 255, 0, 255}));
  ReadPixel(device.Get(), target.Get(), GetParam(), 48, 32, pixel);
  EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 0, 0, 255}));
}

const BackendAPI backends[] = {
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
TEST_P(RhiImage, IndependentColorAndAlphaBlendingMatchesPixelResults) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  std::array<ObjPtr<IImage>, 3> targets;
  for (auto &target : targets) {
    target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8});
    ASSERT_TRUE(target);
  }
  const std::string source = R"(
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],0,1);
    }
    struct Output { float4 a:SV_Target0; float4 b:SV_Target1; float4 c:SV_Target2; };
    Output PSMain() { Output o; o.a=o.b=o.c=float4(.25,.5,.75,.5); return o; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);

  struct Case {
    BlendState state;
    std::array<float, 4> expected;
  };

  // Literal results distinguish independent RGB/alpha factors, operation order,
  // MIN/MAX ignoring factors, and disabled blending on adjacent MRT attachments.
  std::vector<Case> cases{
      {BlendState{}, {.25f, .5f, .75f, .5f}},
      {BlendState(true), {.375f, .375f, .4375f, .625f}},
      {{BLEND_FACTOR_ONE, BLEND_FACTOR_ONE, BLEND_OP_ADD, BLEND_FACTOR_ONE, BLEND_FACTOR_ONE, BLEND_OP_ADD},
       {.75f, .75f, .875f, .75f}},
      {{BLEND_FACTOR_ONE, BLEND_FACTOR_ONE, BLEND_OP_SUBTRACT, BLEND_FACTOR_ONE, BLEND_FACTOR_ONE, BLEND_OP_SUBTRACT},
       {0, .25f, .625f, .25f}},
      {{BLEND_FACTOR_ONE, BLEND_FACTOR_ONE, BLEND_OP_REVERSE_SUBTRACT, BLEND_FACTOR_ONE, BLEND_FACTOR_ONE,
        BLEND_OP_REVERSE_SUBTRACT},
       {.25f, 0, 0, 0}},
      {{BLEND_FACTOR_ZERO, BLEND_FACTOR_ZERO, BLEND_OP_MIN, BLEND_FACTOR_ZERO, BLEND_FACTOR_ZERO, BLEND_OP_MIN},
       {.25f, .25f, .125f, .25f}},
      {{BLEND_FACTOR_ZERO, BLEND_FACTOR_ZERO, BLEND_OP_MAX, BLEND_FACTOR_ZERO, BLEND_FACTOR_ZERO, BLEND_OP_MAX},
       {.5f, .5f, .75f, .5f}},
  };
  const std::array<float, 4> factor_results[] = {
      {0, 0, 0, 0},
      {.25f, .5f, .75f, .5f},
      {.0625f, .25f, .5625f, .25f},
      {.1875f, .25f, .1875f, .25f},
      {.125f, .125f, .09375f, .125f},
      {.125f, .375f, .65625f, .375f},
      {.125f, .25f, .375f, .25f},
      {.125f, .25f, .375f, .25f},
      {.0625f, .125f, .1875f, .125f},
      {.1875f, .375f, .5625f, .375f},
  };
  for (int f = BLEND_FACTOR_ZERO; f <= BLEND_FACTOR_ONE_MINUS_DST_ALPHA; ++f) {
    const auto factor = static_cast<BlendFactor>(f);
    cases.push_back(
        {{factor, BLEND_FACTOR_ZERO, BLEND_OP_ADD, factor, BLEND_FACTOR_ZERO, BLEND_OP_ADD}, factor_results[f]});
  }
  for (size_t first = 0; first < cases.size(); first += targets.size()) {
    ProgramDesc desc;
    desc.vertex_shader = vs.Get();
    desc.fragment_shader = ps.Get();
    desc.color_formats.assign(targets.size(), IMAGE_FORMAT_R8G8B8A8_UNORM);
    for (size_t j = 0; j < targets.size(); ++j)
      desc.blend_states.push_back(cases[(std::min)(first + j, cases.size() - 1)].state);
    ObjPtr<IProgram> program = device->CreateProgram(desc);
    ASSERT_TRUE(program);
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
    RenderingInfo rendering;
    for (auto &target : targets)
      rendering.color_attachments.push_back(
          {target.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {.5f, .25f, .125f, .25f}});
    ASSERT_TRUE(commands->CmdBeginRendering(rendering));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 8, 0, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 8, 8}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done);
    ASSERT_TRUE(done->WaitHost());
    for (size_t j = 0; j < targets.size(); ++j) {
      const auto index = (std::min)(first + j, cases.size() - 1);
      SCOPED_TRACE(index);
      std::array<uint8_t, 4> pixel{};
      ReadPixel(device.Get(), targets[j].Get(), GetParam(), 4, 4, pixel);
      for (size_t c = 0; c < pixel.size(); ++c)
        EXPECT_NEAR(pixel[c], cases[index].expected[c] * 255, 2);
    }
  }
}

TEST_P(RhiImage, ComputeGraphicsSwitchingPreservesImagesAndDescriptorTables) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<IImage> a = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4});
  ASSERT_TRUE(a);
  ObjPtr<IImage> b = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4});
  ASSERT_TRUE(b);
  ObjPtr<IShader> cs = device->CreateShaderFromSource(R"(
    RHI_RW_TEXTURE2D(0, 0, float4, target);
    [numthreads(4, 4, 1)] void CSMain(uint3 id:SV_DispatchThreadID) {
      target[id.xy] += float4(1.0 / 255.0, 0, 0, 0);
    }
  )",
                                                      "CSMain", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(cs);
  ComputeProgramDesc cd;
  cd.compute_shader = cs.Get();
  cd.pipeline_layout.groups = {{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}}};
  ObjPtr<IComputeProgram> compute = device->CreateComputeProgram(cd);
  ASSERT_TRUE(compute);
  const std::string render_source = R"(
    RHI_TEXTURE2D(0, 0, float4, source_image);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3] = {float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],0,1);
    }
    float4 PSMain(float4 p:SV_Position):SV_Target0 { return source_image.Load(int3(uint2(p.xy),0)); }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(render_source, "VSMain", SHADER_STAGE_VERTEX);
  ASSERT_TRUE(vs);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(render_source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(ps);
  ProgramDesc gd;
  gd.vertex_shader = vs.Get();
  gd.fragment_shader = ps.Get();
  gd.pipeline_layout.groups = {{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> graphics = device->CreateProgram(gd);
  ASSERT_TRUE(graphics);
  ObjPtr<IBindingGroup> ca = device->CreateBindingGroup(cd.pipeline_layout.groups[0]);
  ASSERT_TRUE(ca);
  ObjPtr<IBindingGroup> cb = device->CreateBindingGroup(cd.pipeline_layout.groups[0]);
  ASSERT_TRUE(cb);
  ObjPtr<IBindingGroup> ga = device->CreateBindingGroup(gd.pipeline_layout.groups[0]);
  ASSERT_TRUE(ga);
  ASSERT_TRUE(ca->BindResource(0, a.Get()));
  ASSERT_TRUE(cb->BindResource(0, b.Get()));
  ASSERT_TRUE(ga->BindResource(0, a.Get()));
  ObjPtr<ICommandContext> ctx = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(ctx);
  ASSERT_TRUE(ctx->CmdClearImage(a.Get(), {0.0f, 0.0f, 0.0f, 1.0f}));
  for (int round = 0; round < 40; ++round) {
    ASSERT_TRUE(ctx->CmdBindComputeProgram(compute.Get()));
    ASSERT_TRUE(ctx->CmdBindGroup(0, ca.Get()));
    ASSERT_TRUE(ctx->CmdDispatch(1));
    ASSERT_TRUE(ctx->CmdBindProgram(graphics.Get()));
    ASSERT_TRUE(ctx->CmdBindGroup(0, ga.Get()));
    ASSERT_TRUE(ctx->CmdBeginRendering({{{b.Get(), ATTACHMENT_LOAD_OP_DISCARD, ATTACHMENT_STORE_OP_STORE}}}));
    ASSERT_TRUE(ctx->CmdSetViewport({0, 0, 4, 4, 0, 1}));
    ASSERT_TRUE(ctx->CmdSetScissor({0, 0, 4, 4}));
    ASSERT_TRUE(ctx->CmdDraw(3));
    ASSERT_TRUE(ctx->CmdEndRendering());
    ASSERT_TRUE(ctx->CmdBindComputeProgram(compute.Get()));
    ASSERT_TRUE(ctx->CmdBindGroup(0, cb.Get()));
    ASSERT_TRUE(ctx->CmdDispatch(1));
  }
  compute.Release();
  graphics.Release();
  ca.Release();
  cb.Release();
  ga.Release();
  ObjPtr<ISubmissionToken> token = ctx->Submit();
  ASSERT_TRUE(token);
  ASSERT_TRUE(token->WaitHost());
  std::array<uint8_t, 4> pixel{};
  ReadPixel(device.Get(), a.Get(), GetParam(), 1, 1, pixel);
  EXPECT_EQ(pixel[0], 40);
  ReadPixel(device.Get(), b.Get(), GetParam(), 1, 1, pixel);
  EXPECT_EQ(pixel[0], 41);
}

INSTANTIATE_TEST_SUITE_P(Backends, RhiImage, testing::ValuesIn(backends));
}  // namespace
}  // namespace grassland::rhi

#endif
