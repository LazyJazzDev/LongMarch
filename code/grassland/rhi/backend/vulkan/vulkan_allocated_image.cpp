#include "grassland/rhi/backend/vulkan/vulkan_allocated_image.h"

#include <vk_mem_alloc.h>

#include <cstdlib>
#include <utility>

#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"
#include "grassland/rhi/backend/vulkan/vulkan_queue.h"

namespace grassland::rhi::backend::vulkan {
VulkanAllocatedImageImpl::VulkanAllocatedImageImpl(IVulkanDevice *device, ImageDesc desc) : device_(device) {
  InitializeVulkanImage(desc, device, VK_IMAGE_LAYOUT_GENERAL);
}

VulkanAllocatedImageImpl::~VulkanAllocatedImageImpl() {
  if (image_) {
    device_->RenderTargets().Retire(image_);
    views_.Reset();
    vmaDestroyImage(device_->Allocator(), image_, allocation_);
  }
}

VkImageView VulkanAllocatedImageImpl::AttachmentView(uint32_t mip, uint32_t slice) {
  if (desc_.type == IMAGE_TYPE_2D && !mip)
    return views_.Attachment();
  if (!(usage_ & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
    return VK_NULL_HANDLE;
  return views_.Binding(mip, 1, slice, 1, desc_.type != IMAGE_TYPE_2D);
}

VkImageView VulkanAllocatedImageImpl::BindingView(uint32_t base_mip,
                                                  uint32_t mip_count,
                                                  uint32_t base_layer,
                                                  uint32_t layer_count,
                                                  bool array) {
  return views_.Binding(base_mip, mip_count, base_layer, layer_count, array);
}

bool VulkanAllocatedImageImpl::IsValid() const {
  return true;
}

bool VulkanAllocatedImageImpl::SupportsStorage() const {
  return (usage_ & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
}

VkImage VulkanAllocatedImageImpl::NativeImage() const {
  return image_;
}

IImage *VulkanAllocatedImageImpl::Create(IVulkanDevice *device, const ImageDesc &requested) {
  ImageDesc desc;
  if (!NormalizeImageDesc(requested, desc))
    return nullptr;
  const auto &mip = device->GetPhysicalDevice().mip_feature;
  if (desc.width > mip.max_image_dimension_2d || desc.height > mip.max_image_dimension_2d ||
      desc.mip_levels > device->GetPhysicalDevice().format_features[desc.format].max_mip_levels)
    return nullptr;
  const auto format = NativeImageFormat(desc.format);
  if (format == VK_FORMAT_UNDEFINED)
    return nullptr;
  // Color images must support the usage RHI exposes; do not let drivers silently
  // substitute unsupported three-channel formats.
  VkFormatProperties properties{};
  if (IsColorFormat(desc.format)) {
    vkGetPhysicalDeviceFormatProperties(device->NativePhysicalDevice(), format, &properties);
    const VkFormatFeatureFlags required = (desc.type == IMAGE_TYPE_2D ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT : 0) |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                          VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((properties.optimalTilingFeatures & required) != required)
      return nullptr;
  }
  auto image = std::unique_ptr<VulkanAllocatedImageImpl>(new VulkanAllocatedImageImpl(device, desc));
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  const bool volume = desc.type == IMAGE_TYPE_3D;
  info.imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
  if (desc.type == IMAGE_TYPE_CUBE)
    info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  info.format = format;
  info.extent = {desc.width, desc.height, volume ? desc.depth_or_layers : 1};
  info.mipLevels = desc.mip_levels;
  info.arrayLayers = volume ? 1 : desc.depth_or_layers;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  constexpr VkImageUsageFlags sampled =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  info.usage = sampled;
  if (IsDepthFormat(desc.format))
    info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  else if (!volume && (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
    info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
    info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
  if (desc.type != IMAGE_TYPE_2D) {
    auto supported = [&]() {
      VkImageFormatProperties limits{};
      return vkGetPhysicalDeviceImageFormatProperties(device->NativePhysicalDevice(), info.format, info.imageType,
                                                      info.tiling, info.usage, info.flags, &limits) == VK_SUCCESS &&
             info.extent.width <= limits.maxExtent.width && info.extent.height <= limits.maxExtent.height &&
             info.extent.depth <= limits.maxExtent.depth && info.arrayLayers <= limits.maxArrayLayers &&
             info.mipLevels <= limits.maxMipLevels;
    };
    if (!supported()) {
      // Optional usages can reduce the maximum array size or volume extent.
      if (info.usage == sampled)
        return nullptr;
      info.usage = sampled;
      if (!supported())
        return nullptr;
    }
  }
  image->usage_ = info.usage;
  device->ConfigureSharing(info);
  VmaAllocationCreateInfo memory{};
  memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (!Check(vmaCreateImage(device->Allocator(), &info, &memory, &image->image_, &image->allocation_, nullptr),
             "Allocate image"))
    return nullptr;
  const auto view_type = volume                             ? VK_IMAGE_VIEW_TYPE_3D
                         : desc.type == IMAGE_TYPE_CUBE     ? VK_IMAGE_VIEW_TYPE_CUBE
                         : desc.type == IMAGE_TYPE_2D_ARRAY ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                            : VK_IMAGE_VIEW_TYPE_2D;
  if (!image->views_.Initialize(device->NativeDevice(), image->image_, desc.format, true, desc.mip_levels, view_type,
                                info.arrayLayers))
    return nullptr;
  // Establish the fixed default layout once, before exposing the resource.
  // Temporary initialization commands are outside the rendering loop.
  const auto native = device->NativeDevice();
  auto queue = device->GetNativeQueue(QUEUE_TYPE_MAIN);
  std::lock_guard<std::mutex> lock(queue->QueueMutex());
  VkCommandPool pool{};
  const auto status = [&]() -> VkResult {
    VkCommandPoolCreateInfo create{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    create.queueFamilyIndex = device->QueueFamily();
    auto status = vkCreateCommandPool(native, &create, nullptr, &pool);
    if (status != VK_SUCCESS)
      return status;
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer commands{};
    status = vkAllocateCommandBuffers(native, &allocate, &commands);
    if (status != VK_SUCCESS)
      return status;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    status = vkBeginCommandBuffer(commands, &begin);
    if (status != VK_SUCCESS)
      return status;
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image->image_;
    barrier.subresourceRange = {ImageAspect(desc.format), 0, desc.mip_levels, 0, info.arrayLayers};
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &barrier);
    status = vkEndCommandBuffer(commands);
    if (status != VK_SUCCESS)
      return status;
    const auto semaphore = queue->GetTimeline()->NativeSemaphore();
    const auto value = queue->NextSerial();
    VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timeline.signalSemaphoreValueCount = 1;
    timeline.pSignalSemaphoreValues = &value;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &timeline;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &semaphore;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands;
    status = vkQueueSubmit(queue->NativeQueue(), 1, &submit, VK_NULL_HANDLE);
    if (status != VK_SUCCESS)
      return status;
    if (!Check(queue->Wait(value), "Wait for image initialization"))
      std::abort();
    return VK_SUCCESS;
  }();
  if (pool)
    vkDestroyCommandPool(native, pool, nullptr);
  if (!Check(status, "Initialize image layout"))
    return nullptr;
  return image.release();
}

IImage *CreateVulkanAllocatedImage(IVulkanDevice *device, const ImageDesc &desc) {
  return VulkanAllocatedImageImpl::Create(device, desc);
}

void VulkanAllocatedImageImpl::InitializeImage(ImageDesc desc, IVulkanQueue *queue) {
  desc_ = desc;
  queue_ = queue;
}

bool VulkanAllocatedImageImpl::SupportsQueue(const IVulkanQueue *queue) const {
  return !queue_ || queue_ == queue;
}

const ImageDesc &VulkanAllocatedImageImpl::GetDesc() const {
  return desc_;
}

void VulkanAllocatedImageImpl::InitializeVulkanImage(ImageDesc desc,
                                                     const void *device,
                                                     VkImageLayout default_layout,
                                                     IVulkanQueue *queue) {
  InitializeImage(desc, queue);
  default_layout_ = default_layout;
}

VkImageAspectFlags VulkanAllocatedImageImpl::Aspect() const {
  return ImageAspect(desc_.format);
}

VkImageLayout VulkanAllocatedImageImpl::DefaultLayout() const {
  return default_layout_;
}

const void *VulkanAllocatedImageImpl::DeviceIdentity() const {
  return device_;
}
}  // namespace grassland::rhi::backend::vulkan
