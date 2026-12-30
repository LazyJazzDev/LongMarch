#include "grassland/rhi/backend/vulkan/vulkan_allocated_image.h"

#include <vk_mem_alloc.h>

#include <memory>

#include "grassland/rhi/backend/vulkan/vulkan_device.h"

namespace grassland::rhi::backend::vulkan {
VulkanAllocatedImageImpl::VulkanAllocatedImageImpl(IVulkanDevice *device, ImageDesc desc)
    : device_(device),
      desc_(desc) {
}

VulkanAllocatedImageImpl::~VulkanAllocatedImageImpl() {
  if (image_) {
    views_.Reset(device_->RenderTargets());
    vmaDestroyImage(device_->Allocator(), image_, allocation_);
  }
}

bool VulkanAllocatedImageImpl::SupportsView(const ImageViewDesc &desc) const {
  if ((desc.type == IMAGE_VIEW_TYPE_CUBE || desc.type == IMAGE_VIEW_TYPE_CUBE_ARRAY) && !cube_compatible_)
    return false;
  switch (desc.usage) {
    case IMAGE_VIEW_USAGE_SAMPLED:
      return (usage_ & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
    case IMAGE_VIEW_USAGE_STORAGE:
      return SupportsStorage();
    case IMAGE_VIEW_USAGE_COLOR_ATTACHMENT:
      return (usage_ & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    case IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT:
      return (usage_ & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    default:
      return false;
  }
}

VkImageView VulkanAllocatedImageImpl::AttachmentView(uint32_t mip) {
  if (!IsSingleLayer2D(desc_))
    return VK_NULL_HANDLE;
  if (!mip)
    return views_.Attachment();
  return (usage_ & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ? views_.Binding(mip, 1) : VK_NULL_HANDLE;
}

VkImageView VulkanAllocatedImageImpl::BindingView(uint32_t base_mip, uint32_t mip_count) {
  return views_.Binding(base_mip, mip_count);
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
  const bool single = IsSingleLayer2D(desc);
  VkFormatProperties properties{};
  if (IsColorFormat(desc.format)) {
    vkGetPhysicalDeviceFormatProperties(device->NativePhysicalDevice(), format, &properties);
    const VkFormatFeatureFlags required = (single ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT : 0) |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                          VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((properties.optimalTilingFeatures & required) != required)
      return nullptr;
  }
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  const bool volume = desc.type == IMAGE_TYPE_3D;
  info.imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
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
  if (!single) {
    auto supported = [&](VkImageCreateFlags flags) {
      VkImageFormatProperties limits{};
      return vkGetPhysicalDeviceImageFormatProperties(device->NativePhysicalDevice(), info.format, info.imageType,
                                                      info.tiling, info.usage, flags, &limits) == VK_SUCCESS &&
             info.extent.width <= limits.maxExtent.width && info.extent.height <= limits.maxExtent.height &&
             info.extent.depth <= limits.maxExtent.depth && info.arrayLayers <= limits.maxArrayLayers &&
             info.mipLevels <= limits.maxMipLevels;
    };
    // Preserve ordinary array usages if the format has stricter limits for cube-compatible images.
    auto select_flags = [&]() {
      if (info.arrayLayers >= 6 && desc.width == desc.height && supported(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) {
        info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        return true;
      }
      return supported(0);
    };
    if (!select_flags()) {
      // Optional usages can reduce the maximum array size or volume extent.
      if (info.usage == sampled)
        return nullptr;
      info.usage = sampled;
      if (!select_flags())
        return nullptr;
    }
  }
  auto image = std::unique_ptr<VulkanAllocatedImageImpl>(new VulkanAllocatedImageImpl(device, desc));
  image->usage_ = info.usage;
  image->cube_compatible_ = (info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
  device->ConfigureSharing(info);
  VmaAllocationCreateInfo memory{};
  memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (!Check(vmaCreateImage(device->Allocator(), &info, &memory, &image->image_, &image->allocation_, nullptr),
             "Allocate image"))
    return nullptr;
  const auto view_type = volume ? VK_IMAGE_VIEW_TYPE_3D : single ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  if (!image->views_.Initialize(device->NativeDevice(), image->image_, desc.format, true, desc.mip_levels, view_type,
                                info.arrayLayers))
    return nullptr;
  return image.release();
}

IImage *CreateVulkanAllocatedImage(IVulkanDevice *device, const ImageDesc &desc) {
  return VulkanAllocatedImageImpl::Create(device, desc);
}

bool VulkanAllocatedImageImpl::SupportsQueue(const IVulkanQueue *) const {
  return true;
}

const ImageDesc &VulkanAllocatedImageImpl::GetDesc() const {
  return desc_;
}

VkImageAspectFlags VulkanAllocatedImageImpl::Aspect() const {
  return ImageAspect(desc_.format);
}

VkImageLayout VulkanAllocatedImageImpl::DefaultLayout() const {
  return VK_IMAGE_LAYOUT_GENERAL;
}

bool VulkanAllocatedImageImpl::PendingInitialization() const {
  return pending_initialization_;
}

void VulkanAllocatedImageImpl::MarkInitialized() {
  pending_initialization_ = false;
}

const void *VulkanAllocatedImageImpl::DeviceIdentity() const {
  return device_;
}
}  // namespace grassland::rhi::backend::vulkan
