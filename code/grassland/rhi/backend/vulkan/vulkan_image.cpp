#include "grassland/rhi/backend/vulkan/vulkan_image.h"

#include <utility>

#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"

namespace grassland::rhi::backend::vulkan {

VulkanImageViews::VulkanImageViews(VulkanImageViews &&other) noexcept {
  *this = std::move(other);
}

VulkanImageViews &VulkanImageViews::operator=(VulkanImageViews &&other) noexcept {
  // Like destruction, relocation requires exclusive ownership of the image.
  if (this != &other) {
    Reset();
    device_ = other.device_;
    image_ = other.image_;
    format_ = other.format_;
    mip_levels_ = other.mip_levels_;
    type_ = other.type_;
    layers_ = other.layers_;
    attachment_ = std::exchange(other.attachment_, VK_NULL_HANDLE);
    sampled_ = std::exchange(other.sampled_, false);
    binding_views_.swap(other.binding_views_);
    mip_views_.swap(other.mip_views_);
    full_view_ = std::exchange(other.full_view_, VK_NULL_HANDLE);
  }
  return *this;
}

VulkanImageViews::~VulkanImageViews() {
  Reset();
}

void VulkanImageViews::Reset() {
  for (const auto &[range, view] : binding_views_)
    vkDestroyImageView(device_, view, nullptr);
  binding_views_.clear();
  for (auto view : mip_views_)
    if (view)
      vkDestroyImageView(device_, view, nullptr);
  mip_views_.clear();
  if (full_view_)
    vkDestroyImageView(device_, full_view_, nullptr);
  full_view_ = VK_NULL_HANDLE;
  if (attachment_)
    vkDestroyImageView(device_, attachment_, nullptr);
  attachment_ = VK_NULL_HANDLE;
  sampled_ = false;
}

VkImageView VulkanImageViews::Attachment() const {
  return attachment_;
}

VkImageView VulkanImageViews::Binding(uint32_t base_mip,
                                      uint32_t mip_count,
                                      uint32_t base_layer,
                                      uint32_t layer_count,
                                      VkImageViewType type) {
  if (!attachment_ || !sampled_)
    return VK_NULL_HANDLE;
#if !defined(NDEBUG)
  if (base_mip >= mip_levels_ || base_layer >= layers_)
    return VK_NULL_HANDLE;
#endif
  if (!mip_count)
    mip_count = mip_levels_ - base_mip;
  if (!layer_count)
    layer_count = layers_ - base_layer;
#if !defined(NDEBUG)
  if (mip_count > mip_levels_ - base_mip || layer_count > layers_ - base_layer)
    return VK_NULL_HANDLE;
#endif
  if (type == VK_IMAGE_VIEW_TYPE_MAX_ENUM)
    type = type_;
  if (type == type_ && layer_count == layers_) {
    if (!base_mip && mip_count == 1 && !(ImageAspect(format_) & VK_IMAGE_ASPECT_STENCIL_BIT))
      return attachment_;
    // These slots own only separately created views, never attachment_ or each other.
    if (mip_count == mip_levels_ || mip_count == 1) {
      auto &view = mip_count == mip_levels_ ? full_view_ : mip_views_[base_mip];
      if (!view)
        view = CreateBindingView(type, base_mip, mip_count, 0, layers_);
      return view;
    }
  }
  // A 2D array, a cube and a cube array can all refer to the same six layers.
  const auto key = std::make_tuple(type, base_mip, mip_count, base_layer, layer_count);
  if (auto found = binding_views_.find(key); found != binding_views_.end())
    return found->second;
  auto view = CreateBindingView(type, base_mip, mip_count, base_layer, layer_count);
  if (view)
    binding_views_.emplace(key, view);
  return view;
}

VkImageView VulkanImageViews::CreateBindingView(VkImageViewType type,
                                                uint32_t base_mip,
                                                uint32_t mip_count,
                                                uint32_t base_layer,
                                                uint32_t layer_count) {
  VkImageViewCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  create.image = image_;
  create.viewType = type;
  create.format = NativeImageFormat(format_);
  create.subresourceRange = {
      VkImageAspectFlags(IsDepthFormat(format_) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), base_mip,
      mip_count, base_layer, layer_count};
  VkImageView view{};
  if (!Check(vkCreateImageView(device_, &create, nullptr, &view), "Create cached mip binding view"))
    return VK_NULL_HANDLE;
  return view;
}

bool VulkanImageViews::Initialize(VkDevice device,
                                  VkImage image,
                                  ImageFormat format,
                                  bool sampled,
                                  uint32_t mip_levels,
                                  VkImageViewType type,
                                  uint32_t layers) {
  Reset();
  device_ = device;
  image_ = image;
  format_ = format;
  mip_levels_ = mip_levels;
  type_ = type;
  layers_ = layers;
  VkImageViewCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  create.image = image;
  create.viewType = type_;
  create.format = NativeImageFormat(format);
  create.subresourceRange = {ImageAspect(format), 0, 1, 0, layers_};
  if (!Check(vkCreateImageView(device, &create, nullptr, &attachment_), "Create attachment view"))
    return false;
  sampled_ = sampled;
  if (sampled && mip_levels > 1)
    mip_views_.resize(mip_levels);
  return true;
}

}  // namespace grassland::rhi::backend::vulkan
