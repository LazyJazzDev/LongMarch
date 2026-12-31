#include "grassland/rhi/backend/vulkan/vulkan_image.h"

#include <utility>

#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"
#include "grassland/rhi/backend/vulkan/vulkan_render_target_pool.h"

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

void VulkanImageViews::Reset(VulkanRenderTargetPool *targets) {
  auto destroy_attachment = [&](VkImageView view) {
    if (!view)
      return;
    if (targets)
      targets->Retire(view);
    vkDestroyImageView(device_, view, nullptr);
  };
  for (const auto &[range, view] : binding_views_)
    vkDestroyImageView(device_, view, nullptr);
  binding_views_.clear();
  for (auto view : mip_views_)
    destroy_attachment(view);
  mip_views_.clear();
  if (full_view_)
    vkDestroyImageView(device_, full_view_, nullptr);
  full_view_ = VK_NULL_HANDLE;
  destroy_attachment(attachment_);
  attachment_ = VK_NULL_HANDLE;
  sampled_ = false;
}

VkImageView VulkanImageViews::Attachment(uint32_t mip_level) const {
  if (!mip_level)
    return attachment_;
  if (!attachment_ || mip_level >= mip_levels_)
    return VK_NULL_HANDLE;
  std::lock_guard<std::mutex> lock(mip_mutex_);
  auto &view = mip_views_[mip_level - 1];
  if (!view)
    view = CreateView(mip_level, 1, ImageAspect(format_));
  return view;
}

VkImageView VulkanImageViews::Binding(uint32_t base_mip, uint32_t mip_count) {
  if (!attachment_ || !sampled_ || base_mip >= mip_levels_ || mip_count > mip_levels_ - base_mip)
    return VK_NULL_HANDLE;
  if (!mip_count)
    mip_count = mip_levels_ - base_mip;
  // Stencil attachments include both aspects, while shaders only sample depth.
  if (mip_count == 1 && !HasStencil(format_))
    return Attachment(base_mip);
  const auto aspect = IsDepthFormat(format_) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  // These slots own only separately created views, never attachment_ or each other.
  if (!base_mip && mip_count == mip_levels_) {
    if (!full_view_)
      full_view_ = CreateView(base_mip, mip_count, aspect);
    return full_view_;
  }
  const auto key = std::make_pair(base_mip, mip_count);
  if (auto found = binding_views_.find(key); found != binding_views_.end())
    return found->second;
  auto view = CreateView(base_mip, mip_count, aspect);
  if (view)
    binding_views_.emplace(key, view);
  return view;
}

VkImageView VulkanImageViews::CreateView(uint32_t base_mip, uint32_t mip_count, VkImageAspectFlags aspect) const {
  VkImageViewCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  create.image = image_;
  create.viewType = VK_IMAGE_VIEW_TYPE_2D;
  create.format = NativeImageFormat(format_);
  create.subresourceRange = {aspect, base_mip, mip_count, 0, 1};
  VkImageView view{};
  if (!Check(vkCreateImageView(device_, &create, nullptr, &view), "Create Vulkan image view"))
    return VK_NULL_HANDLE;
  return view;
}

bool VulkanImageViews::Initialize(VkDevice device,
                                  VkImage image,
                                  ImageFormat format,
                                  bool sampled,
                                  uint32_t mip_levels) {
  Reset();
  device_ = device;
  image_ = image;
  format_ = format;
  mip_levels_ = mip_levels;
  attachment_ = CreateView(0, 1, ImageAspect(format));
  if (!attachment_)
    return false;
  sampled_ = sampled;
  if (mip_levels > 1)
    mip_views_.resize(mip_levels - 1);
  return true;
}

}  // namespace grassland::rhi::backend::vulkan
