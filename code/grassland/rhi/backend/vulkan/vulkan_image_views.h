#pragma once
#include <vector>

#include "grassland/rhi/backend/vulkan/vulkan_util.h"

namespace grassland::rhi::backend::vulkan {
class VulkanRenderTargetPool;

// Bounded, image-owned compatibility views. Arbitrary subranges use VulkanImageViewImpl.
class VulkanImageViews final {
 public:
  VulkanImageViews() = default;
  VulkanImageViews(VulkanImageViews &&other) noexcept;
  VulkanImageViews &operator=(VulkanImageViews &&other) noexcept;
  bool Initialize(VkDevice device,
                  VkImage image,
                  ImageFormat format,
                  bool sampled,
                  uint32_t mip_levels = 1,
                  VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D,
                  uint32_t layers = 1);
  ~VulkanImageViews();
  VulkanImageViews(const VulkanImageViews &) = delete;
  VulkanImageViews &operator=(const VulkanImageViews &) = delete;
  void Reset(VulkanRenderTargetPool *targets = nullptr);
  VkImageView Attachment() const;
  // Full image or one mip across all layers. Callers serialize access to the same image.
  VkImageView Binding(uint32_t base_mip = 0, uint32_t mip_count = 0);

 private:
  VkDevice device_{};
  VkImage image_{};
  ImageFormat format_{};
  uint32_t mip_levels_{};
  VkImageViewType type_{};
  uint32_t layers_{};
  std::vector<VkImageView> mip_views_;
  VkImageView full_view_{};
  VkImageView attachment_{};
  bool sampled_{};
};
}  // namespace grassland::rhi::backend::vulkan
