#pragma once
#include <map>
#include <tuple>
#include <vector>

#include "grassland/rhi/backend/vulkan/vulkan_util.h"

namespace grassland::rhi::backend::vulkan {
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
  void Reset();
  VkImageView Attachment() const;
  // Bindings and selected color attachments share this externally synchronized cache.
  VkImageView Binding(uint32_t base_mip = 0,
                      uint32_t mip_count = 0,
                      uint32_t base_layer = 0,
                      uint32_t layer_count = 0,
                      VkImageViewType type = VK_IMAGE_VIEW_TYPE_MAX_ENUM);

 private:
  VkImageView CreateBindingView(VkImageViewType type,
                                uint32_t base_mip,
                                uint32_t mip_count,
                                uint32_t base_layer,
                                uint32_t layer_count);
  VkDevice device_{};
  VkImage image_{};
  ImageFormat format_{};
  uint32_t mip_levels_{};
  VkImageViewType type_{};
  uint32_t layers_{};
  // Shared by binding groups; entries live until the owning image is destroyed.
  std::map<std::tuple<VkImageViewType, uint32_t, uint32_t, uint32_t, uint32_t>, VkImageView> binding_views_;
  std::vector<VkImageView> mip_views_;
  VkImageView full_view_{};
  VkImageView attachment_{};
  bool sampled_{};
};
}  // namespace grassland::rhi::backend::vulkan
