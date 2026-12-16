#pragma once
#include <array>
#include <map>
#include <mutex>

#include "grassland/rhi/backend/vulkan/vulkan_util.h"
#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi::backend::vulkan {
class VulkanRenderTargetPool final {
 public:
  using Views = std::array<VkImageView, 9>;

  explicit VulkanRenderTargetPool(VkDevice device);
  ~VulkanRenderTargetPool();
  VkRenderPass RenderPass(const std::vector<ImageFormat> &colors,
                          ImageFormat depth,
                          const RenderingInfo *operations = nullptr);
  VkFramebuffer Framebuffer(VkRenderPass pass, VkExtent2D extent, const Views &views, const RenderingInfo &info);
  void Retire(VkImage image);

 private:
  struct Entry {
    std::array<VkImage, 9> images{};
    VkFramebuffer framebuffer{};
  };

  VkDevice device_;
  std::mutex mutex_;
  std::map<std::vector<int>, VkRenderPass> passes_;
  // Contexts retain the images. Retire destroys dependent framebuffers before their views.
  std::map<Views, Entry> framebuffers_;
};

}  // namespace grassland::rhi::backend::vulkan
