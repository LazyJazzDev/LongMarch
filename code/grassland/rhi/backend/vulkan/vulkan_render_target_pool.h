#pragma once
#include <array>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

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
  VkFramebuffer Framebuffer(VkRenderPass pass, VkExtent2D extent, const Views &views, uint32_t count);
  void Retire(VkImageView view);

 private:
  // The key stores views in attachment order. Each slot indexes that view's reverse links.
  struct Entry {
    std::array<size_t, 9> slots{};
    VkFramebuffer framebuffer{};
  };

  using Framebuffers = std::map<Views, Entry>;

  struct Link {
    Framebuffers::iterator framebuffer;
    size_t attachment;
  };

  VkDevice device_;
  std::mutex mutex_;
  std::map<std::vector<int>, VkRenderPass> passes_;
  // Contexts retain the attachment views. Retire destroys dependent framebuffers before their views.
  Framebuffers framebuffers_;
  std::unordered_map<VkImageView, std::vector<Link>> by_view_;
};

}  // namespace grassland::rhi::backend::vulkan
