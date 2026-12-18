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
  VkFramebuffer Framebuffer(VkRenderPass pass, VkExtent2D extent, const Views &views, const RenderingInfo &info);
  void Retire(VkImage image);

 private:
  // Each distinct attachment and its reverse link store each other's index.
  struct Attachment {
    VkImage image;
    size_t slot;
  };

  struct Entry {
    std::array<Attachment, 9> attachments{};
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
  // Contexts retain the images. Retire destroys dependent framebuffers before their views.
  Framebuffers framebuffers_;
  std::unordered_map<VkImage, std::vector<Link>> by_image_;
};

}  // namespace grassland::rhi::backend::vulkan
