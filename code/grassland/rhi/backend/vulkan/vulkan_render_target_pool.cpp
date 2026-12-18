#include "grassland/rhi/backend/vulkan/vulkan_render_target_pool.h"

#include "grassland/rhi/backend/vulkan/vulkan_image.h"

namespace grassland::rhi::backend::vulkan {
VulkanRenderTargetPool::VulkanRenderTargetPool(VkDevice device) : device_(device) {
}

VulkanRenderTargetPool::~VulkanRenderTargetPool() {
  for (const auto &[views, entry] : framebuffers_)
    vkDestroyFramebuffer(device_, entry.framebuffer, nullptr);
  for (const auto &pass : passes_)
    vkDestroyRenderPass(device_, pass.second, nullptr);
}

VkRenderPass VulkanRenderTargetPool::RenderPass(const std::vector<ImageFormat> &colors,
                                                ImageFormat depth,
                                                const RenderingInfo *operations) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<int> key{int(colors.size()), int(depth)};
  std::vector<VkAttachmentDescription> attachments;
  std::vector<VkAttachmentReference> references;
  constexpr VkAttachmentLoadOp loads[] = {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                          VK_ATTACHMENT_LOAD_OP_DONT_CARE};
  constexpr VkAttachmentStoreOp stores[] = {VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_STORE_OP_DONT_CARE};
  for (size_t i = 0; i < colors.size(); ++i) {
    auto load = operations ? operations->color_attachments[i].load_op : ATTACHMENT_LOAD_OP_LOAD;
    auto store = operations ? operations->color_attachments[i].store_op : ATTACHMENT_STORE_OP_STORE;
    key.insert(key.end(), {int(colors[i]), int(load), int(store)});
    VkAttachmentDescription a{};
    a.format = NativeImageFormat(colors[i]);
    a.samples = VK_SAMPLE_COUNT_1_BIT;
    a.loadOp = loads[load];
    a.storeOp = stores[store];
    a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachments.push_back(a);
    references.push_back({uint32_t(i), a.initialLayout});
  }
  VkAttachmentReference depth_ref{uint32_t(colors.size()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  if (depth != IMAGE_FORMAT_UNKNOWN) {
    DepthStencilAttachmentInfo defaults;
    const auto &ds = operations ? operations->depth_stencil : defaults;
    key.insert(key.end(),
               {int(ds.depth_load_op), int(ds.depth_store_op), int(ds.stencil_load_op), int(ds.stencil_store_op)});
    VkAttachmentDescription a{};
    a.format = NativeImageFormat(depth);
    a.samples = VK_SAMPLE_COUNT_1_BIT;
    a.loadOp = loads[ds.depth_load_op];
    a.storeOp = stores[ds.depth_store_op];
    a.stencilLoadOp = loads[ds.stencil_load_op];
    a.stencilStoreOp = stores[ds.stencil_store_op];
    a.initialLayout = a.finalLayout = depth_ref.layout;
    attachments.push_back(a);
  }
  auto cached = passes_.find(key);
  if (cached != passes_.end())
    return cached->second;
  // Allocate map storage before creating the native object.
  auto it = passes_.emplace(key, VK_NULL_HANDLE).first;
  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = uint32_t(references.size());
  subpass.pColorAttachments = references.data();
  subpass.pDepthStencilAttachment = depth == IMAGE_FORMAT_UNKNOWN ? nullptr : &depth_ref;
  VkRenderPassCreateInfo create{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  create.attachmentCount = uint32_t(attachments.size());
  create.pAttachments = attachments.data();
  create.subpassCount = 1;
  create.pSubpasses = &subpass;
  if (!Check(vkCreateRenderPass(device_, &create, nullptr, &it->second), "Create render pass")) {
    passes_.erase(it);
    return {};
  }
  return it->second;
}

VkFramebuffer VulkanRenderTargetPool::Framebuffer(VkRenderPass pass,
                                                  VkExtent2D extent,
                                                  const Views &views,
                                                  const RenderingInfo &info) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto [it, inserted] = framebuffers_.try_emplace(views);
  auto &entry = it->second;
  if (!inserted)
    return entry.framebuffer;
  VkFramebufferCreateInfo create{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  create.renderPass = pass;
  create.attachmentCount = uint32_t(info.color_attachments.size()) + (info.depth_stencil.image != nullptr);
  create.pAttachments = views.data();
  create.width = extent.width;
  create.height = extent.height;
  create.layers = 1;
  if (!Check(vkCreateFramebuffer(device_, &create, nullptr, &entry.framebuffer), "Create framebuffer")) {
    framebuffers_.erase(it);
    return VK_NULL_HANDLE;
  }
  // Several attachments can select different slices of the same image.
  size_t count = 0;
  auto link = [&](IImage *attachment) {
    auto image = rhi::QueryInterfacePtr<IVulkanImage>(attachment)->NativeImage();
    auto &links = by_image_[image];
    if (!links.empty() && links.back().framebuffer == it)
      return;
    entry.attachments[count] = {image, links.size()};
    links.push_back({it, count++});
  };
  for (const auto &color : info.color_attachments)
    link(color.color_attachment);
  if (info.depth_stencil.image)
    link(info.depth_stencil.image);
  return entry.framebuffer;
}

void VulkanRenderTargetPool::Retire(VkImage image) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto retired = by_image_.extract(image);
  if (retired.empty())
    return;
  for (const auto &link : retired.mapped()) {
    auto &entry = link.framebuffer->second;
    for (const auto &[other, slot] : entry.attachments) {
      if (!other)
        break;
      if (other == image)
        continue;
      // Fill the hole with the last link so even a shared depth image needs no scan.
      auto it = by_image_.find(other);
      auto &links = it->second;
      if (slot != links.size() - 1) {
        auto &moved = links[slot];
        moved = links.back();
        moved.framebuffer->second.attachments[moved.attachment].slot = slot;
      }
      links.pop_back();
      if (links.empty())
        by_image_.erase(it);
    }
    vkDestroyFramebuffer(device_, entry.framebuffer, nullptr);
    framebuffers_.erase(link.framebuffer);
  }
}
}  // namespace grassland::rhi::backend::vulkan
