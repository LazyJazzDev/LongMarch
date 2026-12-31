#include "grassland/rhi/backend/vulkan/vulkan_command_context.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"

namespace grassland::rhi::backend::vulkan {
namespace {
constexpr VkAccessFlags kAllMemory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
}  // namespace

ResourceAccess VulkanAccess(VkPipelineStageFlags stages, VkAccessFlags access) {
  constexpr VkAccessFlags writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                   VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                                   VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  return {stages, access, (access & writes) ? AccessKind::Write : AccessKind::Read};
}

VulkanCommandContextImpl::ImageTracker &VulkanCommandContextImpl::TrackImage(IVulkanImage *image) {
  auto found = image_states_.find(image);
  if (found != image_states_.end())
    return found->second;
  const auto &desc = rhi::QueryInterfacePtr<IImage>(image)->GetDesc();
  const auto layout = image->DefaultLayout();
  const ImageState initial{
      static_cast<uint32_t>(layout),
      VulkanAccess(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ? 0u : kAllMemory)};
  return image_states_.try_emplace(image, desc.mip_levels, 1, 1, initial).first->second;
}

void VulkanCommandContextImpl::AddImageBarrier(IVulkanImage *image, const ImageBarrier &transition) {
  const auto &before = transition.before;
  const auto &after = transition.after;
  const auto &range = transition.range;
  image_source_stages_ |= before.scope.stages;
  image_destination_stages_ |= after.scope.stages;
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout = static_cast<VkImageLayout>(before.layout);
  barrier.newLayout = static_cast<VkImageLayout>(after.layout);
  barrier.srcAccessMask = before.scope.access;
  barrier.dstAccessMask = after.scope.access;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image->NativeImage();
  barrier.subresourceRange = {image->Aspect(), range.base_mip, range.mip_count, range.base_layer, range.layer_count};
  image_barriers_.push_back(barrier);
}

void VulkanCommandContextImpl::FlushImageBarriers(const VkMemoryBarrier *global, VkPipelineStageFlags destination) {
  if (!global && image_barriers_.empty())
    return;
  if (global) {
    image_source_stages_ |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    image_destination_stages_ |= destination;
  }
  vkCmdPipelineBarrier(command_, image_source_stages_, image_destination_stages_, 0, global ? 1 : 0, global, 0, nullptr,
                       static_cast<uint32_t>(image_barriers_.size()), image_barriers_.data());
  image_barriers_.clear();
  image_source_stages_ = image_destination_stages_ = 0;
}

bool VulkanCommandContextImpl::TransitionImage(IVulkanImage *image,
                                               VkImageLayout layout,
                                               VkPipelineStageFlags stages,
                                               VkAccessFlags access,
                                               uint32_t first_mip,
                                               uint32_t mip_count) {
  auto &tracker = TrackImage(image);
  auto range = tracker.FullRange();
  if (first_mip >= range.mip_count || mip_count > range.mip_count - first_mip) {
    recording_failed_ = true;
    return false;
  }
  range.base_mip = first_mip;
  range.mip_count = mip_count ? mip_count : range.mip_count - first_mip;
  const ImageState next{static_cast<uint32_t>(layout), VulkanAccess(stages, access)};
  if (!tracker.Transition(
          range, next, [&](const ImageBarrier &barrier) { AddImageBarrier(image, barrier); },
          render_target_ != nullptr)) {
    recording_failed_ = true;
    return false;
  }
  FlushImageBarriers();
  return true;
}
}  // namespace grassland::rhi::backend::vulkan
