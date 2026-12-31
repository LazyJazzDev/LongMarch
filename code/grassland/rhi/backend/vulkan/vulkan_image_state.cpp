#include "grassland/rhi/backend/vulkan/vulkan_command_context.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"

namespace grassland::rhi::backend::vulkan {
namespace {
constexpr VkAccessFlags kAllMemory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

bool TransferLayout(uint32_t layout) {
  return layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
}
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
  const uint32_t layers = desc.type == IMAGE_TYPE_3D ? 1 : desc.depth_or_layers;
  if (image->PendingInitialization())
    pending_images_.push_back(image);
  // Depth and stencil use one combined layout. A 3D mip has only one array layer.
  // Queue waits, the preceding submission's global dependency or the initialization
  // preamble make the default layout available before the first access.
  const ImageState initial{static_cast<uint32_t>(image->DefaultLayout()),
                           VulkanAccess(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0)};
  return image_states_.try_emplace(image, desc.mip_levels, layers, 1, initial).first->second;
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
  // Returning to GENERAL publishes the final writes for the next submission.
  barrier.dstAccessMask =
      after.layout == VK_IMAGE_LAYOUT_GENERAL && !after.scope.access ? kAllMemory : after.scope.access;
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
                                               const ImageStateRange &range,
                                               uint32_t upload_z) {
  auto &tracker = TrackImage(image);
  if (!compute_queue_ && TransferLayout(layout) && image->DefaultLayout() == VK_IMAGE_LAYOUT_GENERAL)
    pending_transfers_.insert(image);
  const ImageState next{static_cast<uint32_t>(layout), VulkanAccess(stages, access), upload_z};
  if (!tracker.Transition(
          range, next, [&](const ImageBarrier &barrier) { AddImageBarrier(image, barrier); }, rendering_active_)) {
    recording_failed_ = true;
    return false;
  }
  FlushImageBarriers();
  return true;
}

void VulkanCommandContextImpl::RestoreImageLayouts(IVulkanImage *image, ImageTracker &tracker, bool transfers_only) {
  const auto emit = [&](const ImageBarrier &barrier) { AddImageBarrier(image, barrier); };
  if (transfers_only) {
    tracker.RestoreMatching(
        {VK_IMAGE_LAYOUT_GENERAL,
         VulkanAccess(VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)},
        TransferLayout, emit);
  } else {
    tracker.Restore(emit);
  }
}

}  // namespace grassland::rhi::backend::vulkan
