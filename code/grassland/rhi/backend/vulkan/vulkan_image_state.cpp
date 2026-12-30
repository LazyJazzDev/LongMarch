#include "grassland/rhi/backend/vulkan/vulkan_image_state.h"

#include "grassland/rhi/backend/vulkan/vulkan_command_context.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"

namespace grassland::rhi::backend::vulkan {
namespace {
constexpr VkAccessFlags kAllMemory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
constexpr VkAccessFlags kWrites = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                  VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

VulkanImageState DefaultState(const IVulkanImage *image) {
  const auto layout = image->DefaultLayout();
  return {layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR ? 0u : kAllMemory};
}

bool TransferLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
}
}  // namespace

bool VulkanImageState::operator==(const VulkanImageState &other) const {
  return layout == other.layout && stages == other.stages && access == other.access &&
         last_upload_z == other.last_upload_z;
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
  const VulkanImageState initial{image->DefaultLayout(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0};
  return image_states_.try_emplace(image, desc.mip_levels, layers, 1, initial).first->second;
}

void VulkanCommandContextImpl::AddImageBarrier(IVulkanImage *image,
                                               const ImageStateRange &range,
                                               const VulkanImageState &before,
                                               const VulkanImageState &after) {
  image_source_stages_ |= before.stages;
  image_destination_stages_ |= after.stages;
  const auto native = image->NativeImage();
  if (!image_barriers_.empty()) {
    auto &last = image_barriers_.back();
    auto &prior = last.subresourceRange;
    if (last.image == native && last.oldLayout == before.layout && last.newLayout == after.layout &&
        last.srcAccessMask == before.access && last.dstAccessMask == after.access) {
      if (prior.baseArrayLayer == range.base_layer && prior.layerCount == range.layer_count &&
          prior.baseMipLevel + prior.levelCount == range.base_mip) {
        prior.levelCount += range.mip_count;
        return;
      }
      if (prior.baseMipLevel == range.base_mip && prior.levelCount == range.mip_count &&
          prior.baseArrayLayer + prior.layerCount == range.base_layer) {
        prior.layerCount += range.layer_count;
        return;
      }
    }
  }
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout = before.layout;
  barrier.newLayout = after.layout;
  barrier.srcAccessMask = before.access;
  barrier.dstAccessMask = after.access;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = native;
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
  const VulkanImageState next{layout, stages, access, upload_z};
  tracker.Update(range, [&](const ImageStateRange &part, const VulkanImageState &current) {
    if (rendering_active_) {
      // BeginRendering already synchronized shader accesses. A late binding cannot change layout.
      if (current.layout != VK_IMAGE_LAYOUT_GENERAL || next.layout != VK_IMAGE_LAYOUT_GENERAL) {
        recording_failed_ = true;
        return current;
      }
      return VulkanImageState{next.layout, current.stages | next.stages, current.access | next.access};
    }
    if (!current.access && current.layout == VK_IMAGE_LAYOUT_GENERAL && current.layout == next.layout)
      return next;
    // Increasing full XY uploads to a volume cannot overlap, though they share one layout.
    if (next.last_upload_z != UINT32_MAX && current.layout == next.layout && next.last_upload_z > current.last_upload_z)
      return next;
    // Equal layouts can still require write dependencies or visibility at a new read stage.
    if (current.layout != next.layout || (current.access & kWrites) || (current.access && (next.access & kWrites)) ||
        (next.stages & ~current.stages) || (next.access & ~current.access)) {
      AddImageBarrier(image, part, current, next);
      return next;
    }
    return current;
  });
  FlushImageBarriers();
  return !recording_failed_;
}

void VulkanCommandContextImpl::RestoreImageLayouts(IVulkanImage *image, ImageTracker &tracker, bool transfers_only) {
  const auto next = transfers_only ? VulkanImageState{VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT}
                                   : DefaultState(image);
  tracker.Update(tracker.FullRange(), [&](const ImageStateRange &part, const VulkanImageState &current) {
    // A global memory barrier covers same-layout accesses at both scope boundaries.
    if (current.layout == next.layout || (transfers_only && !TransferLayout(current.layout)))
      return current;
    AddImageBarrier(image, part, current, next);
    return next;
  });
}

}  // namespace grassland::rhi::backend::vulkan
