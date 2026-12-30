#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>

namespace grassland::rhi::backend::vulkan {

struct VulkanImageState {
  VkImageLayout layout{};
  VkPipelineStageFlags stages{};
  VkAccessFlags access{};
  // Z slices of a 3D mip share one Vulkan subresource.
  uint32_t last_upload_z{UINT32_MAX};

  bool operator==(const VulkanImageState &other) const;
};

}  // namespace grassland::rhi::backend::vulkan
