#pragma once
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"
#include "grassland/rhi/backend/vulkan/vulkan_util.h"
typedef struct VmaAllocation_T *VmaAllocation;

namespace grassland::rhi::backend::vulkan {
IImage *CreateVulkanAllocatedImage(IVulkanDevice *device, const ImageDesc &desc);

class VulkanAllocatedImageImpl final : public Object<rhi::IImage, IVulkanImage> {
 public:
  static IImage *Create(IVulkanDevice *device, const ImageDesc &desc);
  ~VulkanAllocatedImageImpl() override;
  bool IsValid() const override;
  bool SupportsQueue(const IVulkanQueue *queue) const override;
  const ImageDesc &GetDesc() const override;
  VkImageAspectFlags Aspect() const override;
  VkImageLayout DefaultLayout() const override;
  const void *DeviceIdentity() const override;
  bool SupportsStorage() const override;
  VkImage NativeImage() const override;
  VkImageView AttachmentView(uint32_t mip, uint32_t slice) override;
  VkImageView BindingView(uint32_t base_mip,
                          uint32_t mip_count,
                          uint32_t base_layer,
                          uint32_t layer_count,
                          VkImageViewType type) override;

 private:
  VulkanAllocatedImageImpl(IVulkanDevice *device, ImageDesc desc);
  IVulkanDevice *device_;
  ImageDesc desc_{};
  VkImage image_{};
  VulkanImageViews views_;
  VkImageUsageFlags usage_{};
  bool cube_compatible_{};
  VmaAllocation allocation_{};
};
}  // namespace grassland::rhi::backend::vulkan
