#pragma once
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"
#include "grassland/rhi/backend/vulkan/vulkan_util.h"
typedef struct VmaAllocation_T *VmaAllocation;

namespace grassland::rhi::backend::vulkan {
IImage *CreateVulkanAllocatedImage(IVulkanDevice *device, const ImageDesc &desc);

}  // namespace grassland::rhi::backend::vulkan

namespace grassland::rhi::backend::vulkan {
class VulkanAllocatedImageImpl final : public Object<rhi::IImage, IVulkanImage> {
 public:
  static IImage *Create(IVulkanDevice *device, const ImageDesc &desc);
  ~VulkanAllocatedImageImpl() override;
  bool IsValid() const override;
  bool SupportsStorage() const override;
  VkImage NativeImage() const override;
  VkImageView AttachmentView(uint32_t mip, uint32_t slice) override;
  VkImageView BindingView(uint32_t base_mip,
                          uint32_t mip_count,
                          uint32_t base_layer,
                          uint32_t layer_count,
                          bool array) override;

 private:
  VulkanAllocatedImageImpl(IVulkanDevice *device, ImageDesc desc);
  IVulkanDevice *device_;
  VkImage image_{};
  VulkanImageViews views_;
  VkImageUsageFlags usage_{};
  VmaAllocation allocation_{};

  void InitializeImage(ImageDesc desc, IVulkanQueue *queue = nullptr);

 public:
  bool SupportsQueue(const IVulkanQueue *queue) const override;

  const ImageDesc &GetDesc() const override;

 private:
  ImageDesc desc_{};
  IVulkanQueue *queue_{};

  void InitializeVulkanImage(ImageDesc desc,
                             const void *device,
                             VkImageLayout default_layout,
                             IVulkanQueue *queue = nullptr);

 public:
  VkImageAspectFlags Aspect() const override;
  VkImageLayout DefaultLayout() const override;

  const void *DeviceIdentity() const override;

 private:
  VkImageLayout default_layout_{};
};
}  // namespace grassland::rhi::backend::vulkan
