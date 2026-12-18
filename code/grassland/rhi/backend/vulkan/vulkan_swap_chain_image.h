#pragma once
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_util.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::vulkan::IVulkanSwapChainImage,
                        grassland::rhi::backend::vulkan::IVulkanImage,
                        "f9decc34-658f-4a62-bf5b-e7a749c2c44e")

namespace grassland::rhi::backend::vulkan {

class IVulkanSwapChainImage : public IVulkanImage {
 public:
  static IVulkanSwapChainImage *Create(ImageDesc desc, IVulkanWindow *window, VkImage image, VkImageView attachment);

  virtual IVulkanWindow *Owner() const = 0;
};

}  // namespace grassland::rhi::backend::vulkan

namespace grassland::rhi::backend::vulkan {
class VulkanSwapChainImageImpl final : public Object<rhi::IImage, IVulkanSwapChainImage> {
 public:
  VulkanSwapChainImageImpl(ImageDesc desc, IVulkanWindow *window, VkImage image, VkImageView attachment);
  ~VulkanSwapChainImageImpl() override;
  bool IsValid() const override;
  VkImage NativeImage() const override;
  VkImageView AttachmentView(uint32_t mip, uint32_t slice) override;
  VkImageView BindingView(uint32_t base_mip,
                          uint32_t mip_count,
                          uint32_t base_layer,
                          uint32_t layer_count,
                          VkImageViewType type) override;
  IVulkanWindow *Owner() const;

 private:
  IVulkanWindow *window_;
  VkImage image_{};
  VkImageView attachment_{};

  void InitializeImage(ImageDesc desc, IVulkanQueue *queue = nullptr);

 public:
  bool SupportsQueue(const IVulkanQueue *queue) const override;

  bool SupportsStorage() const override;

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
  const void *device_{};
  VkImageLayout default_layout_{};
};
}  // namespace grassland::rhi::backend::vulkan
