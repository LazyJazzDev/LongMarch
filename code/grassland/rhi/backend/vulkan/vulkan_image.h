#pragma once
#include "grassland/rhi/backend/vulkan/vulkan_util.h"
#include "grassland/rhi/rhi_image.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::vulkan::IVulkanImage,
                        grassland::rhi::IObject,
                        "bab85247-2604-44fe-b152-1ea15663177a")

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::vulkan::IVulkanImageView,
                        grassland::rhi::IObject,
                        "b6cfd95b-672e-4cfe-afdd-8098ea7fc253")

namespace grassland::rhi::backend::vulkan {

VkImageView CreateNativeImageView(VkDevice device,
                                  VkImage image,
                                  ImageFormat format,
                                  const ImageViewDesc &desc,
                                  VkImageAspectFlags aspect);

class IVulkanImageView : public IObject {
 public:
  virtual VkImageView NativeView() const = 0;
};

class VulkanImageViewImpl final : public Object<rhi::IImageView, IVulkanImageView> {
 public:
  static IImageView *Create(IVulkanDevice *device, IImage *image, ImageViewDesc desc);
  ~VulkanImageViewImpl() override;
  IImage *BorrowedImage() const override;
  const ImageViewDesc &GetDesc() const override;
  VkImageView NativeView() const override;

 private:
  VulkanImageViewImpl(IVulkanDevice *device, IImage *image, const ImageViewDesc &desc);
  IVulkanDevice *device_;
  ObjectPtr<IImage> image_;
  ImageViewDesc desc_;
  VkImageView view_{};
};

// Common resource access; derived classes define ownership and validity.
class IVulkanImage : public IObject {
 public:
  virtual bool SupportsQueue(const IVulkanQueue *queue) const = 0;
  virtual bool SupportsStorage() const = 0;
  virtual const void *DeviceIdentity() const = 0;
  virtual bool SupportsView(const ImageViewDesc &desc) const = 0;
  virtual VkImage NativeImage() const = 0;
  virtual VkImageAspectFlags Aspect() const = 0;
  virtual VkImageLayout DefaultLayout() const = 0;
  // Only an accepted submission can establish the initial layout.
  virtual bool PendingInitialization() const = 0;
  virtual void MarkInitialized() = 0;
};

}  // namespace grassland::rhi::backend::vulkan
