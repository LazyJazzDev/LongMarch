#include "grassland/rhi/backend/vulkan/vulkan_image.h"

#include <memory>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/vulkan/vulkan_device.h"

namespace grassland::rhi::backend::vulkan {

namespace {
VkImageViewType NativeViewType(ImageViewType type) {
  switch (type) {
    case IMAGE_VIEW_TYPE_2D:
      return VK_IMAGE_VIEW_TYPE_2D;
    case IMAGE_VIEW_TYPE_2D_ARRAY:
      return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case IMAGE_VIEW_TYPE_3D:
      return VK_IMAGE_VIEW_TYPE_3D;
    case IMAGE_VIEW_TYPE_CUBE:
      return VK_IMAGE_VIEW_TYPE_CUBE;
    case IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default:
      return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  }
}

}  // namespace

VkImageView CreateNativeImageView(VkDevice device,
                                  VkImage image,
                                  ImageFormat format,
                                  const ImageViewDesc &desc,
                                  VkImageAspectFlags aspect) {
  const auto &range = desc.range;
  VkImageViewCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  create.image = image;
  create.viewType = NativeViewType(desc.type);
  create.format = NativeImageFormat(format);
  create.subresourceRange = {aspect, range.base_mip, range.mip_count, range.base_layer, range.layer_count};
  VkImageView view{};
  if (!Check(vkCreateImageView(device, &create, nullptr, &view), "Create image view"))
    return VK_NULL_HANDLE;
  return view;
}

VulkanImageViewImpl::VulkanImageViewImpl(IVulkanDevice *device, IImage *image, const ImageViewDesc &desc)
    : device_(device),
      image_(ObjectPtr<IImage>::Retain(image)),
      desc_(desc) {
}

VulkanImageViewImpl::~VulkanImageViewImpl() {
  if (!view_)
    return;
  if (desc_.usage == IMAGE_VIEW_USAGE_COLOR_ATTACHMENT || desc_.usage == IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT)
    if (auto pool = device_->RenderTargets())
      pool->Retire(view_);
  vkDestroyImageView(device_->NativeDevice(), view_, nullptr);
}

IImageView *VulkanImageViewImpl::Create(IVulkanDevice *device, IImage *image, ImageViewDesc desc) {
  if (!NormalizeImageView(image, desc) || (desc.type == IMAGE_VIEW_TYPE_CUBE_ARRAY && !device->SupportsCubeArray()))
    return nullptr;
  auto native = rhi::QueryInterfacePtr<IVulkanImage>(image);
  if (!native || native->DeviceIdentity() != device || !native->SupportsView(desc))
    return nullptr;
  auto result = std::unique_ptr<VulkanImageViewImpl>(new VulkanImageViewImpl(device, image, desc));
  result->view_ = CreateNativeImageView(device->NativeDevice(), native->NativeImage(), image->GetDesc().format, desc,
                                        native->Aspect());
  return result->view_ ? result.release() : nullptr;
}

IImage *VulkanImageViewImpl::BorrowedImage() const {
  return image_.Get();
}

const ImageViewDesc &VulkanImageViewImpl::GetDesc() const {
  return desc_;
}

VkImageView VulkanImageViewImpl::NativeView() const {
  return view_;
}

}  // namespace grassland::rhi::backend::vulkan
