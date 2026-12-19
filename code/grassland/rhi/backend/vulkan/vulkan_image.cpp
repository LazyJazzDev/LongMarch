#include "grassland/rhi/backend/vulkan/vulkan_image.h"

#include <utility>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"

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

VkImageView CreateNativeView(VkDevice device,
                             VkImage image,
                             ImageFormat format,
                             VkImageViewType type,
                             const ImageSubresourceRange &range,
                             VkImageAspectFlags aspect) {
  VkImageViewCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  create.image = image;
  create.viewType = type;
  create.format = NativeImageFormat(format);
  create.subresourceRange = {aspect, range.base_mip, range.mip_count, range.base_layer, range.layer_count};
  VkImageView view{};
  if (!Check(vkCreateImageView(device, &create, nullptr, &view), "Create image view"))
    return VK_NULL_HANDLE;
  return view;
}
}  // namespace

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
  result->view_ = CreateNativeView(device->NativeDevice(), native->NativeImage(), image->GetDesc().format,
                                   NativeViewType(desc.type), desc.range, native->Aspect());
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

VulkanImageViews::VulkanImageViews(VulkanImageViews &&other) noexcept {
  *this = std::move(other);
}

VulkanImageViews &VulkanImageViews::operator=(VulkanImageViews &&other) noexcept {
  // Like destruction, relocation requires exclusive ownership of the image.
  if (this != &other) {
    Reset();
    device_ = other.device_;
    image_ = other.image_;
    format_ = other.format_;
    mip_levels_ = other.mip_levels_;
    type_ = other.type_;
    layers_ = other.layers_;
    attachment_ = std::exchange(other.attachment_, VK_NULL_HANDLE);
    sampled_ = std::exchange(other.sampled_, false);
    mip_views_.swap(other.mip_views_);
    full_view_ = std::exchange(other.full_view_, VK_NULL_HANDLE);
  }
  return *this;
}

VulkanImageViews::~VulkanImageViews() {
  Reset();
}

void VulkanImageViews::Reset(VulkanRenderTargetPool *targets) {
  // Only default 2D views and individual 2D mip views can be used as legacy attachments.
  auto destroy = [&](VkImageView view) {
    if (!view)
      return;
    if (targets && type_ == VK_IMAGE_VIEW_TYPE_2D)
      targets->Retire(view);
    vkDestroyImageView(device_, view, nullptr);
  };
  for (auto view : mip_views_)
    destroy(view);
  mip_views_.clear();
  if (full_view_)
    vkDestroyImageView(device_, full_view_, nullptr);
  full_view_ = VK_NULL_HANDLE;
  destroy(attachment_);
  attachment_ = VK_NULL_HANDLE;
  sampled_ = false;
}

VkImageView VulkanImageViews::Attachment() const {
  return attachment_;
}

VkImageView VulkanImageViews::Binding(uint32_t base_mip, uint32_t mip_count) {
  if (!attachment_ || !sampled_ || base_mip >= mip_levels_)
    return VK_NULL_HANDLE;
  if (!mip_count)
    mip_count = mip_levels_ - base_mip;
  if (mip_count != 1 && (base_mip || mip_count != mip_levels_))
    return VK_NULL_HANDLE;
  if (!base_mip && mip_count == 1 && !HasStencil(format_))
    return attachment_;
  // These slots own only separately created views, never attachment_ or each other.
  auto &view = mip_count == mip_levels_ ? full_view_ : mip_views_[base_mip];
  if (!view)
    view = CreateNativeView(device_, image_, format_, type_, {base_mip, mip_count, 0, layers_},
                            IsDepthFormat(format_) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
  return view;
}

bool VulkanImageViews::Initialize(VkDevice device,
                                  VkImage image,
                                  ImageFormat format,
                                  bool sampled,
                                  uint32_t mip_levels,
                                  VkImageViewType type,
                                  uint32_t layers) {
  Reset();
  device_ = device;
  image_ = image;
  format_ = format;
  mip_levels_ = mip_levels;
  type_ = type;
  layers_ = layers;
  attachment_ = CreateNativeView(device, image, format, type_, {0, 1, 0, layers_}, ImageAspect(format));
  if (!attachment_)
    return false;
  sampled_ = sampled;
  if (sampled && mip_levels > 1)
    mip_views_.resize(mip_levels);
  return true;
}

}  // namespace grassland::rhi::backend::vulkan
