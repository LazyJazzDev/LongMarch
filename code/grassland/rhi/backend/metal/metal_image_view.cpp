#include "grassland/rhi/backend/metal/metal_image_view.h"

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_swap_chain_image.h"

namespace grassland::rhi::backend::metal {
namespace {
NS::SharedPtr<MTL::Texture> CreateMetalTextureView(IMetalDevice *device, IImage *image, const ImageViewDesc &desc) {
  auto native = rhi::QueryInterfacePtr<IMetalImage>(image);
  if (!native || native->DeviceIdentity() != device || rhi::QueryInterfacePtr<IMetalSwapChainImage>(image) ||
      (desc.usage == IMAGE_VIEW_USAGE_STORAGE && !native->SupportsStorage()))
    return {};
  auto texture = native->NativeImage();
  const auto &range = desc.range;
  if (range.mip_count == texture->mipmapLevelCount())
    return NS::RetainPtr(texture);
  return NS::TransferPtr(texture->newTextureView(texture->pixelFormat(), MTL::TextureType2D,
                                                 NS::Range::Make(range.base_mip, range.mip_count),
                                                 NS::Range::Make(0, 1)));
}
}  // namespace

MetalImageViewImpl::MetalImageViewImpl(IMetalDevice *device,
                                       IImage *image,
                                       const ImageViewDesc &desc,
                                       NS::SharedPtr<MTL::Texture> texture)
    : device_(device),
      image_(ObjectPtr<IImage>::Retain(image)),
      desc_(desc),
      texture_(std::move(texture)) {
}

IImageView *MetalImageViewImpl::Create(IMetalDevice *device, IImage *image, ImageViewDesc desc) {
  if (!NormalizeImageView(image, desc))
    return nullptr;
  auto texture = CreateMetalTextureView(device, image, desc);
  return texture ? new MetalImageViewImpl(device, image, desc, std::move(texture)) : nullptr;
}
}  // namespace grassland::rhi::backend::metal
