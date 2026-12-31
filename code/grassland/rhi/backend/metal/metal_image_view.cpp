#include "grassland/rhi/backend/metal/metal_image_view.h"

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_swap_chain_image.h"

namespace grassland::rhi::backend::metal {
MTL::TextureType NativeTextureType(ImageViewType type) {
  switch (type) {
    case IMAGE_VIEW_TYPE_2D_ARRAY:
      return MTL::TextureType2DArray;
    case IMAGE_VIEW_TYPE_3D:
      return MTL::TextureType3D;
    case IMAGE_VIEW_TYPE_CUBE:
      return MTL::TextureTypeCube;
    case IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return MTL::TextureTypeCubeArray;
    default:
      return MTL::TextureType2D;
  }
}

bool SupportsCubeArray(MTL::Device *device) {
  return device->supportsFamily(MTL::GPUFamilyApple4) || device->supportsFamily(MTL::GPUFamilyMac1);
}

namespace {
NS::SharedPtr<MTL::Texture> CreateMetalTextureView(IMetalDevice *device, IImage *image, const ImageViewDesc &desc) {
  auto native = rhi::QueryInterfacePtr<IMetalImage>(image);
  if (!native || native->DeviceIdentity() != device || rhi::QueryInterfacePtr<IMetalSwapChainImage>(image) ||
      (desc.usage == IMAGE_VIEW_USAGE_STORAGE && !native->SupportsStorage()) ||
      (desc.type == IMAGE_VIEW_TYPE_CUBE_ARRAY && !SupportsCubeArray(device->NativeDevice())))
    return {};
  auto texture = native->NativeImage();
  const auto type = NativeTextureType(desc.type);
  const auto &range = desc.range;
  if (type == texture->textureType() && range.mip_count == texture->mipmapLevelCount() &&
      range.layer_count == texture->arrayLength())
    return NS::RetainPtr(texture);
  return NS::TransferPtr(texture->newTextureView(texture->pixelFormat(), type,
                                                 NS::Range::Make(range.base_mip, range.mip_count),
                                                 NS::Range::Make(range.base_layer, range.layer_count)));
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
