#include "grassland/rhi/backend/metal/metal_allocated_image.h"

#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_util.h"

namespace grassland::rhi::backend::metal {
MetalAllocatedImageImpl::MetalAllocatedImageImpl(IMetalDevice *device,
                                                 ImageDesc desc,
                                                 NS::SharedPtr<MTL::Texture> texture)
    : texture_(std::move(texture)),
      desc_(desc),
      device_(device) {
}

IImage *MetalAllocatedImageImpl::Create(IMetalDevice *device, const ImageDesc &requested) {
  ImageDesc desc;
  if (!NormalizeImageDesc(requested, desc))
    return nullptr;
  const auto format = NativeImageFormat(desc.format);
  const auto &capabilities = device->GetPhysicalDevice();
  const auto &feature = capabilities.format_features[desc.format];
  if (desc.width > capabilities.mip_feature.max_image_dimension_2d ||
      desc.height > capabilities.mip_feature.max_image_dimension_2d || desc.mip_levels > feature.max_mip_levels ||
      format == MTL::PixelFormatInvalid)
    return nullptr;

  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto descriptor = MTL::TextureDescriptor::texture2DDescriptor(format, desc.width, desc.height, false);
  if (desc.depth_or_layers > 2048 || (desc.type == IMAGE_TYPE_3D && (desc.width > 2048 || desc.height > 2048)))
    return nullptr;
  if (desc.type == IMAGE_TYPE_CUBE) {
    descriptor->setTextureType(MTL::TextureTypeCube);
  } else if (desc.type == IMAGE_TYPE_2D_ARRAY) {
    descriptor->setTextureType(MTL::TextureType2DArray);
    descriptor->setArrayLength(desc.depth_or_layers);
  } else if (desc.type == IMAGE_TYPE_3D) {
    descriptor->setTextureType(MTL::TextureType3D);
    descriptor->setDepth(desc.depth_or_layers);
  }
  descriptor->setMipmapLevelCount(desc.mip_levels);
  descriptor->setStorageMode(MTL::StorageModePrivate);
  auto usage = MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead;
  if (desc.type != IMAGE_TYPE_2D || IsBlockCompressed(desc.format))
    usage = MTL::TextureUsageShaderRead;
  else if (feature.storage)
    usage |= MTL::TextureUsageShaderWrite;
  descriptor->setUsage(usage);
  auto texture = NS::TransferPtr(device->NativeDevice()->newTexture(descriptor));
  if (!texture) {
    ReportError(-1, "Metal image allocation failed.");
    return nullptr;
  }
  return new MetalAllocatedImageImpl(device, desc, std::move(texture));
}

bool MetalAllocatedImageImpl::IsValid() const {
  return bool(texture_);
}

IImage *CreateMetalAllocatedImage(IMetalDevice *device, const ImageDesc &desc) {
  return MetalAllocatedImageImpl::Create(device, desc);
}

bool MetalAllocatedImageImpl::SupportsQueue(const IMetalQueue *) const {
  return true;
}

const ImageDesc &MetalAllocatedImageImpl::GetDesc() const {
  return desc_;
}

bool MetalAllocatedImageImpl::SupportsStorage() const {
  return (texture_->usage() & MTL::TextureUsageShaderWrite) != 0;
}

const void *MetalAllocatedImageImpl::DeviceIdentity() const {
  return device_;
}

MTL::Texture *MetalAllocatedImageImpl::NativeImage() const {
  return texture_.get();
}
}  // namespace grassland::rhi::backend::metal
