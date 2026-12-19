#pragma once
#include "grassland/rhi/backend/metal/metal_image.h"

namespace grassland::rhi::backend::metal {
class IMetalImageView : public IObject {
 public:
  virtual IMetalDevice *Owner() const = 0;
  virtual MTL::Texture *NativeTexture() const = 0;
};
}  // namespace grassland::rhi::backend::metal

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::metal::IMetalImageView,
                        grassland::rhi::IObject,
                        "fb1b1bf7-d6f2-4341-a452-fce287e025b9")

namespace grassland::rhi::backend::metal {
MTL::TextureType NativeTextureType(ImageViewType type);
bool SupportsCubeArray(MTL::Device *device);
// Both explicit views and legacy bindings pass a normalized range.
NS::SharedPtr<MTL::Texture> CreateMetalTextureView(IMetalDevice *device, IImage *image, const ImageViewDesc &desc);

class MetalImageViewImpl final : public Object<rhi::IImageView, IMetalImageView> {
 public:
  static IImageView *Create(IMetalDevice *device, IImage *image, ImageViewDesc desc);

  IImage *BorrowedImage() const override {
    return image_.Get();
  }

  const ImageViewDesc &GetDesc() const override {
    return desc_;
  }

  IMetalDevice *Owner() const override {
    return device_;
  }

  MTL::Texture *NativeTexture() const override {
    return texture_.get();
  }

 private:
  MetalImageViewImpl(IMetalDevice *device,
                     IImage *image,
                     const ImageViewDesc &desc,
                     NS::SharedPtr<MTL::Texture> texture);

  IMetalDevice *device_;
  ObjectPtr<IImage> image_;
  ImageViewDesc desc_;
  NS::SharedPtr<MTL::Texture> texture_;
};
}  // namespace grassland::rhi::backend::metal
