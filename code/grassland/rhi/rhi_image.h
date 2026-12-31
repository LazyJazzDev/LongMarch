#pragma once
#include "grassland/rhi/rhi_object.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::IImage, grassland::rhi::IObject, "150542bb-1f11-4f68-b1d8-e2db200cc22d")

LONGMARCH_RHI_INTERFACE(grassland::rhi::IImageView, grassland::rhi::IObject, "16d08e25-6b12-42fd-9cfc-81744aa947bf")

namespace grassland::rhi {
typedef enum {
  IMAGE_VIEW_TYPE_2D,
  IMAGE_VIEW_TYPE_2D_ARRAY,
  IMAGE_VIEW_TYPE_3D,
  IMAGE_VIEW_TYPE_CUBE,
  IMAGE_VIEW_TYPE_CUBE_ARRAY
} ImageViewType;

typedef enum {
  IMAGE_VIEW_USAGE_SAMPLED,
  IMAGE_VIEW_USAGE_STORAGE,
  IMAGE_VIEW_USAGE_COLOR_ATTACHMENT,
  IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT
} ImageViewUsage;

struct ImageSubresourceRange {
  // Zero counts select all remaining layers and sampled levels, or one writable level.
  uint32_t base_mip{}, mip_count{}, base_layer{}, layer_count{};
};

// Shader LOD and layer indices are relative to the view. Cube views select six
// consecutive layers (+X,-X,+Y,-Y,+Z,-Z). A 3D mip has one layer across all Z.
struct ImageViewDesc {
  ImageViewType type{IMAGE_VIEW_TYPE_2D};
  ImageViewUsage usage{IMAGE_VIEW_USAGE_SAMPLED};
  ImageSubresourceRange range{};
};

class IImage : public IObject {
 public:
  virtual const ImageDesc &GetDesc() const = 0;
  // Swapchain frames are single-use; they must not be held across resize.
  // Detecting reuse after Present is a Debug-only diagnostic.
  virtual bool IsValid() const = 0;

 protected:
  ~IImage() override;
};

// An immutable view retains its image. The returned image is borrowed for the view's lifetime.
class IImageView : public IObject {
 public:
  virtual IImage *BorrowedImage() const = 0;
  // Counts in the returned descriptor are resolved and nonzero.
  virtual const ImageViewDesc &GetDesc() const = 0;

 protected:
  ~IImageView() override = 0;
};
}  // namespace grassland::rhi
