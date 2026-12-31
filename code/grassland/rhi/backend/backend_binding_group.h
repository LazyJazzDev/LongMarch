#pragma once
#include <map>
#include <tuple>

#include "grassland/rhi/backend/backend_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi::backend {
// Ordinary attachment shorthand shares explicit views only within one recording.
// The context owns this cache, so an image never holds a reference back to its views.
class AttachmentViews {
 public:
  IImageView *Get(IObject *device, IImage *image, uint32_t mip = 0, uint32_t slice = 0);

 private:
  std::map<std::tuple<IImage *, uint32_t, uint32_t>, ObjectPtr<IImageView>> views_;
};

struct MappedBinding {
  BindingDesc desc;
  uint32_t group{}, shader_register{}, table_offset{};
};

std::vector<MappedBinding> MapBindings(const PipelineLayoutDesc &layout, BackendAPI api);
bool ValidateBindingLayout(const BindingLayoutDesc &layout);
const BindingDesc *FindBinding(const BindingLayoutDesc &layout,
                               uint32_t binding,
                               uint32_t first,
                               size_t count,
                               size_t &index);
bool IsBindingComplete(const std::vector<std::vector<ObjectPtr<IObject>>> &references);

// Only captured versions need a copy. Publish it after the native write succeeds.
template <typename Version, typename T>
bool WriteBinding(ObjectPtr<Version> &version, size_t binding, uint32_t first, const std::vector<T> &values) {
  if (version->IsUniquelyOwned())
    return version->Write(binding, first, values);
  auto next = version->Clone();
  if (!next || !next->Write(binding, first, values))
    return false;
  version = std::move(next);
  return true;
}

template <typename T>
void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &slots, uint32_t first, const std::vector<T> &values);

// The range of a created view has explicit, nonzero counts.
bool ImageRangeContains(const ImageSubresourceRange &range, uint32_t mip, uint32_t layer);
bool IsStorageImageBinding(BindingType type);
bool WritableBinding(BindingType type);
bool IsImageBinding(BindingType type);
bool NormalizeClearRange(IImage *image, ImageSubresourceRange &range);
ImageViewDesc BindingViewDesc(BindingType type);
bool NormalizeImageView(IImage *image, ImageViewDesc &desc);
bool ValidateImageBindings(const std::vector<IImageView *> &views, BindingType type);
const RenderingInfo *ResolveRendering(const RenderingInfo &input,
                                      RenderingInfo &storage,
                                      uint32_t &width,
                                      uint32_t &height);
bool SameBindingLayout(const BindingLayoutDesc &a, const BindingLayoutDesc &b);
}  // namespace grassland::rhi::backend
