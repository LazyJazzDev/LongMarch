#pragma once
#include "grassland/rhi/backend/backend_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi::backend {
// The normalized range tracks hazards on the underlying image. When present,
// the view owns the native descriptor and is retained by the binding version.
struct ImageBinding : ImageView {
  ObjectPtr<IImageView> object;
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

bool IsStorageImageBinding(BindingType type);
bool WritableBinding(BindingType type);
bool IsImageBinding(BindingType type);
bool NormalizeClearView(ImageView &view);
ImageViewDesc BindingViewDesc(BindingType type);
bool NormalizeImageView(IImage *image, ImageViewDesc &desc);
std::vector<ImageBinding> ResolveImageBindings(const std::vector<ImageView> &images, BindingType type);
std::vector<ImageBinding> ResolveImageBindings(const std::vector<IImageView *> &views, BindingType type);
const RenderingInfo *ResolveRendering(const RenderingInfo &input,
                                      RenderingInfo &storage,
                                      uint32_t &width,
                                      uint32_t &height);
bool SameBindingLayout(const BindingLayoutDesc &a, const BindingLayoutDesc &b);
}  // namespace grassland::rhi::backend
