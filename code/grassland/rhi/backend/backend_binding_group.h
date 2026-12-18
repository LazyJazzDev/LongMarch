#pragma once
#include "grassland/rhi/backend/backend_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi::backend {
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

// The validated update can swap two objects whose only owners are the old slots.
// Acquire the entire range before replacing any slot, without a temporary allocation.
template <typename T>
void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &slots, uint32_t first, const std::vector<T> &values) {
  const auto resource = [](const T &value) -> IObject * {
    if constexpr (std::is_same_v<T, ImageView>)
      return value.image;
    else if constexpr (std::is_same_v<T, BufferView>)
      return value.buffer;
    else
      return value;
  };
  for (const auto &value : values)
    resource(value)->AddRef();
  for (size_t i = 0; i < values.size(); ++i)
    slots[first + i] = ObjectPtr<IObject>::Adopt(resource(values[i]));
}

bool IsStorageImageBinding(BindingType type);
bool WritableBinding(BindingType type);
bool IsImageBinding(BindingType type);
bool NormalizeClearView(ImageView &view);
bool ValidateRendering(const RenderingInfo &info, uint32_t &width, uint32_t &height);
bool NormalizeImageViews(std::vector<ImageView> &views, BindingType type);
bool SameBindingLayout(const BindingLayoutDesc &a, const BindingLayoutDesc &b);
}  // namespace grassland::rhi::backend
