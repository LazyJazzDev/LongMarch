#include "grassland/rhi/backend/backend_binding_group.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <set>
#include <thread>

#include "grassland/rhi/backend/backend_sampler.h"
#include "grassland/rhi/rhi_acceleration_structure.h"
#include "grassland/rhi/rhi_buffer.h"
#include "grassland/rhi/rhi_device.h"
#include "grassland/rhi/rhi_image.h"

namespace grassland::rhi::backend {
bool IsImageBinding(BindingType type) {
  return type == BINDING_TEXTURE2D || type == BINDING_RW_TEXTURE2D || type == BINDING_TEXTURECUBE ||
         type == BINDING_TEXTURE2DARRAY || type == BINDING_TEXTURE3D;
}

bool NormalizeImageViews(std::vector<ImageView> &views, BindingType type) {
  if (!IsImageBinding(type))
    return false;
  const auto expected = type == BINDING_TEXTURECUBE      ? IMAGE_TYPE_CUBE
                        : type == BINDING_TEXTURE2DARRAY ? IMAGE_TYPE_2D_ARRAY
                        : type == BINDING_TEXTURE3D      ? IMAGE_TYPE_3D
                                                         : IMAGE_TYPE_2D;
  const bool storage = type == BINDING_RW_TEXTURE2D;
  for (auto &view : views) {
    if (!view.image || !view.image->IsValid())
      return false;
    const auto &desc = view.image->GetDesc();
    if (desc.type != expected || view.base_mip >= desc.mip_levels ||
        (IsDepthFormat(desc.format) && desc.format != IMAGE_FORMAT_D32_SFLOAT))
      return false;
    const auto remaining = desc.mip_levels - view.base_mip;
    if (!view.mip_count)
      view.mip_count = storage ? 1 : remaining;
    if (view.mip_count > remaining || (storage && view.mip_count != 1))
      return false;
  }
  return true;
}

std::vector<MappedBinding> MapBindings(const PipelineLayoutDesc &layout, BackendAPI api) {
  std::vector<MappedBinding> result;
  for (uint32_t group = 0; group < layout.groups.size(); ++group) {
    auto bindings = layout.groups[group].bindings;
    std::sort(bindings.begin(), bindings.end(), [](auto a, auto b) { return a.binding < b.binding; });
    uint32_t registers[4]{}, resource_offset = 0, sampler_offset = 0;
    for (auto b : bindings) {
      uint32_t kind = b.type == BINDING_UNIFORM_BUFFER ? 0
                      : b.type == BINDING_SAMPLER      ? 3
                      : (b.type == BINDING_RW_STRUCTURED_BUFFER || b.type == BINDING_RW_BYTE_ADDRESS_BUFFER ||
                         b.type == BINDING_RW_TEXTURE2D)
                          ? 2
                          : 1;
      uint32_t reg = registers[kind];
      registers[kind] += b.count;
      if (api == BACKEND_API_VULKAN)
        reg = b.binding;
      auto &offset = b.type == BINDING_SAMPLER ? sampler_offset : resource_offset;
      result.push_back({b, group, reg, offset});
      offset += b.count;
    }
  }
  return result;
}

bool ValidateBindingLayout(const BindingLayoutDesc &layout) {
  std::set<uint32_t> bindings;
  for (auto b : layout.bindings) {
    if (b.type < BINDING_UNIFORM_BUFFER || b.type > BINDING_TEXTURE3D || !b.count || !b.visibility ||
        (b.visibility & ~SHADER_VISIBILITY_ALL) || !bindings.insert(b.binding).second)
      return false;
    if ((b.type == BINDING_STRUCTURED_BUFFER || b.type == BINDING_RW_STRUCTURED_BUFFER) && !b.stride)
      return false;
  }
  return true;
}

bool SameBindingLayout(const BindingLayoutDesc &a, const BindingLayoutDesc &b) {
  if (a.bindings.size() != b.bindings.size())
    return false;
  for (auto x : a.bindings) {
    auto it = std::find_if(b.bindings.begin(), b.bindings.end(), [x](auto y) { return x.binding == y.binding; });
    if (it == b.bindings.end() || x.type != it->type || x.count != it->count || x.visibility != it->visibility ||
        ((x.type == BINDING_STRUCTURED_BUFFER || x.type == BINDING_RW_STRUCTURED_BUFFER) && x.stride != it->stride))
      return false;
  }
  return true;
}

}  // namespace grassland::rhi::backend
