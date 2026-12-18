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
bool IsStorageImageBinding(BindingType type) {
  return type == BINDING_RW_TEXTURE2D || type == BINDING_RW_TEXTURE2DARRAY || type == BINDING_RW_TEXTURE3D;
}

bool WritableBinding(BindingType type) {
  return type == BINDING_RW_STRUCTURED_BUFFER || type == BINDING_RW_BYTE_ADDRESS_BUFFER || IsStorageImageBinding(type);
}

bool IsImageBinding(BindingType type) {
  return type == BINDING_TEXTURE2D || type == BINDING_RW_TEXTURE2D ||
         (type >= BINDING_TEXTURECUBE && type <= BINDING_RW_TEXTURE3D);
}

namespace {
bool NormalizeRange(ImageView &view, const ImageDesc &desc, bool sampled) {
  const uint32_t layers = desc.type == IMAGE_TYPE_3D ? 1 : desc.depth_or_layers;
  if (view.base_mip >= desc.mip_levels || view.base_layer >= layers)
    return false;
  if (!view.mip_count)
    view.mip_count = sampled ? desc.mip_levels - view.base_mip : 1;
  if (!view.layer_count)
    view.layer_count = layers - view.base_layer;
  return view.mip_count <= desc.mip_levels - view.base_mip && view.layer_count <= layers - view.base_layer;
}
}  // namespace

bool NormalizeClearView(ImageView &view) {
  if (!view.image || !view.image->IsValid())
    return false;
  const auto &desc = view.image->GetDesc();
  return NormalizeRange(view, desc, false) && (!IsDepthFormat(desc.format) || (!view.base_mip && view.mip_count == 1));
}

bool NormalizeImageViews(std::vector<ImageView> &views, BindingType type) {
  if (!IsImageBinding(type))
    return false;
  const bool storage = IsStorageImageBinding(type);
  const bool volume = type == BINDING_TEXTURE3D || type == BINDING_RW_TEXTURE3D;
  for (auto &view : views) {
    if (!view.image || !view.image->IsValid())
      return false;
    const auto &desc = view.image->GetDesc();
    if ((desc.type == IMAGE_TYPE_3D) != volume || !NormalizeRange(view, desc, !storage) ||
        (storage && view.mip_count != 1) ||
        (IsDepthFormat(desc.format) && (storage || desc.format != IMAGE_FORMAT_D32_SFLOAT)))
      return false;
    if ((type == BINDING_TEXTURE2D || type == BINDING_RW_TEXTURE2D) && desc.depth_or_layers != 1)
      return false;
    // A D3D12 TextureCube SRV has no first-face offset. Use a cube array for a later group of faces.
    if (type == BINDING_TEXTURECUBE && (desc.width != desc.height || view.base_layer || view.layer_count != 6))
      return false;
    if (type == BINDING_TEXTURECUBEARRAY && (desc.width != desc.height || view.layer_count % 6))
      return false;
  }
  return true;
}

bool ValidateRendering(const RenderingInfo &info, uint32_t &width, uint32_t &height) {
  const auto &colors = info.color_attachments;
  const auto &ds = info.depth_stencil;
  if (colors.size() > 8 || (colors.empty() && !ds.image))
    return false;
  auto valid_ops = [](AttachmentLoadOp load, AttachmentStoreOp store) {
    return load >= ATTACHMENT_LOAD_OP_LOAD && load <= ATTACHMENT_LOAD_OP_DISCARD &&
           store >= ATTACHMENT_STORE_OP_STORE && store <= ATTACHMENT_STORE_OP_DISCARD;
  };
  width = height = 0;
  auto match_extent = [&](const ImageDesc &level) {
    if (width)
      return width == level.width && height == level.height;
    width = level.width;
    height = level.height;
    return true;
  };
  for (size_t i = 0; i < colors.size(); ++i) {
    const auto &color = colors[i];
    auto image = color.color_attachment;
    if (!image || !image->IsValid() || !valid_ops(color.load_op, color.store_op))
      return false;
    const auto &desc = image->GetDesc();
    ImageDesc level;
    if (desc.type == IMAGE_TYPE_3D || !IsColorFormat(desc.format) || color.slice >= desc.depth_or_layers ||
        !ImageMipDesc(desc, color.mip_level, level) || !match_extent(level))
      return false;
    for (size_t j = 0; j < i; ++j)
      if (colors[j].color_attachment == image && colors[j].mip_level == color.mip_level &&
          colors[j].slice == color.slice)
        return false;
  }
  if (!ds.image)
    return true;
  if (!ds.image->IsValid() || !valid_ops(ds.depth_load_op, ds.depth_store_op) ||
      !valid_ops(ds.stencil_load_op, ds.stencil_store_op) || !(ds.clear_value.depth >= 0 && ds.clear_value.depth <= 1))
    return false;
  const auto &desc = ds.image->GetDesc();
  return IsDepthFormat(desc.format) && match_extent(desc);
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
                      : WritableBinding(b.type)        ? 2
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
    if (b.type < BINDING_UNIFORM_BUFFER || b.type > BINDING_RW_TEXTURE3D || !b.count || !b.visibility ||
        (b.visibility & ~SHADER_VISIBILITY_ALL) || !bindings.insert(b.binding).second)
      return false;
    if ((b.type == BINDING_STRUCTURED_BUFFER || b.type == BINDING_RW_STRUCTURED_BUFFER) && !b.stride)
      return false;
  }
  return true;
}

const BindingDesc *FindBinding(const BindingLayoutDesc &layout,
                               uint32_t binding,
                               uint32_t first,
                               size_t count,
                               size_t &index) {
  for (index = 0; index < layout.bindings.size(); ++index) {
    const auto &desc = layout.bindings[index];
    if (desc.binding == binding)
      return count && first < desc.count && count <= desc.count - first ? &desc : nullptr;
  }
  return nullptr;
}

bool IsBindingComplete(const std::vector<std::vector<ObjectPtr<IObject>>> &references) {
  for (const auto &binding : references)
    for (const auto &resource : binding)
      if (!resource)
        return false;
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
