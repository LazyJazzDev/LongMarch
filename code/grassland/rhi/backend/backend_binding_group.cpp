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
  return type >= BINDING_RW_TEXTURE2D && type <= BINDING_RW_TEXTURE3D;
}

bool WritableBinding(BindingType type) {
  return type == BINDING_RW_STRUCTURED_BUFFER || type == BINDING_RW_BYTE_ADDRESS_BUFFER || IsStorageImageBinding(type);
}

bool IsImageBinding(BindingType type) {
  return type >= BINDING_TEXTURE2D && type <= BINDING_RW_TEXTURE3D;
}

namespace {
template <typename Range>
bool NormalizeRange(Range &view, const ImageDesc &desc, bool sampled) {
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

bool NormalizeImageView(IImage *image, ImageViewDesc &desc) {
  if (!image || !image->IsValid())
    return false;
  const auto &source = image->GetDesc();
  const auto &range = desc.range;
  const bool depth = IsDepthFormat(source.format);
  const bool sampled = desc.usage == IMAGE_VIEW_USAGE_SAMPLED;
  if (!NormalizeRange(desc.range, source, sampled) || (!sampled && range.mip_count != 1))
    return false;
  switch (desc.usage) {
    case IMAGE_VIEW_USAGE_COLOR_ATTACHMENT:
      return desc.type == IMAGE_VIEW_TYPE_2D && source.type == IMAGE_TYPE_2D && range.layer_count == 1 &&
             IsColorFormat(source.format);
    case IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT:
      return desc.type == IMAGE_VIEW_TYPE_2D && depth && !range.base_mip && IsSingleLayer2D(source);
    case IMAGE_VIEW_USAGE_STORAGE:
      if (depth)
        return false;
      break;
    case IMAGE_VIEW_USAGE_SAMPLED:
      if (depth && source.format != IMAGE_FORMAT_D32_SFLOAT)
        return false;
      break;
    default:
      return false;
  }
  if (source.type == IMAGE_TYPE_3D)
    return desc.type == IMAGE_VIEW_TYPE_3D;
  switch (desc.type) {
    case IMAGE_VIEW_TYPE_2D:
      return range.layer_count == 1;
    case IMAGE_VIEW_TYPE_2D_ARRAY:
      return true;
    case IMAGE_VIEW_TYPE_CUBE:
    case IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return sampled && source.width == source.height &&
             (desc.type == IMAGE_VIEW_TYPE_CUBE ? range.layer_count == 6 : range.layer_count % 6 == 0);
    default:
      return false;
  }
}

ImageViewDesc BindingViewDesc(BindingType type) {
  ImageViewDesc desc;
  if (IsStorageImageBinding(type))
    desc.usage = IMAGE_VIEW_USAGE_STORAGE;
  switch (type) {
    case BINDING_TEXTURE2DARRAY:
    case BINDING_RW_TEXTURE2DARRAY:
      desc.type = IMAGE_VIEW_TYPE_2D_ARRAY;
      break;
    case BINDING_TEXTURE3D:
    case BINDING_RW_TEXTURE3D:
      desc.type = IMAGE_VIEW_TYPE_3D;
      break;
    case BINDING_TEXTURECUBE:
      desc.type = IMAGE_VIEW_TYPE_CUBE;
      break;
    case BINDING_TEXTURECUBEARRAY:
      desc.type = IMAGE_VIEW_TYPE_CUBE_ARRAY;
      break;
    default:
      break;
  }
  return desc;
}

namespace {
ImageView BindingRange(IImage *image, const ImageSubresourceRange &range) {
  return {image, range.base_mip, range.mip_count, range.base_layer, range.layer_count};
}
}  // namespace

std::vector<ImageBinding> ResolveImageBindings(const std::vector<ImageView> &images, BindingType type) {
  if (!IsImageBinding(type))
    return {};
  auto desc = BindingViewDesc(type);
  std::vector<ImageBinding> result;
  result.reserve(images.size());
  for (const auto &view : images) {
    desc.range = {view.base_mip, view.mip_count, view.base_layer, view.layer_count};
    if (!NormalizeImageView(view.image, desc))
      return {};
    result.push_back({BindingRange(view.image, desc.range), {}});
  }
  return result;
}

std::vector<ImageBinding> ResolveImageBindings(const std::vector<IImageView *> &views, BindingType type) {
  if (!IsImageBinding(type))
    return {};
  const auto required = BindingViewDesc(type);
  std::vector<ImageBinding> result;
  result.reserve(views.size());
  for (auto view : views) {
    if (!view || view->GetDesc().type != required.type || view->GetDesc().usage != required.usage)
      return {};
    result.push_back({BindingRange(view->BorrowedImage(), view->GetDesc().range), ObjectPtr<IImageView>::Retain(view)});
  }
  return result;
}

namespace {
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

}  // namespace

const RenderingInfo *ResolveRendering(const RenderingInfo &input,
                                      RenderingInfo &storage,
                                      uint32_t &width,
                                      uint32_t &height) {
  const auto &colors = input.color_attachments;
  if (colors.size() > 8)
    return nullptr;
  if (!input.depth_stencil.view && std::none_of(colors.begin(), colors.end(), [](const auto &a) { return a.view; }))
    return ValidateRendering(input, width, height) ? &input : nullptr;
  storage = input;
  for (auto &color : storage.color_attachments) {
    if (!color.view)
      continue;
    const auto &desc = color.view->GetDesc();
    if (color.color_attachment || color.mip_level || color.slice || desc.usage != IMAGE_VIEW_USAGE_COLOR_ATTACHMENT)
      return nullptr;
    color.color_attachment = color.view->BorrowedImage();
    color.mip_level = desc.range.base_mip;
    color.slice = desc.range.base_layer;
  }
  auto &depth = storage.depth_stencil;
  if (depth.view) {
    if (depth.image || depth.view->GetDesc().usage != IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT)
      return nullptr;
    depth.image = depth.view->BorrowedImage();
    if (!depth.image)
      return nullptr;
  }
  return ValidateRendering(storage, width, height) ? &storage : nullptr;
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
    if (b.type < BINDING_UNIFORM_BUFFER || b.type > BINDING_ACCELERATION_STRUCTURE || !b.count || !b.visibility ||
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

// The validated update can swap two objects whose only owners are the old slots.
// Acquire the entire range before replacing any slot, without a temporary allocation.
template <typename T>
void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &slots, uint32_t first, const std::vector<T> &values) {
  const auto resource = [](const T &value) -> IObject * {
    if constexpr (std::is_same_v<T, ImageBinding>)
      return value.object ? static_cast<IObject *>(value.object.Get()) : static_cast<IObject *>(value.image);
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

template void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &, uint32_t, const std::vector<BufferView> &);
template void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &, uint32_t, const std::vector<ImageBinding> &);
template void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &, uint32_t, const std::vector<ISampler *> &);
template void UpdateBindingReferences(std::vector<ObjectPtr<IObject>> &,
                                      uint32_t,
                                      const std::vector<ITopLevelAccelerationStructure *> &);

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
