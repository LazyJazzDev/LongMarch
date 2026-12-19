#include "grassland/rhi/backend/metal/metal_binding_group.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/backend_sampler.h"
#include "grassland/rhi/backend/backend_shader_cache.h"
#include "grassland/rhi/backend/metal/metal_acceleration_structure.h"
#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_image_view.h"
#include "grassland/rhi/backend/metal/metal_sampler.h"
#include "grassland/rhi/rhi_acceleration_structure.h"
#include "grassland/rhi/rhi_buffer.h"
#include "grassland/rhi/rhi_device.h"
#include "grassland/rhi/rhi_image.h"

namespace grassland::rhi::backend::metal {
bool ValidateMetalBindingLayout(MTL::Device *device, const BindingLayoutDesc &layout) {
  if (!ValidateBindingLayout(layout))
    return false;
  // Include the trailing size buffer in the allocation and Tier 1 limits.
  uint64_t samplers = 0, buffers = 1, textures = 0;
  for (const auto &b : layout.bindings) {
    if (b.type == BINDING_ACCELERATION_STRUCTURE && !device->supportsRaytracing())
      return false;
    if (b.type == BINDING_TEXTURECUBEARRAY && !SupportsCubeArray(device))
      return false;
    if (IsStorageImageBinding(b.type) && !SupportsWritableTextures(device)) {
      ReportError(-1, "Writable textures in Metal argument buffers require Tier 2.");
      return false;
    }
    if (b.type == BINDING_SAMPLER)
      samplers += b.count;
    else if (IsImageBinding(b.type))
      textures += b.count;
    else
      buffers += b.count;
  }
  const uint64_t count = samplers + buffers + textures;
  if (count > UINT32_MAX || count * sizeof(uint64_t) > device->maxBufferLength())
    return false;
  if (device->argumentBuffersSupport() == MTL::ArgumentBuffersTier1 &&
      (buffers > 31 || textures > 31 || samplers > 16)) {
    ReportError(-1, "Binding layout exceeds Metal Tier 1 argument-buffer limits");
    return false;
  }
  return samplers <= device->maxArgumentBufferSamplerCount();
}

MetalBindingVersionImpl::MetalBindingVersionImpl(IMetalDevice *device, const BindingLayoutDesc &layout)
    : device_(device),
      discrete_storage_(GetShaderCacheSettings().ios),
      layout_(layout) {
  std::sort(layout_.bindings.begin(), layout_.bindings.end(), [](auto a, auto b) { return a.binding < b.binding; });
  offsets_.resize(layout_.bindings.size());
  references_.resize(layout_.bindings.size());
  native_views_.resize(layout_.bindings.size());
}

MetalBindingVersionImpl *MetalBindingVersionImpl::Create(IMetalDevice *device, const BindingLayoutDesc &layout) {
  if (!ValidateMetalBindingLayout(device->NativeDevice(), layout))
    return nullptr;

  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto result = std::unique_ptr<MetalBindingVersionImpl>(new MetalBindingVersionImpl(device, layout));
  std::vector<MTL::ArgumentDescriptor *> descriptors;
  descriptors.reserve(layout.bindings.size() + 1);
  uint32_t offset = 0;
  for (size_t i = 0; i < result->layout_.bindings.size(); ++i) {
    const auto &b = result->layout_.bindings[i];
    result->offsets_[i] = offset;
    result->references_[i].resize(b.count);
    auto d = MTL::ArgumentDescriptor::argumentDescriptor();
    d->setIndex(offset);
    d->setArrayLength(b.count);
    if (IsImageBinding(b.type)) {
      result->native_views_[i].resize(b.count);
      d->setDataType(MTL::DataTypeTexture);
      d->setTextureType(NativeTextureType(BindingViewDesc(b.type).type));
    } else {
      d->setDataType(b.type == BINDING_ACCELERATION_STRUCTURE ? MTL::DataTypeInstanceAccelerationStructure
                     : b.type == BINDING_SAMPLER              ? MTL::DataTypeSampler
                                                              : MTL::DataTypePointer);
    }
    // Preserve the argument ID for iOS layout padding without declaring a writable Tier 1 texture.
    const bool discrete = result->discrete_storage_ && IsStorageImageBinding(b.type);
    d->setAccess(WritableBinding(b.type) && !discrete ? MTL::ArgumentAccessReadWrite : MTL::ArgumentAccessReadOnly);
    descriptors.push_back(d);
    offset += b.count;
  }
  // SPIRV-Cross uses one size array per descriptor set for GetDimensions.
  auto sizes = MTL::ArgumentDescriptor::argumentDescriptor();
  sizes->setIndex(offset);
  sizes->setDataType(MTL::DataTypePointer);
  sizes->setAccess(MTL::ArgumentAccessReadOnly);
  descriptors.push_back(sizes);
  result->encoder_ = NS::TransferPtr(device->NativeDevice()->newArgumentEncoder(
      NS::Array::array(reinterpret_cast<const NS::Object *const *>(descriptors.data()), descriptors.size())));
  if (!result->encoder_)
    return nullptr;
  result->arguments_ = NS::TransferPtr(
      device->NativeDevice()->newBuffer(result->encoder_->encodedLength(), MTL::ResourceStorageModeShared));
  result->sizes_ = NS::TransferPtr(
      device->NativeDevice()->newBuffer(std::max(1u, offset) * sizeof(uint32_t), MTL::ResourceStorageModeShared));
  if (!result->arguments_ || !result->sizes_)
    return nullptr;
  std::memset(result->arguments_->contents(), 0, result->arguments_->length());
  std::memset(result->sizes_->contents(), 0, result->sizes_->length());
  result->encoder_->setArgumentBuffer(result->arguments_.get(), 0);
  result->encoder_->setBuffer(result->sizes_.get(), 0, offset);
  return result.release();
}

ObjectPtr<IMetalBindingVersion> MetalBindingVersionImpl::Clone() const {
  auto copy = ObjectPtr<MetalBindingVersionImpl>::Adopt(Create(device_, layout_));
  if (!copy)
    return {};
  copy->references_ = references_;
  copy->native_views_ = native_views_;
  std::memcpy(copy->arguments_->contents(), arguments_->contents(), arguments_->length());
  std::memcpy(copy->sizes_->contents(), sizes_->contents(), sizes_->length());
  const auto size_index = offsets_.empty() ? 0 : offsets_.back() + layout_.bindings.back().count;
  copy->encoder_->setBuffer(copy->sizes_.get(), 0, size_index);
  return ObjectPtr<IMetalBindingVersion>::Retain(copy.Get());
}

bool MetalBindingVersionImpl::Write(size_t b, uint32_t first, const std::vector<BufferView> &values) {
  for (auto v : values)
    if (v.offset % (layout_.bindings[b].type == BINDING_UNIFORM_BUFFER ? 256 : 4) || v.size > UINT32_MAX)
      return false;
  for (size_t i = 0; i < values.size(); ++i) {
    auto v = values[i];
    uint32_t index = offsets_[b] + first + i;
    encoder_->setBuffer(rhi::QueryInterfacePtr<IMetalBuffer>(v.buffer).Get()->NativeBuffer(), v.offset, index);
    static_cast<uint32_t *>(sizes_->contents())[index] = uint32_t(v.size);
  }
  UpdateBindingReferences(references_[b], first, values);
  return true;
}

bool MetalBindingVersionImpl::Write(size_t b, uint32_t first, const std::vector<ImageBinding> &values) {
  auto desc = BindingViewDesc(layout_.bindings[b].type);
  std::vector<NS::SharedPtr<MTL::Texture>> views;
  views.reserve(values.size());
  for (const auto &view : values) {
    if (view.object) {
      auto native = rhi::QueryInterfacePtr<IMetalImageView>(view.object.Get());
      if (!native || native->Owner() != device_)
        return false;
      views.push_back(NS::RetainPtr(native->NativeTexture()));
    } else {
      desc.range = {view.base_mip, view.mip_count, view.base_layer, view.layer_count};
      views.push_back(CreateMetalTextureView(device_, view.image, desc));
    }
    if (!views.back())
      return false;
  }
  const bool discrete = discrete_storage_ && desc.usage == IMAGE_VIEW_USAGE_STORAGE;
  for (size_t i = 0; i < values.size(); ++i) {
    if (!discrete)
      encoder_->setTexture(views[i].get(), offsets_[b] + first + i);
    native_views_[b][first + i] = std::move(views[i]);
  }
  UpdateBindingReferences(references_[b], first, values);
  return true;
}

bool MetalBindingVersionImpl::Write(size_t b, uint32_t first, const std::vector<ISampler *> &values) {
  for (size_t i = 0; i < values.size(); ++i)
    encoder_->setSamplerState(rhi::QueryInterfacePtr<IMetalSampler>(values[i]).Get()->NativeSampler(),
                              offsets_[b] + first + i);
  UpdateBindingReferences(references_[b], first, values);
  return true;
}

bool MetalBindingVersionImpl::Write(size_t b,
                                    uint32_t first,
                                    const std::vector<ITopLevelAccelerationStructure *> &values) {
  std::vector<MTL::AccelerationStructure *> handles;
  handles.reserve(values.size());
  for (auto value : values) {
    auto native = rhi::QueryInterfacePtr<IMetalTopLevelAccelerationStructure>(value).Get();
    if (!native || native->Owner() != device_)
      return false;
    handles.push_back(native->NativeStructure());
  }
  for (size_t i = 0; i < values.size(); ++i)
    encoder_->setAccelerationStructure(handles[i], offsets_[b] + first + i);
  UpdateBindingReferences(references_[b], first, values);
  return true;
}

#if !defined(NDEBUG)
IImage *BoundImage(IObject *reference) {
  if (auto view = rhi::QueryInterfacePtr<IImageView>(reference))
    return view->BorrowedImage();
  return rhi::QueryInterfacePtr<IImage>(reference).Get();
}

bool MetalBindingVersionImpl::UsesImageMip(IImage *image, uint32_t mip) const {
  for (size_t b = 0; b < native_views_.size(); ++b) {
    for (size_t i = 0; i < native_views_[b].size(); ++i) {
      if (BoundImage(references_[b][i].Get()) != image)
        continue;
      const auto &view = native_views_[b][i];
      const auto base = view->parentRelativeLevel();
      if (mip >= base && mip - base < view->mipmapLevelCount())
        return true;
    }
  }
  return false;
}
#endif

MTL::Resource *MetalBindingVersionImpl::BoundResource(size_t binding, size_t element) const {
  // Use the exact texture encoded in the argument buffer, including mip and layer restrictions.
  if (!native_views_[binding].empty())
    return native_views_[binding][element].get();
  auto resource = references_[binding][element].Get();
  if (layout_.bindings[binding].type == BINDING_ACCELERATION_STRUCTURE)
    return rhi::QueryInterfacePtr<IMetalTopLevelAccelerationStructure>(resource)->NativeStructure();
  return rhi::QueryInterfacePtr<IMetalBuffer>(resource)->NativeBuffer();
}

void MetalBindingVersionImpl::Bind(MTL::RenderCommandEncoder *encoder, uint32_t group) const {
  encoder->setVertexBuffer(arguments_.get(), 0, group);
  encoder->setFragmentBuffer(arguments_.get(), 0, group);
  encoder->useResource(sizes_.get(), MTL::ResourceUsageRead, MTL::RenderStageVertex | MTL::RenderStageFragment);
  for (size_t b = 0; b < layout_.bindings.size(); ++b) {
    const auto &desc = layout_.bindings[b];
    if (desc.type == BINDING_SAMPLER)
      continue;
    MTL::RenderStages stages = 0;
    if (desc.visibility & SHADER_VISIBILITY_VERTEX)
      stages |= MTL::RenderStageVertex;
    if (desc.visibility & SHADER_VISIBILITY_FRAGMENT)
      stages |= MTL::RenderStageFragment;
    if (!stages)
      continue;
    const bool writable = WritableBinding(desc.type);
    // SPIRV-Cross emits discrete writable textures only for our iOS target.
    if (writable && !native_views_[b].empty() && discrete_storage_) {
      for (uint32_t i = 0; i < desc.count; ++i) {
        auto texture = native_views_[b][i].get();
        if (stages & MTL::RenderStageVertex)
          encoder->setVertexTexture(texture, offsets_[b] + i);
        if (stages & MTL::RenderStageFragment)
          encoder->setFragmentTexture(texture, offsets_[b] + i);
      }
    }
    MTL::ResourceUsage usage = MTL::ResourceUsageRead;
    if (writable)
      usage |= MTL::ResourceUsageWrite;
    for (uint32_t i = 0; i < desc.count; ++i)
      encoder->useResource(BoundResource(b, i), usage, stages);
  }
}

void MetalBindingVersionImpl::Bind(MTL::ComputeCommandEncoder *encoder, uint32_t group) const {
  encoder->setBuffer(arguments_.get(), 0, group);
  encoder->useResource(sizes_.get(), MTL::ResourceUsageRead);
  for (size_t b = 0; b < layout_.bindings.size(); ++b) {
    const auto &desc = layout_.bindings[b];
    if (desc.type == BINDING_SAMPLER || !(desc.visibility & SHADER_VISIBILITY_COMPUTE))
      continue;
    const bool writable = WritableBinding(desc.type);
    if (writable && !native_views_[b].empty() && discrete_storage_) {
      for (uint32_t i = 0; i < desc.count; ++i)
        encoder->setTexture(native_views_[b][i].get(), offsets_[b] + i);
    }
    MTL::ResourceUsage usage = MTL::ResourceUsageRead;
    if (writable)
      usage |= MTL::ResourceUsageWrite;
    for (uint32_t i = 0; i < desc.count; ++i)
      encoder->useResource(BoundResource(b, i), usage);
  }
}

MetalBindingGroupImpl::MetalBindingGroupImpl(IMetalDevice *device, ObjectPtr<Version> version)
    : device_(device),
      layout_(version->GetLayout()),
      version_(std::move(version)) {
}

IBindingGroup *MetalBindingGroupImpl::Create(IMetalDevice *device, const BindingLayoutDesc &layout) {
  auto version = ObjectPtr<Version>::Adopt(Version::Create(device, layout));
  return version ? new MetalBindingGroupImpl(device, std::move(version)) : nullptr;
}

IMetalBindingVersion *IMetalBindingVersion::Create(IMetalDevice *device, const BindingLayoutDesc &layout) {
  return MetalBindingVersionImpl::Create(device, layout);
}

IBindingGroup *CreateMetalBindingGroup(IMetalDevice *device, const BindingLayoutDesc &layout) {
  return MetalBindingGroupImpl::Create(device, layout);
}

const BindingLayoutDesc &MetalBindingVersionImpl::GetLayout() const {
  return layout_;
}

const std::vector<std::vector<ObjectPtr<IObject>>> &MetalBindingVersionImpl::GetReferences() const {
  return references_;
}

bool MetalBindingVersionImpl::IsComplete() const {
  return IsBindingComplete(references_);
}

const BindingLayoutDesc &MetalBindingGroupImpl::GetLayout() const {
  return layout_;
}

IMetalDevice *MetalBindingGroupImpl::Owner() const {
  return device_;
}

IMetalBindingVersion *MetalBindingGroupImpl::CurrentVersion() const {
  return version_.Get();
}

bool MetalBindingGroupImpl::BindResource(uint32_t binding,
                                         const std::vector<BufferView> &buffers,
                                         uint32_t first_element) {
  size_t binding_index;
  const auto *desc = FindBinding(layout_, binding, first_element, buffers.size(), binding_index);
  if (!desc)
    return false;
  if (desc->type > BINDING_RW_BYTE_ADDRESS_BUFFER)
    return false;
  auto values = buffers;
  for (auto &view : values) {
#ifndef NDEBUG
    auto buffer = rhi::QueryInterfacePtr<IMetalBuffer>(view.buffer).Get();
    assert(!view.buffer || (buffer && buffer->Owner() == device_));
#endif
    if (!view.buffer || view.offset >= view.buffer->GetDesc().size)
      return false;
    if (!view.size)
      view.size = view.buffer->GetDesc().size - view.offset;
    if (view.size > view.buffer->GetDesc().size - view.offset)
      return false;
    if (desc->type == BINDING_STRUCTURED_BUFFER || desc->type == BINDING_RW_STRUCTURED_BUFFER) {
      if (view.offset % desc->stride || view.size % desc->stride)
        return false;
    } else if (desc->type == BINDING_BYTE_ADDRESS_BUFFER || desc->type == BINDING_RW_BYTE_ADDRESS_BUFFER) {
      if (view.offset % 4 || view.size % 4)
        return false;
    }
  }
  return WriteBinding(version_, binding_index, first_element, values);
}

bool MetalBindingGroupImpl::BindResource(uint32_t binding,
                                         const std::vector<ImageView> &images,
                                         uint32_t first_element) {
  size_t binding_index;
  const auto *desc = FindBinding(layout_, binding, first_element, images.size(), binding_index);
  if (!desc)
    return false;
  auto values = ResolveImageBindings(images, desc->type);
  return !values.empty() && WriteBinding(version_, binding_index, first_element, values);
}

bool MetalBindingGroupImpl::BindResource(uint32_t binding,
                                         const std::vector<IImageView *> &images,
                                         uint32_t first_element) {
  size_t binding_index;
  const auto *desc = FindBinding(layout_, binding, first_element, images.size(), binding_index);
  if (!desc)
    return false;
  auto values = ResolveImageBindings(images, desc->type);
  return !values.empty() && WriteBinding(version_, binding_index, first_element, values);
}

bool MetalBindingGroupImpl::BindResource(uint32_t binding,
                                         const std::vector<ISampler *> &samplers,
                                         uint32_t first_element) {
  size_t binding_index;
  const auto *desc = FindBinding(layout_, binding, first_element, samplers.size(), binding_index);
  if (!desc)
    return false;
  if (desc->type != BINDING_SAMPLER)
    return false;
  for (auto sampler : samplers) {
    auto native = rhi::QueryInterfacePtr<IMetalSampler>(sampler).Get();
    if (!native || native->DeviceIdentity() != device_)
      return false;
  }
  return WriteBinding(version_, binding_index, first_element, samplers);
}

bool MetalBindingGroupImpl::BindResource(uint32_t binding,
                                         const std::vector<ITopLevelAccelerationStructure *> &structures,
                                         uint32_t first_element) {
  size_t binding_index;
  auto desc = FindBinding(layout_, binding, first_element, structures.size(), binding_index);
  if (!desc || desc->type != BINDING_ACCELERATION_STRUCTURE)
    return false;
  for (auto structure : structures)
    if (!structure)
      return false;
  return WriteBinding(version_, binding_index, first_element, structures);
}
}  // namespace grassland::rhi::backend::metal
