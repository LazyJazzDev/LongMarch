#include "grassland/rhi/rhi_binding_group.h"

#include "grassland/rhi/backend/backend_binding_group.h"

namespace grassland::rhi {
bool IBindingGroup::BindResource(uint32_t binding, IBuffer *buffer) {
  return BindResource(binding, BufferView{buffer});
}

bool IBindingGroup::BindResource(uint32_t binding, const BufferView &buffer) {
  return BindResource(binding, std::vector<BufferView>{buffer});
}

bool IBindingGroup::BindResource(uint32_t binding, IImage *image) {
  return BindResource(binding, image, {});
}

bool IBindingGroup::BindResource(uint32_t binding, IImage *image, const ImageSubresourceRange &range) {
  size_t index;
  auto slot = backend::FindBinding(GetLayout(), binding, 0, 1, index);
  if (!slot || !backend::IsImageBinding(slot->type))
    return false;
  auto desc = backend::BindingViewDesc(slot->type);
  desc.range = range;
  ObjPtr<IImageView> view = CreateBindingView(image, desc);
  return view && BindResource(binding, view.Get());
}

bool IBindingGroup::BindResource(uint32_t binding, IImageView *view) {
  return BindResource(binding, std::vector<IImageView *>{view});
}

bool IBindingGroup::BindResource(uint32_t binding, const std::vector<IImage *> &images, uint32_t first_element) {
  size_t index;
  auto slot = backend::FindBinding(GetLayout(), binding, first_element, images.size(), index);
  if (!slot || !backend::IsImageBinding(slot->type))
    return false;
  const auto desc = backend::BindingViewDesc(slot->type);
  // Keep the entire batch alive until the update has been validated and published.
  std::vector<ObjPtr<IImageView>> owners;
  std::vector<IImageView *> views;
  owners.reserve(images.size());
  views.reserve(images.size());
  for (auto image : images) {
    owners.emplace_back(CreateBindingView(image, desc));
    if (!owners.back())
      return false;
    views.push_back(owners.back().Get());
  }
  return BindResource(binding, views, first_element);
}

bool IBindingGroup::BindResource(uint32_t binding, ISampler *sampler) {
  return BindResource(binding, std::vector<ISampler *>{sampler});
}

bool IBindingGroup::BindResource(uint32_t binding, const std::vector<IBuffer *> &buffers, uint32_t first_element) {
  std::vector<BufferView> views;
  views.reserve(buffers.size());
  for (auto buffer : buffers)
    views.push_back({buffer});
  return BindResource(binding, views, first_element);
}

bool IBindingGroup::BindResource(uint32_t binding, ITopLevelAccelerationStructure *structure) {
  return BindResource(binding, std::vector<ITopLevelAccelerationStructure *>{structure});
}

}  // namespace grassland::rhi
