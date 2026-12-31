#include "grassland/rhi/backend/backend_image_state.h"

#include <cassert>

#include "grassland/rhi/backend/backend_resource_state.h"

namespace grassland::rhi::backend {
template <class State>
ImageStateTracker<State>::ImageStateTracker(uint32_t mips, uint32_t layers, uint32_t planes, const State &initial)
    : full_{0, mips, 0, layers, 0, planes},
      states_(mips * planes, initial) {
  assert(mips && layers == 1 && planes);
}

template <class State>
ImageStateRange ImageStateTracker<State>::FullRange() const {
  return full_;
}

template <class State>
const State &ImageStateTracker<State>::Get(uint32_t mip, uint32_t layer, uint32_t plane) const {
  assert(mip < full_.mip_count && layer == 0 && plane < full_.plane_count);
  return states_[plane * full_.mip_count + mip];
}

template <class State>
void ImageStateTracker<State>::Update(const ImageStateRange &range, const UpdateCallback &callback) {
  assert(range.base_mip < full_.mip_count && range.mip_count && range.mip_count <= full_.mip_count - range.base_mip);
  assert(range.base_plane < full_.plane_count && range.plane_count &&
         range.plane_count <= full_.plane_count - range.base_plane);
  assert(!range.base_layer && range.layer_count == 1);
  for (uint32_t plane = range.base_plane; plane < range.base_plane + range.plane_count; ++plane) {
    for (uint32_t mip = range.base_mip; mip < range.base_mip + range.mip_count; ++mip) {
      auto &state = states_[plane * full_.mip_count + mip];
      state = callback({mip, 1, 0, 1, plane, 1}, state);
    }
  }
}

template class ImageStateTracker<ImageState>;
}  // namespace grassland::rhi::backend
