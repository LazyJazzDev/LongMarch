#include "grassland/rhi/backend/backend_resource_state.h"

namespace grassland::rhi::backend {
namespace {
// A batch belongs to one image and one synchronization point. Never merge
// barriers across commands, or cover any intervening unrequested subresource.
class ImageBatch {
 public:
  explicit ImageBatch(const TrackedImage::Emit &emit) : emit_(emit) {
  }

  void Add(const ImageStateRange &range, const ImageState &before, const ImageState &after) {
    auto &prior = pending_.range;
    if (prior.mip_count && pending_.before == before && pending_.after == after) {
      const bool mips = prior.base_mip == range.base_mip && prior.mip_count == range.mip_count;
      const bool layers = prior.base_layer == range.base_layer && prior.layer_count == range.layer_count;
      const bool planes = prior.base_plane == range.base_plane && prior.plane_count == range.plane_count;
      if (layers && planes && prior.base_mip + prior.mip_count == range.base_mip) {
        prior.mip_count += range.mip_count;
        return;
      }
      if (mips && planes && prior.base_layer + prior.layer_count == range.base_layer) {
        prior.layer_count += range.layer_count;
        return;
      }
      if (mips && layers && prior.base_plane + prior.plane_count == range.base_plane) {
        prior.plane_count += range.plane_count;
        return;
      }
    }
    Flush();
    pending_ = {range, before, after};
  }

  void Flush() {
    if (pending_.range.mip_count)
      emit_(pending_);
    pending_ = {};
  }

 private:
  const TrackedImage::Emit &emit_;
  ImageBarrier pending_{};
};

ResourceAccess Combine(const ResourceAccess &a, const ResourceAccess &b) {
  return {a.stages | b.stages, a.access | b.access,
          a.kind == AccessKind::Read && b.kind == AccessKind::Read ? AccessKind::Read : AccessKind::Write};
}
}  // namespace

bool ResourceAccess::operator==(const ResourceAccess &other) const {
  return stages == other.stages && access == other.access && kind == other.kind;
}

bool TransitionAccess(ResourceAccess &current, const ResourceAccess &next) {
  if (!current.access) {
    current = next;
    return false;
  }
  if (current.kind == AccessKind::Read && next.kind == AccessKind::Read) {
    // Include earlier readers in a later write dependency. A newly introduced
    // read stage/access must also see writes previously published to fewer readers.
    const auto combined = Combine(current, next);
    if (combined == current)
      return false;
    current = combined;
    return true;
  }
  if (current.kind == AccessKind::OrderedWrite && current == next)
    return false;
  current = next;
  return true;
}

bool ImageState::operator==(const ImageState &other) const {
  return layout == other.layout && scope == other.scope && last_upload_z == other.last_upload_z;
}

TrackedImage::TrackedImage(uint32_t mips, uint32_t layers, uint32_t planes, const ImageState &initial)
    : states_(mips, layers, planes, initial),
      initial_(initial) {
}

ImageStateRange TrackedImage::FullRange() const {
  return states_.FullRange();
}

bool TrackedImage::Transition(const ImageStateRange &range,
                              const ImageState &next,
                              const Emit &emit,
                              bool inside_rendering,
                              uint32_t initialized_planes) {
  ImageBatch batch(emit);
  bool valid = true;
  restore_ |= next.layout != initial_.layout;
  states_.Update(range, [&](const ImageStateRange &part, const ImageState &before) {
    if (inside_rendering) {
      valid &= before.layout == next.layout;
      return ImageState{before.layout, Combine(before.scope, next.scope)};
    }
    if (initialized_planes && !before.scope.access)
      for (uint32_t p = part.base_plane; p < part.base_plane + part.plane_count; ++p)
        if (initialized_planes & (1u << p))
          initialized_ += part.mip_count * part.layer_count;
    if (before.layout != next.layout) {
      batch.Add(part, before, next);
      return next;
    }
    // Increasing uploads of complete planes cannot overlap. A rewind, a
    // repeated Z or an intervening access starts a new ordered sequence.
    if (next.last_upload_z != UINT32_MAX && next.last_upload_z > before.last_upload_z)
      return next;
    auto after = before;
    after.last_upload_z = next.last_upload_z;
    if (TransitionAccess(after.scope, next.scope))
      batch.Add(part, before, after);
    return after;
  });
  batch.Flush();
  return valid;
}

void TrackedImage::Restore(const Emit &emit) {
  if (!restore_)
    return;
  RestoreMatching(initial_, nullptr, emit);
  restore_ = false;
}

void TrackedImage::RestoreMatching(const ImageState &target, bool (*matches)(uint32_t), const Emit &emit) {
  ImageBatch batch(emit);
  states_.Update(FullRange(), [&](const ImageStateRange &part, const ImageState &before) {
    if (matches && !matches(before.layout))
      return before;
    if (before.layout != target.layout)
      batch.Add(part, before, target);
    return target;
  });
  batch.Flush();
}

bool TrackedImage::FullyInitialized() const {
  const auto range = FullRange();
  return initialized_ == range.mip_count * range.layer_count * range.plane_count;
}
}  // namespace grassland::rhi::backend
