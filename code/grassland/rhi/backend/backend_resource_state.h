#pragma once

#include "grassland/rhi/backend/backend_image_state.h"

namespace grassland::rhi::backend {
// Stages and accesses are backend masks. Only the adapter interprets their
// individual bits. Ordered writes are implicitly ordered for an identical scope.
enum class AccessKind : uint8_t { Read, Write, OrderedWrite };

struct ResourceAccess {
  uint32_t stages{}, access{};
  AccessKind kind{AccessKind::Read};
  bool operator==(const ResourceAccess &other) const;
};

// Update a buffer or an unchanged image layout. Returns true if a dependency
// must be emitted. The caller supplies the native scopes to the barrier.
bool TransitionAccess(ResourceAccess &current, const ResourceAccess &next);

struct ImageState {
  uint32_t layout{};
  ResourceAccess scope{};
  // A full XY upload covers one slice within the shared layout of a 3D mip.
  uint32_t last_upload_z{UINT32_MAX};
  bool operator==(const ImageState &other) const;
};

struct ImageBarrier {
  ImageStateRange range;
  ImageState before, after;
};

class TrackedImage {
 public:
  using Emit = std::function<void(const ImageBarrier &)>;

  TrackedImage(uint32_t mips, uint32_t layers, uint32_t planes, const ImageState &initial);
  ImageStateRange FullRange() const;
  // A rendering scope can record accesses after an external dependency but
  // cannot issue layout transitions while the scope is active.
  bool Transition(const ImageStateRange &range,
                  const ImageState &next,
                  const Emit &emit,
                  bool inside_rendering = false,
                  uint32_t initialized_planes = 0);
  void Restore(const Emit &emit);
  void RestoreMatching(const ImageState &target, bool (*matches)(uint32_t layout), const Emit &emit);
  bool FullyInitialized() const;

 private:
  ImageStateTracker<ImageState> states_;
  ImageState initial_;
  uint32_t initialized_{};
  bool restore_{};
};
}  // namespace grassland::rhi::backend
