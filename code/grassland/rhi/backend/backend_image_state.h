#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace grassland::rhi::backend {
// Native subresource coordinates. Counts are resolved and nonzero. A volume
// has one layer per mip regardless of the number of Z slices.
struct ImageStateRange {
  uint32_t base_mip{}, mip_count{}, base_layer{}, layer_count{}, base_plane{}, plane_count{1};
};

template <class State>
class ImageStateTracker {
 public:
  using UpdateCallback = std::function<State(const ImageStateRange &, const State &)>;

  ImageStateTracker(uint32_t mips, uint32_t layers, uint32_t planes, const State &initial);

  ImageStateRange FullRange() const;
  const State &Get(uint32_t mip, uint32_t layer, uint32_t plane = 0) const;
  // Visit each part of the request exactly once with its previous state.
  // The callback returns the replacement state for the entire part.
  void Update(const ImageStateRange &range, const UpdateCallback &callback);

 private:
  ImageStateRange full_;
  std::vector<State> states_;
};
}  // namespace grassland::rhi::backend
