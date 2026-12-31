#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <variant>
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
  bool IsUniform() const;
  bool IsDense(uint32_t mip, uint32_t plane = 0) const;

  // Visit each part of the request exactly once with its previous state.
  // The callback returns the replacement state for the entire part.
  void Update(const ImageStateRange &range, const UpdateCallback &callback);

 private:
  struct Run {
    uint32_t end;
    State state;
  };

  using Runs = std::vector<Run>;

  struct Dense {
    std::vector<State> layers;
    uint32_t boundaries;
  };

  using Row = std::variant<State, Runs, Dense>;

  static size_t FindRun(const Runs &runs, uint32_t layer);
  uint32_t AdjacentBoundaries(size_t index) const;
  void UpdateRuns(Row &row, Runs &runs, ImageStateRange range, const UpdateCallback &callback);
  void UpdateDense(Row &row, Dense &dense, ImageStateRange range, const UpdateCallback &callback);
  void ExpandIfNeeded(Row &row, const Runs &runs);

  uint32_t mips_, layers_, planes_;
  State uniform_;
  // Empty for a uniform image. Each row describes one (plane, mip).
  std::vector<Row> rows_;
  uint32_t row_boundaries_{};
};
}  // namespace grassland::rhi::backend
