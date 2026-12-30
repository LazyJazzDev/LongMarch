#include "grassland/rhi/backend/backend_image_state.h"

#include <algorithm>
#include <cassert>
#include <utility>

#if defined(LONGMARCH_D3D12_ENABLED)
#include "grassland/rhi/backend/d3d12/d3d12_image_state.h"
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_image_state.h"
#endif

namespace grassland::rhi::backend {
template <class State>
ImageStateTracker<State>::ImageStateTracker(uint32_t mips, uint32_t layers, uint32_t planes, const State &initial)
    : mips_(mips),
      layers_(layers),
      planes_(planes),
      uniform_(initial) {
  assert(mips && layers && planes);
}

template <class State>
ImageStateRange ImageStateTracker<State>::FullRange() const {
  return {0, mips_, 0, layers_, 0, planes_};
}

template <class State>
bool ImageStateTracker<State>::IsUniform() const {
  return rows_.empty();
}

template <class State>
bool ImageStateTracker<State>::IsDense(uint32_t mip, uint32_t plane) const {
  assert(mip < mips_ && plane < planes_);
  return !rows_.empty() && std::holds_alternative<Dense>(rows_[plane * mips_ + mip]);
}

template <class State>
size_t ImageStateTracker<State>::FindRun(const Runs &runs, uint32_t layer) {
  return std::upper_bound(runs.begin(), runs.end(), layer,
                          [](uint32_t index, const Run &run) { return index < run.end; }) -
         runs.begin();
}

template <class State>
const State &ImageStateTracker<State>::Get(uint32_t mip, uint32_t layer, uint32_t plane) const {
  assert(mip < mips_ && layer < layers_ && plane < planes_);
  if (rows_.empty())
    return uniform_;
  const auto &row = rows_[plane * mips_ + mip];
  if (const auto *state = std::get_if<State>(&row))
    return *state;
  if (const auto *runs = std::get_if<Runs>(&row))
    return (*runs)[FindRun(*runs, layer)].state;
  return std::get<Dense>(row).layers[layer];
}

// Count boundaries between rows that cannot be represented by a single state.
// A local change only affects the two neighboring boundaries.
template <class State>
uint32_t ImageStateTracker<State>::AdjacentBoundaries(size_t index) const {
  const auto *current = std::get_if<State>(&rows_[index]);
  auto differs = [&](size_t neighbor) {
    const auto *other = std::get_if<State>(&rows_[neighbor]);
    return !current || !other || !(*current == *other);
  };
  return (index > 0 && differs(index - 1)) + (index + 1 < rows_.size() && differs(index + 1));
}

template <class State>
void ImageStateTracker<State>::Update(const ImageStateRange &range, const UpdateCallback &callback) {
  assert(range.base_mip < mips_ && range.mip_count && range.mip_count <= mips_ - range.base_mip);
  assert(range.base_layer < layers_ && range.layer_count && range.layer_count <= layers_ - range.base_layer);
  assert(range.base_plane < planes_ && range.plane_count && range.plane_count <= planes_ - range.base_plane);

  // A range within a uniform image can always be emitted as one barrier, even
  // if the result needs to be split into multiple rows.
  const bool uniform = rows_.empty();
  State replacement = uniform_;
  if (uniform) {
    replacement = callback(range, uniform_);
    if (replacement == uniform_)
      return;
    if (range.mip_count == mips_ && range.layer_count == layers_ && range.plane_count == planes_) {
      uniform_ = replacement;
      return;
    }
    rows_.assign(mips_ * planes_, uniform_);
  }

  for (uint32_t plane = range.base_plane; plane < range.base_plane + range.plane_count; ++plane) {
    for (uint32_t mip = range.base_mip; mip < range.base_mip + range.mip_count; ++mip) {
      const ImageStateRange part{mip, 1, range.base_layer, range.layer_count, plane, 1};
      const size_t index = plane * mips_ + mip;
      auto &row = rows_[index];
      row_boundaries_ -= AdjacentBoundaries(index);
      if (auto *state = std::get_if<State>(&row)) {
        const auto next = uniform ? replacement : callback(part, *state);
        if (range.layer_count == layers_) {
          *state = next;
        } else if (!(next == *state)) {
          Runs runs;
          runs.reserve(3);
          if (range.base_layer)
            runs.push_back({range.base_layer, *state});
          runs.push_back({range.base_layer + range.layer_count, next});
          if (runs.back().end < layers_)
            runs.push_back({layers_, *state});
          row = std::move(runs);
          ExpandIfNeeded(row, std::get<Runs>(row));
        }
      } else if (auto *runs = std::get_if<Runs>(&row)) {
        UpdateRuns(row, *runs, part, callback);
      } else {
        UpdateDense(row, std::get<Dense>(row), part, callback);
      }
      row_boundaries_ += AdjacentBoundaries(index);
    }
  }
  if (!row_boundaries_ && std::holds_alternative<State>(rows_.front())) {
    uniform_ = std::get<State>(rows_.front());
    rows_.clear();
  }
}

template <class State>
void ImageStateTracker<State>::UpdateRuns(Row &row, Runs &runs, ImageStateRange range, const UpdateCallback &callback) {
  const uint32_t end = range.base_layer + range.layer_count;
  const size_t first = FindRun(runs, range.base_layer);
  size_t cursor = first;
  bool changed = false;
  while (range.base_layer < end) {
    const uint32_t stop = std::min(end, runs[cursor].end);
    range.layer_count = stop - range.base_layer;
    const State next = callback(range, runs[cursor].state);
    if (!(next == runs[cursor].state)) {
      changed = true;
      // Only the first and last runs can need splitting. Leave an unchanged
      // subrange intact so repeated sampling does not allocate or move data.
      if ((cursor ? runs[cursor - 1].end : 0) < range.base_layer) {
        runs.insert(runs.begin() + cursor, Run{range.base_layer, runs[cursor].state});
        ++cursor;
      }
      if (stop < runs[cursor].end)
        runs.insert(runs.begin() + cursor, Run{stop, next});
      else
        runs[cursor].state = next;
    }
    range.base_layer = stop;
    ++cursor;
  }
  if (!changed)
    return;

  // Coalesce the changed span and the immediately adjacent runs.
  size_t last = first ? first - 1 : 0;
  const size_t limit = std::min(cursor + 1, runs.size());
  for (size_t i = last + 1; i < limit; ++i) {
    if (runs[last].state == runs[i].state)
      runs[last].end = runs[i].end;
    else
      runs[++last] = runs[i];
  }
  runs.erase(runs.begin() + last + 1, runs.begin() + limit);
  if (runs.size() == 1) {
    // Copy before replacing the variant destroys the range storage.
    const State single = runs.front().state;
    row = single;
  } else {
    ExpandIfNeeded(row, runs);
  }
}

template <class State>
void ImageStateTracker<State>::ExpandIfNeeded(Row &row, const Runs &runs) {
  // Leave room for vector growth and switch before insertions have to shift
  // more bytes than half a dense row. Shrink at a lower threshold below.
  if (runs.size() * sizeof(Run) * 2 < layers_ * sizeof(State))
    return;
  Dense dense{{}, static_cast<uint32_t>(runs.size() - 1)};
  dense.layers.reserve(layers_);
  for (const auto &run : runs)
    dense.layers.insert(dense.layers.end(), run.end - dense.layers.size(), run.state);
  row = std::move(dense);
}

template <class State>
void ImageStateTracker<State>::UpdateDense(Row &row,
                                           Dense &dense,
                                           ImageStateRange range,
                                           const UpdateCallback &callback) {
  auto &states = dense.layers;
  const uint32_t end = range.base_layer + range.layer_count;
  for (uint32_t first = range.base_layer; first < end;) {
    uint32_t stop = first + 1;
    while (stop < end && states[first] == states[stop])
      ++stop;
    range.base_layer = first;
    range.layer_count = stop - first;
    const auto next = callback(range, states[first]);
    if (!(next == states[first])) {
      // The inside of the span stays uniform. Only its edges can change the
      // number of runs, so a random single-layer update remains O(1).
      auto adjust = [&](const State &neighbor) {
        if (neighbor == states[first])
          ++dense.boundaries;
        if (neighbor == next)
          --dense.boundaries;
      };
      if (first)
        adjust(states[first - 1]);
      if (stop < layers_)
        adjust(states[stop]);
      std::fill(states.begin() + first, states.begin() + stop, next);
    }
    first = stop;
  }
  if (!dense.boundaries) {
    const State single = states.front();
    row = single;
  } else if ((dense.boundaries + 1) * sizeof(Run) * 4 < layers_ * sizeof(State)) {
    Runs runs;
    runs.reserve(dense.boundaries + 1);
    for (uint32_t i = 1; i < layers_; ++i)
      if (!(states[i - 1] == states[i]))
        runs.push_back({i, states[i - 1]});
    runs.push_back({layers_, states.back()});
    row = std::move(runs);
  }
}

template class ImageStateTracker<uint32_t>;
#if defined(LONGMARCH_D3D12_ENABLED)
template class ImageStateTracker<d3d12::D3D12ImageState>;
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
template class ImageStateTracker<vulkan::VulkanImageState>;
#endif
}  // namespace grassland::rhi::backend
