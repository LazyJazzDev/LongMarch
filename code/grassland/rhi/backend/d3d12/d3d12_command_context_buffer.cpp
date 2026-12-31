#include "grassland/rhi/backend/d3d12/d3d12_command_context.h"

namespace grassland::rhi::backend::d3d12 {
void SynchronizeBuffer(ID3D12GraphicsCommandList7 *list,
                       ID3D12Resource *resource,
                       BufferScope before,
                       BufferScope after) {
  const D3D12_BUFFER_BARRIER barrier{before.sync, after.sync, before.access, after.access, resource, 0, UINT64_MAX};
  D3D12_BARRIER_GROUP group{};
  group.Type = D3D12_BARRIER_TYPE_BUFFER;
  group.NumBarriers = 1;
  group.pBufferBarriers = &barrier;
  list->Barrier(1, &group);
}

bool D3D12CommandContextImpl::TransitionResource(ID3D12Resource *resource,
                                                 D3D12_RESOURCE_STATES state,
                                                 D3D12_RESOURCE_STATES default_state) {
  if (default_state == D3D12_RESOURCE_STATE_GENERIC_READ) {
#if !defined(NDEBUG)
    if ((state & default_state) != state) {
      recording_failed_ = true;
      ReportError(-1, "Upload buffers only support GPU read usages.");
      return false;
    }
#endif
    return true;
  }

  auto scope = [&](D3D12_RESOURCE_STATES usage) -> BufferScope {
    if (usage == D3D12_RESOURCE_STATE_COPY_DEST)
      return {D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST};
    auto shading = D3D12_BARRIER_SYNC_ALL_SHADING;
    if (ray_list_)
      shading |= D3D12_BARRIER_SYNC_RAYTRACING;
    if (usage == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
      return {shading, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS};

    // Make writes visible to every later reader, including a second read of a different type.
    BufferScope reads{shading | D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_SHADER_RESOURCE |
                                                             D3D12_BARRIER_ACCESS_CONSTANT_BUFFER |
                                                             D3D12_BARRIER_ACCESS_COPY_SOURCE};
    if (!compute_queue_) {
      reads.sync |= D3D12_BARRIER_SYNC_INDEX_INPUT;
      reads.access |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_INDEX_BUFFER;
    }
    if (ray_list_)
      reads.sync |= D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
    return reads;
  };
  const auto next = scope(state);
  const auto writes = D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  const ResourceAccess requested{static_cast<uint32_t>(next.sync), static_cast<uint32_t>(next.access),
                                 (state & writes) ? AccessKind::Write : AccessKind::Read};
  auto &current = buffer_states_[resource];
  const auto before = current;
  if (!TransitionAccess(current, requested))
    return true;
  if (default_state == D3D12_RESOURCE_STATE_COPY_DEST) {
    // Readback heaps are fixed in COPY_DEST. A resource-specific enhanced barrier on
    // such a buffer triggers D3D12_MESSAGE_ID_BARRIER_INTEROP_INVALID_STATE. Restrict
    // the dependency to copy writes when a readback page is reused in this list.
    const D3D12_GLOBAL_BARRIER barrier{D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                                       D3D12_BARRIER_ACCESS_COPY_DEST};
    const D3D12_BARRIER_GROUP group{D3D12_BARRIER_TYPE_GLOBAL, 1, &barrier};
    enhanced_list_->Barrier(1, &group);
    return true;
  }
  SynchronizeBuffer(enhanced_list_.Get(), resource,
                    {static_cast<D3D12_BARRIER_SYNC>(before.stages), static_cast<D3D12_BARRIER_ACCESS>(before.access)},
                    next);
  return true;
}
}  // namespace grassland::rhi::backend::d3d12
