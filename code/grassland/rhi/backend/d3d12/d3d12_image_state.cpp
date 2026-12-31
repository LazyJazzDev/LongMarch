#include "grassland/rhi/backend/d3d12/d3d12_image_state.h"

namespace grassland::rhi::backend::d3d12 {
namespace {
D3D12_BARRIER_LAYOUT Layout(D3D12_BARRIER_ACCESS access) {
  switch (access) {
    case D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE:
      return D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
    case D3D12_BARRIER_ACCESS_RENDER_TARGET:
      return D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    case D3D12_BARRIER_ACCESS_UNORDERED_ACCESS:
      return D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    default:
      return D3D12_BARRIER_LAYOUT_COMMON;
  }
}

uint32_t PlaneCount(DXGI_FORMAT format) {
  return format == DXGI_FORMAT_D24_UNORM_S8_UINT || format == DXGI_FORMAT_R24G8_TYPELESS ? 2 : 1;
}

D3D12_TEXTURE_BARRIER MakeBarrier(ID3D12Resource *resource,
                                  const D3D12_BARRIER_SUBRESOURCE_RANGE &range,
                                  D3D12_BARRIER_ACCESS before,
                                  D3D12_BARRIER_ACCESS after) {
  D3D12_TEXTURE_BARRIER barrier{};
  barrier.SyncBefore = barrier.SyncAfter = D3D12_BARRIER_SYNC_ALL;
  barrier.AccessBefore = before;
  barrier.AccessAfter = after;
  barrier.LayoutBefore = Layout(before);
  barrier.LayoutAfter = Layout(after);
  barrier.pResource = resource;
  barrier.Subresources = range;
  return barrier;
}

void Append(std::vector<D3D12_TEXTURE_BARRIER> &barriers, const D3D12_TEXTURE_BARRIER &barrier) {
  if (!barriers.empty()) {
    auto &previous = barriers.back();
    auto &a = previous.Subresources;
    const auto &b = barrier.Subresources;
    if (previous.pResource == barrier.pResource && previous.AccessBefore == barrier.AccessBefore &&
        previous.AccessAfter == barrier.AccessAfter &&
        a.IndexOrFirstMipLevel + a.NumMipLevels == b.IndexOrFirstMipLevel) {
      a.NumMipLevels += b.NumMipLevels;
      return;
    }
  }
  barriers.push_back(barrier);
}
}  // namespace

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource) : D3D12TrackedImage(resource, resource->GetDesc()) {
}

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource, const D3D12_RESOURCE_DESC &desc)
    : resource_(resource),
      states_(desc.MipLevels, D3D12_BARRIER_ACCESS_COMMON),
      planes_(PlaneCount(desc.Format)) {
}

bool D3D12TrackedImage::Transition(uint32_t first_mip,
                                   uint32_t mip_count,
                                   D3D12_BARRIER_ACCESS access,
                                   uint32_t initialized_planes,
                                   std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  if (first_mip >= states_.size() || mip_count > states_.size() - first_mip)
    return false;
  if (!mip_count)
    mip_count = static_cast<uint32_t>(states_.size()) - first_mip;
  restore_ |= Layout(access) != D3D12_BARRIER_LAYOUT_COMMON;
  const auto plane_mask = (1u << planes_) - 1;
  // A write followed by either read must be visible to both. A later switch
  // between sampling and copying can then reuse the same access scope.
  const auto reads = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE;
  const auto next = (access & reads) ? reads : access;
  for (uint32_t mip = first_mip; mip < first_mip + mip_count; ++mip) {
    const auto before = states_[mip];
    states_[mip] = next;
    // COMMON marks an untouched mip. Only complete first overwrites of all
    // planes can satisfy the image's metadata initialization requirement.
    if (before == D3D12_BARRIER_ACCESS_COMMON) {
      if ((initialized_planes & plane_mask) == plane_mask)
        ++initialized_mips_;
      if (next == reads || next == D3D12_BARRIER_ACCESS_COPY_DEST)
        continue;
    }
    // Repeated UAV accesses and copies to the same mip still need ordering.
    if (before == next && (next == reads || next == D3D12_BARRIER_ACCESS_RENDER_TARGET))
      continue;
    Append(barriers, MakeBarrier(resource_, {mip, 1, 0, 1, 0, planes_}, before, next));
  }
  return true;
}

void D3D12TrackedImage::Restore(std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  if (!restore_)
    return;
  // Access scopes end at ExecuteCommandLists. Only persistent layout changes need a transition.
  for (uint32_t mip = 0; mip < states_.size(); ++mip) {
    if (Layout(states_[mip]) != D3D12_BARRIER_LAYOUT_COMMON)
      Append(barriers, MakeBarrier(resource_, {mip, 1, 0, 1, 0, planes_}, states_[mip], D3D12_BARRIER_ACCESS_COMMON));
  }
  restore_ = false;
}

bool D3D12TrackedImage::FullyInitialized() const {
  return initialized_mips_ == states_.size();
}

void EmitTextureBarriers(ID3D12GraphicsCommandList7 *list, std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  if (barriers.empty())
    return;
  D3D12_BARRIER_GROUP group{};
  group.Type = D3D12_BARRIER_TYPE_TEXTURE;
  group.NumBarriers = static_cast<UINT>(barriers.size());
  group.pTextureBarriers = barriers.data();
  list->Barrier(1, &group);
  barriers.clear();
}

void InitializeImageMetadata(ID3D12GraphicsCommandList7 *list, ID3D12Resource *resource) {
  const auto desc = resource->GetDesc();
  const auto access = list->GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                      : (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
                          ? D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE
                          : D3D12_BARRIER_ACCESS_RENDER_TARGET;
  const D3D12_BARRIER_SUBRESOURCE_RANGE all{0, desc.MipLevels, 0, 1, 0, PlaneCount(desc.Format)};
  auto barrier = MakeBarrier(resource, all, D3D12_BARRIER_ACCESS_NO_ACCESS, access);
  barrier.SyncBefore = D3D12_BARRIER_SYNC_NONE;
  barrier.LayoutBefore = D3D12_BARRIER_LAYOUT_UNDEFINED;
  D3D12_BARRIER_GROUP group{};
  group.Type = D3D12_BARRIER_TYPE_TEXTURE;
  group.NumBarriers = 1;
  group.pTextureBarriers = &barrier;
  list->Barrier(1, &group);
  // An explicit discard also initializes placed targets on runtimes where a
  // discard-only texture barrier does not satisfy first-use validation.
  list->DiscardResource(resource, nullptr);
  barrier = MakeBarrier(resource, all, access, D3D12_BARRIER_ACCESS_COMMON);
  list->Barrier(1, &group);
}
}  // namespace grassland::rhi::backend::d3d12
