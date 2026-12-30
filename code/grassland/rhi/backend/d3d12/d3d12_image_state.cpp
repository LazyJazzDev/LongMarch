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

uint32_t Layers(const D3D12_RESOURCE_DESC &desc) {
  return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : desc.DepthOrArraySize;
}

uint32_t Count(const ImageStateRange &range) {
  return range.mip_count * range.layer_count * range.plane_count;
}

D3D12_TEXTURE_BARRIER MakeBarrier(ID3D12Resource *resource,
                                  const ImageStateRange &range,
                                  D3D12_BARRIER_ACCESS before,
                                  D3D12_BARRIER_ACCESS after) {
  D3D12_TEXTURE_BARRIER barrier{};
  barrier.SyncBefore = barrier.SyncAfter = D3D12_BARRIER_SYNC_ALL;
  barrier.AccessBefore = before;
  barrier.AccessAfter = after;
  barrier.LayoutBefore = Layout(before);
  barrier.LayoutAfter = Layout(after);
  barrier.pResource = resource;
  barrier.Subresources = {range.base_mip,    range.mip_count,  range.base_layer,
                          range.layer_count, range.base_plane, range.plane_count};
  return barrier;
}

void Append(std::vector<D3D12_TEXTURE_BARRIER> &barriers, const D3D12_TEXTURE_BARRIER &barrier) {
  if (!barriers.empty()) {
    auto &previous = barriers.back();
    auto &a = previous.Subresources;
    const auto &b = barrier.Subresources;
    if (previous.pResource == barrier.pResource && previous.AccessBefore == barrier.AccessBefore &&
        previous.AccessAfter == barrier.AccessAfter && a.FirstArraySlice == b.FirstArraySlice &&
        a.NumArraySlices == b.NumArraySlices && a.FirstPlane == b.FirstPlane && a.NumPlanes == b.NumPlanes &&
        a.IndexOrFirstMipLevel + a.NumMipLevels == b.IndexOrFirstMipLevel) {
      a.NumMipLevels += b.NumMipLevels;
      return;
    }
  }
  barriers.push_back(barrier);
}
}  // namespace

bool D3D12ImageState::operator==(const D3D12ImageState &other) const {
  return access == other.access;
}

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource) : D3D12TrackedImage(resource, resource->GetDesc()) {
}

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource, const D3D12_RESOURCE_DESC &desc)
    : resource_(resource),
      states_(desc.MipLevels, Layers(desc), PlaneCount(desc.Format), D3D12ImageState{}) {
}

void D3D12TrackedImage::Transition(const ImageSubresourceRange &view,
                                   D3D12_BARRIER_ACCESS access,
                                   bool initializes_view,
                                   std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  const ImageStateRange range{
      view.base_mip, view.mip_count, view.base_layer, view.layer_count, 0, states_.FullRange().plane_count};
  restore_ |= Layout(access) != D3D12_BARRIER_LAYOUT_COMMON;
  states_.Update(range, [&](const ImageStateRange &part, const D3D12ImageState &prior) {
    const auto before = prior.access;
    // COMMON as an access value denotes an untouched range. Never assign it during recording.
    if (initializes_view && before == D3D12_BARRIER_ACCESS_COMMON)
      initialized_ += Count(part);
    const auto reads = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE;
    // A write followed by either read must make it visible to both, so a later
    // SRV / copy-source change can reuse the same access scope.
    const auto next = (access & reads) ? reads : access;
    if (next == reads && (before == reads || before == D3D12_BARRIER_ACCESS_COMMON))
      return D3D12ImageState{reads};
    // An ExecuteCommandLists boundary permits a first copy in COMMON without a barrier.
    // Sequential writes (including UAV clears and copies to the same mip of a volume) need ordering.
    if (!(before == D3D12_BARRIER_ACCESS_COMMON && access == D3D12_BARRIER_ACCESS_COPY_DEST) &&
        !(before == D3D12_BARRIER_ACCESS_RENDER_TARGET && before == access))
      Append(barriers, MakeBarrier(resource_, part, before, next));
    return D3D12ImageState{next};
  });
}

void D3D12TrackedImage::Restore(std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  if (!restore_)
    return;
  // Access scopes end at ExecuteCommandLists. Only persistent layout changes need a transition.
  states_.Update(states_.FullRange(), [&](const ImageStateRange &part, const D3D12ImageState &prior) {
    if (Layout(prior.access) != D3D12_BARRIER_LAYOUT_COMMON)
      Append(barriers, MakeBarrier(resource_, part, prior.access, D3D12_BARRIER_ACCESS_COMMON));
    return D3D12ImageState{};
  });
  restore_ = false;
}

bool D3D12TrackedImage::FullyInitialized() const {
  return initialized_ == Count(states_.FullRange());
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
  const ImageStateRange all{0, desc.MipLevels, 0, Layers(desc), 0, PlaneCount(desc.Format)};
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
