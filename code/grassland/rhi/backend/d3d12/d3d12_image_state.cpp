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

D3D12_TEXTURE_BARRIER NativeBarrier(ID3D12Resource *resource, const ImageBarrier &barrier) {
  const auto &part = barrier.range;
  return MakeBarrier(
      resource, {part.base_mip, part.mip_count, part.base_layer, part.layer_count, part.base_plane, part.plane_count},
      static_cast<D3D12_BARRIER_ACCESS>(barrier.before.scope.access),
      static_cast<D3D12_BARRIER_ACCESS>(barrier.after.scope.access));
}

ImageState Usage(D3D12_BARRIER_ACCESS access) {
  // Publish writes to both readers sharing COMMON, so changing read type is free.
  const auto reads = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE;
  const auto kind = (access & reads)                               ? AccessKind::Read
                    : access == D3D12_BARRIER_ACCESS_RENDER_TARGET ? AccessKind::OrderedWrite
                                                                   : AccessKind::Write;
  return {static_cast<uint32_t>(Layout(access)),
          {D3D12_BARRIER_SYNC_ALL, static_cast<uint32_t>((access & reads) ? reads : access), kind}};
}
}  // namespace

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource) : D3D12TrackedImage(resource, resource->GetDesc()) {
}

D3D12TrackedImage::D3D12TrackedImage(ID3D12Resource *resource, const D3D12_RESOURCE_DESC &desc)
    : resource_(resource),
      states_(desc.MipLevels, Layers(desc), PlaneCount(desc.Format), {D3D12_BARRIER_LAYOUT_COMMON, {}}) {
}

void D3D12TrackedImage::Transition(const ImageSubresourceRange &view,
                                   D3D12_BARRIER_ACCESS access,
                                   bool initializes_view,
                                   std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  const ImageStateRange range{
      view.base_mip, view.mip_count, view.base_layer, view.layer_count, 0, states_.FullRange().plane_count};
  states_.Transition(
      range, Usage(access), [&](const ImageBarrier &barrier) { barriers.push_back(NativeBarrier(resource_, barrier)); },
      false, initializes_view ? (1u << range.plane_count) - 1u : 0u);
}

void D3D12TrackedImage::Restore(std::vector<D3D12_TEXTURE_BARRIER> &barriers) {
  states_.Restore([&](const ImageBarrier &barrier) { barriers.push_back(NativeBarrier(resource_, barrier)); });
}

bool D3D12TrackedImage::FullyInitialized() const {
  return states_.FullyInitialized();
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
  const D3D12_BARRIER_SUBRESOURCE_RANGE all{0, desc.MipLevels, 0, Layers(desc), 0, PlaneCount(desc.Format)};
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
