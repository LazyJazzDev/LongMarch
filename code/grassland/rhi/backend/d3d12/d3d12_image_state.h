#pragma once

#include <vector>

#include "grassland/rhi/backend/backend_resource_state.h"
#include "grassland/rhi/backend/d3d12/d3d12_util.h"

namespace grassland::rhi::backend::d3d12 {
class D3D12TrackedImage {
 public:
  explicit D3D12TrackedImage(ID3D12Resource *resource);
  bool Transition(uint32_t first_mip,
                  uint32_t mip_count,
                  D3D12_BARRIER_ACCESS access,
                  uint32_t initialized_planes,
                  std::vector<D3D12_TEXTURE_BARRIER> &barriers);
  void Restore(std::vector<D3D12_TEXTURE_BARRIER> &barriers);
  bool FullyInitialized() const;

 private:
  D3D12TrackedImage(ID3D12Resource *resource, const D3D12_RESOURCE_DESC &desc);
  ID3D12Resource *resource_;
  TrackedImage states_;
};

void EmitTextureBarriers(ID3D12GraphicsCommandList7 *list, std::vector<D3D12_TEXTURE_BARRIER> &barriers);
void InitializeImageMetadata(ID3D12GraphicsCommandList7 *list, ID3D12Resource *resource);
}  // namespace grassland::rhi::backend::d3d12
