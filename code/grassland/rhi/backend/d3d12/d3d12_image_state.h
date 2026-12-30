#pragma once

#include <vector>

#include "grassland/rhi/backend/backend_image_state.h"
#include "grassland/rhi/backend/d3d12/d3d12_image.h"

namespace grassland::rhi::backend::d3d12 {
struct D3D12ImageState {
  // SRV and copy accesses share COMMON. Attachment and UAV accesses imply their own layout.
  D3D12_BARRIER_ACCESS access{D3D12_BARRIER_ACCESS_COMMON};
  bool operator==(const D3D12ImageState &other) const;
};

class D3D12TrackedImage {
 public:
  explicit D3D12TrackedImage(ID3D12Resource *resource);
  void Transition(const ImageSubresourceRange &view,
                  D3D12_BARRIER_ACCESS access,
                  bool initializes_view,
                  std::vector<D3D12_TEXTURE_BARRIER> &barriers);
  void Restore(std::vector<D3D12_TEXTURE_BARRIER> &barriers);
  bool FullyInitialized() const;

 private:
  D3D12TrackedImage(ID3D12Resource *resource, const D3D12_RESOURCE_DESC &desc);
  ID3D12Resource *resource_;
  ImageStateTracker<D3D12ImageState> states_;
  uint32_t initialized_{};
  bool restore_{};
};

void EmitTextureBarriers(ID3D12GraphicsCommandList7 *list, std::vector<D3D12_TEXTURE_BARRIER> &barriers);
void InitializeImageMetadata(ID3D12GraphicsCommandList7 *list, ID3D12Resource *resource);
}  // namespace grassland::rhi::backend::d3d12
