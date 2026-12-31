#include "grassland/rhi/backend/d3d12/d3d12_image.h"

#include "grassland/rhi/backend/d3d12/d3d12_device.h"

namespace grassland::rhi::backend::d3d12 {

ObjectPtr<D3D12DescriptorPool::Lease> ID3D12Image::CreateAttachmentViews(ID3D12Device *device, ID3D12Resource *image) {
  const auto desc = image->GetDesc();
  const bool depth = (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
  // Keep the mip descriptors immutable and contiguous for concurrent command recording.
  auto lease = (depth ? device->DSVPool() : device->RTVPool()).Acquire(desc.MipLevels);
  if (!lease)
    return {};
  if (depth) {
    D3D12_DEPTH_STENCIL_VIEW_DESC view{};
    view.Format = desc.Format == DXGI_FORMAT_R32_TYPELESS ? DXGI_FORMAT_D32_FLOAT : desc.Format;
    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    for (UINT mip = 0; mip < desc.MipLevels; ++mip) {
      view.Texture2D.MipSlice = mip;
      device->NativeDevice()->CreateDepthStencilView(image, &view, lease->CPU(mip));
    }
  } else {
    D3D12_RENDER_TARGET_VIEW_DESC view{};
    view.Format = desc.Format;
    view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    for (UINT mip = 0; mip < desc.MipLevels; ++mip) {
      view.Texture2D.MipSlice = mip;
      device->NativeDevice()->CreateRenderTargetView(image, &view, lease->CPU(mip));
    }
  }
  return lease;
}

}  // namespace grassland::rhi::backend::d3d12
