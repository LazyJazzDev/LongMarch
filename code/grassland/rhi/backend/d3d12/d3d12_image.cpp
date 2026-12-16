#include "grassland/rhi/backend/d3d12/d3d12_image.h"

#include <algorithm>

#include "grassland/rhi/backend/d3d12/d3d12_device.h"

namespace grassland::rhi::backend::d3d12 {

D3D12_UNORDERED_ACCESS_VIEW_DESC StorageImageView(const ImageDesc &image, const ImageView &view) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.Format = NativeImageFormat(image.format);
  if (image.type == IMAGE_TYPE_2D) {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    desc.Texture2D.MipSlice = view.base_mip;
  } else if (image.type == IMAGE_TYPE_3D) {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    desc.Texture3D = {view.base_mip, 0, std::max(1u, image.depth_or_layers >> view.base_mip)};
  } else {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    desc.Texture2DArray = {view.base_mip, view.base_layer, view.layer_count};
  }
  return desc;
}

ObjectPtr<D3D12DescriptorPool::Lease> ID3D12Image::CreateAttachmentView(ID3D12Device *device, ID3D12Resource *image) {
  const bool depth = (image->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
  auto lease = (depth ? device->DSVPool() : device->RTVPool()).Acquire(1);
  if (!lease)
    return {};
  if (depth) {
    D3D12_DEPTH_STENCIL_VIEW_DESC view{};
    view.Format = image->GetDesc().Format == DXGI_FORMAT_R32_TYPELESS ? DXGI_FORMAT_D32_FLOAT : image->GetDesc().Format;
    view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    device->NativeDevice()->CreateDepthStencilView(image, &view, lease->CPU());
  } else
    device->NativeDevice()->CreateRenderTargetView(image, nullptr, lease->CPU());
  return lease;
}

}  // namespace grassland::rhi::backend::d3d12
