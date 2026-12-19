#include "grassland/rhi/backend/d3d12/d3d12_image.h"

#include <algorithm>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/rhi/backend/d3d12/d3d12_swap_chain_image.h"

namespace grassland::rhi::backend::d3d12 {

D3D12_UNORDERED_ACCESS_VIEW_DESC StorageImageView(const ImageDesc &image,
                                                  const ImageSubresourceRange &view,
                                                  bool array) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.Format = NativeImageFormat(image.format);
  if (image.type == IMAGE_TYPE_3D) {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    desc.Texture3D = {view.base_mip, 0, std::max(1u, image.depth_or_layers >> view.base_mip)};
  } else if (array) {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    desc.Texture2DArray = {view.base_mip, view.base_layer, view.layer_count};
  } else {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    desc.Texture2D.MipSlice = view.base_mip;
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

D3D12_RENDER_TARGET_VIEW_DESC ColorImageView(const ImageDesc &image, const ImageView &view) {
  D3D12_RENDER_TARGET_VIEW_DESC rtv{};
  rtv.Format = NativeImageFormat(image.format);
  if (IsSingleLayer2D(image)) {
    rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    rtv.Texture2D.MipSlice = view.base_mip;
  } else if (image.type == IMAGE_TYPE_3D) {
    rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
    rtv.Texture3D = {view.base_mip, 0, std::max(1u, image.depth_or_layers >> view.base_mip)};
  } else {
    rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
    rtv.Texture2DArray = {view.base_mip, view.base_layer, view.layer_count};
  }
  return rtv;
}

bool SupportsShaderImageView(ID3D12Device *device, ID3D12Image *image, ImageFormat format, ImageViewUsage usage) {
  if (usage == IMAGE_VIEW_USAGE_STORAGE)
    return image->SupportsStorage();
  // D32 uses a typeless resource and an R32_FLOAT shader resource view.
  const auto sampled_format = format == IMAGE_FORMAT_D32_SFLOAT ? IMAGE_FORMAT_R32_SFLOAT : format;
  return device->GetPhysicalDevice().format_features[sampled_format].sampled;
}

void WriteShaderImageView(ID3D12Device *device,
                          ID3D12Image *image,
                          const ImageDesc &source,
                          const ImageViewDesc &view,
                          D3D12_CPU_DESCRIPTOR_HANDLE target) {
  const auto &range = view.range;
  // A single slice of an array still requires a native array descriptor.
  const bool array = view.type == IMAGE_VIEW_TYPE_2D_ARRAY || source.depth_or_layers > 1;
  if (view.usage == IMAGE_VIEW_USAGE_STORAGE) {
    const auto uav = StorageImageView(source, range, array);
    device->NativeDevice()->CreateUnorderedAccessView(image->NativeImage(), nullptr, &uav, target);
    return;
  }
  D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
  srv.Format = source.format == IMAGE_FORMAT_D32_SFLOAT ? DXGI_FORMAT_R32_FLOAT : NativeImageFormat(source.format);
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  if (view.type == IMAGE_VIEW_TYPE_CUBE || view.type == IMAGE_VIEW_TYPE_CUBE_ARRAY) {
    // A one-cube array SRV lets TextureCube select its first face.
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
    srv.TextureCubeArray = {range.base_mip, range.mip_count, range.base_layer, range.layer_count / 6};
  } else if (view.type == IMAGE_VIEW_TYPE_3D) {
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    srv.Texture3D = {range.base_mip, range.mip_count};
  } else if (array) {
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    srv.Texture2DArray = {range.base_mip, range.mip_count, range.base_layer, range.layer_count};
  } else {
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D = {range.base_mip, range.mip_count};
  }
  device->NativeDevice()->CreateShaderResourceView(image->NativeImage(), &srv, target);
}

D3D12ImageViewImpl::D3D12ImageViewImpl(IImage *image,
                                       const ImageViewDesc &desc,
                                       D3D12_CPU_DESCRIPTOR_HANDLE handle,
                                       ObjectPtr<D3D12DescriptorPool::Lease> lease)
    : image_(ObjectPtr<IImage>::Retain(image)),
      desc_(desc),
      handle_(handle),
      lease_(std::move(lease)) {
}

rhi::IImageView *D3D12ImageViewImpl::Create(ID3D12Device *device, IImage *image, ImageViewDesc desc) {
  auto native = rhi::QueryInterfacePtr<ID3D12Image>(image);
  if (!native || native->DeviceIdentity() != device || rhi::QueryInterfacePtr<ID3D12SwapChainImage>(image) ||
      !NormalizeImageView(image, desc))
    return nullptr;

  const auto &source = image->GetDesc();
  const auto &range = desc.range;
  ObjectPtr<D3D12DescriptorPool::Lease> lease;
  D3D12_CPU_DESCRIPTOR_HANDLE handle{};
  if (desc.usage == IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT ||
      (desc.usage == IMAGE_VIEW_USAGE_COLOR_ATTACHMENT && IsSingleLayer2D(source) && !range.base_mip)) {
    // Default RTV/DSV leases are already owned by the retained image.
    handle = native->AttachmentView();
  } else if (desc.usage == IMAGE_VIEW_USAGE_COLOR_ATTACHMENT) {
    if (!(native->NativeImage()->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
      return nullptr;
    lease = device->RTVPool().Acquire(1);
    if (!lease)
      return nullptr;
    handle = lease->CPU();
    const auto rtv = ColorImageView(source, {image, range.base_mip, 1, range.base_layer, 1});
    device->NativeDevice()->CreateRenderTargetView(native->NativeImage(), &rtv, handle);
  } else {
    if (!SupportsShaderImageView(device, native.Get(), source.format, desc.usage))
      return nullptr;
    lease = device->ResourceDescriptorStorage().Acquire(1);
    if (!lease)
      return nullptr;
    handle = lease->CPU();
    WriteShaderImageView(device, native.Get(), source, desc, handle);
  }
  if (!handle.ptr)
    return nullptr;
  return new D3D12ImageViewImpl(image, desc, handle, std::move(lease));
}

IImage *D3D12ImageViewImpl::BorrowedImage() const {
  return image_.Get();
}

const ImageViewDesc &D3D12ImageViewImpl::GetDesc() const {
  return desc_;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12ImageViewImpl::Descriptor() const {
  return handle_;
}

}  // namespace grassland::rhi::backend::d3d12
