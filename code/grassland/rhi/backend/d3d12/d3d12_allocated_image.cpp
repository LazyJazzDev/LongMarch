#include "grassland/rhi/backend/d3d12/d3d12_allocated_image.h"

#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#define D3D12MA_D3D12_HEADERS_ALREADY_INCLUDED
#include <D3D12MemAlloc.h>
#undef D3D12MA_D3D12_HEADERS_ALREADY_INCLUDED

namespace grassland::rhi::backend::d3d12 {
D3D12AllocatedImageImpl::D3D12AllocatedImageImpl(ID3D12Device *device,
                                                 ImageDesc desc,
                                                 ComPtr<ID3D12Resource> image,
                                                 ComPtr<D3D12MA::Allocation> allocation)
    : allocation_(std::move(allocation)),
      image_(std::move(image)),
      desc_(desc),
      device_(device) {
}

D3D12AllocatedImageImpl::~D3D12AllocatedImageImpl() {
}

bool D3D12AllocatedImageImpl::IsValid() const {
  return true;
}

IImage *D3D12AllocatedImageImpl::Create(ID3D12Device *device, const ImageDesc &requested) {
  ImageDesc desc;
  if (!NormalizeImageDesc(requested, desc))
    return nullptr;
  const auto &physical = device->GetPhysicalDevice();
  const auto &mip = physical.mip_feature;
  const auto &features = physical.format_features[desc.format];
  if (desc.width > mip.max_image_dimension_2d || desc.height > mip.max_image_dimension_2d ||
      desc.mip_levels > features.max_mip_levels)
    return nullptr;
  const auto format = NativeImageFormat(desc.format);
  if (format == DXGI_FORMAT_UNKNOWN)
    return nullptr;
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
  if (FAILED(device->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))))
    return nullptr;
  const bool depth = IsDepthFormat(desc.format);
  const auto attachment_support = depth ? D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL : D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
  const bool volume = desc.type == IMAGE_TYPE_3D;
  const bool single_layer = IsSingleLayer2D(desc);
  if ((single_layer && !(support.Support1 & attachment_support)) ||
      (volume &&
       (!(support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE3D) || desc.width > D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION ||
        desc.height > D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION ||
        desc.depth_or_layers > D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION)) ||
      (!volume && desc.depth_or_layers > D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION))
    return nullptr;
  D3D12_RESOURCE_DESC1 info{};
  info.Dimension = volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  info.Width = desc.width;
  info.Height = desc.height;
  info.DepthOrArraySize = static_cast<UINT16>(desc.depth_or_layers);
  info.MipLevels = static_cast<UINT16>(desc.mip_levels);
  // D32 shadow maps need both a DSV (D32_FLOAT) and an SRV (R32_FLOAT).
  info.Format = desc.format == IMAGE_FORMAT_D32_SFLOAT ? DXGI_FORMAT_R32_TYPELESS : format;
  info.SampleDesc.Count = 1;
  // Volumes need an RTV only for clears of formats without typed UAV stores.
  if ((support.Support1 & attachment_support) && (!volume || !features.storage))
    info.Flags = depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  if (!depth && features.storage)
    info.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  D3D12MA::ALLOCATION_DESC memory{};
  memory.HeapType = D3D12_HEAP_TYPE_DEFAULT;
  ComPtr<ID3D12Resource> image;
  ComPtr<D3D12MA::Allocation> allocation;
  if (!Check(device->Allocator()->CreateResource3(&memory, &info, D3D12_BARRIER_LAYOUT_COMMON, nullptr, 0, nullptr,
                                                  &allocation, IID_PPV_ARGS(&image)),
             "Allocate image"))
    return nullptr;
  auto result = new D3D12AllocatedImageImpl(device, desc, std::move(image), std::move(allocation));
  result->needs_initialization_ =
      result->allocation_->GetHeap() &&
      (info.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
  return result;
}

IImage *CreateD3D12AllocatedImage(ID3D12Device *device, const ImageDesc &desc) {
  return D3D12AllocatedImageImpl::Create(device, desc);
}

bool D3D12AllocatedImageImpl::SupportsQueue(const ID3D12Queue *) const {
  return true;
}

const ImageDesc &D3D12AllocatedImageImpl::GetDesc() const {
  return desc_;
}

bool D3D12AllocatedImageImpl::SupportsStorage() const {
  return (image_->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
}

bool D3D12AllocatedImageImpl::NeedsInitialization() const {
  return needs_initialization_;
}

void D3D12AllocatedImageImpl::MarkInitialized() {
  needs_initialization_ = false;
}

const void *D3D12AllocatedImageImpl::DeviceIdentity() const {
  return device_;
}

ID3D12Resource *D3D12AllocatedImageImpl::NativeImage() const {
  return image_.Get();
}

}  // namespace grassland::rhi::backend::d3d12
