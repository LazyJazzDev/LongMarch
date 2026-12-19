#include "grassland/rhi/backend/d3d12/d3d12_allocated_image.h"

#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#define D3D12MA_D3D12_HEADERS_ALREADY_INCLUDED
#include <D3D12MemAlloc.h>
#undef D3D12MA_D3D12_HEADERS_ALREADY_INCLUDED

namespace grassland::rhi::backend::d3d12 {
D3D12AllocatedImageImpl::D3D12AllocatedImageImpl(ID3D12Device *device,
                                                 ImageDesc desc,
                                                 ComPtr<ID3D12Resource> image,
                                                 ComPtr<D3D12MA::Allocation> allocation,
                                                 ObjectPtr<D3D12DescriptorPool::Lease> attachment)
    : allocation_(std::move(allocation)),
      image_(std::move(image)) {
  InitializeD3D12Image(desc, device, image_.Get(), std::move(attachment));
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
  const auto &mip = device->GetPhysicalDevice().mip_feature;
  if (desc.width > mip.max_image_dimension_2d || desc.height > mip.max_image_dimension_2d ||
      desc.mip_levels > device->GetPhysicalDevice().format_features[desc.format].max_mip_levels)
    return nullptr;
  const auto format = NativeImageFormat(desc.format);
  if (format == DXGI_FORMAT_UNKNOWN)
    return nullptr;
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
  if (FAILED(device->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))))
    return nullptr;
  const bool depth = IsDepthFormat(desc.format);
  const auto attachment_support = depth ? D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL : D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
  if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) || !(support.Support1 & attachment_support))
    return nullptr;
  D3D12_RESOURCE_DESC info{};
  info.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  info.Width = desc.width;
  info.Height = desc.height;
  info.DepthOrArraySize = 1;
  info.MipLevels = static_cast<UINT16>(desc.mip_levels);
  // D32 shadow maps need both a DSV (D32_FLOAT) and an SRV (R32_FLOAT).
  info.Format = desc.format == IMAGE_FORMAT_D32_SFLOAT ? DXGI_FORMAT_R32_TYPELESS : format;
  info.SampleDesc.Count = 1;
  info.Flags = depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  if (!depth && (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW))
    info.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  D3D12MA::ALLOCATION_DESC memory{};
  memory.HeapType = D3D12_HEAP_TYPE_DEFAULT;
  ComPtr<ID3D12Resource> image;
  ComPtr<D3D12MA::Allocation> allocation;
  if (!Check(device->Allocator()->CreateResource(&memory, &info, D3D12_RESOURCE_STATE_COMMON, nullptr, &allocation,
                                                 IID_PPV_ARGS(&image)),
             "Allocate image"))
    return nullptr;
  auto attachment = CreateAttachmentView(device, image.Get());
  if (!attachment)
    return nullptr;
  auto result =
      new D3D12AllocatedImageImpl(device, desc, std::move(image), std::move(allocation), std::move(attachment));
  // D3D12MA returns no explicit heap for a committed resource. Only placed RT/DS
  // textures need metadata initialization under the legacy barrier model.
  if (result->allocation_->GetHeap() &&
      (info.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))) {
    static_assert(2 * D3D12_REQ_MIP_LEVELS < 32);
    const uint32_t count = desc.mip_levels * (HasStencil(desc.format) ? 2u : 1u);
    result->pending_initialization_ = (1u << count) - 1;
  }
  return result;
}

IImage *CreateD3D12AllocatedImage(ID3D12Device *device, const ImageDesc &desc) {
  return D3D12AllocatedImageImpl::Create(device, desc);
}

void D3D12AllocatedImageImpl::InitializeImage(ImageDesc desc, ID3D12Queue *queue) {
  desc_ = desc;
  queue_ = queue;
}

bool D3D12AllocatedImageImpl::SupportsQueue(const ID3D12Queue *queue) const {
  return !queue_ || queue_ == queue;
}

const ImageDesc &D3D12AllocatedImageImpl::GetDesc() const {
  return desc_;
}

void D3D12AllocatedImageImpl::InitializeD3D12Image(ImageDesc desc,
                                                   const void *device,
                                                   ID3D12Resource *image,
                                                   ObjectPtr<D3D12DescriptorPool::Lease> attachment,
                                                   D3D12_RESOURCE_STATES default_state,
                                                   ID3D12Queue *queue) {
  InitializeImage(desc, queue);
  attachment_ = std::move(attachment);
  device_ = device;
  default_state_ = default_state;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12AllocatedImageImpl::AttachmentView() const {
  return attachment_->CPU();
}

bool D3D12AllocatedImageImpl::SupportsStorage() const {
  return (image_->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
}

uint32_t D3D12AllocatedImageImpl::PendingInitializationMask() const {
  return pending_initialization_;
}

void D3D12AllocatedImageImpl::MarkInitialized(uint32_t subresources) {
  pending_initialization_ &= ~subresources;
}

const void *D3D12AllocatedImageImpl::DeviceIdentity() const {
  return device_;
}

ID3D12Resource *D3D12AllocatedImageImpl::NativeImage() const {
  return image_.Get();
}

D3D12_RESOURCE_STATES D3D12AllocatedImageImpl::DefaultState() const {
  return default_state_;
}
}  // namespace grassland::rhi::backend::d3d12
