#include "grassland/rhi/backend/d3d12/d3d12_allocated_image.h"

#include "grassland/rhi/backend/d3d12/d3d12_command_context.h"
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
  auto attachment = CreateAttachmentViews(device, image.Get());
  if (!attachment)
    return nullptr;
  auto result = ObjectPtr<D3D12AllocatedImageImpl>::Adopt(
      new D3D12AllocatedImageImpl(device, desc, std::move(image), std::move(allocation), std::move(attachment)));
  // Placed render/depth textures require Clear/Copy/Discard initialization even
  // when their first user is a UAV. Initialize every mip once on a direct queue.
  auto commands = ObjectPtr<ICommandContext>::Adopt(CreateD3D12CommandContext(device->GetNativeQueue(QUEUE_TYPE_MAIN)));
  if (!commands || !rhi::QueryInterfacePtr<ID3D12CommandContext>(commands.Get())->InitializeImage(result.Get()))
    return nullptr;
  auto completion = ObjectPtr<ISubmissionToken>::Adopt(commands->Submit());
  if (!completion || !completion->WaitHost())
    return nullptr;
  return result.Detach();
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

D3D12_CPU_DESCRIPTOR_HANDLE D3D12AllocatedImageImpl::AttachmentView(uint32_t mip_level) const {
  return mip_level < desc_.mip_levels ? attachment_->CPU(mip_level) : D3D12_CPU_DESCRIPTOR_HANDLE{};
}

bool D3D12AllocatedImageImpl::SupportsStorage() const {
  return (image_->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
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
