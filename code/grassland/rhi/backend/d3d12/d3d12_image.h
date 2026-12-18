#pragma once
#include "grassland/rhi/backend/d3d12/d3d12_descriptor_pool.h"
#include "grassland/rhi/backend/d3d12/d3d12_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_image.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::d3d12::ID3D12Image,
                        grassland::rhi::IObject,
                        "85eb3c59-b643-4c32-b41f-66ed7e262a3e")

namespace grassland::rhi::backend::d3d12 {

D3D12_UNORDERED_ACCESS_VIEW_DESC StorageImageView(const ImageDesc &image, const ImageView &view, bool array);

// DirectOnly enforces the first-queue rule even for already zeroed committed targets.
enum class ImageInitialization : uint8_t { None, DirectOnly, PlacedTarget };

// Common resource access; derived classes define ownership and validity.
class ID3D12Image : public IObject {
 public:
  virtual bool SupportsQueue(const ID3D12Queue *queue) const = 0;
  virtual bool SupportsStorage() const = 0;
  virtual ImageInitialization PendingInitialization() const = 0;
  virtual void MarkInitialized() = 0;
  virtual const void *DeviceIdentity() const = 0;
  static ObjectPtr<D3D12DescriptorPool::Lease> CreateAttachmentView(ID3D12Device *device, ID3D12Resource *image);
  virtual D3D12_CPU_DESCRIPTOR_HANDLE AttachmentView() const = 0;
  virtual ID3D12Resource *NativeImage() const = 0;
  virtual D3D12_RESOURCE_STATES DefaultState() const = 0;
};

}  // namespace grassland::rhi::backend::d3d12
