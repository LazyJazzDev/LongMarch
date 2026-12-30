#pragma once
#include "grassland/rhi/backend/d3d12/d3d12_descriptor_pool.h"
#include "grassland/rhi/backend/d3d12/d3d12_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_image.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::d3d12::ID3D12Image,
                        grassland::rhi::IObject,
                        "85eb3c59-b643-4c32-b41f-66ed7e262a3e")

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::d3d12::ID3D12ImageView,
                        grassland::rhi::IObject,
                        "c482d0cf-c5b7-4d80-a0fd-94b0c1eeef98")

namespace grassland::rhi::backend::d3d12 {

D3D12_UNORDERED_ACCESS_VIEW_DESC StorageImageView(const ImageDesc &image,
                                                  const ImageSubresourceRange &range,
                                                  bool array);
D3D12_RENDER_TARGET_VIEW_DESC ColorImageView(const ImageDesc &image, const ImageView &view);
bool SupportsShaderImageView(ID3D12Device *device, ID3D12Image *image, ImageFormat format, ImageViewUsage usage);
void WriteShaderImageView(ID3D12Device *device,
                          ID3D12Image *image,
                          const ImageDesc &source,
                          const ImageViewDesc &view,
                          D3D12_CPU_DESCRIPTOR_HANDLE target);

// DirectOnly enforces the first-queue rule even for already zeroed committed targets.
struct ImageInitialization {
  enum Kind : uint8_t { None, DirectOnly, PlacedTarget, AssistExecuted };

  Kind kind{};
  // If the originating submission is rejected after Assist executed, a retry must
  // wait for the same initialization. Zero in AssistExecuted means Signal failed.
  uint64_t assist_value{};
};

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
  virtual void MarkAssistInitialization(uint64_t value) = 0;
};

class ID3D12ImageView : public IObject {
 public:
  virtual D3D12_CPU_DESCRIPTOR_HANDLE Descriptor() const = 0;
};

class D3D12ImageViewImpl final : public Object<rhi::IImageView, ID3D12ImageView> {
 public:
  static rhi::IImageView *Create(ID3D12Device *device, IImage *image, ImageViewDesc desc);
  IImage *BorrowedImage() const override;
  const ImageViewDesc &GetDesc() const override;
  D3D12_CPU_DESCRIPTOR_HANDLE Descriptor() const override;

 private:
  D3D12ImageViewImpl(IImage *image,
                     const ImageViewDesc &desc,
                     D3D12_CPU_DESCRIPTOR_HANDLE handle,
                     ObjectPtr<D3D12DescriptorPool::Lease> lease);

  ObjectPtr<IImage> image_;
  ImageViewDesc desc_;
  D3D12_CPU_DESCRIPTOR_HANDLE handle_;
  ObjectPtr<D3D12DescriptorPool::Lease> lease_;
};
}  // namespace grassland::rhi::backend::d3d12
