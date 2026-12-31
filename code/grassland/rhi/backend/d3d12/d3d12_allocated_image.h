#pragma once
#include "grassland/rhi/backend/d3d12/d3d12_image.h"
#include "grassland/rhi/backend/d3d12/d3d12_util.h"

namespace D3D12MA {
class Allocation;
}

namespace grassland::rhi::backend::d3d12 {
IImage *CreateD3D12AllocatedImage(ID3D12Device *device, const ImageDesc &desc);

}  // namespace grassland::rhi::backend::d3d12

namespace grassland::rhi::backend::d3d12 {
class D3D12AllocatedImageImpl final : public Object<rhi::IImage, ID3D12Image> {
 public:
  static IImage *Create(ID3D12Device *device, const ImageDesc &desc);
  ~D3D12AllocatedImageImpl() override;
  bool IsValid() const override;

 private:
  D3D12AllocatedImageImpl(ID3D12Device *device,
                          ImageDesc desc,
                          ComPtr<ID3D12Resource> image,
                          ComPtr<D3D12MA::Allocation> allocation);
  ComPtr<D3D12MA::Allocation> allocation_;
  ComPtr<ID3D12Resource> image_;

  ImageDesc desc_{};
  bool needs_initialization_{};
  const void *device_{};

 public:
  bool SupportsQueue(const ID3D12Queue *queue) const override;

  const ImageDesc &GetDesc() const override;

  bool SupportsStorage() const override;
  bool NeedsInitialization() const override;
  void MarkInitialized() override;

  const void *DeviceIdentity() const override;

  ID3D12Resource *NativeImage() const override;
};
}  // namespace grassland::rhi::backend::d3d12
