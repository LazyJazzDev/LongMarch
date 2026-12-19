#pragma once
#include <Metal/Metal.hpp>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/metal/metal_util.h"

namespace grassland::rhi::backend::metal {
bool ValidateMetalBindingLayout(MTL::Device *device, const BindingLayoutDesc &layout);
#if !defined(NDEBUG)
// An image slot retains either the underlying image or an explicit view.
IImage *BoundImage(IObject *reference);
#endif

class IMetalBindingVersion : public IObject {
 public:
  virtual bool IsUniquelyOwned() const noexcept = 0;
  virtual const BindingLayoutDesc &GetLayout() const = 0;
  virtual const std::vector<std::vector<ObjectPtr<IObject>>> &GetReferences() const = 0;
#if !defined(NDEBUG)
  virtual bool UsesImageMip(IImage *image, uint32_t mip) const = 0;
#endif
  virtual bool IsComplete() const = 0;
  virtual ObjectPtr<IMetalBindingVersion> Clone() const = 0;
  virtual bool Write(size_t binding_index, uint32_t first_element, const std::vector<BufferView> &values) = 0;
  virtual bool Write(size_t binding_index, uint32_t first_element, const std::vector<ImageBinding> &values) = 0;
  virtual bool Write(size_t binding_index, uint32_t first_element, const std::vector<ISampler *> &values) = 0;
  virtual bool Write(size_t binding_index,
                     uint32_t first_element,
                     const std::vector<ITopLevelAccelerationStructure *> &values) = 0;
  static IMetalBindingVersion *Create(IMetalDevice *device, const BindingLayoutDesc &layout);

  virtual void Bind(MTL::ComputeCommandEncoder *encoder, uint32_t group) const = 0;
  virtual void Bind(MTL::RenderCommandEncoder *encoder, uint32_t group) const = 0;
};

class IMetalBindingGroup : public IObject {
 public:
  virtual IMetalDevice *Owner() const = 0;
  // Borrowed until the next mutation; retain before recording use.
  virtual IMetalBindingVersion *CurrentVersion() const = 0;
};

IBindingGroup *CreateMetalBindingGroup(IMetalDevice *device, const BindingLayoutDesc &layout);

}  // namespace grassland::rhi::backend::metal

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::metal::IMetalBindingVersion,
                        grassland::rhi::IObject,
                        "fcef2422-11d0-4f7f-acb2-f3fcd629a898")

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::metal::IMetalBindingGroup,
                        grassland::rhi::IObject,
                        "06c9c9ec-349e-4bdd-882a-11335b44c88d")

namespace grassland::rhi::backend::metal {
class MetalBindingVersionImpl final : public Object<IMetalBindingVersion> {
 public:
  static MetalBindingVersionImpl *Create(IMetalDevice *device, const BindingLayoutDesc &layout);
  ObjectPtr<IMetalBindingVersion> Clone() const override;
  void Bind(MTL::ComputeCommandEncoder *encoder, uint32_t group) const;
  void Bind(MTL::RenderCommandEncoder *encoder, uint32_t group) const;

 private:
  MTL::Resource *BoundResource(size_t binding, size_t element) const;
  IMetalDevice *device_;
  bool discrete_storage_;
  MetalBindingVersionImpl(IMetalDevice *device, const BindingLayoutDesc &layout);
  std::vector<uint32_t> offsets_;
  NS::SharedPtr<MTL::ArgumentEncoder> encoder_;
  NS::SharedPtr<MTL::Buffer> arguments_, sizes_;

 public:
  ~MetalBindingVersionImpl() override = default;

  const BindingLayoutDesc &GetLayout() const override;

  const std::vector<std::vector<ObjectPtr<IObject>>> &GetReferences() const override;
#if !defined(NDEBUG)
  bool UsesImageMip(IImage *image, uint32_t mip) const override;
#endif

  bool IsComplete() const override;

  bool Write(size_t binding_index, uint32_t first_element, const std::vector<BufferView> &values) override;

  bool Write(size_t binding_index, uint32_t first_element, const std::vector<ImageBinding> &values) override;

  bool Write(size_t binding_index, uint32_t first_element, const std::vector<ISampler *> &values) override;

  bool Write(size_t binding_index,
             uint32_t first_element,
             const std::vector<ITopLevelAccelerationStructure *> &values) override;

 private:
  BindingLayoutDesc layout_;
  // Indexed by sorted layout binding, then array element.
  std::vector<std::vector<ObjectPtr<IObject>>> references_;
  std::vector<std::vector<NS::SharedPtr<MTL::Texture>>> native_views_;
};

class MetalBindingGroupImpl final : public Object<rhi::IBindingGroup, IMetalBindingGroup> {
 public:
  using Version = IMetalBindingVersion;
  static IBindingGroup *Create(IMetalDevice *device, const BindingLayoutDesc &layout);

  const BindingLayoutDesc &GetLayout() const override;

  IMetalDevice *Owner() const override;

  // Borrowed until the next mutation; the context retains it before recording use.
  IMetalBindingVersion *CurrentVersion() const override;

  bool BindResource(uint32_t binding, const std::vector<BufferView> &buffers, uint32_t first_element = 0) override;

  bool BindResource(uint32_t binding, const std::vector<ImageView> &images, uint32_t first_element = 0) override;
  bool BindResource(uint32_t binding, const std::vector<IImageView *> &images, uint32_t first_element = 0) override;

  bool BindResource(uint32_t binding, const std::vector<ISampler *> &samplers, uint32_t first_element = 0) override;

  bool BindResource(uint32_t binding,
                    const std::vector<ITopLevelAccelerationStructure *> &structures,
                    uint32_t first_element = 0) override;

 private:
  MetalBindingGroupImpl(IMetalDevice *device, ObjectPtr<Version> version);

  IMetalDevice *device_;
  BindingLayoutDesc layout_;
  ObjectPtr<IMetalBindingVersion> version_;
};
}  // namespace grassland::rhi::backend::metal
