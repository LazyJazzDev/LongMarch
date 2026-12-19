#pragma once
#include "grassland/rhi/rhi_image.h"
#include "grassland/rhi/rhi_sampler.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::IBindingGroup, grassland::rhi::IObject, "a243da26-9b4a-49c3-8ec5-b00ed6ff1b79")

namespace grassland::rhi {
class IBuffer;
class ITopLevelAccelerationStructure;

typedef enum {
  BINDING_UNIFORM_BUFFER,
  BINDING_STRUCTURED_BUFFER,
  BINDING_RW_STRUCTURED_BUFFER,
  BINDING_BYTE_ADDRESS_BUFFER,
  BINDING_RW_BYTE_ADDRESS_BUFFER,
  BINDING_TEXTURE2D,
  BINDING_TEXTURE2DARRAY,
  BINDING_TEXTURE3D,
  BINDING_TEXTURECUBE,
  BINDING_TEXTURECUBEARRAY,
  BINDING_RW_TEXTURE2D,
  BINDING_RW_TEXTURE2DARRAY,
  BINDING_RW_TEXTURE3D,
  BINDING_SAMPLER,
  BINDING_ACCELERATION_STRUCTURE
} BindingType;

typedef enum {
  SHADER_VISIBILITY_VERTEX = 1,
  SHADER_VISIBILITY_FRAGMENT = 2,
  SHADER_VISIBILITY_COMPUTE = 4,
  SHADER_VISIBILITY_RAY_GENERATION = 8,
  SHADER_VISIBILITY_MISS = 16,
  SHADER_VISIBILITY_CLOSEST_HIT = 32,
  SHADER_VISIBILITY_ANY_HIT = 64,
  SHADER_VISIBILITY_INTERSECTION = 128,
  SHADER_VISIBILITY_CALLABLE = 256,
  SHADER_VISIBILITY_ALL = 511
} ShaderVisibility;

struct BindingDesc {
  uint32_t binding{};
  BindingType type{BINDING_UNIFORM_BUFFER};
  uint32_t count{1};
  uint32_t visibility{SHADER_VISIBILITY_ALL};
  // Element stride in bytes; only meaningful for [RW_]STRUCTURED_BUFFER.
  uint32_t stride{};
};

// Value descriptions are copied into Programs and Groups; later edits do not affect them.
struct BindingLayoutDesc {
  std::vector<BindingDesc> bindings;
};

// Up to eight groups; backend device limits also apply.
struct PipelineLayoutDesc {
  std::vector<BindingLayoutDesc> groups;
};

// A borrowed byte range. size == 0 selects the remaining bytes.
// Structured ranges must be multiples of BindingDesc::stride.
struct BufferView {
  IBuffer *buffer{};
  uint64_t offset{}, size{};
};

// Borrowed subresources. A zero mip_count selects the remaining sampled levels
// or one level for storage and clear. A zero layer_count selects the remaining
// array layers or cube faces. Shader LOD and layer indices are view-relative.
// Texture2D and RWTexture2D select any single 2D layer without a shader layer index.
// Cube and cube array views start at any layer of a square 2D image. Each cube
// uses six consecutive layers (+X,-X,+Y,-Y,+Z,-Z). Volume Z is not an array layer.
struct ImageView {
  IImage *image{};
  uint32_t base_mip{};
  uint32_t mip_count{};
  uint32_t base_layer{};
  uint32_t layer_count{};
};

// Creation allocates the layout without populating resources. BindResource writes
// slots and retains resources. CmdBindGroup captures the current version; later
// writes never change recorded commands. CPU access to a group is externally synchronized.
// Serialize BindResource and CmdBeginRendering calls using the same image
// across groups and contexts. Both operations may update the image's view cache.
class IBindingGroup : public IObject {
 public:
  virtual const BindingLayoutDesc &GetLayout() const = 0;
  virtual bool BindResource(uint32_t binding,
                            const std::vector<ITopLevelAccelerationStructure *> &structures,
                            uint32_t first_element = 0) = 0;
  virtual bool BindResource(uint32_t binding, const std::vector<BufferView> &buffers, uint32_t first_element = 0) = 0;
  // Explicit views must match both the slot's shape and its sampled/storage usage.
  virtual bool BindResource(uint32_t binding, const std::vector<IImageView *> &views, uint32_t first_element = 0) = 0;
  virtual bool BindResource(uint32_t binding, const std::vector<ImageView> &images, uint32_t first_element = 0) = 0;
  virtual bool BindResource(uint32_t binding, const std::vector<ISampler *> &samplers, uint32_t first_element = 0) = 0;

  // Convenience overloads forward to the virtual array operations above.
  bool BindResource(uint32_t binding, IBuffer *buffer);
  bool BindResource(uint32_t binding, const BufferView &buffer);
  bool BindResource(uint32_t binding, IImage *image);
  bool BindResource(uint32_t binding, IImageView *view);
  bool BindResource(uint32_t binding, const ImageView &image);
  bool BindResource(uint32_t binding, ISampler *sampler);
  bool BindResource(uint32_t binding, ITopLevelAccelerationStructure *structure);
  bool BindResource(uint32_t binding, const std::vector<IBuffer *> &buffers, uint32_t first_element = 0);
  bool BindResource(uint32_t binding, const std::vector<IImage *> &images, uint32_t first_element = 0);

 protected:
  ~IBindingGroup() override = default;
};
}  // namespace grassland::rhi
