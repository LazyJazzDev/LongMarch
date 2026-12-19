#pragma once
#include "grassland/rhi/rhi.h"

namespace rhi_indirect_demo {
class Scene {
 public:
  bool Initialize(grassland::rhi::IDevice *device, grassland::rhi::ImageFormat format);
  bool Draw(grassland::rhi::ICommandContext *commands, grassland::rhi::IImage *target, uint32_t left_count);

 private:
  grassland::rhi::ObjPtr<grassland::rhi::IComputeProgram> generate_;
  grassland::rhi::ObjPtr<grassland::rhi::IProgram> draw_;
  grassland::rhi::ObjPtr<grassland::rhi::IBindingGroup> group_;
  grassland::rhi::ObjPtr<grassland::rhi::IBuffer> vertices_, indices_, dispatch_args_, draw_args_;
};
}  // namespace rhi_indirect_demo
