#pragma once
#include "grassland/rhi/rhi.h"

namespace rhi_dimensions_demo {
class Scene {
 public:
  bool Initialize(grassland::rhi::IDevice *device, grassland::rhi::ImageFormat format);
  bool Draw(grassland::rhi::ICommandContext *commands, grassland::rhi::IImage *frame, float seconds);

 private:
  grassland::rhi::ObjPtr<grassland::rhi::IProgram> program_;
  grassland::rhi::ObjPtr<grassland::rhi::IBindingGroup> group_;
  grassland::rhi::ObjPtr<grassland::rhi::IBuffer> animation_;
};
}  // namespace rhi_dimensions_demo
