#pragma once
#include "grassland/rhi/backend/backend_util.h"
#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_command_context.h"

namespace grassland::rhi::backend {
struct MappedBinding {
  BindingDesc desc;
  uint32_t group{}, shader_register{}, table_offset{};
};

std::vector<MappedBinding> MapBindings(const PipelineLayoutDesc &layout, BackendAPI api);
bool ValidateBindingLayout(const BindingLayoutDesc &layout);

bool IsStorageImageBinding(BindingType type);
bool IsImageBinding(BindingType type);
bool NormalizeClearView(ImageView &view);
bool ValidateRendering(const RenderingInfo &info, uint32_t &width, uint32_t &height);
bool NormalizeImageViews(std::vector<ImageView> &views, BindingType type);
bool SameBindingLayout(const BindingLayoutDesc &a, const BindingLayoutDesc &b);
}  // namespace grassland::rhi::backend
