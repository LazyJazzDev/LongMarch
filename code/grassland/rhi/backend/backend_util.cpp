#include "grassland/rhi/backend/backend_util.h"

#include "grassland/rhi/rhi_binding_group.h"
#include "grassland/rhi/rhi_command_context.h"
#include "grassland/rhi/rhi_image.h"
#include "grassland/util/log.h"
#if defined(LONGMARCH_CUDA_RUNTIME)
#include <cstring>
#endif

namespace grassland::rhi::backend {
bool ValidateRenderingAttachments(const RenderingInfo &info, ImageDesc &extent) {
  const auto &colors = info.color_attachments;
  const auto &ds = info.depth_stencil;
  if (colors.size() > 8 || (colors.empty() && !ds.image))
    return false;

  auto valid_ops = [](AttachmentLoadOp load, AttachmentStoreOp store) {
    return load >= ATTACHMENT_LOAD_OP_LOAD && load <= ATTACHMENT_LOAD_OP_DISCARD &&
           store >= ATTACHMENT_STORE_OP_STORE && store <= ATTACHMENT_STORE_OP_DISCARD;
  };
  extent = {};
  auto matches = [&](IImage *image, uint32_t mip, bool depth) {
    if (!image || !image->IsValid())
      return false;
    const auto &desc = image->GetDesc();
    ImageDesc level;
    if (mip >= desc.mip_levels || mip >= 32 || IsDepthFormat(desc.format) != depth || !ImageMipDesc(desc, mip, level))
      return false;
    if (!extent.width)
      extent = level;
    return level.width == extent.width && level.height == extent.height;
  };
  for (size_t i = 0; i < colors.size(); ++i) {
    const auto &color = colors[i];
    if (!matches(color.color_attachment, color.mip_level, false) || !valid_ops(color.load_op, color.store_op))
      return false;
    for (size_t j = 0; j < i; ++j)
      if (colors[j].color_attachment == color.color_attachment && colors[j].mip_level == color.mip_level)
        return false;
  }
  if (!ds.image)
    return ds.mip_level == 0;
  return matches(ds.image, ds.mip_level, true) && valid_ops(ds.depth_load_op, ds.depth_store_op) &&
         valid_ops(ds.stencil_load_op, ds.stencil_store_op) && ds.clear_value.depth >= 0 && ds.clear_value.depth <= 1;
}

bool OverlapsRenderingAttachment(const RenderingInfo &info, const ImageView &view) {
  auto contains = [&](IImage *image, uint32_t mip) {
    return image == view.image && mip >= view.base_mip && mip - view.base_mip < view.mip_count;
  };
  for (const auto &color : info.color_attachments)
    if (contains(color.color_attachment, color.mip_level))
      return true;
  return info.depth_stencil.image && contains(info.depth_stencil.image, info.depth_stencil.mip_level);
}

#if defined(LONGMARCH_CUDA_RUNTIME)
CUDADeviceScope::CUDADeviceScope(int device) {
  int current;
  if (device < 0 || !CheckCUDA(cudaGetDevice(&current), "Get CUDA device"))
    return;
  valid_ = current == device || CheckCUDA(cudaSetDevice(device), "Select CUDA device");
  if (valid_ && current != device)
    previous_ = current;
}

CUDADeviceScope::~CUDADeviceScope() {
  if (previous_ >= 0)
    CheckCUDA(cudaSetDevice(previous_), "Restore CUDA device");
}

CUDADeviceScope::operator bool() const {
  return valid_;
}
#endif

void ReportError(int32_t error_code, const std::string &error_message) {
  LogError("Error {}: {}", error_code, error_message);
}
#if defined(LONGMARCH_CUDA_RUNTIME)
bool CheckCUDA(cudaError_t error, const char *operation) {
  if (error == cudaSuccess)
    return true;
  ReportError(static_cast<int32_t>(error), std::string(operation) + ": " + cudaGetErrorString(error));
  return false;
}

int FindCUDADeviceByUUID(const void *uuid) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess)
    return -1;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, i) == cudaSuccess &&
        std::memcmp(properties.uuid.bytes, uuid, sizeof(properties.uuid.bytes)) == 0)
      return i;
  }
  return -1;
}
#if defined(_WIN32)
int FindCUDADeviceByLUID(const void *luid) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess)
    return -1;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, i) == cudaSuccess && properties.luidDeviceNodeMask == 1 &&
        std::memcmp(properties.luid, luid, sizeof(properties.luid)) == 0)
      return i;
  }
  return -1;
}
#endif
#endif
}  // namespace grassland::rhi::backend
