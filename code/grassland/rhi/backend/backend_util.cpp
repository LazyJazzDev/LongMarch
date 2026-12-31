#include "grassland/rhi/backend/backend_util.h"

#include "grassland/util/log.h"
#if defined(LONGMARCH_CUDA_RUNTIME)
#include <cstring>
#endif

namespace grassland::rhi::backend {
bool IsSingleLayer2D(const ImageDesc &desc) {
  return desc.type == IMAGE_TYPE_2D && desc.depth_or_layers == 1;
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
