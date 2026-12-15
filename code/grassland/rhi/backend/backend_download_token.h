#pragma once
#include "grassland/rhi/backend/backend_submission_token.h"
#include "grassland/rhi/backend/backend_util.h"
#include "grassland/rhi/rhi_download_token.h"

namespace grassland::rhi::backend {
// Describes the CPU copy from a native readback allocation with padded rows.
struct DownloadLayout {
  uint64_t offset{}, row_pitch{}, row_bytes{};
  uint32_t rows{1};
};

}  // namespace grassland::rhi::backend
