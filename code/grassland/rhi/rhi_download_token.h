#pragma once
#include "grassland/rhi/rhi_object.h"

LONGMARCH_RHI_INTERFACE(grassland::rhi::IDownloadToken, grassland::rhi::IObject, "5cd02111-0a3a-48fb-8b49-81ed1fcf6f75")

namespace grassland::rhi {
// Coordinates are texels. A zero width/height extends to the corresponding edge.
// BC starts on a block boundary and ends on a block boundary or the mip edge.
// Readback returns packed block rows, without decompression or sRGB conversion.
struct ImageDownloadRegion {
  uint32_t x{}, y{}, width{}, height{};
  uint32_t mip_level{};
  // One array layer, cube face or mip-local volume Z index.
  uint32_t slice{};
};

// Like other resource handles, tokens must be released before their Device.
// Submit before querying status or sharing the token with other threads.
// Recording cancellation is managed by the caller, not reported by this token.
class IDownloadToken : public IObject {
 public:
  // Without an associated SubmissionToken, the status is PENDING.
  virtual SubmissionStatus GetStatus() const = 0;
  // Returns false without a SubmissionToken; otherwise delegates to its WaitHost().
  virtual bool WaitHost() const = 0;
  virtual uint64_t GetSize() const = 0;
  // Caller must first observe COMPLETED (or a successful WaitHost) and perform
  // copies on one thread. No internal status check or serialization is performed.
  // Returns false for a null destination or insufficient destination_size.
  // Image rows are tightly packed in the source format, top to bottom, with no row padding.
  virtual bool CopyTo(void *destination, uint64_t destination_size) const = 0;

 protected:
  ~IDownloadToken() override;
};
}  // namespace grassland::rhi
