#pragma once
#include "grassland/rhi/backend/backend_download_token.h"
#include "grassland/rhi/backend/metal/metal_temporal_buffer_pool.h"
#include "grassland/rhi/backend/metal/metal_util.h"

namespace grassland::rhi::backend::metal {
class IMetalDownloadToken : public IObject {
 public:
  virtual void BindSubmission(rhi::ISubmissionToken *submission) = 0;
};

IMetalDownloadToken *CreateMetalDownloadToken(ObjectPtr<IMetalTemporalBufferLease> lease,
                                              uint64_t size,
                                              uint64_t offset = 0);

}  // namespace grassland::rhi::backend::metal

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::metal::IMetalDownloadToken,
                        grassland::rhi::IObject,
                        "1c2e1359-b965-4369-9a13-f2d9861a0a9a")

namespace grassland::rhi::backend::metal {
class MetalDownloadTokenImpl final : public Object<rhi::IDownloadToken, IMetalDownloadToken> {
 public:
  MetalDownloadTokenImpl(ObjectPtr<IMetalTemporalBufferLease> lease, uint64_t size, uint64_t offset);
  ~MetalDownloadTokenImpl() override;

  SubmissionStatus GetStatus() const override;
  bool WaitHost() const override;

  uint64_t GetSize() const override {
    return size_;
  }

  bool CopyTo(void *destination, uint64_t size) const override;
  void BindSubmission(rhi::ISubmissionToken *submission) override;

 private:
  ObjectPtr<IMetalTemporalBufferLease> lease_;
  uint64_t size_, offset_;
  ObjectPtr<ISubmissionToken> submission_{};
};
}  // namespace grassland::rhi::backend::metal
