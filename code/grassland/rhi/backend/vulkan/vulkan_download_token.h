#pragma once
#include "grassland/rhi/backend/backend_download_token.h"
#include "grassland/rhi/backend/vulkan/vulkan_temporal_buffer_pool.h"
#include "grassland/rhi/backend/vulkan/vulkan_util.h"

namespace grassland::rhi::backend::vulkan {
class IVulkanDownloadToken : public IObject {
 public:
  virtual void BindSubmission(rhi::ISubmissionToken *submission) = 0;
};

IVulkanDownloadToken *CreateVulkanDownloadToken(ObjectPtr<IVulkanTemporalBufferLease> lease,
                                                uint64_t size,
                                                uint64_t offset = 0);

}  // namespace grassland::rhi::backend::vulkan

LONGMARCH_RHI_INTERFACE(grassland::rhi::backend::vulkan::IVulkanDownloadToken,
                        grassland::rhi::IObject,
                        "3f66ba7b-d5cc-45bb-a829-d4840a94feb1")

namespace grassland::rhi::backend::vulkan {
class VulkanDownloadTokenImpl final : public Object<rhi::IDownloadToken, IVulkanDownloadToken> {
 public:
  VulkanDownloadTokenImpl(ObjectPtr<IVulkanTemporalBufferLease> lease, uint64_t size, uint64_t offset);
  ~VulkanDownloadTokenImpl() override;

  SubmissionStatus GetStatus() const override;
  bool WaitHost() const override;

  uint64_t GetSize() const override {
    return size_;
  }

  bool CopyTo(void *destination, uint64_t size) const override;
  void BindSubmission(rhi::ISubmissionToken *submission) override;

 private:
  ObjectPtr<IVulkanTemporalBufferLease> lease_;
  uint64_t size_, offset_;
  ObjectPtr<ISubmissionToken> submission_{};
};
}  // namespace grassland::rhi::backend::vulkan
