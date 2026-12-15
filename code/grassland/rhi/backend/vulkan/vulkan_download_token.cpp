#include "grassland/rhi/backend/vulkan/vulkan_download_token.h"

namespace grassland::rhi::backend::vulkan {
VulkanDownloadTokenImpl::VulkanDownloadTokenImpl(ObjectPtr<IVulkanTemporalBufferLease> lease,
                                                 uint64_t size,
                                                 uint64_t offset)
    : lease_(std::move(lease)),
      size_(size),
      offset_(offset) {
}

VulkanDownloadTokenImpl::~VulkanDownloadTokenImpl() = default;

SubmissionStatus VulkanDownloadTokenImpl::GetStatus() const {
  return submission_ ? submission_->GetStatus() : SUBMISSION_STATUS_PENDING;
}

bool VulkanDownloadTokenImpl::WaitHost() const {
  return submission_ && submission_->WaitHost();
}

bool VulkanDownloadTokenImpl::CopyTo(void *destination, uint64_t size) const {
  return destination && size >= size_ && lease_->Read(destination, size_, offset_);
}

void VulkanDownloadTokenImpl::BindSubmission(rhi::ISubmissionToken *submission) {
  submission_ = ObjectPtr<ISubmissionToken>::Retain(submission);
}

IVulkanDownloadToken *CreateVulkanDownloadToken(ObjectPtr<IVulkanTemporalBufferLease> lease,
                                                uint64_t size,
                                                uint64_t offset) {
  return new VulkanDownloadTokenImpl(std::move(lease), size, offset);
}
}  // namespace grassland::rhi::backend::vulkan
