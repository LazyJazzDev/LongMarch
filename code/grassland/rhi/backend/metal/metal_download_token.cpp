#include "grassland/rhi/backend/metal/metal_download_token.h"

namespace grassland::rhi::backend::metal {
MetalDownloadTokenImpl::MetalDownloadTokenImpl(ObjectPtr<IMetalTemporalBufferLease> lease,
                                               uint64_t size,
                                               uint64_t offset)
    : lease_(std::move(lease)),
      size_(size),
      offset_(offset) {
}

MetalDownloadTokenImpl::~MetalDownloadTokenImpl() = default;

SubmissionStatus MetalDownloadTokenImpl::GetStatus() const {
  return submission_ ? submission_->GetStatus() : SUBMISSION_STATUS_PENDING;
}

bool MetalDownloadTokenImpl::WaitHost() const {
  return submission_ && submission_->WaitHost();
}

bool MetalDownloadTokenImpl::CopyTo(void *destination, uint64_t size) const {
  return destination && size >= size_ && lease_->Read(destination, size_, offset_);
}

void MetalDownloadTokenImpl::BindSubmission(rhi::ISubmissionToken *submission) {
  submission_ = ObjectPtr<ISubmissionToken>::Retain(submission);
}

IMetalDownloadToken *CreateMetalDownloadToken(ObjectPtr<IMetalTemporalBufferLease> lease,
                                              uint64_t size,
                                              uint64_t offset) {
  return new MetalDownloadTokenImpl(std::move(lease), size, offset);
}
}  // namespace grassland::rhi::backend::metal
