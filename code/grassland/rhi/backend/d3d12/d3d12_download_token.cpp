#include "grassland/rhi/backend/d3d12/d3d12_download_token.h"

namespace grassland::rhi::backend::d3d12 {
D3D12DownloadTokenImpl::D3D12DownloadTokenImpl(ObjectPtr<ID3D12TemporalBufferLease> lease, uint64_t size)
    : D3D12DownloadTokenImpl(std::move(lease), DownloadLayout{0, size, size, 1}) {
}

D3D12DownloadTokenImpl::D3D12DownloadTokenImpl(ObjectPtr<ID3D12TemporalBufferLease> lease, const DownloadLayout &layout)
    : lease_(std::move(lease)),
      layout_(layout) {
}

D3D12DownloadTokenImpl::~D3D12DownloadTokenImpl() = default;

SubmissionStatus D3D12DownloadTokenImpl::GetStatus() const {
  return submission_ ? submission_->GetStatus() : SUBMISSION_STATUS_PENDING;
}

bool D3D12DownloadTokenImpl::WaitHost() const {
  return submission_ && submission_->WaitHost();
}

uint64_t D3D12DownloadTokenImpl::GetSize() const {
  return layout_.row_bytes * layout_.rows;
}

bool D3D12DownloadTokenImpl::CopyTo(void *destination, uint64_t size) const {
  const auto bytes = GetSize();
  if (!destination || size < bytes)
    return false;
  if (layout_.row_pitch == layout_.row_bytes)
    return lease_->Read(destination, bytes, layout_.offset);
  auto output = static_cast<uint8_t *>(destination);
  for (uint32_t y = 0; y < layout_.rows; ++y) {
    auto row = output + y * layout_.row_bytes;
    if (!lease_->Read(row, layout_.row_bytes, layout_.offset + y * layout_.row_pitch))
      return false;
  }
  return true;
}

void D3D12DownloadTokenImpl::BindSubmission(rhi::ISubmissionToken *submission) {
  submission_ = ObjectPtr<ISubmissionToken>::Retain(submission);
}

ID3D12DownloadToken *CreateD3D12DownloadToken(ObjectPtr<ID3D12TemporalBufferLease> lease, uint64_t size) {
  return new D3D12DownloadTokenImpl(std::move(lease), size);
}

ID3D12DownloadToken *CreateD3D12DownloadToken(ObjectPtr<ID3D12TemporalBufferLease> lease,
                                              const DownloadLayout &layout) {
  return new D3D12DownloadTokenImpl(std::move(lease), layout);
}
}  // namespace grassland::rhi::backend::d3d12
