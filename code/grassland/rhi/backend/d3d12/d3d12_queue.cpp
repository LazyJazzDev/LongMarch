#include "grassland/rhi/backend/d3d12/d3d12_queue.h"

#include <algorithm>
#include <list>
#include <mutex>

#include "grassland/rhi/backend/backend_submission_token.h"
#include "grassland/rhi/backend/d3d12/d3d12_command_context.h"
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/rhi/rhi_queue.h"

namespace grassland::rhi::backend::d3d12 {

rhi::ICommandContext *D3D12QueueImpl::CreateCommandContext() {
  return CreateD3D12CommandContext(this);
}

ID3D12Queue *D3D12QueueImpl::Create(ID3D12Device *device, QueueType type) {
  auto result = std::unique_ptr<D3D12QueueImpl>(new D3D12QueueImpl(device, type));
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = type == QUEUE_TYPE_COMPUTE ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (!Check(device->NativeDevice()->CreateCommandQueue(&desc, IID_PPV_ARGS(&result->queue_)), "Create command queue"))
    return nullptr;
  result->timeline_ = ID3D12Timeline::Create(device);
  if (!result->timeline_)
    return nullptr;
  return result.release();
}

ID3D12CommandQueue *D3D12QueueImpl::NativeQueue() const {
  return queue_.Get();
}

ID3D12Timeline *D3D12QueueImpl::GetTimeline() const {
  return timeline_.Get();
}

bool D3D12QueueImpl::WaitIdle() {
  const auto value = NextSerial();
  return Check(queue_->Signal(timeline_->NativeFence(), value), "Signal idle timeline") &&
         rhi::QueryInterfacePtr<ITimeline>(timeline_.Get())->WaitHost(value);
}

D3D12QueueImpl::D3D12QueueImpl(ID3D12Device *device, QueueType type) {
  InitializeQueue(device, type);
}

ID3D12Queue *ID3D12Queue::Create(ID3D12Device *device, QueueType type) {
  return D3D12QueueImpl::Create(device, type);
}

ObjectPtr<IBackendSubmissionToken> D3D12QueueImpl::Submit(const ObjectPtr<ID3D12CommandContext> &commands,
                                                          const SubmitInfo &info) {
  if (!commands->Seal())
    return {};
  std::vector<D3D12QueueWait> waits;
  waits.reserve(info.waits.size());
  for (const auto &wait : info.waits) {
    auto timeline = rhi::QueryInterfacePtr<ID3D12Timeline>(wait.timeline);
#if !defined(NDEBUG)
    if (!timeline || timeline->Owner() != device_) {
      ReportError(-1, "Submission waits require a timeline from this device.");
      return {};
    }
#endif
    auto fence = timeline->NativeFence();
    auto existing =
        std::find_if(waits.begin(), waits.end(), [fence](const auto &entry) { return entry.fence == fence; });
    if (existing == waits.end())
      waits.push_back({fence, wait.value});
    else
      existing->value = std::max(existing->value, wait.value);
  }
  std::unique_lock<std::mutex> queue_lock(*mutex_);
  const Event signal{rhi::QueryInterfacePtr<ITimeline>(GetTimeline()).Get(), NextSerial()};
  auto completion = ObjectPtr<IBackendSubmissionToken>::Adopt(IBackendSubmissionToken::Create(signal));
  // Register before native submission, while the collector cannot take the list.
  auto entry = pending_.insert(pending_.end(), {signal.value, commands, completion, {}});
  ID3D12CommandContext::SubmitResult result;
  try {
    commands->BindDownloads(rhi::QueryInterfacePtr<rhi::ISubmissionToken>(completion.Get()).Get());
    result = commands->SubmitNative(waits, signal);
    if (result == ID3D12CommandContext::SUBMIT_RESULT_REJECTED) {
      pending_.erase(entry);
      completion->Complete(SUBMISSION_STATUS_FAILED);
      commands->ReleaseDownloads();
      return {};
    }
    entry->failed = result == ID3D12CommandContext::SUBMIT_RESULT_FAILED_IN_FLIGHT;
    if (entry->failed)
      device_->InterruptCollector();
  } catch (...) {
    if (!commands->WasSubmitted()) {
      pending_.erase(entry);
      completion->Complete(SUBMISSION_STATUS_FAILED);
      commands->ReleaseDownloads();
    } else {
      device_->InterruptCollector();
    }
    throw;
  }
  queue_lock.unlock();
  // The caller's context reference keeps it alive while the collector retires it.
  // Next-frame preparation belongs to the Window, not this submission's result.
  if (result == ID3D12CommandContext::SUBMIT_RESULT_SUBMITTED)
    commands->UpdatePresentedImages();
  return result == ID3D12CommandContext::SUBMIT_RESULT_SUBMITTED ? completion : ObjectPtr<IBackendSubmissionToken>{};
}

uint64_t D3D12QueueImpl::SubmitDiscards(std::unique_ptr<D3D12ImageDiscards> discards) {
  std::lock_guard<std::mutex> lock(*mutex_);
  const auto value = NextSerial();
  ID3D12CommandList *list = discards->List();
  // Assist must retain the batch even if the consuming Compute submission fails.
  auto &entry = pending_.emplace_back(Submission{value, {}, {}, std::move(discards)});
  queue_->ExecuteCommandLists(1, &list);
  entry.failed = !Check(queue_->Signal(timeline_->NativeFence(), value), "Signal Assist image initialization");
  // A failed Signal cannot wake the collector through the fence.
  if (entry.failed)
    device_->InterruptCollector();
  return entry.failed ? 0 : value;
}

SubmissionStatus D3D12QueueImpl::PollCompletion(const Submission &submission, uint64_t completed, bool timeline_valid) {
  if (!timeline_valid)
    return SUBMISSION_STATUS_FAILED;
  if (completed >= submission.value)
    return submission.failed ? SUBMISSION_STATUS_FAILED : SUBMISSION_STATUS_COMPLETED;
  if (submission.failed) {
    if (FAILED(device_->NativeDevice()->GetDeviceRemovedReason()))
      return SUBMISSION_STATUS_FAILED;
    // A failed signal does not prove the preceding ExecuteCommandLists finished.
    std::lock_guard<std::mutex> lock(*mutex_);
    if (!Check(queue_->Signal(timeline_->NativeFence(), NextSerial()), "Signal failed submission retirement"))
      device_->InterruptCollector();
  }
  return SUBMISSION_STATUS_PENDING;
}

bool D3D12QueueImpl::CollectCompleted(uint64_t completed, bool timeline_valid) {
  std::list<Submission> work;
  {
    std::lock_guard<std::mutex> lock(*mutex_);
    work.splice(work.end(), pending_);
  }
  // Polling may submit a recovery signal; releasing resources may acquire other
  // backend locks. Neither operation runs under the submission mutex.
  for (auto it = work.begin(); it != work.end();) {
    const auto status = PollCompletion(*it, completed, timeline_valid);
    if (status == SUBMISSION_STATUS_PENDING) {
      ++it;
      continue;
    }
    if (it->commands) {
      it->commands->ReleaseDownloads();
      it->commands.Reset();
      it->completion->Complete(status);
    }
    it = work.erase(it);
  }
  std::lock_guard<std::mutex> lock(*mutex_);
  pending_.splice(pending_.begin(), work);
  return pending_.empty();
}

void D3D12QueueImpl::InitializeQueue(ID3D12Device *device, QueueType type, std::shared_ptr<std::mutex> mutex) {
  device_ = device;
  type_ = type;
  mutex_ = std::move(mutex);
}

std::mutex &D3D12QueueImpl::QueueMutex() {
  return *mutex_;
}

uint64_t D3D12QueueImpl::NextSerial() {
  return ++serial_;
}

ID3D12Device *D3D12QueueImpl::Owner() const {
  return device_;
}

QueueType D3D12QueueImpl::GetType() const {
  return type_;
}
}  // namespace grassland::rhi::backend::d3d12
