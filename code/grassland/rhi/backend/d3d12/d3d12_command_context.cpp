#include "grassland/rhi/backend/d3d12/d3d12_command_context.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <system_error>
#include <unordered_map>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/backend_download_token.h"
#include "grassland/rhi/backend/backend_glfw_helper.h"
#include "grassland/rhi/backend/backend_submission_token.h"
#include "grassland/rhi/backend/backend_window.h"
#include "grassland/rhi/backend/d3d12/d3d12_acceleration_structure.h"
#include "grassland/rhi/backend/d3d12/d3d12_buffer.h"
#include "grassland/rhi/backend/d3d12/d3d12_compute_program.h"
#include "grassland/rhi/backend/d3d12/d3d12_download_token.h"
#include "grassland/rhi/backend/d3d12/d3d12_program.h"
#include "grassland/rhi/backend/d3d12/d3d12_queue.h"
#include "grassland/rhi/backend/d3d12/d3d12_ray_tracing_program.h"
#include "grassland/rhi/backend/d3d12/d3d12_swap_chain_image.h"
#include "grassland/rhi/backend/d3d12/d3d12_util.h"
#include "grassland/rhi/backend/d3d12/d3d12_window.h"
#include "grassland/rhi/rhi_acceleration_structure.h"
#include "grassland/rhi/rhi_command_context.h"
#include "grassland/rhi/rhi_image.h"
#include "grassland/rhi/rhi_program.h"
#include "grassland/rhi/rhi_queue.h"
#include "grassland/rhi/rhi_ray_tracing_program.h"

namespace grassland::rhi::backend::d3d12 {

D3D12CommandContextImpl::D3D12CommandContextImpl(ID3D12Queue *queue) : device_(queue->Owner()) {
  compute_queue_ = rhi::QueryInterfacePtr<rhi::IQueue>(queue)->GetType() == QUEUE_TYPE_COMPUTE;
  InitializeCommandContext(queue);
}

D3D12CommandContextImpl::~D3D12CommandContextImpl() {
  if (init_list_)
    device_->RecycleCommandResources(std::move(init_allocator_), std::move(init_list_));
  if (reusable_) {
    if (!closed_)
      reusable_ = SUCCEEDED(list_->Close());
    if (reusable_) {
      device_->RecycleCommandResources(std::move(allocator_), std::move(list_));
      return;
    }
  }
}

ICommandContext *D3D12CommandContextImpl::Create(ID3D12Queue *queue) {
  auto object = std::unique_ptr<D3D12CommandContextImpl>(new D3D12CommandContextImpl(queue));
  object->reusable_ =
      object->device_->AcquireCommandResources(object->allocator_, object->list_, queue->NativeQueue()->GetDesc().Type);
  if (!object->reusable_)
    return nullptr;
  if (object->device_->GetPhysicalDevice().ray_tracing_pipeline_feature ||
      object->device_->GetPhysicalDevice().ray_query_feature) {
    if (FAILED(object->list_.As(&object->ray_list_)))
      return nullptr;
  }
  return object.release();
}

bool D3D12CommandContextImpl::ResourceState::Covers(const LayerRange &request) const {
  if (!ranges)
    return false;
  for (const auto &range : *ranges)
    if (range.state == request.state && range.first <= request.first && range.end >= request.end &&
        (range.mips & request.mips) == request.mips)
      return true;
  return false;
}

void D3D12CommandContextImpl::ResourceState::TrackLayers(LayerRange request, bool partial) {
  const bool cache = partial && request.end - request.first > 1;
  if (!ranges) {
    if (!cache)
      return;
    ranges = std::make_unique<LayerRanges>();
  }
  auto *slot = &ranges->front();
  for (auto &range : *ranges) {
    // A different state invalidates only intersecting layers and mip levels.
    if (range.state != request.state && request.first < range.end && range.first < request.end)
      range.mips &= ~request.mips;
    // Overlapping read-only views can share one interval, regardless of binding order.
    if (cache && range.state == request.state && range.mips == request.mips && request.first <= range.end &&
        range.first <= request.end) {
      request.first = std::min(request.first, range.first);
      request.end = std::max(request.end, range.end);
      range.mips = 0;
    }
    if (slot->mips && (!range.mips || range.end - range.first < slot->end - slot->first))
      slot = &range;
  }
  // Prefer retaining wide ranges where an uncached scan costs the most.
  if (cache && (!slot->mips || request.end - request.first >= slot->end - slot->first))
    *slot = request;
}

bool D3D12CommandContextImpl::TransitionResource(ID3D12Resource *resource,
                                                 D3D12_RESOURCE_STATES state,
                                                 D3D12_RESOURCE_STATES default_state,
                                                 uint32_t first_mip,
                                                 uint32_t mip_count,
                                                 uint32_t first_layer,
                                                 uint32_t layer_count,
                                                 ID3D12Image *image,
                                                 bool initializes_view) {
  // Upload heaps stay in GENERIC_READ; compatible reads need no transition.
  if (default_state == D3D12_RESOURCE_STATE_GENERIC_READ) {
#if !defined(NDEBUG)
    if ((state & default_state) != state) {
      recording_failed_ = true;
      ReportError(-1, "Upload buffers only support GPU read usages.");
      return false;
    }
#endif
    return true;
  }
  const auto desc = resource->GetDesc();
  const uint32_t levels = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? 1 : desc.MipLevels;
  // Volume Z is part of a mip, not a separate array layer.
  const uint32_t layers = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D ? desc.DepthOrArraySize : 1;
  const uint32_t planes =
      desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || desc.Format == DXGI_FORMAT_R24G8_TYPELESS ? 2 : 1;
#if !defined(NDEBUG)
  if (first_mip >= levels || mip_count > levels - first_mip || first_layer >= layers ||
      layer_count > layers - first_layer) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!mip_count)
    mip_count = levels - first_mip;
  if (!layer_count)
    layer_count = layers - first_layer;
  auto [entry, inserted] = resource_states_.try_emplace(resource);
  auto &tracked = entry->second;
  auto &states = tracked.current;
  if (inserted) {
    states.assign(levels * planes * layers, default_state);
    tracked.default_state = default_state;
    if (image && image->PendingInitialization() != ImageInitialization::None)
      pending_images_.push_back({image, &tracked});
  }
  static_assert(D3D12_REQ_MIP_LEVELS * D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION * 2 <= UINT16_MAX);
  if (layers > 1) {
    static_assert(D3D12_REQ_MIP_LEVELS <= 16);
    const auto mask = static_cast<uint16_t>(((1u << mip_count) - 1) << first_mip);
    auto matches = [&](uint32_t layer) {
      const auto begin = states.begin() + layer * levels + first_mip;
      return std::all_of(begin, begin + mip_count, [state](auto s) { return s == state; });
    };
    if ((!(tracked.split_mips & mask) && matches(0)) || (layer_count == 1 && matches(first_layer)))
      return true;
    const ResourceState::LayerRange request{static_cast<uint16_t>(first_layer),
                                            static_cast<uint16_t>(first_layer + layer_count), mask, state};
    const bool partial = layer_count < layers;
    if (partial && layer_count > 1 && tracked.Covers(request))
      return true;
    tracked.TrackLayers(request, partial);
    if (partial) {
      tracked.split_mips |= mask;
    } else {
      tracked.split_mips &= ~mask;
      // Only an all-mip, all-layer request with one source state can be
      // expressed as a single barrier. Partial transfers never take this path.
      if (mip_count == levels &&
          std::all_of(states.begin(), states.end(), [&](auto s) { return s == states.front(); })) {
        if (states.front() != state) {
          if (initializes_view && states.front() == D3D12_RESOURCE_STATE_COMMON)
            tracked.initialized_subresources = static_cast<uint16_t>(states.size());
          D3D12_RESOURCE_BARRIER barrier{};
          barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, states.front(), state};
          list_->ResourceBarrier(1, &barrier);
          std::fill(states.begin(), states.end(), state);
        }
        return true;
      }
    }
  }
  for (uint32_t plane = 0; plane < planes; ++plane) {
    for (uint32_t layer = first_layer; layer < first_layer + layer_count; ++layer) {
      for (uint32_t mip = first_mip; mip < first_mip + mip_count; ++mip) {
        const uint32_t index = (plane * layers + layer) * levels + mip;
        auto &current = states[index];
        if (current != state) {
          // Allocated images only return to COMMON at EndRecording. Count each
          // subresource once if its first use is a full copy, clear or discard.
          if (initializes_view && current == D3D12_RESOURCE_STATE_COMMON)
            ++tracked.initialized_subresources;
          // Array uploads immediately copy into this color subresource. Let COMMON
          // promote on the copy and track COPY_DEST for the next explicit transition.
          if (current == D3D12_RESOURCE_STATE_COMMON && ((desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
                                                          (state & D3D12_RESOURCE_STATE_GENERIC_READ) == state) ||
                                                         (layers > 1 && state == D3D12_RESOURCE_STATE_COPY_DEST))) {
            current = state;
            continue;
          }
          D3D12_RESOURCE_BARRIER barrier{};
          barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          barrier.Transition.pResource = resource;
          barrier.Transition.Subresource = index;
          barrier.Transition.StateBefore = current;
          barrier.Transition.StateAfter = state;
          list_->ResourceBarrier(1, &barrier);
          current = state;
        }
      }
    }
  }
  return true;
}

bool D3D12CommandContextImpl::RequireGraphicsQueue() {
  if (!compute_queue_)
    return true;
  recording_failed_ = true;
  ReportError(-1, "Graphics commands and depth clears are unavailable on a Compute queue.");
  return false;
}

namespace {
bool SupportsColorView(ID3D12Image *image, const ImageDesc &desc) {
  return IsSingleLayer2D(desc) || (image->NativeImage()->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
}

void DiscardColor(ID3D12GraphicsCommandList *list, ID3D12Image *image, const ColorAttachmentInfo &color) {
  D3D12_DISCARD_REGION region{};
  region.FirstSubresource = color.mip_level + color.slice * color.color_attachment->GetDesc().mip_levels;
  region.NumSubresources = 1;
  list->DiscardResource(image->NativeImage(), &region);
}
}  // namespace

D3D12_CPU_DESCRIPTOR_HANDLE D3D12CommandContextImpl::ColorView(ID3D12Image *image,
                                                               const ImageDesc &desc,
                                                               const ImageView &view,
                                                               UINT slot) {
  const bool single_layer = IsSingleLayer2D(desc);
  if (single_layer && !view.base_mip)
    return image->AttachmentView();
  // RTV descriptors are consumed while recording. Keep one scratch slot per
  // simultaneous attachment, independent of the number of layers and mips.
  if (!color_views_) {
    color_views_ = device_->RTVPool().Acquire(D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT);
    if (!color_views_) {
      recording_failed_ = true;
      return {};
    }
  }
  const auto rtv = ColorImageView(desc, view);
  auto handle = color_views_->CPU(slot);
  device_->NativeDevice()->CreateRenderTargetView(image->NativeImage(), &rtv, handle);
  return handle;
}

bool D3D12CommandContextImpl::CmdClearImage(const ImageView &requested, const ClearValue &value) {
  auto view = requested;
  if (!NormalizeClearView(view)) {
    recording_failed_ = true;
    return false;
  }
  const auto native = rhi::QueryInterfacePtr<ID3D12Image>(view.image).Get();
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
  if (!native || native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue())) {
    recording_failed_ = true;
    ReportError(-1, "CmdClearImage requires a valid image from this device.");
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  const auto format = view.image->GetDesc().format;
  if (!IsDepthFormat(format))
    return ClearColor(native, view, value.color);
  if (!RequireGraphicsQueue() || !TransitionResource(native->NativeImage(), D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                                     native->DefaultState(), 0, 1, 0, 1, native, true))
    return false;
  auto flags = D3D12_CLEAR_FLAG_DEPTH;
  if (HasStencil(format))
    flags = static_cast<D3D12_CLEAR_FLAGS>(flags | D3D12_CLEAR_FLAG_STENCIL);
  list_->ClearDepthStencilView(native->AttachmentView(), flags, value.depth_stencil.depth,
                               static_cast<UINT8>(value.depth_stencil.stencil), 0, nullptr);
  return true;
}

bool D3D12CommandContextImpl::ClearColor(ID3D12Image *image,
                                         const ImageView &view,
                                         const ClearColorValue &value,
                                         D3D12_CPU_DESCRIPTOR_HANDLE target) {
  const auto &desc = view.image->GetDesc();
  const auto format = desc.format;
  const bool signed_integer = IsSignedIntegerFormat(format);
  const bool floating = !signed_integer && !IsUnsignedIntegerFormat(format);
  auto transition = [&](D3D12_RESOURCE_STATES state) {
    return TransitionResource(image->NativeImage(), state, image->DefaultState(), view.base_mip, view.mip_count,
                              view.base_layer, view.layer_count, image, true);
  };
  if (floating && !compute_queue_ && (target.ptr || SupportsColorView(image, desc))) {
    if (!transition(D3D12_RESOURCE_STATE_RENDER_TARGET))
      return false;
    auto level = view;
    for (uint32_t i = 0; i < view.mip_count; ++i, ++level.base_mip) {
      auto rtv = target.ptr ? target : ColorView(image, desc, level, 0);
      if (!rtv.ptr)
        return false;
      list_->ClearRenderTargetView(rtv, value.float32.data(), 0, nullptr);
    }
    return true;
  }
  if (!image->SupportsStorage()) {
    recording_failed_ = true;
    ReportError(-1, "D3D12 image clear requires UAV support on this queue.");
    return false;
  }
  const auto pixel_size = ImageFormatSize(format);
  const uint32_t component_size =
      pixel_size > 4 || format == IMAGE_FORMAT_R32_UINT || format == IMAGE_FORMAT_R32_INT ? 4 : 1;
  std::array<UINT, 4> integers{};
  for (size_t i = 0; !floating && i < integers.size(); ++i) {
    integers[i] = signed_integer ? static_cast<UINT>(value.int32[i]) : value.uint32[i];
    // Supply the native-width bit pattern, not a sign-extended uint32, to the
    // unsigned clear operation for 8-bit signed views.
    if (component_size == 1)
      integers[i] &= 0xff;
  }
  // CPU descriptors are consumed immediately. Append the GPU copies to the
  // same immutable page as the bound tables and only switch heaps on rollover.
  if (!clear_views_ || clear_views_->Count() < view.mip_count) {
    clear_views_ = device_->ResourceDescriptorStorage().Acquire(view.mip_count);
    if (!clear_views_) {
      recording_failed_ = true;
      return false;
    }
  }
  auto &cursor = descriptor_used_[0];
  if (!descriptor_pages_[0] || view.mip_count > descriptor_pages_[0]->Count() - cursor) {
    if (!GrowDescriptorPage(0, view.mip_count))
      return false;
    BindDescriptorHeaps();
  }
  if (!transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    return false;
  ImageSubresourceRange level{view.base_mip, 1, view.base_layer, view.layer_count};
  for (uint32_t i = 0; i < view.mip_count; ++i, ++level.base_mip) {
    const auto uav = StorageImageView(desc, level, desc.depth_or_layers > 1);
    device_->NativeDevice()->CreateUnorderedAccessView(image->NativeImage(), nullptr, &uav, clear_views_->CPU(i));
  }
  auto visible = descriptor_pages_[0];
  device_->NativeDevice()->CopyDescriptorsSimple(view.mip_count, visible->CPU(cursor), clear_views_->CPU(),
                                                 D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  // UAV clears are compute-like and need ordering even if the state was already UAV.
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.UAV.pResource = image->NativeImage();
  list_->ResourceBarrier(1, &barrier);
  for (uint32_t i = 0; i < view.mip_count; ++i) {
    if (floating)
      list_->ClearUnorderedAccessViewFloat(visible->GPU(cursor + i), clear_views_->CPU(i), image->NativeImage(),
                                           value.float32.data(), 0, nullptr);
    else
      list_->ClearUnorderedAccessViewUint(visible->GPU(cursor + i), clear_views_->CPU(i), image->NativeImage(),
                                          integers.data(), 0, nullptr);
  }
  cursor += view.mip_count;
  return !target.ptr || transition(D3D12_RESOURCE_STATE_RENDER_TARGET);
}

bool D3D12CommandContextImpl::CmdPresent(rhi::IWindow *window) {
  if (!RequireGraphicsQueue())
    return false;
  const auto target = rhi::QueryInterfacePtr<ID3D12Window>(window).Get();
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
  if (!target || target->DeviceIdentity() != device_ || target->OwnerQueue() != OwnerQueue() ||
      !glfw::IsWindowThread()) {
    recording_failed_ = true;
    ReportError(-1, "CmdPresent requires a window from this device on the window thread.");
    return false;
  }
  for (const auto &present : presents_) {
    if (present.first == target) {
      recording_failed_ = true;
      ReportError(-1, "A context can present each window only once.");
      return false;
    }
  }
#endif
  ObjPtr<IImage> frame_image = window->GetNextImage();
  auto frame = rhi::QueryInterfacePtr<ID3D12SwapChainImage>(frame_image.Get());
  if (!frame)
    return false;
  if (!RetainResource(frame.Get()))
    return false;
  if (!target->RecordImGui(this, frame_image.Get())) {
    recording_failed_ = true;
    return false;
  }
  presents_.emplace_back(target, frame.Get());

  return TransitionResource(frame->NativeImage(), D3D12_RESOURCE_STATE_PRESENT, frame->DefaultState());
}

bool D3D12CommandContextImpl::EndRecording() {
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
#endif
  // Each submission makes one ExecuteCommandLists call. Buffers decay to COMMON after
  // ExecuteCommandLists, including explicitly transitioned buffers. Do not force
  // a GPU synchronization for that free decay. Other defaults still need restoring.
  for (auto &entry : resource_states_) {
    if (entry.second.default_state == D3D12_RESOURCE_STATE_COMMON &&
        entry.first->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
      continue;
    if (!TransitionResource(entry.first, entry.second.default_state, entry.second.default_state))
      return false;
  }
  closed_ = Check(list_->Close(), "CommandList::Close");
  reusable_ = closed_;
  return closed_;
}

bool D3D12CommandContextImpl::PrepareImageInitialization() {
  // An earlier submission may have initialized an image after this list was
  // recorded. Discarding it again would destroy data written by that submission.
  ComPtr<ID3D12GraphicsCommandList> init;
  for (const auto &[image, tracked] : pending_images_) {
    const auto pending = image->PendingInitialization();
    if (pending == ImageInitialization::None)
      continue;
    if (compute_queue_ && !image->SupportsStorage()) {
      ReportError(-1, "D3D12 render targets and depth images without UAV support require first use on Main or Assist.");
      return false;
    }
    if (pending == ImageInitialization::DirectOnly || tracked->initialized_subresources == tracked->current.size())
      continue;
    if (!init && !device_->AcquireCommandResources(init_allocator_, init, list_->GetType()))
      return false;
    auto resource = image->NativeImage();
    const auto state = compute_queue_ ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                       : (resource->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
                           ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                           : D3D12_RESOURCE_STATE_RENDER_TARGET;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, state};
    init->ResourceBarrier(1, &barrier);
    init->DiscardResource(resource, nullptr);
    std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
    init->ResourceBarrier(1, &barrier);
  }
  if (init && !Check(init->Close(), "Close image initialization list"))
    return false;
  init_list_ = std::move(init);
  return true;
}

ID3D12CommandContext::SubmitResult D3D12CommandContextImpl::SubmitNative(const SubmitInfo &info, Event signal) {
  auto queue = queue_;
#if !defined(NDEBUG)
  if (!presents_.empty() && !glfw::IsWindowThread()) {
    ReportError(-1, "Present must run on the window thread.");
    return SUBMIT_RESULT_REJECTED;
  }
  for (const auto &present : presents_) {
    if (!rhi::QueryInterfacePtr<IImage>(present.second)->IsValid())
      return SUBMIT_RESULT_REJECTED;
  }
#endif
  {
    if (!pending_images_.empty() && !PrepareImageInitialization())
      return SUBMIT_RESULT_REJECTED;
    for (const auto &wait : info.waits) {
      auto timeline = rhi::QueryInterfacePtr<ID3D12Timeline>(wait.timeline).Get();
      if (!Check(queue->NativeQueue()->Wait(timeline->NativeFence(), wait.value), "Queue::Wait"))
        return SUBMIT_RESULT_REJECTED;
    }
    submission_failed_ = true;
    ID3D12CommandList *lists[] = {init_list_.Get(), list_.Get()};
    queue->NativeQueue()->ExecuteCommandLists(init_list_ ? 2 : 1, init_list_ ? lists : lists + 1);
    MarkSubmitted();
    for (const auto &pending : pending_images_)
      pending.image->MarkInitialized();
    for (auto &entry : as_dependencies_)
      entry.first->CommitDependencies(std::move(entry.second));
    as_dependencies_.clear();
    bool presented = true;
    for (const auto &present : presents_) {
      if (!Check(present.second->Present(), "Swapchain::Present"))
        presented = false;
    }
    submission_failed_ =
        !Check(queue->NativeQueue()->Signal(queue->GetTimeline()->NativeFence(), signal.value), "Queue::Signal");
    if (!presented)
      submission_failed_ = true;
  }
  if (submission_failed_)
    return SUBMIT_RESULT_FAILED_IN_FLIGHT;
  return SUBMIT_RESULT_SUBMITTED;
}

void D3D12CommandContextImpl::UpdatePresentedImages() {
  for (const auto &present : presents_) {
    if (!present.first->UpdateNextImage()) {
      ReportError(-1, "Failed to prepare the next swapchain image after submission.");
    }
  }
}

SubmissionStatus D3D12CommandContextImpl::PollCompletion(Event signal, uint64_t completed, bool timeline_valid) {
  auto queue = queue_;
  if (!timeline_valid)
    return SUBMISSION_STATUS_FAILED;
  if (completed >= signal.value)
    return submission_failed_ ? SUBMISSION_STATUS_FAILED : SUBMISSION_STATUS_COMPLETED;
  if (submission_failed_) {
    if (FAILED(device_->NativeDevice()->GetDeviceRemovedReason()))
      return SUBMISSION_STATUS_FAILED;
    // A failed signal does not prove the preceding ExecuteCommandLists finished.
    // Retry with a new monotonically ordered value, without blocking other queues.
    std::lock_guard<std::mutex> lock(queue->QueueMutex());
    Check(queue->NativeQueue()->Signal(queue->GetTimeline()->NativeFence(), queue->NextSerial()),
          "Signal failed submission retirement");
  }
  return SUBMISSION_STATUS_PENDING;
}

bool D3D12CommandContextImpl::CmdUploadBuffer(IBuffer *buffer, uint64_t offset, const void *data, uint64_t size) {
  auto native = rhi::QueryInterfacePtr<ID3D12Buffer>(buffer).Get();
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
  assert(!native || native->Owner() == device_);
  if (!native || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;

  if (!data || !size || offset > buffer->GetDesc().size || size > buffer->GetDesc().size - offset) {
    recording_failed_ = true;
    return false;
  }
  auto upload = device_->UploadPool().Acquire(size);
  if (!upload) {
    recording_failed_ = true;
    return false;
  }
  if (!upload->Write(data, size)) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(upload.Get()))
    return false;
  if (!TransitionResource(native->NativeBuffer(), D3D12_RESOURCE_STATE_COPY_DEST, native->DefaultState()))
    return false;
  list_->CopyBufferRegion(native->NativeBuffer(), offset, upload->NativeBuffer(), 0, size);
  return true;
}

bool D3D12CommandContextImpl::CmdCopyBuffer(IBuffer *source,
                                            uint64_t source_offset,
                                            IBuffer *destination,
                                            uint64_t destination_offset,
                                            uint64_t size) {
  auto src = rhi::QueryInterfacePtr<ID3D12Buffer>(source).Get();
  auto dst = rhi::QueryInterfacePtr<ID3D12Buffer>(destination).Get();
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
  assert(!src || src->Owner() == device_);
  assert(!dst || dst->Owner() == device_);
  if (!src || !dst || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (src == dst || !size || source_offset > source->GetDesc().size || size > source->GetDesc().size - source_offset ||
      destination_offset > destination->GetDesc().size || size > destination->GetDesc().size - destination_offset) {
    recording_failed_ = true;
    return false;
  }
  return CopyBuffer(src, source_offset, dst, destination_offset, size);
}

bool D3D12CommandContextImpl::CopyBuffer(ID3D12Buffer *src,
                                         uint64_t source_offset,
                                         ID3D12Buffer *dst,
                                         uint64_t destination_offset,
                                         uint64_t size) {
  if (!RetainResource(src))
    return false;
  if (!RetainResource(dst))
    return false;
  if (!TransitionResource(src->NativeBuffer(), D3D12_RESOURCE_STATE_COPY_SOURCE, src->DefaultState()))
    return false;
  if (!TransitionResource(dst->NativeBuffer(), D3D12_RESOURCE_STATE_COPY_DEST, dst->DefaultState()))
    return false;
  list_->CopyBufferRegion(dst->NativeBuffer(), destination_offset, src->NativeBuffer(), source_offset, size);
  return true;
}

bool D3D12CommandContextImpl::CmdGenerateMipmaps(IImage *image, uint32_t base_mip, uint32_t mip_count) {
  auto native = rhi::QueryInterfacePtr<ID3D12Image>(image);
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !native || !image->IsValid() || native->DeviceIdentity() != device_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_ || !native->SupportsStorage() ||
      !device_->GetPhysicalDevice().format_features[image->GetDesc().format].mip_compute_generation) {
    recording_failed_ = true;
    return false;
  }
  if (!GenerateMipChain(this, rhi::QueryInterfacePtr<IDevice>(device_).Get(), image, base_mip, mip_count, mip_program_,
                        mip_sampler_)) {
    recording_failed_ = true;
    return false;
  }
  return true;
}

bool D3D12CommandContextImpl::CmdBindComputeProgram(IComputeProgram *program) {
  auto native = rhi::QueryInterfacePtr<ID3D12ComputeProgram>(program).Get();
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !native || native->Owner() != device_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  native_program_ = native;
  compute_active_ = true;
  ray_program_ = nullptr;
  program_ = nullptr;
  binding_layout_ = &program->GetDesc().pipeline_layout;
  groups_.assign(binding_layout_->groups.size(), {});
  tables_dirty_ = true;
  list_->SetPipelineState(native->NativePipeline());
  list_->SetComputeRootSignature(native->NativeRootSignature());
  return true;
}

bool D3D12CommandContextImpl::CmdDispatch(uint32_t x, uint32_t y, uint32_t z) {
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !compute_active_ || ray_program_) {
    recording_failed_ = true;
    return false;
  }
  if (x > 65535 || y > 65535 || z > 65535) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!PrepareGroups())
    return false;
  list_->Dispatch(x, y, z);
  return true;
}

bool D3D12CommandContextImpl::CmdBindProgram(IProgram *program) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<ID3D12Program>(program).Get();
#if !defined(NDEBUG)
  if (!native || native->Owner() != device_ || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  vertex_buffers_.assign(program->GetDesc().vertex_bindings.size(), nullptr);

  groups_.assign(program->GetDesc().pipeline_layout.groups.size(), {});

  tables_dirty_ = true;
  program_ = program;
  native_program_ = native;
  compute_active_ = false;
  ray_program_ = nullptr;
  binding_layout_ = &program->GetDesc().pipeline_layout;
  list_->OMSetStencilRef(program->GetDesc().depth_stencil.stencil_reference);
  list_->SetPipelineState(native->NativePipeline());
  list_->SetGraphicsRootSignature(native->NativeRootSignature());
  list_->IASetPrimitiveTopology(NativePrimitiveTopology(program->GetDesc().topology));
  return true;
}

bool D3D12CommandContextImpl::CmdBeginRendering(const RenderingInfo &input) {
  if (!RequireGraphicsQueue())
    return false;
  uint32_t width, height;
  RenderingInfo storage;
  const auto *resolved = ResolveRendering(input, storage, width, height);
  if (sealed_ || rendering_active_ || !resolved) {
    recording_failed_ = true;
    return false;
  }
  const auto &info = *resolved;
  auto retain = [&](IImage *image, IImageView *view, D3D12_CPU_DESCRIPTOR_HANDLE &descriptor) -> ID3D12Image * {
    auto native = rhi::QueryInterfacePtr<ID3D12Image>(image);
    if (!native || native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue())) {
      recording_failed_ = true;
      return nullptr;
    }
    if (view) {
      auto attachment = rhi::QueryInterfacePtr<ID3D12ImageView>(view);
      if (!attachment || !RetainResource(view)) {
        recording_failed_ = true;
        return nullptr;
      }
      descriptor = attachment->Descriptor();
    } else if (!RetainResource(image)) {
      recording_failed_ = true;
      return nullptr;
    }
    return native.Get();
  };
  std::array<D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT> colors;
  auto count = static_cast<UINT>(info.color_attachments.size());
  for (UINT i = 0; i < count; ++i) {
    const auto &attachment = info.color_attachments[i];
    auto image = retain(attachment.color_attachment, attachment.view, colors[i]);
    const auto &desc = attachment.color_attachment->GetDesc();
    if (!image || !SupportsColorView(image, desc)) {
      recording_failed_ = true;
      return false;
    }
    const ImageView view{attachment.color_attachment, attachment.mip_level, 1, attachment.slice, 1};
    if (!attachment.view)
      colors[i] = ColorView(image, desc, view, i);
    if (!colors[i].ptr)
      return false;
    if (attachment.load_op == ATTACHMENT_LOAD_OP_CLEAR) {
      if (!ClearColor(image, view, attachment.clear_value, colors[i]))
        return false;
    } else {
      const bool discard = attachment.load_op == ATTACHMENT_LOAD_OP_DISCARD;
      if (!TransitionResource(image->NativeImage(), D3D12_RESOURCE_STATE_RENDER_TARGET, image->DefaultState(),
                              attachment.mip_level, 1, attachment.slice, 1, image, discard))
        return false;
      if (discard)
        DiscardColor(list_.Get(), image, attachment);
    }
  }
  const auto &ds = info.depth_stencil;
  D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
  if (ds.image) {
    auto depth = retain(ds.image, ds.view, dsv);
    const bool stencil = HasStencil(ds.image->GetDesc().format);
    UINT flags = ds.depth_load_op == ATTACHMENT_LOAD_OP_CLEAR ? D3D12_CLEAR_FLAG_DEPTH : 0;
    if (stencil && ds.stencil_load_op == ATTACHMENT_LOAD_OP_CLEAR)
      flags |= D3D12_CLEAR_FLAG_STENCIL;
    const bool clear = flags == (stencil ? D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL : D3D12_CLEAR_FLAG_DEPTH);
    if (!depth || !TransitionResource(depth->NativeImage(), D3D12_RESOURCE_STATE_DEPTH_WRITE, depth->DefaultState(), 0,
                                      1, 0, 1, depth, clear))
      return false;
    if (!ds.view)
      dsv = depth->AttachmentView();
    if (flags)
      list_->ClearDepthStencilView(dsv, static_cast<D3D12_CLEAR_FLAGS>(flags), ds.clear_value.depth,
                                   static_cast<UINT8>(ds.clear_value.stencil), 0, nullptr);
  }
  rendering_ = info;
  list_->OMSetRenderTargets(count, colors.data(), FALSE, ds.image ? &dsv : nullptr);
  rendering_active_ = true;
  return true;
}

bool D3D12CommandContextImpl::CmdEndRendering() {
  if (!RequireGraphicsQueue())
    return false;
  if (sealed_ || !rendering_active_ || recording_failed_) {
    recording_failed_ = true;
    return false;
  }
  for (const auto &color : rendering_.color_attachments)
    if (color.store_op == ATTACHMENT_STORE_OP_DISCARD)
      DiscardColor(list_.Get(), rhi::QueryInterfacePtr<ID3D12Image>(color.color_attachment).Get(), color);
  list_->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
  rendering_active_ = false;
  rendering_.color_attachments.clear();
  rendering_.depth_stencil = {};
  return true;
}

bool D3D12CommandContextImpl::CmdBindVertexBuffer(uint32_t binding, IBuffer *buffer, uint64_t offset) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<ID3D12Buffer>(buffer).Get();
#if !defined(NDEBUG)
  assert(!native || native->Owner() == device_);
  if (!native || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  if (!program_ || binding >= program_->GetDesc().vertex_bindings.size() || offset >= buffer->GetDesc().size) {
    recording_failed_ = true;
    return false;
  }
  if (buffer->GetDesc().size - offset > UINT_MAX) {
    recording_failed_ = true;
    return false;
  }
  if (!TransitionResource(native->NativeBuffer(), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                          native->DefaultState()))
    return false;
  D3D12_VERTEX_BUFFER_VIEW view{native->NativeBuffer()->GetGPUVirtualAddress() + offset,
                                static_cast<UINT>(buffer->GetDesc().size - offset),
                                program_->GetDesc().vertex_bindings[binding].stride};
  list_->IASetVertexBuffers(binding, 1, &view);
  vertex_buffers_[binding] = native;
  return true;
}

bool D3D12CommandContextImpl::CmdBindIndexBuffer(IBuffer *buffer, IndexFormat format, uint64_t offset) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<ID3D12Buffer>(buffer).Get();
#if !defined(NDEBUG)
  assert(!native || native->Owner() == device_);
  if (!native || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  if (format != INDEX_FORMAT_UINT16 && format != INDEX_FORMAT_UINT32) {
    recording_failed_ = true;
    return false;
  }
  auto alignment = format == INDEX_FORMAT_UINT16 ? 2u : 4u;
  if (offset >= buffer->GetDesc().size || offset % alignment) {
    recording_failed_ = true;
    return false;
  }
  if (buffer->GetDesc().size - offset > UINT_MAX) {
    recording_failed_ = true;
    return false;
  }
  if (!TransitionResource(native->NativeBuffer(), D3D12_RESOURCE_STATE_INDEX_BUFFER, native->DefaultState()))
    return false;
  D3D12_INDEX_BUFFER_VIEW view{native->NativeBuffer()->GetGPUVirtualAddress() + offset,
                               static_cast<UINT>(buffer->GetDesc().size - offset),
                               format == INDEX_FORMAT_UINT16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
  list_->IASetIndexBuffer(&view);
  index_buffer_ = native;
  index_bound_ = true;
  return true;
}

bool D3D12CommandContextImpl::CmdSetViewport(const Viewport &viewport) {
  if (!RequireGraphicsQueue())
    return false;
#if !defined(NDEBUG)
  if (sealed_ || viewport.width <= 0 || viewport.height <= 0) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  D3D12_VIEWPORT native{viewport.x,      viewport.y,         viewport.width,
                        viewport.height, viewport.min_depth, viewport.max_depth};
  list_->RSSetViewports(1, &native);
  viewport_set_ = true;
  return true;
}

bool D3D12CommandContextImpl::CmdSetScissor(const Scissor &scissor) {
  if (!RequireGraphicsQueue())
    return false;
#if !defined(NDEBUG)
  if (sealed_ || !scissor.width || !scissor.height) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  D3D12_RECT native{scissor.x, scissor.y, scissor.x + static_cast<LONG>(scissor.width),
                    scissor.y + static_cast<LONG>(scissor.height)};
  list_->RSSetScissorRects(1, &native);
  scissor_set_ = true;
  return true;
}

bool D3D12CommandContextImpl::CmdDraw(uint32_t vertex_count,
                                      uint32_t instance_count,
                                      uint32_t first_vertex,
                                      uint32_t first_instance) {
  if (!RequireGraphicsQueue())
    return false;
#if !defined(NDEBUG)
  if (sealed_ || !program_ || !rendering_active_ || !viewport_set_ || !scissor_set_) {
    recording_failed_ = true;
    return false;
  }
  if (!RenderingMatches(program_)) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!PrepareDrawBuffers(false))
    return false;
  if (!PrepareGroups())
    return false;
  list_->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
  return true;
}

bool D3D12CommandContextImpl::CmdDrawIndexed(uint32_t index_count,
                                             uint32_t instance_count,
                                             uint32_t first_index,
                                             int32_t vertex_offset,
                                             uint32_t first_instance) {
  if (!RequireGraphicsQueue())
    return false;
#if !defined(NDEBUG)
  if (sealed_ || !program_ || !rendering_active_ || !viewport_set_ || !scissor_set_ || !index_bound_) {
    recording_failed_ = true;
    return false;
  }
  if (!RenderingMatches(program_)) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!PrepareDrawBuffers(true))
    return false;
  if (!PrepareGroups())
    return false;
  list_->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
  return true;
}

bool D3D12CommandContextImpl::PrepareDrawBuffers(bool indexed) {
  for (auto buffer : vertex_buffers_) {
#if !defined(NDEBUG)
    if (!buffer) {
      recording_failed_ = true;
      return false;
    }
#endif
    auto state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    if (indexed && buffer == index_buffer_)
      state |= D3D12_RESOURCE_STATE_INDEX_BUFFER;
    if (!TransitionResource(buffer->NativeBuffer(), state, buffer->DefaultState()))
      return false;
  }
  if (indexed) {
    auto state = D3D12_RESOURCE_STATE_INDEX_BUFFER;
    if (std::find(vertex_buffers_.begin(), vertex_buffers_.end(), index_buffer_) != vertex_buffers_.end())
      state |= D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    if (!TransitionResource(index_buffer_->NativeBuffer(), state, index_buffer_->DefaultState()))
      return false;
  }
  return true;
}

bool D3D12CommandContextImpl::CmdBindGroup(uint32_t index, IBindingGroup *group) {
  auto native = rhi::QueryInterfacePtr<ID3D12BindingGroup>(group).Get();
  auto version = native ? native->CurrentVersion() : nullptr;
  if (sealed_ || !binding_layout_ || !version || native->Owner() != device_ || index >= groups_.size() ||
      !SameBindingLayout(binding_layout_->groups[index], group->GetLayout()) || !version->IsComplete()) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(version))
    return false;

  auto &bound = groups_[index];
  std::array<D3D12DescriptorPool::Lease *, 2> sources{version->ResourceDescriptors(), version->SamplerDescriptors()};
  for (size_t kind = 0; kind < sources.size(); ++kind) {
    if (bound.sources[kind] != sources[kind]) {
      bound.sources[kind] = sources[kind];
      bound.dirty[kind] = true;
      tables_dirty_ = true;
    }
  }
  bound.version = version;
  return true;
}

bool D3D12CommandContextImpl::GrowDescriptorPage(size_t kind, uint64_t total) {
  const uint32_t limit = kind ? 2048 : 1000000;
  if (total > limit) {
    recording_failed_ = true;
    return false;
  }
  auto &pool = kind ? device_->SamplerDescriptors() : device_->ResourceDescriptors();
  // The context chooses growth; the pool only rounds and reuses size classes.
  // At the native limit, further rollovers necessarily use equal-size heaps.
  const uint32_t previous = descriptor_pages_[kind] ? descriptor_pages_[kind]->Count() : 0;
  const uint32_t minimum = std::max(uint32_t(total), std::min(previous * 2, limit));
  auto page = pool.Acquire(minimum);
  if (!page) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(page.Get()))
    return false;
  descriptor_pages_[kind] = page.Get();
  descriptor_used_[kind] = 0;
  tables_dirty_ = true;
  // Every still-bound table of this heap type must move together. Earlier
  // draws retain the old page through the context's resource references.
  for (auto &bound : groups_)
    bound.dirty[kind] = bound.sources[kind] != nullptr;
  return true;
}

void D3D12CommandContextImpl::BindDescriptorHeaps() {
  ID3D12DescriptorHeap *heaps[2]{};
  UINT count = 0;
  for (auto page : descriptor_pages_)
    if (page)
      heaps[count++] = page->Heap();
  list_->SetDescriptorHeaps(count, heaps);
}

bool D3D12CommandContextImpl::PrepareGroups() {
  for (size_t i = 0; i < groups_.size(); ++i) {
    const auto version = groups_[i].version;
    if (!version) {
      if (!binding_layout_->groups[i].bindings.empty()) {
        recording_failed_ = true;
        return false;
      }
      continue;
    }
    const auto &bindings = version->GetLayout().bindings;
    const auto &references = version->GetReferences();
    for (size_t binding_index = 0; binding_index < bindings.size(); ++binding_index) {
      const auto &binding = bindings[binding_index];
      const auto type = binding.type;
      if (type == BINDING_SAMPLER)
        continue;
      const bool buffer_binding = type <= BINDING_RW_BYTE_ADDRESS_BUFFER;
      const bool uav = WritableBinding(type);
      for (uint32_t j = 0; j < binding.count; ++j) {
        ID3D12Resource *resource = nullptr;
        auto object = references[binding_index][j].Get();
        if (type == BINDING_ACCELERATION_STRUCTURE) {
          auto top = rhi::QueryInterfacePtr<ID3D12TopLevelAccelerationStructure>(object).Get();
          for (const auto &blas : top->BottomLevels())
            if (!RetainResource(blas.Get()))
              return false;
        } else if (buffer_binding) {
          auto buffer = rhi::QueryInterfacePtr<ID3D12Buffer>(object).Get();
          assert(!buffer || buffer->Owner() == device_);
          resource = buffer->NativeBuffer();
          if (!TransitionResource(
                  resource,
                  uav              ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                  : compute_queue_ ? (type == BINDING_UNIFORM_BUFFER ? D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                                                                     : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
                                   : D3D12_RESOURCE_STATE_GENERIC_READ,
                  buffer->DefaultState()))
            return false;
        } else {
          const auto &view = version->GetImageView(binding_index, j);
          auto image = rhi::QueryInterfacePtr<ID3D12Image>(view.image).Get();
#if !defined(NDEBUG)
          if (view.image == rendering_.depth_stencil.image && !view.base_mip) {
            recording_failed_ = true;
            return false;
          }
          for (const auto &color : rendering_.color_attachments)
            if (color.color_attachment == view.image && color.mip_level - view.base_mip < view.mip_count) {
              recording_failed_ = true;
              return false;
            }
#endif
          resource = image->NativeImage();
          if (!TransitionResource(
                  resource,
                  uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                  : compute_queue_
                      ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                      : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                  image->DefaultState(), view.base_mip, view.mip_count, view.base_layer, view.layer_count, image))
            return false;
        }
        if (uav) {
          D3D12_RESOURCE_BARRIER barrier{};
          barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
          barrier.UAV.pResource = resource;
          list_->ResourceBarrier(1, &barrier);
        }
      }
    }
  }
  if (!tables_dirty_)
    return true;
  bool heaps_changed = false;
  for (size_t kind = 0; kind < 2; ++kind) {
    uint64_t total = 0, needed = 0;
    for (const auto &bound : groups_) {
      if (!bound.sources[kind])
        continue;
      total += bound.sources[kind]->Count();
      if (bound.dirty[kind])
        needed += bound.sources[kind]->Count();
    }
    if (!needed)
      continue;
    const auto available = descriptor_pages_[kind] ? descriptor_pages_[kind]->Count() - descriptor_used_[kind] : 0;
    if (needed > available) {
      if (!GrowDescriptorPage(kind, total))
        return false;
      heaps_changed = true;
    }
    auto page = descriptor_pages_[kind];
    const auto type = kind ? D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER : D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    for (auto &bound : groups_) {
      if (!bound.dirty[kind] || !bound.sources[kind])
        continue;
      auto source = bound.sources[kind];
      auto &cursor = descriptor_used_[kind];
      // Copy only from CPU storage: shader-visible heaps cannot be copy sources.
      device_->NativeDevice()->CopyDescriptorsSimple(source->Count(), page->CPU(cursor), source->CPU(), type);
      bound.tables[kind] = page->GPU(cursor);
      cursor += source->Count();
      bound.dirty[kind] = false;
    }
  }
  if (heaps_changed)
    BindDescriptorHeaps();
  // Changing either heap invalidates root tables. Rebind both heap types,
  // including unchanged tables which did not need to be copied again.
  for (uint32_t g = 0; g < groups_.size(); ++g)
    for (size_t kind = 0; kind < 2; ++kind) {
      auto parameter = native_program_->RootParameter(g, kind != 0);
      if (parameter != UINT32_MAX) {
        if (compute_active_)
          list_->SetComputeRootDescriptorTable(parameter, groups_[g].tables[kind]);
        else
          list_->SetGraphicsRootDescriptorTable(parameter, groups_[g].tables[kind]);
      }
    }
  tables_dirty_ = false;
  return true;
}

bool D3D12CommandContextImpl::CmdUploadImage(IImage *image,
                                             const void *data,
                                             uint64_t row_pitch,
                                             uint32_t mip_level,
                                             uint32_t slice) {
#if !defined(NDEBUG)
  if (!image) {
    recording_failed_ = true;
    return false;
  }
#endif
  ImageDesc level;
  if (!ImageMipDesc(image->GetDesc(), mip_level, level) || slice >= level.depth_or_layers) {
    recording_failed_ = true;
    return false;
  }
  auto native = rhi::QueryInterfacePtr<ID3D12Image>(image).Get();
#if !defined(NDEBUG)
  if (!native || (native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue())) || !image->IsValid() ||
      !data || sealed_ || rendering_active_ || IsDepthFormat(level.format) ||
      row_pitch < uint64_t(level.width) * ImageFormatSize(level.format) ||
      (level.height - 1) > (SIZE_MAX - uint64_t(level.width) * ImageFormatSize(level.format)) / row_pitch) {
    recording_failed_ = true;
    return false;
  }
#endif
  auto desc = native->NativeImage()->GetDesc();
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  UINT rows{};
  UINT64 bytes{}, total{};
  const bool volume = level.type == IMAGE_TYPE_3D;
  const uint32_t layer = volume ? 0 : slice;
  const uint32_t index = mip_level + layer * desc.MipLevels;
  device_->NativeDevice()->GetCopyableFootprints(&desc, index, 1, 0, &footprint, &rows, &bytes, &total);
  if (volume) {
    footprint.Footprint.Depth = 1;
    total = uint64_t(rows) * footprint.Footprint.RowPitch;
  }
  auto upload =
      image_uploads_.Acquire(device_->UploadPool(), total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, footprint.Offset);
  if (!upload || (!footprint.Offset && !RetainResource(upload.Get())) || !RetainResource(native)) {
    recording_failed_ = true;
    return false;
  }
  for (UINT y = 0; y < rows; ++y) {
    if (!upload->Write(static_cast<const uint8_t *>(data) + size_t(y) * row_pitch, bytes,
                       footprint.Offset + uint64_t(y) * footprint.Footprint.RowPitch)) {
      recording_failed_ = true;
      return false;
    }
  }
  if (!TransitionResource(native->NativeImage(), D3D12_RESOURCE_STATE_COPY_DEST, native->DefaultState(), mip_level, 1,
                          layer, 1, native, !volume || level.depth_or_layers == 1))
    return false;
  D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
  src.pResource = upload->NativeBuffer();
  src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  src.PlacedFootprint = footprint;
  dst.pResource = native->NativeImage();
  dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  dst.SubresourceIndex = index;
  list_->CopyTextureRegion(&dst, 0, 0, volume ? slice : 0, &src, nullptr);
  return true;
}

bool D3D12CommandContextImpl::CmdBindRayTracingProgram(IRayTracingProgram *program) {
  auto native = rhi::QueryInterfacePtr<ID3D12RayTracingProgram>(program).Get();
  if (sealed_ || rendering_active_ || !native || native->Owner() != device_) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(native))
    return false;
  native_program_ = native;
  ray_program_ = native;
  compute_active_ = true;
  program_ = nullptr;
  binding_layout_ = &program->GetDesc().pipeline_layout;
  groups_.assign(binding_layout_->groups.size(), {});
  tables_dirty_ = true;
  ray_list_->SetPipelineState1(native->NativePipeline());
  list_->SetComputeRootSignature(native->NativeRootSignature());
  return true;
}

bool D3D12CommandContextImpl::CmdDispatchRays(uint32_t width,
                                              uint32_t height,
                                              uint32_t depth,
                                              IShaderBindingTable *sbt) {
  if (sealed_ || rendering_active_ || !ray_program_ || !width || !height || !depth) {
    recording_failed_ = true;
    return false;
  }
  if (recording_failed_)
    return false;
  if (uint64_t(width) * height > (1ull << 30) / depth) {
    recording_failed_ = true;
    return false;
  }
  const IBackendShaderBindingTable *table = ray_program_->DefaultShaderBindingTable();
  if (sbt) {
    auto custom = rhi::QueryInterfacePtr<IBackendShaderBindingTable>(sbt).Get();
    if (!custom || sbt->GetProgram() != rhi::QueryInterfacePtr<IRayTracingProgram>(ray_program_).Get()) {
      recording_failed_ = true;
      return false;
    }
    if (!RetainResource(custom))
      return false;
    table = custom;
  }
  const auto &regions = table->Regions();
  if (!PrepareGroups())
    return false;
  D3D12_DISPATCH_RAYS_DESC dispatch{};
  dispatch.RayGenerationShaderRecord = {regions[0].address, regions[0].size};
  dispatch.MissShaderTable = {regions[1].address, regions[1].size, regions[1].stride};
  dispatch.HitGroupTable = {regions[2].address, regions[2].size, regions[2].stride};
  dispatch.CallableShaderTable = {regions[3].address, regions[3].size, regions[3].stride};
  dispatch.Width = width;
  dispatch.Height = height;
  dispatch.Depth = depth;
  ray_list_->DispatchRays(&dispatch);
  return true;
}

IDownloadToken *D3D12CommandContextImpl::CmdDownloadBuffer(IBuffer *buffer, uint64_t offset, uint64_t size) {
  auto native = rhi::QueryInterfacePtr<ID3D12Buffer>(buffer).Get();
#if !defined(NDEBUG)
  assert(!native || native->Owner() == device_);
  if (sealed_ || rendering_active_ || !native) {
    recording_failed_ = true;
    return nullptr;
  }
#endif
  if (recording_failed_ || !size || offset > buffer->GetDesc().size || size > buffer->GetDesc().size - offset) {
    recording_failed_ = true;
    return nullptr;
  }
  auto lease = device_->DownloadPool().Acquire(size);
  if (!lease || !CopyBuffer(native, offset, lease.Get(), 0, size)) {
    recording_failed_ = true;
    return nullptr;
  }
  return RegisterDownload(ObjectPtr<ID3D12DownloadToken>::Adopt(CreateD3D12DownloadToken(std::move(lease), size)));
}

IDownloadToken *D3D12CommandContextImpl::CmdDownloadImage(IImage *image, const ImageDownloadRegion &region) {
  auto native = rhi::QueryInterfacePtr<ID3D12Image>(image).Get();
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !native ||
      (native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue()))) {
    recording_failed_ = true;
    return nullptr;
  }
#endif
  if (recording_failed_ || !image->IsValid()) {
    recording_failed_ = true;
    return nullptr;
  }
  ImageDesc desc;
  if (!ImageMipDesc(image->GetDesc(), region.mip_level, desc) || region.slice >= desc.depth_or_layers) {
    recording_failed_ = true;
    return nullptr;
  }
  if (desc.format == IMAGE_FORMAT_D24_UNORM_S8_UINT) {
    recording_failed_ = true;
    ReportError(-1, "CmdDownloadImage does not support D24S8 readback; use a depth-only or color image.");
    return nullptr;
  }
  if (region.x >= desc.width || region.y >= desc.height) {
    recording_failed_ = true;
    return nullptr;
  }
  const uint32_t width = region.width ? region.width : desc.width - region.x;
  const uint32_t height = region.height ? region.height : desc.height - region.y;
  const uint64_t packed = uint64_t(width) * ImageFormatSize(desc.format);
  if (width > desc.width - region.x || height > desc.height - region.y || !packed || height > SIZE_MAX / packed) {
    recording_failed_ = true;
    return nullptr;
  }
  if (IsDepthFormat(desc.format)) {
    auto native_desc = native->NativeImage()->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT depth{};
    UINT64 total{};
    device_->NativeDevice()->GetCopyableFootprints(&native_desc, region.mip_level, 1, 0, &depth, nullptr, nullptr,
                                                   &total);
    auto lease =
        image_downloads_.Acquire(device_->DownloadPool(), total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, depth.Offset);
    if (!lease || !RetainResource(native)) {
      recording_failed_ = true;
      return nullptr;
    }
    if (!TransitionResource(native->NativeImage(), D3D12_RESOURCE_STATE_COPY_SOURCE, native->DefaultState(),
                            region.mip_level, 1, 0, 1, native))
      return nullptr;
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.pResource = native->NativeImage();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = region.mip_level;
    dst.pResource = lease->NativeBuffer();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = depth;
    list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    DownloadLayout layout;
    layout.offset = depth.Offset + uint64_t(region.y) * depth.Footprint.RowPitch +
                    uint64_t(region.x) * ImageFormatSize(desc.format);
    layout.row_pitch = depth.Footprint.RowPitch;
    layout.row_bytes = packed;
    layout.rows = height;
    return RegisterDownload(ObjectPtr<ID3D12DownloadToken>::Adopt(CreateD3D12DownloadToken(std::move(lease), layout)));
  }
  const uint64_t pitch =
      (packed + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) & ~(uint64_t(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) - 1);
  if (pitch > UINT32_MAX || height > SIZE_MAX / pitch) {
    recording_failed_ = true;
    return nullptr;
  }
  uint64_t offset;
  auto lease =
      image_downloads_.Acquire(device_->DownloadPool(), pitch * height, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, offset);
  if (!lease || !RetainResource(native)) {
    recording_failed_ = true;
    return nullptr;
  }
  const bool volume = desc.type == IMAGE_TYPE_3D;
  const uint32_t layer = volume ? 0 : region.slice;
  if (!TransitionResource(native->NativeImage(), D3D12_RESOURCE_STATE_COPY_SOURCE, native->DefaultState(),
                          region.mip_level, 1, layer, 1, native))
    return nullptr;
  D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
  src.pResource = native->NativeImage();
  src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  src.SubresourceIndex = region.mip_level + layer * image->GetDesc().mip_levels;
  dst.pResource = lease->NativeBuffer();
  dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dst.PlacedFootprint.Offset = offset;
  dst.PlacedFootprint.Footprint = {native->NativeImage()->GetDesc().Format, width, height, 1, static_cast<UINT>(pitch)};
  const uint32_t z = volume ? region.slice : 0;
  D3D12_BOX box{region.x, region.y, z, region.x + width, region.y + height, z + 1};
  list_->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
  return RegisterDownload(ObjectPtr<ID3D12DownloadToken>::Adopt(
      CreateD3D12DownloadToken(std::move(lease), DownloadLayout{offset, pitch, packed, height})));
}

ICommandContext *CreateD3D12CommandContext(ID3D12Queue *queue) {
  return D3D12CommandContextImpl::Create(queue);
}

bool D3D12CommandContextImpl::CmdDrawImGui(IWindow *window, IImage *target) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<ID3D12Window>(window).Get();
  auto image = rhi::QueryInterfacePtr<ID3D12Image>(target).Get();
#if !defined(NDEBUG)
  if (!native || !image || native->DeviceIdentity() != DeviceIdentity() ||
      (image->DeviceIdentity() != DeviceIdentity() || !image->SupportsQueue(OwnerQueue())) || !glfw::IsWindowThread() ||
      sealed_ || !rendering_.color_attachments.empty() || rendering_.depth_stencil.image) {
    recording_failed_ = true;
    ReportError(-1,
                "CmdDrawImGui requires a window and target from this device outside rendering on the window thread.");
    return false;
  }
#endif
  const auto format = target->GetDesc().format;
  if (!IsColorFormat(format) || IsSignedIntegerFormat(format) || IsUnsignedIntegerFormat(format)) {
    recording_failed_ = true;
    ReportError(-1, "CmdDrawImGui requires a non-integer color target.");
    return false;
  }
  if (!RetainResource(target))
    return false;
  if (!native->RecordImGui(this, target, COLOR_SPACE_BT709_LINEAR, 1.0f)) {
    recording_failed_ = true;
    return false;
  }
  return true;
}

bool D3D12CommandContextImpl::CmdPresentImage(IWindow *window, IImage *frame_img, ColorSpace frame_color_space) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<ID3D12Window>(window).Get();
  auto image = rhi::QueryInterfacePtr<ID3D12Image>(frame_img).Get();
#if !defined(NDEBUG)
  if (!native || !image || native->DeviceIdentity() != DeviceIdentity() ||
      (image->DeviceIdentity() != DeviceIdentity() || !image->SupportsQueue(OwnerQueue())) || !glfw::IsWindowThread() ||
      sealed_ || !rendering_.color_attachments.empty() || rendering_.depth_stencil.image) {
    recording_failed_ = true;
    ReportError(-1,
                "CmdPresentImage requires a window and image from this device outside rendering on the window thread.");
    return false;
  }
#endif
  if (!RetainResource(frame_img))
    return false;
  if (!native->RecordPresentImage(this, frame_img, frame_color_space)) {
    recording_failed_ = true;
    return false;
  }
  return CmdPresent(window);
}

bool D3D12CommandContextImpl::RenderingMatches(const IProgram *program) const {
  const auto &desc = program->GetDesc();
  if (desc.color_formats.size() != rendering_.color_attachments.size())
    return false;
  for (size_t i = 0; i < desc.color_formats.size(); ++i)
    if (desc.color_formats[i] != rendering_.color_attachments[i].color_attachment->GetDesc().format)
      return false;
  return desc.depth_stencil.format ==
         (rendering_.depth_stencil.image ? rendering_.depth_stencil.image->GetDesc().format : IMAGE_FORMAT_UNKNOWN);
}

void D3D12CommandContextImpl::InitializeCommandContext(ID3D12Queue *queue) {
  queue_ = queue;
}

rhi::ISubmissionToken *D3D12CommandContextImpl::Submit(const rhi::SubmitInfo &info) {
  try {
    auto submission = queue_->Submit(ObjectPtr<ID3D12CommandContext>::Retain(this), info);
    return rhi::QueryInterfacePtr<ISubmissionToken>(submission.Get()).Detach();
  } catch (const std::system_error &error) {
    ReportError(error.code().value(), error.what());
  }
  return nullptr;
}

void D3D12CommandContextImpl::BindDownloads(rhi::ISubmissionToken *submission) {
  for (const auto &token : downloads_)
    token->BindSubmission(submission);
}

void D3D12CommandContextImpl::ReleaseDownloads() {
  downloads_.clear();
}

IDownloadToken *D3D12CommandContextImpl::RegisterDownload(ObjectPtr<ID3D12DownloadToken> token) {
  downloads_.push_back(token);
  return rhi::QueryInterfacePtr<IDownloadToken>(token.Get()).Detach();
}

bool D3D12CommandContextImpl::RetainResource(rhi::IObject *resource) {
#if !defined(NDEBUG)
  if (sealed_)
    return false;
#endif
  if (recording_failed_)
    return false;
  auto identity = rhi::QueryInterfacePtr<rhi::IObject>(resource);
  if (!identity)
    return false;
  resource = identity.Get();
  if (resources_.find(resource) != resources_.end())
    return true;
  resources_.emplace(resource, ObjectPtr<rhi::IObject>::Adopt(identity.Detach()));

  return true;
}

bool D3D12CommandContextImpl::Seal() {
  if (recording_failed_)
    return false;
#if !defined(NDEBUG)
  if (sealed_) {
    ReportError(-1, "Cannot submit a command context twice.");
    return false;
  }
#endif
  sealed_ = true;
  if (!EndRecording()) {
    recording_failed_ = true;
    return false;
  }
  return true;
}

ID3D12Queue *D3D12CommandContextImpl::OwnerQueue() const {
  return queue_;
}

const void *D3D12CommandContextImpl::DeviceIdentity() const {
  return queue_->Owner();
}

void D3D12CommandContextImpl::MarkSubmitted() {
  submitted_ = true;
}

bool D3D12CommandContextImpl::WasSubmitted() const {
  return submitted_;
}
}  // namespace grassland::rhi::backend::d3d12
