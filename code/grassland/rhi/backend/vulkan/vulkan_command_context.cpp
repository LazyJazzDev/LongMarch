#include "grassland/rhi/backend/vulkan/vulkan_command_context.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <system_error>
#include <unordered_map>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/backend_download_token.h"
#include "grassland/rhi/backend/backend_glfw_helper.h"
#include "grassland/rhi/backend/backend_submission_token.h"
#include "grassland/rhi/backend/backend_window.h"
#include "grassland/rhi/backend/vulkan/vulkan_acceleration_structure.h"
#include "grassland/rhi/backend/vulkan/vulkan_buffer.h"
#include "grassland/rhi/backend/vulkan/vulkan_compute_program.h"
#include "grassland/rhi/backend/vulkan/vulkan_download_token.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_program.h"
#include "grassland/rhi/backend/vulkan/vulkan_queue.h"
#include "grassland/rhi/backend/vulkan/vulkan_ray_tracing_program.h"
#include "grassland/rhi/backend/vulkan/vulkan_swap_chain_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_window.h"
#include "grassland/rhi/rhi_acceleration_structure.h"
#include "grassland/rhi/rhi_command_context.h"
#include "grassland/rhi/rhi_cuda_buffer.h"
#include "grassland/rhi/rhi_image.h"
#include "grassland/rhi/rhi_program.h"
#include "grassland/rhi/rhi_queue.h"
#include "grassland/rhi/rhi_ray_tracing_program.h"

namespace grassland::rhi::backend::vulkan {
namespace {
VkClearValue NativeClearValue(ImageFormat format, const ClearValue &value) {
  VkClearValue result{};
  if (IsDepthFormat(format))
    result.depthStencil = {value.depth_stencil.depth, value.depth_stencil.stencil};
  else {
    for (size_t i = 0; i < 4; ++i) {
      if (IsSignedIntegerFormat(format))
        result.color.int32[i] = value.color.int32[i];
      else if (IsUnsignedIntegerFormat(format))
        result.color.uint32[i] = value.color.uint32[i];
      else
        result.color.float32[i] = value.color.float32[i];
    }
  }
  return result;
}
}  // namespace

VulkanCommandContextImpl::VulkanCommandContextImpl(IVulkanQueue *queue) : device_(queue->Owner()) {
  compute_queue_ = rhi::QueryInterfacePtr<rhi::IQueue>(queue)->GetType() == QUEUE_TYPE_COMPUTE;
  InitializeCommandContext(queue);
}

VulkanCommandContextImpl::~VulkanCommandContextImpl() {
#if defined(LONGMARCH_CUDA_RUNTIME)
  if (cuda_acquire_)
    vkFreeCommandBuffers(device_->NativeDevice(), pool_, 1, &cuda_acquire_);
#endif
  if (reusable_) {
    device_->RecycleCommandResources(compute_queue_ ? QUEUE_TYPE_COMPUTE : QUEUE_TYPE_MAIN, pool_, command_);
    return;
  }
  if (pool_)
    vkDestroyCommandPool(device_->NativeDevice(), pool_, nullptr);
}

ICommandContext *VulkanCommandContextImpl::Create(IVulkanQueue *queue) {
  auto object = std::unique_ptr<VulkanCommandContextImpl>(new VulkanCommandContextImpl(queue));
  object->reusable_ = object->device_->AcquireCommandResources(
      object->compute_queue_ ? QUEUE_TYPE_COMPUTE : QUEUE_TYPE_MAIN, object->pool_, object->command_);
  if (!object->reusable_)
    return nullptr;
  return object.release();
}

bool VulkanCommandContextImpl::TransitionImage(IVulkanImage *image,
                                               VkImageLayout layout,
                                               VkPipelineStageFlags stages,
                                               VkAccessFlags access,
                                               uint32_t first_mip,
                                               uint32_t mip_count,
                                               uint32_t upload_slice) {
  const auto default_layout = image->DefaultLayout();
  const auto default_access = default_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                  ? VkAccessFlags{0}
                                  : VkAccessFlags{VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  const auto &desc = rhi::QueryInterfacePtr<IImage>(image)->GetDesc();
  const auto levels = desc.mip_levels;
#if !defined(NDEBUG)
  if (first_mip >= levels || mip_count > levels - first_mip) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!mip_count)
    mip_count = levels - first_mip;
  auto &states =
      image_states_
          .try_emplace(image, levels, ImageState{default_layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, default_access})
          .first->second;
  // Ordinary 2D uploads restore GENERAL immediately. Clears and readbacks
  // can leave even a single 2D mip in a transfer layout until its next use.
  const bool upload = upload_slice != UINT32_MAX;
  const bool deferred =
      upload ? !IsSingleLayer2D(desc)
             : default_layout == VK_IMAGE_LAYOUT_GENERAL &&
                   (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  std::vector<VkImageMemoryBarrier> barriers;
  VkPipelineStageFlags source_stages = 0;
  for (uint32_t mip = first_mip; mip < first_mip + mip_count; ++mip) {
    auto &current = states[mip];
    // The layout is shared by all layers. A later SRV in the same dispatch
    // must not discard a write to a different layer of this mip.
    if ((access & VK_ACCESS_SHADER_READ_BIT) && (current.access & VK_ACCESS_SHADER_WRITE_BIT) &&
        current.shader_write_scope == shader_scope_ && current.stages == stages)
      continue;
    if (access & VK_ACCESS_SHADER_WRITE_BIT)
      current.shader_write_scope = shader_scope_;
    // Different slices of one mip can be simultaneous color attachments.
    if (layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && current.layout == layout)
      continue;
    if (deferred) {
      if (!compute_queue_ && current.last_transfer_slice == UINT32_MAX)
        pending_transfers_.emplace_back(image, mip);
      // A strictly increasing run of full XY uploads cannot overlap.
      const bool disjoint = upload && current.layout == layout && upload_slice > current.last_transfer_slice;
      // A clear can cover many layers or all Z slices, terminating the run.
      current.last_transfer_slice = upload ? upload_slice : desc.depth_or_layers - 1;
      if (disjoint)
        continue;
    }
    constexpr VkAccessFlags writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                     VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    // Equal layouts still need dependencies for writes and for making older
    // writes visible to a newly introduced read stage or access type.
    if (current.layout != layout || (current.access & writes) || (current.access && (access & writes)) ||
        (stages & ~current.stages) || (access & ~current.access)) {
      VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      barrier.oldLayout = current.layout;
      barrier.newLayout = layout;
      barrier.srcAccessMask = current.access;
      barrier.dstAccessMask = access;
      barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.image = image->NativeImage();
      barrier.subresourceRange = {image->Aspect(), mip, 1, 0, VK_REMAINING_ARRAY_LAYERS};
      source_stages |= current.stages;
      if (!barriers.empty() && barriers.back().oldLayout == barrier.oldLayout &&
          barriers.back().srcAccessMask == barrier.srcAccessMask &&
          barriers.back().subresourceRange.baseMipLevel + barriers.back().subresourceRange.levelCount == mip) {
        ++barriers.back().subresourceRange.levelCount;
      } else {
        barriers.push_back(barrier);
      }
      current.layout = layout;
      current.stages = stages;
      current.access = access;
    } else {
      current.stages |= stages;
      current.access |= access;
    }
  }
  if (!barriers.empty())
    vkCmdPipelineBarrier(command_, source_stages, stages, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(barriers.size()), barriers.data());
  return true;
}

bool VulkanCommandContextImpl::RequireGraphicsQueue() {
  if (!compute_queue_)
    return true;
  recording_failed_ = true;
  ReportError(-1, "Graphics commands and depth clears are unavailable on a Compute queue.");
  return false;
}

bool VulkanCommandContextImpl::CmdClearImage(const ImageView &requested, const ClearValue &value) {
  auto view = requested;
  if (!NormalizeClearView(view)) {
    recording_failed_ = true;
    return false;
  }
  const auto native = rhi::QueryInterfacePtr<IVulkanImage>(view.image).Get();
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
  const auto format = view.image->GetDesc().format;
  if ((IsDepthFormat(format) && !RequireGraphicsQueue()) || !RetainResource(native))
    return false;
  if (!TransitionImage(native, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, view.base_mip, view.mip_count))
    return false;
  const auto clear = NativeClearValue(format, value);
  const VkImageSubresourceRange range{native->Aspect(), view.base_mip, view.mip_count, view.base_layer,
                                      view.layer_count};
  if (IsDepthFormat(format)) {
    vkCmdClearDepthStencilImage(command_, native->NativeImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &clear.depthStencil, 1, &range);
  } else
    vkCmdClearColorImage(command_, native->NativeImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear.color, 1,
                         &range);
  return true;
}

bool VulkanCommandContextImpl::CmdPresent(rhi::IWindow *window) {
  if (!RequireGraphicsQueue())
    return false;
  const auto target = rhi::QueryInterfacePtr<IVulkanWindow>(window).Get();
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
    if (present == target) {
      recording_failed_ = true;
      ReportError(-1, "A context can present each window only once.");
      return false;
    }
  }
#endif
  ObjPtr<IImage> frame_image = window->GetNextImage();
  auto frame = rhi::QueryInterfacePtr<IVulkanSwapChainImage>(frame_image.Get());
  if (!frame)
    return false;
  if (!RetainResource(frame.Get()))
    return false;
  if (!target->RecordImGui(this, frame_image.Get())) {
    recording_failed_ = true;
    return false;
  }
  if (!TransitionImage(frame.Get(), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0))
    return false;
  presents_.push_back(target);

  return true;
}

bool VulkanCommandContextImpl::EndRecording() {
#if !defined(NDEBUG)
  if (rendering_active_) {
    recording_failed_ = true;
    ReportError(-1, "End rendering before transfer, clear, present or submission.");
    return false;
  }
#endif
  // Preserve the cross-submission memory contract with one dependency rather
  // than emitting the same all-commands dependency separately for each buffer.
  VkMemoryBarrier completion{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  completion.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  completion.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  // Readback ranges are disjoint, and tokens are CPU-readable only after this
  // submission completes. Publish all of them together, before the queue signal.
  VkPipelineStageFlags destination = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  if (!downloads_.empty()) {
    destination |= VK_PIPELINE_STAGE_HOST_BIT;
    completion.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
  }
  vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, destination, 0, 1, &completion, 0, nullptr, 0,
                       nullptr);
#if defined(LONGMARCH_CUDA_RUNTIME)
  // Acquire in a preamble so first use inside a rendering scope is also covered.
  // Release at the end of this command buffer before its queue timeline signal.
  std::vector<VkBufferMemoryBarrier> external;
  for (const auto &entry : buffer_states_) {
    if (!QueryInterfacePtr<ICUDABuffer>(entry.first))
      continue;
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.srcQueueFamilyIndex = device_->QueueFamily(compute_queue_ ? QUEUE_TYPE_COMPUTE : QUEUE_TYPE_MAIN);
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    barrier.buffer = entry.first->NativeBuffer();
    barrier.size = VK_WHOLE_SIZE;
    external.push_back(barrier);
  }
  if (!external.empty()) {
    vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                         nullptr, uint32_t(external.size()), external.data(), 0, nullptr);
    VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocation.commandPool = pool_;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocation.commandBufferCount = 1;
    if (!Check(vkAllocateCommandBuffers(device_->NativeDevice(), &allocation, &cuda_acquire_),
               "Allocate CUDA ownership preamble"))
      return false;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!Check(vkBeginCommandBuffer(cuda_acquire_, &begin), "Begin CUDA ownership preamble"))
      return false;
    for (auto &barrier : external) {
      barrier.dstAccessMask = barrier.srcAccessMask;
      barrier.srcAccessMask = 0;
      std::swap(barrier.srcQueueFamilyIndex, barrier.dstQueueFamilyIndex);
    }
    vkCmdPipelineBarrier(cuda_acquire_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                         nullptr, uint32_t(external.size()), external.data(), 0, nullptr);
    if (!Check(vkEndCommandBuffer(cuda_acquire_), "End CUDA ownership preamble"))
      return false;
  }
#endif
  for (auto &entry : image_states_) {
    const auto layout = entry.first->DefaultLayout();
    // The global dependency above already covers memory accesses when no
    // layout transition is required. Keep per-image barriers for layout changes.
    if (std::all_of(entry.second.begin(), entry.second.end(),
                    [layout](const ImageState &state) { return state.layout == layout; }))
      continue;
    const auto access = layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                            ? VkAccessFlags{0}
                            : VkAccessFlags{VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    if (!TransitionImage(entry.first, layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, access))
      return false;
  }
  return Check(vkEndCommandBuffer(command_), "End command buffer");
}

IVulkanCommandContext::SubmitResult VulkanCommandContextImpl::SubmitNative(const SubmitInfo &info, Event signal) {
  auto queue = queue_;
#if !defined(NDEBUG)
  if (!presents_.empty() && !glfw::IsWindowThread()) {
    ReportError(-1, "Present must run on the window thread.");
    return SUBMIT_RESULT_REJECTED;
  }
  for (const auto &entry : image_states_) {
    if (!rhi::QueryInterfacePtr<IImage>(entry.first)->IsValid())
      return SUBMIT_RESULT_REJECTED;
  }
#endif
  std::vector<VkSemaphore> waited, rendered;
  std::vector<VkPipelineStageFlags> stages;
  for (const auto &present : presents_)
    rendered.push_back(present->RenderSemaphore());
  rendered.push_back(queue->GetTimeline()->NativeSemaphore());
  std::vector<uint64_t> wait_values(waited.size(), 0);
  for (const auto &wait : info.waits) {
    waited.push_back(rhi::QueryInterfacePtr<IVulkanTimeline>(wait.timeline).Get()->NativeSemaphore());
    stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    wait_values.push_back(wait.value);
  }
  std::vector<uint64_t> signal_values(rendered.size(), 0);
  VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  timeline.waitSemaphoreValueCount = static_cast<uint32_t>(wait_values.size());
  timeline.pWaitSemaphoreValues = wait_values.data();
  timeline.signalSemaphoreValueCount = static_cast<uint32_t>(signal_values.size());
  timeline.pSignalSemaphoreValues = signal_values.data();
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.pNext = &timeline;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &command_;
#if defined(LONGMARCH_CUDA_RUNTIME)
  const VkCommandBuffer commands[]{cuda_acquire_, command_};
  if (cuda_acquire_) {
    submit.commandBufferCount = 2;
    submit.pCommandBuffers = commands;
  }
#endif
  submit.waitSemaphoreCount = static_cast<uint32_t>(waited.size());
  submit.pWaitSemaphores = waited.data();
  submit.pWaitDstStageMask = stages.data();
  submit.signalSemaphoreCount = static_cast<uint32_t>(rendered.size());
  submit.pSignalSemaphores = rendered.data();
  {
    signal_values.back() = signal.value;
    if (!Check(vkQueueSubmit(queue->NativeQueue(), 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit"))
      return SUBMIT_RESULT_REJECTED;
    MarkSubmitted();
    for (auto &entry : as_dependencies_)
      entry.first->CommitDependencies(std::move(entry.second));
    as_dependencies_.clear();
    submission_failed_ = true;
    bool presented = true;
    for (const auto &present : presents_) {
      const auto result = present->PresentFrame();
      // OUT_OF_DATE drops presentation, not the accepted GPU work. The window
      // exposes invalidation to the caller; no swapchain is replaced here.
      if (result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_SUBOPTIMAL_KHR && !Check(result, "vkQueuePresentKHR"))
        presented = false;
    }
    submission_failed_ = !presented;
  }
  if (submission_failed_)
    return SUBMIT_RESULT_FAILED_IN_FLIGHT;
  return SUBMIT_RESULT_SUBMITTED;
}

void VulkanCommandContextImpl::UpdatePresentedImages() {
  for (const auto &present : presents_) {
    if (rhi::QueryInterfacePtr<IWindow>(present)->IsSwapChainInvalid()) {
      present->ReleaseNextImage();
      continue;
    }
    if (!present->UpdateNextImage()) {
      ReportError(-1, "Failed to prepare the next swapchain image after submission.");
    }
  }
}

SubmissionStatus VulkanCommandContextImpl::PollCompletion(Event signal, uint64_t completed, bool timeline_valid) {
  if (!timeline_valid)
    return SUBMISSION_STATUS_FAILED;
  if (completed < signal.value)
    return SUBMISSION_STATUS_PENDING;
  return submission_failed_ ? SUBMISSION_STATUS_FAILED : SUBMISSION_STATUS_COMPLETED;
}

bool VulkanCommandContextImpl::CmdUploadBuffer(IBuffer *buffer, uint64_t offset, const void *data, uint64_t size) {
  auto native = rhi::QueryInterfacePtr<IVulkanBuffer>(buffer).Get();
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
  if (!TransitionBuffer(native, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT))
    return false;
  VkBufferCopy copy{0, offset, size};
  vkCmdCopyBuffer(command_, upload->NativeBuffer(), native->NativeBuffer(), 1, &copy);
  return true;
}

bool VulkanCommandContextImpl::CmdCopyBuffer(IBuffer *source,
                                             uint64_t source_offset,
                                             IBuffer *destination,
                                             uint64_t destination_offset,
                                             uint64_t size) {
  auto src = rhi::QueryInterfacePtr<IVulkanBuffer>(source).Get();
  auto dst = rhi::QueryInterfacePtr<IVulkanBuffer>(destination).Get();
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

bool VulkanCommandContextImpl::CopyBuffer(IVulkanBuffer *src,
                                          uint64_t source_offset,
                                          IVulkanBuffer *dst,
                                          uint64_t destination_offset,
                                          uint64_t size) {
  if (!RetainResource(src))
    return false;
  if (!RetainResource(dst))
    return false;
  if (!TransitionBuffer(src, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT))
    return false;
  if (!TransitionBuffer(dst, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT))
    return false;
  VkBufferCopy copy{source_offset, destination_offset, size};
  vkCmdCopyBuffer(command_, src->NativeBuffer(), dst->NativeBuffer(), 1, &copy);
  return true;
}

bool VulkanCommandContextImpl::CmdGenerateMipmaps(IImage *image, uint32_t base_mip, uint32_t mip_count) {
  auto native = rhi::QueryInterfacePtr<IVulkanImage>(image);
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

bool VulkanCommandContextImpl::CmdBindComputeProgram(IComputeProgram *program) {
  auto native = rhi::QueryInterfacePtr<IVulkanComputeProgram>(program).Get();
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
  vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_COMPUTE, native->NativePipeline());
  return true;
}

bool VulkanCommandContextImpl::CmdDispatch(uint32_t x, uint32_t y, uint32_t z) {
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !compute_active_ || ray_program_) {
    recording_failed_ = true;
    return false;
  }
  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(device_->NativePhysicalDevice(), &properties);
  const auto limits = properties.limits.maxComputeWorkGroupCount;
  if (x > limits[0] || y > limits[1] || z > limits[2]) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!ValidateGroups() || !BindGroups())
    return false;
  vkCmdDispatch(command_, x, y, z);
  return true;
}

bool VulkanCommandContextImpl::CmdBindProgram(IProgram *program) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<IVulkanProgram>(program).Get();
#if !defined(NDEBUG)
  if (!native || native->Owner() != device_ || sealed_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (!RetainResource(native))
    return false;
  vertex_buffers_.assign(program->GetDesc().vertex_bindings.size(), nullptr);
  groups_.assign(program->GetDesc().pipeline_layout.groups.size(), nullptr);

  program_ = program;
  native_program_ = native;
  compute_active_ = false;
  ray_program_ = nullptr;
  binding_layout_ = &program->GetDesc().pipeline_layout;
  vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_GRAPHICS, native->NativePipeline());
  return true;
}

bool VulkanCommandContextImpl::CmdBeginRendering(const RenderingInfo &input) {
  if (!RequireGraphicsQueue())
    return false;
  VkExtent2D extent{};
  RenderingInfo storage;
  const auto *resolved = ResolveRendering(input, storage, extent.width, extent.height);
  if (sealed_ || rendering_active_ || !resolved) {
    recording_failed_ = true;
    return false;
  }
  const auto &info = *resolved;
  if (program_ && !BindGroups())
    return false;

  auto attachment = [&](IImage *image, IImageView *object, VkImageView &view, uint32_t mip = 0,
                        uint32_t slice = 0) -> IVulkanImage * {
    auto native = rhi::QueryInterfacePtr<IVulkanImage>(image).Get();
    if (!native || native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue())) {
      recording_failed_ = true;
      return nullptr;
    }
    if (!object && IsSingleLayer2D(image->GetDesc())) {
      if (RetainResource(native))
        view = native->AttachmentView(mip);
    } else if (object) {
      auto attachment_view = rhi::QueryInterfacePtr<IVulkanImageView>(object);
      if (attachment_view && RetainResource(object))
        view = attachment_view->NativeView();
    } else {
      // Repeated passes on the same implicit slice share a view within this recording.
      auto &cached = layer_attachments_[{native, mip, slice}];
      if (!cached) {
        auto selected = ObjectPtr<IImageView>::Adopt(VulkanImageViewImpl::Create(
            device_, image, {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT, {mip, 1, slice, 1}}));
        if (selected && RetainResource(selected.Get()))
          cached = rhi::QueryInterfacePtr<IVulkanImageView>(selected.Get())->NativeView();
      }
      view = cached;
    }
    if (!view) {
      recording_failed_ = true;
      return nullptr;
    }
    return native;
  };
  constexpr VkAttachmentLoadOp loads[] = {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                          VK_ATTACHMENT_LOAD_OP_DONT_CARE};
  constexpr VkAttachmentStoreOp stores[] = {VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_STORE_OP_DONT_CARE};
  const auto count = info.color_attachments.size();
  std::array<VkRenderingAttachmentInfo, 8> colors{};
  for (size_t i = 0; i < count; ++i) {
    const auto &source = info.color_attachments[i];
    auto &color = colors[i];
    auto image = attachment(source.color_attachment, source.view, color.imageView, source.mip_level, source.slice);
    if (!image || !TransitionImage(
                      image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, source.mip_level, 1))
      return false;
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = loads[source.load_op];
    color.storeOp = stores[source.store_op];
    if (source.load_op == ATTACHMENT_LOAD_OP_CLEAR)
      color.clearValue = NativeClearValue(source.color_attachment->GetDesc().format, ClearValue{source.clear_value});
  }
  const auto &ds = info.depth_stencil;
  const auto depth_format = ds.image ? ds.image->GetDesc().format : IMAGE_FORMAT_UNKNOWN;
  VkRenderingAttachmentInfo depth_info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO},
      stencil_info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  IVulkanImage *depth = nullptr;
  if (ds.image) {
    depth = attachment(ds.image, ds.view, depth_info.imageView);
    if (!depth || !TransitionImage(
                      depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0, 1))
      return false;
    depth_info.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth_info.loadOp = loads[ds.depth_load_op];
    depth_info.storeOp = stores[ds.depth_store_op];
    depth_info.clearValue = NativeClearValue(depth_format, ClearValue{ds.clear_value});
    stencil_info = depth_info;
    stencil_info.loadOp = loads[ds.stencil_load_op];
    stencil_info.storeOp = stores[ds.stencil_store_op];
  }
  // A later group may first reference the previous depth attachment inside this pass.
  // Keep its layout when reusing it as depth, otherwise make mip zero readable now.
  if (previous_sampleable_depth_ && previous_sampleable_depth_ != depth &&
      !TransitionImage(previous_sampleable_depth_, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                       VK_ACCESS_SHADER_READ_BIT, 0, 1))
    return false;
  previous_sampleable_depth_ = depth_format == IMAGE_FORMAT_D32_SFLOAT ? depth : nullptr;

  // Late bindings need GENERAL, but attachments have already transitioned directly from their previous layout.
  for (const auto &[image, mip] : pending_transfers_) {
    auto &state = image_states_.at(image)[mip];
    state.last_transfer_slice = UINT32_MAX;
    if ((state.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
         state.layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) &&
        !TransitionImage(image, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_SHADER_READ_BIT,
                         mip, 1))
      return false;
  }
  pending_transfers_.clear();
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, 1, &barrier,
                       0, nullptr, 0, nullptr);
  if (auto begin_rendering = device_->Procedures().CmdBeginRendering) {
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = extent;
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = uint32_t(count);
    rendering.pColorAttachments = colors.data();
    rendering.pDepthAttachment = ds.image ? &depth_info : nullptr;
    rendering.pStencilAttachment = HasStencil(depth_format) ? &stencil_info : nullptr;
    begin_rendering(command_, &rendering);
  } else {
    std::vector<ImageFormat> formats;
    formats.reserve(count);
    VulkanRenderTargetPool::Views views{};
    std::array<VkClearValue, 9> clear{};
    for (size_t i = 0; i < count; ++i) {
      formats.push_back(info.color_attachments[i].color_attachment->GetDesc().format);
      views[i] = colors[i].imageView;
      clear[i] = colors[i].clearValue;
    }
    views[count] = depth_info.imageView;
    clear[count] = depth_info.clearValue;
    auto pool = device_->RenderTargets();
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = pool->RenderPass(formats, depth_format, &info);
    begin.clearValueCount = uint32_t(count + (ds.image != nullptr));
    if (begin.renderPass)
      begin.framebuffer = pool->Framebuffer(begin.renderPass, extent, views, begin.clearValueCount);
    if (!begin.framebuffer) {
      recording_failed_ = true;
      return false;
    }
    begin.renderArea.extent = extent;
    begin.pClearValues = clear.data();
    vkCmdBeginRenderPass(command_, &begin, VK_SUBPASS_CONTENTS_INLINE);
  }
  graphics_scope_seen_ = true;
  rendering_ = info;
  rendering_active_ = true;
  return true;
}

bool VulkanCommandContextImpl::CmdBindVertexBuffer(uint32_t binding, IBuffer *buffer, uint64_t offset) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<IVulkanBuffer>(buffer).Get();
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
  if (!TransitionBuffer(native, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT))
    return false;
  auto handle = native->NativeBuffer();
  VkDeviceSize native_offset = offset;
  vkCmdBindVertexBuffers(command_, binding, 1, &handle, &native_offset);
  vertex_buffers_[binding] = native;
  return true;
}

bool VulkanCommandContextImpl::CmdBindIndexBuffer(IBuffer *buffer, IndexFormat format, uint64_t offset) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<IVulkanBuffer>(buffer).Get();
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
  if (!TransitionBuffer(native, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_INDEX_READ_BIT))
    return false;
  vkCmdBindIndexBuffer(command_, native->NativeBuffer(), offset,
                       format == INDEX_FORMAT_UINT16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
  index_bound_ = true;
  return true;
}

bool VulkanCommandContextImpl::CmdSetViewport(const Viewport &viewport) {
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
  VkViewport native{viewport.x,       viewport.y + viewport.height, viewport.width,
                    -viewport.height, viewport.min_depth,           viewport.max_depth};
  vkCmdSetViewport(command_, 0, 1, &native);
  viewport_set_ = true;
  return true;
}

bool VulkanCommandContextImpl::CmdSetScissor(const Scissor &scissor) {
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
  VkRect2D native{{scissor.x, scissor.y}, {scissor.width, scissor.height}};
  vkCmdSetScissor(command_, 0, 1, &native);
  scissor_set_ = true;
  return true;
}

bool VulkanCommandContextImpl::CmdDraw(uint32_t vertex_count,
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
  if (std::find(vertex_buffers_.begin(), vertex_buffers_.end(), nullptr) != vertex_buffers_.end() ||
      !RenderingMatches(program_)) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!ValidateGroups())
    return false;
  vkCmdDraw(command_, vertex_count, instance_count, first_vertex, first_instance);
  return true;
}

bool VulkanCommandContextImpl::CmdDrawIndexed(uint32_t index_count,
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
  if (std::find(vertex_buffers_.begin(), vertex_buffers_.end(), nullptr) != vertex_buffers_.end() ||
      !RenderingMatches(program_)) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (!ValidateGroups())
    return false;
  vkCmdDrawIndexed(command_, index_count, instance_count, first_index, vertex_offset, first_instance);
  return true;
}

bool VulkanCommandContextImpl::CmdEndRendering() {
  if (!RequireGraphicsQueue())
    return false;
#if !defined(NDEBUG)
  if (sealed_ || !rendering_active_) {
    recording_failed_ = true;
    return false;
  }
#endif
  if (recording_failed_)
    return false;
  if (auto end_rendering = device_->Procedures().CmdEndRendering)
    end_rendering(command_);
  else
    vkCmdEndRenderPass(command_);
  // Graphics bindings can read or write buffers without changing their tracked
  // state inside the scope. Invalidate read-only shortcuts so the next use emits
  // its dependency; the next rendering scope already has a global dependency.
  for (auto &[buffer, state] : buffer_states_)
    state = {VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  rendering_active_ = false;
  for (const auto &color : rendering_.color_attachments) {
    auto image = rhi::QueryInterfacePtr<IVulkanImage>(color.color_attachment).Get();
    // Make completed color writes available for sampling without imposing a
    // generic memory-write dependency between every post-processing pass.
    // Other uses retain their explicit transition or rendering-scope dependency.
    const auto layout = image->DefaultLayout();
    const VkAccessFlags access = layout == VK_IMAGE_LAYOUT_GENERAL
                                     ? VK_ACCESS_SHADER_READ_BIT
                                     : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    if (!TransitionImage(image, layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, access, color.mip_level, 1))
      return false;
  }
  rendering_ = {};
  return true;
}

bool VulkanCommandContextImpl::TransitionBuffer(IVulkanBuffer *buffer,
                                                VkPipelineStageFlags stages,
                                                VkAccessFlags access) {
  if (rendering_active_) {
#if defined(LONGMARCH_CUDA_RUNTIME)
    if (QueryInterfacePtr<ICUDABuffer>(buffer))
      buffer_states_.try_emplace(buffer, BufferState{stages, access});
#endif
    return true;
  }  // Graphics buffer accesses are synchronized by the explicit scope boundaries.
  auto known = buffer_states_.find(buffer);
  // Prior submissions establish availability/visibility through EndRecording's
  // global dependency or the submission's semaphore waits. Until graphics may
  // introduce untracked buffer accesses, first use needs no duplicate barrier.
  if (!graphics_scope_seen_ && known == buffer_states_.end()) {
    buffer_states_.emplace(buffer, BufferState{stages, access});
    return true;
  }
  constexpr VkAccessFlags reads =
      VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  if (known != buffer_states_.end() && (known->second.access & ~reads) == 0 && (access & ~reads) == 0) {
    if ((access & ~known->second.access) == 0 && (stages & ~known->second.stages) == 0)
      return true;
    // A new read usage needs visibility of earlier writes too (e.g. vertex -> index).
    access |= known->second.access;
    stages |= known->second.stages;
  }
  auto &state = buffer_states_
                    .try_emplace(buffer, BufferState{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT})
                    .first->second;
  VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = access;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.buffer = buffer->NativeBuffer();
  barrier.size = VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stages, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  state = {stages, access};
  return true;
}

bool VulkanCommandContextImpl::CmdUploadImage(IImage *image,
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
  auto native = rhi::QueryInterfacePtr<IVulkanImage>(image).Get();
  const auto pixel_size = ImageFormatSize(level.format);
  const uint64_t packed = uint64_t(level.width) * pixel_size;
#if !defined(NDEBUG)
  if (sealed_ || rendering_active_ || !native || !image->IsValid() ||
      (native->DeviceIdentity() != device_ || !native->SupportsQueue(OwnerQueue())) || !data ||
      IsDepthFormat(level.format) || row_pitch < packed || (level.height - 1) > (SIZE_MAX - packed) / row_pitch) {
    recording_failed_ = true;
    return false;
  }
#endif
  const uint64_t size = packed * level.height;
  std::unique_ptr<uint8_t[]> pixels;
  if (row_pitch != packed && level.height > 1) {
    pixels.reset(new uint8_t[size]);
    for (uint32_t y = 0; y < level.height; ++y)
      std::memcpy(pixels.get() + y * packed, static_cast<const uint8_t *>(data) + y * row_pitch, packed);
    data = pixels.get();
  }
  VkBufferImageCopy region{};
  auto upload = image_uploads_.Acquire(device_->UploadPool(), size, std::lcm(4u, pixel_size), region.bufferOffset);
  if (!upload || !upload->Write(data, size, region.bufferOffset) ||
      (!region.bufferOffset && !RetainResource(upload.Get())) || !RetainResource(native)) {
    recording_failed_ = true;
    return false;
  }
  if (!TransitionImage(native, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, mip_level, 1, slice))
    return false;
  const bool volume = level.type == IMAGE_TYPE_3D;
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip_level, volume ? 0 : slice, 1};
  region.imageOffset.z = volume ? static_cast<int32_t>(slice) : 0;
  region.imageExtent = {level.width, level.height, 1};
  vkCmdCopyBufferToImage(command_, upload->NativeBuffer(), native->NativeImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         1, &region);
  return !IsSingleLayer2D(level) || TransitionImage(native, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                    VK_ACCESS_SHADER_READ_BIT, mip_level, 1);
}

bool VulkanCommandContextImpl::CmdBindGroup(uint32_t index, IBindingGroup *group) {
  auto native = rhi::QueryInterfacePtr<IVulkanBindingGroup>(group).Get();
  auto version = native ? native->CurrentVersion() : nullptr;
  if (sealed_ || !binding_layout_ || !version || native->Owner() != device_ || index >= groups_.size() ||
      !SameBindingLayout(group->GetLayout(), binding_layout_->groups[index]) || !version->IsComplete()) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(version))
    return false;
  if (compute_active_) {
    groups_[index] = version;
    return true;
  }
  return BindGroupVersion(index, version);
}

bool VulkanCommandContextImpl::BindGroups() {
  ++shader_scope_;
  for (uint32_t i = 0; i < groups_.size(); ++i)
    if (groups_[i] && !BindGroupVersion(i, groups_[i]))
      return false;
  return true;
}

bool VulkanCommandContextImpl::BindGroupVersion(uint32_t index, IVulkanBindingVersion *native) {
  const VkPipelineStageFlags stages = ray_program_      ? VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                                      : compute_active_ ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                        : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
  const auto &bindings = native->GetLayout().bindings;
  const auto &references = native->GetReferences();
  for (size_t binding_index = 0; binding_index < bindings.size(); ++binding_index) {
    const auto &b = bindings[binding_index];
    if (b.type == BINDING_SAMPLER)
      continue;
    const VkAccessFlags access = VK_ACCESS_SHADER_READ_BIT | (WritableBinding(b.type) ? VK_ACCESS_SHADER_WRITE_BIT : 0);
    for (uint32_t i = 0; i < b.count; ++i) {
      auto object = references[binding_index][i].Get();
      if (b.type == BINDING_ACCELERATION_STRUCTURE) {
        auto top = rhi::QueryInterfacePtr<IVulkanTopLevelAccelerationStructure>(object).Get();
        for (const auto &blas : top->BottomLevels())
          if (!RetainResource(blas.Get()))
            return false;
      } else if (b.type <= BINDING_RW_BYTE_ADDRESS_BUFFER) {
        auto buffer = rhi::QueryInterfacePtr<IVulkanBuffer>(object).Get();
        assert(!buffer || buffer->Owner() == device_);
        if (!TransitionBuffer(buffer, stages, b.type == BINDING_UNIFORM_BUFFER ? VK_ACCESS_UNIFORM_READ_BIT : access))
          return false;
      } else {
        const auto &view = native->GetImageView(binding_index, i);
        auto image = rhi::QueryInterfacePtr<IVulkanImage>(view.image).Get();
        if (rendering_active_) {
          if (image->DefaultLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            recording_failed_ = true;
            return false;
          }
          const auto levels = rhi::QueryInterfacePtr<IImage>(image)->GetDesc().mip_levels;
          // Untouched mips still need a valid source stage for their first layout transition.
          auto &states =
              image_states_
                  .try_emplace(image, levels, ImageState{VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0})
                  .first->second;
          for (uint32_t mip = view.base_mip; mip < view.base_mip + view.mip_count; ++mip) {
            auto &state = states[mip];
            if (state.layout != VK_IMAGE_LAYOUT_GENERAL) {
              recording_failed_ = true;
              return false;
            }
            state.stages |= stages;
            state.access |= access;
          }
        } else if (!TransitionImage(image, VK_IMAGE_LAYOUT_GENERAL, stages, access, view.base_mip, view.mip_count))
          return false;
      }
    }
  }
  groups_[index] = native;
  auto set = native->Set();
  vkCmdBindDescriptorSets(command_,
                          ray_program_      ? VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR
                          : compute_active_ ? VK_PIPELINE_BIND_POINT_COMPUTE
                                            : VK_PIPELINE_BIND_POINT_GRAPHICS,
                          native_program_->NativeLayout(), index, 1, &set, 0, nullptr);
  return true;
}

bool VulkanCommandContextImpl::ValidateGroups() {
  for (size_t i = 0; i < groups_.size(); ++i) {
    if (!groups_[i] && !binding_layout_->groups[i].bindings.empty()) {
      recording_failed_ = true;
      return false;
    }
    if (groups_[i]) {
#if !defined(NDEBUG)
      const auto &layout = groups_[i]->GetLayout();
      for (size_t binding_index = 0; binding_index < layout.bindings.size(); ++binding_index) {
        const auto type = layout.bindings[binding_index].type;
        if (!IsImageBinding(type))
          continue;
        for (uint32_t element = 0; element < layout.bindings[binding_index].count; ++element) {
          const auto &view = groups_[i]->GetImageView(binding_index, element);
          if (view.image == rendering_.depth_stencil.image && !view.base_mip) {
            recording_failed_ = true;
            return false;
          }
          for (const auto &color : rendering_.color_attachments)
            if (color.color_attachment == view.image && color.mip_level >= view.base_mip &&
                color.mip_level < view.base_mip + view.mip_count) {
              recording_failed_ = true;
              return false;
            }
        }
      }
#endif
    }
  }
  return !recording_failed_;
}

bool VulkanCommandContextImpl::CmdBindRayTracingProgram(IRayTracingProgram *program) {
  auto native = rhi::QueryInterfacePtr<IVulkanRayTracingProgram>(program).Get();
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
  vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, native->NativePipeline());
  return true;
}

bool VulkanCommandContextImpl::CmdDispatchRays(uint32_t width,
                                               uint32_t height,
                                               uint32_t depth,
                                               IShaderBindingTable *sbt) {
  if (sealed_ || rendering_active_ || !ray_program_ || !width || !height || !depth) {
    recording_failed_ = true;
    return false;
  }
  if (recording_failed_)
    return false;
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &rt};
  vkGetPhysicalDeviceProperties2(device_->NativePhysicalDevice(), &properties);
  if (uint64_t(width) * height > uint64_t(rt.maxRayDispatchInvocationCount) / depth) {
    recording_failed_ = true;
    return false;
  }
  if (!ValidateGroups() || !BindGroups())
    return false;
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
  std::array<VkStridedDeviceAddressRegionKHR, 4> tables{};
  for (size_t i = 0; i < 4; ++i)
    tables[i] = {regions[i].address, regions[i].stride, regions[i].size};
  auto trace = device_->Procedures().CmdTraceRaysKHR;
  trace(command_, &tables[0], &tables[1], &tables[2], &tables[3], width, height, depth);
  return true;
}

IDownloadToken *VulkanCommandContextImpl::CmdDownloadBuffer(IBuffer *buffer, uint64_t offset, uint64_t size) {
  auto native = rhi::QueryInterfacePtr<IVulkanBuffer>(buffer).Get();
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
  return RegisterDownload(ObjectPtr<IVulkanDownloadToken>::Adopt(CreateVulkanDownloadToken(std::move(lease), size)));
}

IDownloadToken *VulkanCommandContextImpl::CmdDownloadImage(IImage *image, const ImageDownloadRegion &region) {
  auto native = rhi::QueryInterfacePtr<IVulkanImage>(image).Get();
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
  // SelectQueues only chooses a separate compute family when it lacks graphics.
  // Without maintenance10 that family cannot copy a depth aspect to a buffer.
  if (compute_queue_ && IsDepthFormat(desc.format) &&
      device_->QueueFamily(QUEUE_TYPE_COMPUTE) != device_->QueueFamily(QUEUE_TYPE_MAIN)) {
    recording_failed_ = true;
    ReportError(-1, "Vulkan depth readback requires a graphics-capable queue family.");
    return nullptr;
  }
  if (region.x >= desc.width || region.y >= desc.height) {
    recording_failed_ = true;
    return nullptr;
  }
  const uint32_t width = region.width ? region.width : desc.width - region.x;
  const uint32_t height = region.height ? region.height : desc.height - region.y;
  const auto pixel_size = ImageFormatSize(desc.format);
  const uint64_t packed = uint64_t(width) * pixel_size;
  if (width > desc.width - region.x || height > desc.height - region.y || !packed || height > SIZE_MAX / packed) {
    recording_failed_ = true;
    return nullptr;
  }
  VkBufferImageCopy copy{};
  auto lease =
      image_downloads_.Acquire(device_->DownloadPool(), packed * height, std::lcm(4u, pixel_size), copy.bufferOffset);
  if (!lease || !RetainResource(native)) {
    recording_failed_ = true;
    return nullptr;
  }
  if (!TransitionImage(native, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT, region.mip_level, 1))
    return nullptr;
  const bool volume = desc.type == IMAGE_TYPE_3D;
  copy.imageSubresource = {static_cast<VkImageAspectFlags>(IsDepthFormat(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                                      : VK_IMAGE_ASPECT_COLOR_BIT),
                           region.mip_level, volume ? 0 : region.slice, 1};
  copy.imageOffset = {static_cast<int32_t>(region.x), static_cast<int32_t>(region.y),
                      volume ? static_cast<int32_t>(region.slice) : 0};
  copy.imageExtent = {width, height, 1};
  vkCmdCopyImageToBuffer(command_, native->NativeImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, lease->NativeBuffer(),
                         1, &copy);
  return RegisterDownload(ObjectPtr<IVulkanDownloadToken>::Adopt(
      CreateVulkanDownloadToken(std::move(lease), packed * height, copy.bufferOffset)));
}

ICommandContext *CreateVulkanCommandContext(IVulkanQueue *queue) {
  return VulkanCommandContextImpl::Create(queue);
}

bool VulkanCommandContextImpl::CmdDrawImGui(IWindow *window, IImage *target) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<IVulkanWindow>(window).Get();
  auto image = rhi::QueryInterfacePtr<IVulkanImage>(target).Get();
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

bool VulkanCommandContextImpl::CmdPresentImage(IWindow *window, IImage *frame_img, ColorSpace frame_color_space) {
  if (!RequireGraphicsQueue())
    return false;
  auto native = rhi::QueryInterfacePtr<IVulkanWindow>(window).Get();
  auto image = rhi::QueryInterfacePtr<IVulkanImage>(frame_img).Get();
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

bool VulkanCommandContextImpl::RenderingMatches(const IProgram *program) const {
  const auto &desc = program->GetDesc();
  if (desc.color_formats.size() != rendering_.color_attachments.size())
    return false;
  for (size_t i = 0; i < desc.color_formats.size(); ++i)
    if (desc.color_formats[i] != rendering_.color_attachments[i].color_attachment->GetDesc().format)
      return false;
  return desc.depth_stencil.format ==
         (rendering_.depth_stencil.image ? rendering_.depth_stencil.image->GetDesc().format : IMAGE_FORMAT_UNKNOWN);
}

void VulkanCommandContextImpl::InitializeCommandContext(IVulkanQueue *queue) {
  queue_ = queue;
}

rhi::ISubmissionToken *VulkanCommandContextImpl::Submit(const rhi::SubmitInfo &info) {
  try {
    auto submission = queue_->Submit(ObjectPtr<IVulkanCommandContext>::Retain(this), info);
    return rhi::QueryInterfacePtr<ISubmissionToken>(submission.Get()).Detach();
  } catch (const std::system_error &error) {
    ReportError(error.code().value(), error.what());
  }
  return nullptr;
}

void VulkanCommandContextImpl::BindDownloads(rhi::ISubmissionToken *submission) {
  for (const auto &token : downloads_)
    token->BindSubmission(submission);
}

void VulkanCommandContextImpl::ReleaseDownloads() {
  downloads_.clear();
}

IDownloadToken *VulkanCommandContextImpl::RegisterDownload(ObjectPtr<IVulkanDownloadToken> token) {
  downloads_.push_back(token);
  return rhi::QueryInterfacePtr<IDownloadToken>(token.Get()).Detach();
}

bool VulkanCommandContextImpl::RetainResource(rhi::IObject *resource) {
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

bool VulkanCommandContextImpl::Seal() {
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

IVulkanQueue *VulkanCommandContextImpl::OwnerQueue() const {
  return queue_;
}

const void *VulkanCommandContextImpl::DeviceIdentity() const {
  return queue_->Owner();
}

void VulkanCommandContextImpl::MarkSubmitted() {
  submitted_ = true;
}

bool VulkanCommandContextImpl::WasSubmitted() const {
  return submitted_;
}
}  // namespace grassland::rhi::backend::vulkan
