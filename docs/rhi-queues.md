# RHI queues, timelines, and completion

A Device provides stable Main, Assist and Compute queues through `GetQueue`.
Main and Assist support graphics, compute and transfers. Swapchain images are
Main-only. Create contexts through their queue. Each context permanently
belongs to that queue and is single-use. Submit it with `context->Submit(info)`.

Vulkan prefers two native queues in one graphics+compute family. If only one is
available, Main and Assist share the native queue and its submission mutex but
keep separate timelines. D3D12 uses DIRECT queues for Main and Assist and a
COMPUTE queue for Compute. Logical queue identity does not guarantee
independent GPU execution.

## Image state and first use

The D3D12 backend requires Enhanced Barriers. Enumeration skips adapters without
`D3D12_OPTIONS12.EnhancedBarriersSupported` or `ID3D12Device10`. Device creation
checks these capabilities again.

D3D12 and Vulkan track subresources within each context. A uniform image needs
one state. Partial updates split that state by mip and plane, then by contiguous
layer ranges. Only heavily fragmented rows expand into dense arrays. Equal
neighbors merge and uniform rows collapse again. A 3D mip shares one layout
across all Z slices. On submission, allocated images return to `COMMON` on
D3D12 and `GENERAL` on Vulkan. The backend still orders overlapping writes
when the layout stays unchanged.

Creating an allocated image issues no queue work on either backend. The first
submission that uses it checks the pending initialization again, so contexts
can be recorded in a different order. Vulkan batches initial transitions from
`UNDEFINED` to `GENERAL` in the same submission as the recorded commands. All
three Vulkan queues support this transition.

D3D12 prepends any required metadata discards to the current submission.
A full first overwrite of every subresource can satisfy initialization on a
capable queue. If Compute first uses a render target or depth/stencil image
without UAV support, even for a full upload, the backend batches these images
into one Assist submission. Compute waits on its fence on the GPU. This does
not make graphics commands or depth clears available on Compute. A discard
leaves texels undefined. Write their contents before reading them.

Submit uses of the same image in producer order, even if recorded in reverse.
Pass producer events for cross-queue dependencies. The automatic wait only
covers the internal initialization. Avoid queuing an Assist wait for a future
Compute signal when that Compute submission may need Assist to initialize an
image. This would introduce a GPU dependency cycle.

## Depth readback on Vulkan

Use Main or Assist for `CmdDownloadImage` on depth images. Compute can perform
this copy only when it shares the graphics queue family. Sampling a D32 image
in a compute shader works on both queue families.

## Events and dependencies

`ITimeline` exposes completion queries and CPU waits. `Event { timeline, value }`
is a borrowed timeline point; its Device must outlive every use of the Event.

Pass producer completion Events in `SubmitInfo::waits` for cross-queue GPU
dependencies. Repeated waits on one timeline use the greatest value. CPU submit
order alone does not synchronize different queues. When logical queues share a
native queue, submit producers before consumers to avoid blocking a producer
behind its own consumer.

A completed Event means the GPU reached that point. A completed SubmissionToken
also means CPU-side retirement and result processing finished. Wait for the
download token before reading downloaded CPU storage; waiting for its Event alone
is insufficient. Submitted work retains its resources through retirement even
if the caller releases the context or token.

`Device::WaitEvents(events, wait_all)` supports All/Any waits. Duplicate timelines
use the maximum value for All and the minimum for Any. Empty All succeeds; empty
Any returns false. Timeline waits may precede the corresponding signal submission.

## Completion and presentation

Each Queue owns its pending submissions. A Device collector retires completed
work without requiring another Submit. Submission records are registered before
native submission; rejected work is removed. Completion processing runs outside
the queue submission lock, so blocked Assist work does not prevent completed Main
work from retiring. Shutdown wakes the collector and drains pending work.

Metal uses MTLEvent for GPU dependencies and a separate MTLSharedEvent for host
progress. Completion callbacks publish host progress or failure and wake the
collector, without polling or repeated collector listener registration.

Preparing the next swapchain image occurs outside the submission lock and does
not change the current submission result. Vulkan consumes binary acquisition
semaphores on Main before exposing the image; the swapchain manages WSI semaphore
reuse internally.

See `demo/rhi_multiqueue` for an upload/compute/readback example and an intentionally
unsynchronized comparison.
