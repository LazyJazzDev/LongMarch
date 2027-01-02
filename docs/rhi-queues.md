# RHI queues, timelines, and completion

A Device provides stable Main and Assist queues through `GetQueue`. Both support
graphics, compute, and transfer commands; swapchain images are Main-only.
Create contexts through their queue. Each context permanently belongs to that
queue and is single-use; submit it with `context->Submit(info)`.

Vulkan prefers two native queues in one graphics+compute family. If only one is
available, Main and Assist share the native queue and its submission mutex but
keep separate timelines. D3D12 uses two DIRECT queues; Metal uses two command
queues. Logical queue identity does not guarantee independent GPU execution.

## Depth readback on Vulkan

Use Main or Assist for `CmdDownloadImage` on D16 or D32 images. Compute can
perform this copy only when it shares the graphics queue family. A dedicated
Compute queue rejects the copy and invalidates the recording. Sampling D32 in
a compute shader works on both families. For example, an Assist submission can
write depth, then Compute can wait for its event, sample depth and download a
color result. D24S8 readback remains unsupported on all queues.

## Events and dependencies

`ITimeline` exposes completion queries and CPU waits. `Event { timeline, value }`
is a borrowed timeline point; its Device must outlive every use of the Event.

For cross-queue GPU dependencies, prefer submitting the producer first and
passing the event from `ISubmissionToken::GetEvent()` to the consumer in
`SubmitInfo::waits`. The CPU can submit the consumer while the producer is
still running. CPU submit order alone does not synchronize different queues.
Repeated waits on one timeline use the greatest value.

A completed Event means the GPU reached that point. A completed SubmissionToken
also means CPU-side retirement and result processing finished. Wait for the
download token before reading downloaded CPU storage; waiting for its Event alone
is insufficient. Submitted work retains its resources through retirement even
if the caller releases the context or token.

`Device::WaitEvents(events, wait_all)` supports All/Any waits. Duplicate timelines
use the maximum value for All and the minimum for Any. Empty All succeeds and
empty Any returns false.

### Waiting for future events

The RHI allows a wait on a queue timeline before the corresponding signal has
been submitted. The caller must ensure that the signal will be submitted and
can execute independently of the wait. A missing signal or a dependency cycle
can block the queue indefinitely. A CPU wait can also deadlock if it blocks
the thread responsible for submitting the signal.

A wait is satisfied when the timeline reaches or exceeds the requested value.
Computing `previous.value + 1` does not reserve that value for your next
submission. Internal backend work can signal it first, letting the consumer
run before the intended producer.

Check for indirect dependencies through external work and shared native
queues. If two logical queues share a native queue, submitting the wait first
can leave the signal stuck behind it.

Even separate queues can depend on each other through backend work. For
example, suppose Assist waits for a future Compute event. If that Compute
submission needs [D3D12 image initialization on Assist](#first-use-of-d3d12-images),
the backend queues the discard behind the wait. Compute then waits for the
discard, so neither queue can advance. This can happen even if the earlier
Assist submission never touches the image.

## First use of D3D12 images

Creating an image submits no commands and never waits for GPU initialization.
The D3D12 backend uses Enhanced Barriers and explicitly initializes metadata for
[placed render targets and depth
textures](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createplacedresource#notes-on-the-required-resource-initialization)
on first use. Committed textures and swapchain frames skip this
step. Initial texel values are unspecified. Write contents before reading them.

The first submission using the image initializes it as a whole. The backend
skips the extra discard only if the first command accessing the image covers
all mips and planes by itself. For a single-mip color image, a full upload,
clear or explicit discard at attachment load qualifies. A single-mip depth
image needs a full depth clear, including stencil if the format has it.

Later commands cannot change that decision. Uploading each mip separately
still requires a whole-image discard, even if one context uploads every mip.
Reading an image before fully overwriting it also requires the discard.

When needed, the backend records a whole-image
[`DiscardResource`](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-discardresource)
for each image that still needs it. Texture barriers transition the whole image
from `UNDEFINED` to the appropriate render target, depth/stencil write or UAV
layout before the discard and restore `COMMON` afterwards.
All discards in one submission share a
single native command list and allocator borrowed from the pool. The submitting
context acquires this pair only if at least one discard remains.

- On Main or Assist, the initialization list executes immediately before the
  user list in the same batch.
- During Compute recording, a single flag selects Assist for the whole batch
  as soon as an image needs a discard and lacks UAV support. All remaining
  discards run on one DIRECT list on Assist. Compute waits for the Assist
  signal before executing the user list.
- If the flag stays clear, Compute executes the initialization list locally.
  A full upload of a single-mip non-UAV image does not set the flag.
  Depth clears still require Main or Assist.

At submission, the backend skips images already initialized by another
context and keeps the queue chosen during recording. For example, a Compute
context reads a new depth image and clears mip zero of a multi-mip UAV image.
If Main initializes the depth image first, the UAV discard still runs on
Assist. If Main initializes both images first, Compute submits its user list
without an initialization list or an internal wait.

Each internal Assist submission advances the Assist timeline once. The matching
Compute wait leaves `SubmitInfo::waits` unchanged. Compute completion covers the
Assist work, so the original context keeps both list/allocator pairs and the
images alive together. There is no separate Assist context, submission token
or retirement record.

The backend closes all lists and enqueues the caller's explicit waits before
starting Assist work. Failure at this stage rejects the submission. Once the
Assist list has been submitted, failure to signal its fence or enqueue
the matching Compute wait is fatal. The backend reports the error and aborts
the process, since rejecting the submission could release resources still in
use by Assist. The normal handling of presentation and final queue signal
failures is unchanged.

Contexts may be recorded in either order. Submit the first producer before its
consumers and pass its event to other queues via `SubmitInfo::waits`, even if
they access different mips. The first submission may discard the entire image.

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
