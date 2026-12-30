#include <algorithm>
#include <cassert>
#include <cstring>

#include "grassland/rhi/backend/d3d12/d3d12_acceleration_structure.h"
#include "grassland/rhi/backend/d3d12/d3d12_command_context.h"

namespace grassland::rhi::backend::d3d12 {
namespace {
// A built structure can be consumed by another build, compaction, postbuild queries,
// inline ray queries in a shader, or a ray tracing pipeline.
const BufferScope structure_read{D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                                     D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
                                     D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE |
                                     D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                                 D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ};

void BuildStructure(ID3D12GraphicsCommandList7 *list,
                    ID3D12Resource *destination,
                    ID3D12Resource *scratch,
                    const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC &build) {
  // The scratch pool can return the same storage for consecutive builds.
  const BufferScope scratch_access{
      D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_ALL_SHADING,
      D3D12_BARRIER_ACCESS_UNORDERED_ACCESS};
  SynchronizeBuffer(list, scratch, scratch_access, scratch_access);
  BufferScope result{D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                     D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE};
  if (build.SourceAccelerationStructureData)
    result.access |= D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ;
  SynchronizeBuffer(list, destination, structure_read, result);
  list->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
  SynchronizeBuffer(list, destination, result, structure_read);
}
}  // namespace

bool D3D12CommandContextImpl::CmdBuildBottomLevelAccelerationStructure(
    IBottomLevelAccelerationStructure *destination,
    const std::vector<AccelerationStructureGeometryBuffers> &geometries,
    AccelerationStructureBuildMode mode) {
  auto target = rhi::QueryInterfacePtr<ID3D12AccelerationStructure>(destination).Get();
  if (!ray_list_ || !target || target->Owner() != device_ || rendering_active_ ||
      (mode != ACCELERATION_STRUCTURE_BUILD && mode != ACCELERATION_STRUCTURE_UPDATE) ||
      (mode == ACCELERATION_STRUCTURE_UPDATE && !target->AllowsUpdate()) ||
      (mode == ACCELERATION_STRUCTURE_BUILD && target->IsCompactStorage())) {
    recording_failed_ = true;
    return false;
  }
#if !defined(NDEBUG)
  if (!ValidateGeometryBuffers(destination->GetDesc(), geometries)) {
    recording_failed_ = true;
    return false;
  }
#endif
  auto scratch = device_->ScratchPool().Acquire(target->ScratchSize(mode));
  if (!scratch)
    return false;
  if (!RetainResource(destination))
    return false;
  if (!RetainResource(scratch.Get()))
    return false;
  for (const auto &geometry : geometries) {
    for (const auto &view : {geometry.data, geometry.indices}) {
      if (!view.buffer)
        continue;
      auto buffer = rhi::QueryInterfacePtr<ID3D12Buffer>(view.buffer).Get();
      assert(buffer && buffer->Owner() == device_);
      if (!RetainResource(buffer))
        return false;
      if (!TransitionResource(buffer->NativeBuffer(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              buffer->DefaultState()))
        return false;
    }
  }
  auto native = NativeGeometries(device_, destination->GetDesc(), geometries);
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
  build.Inputs = target->NativeInputs();
  build.Inputs.pGeometryDescs = native.data();
  build.DestAccelerationStructureData = target->Address();
  build.ScratchAccelerationStructureData = scratch->NativeBuffer()->GetGPUVirtualAddress();
  if (mode == ACCELERATION_STRUCTURE_UPDATE) {
    build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    build.SourceAccelerationStructureData = target->Address();
  }
  BuildStructure(enhanced_list_.Get(), target->NativeResource(), scratch->NativeBuffer(), build);
  return true;
}

bool D3D12CommandContextImpl::CmdBuildTopLevelAccelerationStructure(ITopLevelAccelerationStructure *destination,
                                                                    const std::vector<RayTracingInstance> &instances,
                                                                    AccelerationStructureBuildMode mode) {
  auto target = rhi::QueryInterfacePtr<ID3D12TopLevelAccelerationStructure>(destination).Get();
  if (!ray_list_ || !target || target->Owner() != device_ || rendering_active_ ||
      (mode != ACCELERATION_STRUCTURE_BUILD && mode != ACCELERATION_STRUCTURE_UPDATE) ||
      (mode == ACCELERATION_STRUCTURE_UPDATE && !target->AllowsUpdate()) ||
      (mode == ACCELERATION_STRUCTURE_BUILD && target->IsCompactStorage()) ||
      !ValidateInstances(destination->GetDesc(), instances)) {
    recording_failed_ = true;
    return false;
  }
  if (mode == ACCELERATION_STRUCTURE_UPDATE) {
    auto pending = as_dependencies_.find(target);
    const size_t previous_count =
        pending == as_dependencies_.end() ? target->BottomLevels().size() : pending->second.size();
    if (instances.size() != previous_count) {
      recording_failed_ = true;
      return false;
    }
  }
  std::vector<D3D12_RAYTRACING_INSTANCE_DESC> native(instances.size());
  for (size_t i = 0; i < instances.size(); ++i) {
    const auto &instance = instances[i];
    auto blas = rhi::QueryInterfacePtr<ID3D12AccelerationStructure>(instance.blas).Get();
#if !defined(NDEBUG)
    if (!blas || blas->Owner() != device_) {
      recording_failed_ = true;
      return false;
    }
#endif
    if (!RetainResource(blas))
      return false;
    std::memcpy(native[i].Transform, instance.transform.data(), sizeof(native[i].Transform));
    native[i].InstanceID = instance.custom_index;
    native[i].InstanceContributionToHitGroupIndex = instance.hit_group_offset;
    native[i].InstanceMask = instance.mask;
    native[i].AccelerationStructure = blas->Address();
    if (instance.disable_triangle_culling)
      native[i].Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
    if (instance.front_counter_clockwise)
      native[i].Flags |= D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE;
  }
  auto upload = device_->UploadPool().Acquire(
      std::max<uint64_t>(sizeof(D3D12_RAYTRACING_INSTANCE_DESC), native.size() * sizeof(native[0])));
  if (!upload)
    return false;
  if (!native.empty()) {
    if (!upload->Write(native.data(), native.size() * sizeof(native[0])))
      return false;
  }
  auto scratch = device_->ScratchPool().Acquire(target->ScratchSize(mode));
  if (!scratch)
    return false;
  if (!RetainResource(destination))
    return false;
  if (!RetainResource(upload.Get()))
    return false;
  if (!RetainResource(scratch.Get()))
    return false;
  // Do not change an existing TLAS's ownership when a recording is abandoned.
  for (const auto &blas : target->BottomLevels())
    if (!RetainResource(blas.Get()))
      return false;
  std::vector<ObjectPtr<IBottomLevelAccelerationStructure>> dependencies;
  dependencies.reserve(instances.size());
  for (const auto &instance : instances)
    dependencies.push_back(ObjectPtr<IBottomLevelAccelerationStructure>::Retain(instance.blas));
  as_dependencies_[target] = std::move(dependencies);
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
  build.Inputs = target->NativeInputs();
  build.Inputs.NumDescs = uint32_t(instances.size());
  build.Inputs.InstanceDescs = upload->NativeBuffer()->GetGPUVirtualAddress();
  build.DestAccelerationStructureData = target->Address();
  build.ScratchAccelerationStructureData = scratch->NativeBuffer()->GetGPUVirtualAddress();
  if (mode == ACCELERATION_STRUCTURE_UPDATE) {
    build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    build.SourceAccelerationStructureData = target->Address();
  }
  BuildStructure(enhanced_list_.Get(), target->NativeResource(), scratch->NativeBuffer(), build);
  return true;
}

bool D3D12CommandContextImpl::CmdQueryCompactedSize(IAccelerationStructure *structure) {
  auto target = rhi::QueryInterfacePtr<ID3D12AccelerationStructure>(structure).Get();
  if (!ray_list_ || !target || target->Owner() != device_ || !target->AllowsCompaction() || rendering_active_) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(structure))
    return false;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC query{};
  query.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
  query.DestBuffer = target->CompactionOutput()->GetGPUVirtualAddress();
  auto address = target->Address();
  const BufferScope emit{D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                         D3D12_BARRIER_ACCESS_UNORDERED_ACCESS};
  const BufferScope copy{D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE};
  if (!TransitionResource(target->CompactionReadback(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST))
    return false;
  ray_list_->EmitRaytracingAccelerationStructurePostbuildInfo(&query, 1, &address);
  SynchronizeBuffer(enhanced_list_.Get(), target->CompactionOutput(), emit, copy);
  list_->CopyBufferRegion(target->CompactionReadback(), 0, target->CompactionOutput(), 0, sizeof(uint64_t));
  SynchronizeBuffer(enhanced_list_.Get(), target->CompactionOutput(), copy, emit);
  return true;
}

bool D3D12CommandContextImpl::CmdCompactAccelerationStructure(IAccelerationStructure *source,
                                                              IAccelerationStructure *destination) {
  auto from = rhi::QueryInterfacePtr<ID3D12AccelerationStructure>(source).Get();
  auto to = rhi::QueryInterfacePtr<ID3D12AccelerationStructure>(destination).Get();
  if (!ray_list_ || !from || !to || from == to || from->Owner() != device_ || to->Owner() != device_ ||
      !from->AllowsCompaction() || !to->IsCompactStorage() || source->GetType() != destination->GetType() ||
      rendering_active_) {
    recording_failed_ = true;
    return false;
  }
  if (!RetainResource(source))
    return false;
  if (!RetainResource(destination))
    return false;
  if (auto top = rhi::QueryInterfacePtr<ID3D12TopLevelAccelerationStructure>(source).Get()) {
    auto pending = as_dependencies_.find(top);
    auto dependencies = pending == as_dependencies_.end() ? top->BottomLevels() : pending->second;
    for (const auto &blas : dependencies)
      if (!RetainResource(blas.Get()))
        return false;
    auto target = rhi::QueryInterfacePtr<ID3D12TopLevelAccelerationStructure>(destination).Get();
    for (const auto &blas : target->BottomLevels())
      if (!RetainResource(blas.Get()))
        return false;
    as_dependencies_[target] = std::move(dependencies);
  }
  const BufferScope write{D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                          D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE};
  SynchronizeBuffer(enhanced_list_.Get(), to->NativeResource(), structure_read, write);
  ray_list_->CopyRaytracingAccelerationStructure(to->Address(), from->Address(),
                                                 D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
  SynchronizeBuffer(enhanced_list_.Get(), to->NativeResource(), write, structure_read);
  return true;
}
}  // namespace grassland::rhi::backend::d3d12
