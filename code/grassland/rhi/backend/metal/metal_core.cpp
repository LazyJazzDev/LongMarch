#include "grassland/rhi/backend/metal/metal_core.h"

#include <TargetConditionals.h>
#include <sys/sysctl.h>

#include "grassland/rhi/backend/metal/metal_device.h"
#include "grassland/rhi/backend/metal/metal_util.h"

namespace grassland::rhi::backend::metal {

MetalCoreImpl::MetalCoreImpl(const CoreDesc &desc) : enable_debug_(desc.enable_debug) {
}

bool MetalCoreImpl::DebugEnabled() const {
  return enable_debug_;
}

rhi::ICore *MetalCoreImpl::CreateMetalCore(const CoreDesc &desc) {
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto core = std::unique_ptr<MetalCoreImpl>(new MetalCoreImpl(desc));
  uint64_t host_memory = 0;
  size_t size = sizeof(host_memory);
  if (sysctlbyname("hw.memsize", &host_memory, &size, nullptr, 0) != 0)
    host_memory = 0;  // Unknown capacity does not prevent device creation.

  auto add_device = [&](MTL::Device *device) {
    PhysicalDevice info{};
    const auto name = device->name();
    info.name = name ? name->utf8String() : "Metal device";
    info.type = device->hasUnifiedMemory() ? PHYSICAL_DEVICE_TYPE_INTEGRATED : PHYSICAL_DEVICE_TYPE_DEDICATED;
    info.unified_memory = host_memory;
    // Metal exposes a recommended working-set budget, not portable VRAM capacity.
    // Leave dedicated_memory unknown (zero) instead of reporting that budget as VRAM.
    info.ray_query_feature = device->supportsRaytracing();
    // Metal intersectors run inside compute/render shaders. They do not provide
    // DXR/Vulkan ray-generation/miss/hit pipeline stages or geometry shaders.
    info.ray_tracing_pipeline_feature = false;
    info.geometry_shader_feature = false;
    info.compute_subgroup_vote_feature =
        device->supportsFamily(MTL::GPUFamilyApple6) || device->supportsFamily(MTL::GPUFamilyMac2);
    info.mip_feature.max_image_dimension_2d =
        device->supportsFamily(MTL::GPUFamilyApple3) || device->supportsFamily(MTL::GPUFamilyMac1) ? 16384 : 8192;
    info.mip_feature.max_anisotropy = 16;
    // Metal provides bias per sampling operation, not as sampler state.
    info.mip_feature.min_lod_bias = info.mip_feature.max_lod_bias = 0;
    const bool writable_textures = SupportsWritableTextures(device);
    for (int index = IMAGE_FORMAT_UNKNOWN + 1; index < IMAGE_FORMAT_COUNT; ++index) {
      const auto format = static_cast<ImageFormat>(index);
      const auto native = NativeImageFormat(format);
      if (native == MTL::PixelFormatInvalid)
        continue;
      auto descriptor = MTL::TextureDescriptor::texture2DDescriptor(native, 4, 4, true);
      descriptor->setStorageMode(MTL::StorageModePrivate);
      descriptor->setUsage(MTL::TextureUsageShaderRead);
      auto texture = NS::TransferPtr(device->newTexture(descriptor));
      if (!texture)
        continue;
      auto &feature = info.format_features[index];
      feature.max_mip_levels =
          ImageMipLevelCount(info.mip_feature.max_image_dimension_2d, info.mip_feature.max_image_dimension_2d);
      feature.sampled = true;
      const bool float32 = format == IMAGE_FORMAT_R32_SFLOAT || format == IMAGE_FORMAT_R32G32_SFLOAT ||
                           format == IMAGE_FORMAT_R32G32B32A32_SFLOAT;
      feature.linear_filter = !IsSignedIntegerFormat(format) && !IsUnsignedIntegerFormat(format) &&
                              (!float32 || device->supports32BitFloatFiltering());
      feature.storage = writable_textures && SupportsImageStorage(format);
      feature.linear_blit = false;  // Metal blit encoders do not expose filtered image blits.
      feature.mip_compute_generation = feature.linear_filter && feature.storage && IsColorFormat(format);
    }
    core->adapters_.push_back({NS::RetainPtr(device), std::move(info)});
  };

#if TARGET_OS_OSX
  auto devices = NS::TransferPtr(MTL::CopyAllDevices());
  if (!devices) {
    ReportError(-1, "MTLCopyAllDevices failed.");
    return {};
  }
  for (NS::UInteger i = 0; i < devices->count(); ++i) {
    auto device = devices->object<MTL::Device>(i);
    if (!device) {
      ReportError(-1, "Metal device enumeration returned a null device.");
      return {};
    }
    add_device(device);
  }
#else
  auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!device) {
    ReportError(-1, "MTLCreateSystemDefaultDevice failed.");
    return {};
  }
  add_device(device.get());
#endif
  return core.release();
}

std::vector<PhysicalDevice> MetalCoreImpl::GetPhysicalDevices() const {
  std::vector<PhysicalDevice> devices;
  for (const auto &adapter : adapters_)
    devices.push_back(adapter.info);
  return devices;
}

rhi::IDevice *MetalCoreImpl::CreateDevice(int32_t device_idx) {
#if !defined(NDEBUG)
  if (device_idx < 0 || static_cast<size_t>(device_idx) >= adapters_.size()) {
    ReportError(-1, "Physical device ID is out of range.");
    return {};
  }
#endif
  const auto &adapter = adapters_[device_idx];
  // Metal's enumerated MTLDevice is already usable; no feature enable mask or
  // separate logical-device creation exists. Each wrapper owns a native retain.
  return IMetalDevice::Create(adapter.info, this, adapter.native);
}

rhi::ICore *IMetalCore::CreateMetalCore(const CoreDesc &desc) {
  return MetalCoreImpl::CreateMetalCore(desc);
}
}  // namespace grassland::rhi::backend::metal
