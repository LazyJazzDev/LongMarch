#include "grassland/rhi/backend/d3d12/d3d12_core.h"

#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/util/string_convert.h"

namespace grassland::rhi::backend::d3d12 {

D3D12CoreImpl::D3D12CoreImpl() {
}

namespace {
bool SupportsEnhancedBarriers(::ID3D12Device *device) {
  // CreateResource3 requires the enhanced-barrier resource creation interface.
  ComPtr<::ID3D12Device10> enhanced;
  D3D12_FEATURE_DATA_D3D12_OPTIONS12 options{};
  return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options, sizeof(options))) &&
         options.EnhancedBarriersSupported && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&enhanced)));
}

bool DescribeDevice(IDXGIAdapter1 *adapter, ::ID3D12Device *device, PhysicalDevice &info) {
  DXGI_ADAPTER_DESC1 desc{};
  const HRESULT result = adapter->GetDesc1(&desc);
  if (FAILED(result)) {
    ReportError(result, "IDXGIAdapter1::GetDesc1 failed.");
    return false;
  }
  info = {};
  info.name = WStringToString(desc.Description);
#if defined(LONGMARCH_CUDA_RUNTIME)
  if (device->GetNodeCount() == 1)
    info.cuda_device = FindCUDADeviceByLUID(&desc.AdapterLuid);
#endif
  info.dedicated_memory = desc.DedicatedVideoMemory;
  info.unified_memory = desc.SharedSystemMemory;
  D3D12_FEATURE_DATA_ARCHITECTURE architecture{};
  const bool unified =
      SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &architecture, sizeof(architecture))) &&
      architecture.UMA;
  info.type = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? PHYSICAL_DEVICE_TYPE_SOFTWARE
              : unified                                 ? PHYSICAL_DEVICE_TYPE_INTEGRATED
                                                        : PHYSICAL_DEVICE_TYPE_DEDICATED;
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
  if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options)))) {
    info.ray_tracing_pipeline_feature = options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0;
    info.ray_query_feature = options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS1 wave_options{};
  D3D12_FEATURE_DATA_SHADER_MODEL shader_model{D3D_SHADER_MODEL_6_0};
  info.compute_subgroup_vote_feature =
      SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &wave_options, sizeof(wave_options))) &&
      wave_options.WaveOps &&
      SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shader_model, sizeof(shader_model))) &&
      shader_model.HighestShaderModel >= D3D_SHADER_MODEL_6_0;
  // Geometry shaders are part of the feature-level 11_0 baseline used below.
  info.geometry_shader_feature = true;
  auto &mip = info.mip_feature;
  mip.max_image_dimension_2d = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
  mip.max_anisotropy = D3D12_MAX_MAXANISOTROPY;
  mip.min_lod_bias = D3D12_MIP_LOD_BIAS_MIN;
  mip.max_lod_bias = D3D12_MIP_LOD_BIAS_MAX;
  for (int index = IMAGE_FORMAT_UNKNOWN + 1; index < IMAGE_FORMAT_COUNT; ++index) {
    const auto format = static_cast<ImageFormat>(index);
    const auto native = NativeImageFormat(format);
    if (native == DXGI_FORMAT_UNKNOWN)
      continue;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{native};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D))
      continue;
    auto &entry = info.format_features[index];
    entry.max_mip_levels = (support.Support1 & D3D12_FORMAT_SUPPORT1_MIP) ? D3D12_REQ_MIP_LEVELS : 1;
    entry.sampled = (support.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_LOAD)) != 0;
    entry.linear_filter = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0 &&
                          !IsSignedIntegerFormat(format) && !IsUnsignedIntegerFormat(format);
    entry.storage = (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
                    (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
    entry.mip_compute_generation =
        entry.max_mip_levels > 1 && entry.linear_filter && entry.storage && IsColorFormat(format);
  }
  return true;
}

}  // namespace

D3D12CoreImpl::~D3D12CoreImpl() {
  adapters_.clear();
  factory_.Reset();
  if (debug_controller_) {
    // Caller-owned Devices have already been released under the parent/child contract.
    debug_controller_->DisableDebugLayer();
  }
}

ICore *D3D12CoreImpl::CreateD3D12Core(const CoreDesc &desc) {
  auto core = std::unique_ptr<D3D12CoreImpl>(new D3D12CoreImpl());
  if (desc.enable_debug) {
    if (!Check(D3D12GetDebugInterface(IID_PPV_ARGS(&core->debug_controller_)), "Get D3D12 debug interface"))
      return nullptr;
    core->debug_controller_->EnableDebugLayer();
  }
  HRESULT result = CreateDXGIFactory2(desc.enable_debug ? DXGI_CREATE_FACTORY_DEBUG : 0, IID_PPV_ARGS(&core->factory_));
  if (FAILED(result)) {
    ReportError(result, "CreateDXGIFactory2 failed.");
    return {};
  }
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> adapter;
    result = core->factory_->EnumAdapters1(i, &adapter);
    if (result == DXGI_ERROR_NOT_FOUND)
      break;
    if (FAILED(result)) {
      ReportError(result, "DXGI adapter enumeration failed.");
      return {};
    }
    ComPtr<::ID3D12Device> probe;
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&probe))) ||
        !SupportsEnhancedBarriers(probe.Get()))
      continue;
    PhysicalDevice info{};
    if (!DescribeDevice(adapter.Get(), probe.Get(), info))
      return {};
    core->adapters_.push_back({std::move(adapter), std::move(info)});
  }
  return core.release();
}

std::vector<PhysicalDevice> D3D12CoreImpl::GetPhysicalDevices() const {
  std::vector<PhysicalDevice> devices;
  for (const auto &adapter : adapters_)
    devices.push_back(adapter.info);
  return devices;
}

rhi::IDevice *D3D12CoreImpl::CreateDevice(int32_t device_idx) {
  if (device_idx < 0 || static_cast<size_t>(device_idx) >= adapters_.size()) {
    ReportError(-1, "Physical device ID is out of range.");
    return {};
  }
  const auto &adapter = adapters_[device_idx];
  ComPtr<::ID3D12Device> device;
  const HRESULT result = D3D12CreateDevice(adapter.native.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
  if (FAILED(result)) {
    ReportError(result, "D3D12CreateDevice failed.");
    return {};
  }
  if (!SupportsEnhancedBarriers(device.Get())) {
    ReportError(-1, "The D3D12 device does not support enhanced barriers.");
    return {};
  }
  // D3D12 exposes supported capabilities automatically; there is no Vulkan-style feature mask.
  PhysicalDevice info{};
  if (!DescribeDevice(adapter.native.Get(), device.Get(), info))
    return {};
  return ID3D12Device::Create(std::move(info), this, std::move(device));
}

ICore *CreateD3D12Core(const CoreDesc &desc) {
  return D3D12CoreImpl::CreateD3D12Core(desc);
}
}  // namespace grassland::rhi::backend::d3d12
