#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>

#include "../../demo/rhi_hello/modules/dimensions/scene.h"
#include "../../demo/rhi_hello/modules/mip/scene.h"
#include "grassland/rhi/rhi.h"
#if defined(LONGMARCH_D3D12_ENABLED)
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/rhi/backend/d3d12/d3d12_timeline.h"
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#include "grassland/rhi/backend/vulkan/vulkan_image.h"
#include "grassland/rhi/backend/vulkan/vulkan_image_views.h"
#endif
#if defined(LONGMARCH_METAL_ENABLED)
#include "grassland/rhi/backend/metal/metal_device.h"
#endif

namespace grassland::rhi {
namespace {
std::vector<BackendAPI> MipBackends() {
  std::vector<BackendAPI> result;
#if defined(LONGMARCH_D3D12_ENABLED)
  result.push_back(BACKEND_API_D3D12);
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  result.push_back(BACKEND_API_VULKAN);
#endif
#if defined(LONGMARCH_METAL_ENABLED)
  result.push_back(BACKEND_API_METAL);
#endif
  return result;
}

IShader *FullscreenVertexShader(IDevice *device) {
  return device->CreateShaderFromSource(R"(
    float4 Main(uint id : SV_VertexID) : SV_Position {
      return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, .5, 1);
    }
  )",
                                        "Main", SHADER_STAGE_VERTEX);
}

bool SupportsCubeArrays(IDevice *device) {
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device)) {
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(native->NativePhysicalDevice(), &features);
    return features.imageCubeArray;
  }
#endif
#if defined(LONGMARCH_METAL_ENABLED)
  if (auto native = QueryInterfacePtr<backend::metal::IMetalDevice>(device)) {
    auto gpu = native->NativeDevice();
    return gpu->supportsFamily(MTL::GPUFamilyApple4) || gpu->supportsFamily(MTL::GPUFamilyMac1);
  }
#endif
  return true;
}
}  // namespace

class RhiMip : public testing::TestWithParam<BackendAPI> {
 protected:
  // Keep validation enabled for every image test, including newly added cases.
  ICore *CreateCore(BackendAPI api, const CoreDesc & = {}) {
    auto core = grassland::rhi::CreateCore(api, {true});
    validation_core_ = core;
    if (core)
      core->AddRef();
    return core;
  }

  void Track(IDevice *device) {
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (GetParam() == BACKEND_API_VULKAN && !messenger_) {
      instance_ = rhi::QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device)->Instance();
      auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
      ASSERT_TRUE(create);
      VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
      info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      info.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                const VkDebugUtilsMessengerCallbackDataEXT *data, void *) -> VkBool32 {
        ADD_FAILURE() << data->pMessage;
        return VK_FALSE;
      };
      ASSERT_EQ(create(instance_, &info, nullptr, &messenger_), VK_SUCCESS);
    }
#endif
#if defined(LONGMARCH_D3D12_ENABLED)
    if (GetParam() == BACKEND_API_D3D12)
      ASSERT_TRUE(
          SUCCEEDED(rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device).Get()->NativeDevice()->QueryInterface(
              IID_PPV_ARGS(&messages_))));
#endif
  }

  void TearDown() override {
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (messenger_) {
      auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      destroy(instance_, messenger_, nullptr);
    }
#endif
#if defined(LONGMARCH_D3D12_ENABLED)
    if (messages_)
      for (UINT64 i = 0; i < messages_->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
        SIZE_T size = 0;
        messages_->GetMessage(i, nullptr, &size);
        std::vector<uint8_t> storage(size);
        auto message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
        messages_->GetMessage(i, message, &size);
        if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
          ADD_FAILURE() << message->pDescription;
      }
    messages_.Reset();
#endif
  }
#if defined(LONGMARCH_D3D12_ENABLED)
  backend::d3d12::ComPtr<ID3D12InfoQueue> messages_;
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  VkInstance instance_{};
  VkDebugUtilsMessengerEXT messenger_{};
#endif
  ObjPtr<ICore> validation_core_;
};

TEST(RhiMipDescription, SamplerConstructionSetsIndependentFilters) {
  SamplerDesc defaults;
  EXPECT_EQ(defaults.min_filter, SAMPLER_FILTER_LINEAR);
  EXPECT_EQ(defaults.mag_filter, SAMPLER_FILTER_LINEAR);
  EXPECT_EQ(defaults.mip_filter, SAMPLER_FILTER_LINEAR);
  SamplerDesc uniform{SAMPLER_FILTER_NEAREST, SAMPLER_ADDRESS_CLAMP_TO_EDGE, SAMPLER_ADDRESS_MIRRORED_REPEAT};
  EXPECT_EQ(uniform.min_filter, SAMPLER_FILTER_NEAREST);
  EXPECT_EQ(uniform.mag_filter, SAMPLER_FILTER_NEAREST);
  EXPECT_EQ(uniform.mip_filter, SAMPLER_FILTER_NEAREST);
  EXPECT_EQ(uniform.address_w, SAMPLER_ADDRESS_MIRRORED_REPEAT);
  SamplerDesc detailed{SAMPLER_FILTER_NEAREST, SAMPLER_FILTER_LINEAR, SAMPLER_FILTER_NEAREST};
  EXPECT_EQ(detailed.min_filter, SAMPLER_FILTER_NEAREST);
  EXPECT_EQ(detailed.mag_filter, SAMPLER_FILTER_LINEAR);
  EXPECT_EQ(detailed.mip_filter, SAMPLER_FILTER_NEAREST);
}

TEST_P(RhiMip, EnumeratedCapabilitiesAgreeWithNativeDevice) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  const auto devices = core->GetPhysicalDevices();
  ASSERT_FALSE(devices.empty());
  for (size_t i = 0; i < devices.size(); ++i) {
    ObjPtr<IDevice> device = core->CreateDevice(static_cast<int32_t>(i));
    ASSERT_TRUE(device);
    Track(device.Get());
    const auto &mip = devices[i].mip_feature;
    EXPECT_GT(mip.max_image_dimension_2d, 0u);
    EXPECT_GE(mip.max_anisotropy, 1u);
    EXPECT_GT(devices[i].format_features[IMAGE_FORMAT_R8G8B8A8_UNORM].max_mip_levels, 1u);
    EXPECT_TRUE(devices[i].format_features[IMAGE_FORMAT_R8G8B8A8_UNORM].linear_filter);
    EXPECT_FALSE(devices[i].format_features[IMAGE_FORMAT_R32_UINT].linear_filter);
    EXPECT_FALSE(devices[i].format_features[IMAGE_FORMAT_UNKNOWN].sampled);
#if defined(LONGMARCH_D3D12_ENABLED)
    if (GetParam() == BACKEND_API_D3D12) {
      auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
      ASSERT_TRUE(native);
      D3D12_FEATURE_DATA_D3D12_OPTIONS12 options{};
      ASSERT_TRUE(SUCCEEDED(
          native->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options, sizeof(options))));
      EXPECT_TRUE(options.EnhancedBarriersSupported);
      EXPECT_EQ(mip.max_anisotropy, D3D12_MAX_MAXANISOTROPY);
      for (int index = IMAGE_FORMAT_UNKNOWN + 1; index < IMAGE_FORMAT_COUNT; ++index) {
        auto format = backend::d3d12::NativeImageFormat(static_cast<ImageFormat>(index));
        if (format == DXGI_FORMAT_UNKNOWN) {
          EXPECT_EQ(devices[i].format_features[index].max_mip_levels, 0u);
          continue;
        }
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
        if (FAILED(
                native->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))))
          continue;
        if (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) {
          EXPECT_EQ(devices[i].format_features[index].max_mip_levels > 1,
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MIP) != 0);
          EXPECT_EQ(devices[i].format_features[index].storage,
                    bool((support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
                         (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)));
        }
      }
    }
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (GetParam() == BACKEND_API_VULKAN) {
      auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get());
      ASSERT_TRUE(native);
      VkPhysicalDeviceFeatures features{};
      VkPhysicalDeviceProperties properties{};
      vkGetPhysicalDeviceFeatures(native->NativePhysicalDevice(), &features);
      vkGetPhysicalDeviceProperties(native->NativePhysicalDevice(), &properties);
      EXPECT_EQ(mip.max_anisotropy, features.samplerAnisotropy ? uint32_t(properties.limits.maxSamplerAnisotropy) : 1u);
      EXPECT_FLOAT_EQ(mip.max_lod_bias, properties.limits.maxSamplerLodBias);
      EXPECT_EQ(mip.max_image_dimension_2d, properties.limits.maxImageDimension2D);
      for (int index = IMAGE_FORMAT_UNKNOWN + 1; index < IMAGE_FORMAT_COUNT; ++index) {
        auto format = backend::vulkan::NativeImageFormat(static_cast<ImageFormat>(index));
        if (format == VK_FORMAT_UNDEFINED || !devices[i].format_features[index].max_mip_levels)
          continue;
        VkFormatProperties format_properties{};
        vkGetPhysicalDeviceFormatProperties(native->NativePhysicalDevice(), format, &format_properties);
        EXPECT_EQ(devices[i].format_features[index].storage,
                  (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0);
        EXPECT_EQ(devices[i].format_features[index].linear_filter,
                  bool((format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                       (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)));
      }
    }
#endif
  }
}

TEST_P(RhiMip, SamplerLimitsAndInvalidDescriptionsAreRejected) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  const auto devices = core->GetPhysicalDevices();
  ASSERT_FALSE(devices.empty());
  ObjPtr<IDevice> device = core->CreateDevice(0);
  ASSERT_TRUE(device);
  Track(device.Get());
  const auto &features = devices[0].mip_feature;
  SamplerDesc desc{SAMPLER_FILTER_LINEAR, SAMPLER_FILTER_LINEAR, SAMPLER_FILTER_LINEAR};
  desc.max_anisotropy = features.max_anisotropy;
  desc.min_lod = 1;
  desc.max_lod = 5;
  desc.mip_lod_bias = features.max_lod_bias;
  ObjPtr<ISampler> sampler = device->CreateSampler(desc);
  ASSERT_TRUE(sampler);
  EXPECT_FLOAT_EQ(sampler->GetDesc().min_lod, 1);
  EXPECT_FLOAT_EQ(sampler->GetDesc().max_lod, 5);
  ++desc.max_anisotropy;
  EXPECT_FALSE(device->CreateSampler(desc));
#if !defined(NDEBUG)
  desc.max_anisotropy = 0;
  EXPECT_FALSE(device->CreateSampler(desc));
#endif
  desc.max_anisotropy = 1;
  desc.mip_lod_bias = features.max_lod_bias + 1;
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.mip_lod_bias = features.min_lod_bias - 1;
  EXPECT_FALSE(device->CreateSampler(desc));
#if !defined(NDEBUG)
  desc.mip_lod_bias = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.mip_lod_bias = 0;
  desc.max_lod = 0;
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.min_lod = 0;
  desc.max_lod = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.max_lod = 0;
  desc.address_w = static_cast<SamplerAddressMode>(99);
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.address_w = SAMPLER_ADDRESS_CLAMP_TO_EDGE;
  desc.border_color = static_cast<SamplerBorderColor>(-1);
  EXPECT_FALSE(device->CreateSampler(desc));
  desc.border_color = SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK;
#endif
  desc.mip_lod_bias = 0;
  desc.min_lod = desc.max_lod = 0;
  desc.address_w = SAMPLER_ADDRESS_CLAMP_TO_EDGE;
  desc.border_color = SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK;
  desc.mag_filter = SAMPLER_FILTER_NEAREST;
  desc.mip_filter = SAMPLER_FILTER_LINEAR;
  sampler = device->CreateSampler(desc);
  ASSERT_TRUE(sampler);
#if !defined(NDEBUG)
  if (features.max_anisotropy > 1) {
    desc.max_anisotropy = 2;
    EXPECT_FALSE(device->CreateSampler(desc));
  }
#endif
}

TEST_P(RhiMip, BorderColorsAreSampledAndFilteredOutsideTexture) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
#if defined(LONGMARCH_METAL_ENABLED)
  if (GetParam() == BACKEND_API_METAL) {
    auto native = QueryInterfacePtr<backend::metal::IMetalDevice>(device.Get())->NativeDevice();
    if (!native->supportsFamily(MTL::GPUFamilyApple7) && !native->supportsFamily(MTL::GPUFamilyMac2)) {
      EXPECT_FALSE(device->CreateSampler({SAMPLER_FILTER_LINEAR, SAMPLER_ADDRESS_CLAMP_TO_BORDER}));
      return;
    }
  }
#endif
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ObjPtr<IBuffer> output = device->CreateBuffer({6 * 4 * sizeof(float)});
  ASSERT_TRUE(image && output);
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,float4,image);
    RHI_SAMPLER(0,1,sampling);
    RHI_RW_STRUCTURED_BUFFER(0,2,float4,output);
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      float2 uv[6] = {float2(.5,.5), float2(-1,.5), float2(2,.5),
                      float2(.5,-1), float2(.5,2), float2(0,.5)};
      output[id.x] = image.SampleLevel(sampling, uv[id.x], 0);
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 16}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(program && group);
  ASSERT_TRUE(group->BindResource(0, image.Get()));
  ASSERT_TRUE(group->BindResource(2, output.Get()));
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(queue);
  const uint8_t pixel[]{64, 128, 192, 255};
  const float colors[][4] = {{0, 0, 0, 0}, {0, 0, 0, 1}, {1, 1, 1, 1}};
  for (auto mode : {SAMPLER_ADDRESS_CLAMP_TO_BORDER, SAMPLER_ADDRESS_CLAMP_TO_EDGE}) {
    for (auto filter : {SAMPLER_FILTER_NEAREST, SAMPLER_FILTER_LINEAR}) {
      for (auto color : {SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK, SAMPLER_BORDER_COLOR_OPAQUE_BLACK,
                         SAMPLER_BORDER_COLOR_OPAQUE_WHITE}) {
        SCOPED_TRACE(testing::Message() << "mode " << mode << ", filter " << filter << ", color " << color);
        SamplerDesc desc{filter, mode, mode};
        desc.border_color = color;
        ObjPtr<ISampler> sampler = device->CreateSampler(desc);
        ASSERT_TRUE(sampler);
        ASSERT_TRUE(group->BindResource(1, sampler.Get()));
        ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
        ASSERT_TRUE(commands);
        ASSERT_TRUE(commands->CmdUploadImage(image.Get(), pixel, sizeof(pixel)));
        ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
        ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
        ASSERT_TRUE(commands->CmdDispatch(6));
        ObjPtr<IDownloadToken> download = commands->CmdDownloadBuffer(output.Get(), 0, 6 * 4 * sizeof(float));
        ASSERT_TRUE(download);
        ObjPtr<ISubmissionToken> done = commands->Submit();
        ASSERT_TRUE(done && done->WaitHost());
        float actual[6][4]{};
        ASSERT_TRUE(download->CopyTo(actual, sizeof(actual)));
        for (int sample = 0; sample < 6; ++sample) {
          for (int channel = 0; channel < 4; ++channel) {
            float expected = pixel[channel] / 255.0f;
            if (mode == SAMPLER_ADDRESS_CLAMP_TO_BORDER) {
              if (sample >= 1 && sample <= 4)
                expected = colors[color][channel];
              else if (sample == 5 && filter == SAMPLER_FILTER_LINEAR)
                expected = (expected + colors[color][channel]) * 0.5f;
            }
            EXPECT_NEAR(actual[sample][channel], expected, 0.002f) << "sample " << sample << ", channel " << channel;
          }
        }
      }
    }
  }
}

TEST_P(RhiMip, CreationResolvesChainsAndRejectsInvalidLevels) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IImage> single = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 19, 7});
  ASSERT_TRUE(single);
  EXPECT_EQ(single->GetDesc().depth_or_layers, 1u);
  EXPECT_EQ(single->GetDesc().mip_levels, 1u);
  ObjPtr<IImage> chain = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 19, 7, 1, 0});
  ASSERT_TRUE(chain);
  EXPECT_EQ(chain->GetDesc().mip_levels, 5u);
  ObjPtr<IImage> partial = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 19, 7, 1, 3});
  ASSERT_TRUE(partial);
  EXPECT_EQ(partial->GetDesc().mip_levels, 3u);
#if !defined(NDEBUG)
  EXPECT_FALSE(device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 19, 7, 1, 6}));
  EXPECT_FALSE(device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 0, 7, 1, 0}));
  EXPECT_FALSE(device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, UINT32_MAX}));
  EXPECT_FALSE(device->CreateImage({IMAGE_TYPE_2D, static_cast<ImageFormat>(-1), 1, 1}));
#endif
}

TEST_P(RhiMip, PaddedMipUploadsSnapshotEveryLevelAndSingleUpdatesAreIsolated) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ASSERT_TRUE(queue && assist);
  for (const auto dimensions : {std::array<uint32_t, 2>{19, 7}, {1, 9}, {8, 1}, {1, 1}}) {
    ObjPtr<IImage> image =
        device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, dimensions[0], dimensions[1], 1, 0});
    ASSERT_TRUE(image);
    const auto levels = image->GetDesc().mip_levels;
    std::vector<std::vector<uint8_t>> padded(levels), expected(levels);
    for (uint32_t mip = 0; mip < levels; ++mip) {
      ImageDesc level;
      ASSERT_TRUE(ImageMipDesc(image->GetDesc(), mip, level));
      const size_t row = level.width * 4;
      padded[mip].resize((row + 12) * level.height, 0xee);
      expected[mip].resize(row * level.height);
      for (uint32_t y = 0; y < level.height; ++y)
        for (size_t x = 0; x < row; ++x) {
          const auto value = uint8_t(17 * mip + 13 * y + x);
          padded[mip][y * (row + 12) + x] = value;
          expected[mip][y * row + x] = value;
        }
    }
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    // Batch policy belongs to the caller; the RHI only records single-level uploads.
    const auto upload_levels = [&] {
      for (uint32_t mip = 0; mip < levels; ++mip) {
        ImageDesc level;
        if (!ImageMipDesc(image->GetDesc(), mip, level) ||
            !commands->CmdUploadImage(image.Get(), padded[mip].data(), level.width * 4 + 12, mip))
          return false;
      }
      return true;
    };
    ASSERT_TRUE(upload_levels());
    for (auto &bytes : padded)
      std::fill(bytes.begin(), bytes.end(), 0);
    std::vector<ObjPtr<IDownloadToken>> downloads;
    for (uint32_t mip = 0; mip < levels; ++mip) {
      downloads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip}));
      ASSERT_TRUE(downloads.back());
    }
    ObjPtr<ISubmissionToken> initial = commands->Submit();
    ASSERT_TRUE(initial);
    ASSERT_TRUE(initial->WaitHost());
    for (uint32_t mip = 0; mip < levels; ++mip) {
      std::vector<uint8_t> actual(expected[mip].size());
      EXPECT_EQ(downloads[mip]->GetSize(), actual.size());
      ASSERT_TRUE(downloads[mip]->CopyTo(actual.data(), actual.size()));
      EXPECT_EQ(actual, expected[mip]) << "mip " << mip;
    }
    const uint32_t changed = levels / 2;
    ImageDesc level;
    ASSERT_TRUE(ImageMipDesc(image->GetDesc(), changed, level));
    std::fill(expected[changed].begin(), expected[changed].end(), 0x7b);
    commands = assist->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), expected[changed].data(), level.width * 4, changed));
    ObjPtr<ISubmissionToken> updated = commands->Submit({{initial->GetEvent()}});
    ASSERT_TRUE(updated);
    // The next context is recorded without a host wait. Submission dependencies
    // and restored per-mip defaults must make the cross-queue readback correct.
    commands = queue->CreateCommandContext();
    downloads.clear();
    for (uint32_t mip = 0; mip < levels; ++mip) {
      downloads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip}));
      ASSERT_TRUE(downloads.back());
    }
    ObjPtr<IDownloadToken> subrect = commands->CmdDownloadImage(image.Get(), {0, 0, 1, 1, changed});
    ASSERT_TRUE(subrect);
    ObjPtr<ISubmissionToken> done = commands->Submit({{updated->GetEvent()}});
    ASSERT_TRUE(done && done->WaitHost());
    ASSERT_TRUE(updated->WaitHost());
    for (uint32_t mip = 0; mip < levels; ++mip) {
      std::vector<uint8_t> actual(expected[mip].size());
      ASSERT_TRUE(downloads[mip]->CopyTo(actual.data(), actual.size()));
      EXPECT_EQ(actual, expected[mip]) << "mip " << mip;
    }
    std::array<uint8_t, 4> pixel{};
    ASSERT_EQ(subrect->GetSize(), pixel.size());
    ASSERT_TRUE(subrect->CopyTo(pixel.data(), pixel.size()));
    EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0x7b, 0x7b, 0x7b, 0x7b}));
  }
}

TEST_P(RhiMip, InvalidMipTransfersInvalidateRecording) {
#if defined(NDEBUG)
  GTEST_SKIP() << "Invalid transfer diagnostics require a Debug build.";
#endif
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 0});
  ASSERT_TRUE(image);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  std::vector<uint8_t> before(64, 12);
  EXPECT_FALSE(commands->CmdUploadImage(image.Get(), before.data(), 16, 3));
  EXPECT_FALSE(commands->Submit());
  commands = queue->CreateCommandContext();
  EXPECT_FALSE(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, 3}));
  EXPECT_FALSE(commands->Submit());
  commands = queue->CreateCommandContext();
  EXPECT_FALSE(commands->CmdUploadImage(image.Get(), before.data(), 7, 1));
  EXPECT_FALSE(commands->Submit());
}

TEST_P(RhiMip, MipViewsCaptureRangesAndSynchronizeDisjointReadWrites) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 0});
  ASSERT_TRUE(image);
  const std::string source = R"(
    RHI_TEXTURE2D(0,0,float4,sourceImage);
    RHI_RW_TEXTURE2D(0,1,float4,targetImage);
    [numthreads(8,8,1)] void Main(uint3 id:SV_DispatchThreadID) {
      uint width,height; targetImage.GetDimensions(width,height);
      if (id.x < width && id.y < height)
        targetImage[id.xy] = sourceImage.Load(int3(id.xy*2,0)) + 32.0/255.0;
    }
  )";
  ObjPtr<IShader> shader = device->CreateShaderFromSource(source, "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}, {1, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(program && group);
#if !defined(NDEBUG)
  EXPECT_FALSE(group->BindResource(0, ImageView{image.Get(), 4, 1}));
  EXPECT_FALSE(group->BindResource(0, ImageView{image.Get(), 2, 3}));
  EXPECT_FALSE(group->BindResource(1, ImageView{image.Get(), 0, 2}));
  EXPECT_FALSE(group->BindResource(0, ImageView{nullptr}));
#endif
  for (auto role : {QUEUE_TYPE_MAIN, QUEUE_TYPE_COMPUTE}) {
    ObjPtr<IQueue> queue = device->GetQueue(role);
    ASSERT_TRUE(queue);
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    std::vector<uint8_t> pixels(8 * 8 * 4, 32);
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), pixels.data(), 32));
    ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
    for (uint32_t mip = 1; mip < 4; ++mip) {
      ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), mip - 1, 1}));
      ASSERT_TRUE(group->BindResource(1, ImageView{image.Get(), mip, 0}));
      ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
      // Changing both ranges after capture must not change the pending dispatch.
      ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), mip, 1}));
      ASSERT_TRUE(group->BindResource(1, ImageView{image.Get(), mip - 1, 1}));
      ASSERT_TRUE(commands->CmdDispatch(1, 1, 1));
    }
    std::vector<ObjPtr<IDownloadToken>> downloads;
    for (uint32_t mip = 0; mip < 4; ++mip)
      downloads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip}));
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    for (uint32_t mip = 0; mip < 4; ++mip) {
      ASSERT_TRUE(downloads[mip]);
      std::vector<uint8_t> actual(downloads[mip]->GetSize());
      ASSERT_TRUE(downloads[mip]->CopyTo(actual.data(), actual.size()));
      for (auto value : actual)
        EXPECT_NEAR(int(value), 32 * (mip + 1), 1) << "mip " << mip;
    }
  }
}

TEST_P(RhiMip, GpuGenerationMatchesLinearReferenceAndSupportsPartialChains) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(queue);
  for (auto dimensions : {std::array<uint32_t, 2>{8, 8}, {19, 7}, {1, 9}, {8, 1}, {1, 1}}) {
    ObjPtr<IImage> image =
        device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_SFLOAT, dimensions[0], dimensions[1], 1, 0});
    ASSERT_TRUE(image);
    std::vector<std::vector<float>> expected(image->GetDesc().mip_levels);
    expected[0].resize(dimensions[0] * dimensions[1] * 4);
    for (size_t i = 0; i < expected[0].size(); ++i)
      expected[0][i] = float((i * 37) % 113) / 31.0f;
    for (uint32_t mip = 1; mip < expected.size(); ++mip) {
      ImageDesc src, dst;
      ASSERT_TRUE(ImageMipDesc(image->GetDesc(), mip - 1, src));
      ASSERT_TRUE(ImageMipDesc(image->GetDesc(), mip, dst));
      expected[mip].resize(dst.width * dst.height * 4);
      for (uint32_t y = 0; y < dst.height; ++y)
        for (uint32_t x = 0; x < dst.width; ++x) {
          const float sx = (x + 0.5f) * src.width / dst.width - 0.5f;
          const float sy = (y + 0.5f) * src.height / dst.height - 0.5f;
          const int ix = int(std::floor(sx)), iy = int(std::floor(sy));
          const float fx = sx - ix, fy = sy - iy;
          for (uint32_t c = 0; c < 4; ++c) {
            float value = 0;
            for (int j = 0; j < 2; ++j)
              for (int i = 0; i < 2; ++i) {
                const auto px = std::clamp(ix + i, 0, int(src.width) - 1);
                const auto py = std::clamp(iy + j, 0, int(src.height) - 1);
                value += expected[mip - 1][(py * src.width + px) * 4 + c] * (i ? fx : 1 - fx) * (j ? fy : 1 - fy);
              }
            expected[mip][(y * dst.width + x) * 4 + c] = value;
          }
        }
    }
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), expected[0].data(), dimensions[0] * 16));
    ASSERT_TRUE(commands->CmdGenerateMipmaps(image.Get()));
    std::vector<ObjPtr<IDownloadToken>> downloads;
    for (uint32_t mip = 0; mip < expected.size(); ++mip)
      downloads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip}));
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    for (uint32_t mip = 0; mip < expected.size(); ++mip) {
      ASSERT_TRUE(downloads[mip]);
      std::vector<float> actual(expected[mip].size());
      ASSERT_TRUE(downloads[mip]->CopyTo(actual.data(), actual.size() * sizeof(float)));
      for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[mip][i], 0.025f) << "mip " << mip;
    }
    if (expected.size() < 3)
      continue;
    commands = queue->CreateCommandContext();
    ImageDesc level;
    ASSERT_TRUE(ImageMipDesc(image->GetDesc(), 1, level));
    std::vector<float> replacement(level.width * level.height * 4, 2.25f);
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), replacement.data(), level.width * 16, 1));
    ASSERT_TRUE(commands->CmdGenerateMipmaps(image.Get(), 1, 2));
    downloads.clear();
    for (uint32_t mip = 0; mip < expected.size(); ++mip)
      downloads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip}));
    done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    for (uint32_t mip = 0; mip < expected.size(); ++mip) {
      std::vector<float> actual(expected[mip].size());
      ASSERT_TRUE(downloads[mip]->CopyTo(actual.data(), actual.size() * sizeof(float)));
      for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], mip == 1 || mip == 2 ? 2.25f : expected[mip][i], 0.025f);
    }
#if !defined(NDEBUG)
    commands = queue->CreateCommandContext();
    EXPECT_FALSE(commands->CmdGenerateMipmaps(image.Get(), image->GetDesc().mip_levels));
    EXPECT_FALSE(commands->Submit());
#endif
  }
  ObjPtr<IImage> integer = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 4, 4, 1, 0});
  ASSERT_TRUE(integer);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  EXPECT_FALSE(commands->CmdGenerateMipmaps(integer.Get()));
  EXPECT_FALSE(commands->Submit());
}

TEST_P(RhiMip, DemoDrawsNineAnimatedCubesWithDistinctFiltering) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  rhi_mip_demo::Scene scene;
  ASSERT_TRUE(scene.Initialize(device.Get(), IMAGE_FORMAT_R8G8B8A8_UNORM));
  constexpr uint32_t width = 1296, height = 936, cell_width = 432, cell_height = 288;
  ObjPtr<IImage> target = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, width, height});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(target && queue);
  std::vector<uint8_t> previous;
  for (int frame = 0; frame < 2; ++frame) {
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(scene.Draw(commands.Get(), target.Get(), float(frame)));
    ObjPtr<IDownloadToken> download = commands->CmdDownloadImage(target.Get());
    ASSERT_TRUE(download);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    std::vector<uint8_t> pixels(width * height * 4);
    ASSERT_TRUE(download->CopyTo(pixels.data(), pixels.size()));
    uint32_t occupied[3][3]{};
    uint64_t differences[2]{};
    for (uint32_t row = 0; row < 3; ++row)
      for (uint32_t y = 0; y < cell_height; ++y)
        for (uint32_t x = 0; x < cell_width; ++x) {
          for (uint32_t col = 0; col < 3; ++col) {
            const auto offset = ((72 + row * cell_height + y) * width + col * cell_width + x) * 4;
            if (pixels[offset] > 25 || pixels[offset + 1] > 25 || pixels[offset + 2] > 30)
              ++occupied[row][col];
            if (col < 2)
              for (uint32_t c = 0; c < 3; ++c)
                differences[col] += std::abs(int(pixels[offset + c]) - int(pixels[offset + cell_width * 4 + c]));
          }
        }
    for (uint32_t col = 0; col < 3; ++col) {
      EXPECT_GT(occupied[0][col], 500u);
      EXPECT_GT(occupied[1][col], occupied[0][col] * 2);
      EXPECT_GT(occupied[2][col], occupied[1][col] * 2);
    }
    EXPECT_GT(differences[0], 100000u);  // No mip versus trilinear.
    EXPECT_GT(differences[1], 10000u);   // Trilinear versus anisotropic on oblique faces.
    if (!previous.empty())
      EXPECT_NE(previous, pixels);
    previous = pixels;
    // Optional test artifact: raw rendered scene, never presented as a window screenshot.
    if (frame == 0)
      if (const char *directory = std::getenv("LONGMARCH_RHI_CAPTURE_DIR")) {
        const auto filename = std::string(directory) + "/mip-" + BackendAPIName(GetParam()) + ".ppm";
        std::ofstream output(filename, std::ios::binary);
        ASSERT_TRUE(output);
        output << "P6\n" << width << " " << height << "\n255\n";
        for (size_t i = 0; i < pixels.size(); i += 4)
          output.write(reinterpret_cast<const char *>(pixels.data() + i), 3);
        ASSERT_TRUE(output);
      }
  }
}

TEST(RhiMipDescription, DimensionsHaveDistinctSliceRules) {
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  ImageDesc desc, level;
  EXPECT_FALSE(NormalizeImageDesc({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4, 4, 2}, desc));
  EXPECT_FALSE(NormalizeImageDesc({IMAGE_TYPE_2D, format, 4, 4, 0}, desc));
  EXPECT_FALSE(NormalizeImageDesc({IMAGE_TYPE_3D, IMAGE_FORMAT_D32_SFLOAT, 4, 4, 3}, desc));
  ASSERT_TRUE(NormalizeImageDesc({IMAGE_TYPE_3D, format, 2, 3, 9, 0}, desc));
  EXPECT_EQ(desc.mip_levels, 4u);
  ASSERT_TRUE(ImageMipDesc(desc, 2, level));
  EXPECT_EQ(level.depth_or_layers, 2u);
  ASSERT_TRUE(NormalizeImageDesc({IMAGE_TYPE_2D, format, 2, 3, 9, 0}, desc));
  EXPECT_EQ(desc.mip_levels, 2u);
  ASSERT_TRUE(ImageMipDesc(desc, 1, level));
  EXPECT_EQ(level.depth_or_layers, 9u);
}

TEST_P(RhiMip, DimensionsSliceTransfersAndViewValidation) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  for (const auto type : {IMAGE_TYPE_2D, IMAGE_TYPE_3D}) {
    SCOPED_TRACE(type);
    ObjPtr<IImage> image = device->CreateImage({type, IMAGE_FORMAT_R8G8B8A8_UNORM, 6, 6, 6, 0});
    ASSERT_TRUE(image);
    const auto binding = type == IMAGE_TYPE_3D ? BINDING_TEXTURE3D : BINDING_TEXTURE2DARRAY;
    ObjPtr<IBindingGroup> group = device->CreateBindingGroup({{{0, binding}, {1, BINDING_TEXTURE2D}}});
    ASSERT_TRUE(group);
    EXPECT_FALSE(group->BindResource(1, image.Get()));
    EXPECT_FALSE(group->BindResource(2, image.Get()));
    EXPECT_FALSE(group->BindResource(0, std::vector<IImage *>{image.Get()}, 1));
    ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), 1, 1}));
    EXPECT_FALSE(group->BindResource(0, ImageView{image.Get(), 2, 2}));
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    const uint32_t slices = type == IMAGE_TYPE_3D ? 3 : 6;
    uint32_t pixels[3][5]{};
    for (uint32_t i = 0; i < slices; ++i) {
      for (uint32_t y = 0; y < 3; ++y)
        for (uint32_t x = 0; x < 3; ++x)
          pixels[y][x] = 100 * i + 10 * y + x;
      ASSERT_TRUE(commands->CmdUploadImage(image.Get(), pixels, sizeof(pixels[0]), 1, i));
    }
    std::vector<ObjPtr<IDownloadToken>> reads;
    for (uint32_t i = 0; i < slices; ++i) {
      reads.emplace_back(commands->CmdDownloadImage(image.Get(), {1, 1, 2, 2, 1, i}));
      ASSERT_TRUE(reads.back());
    }
    ObjPtr<ISubmissionToken> submitted = commands->Submit();
    ASSERT_TRUE(submitted && submitted->WaitHost());
    for (uint32_t i = 0; i < slices; ++i) {
      uint32_t result[4]{};
      ASSERT_EQ(reads[i]->GetSize(), sizeof(result));
      ASSERT_TRUE(reads[i]->CopyTo(result, sizeof(result)));
      for (uint32_t j = 0; j < 4; ++j)
        EXPECT_EQ(result[j], 100 * i + 11 + (j / 2) * 10 + j % 2);
    }
    commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    EXPECT_FALSE(commands->CmdUploadImage(image.Get(), pixels, sizeof(pixels[0]), 1, slices));
    commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    EXPECT_FALSE(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, 1, slices}));
    if (type == IMAGE_TYPE_3D) {
      commands = queue->CreateCommandContext();
      ASSERT_TRUE(commands);
      EXPECT_FALSE(commands->CmdBeginRendering({{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE}}}));
    }
  }
}

TEST_P(RhiMip, DimensionsComputeSamplesEveryFaceAndLayerAtMipOne) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(queue);
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  ObjPtr<IImage> seed = device->CreateImage({IMAGE_TYPE_2D, format, 18, 1});
  ObjPtr<IImage> faces = device->CreateImage({IMAGE_TYPE_2D, format, 2, 2, 18, 2});
  ObjPtr<IImage> volume = device->CreateImage({IMAGE_TYPE_3D, format, 2, 2, 12, 2});
  ObjPtr<IImage> output = device->CreateImage({IMAGE_TYPE_2D, format, 12, 1});
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(seed && faces && volume && output && commands);

  // A single-layer image must support array bindings for both reads and writes.
  ObjPtr<IShader> fill_shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2DARRAY(0,0,float4,seed);
    RHI_RW_TEXTURE2DARRAY(0,1,float4,faces);
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      faces[uint3(0,0,id.x)] = seed.Load(int4(id.x,0,0,0));
    }
  )",
                                                               "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(fill_shader);
  BindingLayoutDesc fill_layout{{{0, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE},
                                 {1, BINDING_RW_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> fill_program = device->CreateComputeProgram({fill_shader.Get(), {{fill_layout}}});
  ObjPtr<IBindingGroup> fill_group = device->CreateBindingGroup(fill_layout);
  ASSERT_TRUE(fill_program && fill_group && fill_group->BindResource(0, seed.Get()));
  ASSERT_TRUE(fill_group->BindResource(1, ImageView{faces.Get(), 1}));
  uint32_t pixels[18]{};
  for (uint32_t i = 0; i < 18; ++i)
    pixels[i] = 10 + i * 10;
  ASSERT_TRUE(commands->CmdUploadImage(seed.Get(), pixels, sizeof(pixels)));
  for (uint32_t i = 0; i < 6; ++i) {
    const uint32_t pixel = 200 + i;
    ASSERT_TRUE(commands->CmdUploadImage(volume.Get(), &pixel, sizeof(pixel), 1, i));
  }
  ASSERT_TRUE(commands->CmdBindComputeProgram(fill_program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, fill_group.Get()));
  ASSERT_TRUE(commands->CmdDispatch(18));

  // The three views start at different layers and all include layer 10.
  const bool cube_arrays = SupportsCubeArrays(device.Get());
  std::string source = cube_arrays ? "#define TEST_CUBE_ARRAY 1\n" : "";
  source += R"(
    RHI_TEXTURECUBE(0,0,float4,env);
    RHI_TEXTURE2DARRAY(0,1,float4,plates);
    RHI_TEXTURE3D(0,2,float4,volume);
    RHI_SAMPLER(0,3,sampling);
    RHI_RW_TEXTURE2DARRAY(0,4,float4,output);
#ifdef TEST_CUBE_ARRAY
    RHI_TEXTURECUBEARRAY(0,5,float4,cubes);
#endif
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      float3 axis[6] = {float3(1,0,0), float3(-1,0,0), float3(0,1,0),
                        float3(0,-1,0), float3(0,0,1), float3(0,0,-1)};
      uint i = id.x % 6;
      float cubeValue = 1;
#ifdef TEST_CUBE_ARRAY
      cubeValue = cubes.SampleLevel(sampling, float4(axis[i], id.x/6), 0).r;
#endif
      output[id] = float4(env.SampleLevel(sampling, axis[i], 0).r,
                          plates.SampleLevel(sampling, float3(.5,.5,i), 0).r,
                          volume.SampleLevel(sampling, float3(.5,.5,(i+.5)/6.0), 0).r, cubeValue);
    }
  )";
  ObjPtr<IShader> shader = device->CreateShaderFromSource(source, "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURECUBE, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_TEXTURE3D, 1, SHADER_VISIBILITY_COMPUTE},
                            {3, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {4, BINDING_RW_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE}}};
  if (cube_arrays)
    layout.bindings.push_back({5, BINDING_TEXTURECUBEARRAY, 1, SHADER_VISIBILITY_COMPUTE});
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ASSERT_TRUE(program && group && sampler);
  ASSERT_TRUE(group->BindResource(0, ImageView{faces.Get(), 1, 1, 5, 6}));
  ASSERT_TRUE(group->BindResource(1, ImageView{faces.Get(), 1, 1, 6, 6}));
  ASSERT_TRUE(group->BindResource(2, ImageView{volume.Get(), 1, 1}));
  ASSERT_TRUE(group->BindResource(3, sampler.Get()));
  ASSERT_TRUE(group->BindResource(4, output.Get()));
  if (cube_arrays)
    ASSERT_TRUE(group->BindResource(5, ImageView{faces.Get(), 1, 1, 1, 12}));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDispatch(12));
  ObjPtr<IDownloadToken> read = commands->CmdDownloadImage(output.Get());
  ASSERT_TRUE(read);
  // A single slice write must invalidate all overlapping sampled views without rebinding.
  const uint32_t replacement = 217;
  ASSERT_TRUE(commands->CmdUploadImage(faces.Get(), &replacement, sizeof(replacement), 1, 10));
  ASSERT_TRUE(commands->CmdDispatch(12));
  ASSERT_TRUE(commands->CmdDispatch(12));
  ObjPtr<IDownloadToken> updated = commands->CmdDownloadImage(output.Get());
  ASSERT_TRUE(updated);
  ObjPtr<ISubmissionToken> submitted = commands->Submit();
  ASSERT_TRUE(submitted && submitted->WaitHost());
  for (auto result : {read.Get(), updated.Get()}) {
    if (result == updated.Get())
      pixels[10] = replacement;
    uint8_t samples[12][4]{};
    ASSERT_TRUE(result->CopyTo(samples, sizeof(samples)));
    for (uint32_t i = 0; i < 12; ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(samples[i][0], pixels[5 + i % 6]);
      EXPECT_EQ(samples[i][1], pixels[6 + i % 6]);
      EXPECT_EQ(samples[i][2], 200 + i % 6);
      EXPECT_EQ(samples[i][3], cube_arrays ? pixels[1 + i] : 255u);
    }
  }
}

TEST_P(RhiMip, DimensionsInterleaveSliceTransfersAndLateGraphicsBinding) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  constexpr uint32_t layers = 64;
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 2, 2, layers, 2});
  ObjPtr<IImage> frame = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, layers, 1});
  ObjPtr<IShader> vs = FullscreenVertexShader(device.Get());
  ObjPtr<IShader> ps = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2DARRAY(0,0,float4,tex);
    float4 Main(float4 p : SV_Position) : SV_Target0 { return tex.Load(int4(0,0,int(p.x),0)); }
  )",
                                                      "Main", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(image && frame && vs && ps);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_FRAGMENT}}};
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout = {{layout}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(program && group && group->BindResource(0, ImageView{image.Get(), 1, 1}));
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  std::vector<ObjPtr<IDownloadToken>> reads;
  for (uint32_t i = 0; i < layers; ++i) {
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), &i, 4, 1, i));
    reads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, 1, i}));
    ASSERT_TRUE(reads.back());
  }
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, layers, 1, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, layers, 1}));
  for (uint32_t pass = 0; pass < 3; ++pass) {
    if (pass == 1) {
      for (uint32_t value : {101u, 102u, 201u, 202u})
        ASSERT_TRUE(commands->CmdUploadImage(image.Get(), &value, 4, 1, value % 100));
    } else if (pass == 2) {
      // Repeatedly return to the sampled layout before the next render pass.
      // Drop the binding so the last upload must be ready for a late bind.
      for (uint32_t value = 211; value <= 220; ++value) {
        ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
        ASSERT_TRUE(commands->CmdUploadImage(image.Get(), &value, 4, 1, 1));
      }
      ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
    }
    ASSERT_TRUE(commands->CmdBeginRendering({{{frame.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE}}}));
    if (pass != 1)
      ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
    reads.emplace_back(commands->CmdDownloadImage(frame.Get()));
    ASSERT_TRUE(reads.back());
  }
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  for (uint32_t i = 0; i < layers; ++i) {
    uint32_t saved{};
    ASSERT_TRUE(reads[i]->CopyTo(&saved, sizeof(saved)));
    EXPECT_EQ(saved, i);
  }
  for (uint32_t pass = 0; pass < 3; ++pass) {
    uint32_t pixels[layers]{};
    ASSERT_TRUE(reads[layers + pass]->CopyTo(pixels, sizeof(pixels)));
    for (uint32_t i = 0; i < layers; ++i) {
      const uint32_t expected = pass && (i == 1 || i == 2) ? 200 + i : i;
      EXPECT_EQ(pixels[i], pass == 2 && i == 1 ? 220u : expected);
    }
  }
  commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  ObjPtr<IDownloadToken> saved = commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, 1, 2});
  done = commands->Submit();
  ASSERT_TRUE(saved && done && done->WaitHost());
  uint32_t value{};
  ASSERT_TRUE(saved->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 202u);
}

TEST_P(RhiMip, DimensionsBindSingleSlicesAsTexture2DAndRWTexture2D) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,uint,source);
    RHI_RW_TEXTURE2D(0,1,uint,targetImage);
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      targetImage[id.xy] += source.Load(int3(id.xy,0));
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}, {1, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 8, 2, 5, 3});
  ASSERT_TRUE(program && group && queue && image);
  for (uint32_t binding : {0u, 1u}) {
    EXPECT_FALSE(group->BindResource(binding, ImageView{image.Get(), 1, 1, 2}));
    EXPECT_FALSE(group->BindResource(binding, ImageView{image.Get(), 1, 1, 2, 2}));
    EXPECT_FALSE(group->BindResource(binding, ImageView{image.Get(), 1, 1, 5, 1}));
  }
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 0, 3}, {7u, 0u, 0u, 0u}));
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 1, 1, 1, 1}, {11u, 0u, 0u, 0u}));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  // Each write feeds the next dispatch. A zero layer count at the last slice resolves to one.
  const ImageView path[] = {
      {image.Get(), 1, 1, 1, 1}, {image.Get(), 1, 1, 3, 1}, {image.Get(), 1, 1, 4}, {image.Get(), 1, 1, 0, 1}};
  for (size_t i = 1; i < std::size(path); ++i) {
    ASSERT_TRUE(group->BindResource(0, path[i - 1]));
    ASSERT_TRUE(group->BindResource(1, path[i]));
    ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdDispatch(2));
  }
  std::array<ObjPtr<IDownloadToken>, 7> reads;
  for (uint32_t layer = 0; layer < 5; ++layer)
    reads[layer] = commands->CmdDownloadImage(image.Get(), {0, 0, 2, 1, 1, layer});
  reads[5] = commands->CmdDownloadImage(image.Get(), {0, 0, 2, 1, 0, 3});
  reads[6] = commands->CmdDownloadImage(image.Get(), {0, 0, 2, 1, 2, 3});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  const uint32_t expected[] = {32, 11, 7, 18, 25, 7, 7};
  for (size_t i = 0; i < reads.size(); ++i) {
    uint32_t data[2]{};
    ASSERT_TRUE(reads[i] && reads[i]->CopyTo(data, sizeof(data)));
    for (auto pixel : data)
      EXPECT_EQ(pixel, expected[i]) << i;
  }
}

TEST_P(RhiMip, DimensionsStorageViewsPreserveLayersAndVolumeDepth) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_RW_TEXTURE2DARRAY(0,0,uint,planes);
    RHI_TEXTURE2DARRAY(0,1,uint,source);
    RHI_RW_TEXTURE3D(0,2,uint,volume);
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      planes[id] += source.Load(int4(id,0)) + id.z;
      volume[id] += 100u + id.z;
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_RW_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_RW_TEXTURE3D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(program && group && queue);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 4, 4, 6, 3});
  ObjPtr<IImage> volume = device->CreateImage({IMAGE_TYPE_3D, IMAGE_FORMAT_R32_UINT, 4, 4, 4, 3});
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(image && volume && commands);
  EXPECT_FALSE(group->BindResource(0, volume.Get()));
  EXPECT_FALSE(group->BindResource(2, image.Get()));
  EXPECT_FALSE(group->BindResource(0, ImageView{image.Get(), 1, 2}));
  EXPECT_FALSE(group->BindResource(1, ImageView{image.Get(), 1, 1, 5, 2}));
  EXPECT_FALSE(group->BindResource(2, ImageView{volume.Get(), 0, 1, 1, 1}));
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 0, 3}, {7u, 0u, 0u, 0u}));
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 1, 1, 1, 1}, {11u, 0u, 0u, 0u}));
  ASSERT_TRUE(commands->CmdClearImage({volume.Get(), 1}, {5u, 0u, 0u, 0u}));
  ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), 1, 0, 3, 2}));
  ASSERT_TRUE(group->BindResource(1, ImageView{image.Get(), 1, 1, 1, 2}));
  ASSERT_TRUE(group->BindResource(2, ImageView{volume.Get(), 1}));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  // Updating the group must not change the layer range already captured.
  ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), 1, 1, 5}));
  ASSERT_TRUE(commands->CmdDispatch(2, 2, 2));
  ASSERT_TRUE(commands->CmdDispatch(2, 2, 2));
  // Changing a non-leading layer must invalidate the cached range.
  const uint32_t replacement[] = {40, 40, 40, 40};
  ASSERT_TRUE(commands->CmdUploadImage(image.Get(), replacement, 8, 1, 4));
  ASSERT_TRUE(commands->CmdDispatch(2, 2, 2));
  std::vector<ObjPtr<IDownloadToken>> reads;
  for (uint32_t slice = 0; slice < 6; ++slice)
    reads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 2, 2, 1, slice}));
  for (uint32_t z = 0; z < 2; ++z)
    reads.emplace_back(commands->CmdDownloadImage(volume.Get(), {0, 0, 2, 2, 1, z}));
  reads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 2, 2, 0, 3}));
  reads.emplace_back(commands->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 2, 4}));
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  const uint32_t expected[] = {7, 11, 7, 40, 48, 7, 305, 308, 7, 7};
  ASSERT_EQ(reads.size(), std::size(expected));
  for (size_t i = 0; i < reads.size(); ++i) {
    SCOPED_TRACE(i);
    uint32_t data[4]{};
    ASSERT_TRUE(reads[i] && reads[i]->CopyTo(data, sizeof(data)));
    for (size_t p = 0; p < reads[i]->GetSize() / sizeof(uint32_t); ++p)
      EXPECT_EQ(data[p], expected[i]);
  }
}

TEST_P(RhiMip, DimensionsComputeInitializesFragmentedArrayInPlace) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ASSERT_TRUE(compute && assist);
  ObjPtr<ICommandContext> before = assist->CreateCommandContext();
  ObjPtr<ICommandContext> after = assist->CreateCommandContext();
  ObjPtr<ICommandContext> begin = compute->CreateCommandContext();
  ObjPtr<ICommandContext> upload = compute->CreateCommandContext();
  ASSERT_TRUE(before && after && begin && upload);
  ObjPtr<ISubmissionToken> first = before->Submit();
  ObjPtr<ISubmissionToken> start = begin->Submit();
  ASSERT_TRUE(first && start);

  // Alternate layers to fragment just the last mip, then fill the gaps and
  // overwrite one layer. Compute can initialize a UAV-capable target locally.
  constexpr uint32_t layers = 1024, mip = 6;
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 64, 64, layers, mip + 1});
  ASSERT_TRUE(image);
  for (uint32_t parity = 0; parity < 2; ++parity)
    for (uint32_t i = parity; i < layers; i += 2) {
      const uint32_t value = i + 1;
      ASSERT_TRUE(upload->CmdUploadImage(image.Get(), &value, sizeof(value), mip, i));
    }
  const uint32_t replacement = 7123;
  ASSERT_TRUE(upload->CmdUploadImage(image.Get(), &replacement, sizeof(replacement), mip, 512));
  const uint32_t indices[] = {0, 511, 512, 513, layers - 1};
  std::array<ObjPtr<IDownloadToken>, std::size(indices)> reads;
  for (size_t i = 0; i < reads.size(); ++i) {
    reads[i] = upload->CmdDownloadImage(image.Get(), {0, 0, 1, 1, mip, indices[i]});
    ASSERT_TRUE(reads[i]);
  }
  ObjPtr<ISubmissionToken> done = upload->Submit();
  ObjPtr<ISubmissionToken> last = after->Submit();
  ASSERT_TRUE(done && last && done->WaitHost() && last->WaitHost());
  EXPECT_EQ(done->GetEvent().value, start->GetEvent().value + 1);
  EXPECT_EQ(last->GetEvent().value, first->GetEvent().value + 1);
  for (size_t i = 0; i < reads.size(); ++i) {
    uint32_t value{};
    ASSERT_TRUE(reads[i]->CopyTo(&value, sizeof(value)));
    EXPECT_EQ(value, indices[i] == 512 ? replacement : indices[i] + 1);
  }
}

TEST_P(RhiMip, DimensionsFirstUseDepthOnAssistBeforeCompute) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 7, 3});
  ASSERT_TRUE(compute && assist && depth);

  ObjPtr<ICommandContext> write = assist->CreateCommandContext();
  ASSERT_TRUE(write && write->CmdClearImage(depth.Get(), ClearDepthStencilValue{.75f, 0}));
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get())) {
    if (native->QueueFamily(QUEUE_TYPE_COMPUTE) != native->QueueFamily(QUEUE_TYPE_MAIN)) {
      ObjPtr<ICommandContext> copy = compute->CreateCommandContext();
      ASSERT_TRUE(copy);
      EXPECT_FALSE(copy->CmdDownloadImage(depth.Get()));
      EXPECT_FALSE(copy->Submit());
    }
  }
#endif
  // A compute-only Vulkan family can sample D32 even though it cannot copy depth to a buffer.
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,float,depth);
    RHI_RW_TEXTURE2D(0,1,float,result);
    [numthreads(1,1,1)] void Main() {
      result[uint2(0,0)] = depth.Load(int3(0,0,0));
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}, {1, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IImage> result = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_SFLOAT, 1, 1});
  ASSERT_TRUE(result && program && group);
  ASSERT_TRUE(group->BindResource(0, depth.Get()) && group->BindResource(1, result.Get()));
  ObjPtr<ICommandContext> read = compute->CreateCommandContext();
  ASSERT_TRUE(read && read->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(read->CmdBindGroup(0, group.Get()) && read->CmdDispatch(1));
  ObjPtr<IDownloadToken> pixels = read->CmdDownloadImage(result.Get());
  ASSERT_TRUE(pixels);
  ObjPtr<ISubmissionToken> initial = write->Submit();
  ASSERT_TRUE(initial);
  ObjPtr<ISubmissionToken> done = read->Submit({{initial->GetEvent()}});
  ASSERT_TRUE(done && done->WaitHost());
  float value{};
  ASSERT_TRUE(pixels->CopyTo(&value, sizeof(value)));
  EXPECT_FLOAT_EQ(value, .75f);
}

TEST_P(RhiMip, DimensionsFirstUsePreservesColorMipsAndDepthAcrossQueues) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> graphics = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ASSERT_TRUE(graphics && assist);
  ObjPtr<ISubmissionToken> marker;
  if (GetParam() != BACKEND_API_METAL) {
    ObjPtr<ICommandContext> empty = graphics->CreateCommandContext();
    ASSERT_TRUE(empty);
    marker = empty->Submit();
    ASSERT_TRUE(marker);
  }
  ObjPtr<IImage> color = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 2});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 2, 2});
  ASSERT_TRUE(color && depth);

  // Record the second queue first. Updating mip 0 must preserve the earlier pass's mip 1 and depth.
  ObjPtr<ICommandContext> read = assist->CreateCommandContext();
  ASSERT_TRUE(read && read->CmdClearImage(color.Get(), {0.f, 0.f, 1.f, 1.f}));
  ObjPtr<IDownloadToken> blue = read->CmdDownloadImage(color.Get(), {0, 0, 1, 1});
  ObjPtr<IDownloadToken> red = read->CmdDownloadImage(color.Get(), {0, 0, 1, 1, 1});
  ObjPtr<IDownloadToken> z = read->CmdDownloadImage(depth.Get(), {0, 0, 1, 1});
  ASSERT_TRUE(blue && red && z);

  ObjPtr<ICommandContext> write = graphics->CreateCommandContext();
  RenderingInfo pass{{{color.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {{1, 0, 0, 1}}, 1}}};
  pass.depth_stencil.image = depth.Get();
  pass.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  pass.depth_stencil.clear_value.depth = .25f;
  ASSERT_TRUE(write && write->CmdBeginRendering(pass) && write->CmdEndRendering());
  ObjPtr<ISubmissionToken> initial = write->Submit();
  ASSERT_TRUE(initial);
  // D3D12 and Vulkan image creation must not consume a separate main-queue submission.
  if (marker)
    EXPECT_EQ(initial->GetEvent().value, marker->GetEvent().value + 1);
  ObjPtr<ISubmissionToken> done = read->Submit({{initial->GetEvent()}});
  ASSERT_TRUE(done && done->WaitHost());
  uint32_t pixel{};
  ASSERT_TRUE(blue->CopyTo(&pixel, sizeof(pixel)));
  EXPECT_EQ(pixel, 0xffff0000u);
  ASSERT_TRUE(red->CopyTo(&pixel, sizeof(pixel)));
  EXPECT_EQ(pixel, 0xff0000ffu);
  float depth_value{};
  ASSERT_TRUE(z->CopyTo(&depth_value, sizeof(depth_value)));
  EXPECT_FLOAT_EQ(depth_value, .25f);
}

TEST_P(RhiMip, DimensionsFirstUseFollowsSubmissionOrder) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> graphics = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(graphics && compute);
  for (bool compute_first : {true, false}) {
    SCOPED_TRACE(compute_first);
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 2, 2, 4, 2});
    ASSERT_TRUE(image);
    {
      ObjPtr<ICommandContext> unused = graphics->CreateCommandContext();
      ASSERT_TRUE(unused && unused->CmdClearImage(image.Get(), {9u, 0u, 0u, 0u}));
    }
    // Record the consumer first. The producer owns the first GPU access.
    ObjPtr<ICommandContext> read = (compute_first ? graphics : compute)->CreateCommandContext();
    ASSERT_TRUE(read);
    ObjPtr<IDownloadToken> original = read->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 1, 2});
    ASSERT_TRUE(original && read->CmdClearImage({image.Get(), 1, 1, 2, 1}, {53u, 0u, 0u, 0u}));
    ObjPtr<IDownloadToken> updated = read->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 1, 2});
    ObjPtr<IDownloadToken> value = read->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 1, 3});
    ASSERT_TRUE(updated && value);
    ObjPtr<ICommandContext> write = (compute_first ? compute : graphics)->CreateCommandContext();
    ASSERT_TRUE(write && write->CmdClearImage({image.Get(), 1, 1, 2, 2}, {37u, 0u, 0u, 0u}));
    ObjPtr<ISubmissionToken> initial = write->Submit();
    ASSERT_TRUE(initial);
    ObjPtr<ISubmissionToken> done = read->Submit({{initial->GetEvent()}});
    ASSERT_TRUE(done && done->WaitHost() && initial->WaitHost());
    uint32_t pixel{};
    ASSERT_TRUE(original->CopyTo(&pixel, sizeof(pixel)));
    EXPECT_EQ(pixel, 37u);
    ASSERT_TRUE(updated->CopyTo(&pixel, sizeof(pixel)));
    EXPECT_EQ(pixel, 53u);
    ASSERT_TRUE(value->CopyTo(&pixel, sizeof(pixel)));
    EXPECT_EQ(pixel, 37u);
  }
}

TEST_P(RhiMip, DimensionsDrawCapturesCubeArrayFaceRange) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  if (!SupportsCubeArrays(device.Get()))
    GTEST_SKIP() << "Cube array sampling unavailable.";
  Track(device.Get());
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  ObjPtr<IShader> vs = FullscreenVertexShader(device.Get());
  ObjPtr<IShader> ps = device->CreateShaderFromSource(R"(
    RHI_TEXTURECUBEARRAY(0,0,float4,probes);
    RHI_SAMPLER(0,1,sampling);
    RHI_TEXTURECUBE(0,2,float4,probe);
    float4 Main() : SV_Target0 {
      float3 direction = float3(0,0,1);
      return (probes.SampleLevel(sampling, float4(direction,1), 0) +
              probe.SampleLevel(sampling, direction, 0)) * .5;
    }
  )",
                                                      "Main", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURECUBEARRAY, 1, SHADER_VISIBILITY_FRAGMENT},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT},
                            {2, BINDING_TEXTURECUBE, 1, SHADER_VISIBILITY_FRAGMENT}}};
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {format};
  desc.pipeline_layout = {{layout}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ObjPtr<IImage> faces = device->CreateImage({IMAGE_TYPE_2D, format, 2, 2, 18});
  ObjPtr<IImage> result = device->CreateImage({IMAGE_TYPE_2D, format, 1, 1, 2});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(program && group && sampler && faces && result && queue);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && group->BindResource(1, sampler.Get()));
  // +Z of the second cube is face 10 relative to each array view.
  ASSERT_TRUE(commands->CmdClearImage(faces.Get(), {}));
  ASSERT_TRUE(commands->CmdClearImage({faces.Get(), 0, 1, 11, 1}, {1.f, 0.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage({faces.Get(), 0, 1, 15, 1}, {0.f, 1.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 1, 1, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 1, 1}));
  std::array<ObjPtr<IDownloadToken>, 2> reads;
  for (uint32_t i = 0; i < reads.size(); ++i) {
    const uint32_t base = i ? 5 : 1;
    ASSERT_TRUE(group->BindResource(0, ImageView{faces.Get(), 0, 1, base, 12}));
    ASSERT_TRUE(group->BindResource(2, ImageView{faces.Get(), 0, 1, base + 6, 6}));
    ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdBeginRendering(
        {{{result.Get(), ATTACHMENT_LOAD_OP_DISCARD, ATTACHMENT_STORE_OP_STORE, {}, 0, i}}}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
    reads[i] = commands->CmdDownloadImage(result.Get(), {0, 0, 1, 1, 0, i});
  }
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  for (uint32_t i = 0; i < reads.size(); ++i) {
    uint32_t pixel{};
    ASSERT_TRUE(reads[i] && reads[i]->CopyTo(&pixel, sizeof(pixel)));
    EXPECT_EQ(pixel, i ? 0xff00ff00u : 0xff0000ffu);
  }
}

TEST_P(RhiMip, DimensionsDrawToSelectedMipAndLayers) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IShader> vs = FullscreenVertexShader(device.Get());
  ObjPtr<IShader> ps = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2DARRAY(0,0,float4,source);
    RHI_TEXTURE2D(0,1,float4,reference);
    RHI_SAMPLER(0,2,sampling);
    struct Output { float4 a : SV_Target0; float4 b : SV_Target1; };
    Output Main() {
      Output o;
      o.a = source.Load(int4(0,0,0,0));
      o.b = reference.SampleLevel(sampling, float2(.5,.5), 0);
      return o;
    }
  )",
                                                      "Main", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps && queue);
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_FRAGMENT},
                            {1, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                            {2, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT}}};
  ProgramDesc pd;
  pd.vertex_shader = vs.Get();
  pd.fragment_shader = ps.Get();
  pd.color_formats = {format, format};
  pd.pipeline_layout = {{layout}};
  ObjPtr<IProgram> program = device->CreateProgram(pd);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IImage> reference = device->CreateImage({IMAGE_TYPE_2D, format, 2, 2, 3, 2});
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ASSERT_TRUE(program && group && reference && sampler);
  const ImageView green{reference.Get(), 1, 1, 1, 1};
  ASSERT_TRUE(group->BindResource(1, green));
  ASSERT_TRUE(group->BindResource(2, sampler.Get()));
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 4, 4, 6, 2});
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(image && commands);
  ASSERT_TRUE(commands->CmdClearImage({reference.Get(), 0, 2}, {}));
  ASSERT_TRUE(commands->CmdClearImage(green, {0.f, 1.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage(image.Get(), {0.f, 0.f, 1.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 0, 1, 2, 1}, {1.f, 0.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage({image.Get(), 1}, {0.f, 0.f, 1.f, 1.f}));
  ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), 0, 1, 2, 1}));
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 2, 2, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 2, 2}));
  RenderingInfo info;
  for (auto slice : {1u, 5u})
    info.color_attachments.push_back({image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {}, 1, slice});
  ASSERT_TRUE(commands->CmdBeginRendering(info));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  std::swap(info.color_attachments[0], info.color_attachments[1]);
  // A readback must not prevent binding the source after the next pass begins.
  ObjPtr<IDownloadToken> snapshot = commands->CmdDownloadImage(reference.Get(), {0, 0, 1, 1, 1, 1});
  ASSERT_TRUE(snapshot && commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(info));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  std::array<ObjPtr<IDownloadToken>, 6> reads;
  for (uint32_t i = 0; i < reads.size(); ++i)
    reads[i] = commands->CmdDownloadImage(image.Get(), {0, 0, 2, 2, 1, i});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  uint32_t saved{};
  ASSERT_TRUE(snapshot->CopyTo(&saved, sizeof(saved)));
  EXPECT_EQ(saved, 0xff00ff00u);
  for (uint32_t i = 0; i < reads.size(); ++i) {
    uint32_t data[4]{};
    ASSERT_TRUE(reads[i] && reads[i]->CopyTo(data, sizeof(data)));
    for (auto pixel : data)
      EXPECT_EQ(pixel, i == 5 ? 0xff0000ffu : i == 1 ? 0xff00ff00u : 0xffff0000u) << i;
  }
}

TEST_P(RhiMip, DimensionsClearUntouchedMipAfterLateBinding) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 2, 2, 1, 2});
  ObjPtr<IImage> layers = device->CreateImage({IMAGE_TYPE_2D, format, 2, 2, 2, 2});
  ObjPtr<IImage> frame = device->CreateImage({IMAGE_TYPE_2D, format, 1, 1});
  ASSERT_TRUE(queue && image && layers && frame);
  // Initialize in a separate context so the first use during rendering only touches mip 1.
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdClearImage({image.Get(), 1}, {1.f, 0.f, 0.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage({layers.Get(), 1}, {0.f, 1.f, 0.f, 1.f}));
  ObjPtr<ISubmissionToken> ready = commands->Submit();
  ASSERT_TRUE(ready && ready->WaitHost());

  ObjPtr<IShader> vs = FullscreenVertexShader(device.Get());
  ObjPtr<IShader> ps = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,float4,plane);
    RHI_TEXTURE2DARRAY(0,1,float4,planes);
    float4 Main() : SV_Target0 {
      return float4(plane.Load(int3(0,0,0)).r, planes.Load(int4(0,0,1,0)).g, 0, 1);
    }
  )",
                                                      "Main", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT},
                            {1, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_FRAGMENT}}};
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout = {{layout}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(program && group && group->BindResource(0, ImageView{image.Get(), 1, 1}));
  ASSERT_TRUE(group->BindResource(1, ImageView{layers.Get(), 1, 1}));
  commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 1, 1, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 1, 1}));
  ASSERT_TRUE(commands->CmdBeginRendering({{{frame.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE}}}));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDraw(3));
  ASSERT_TRUE(commands->CmdEndRendering());
  ASSERT_TRUE(commands->CmdClearImage(image.Get(), {0.f, 0.f, 1.f, 1.f}));
  ASSERT_TRUE(commands->CmdClearImage({layers.Get(), 0, 1, 1, 1}, {0.f, 0.f, 1.f, 1.f}));
  ObjPtr<IDownloadToken> drawn = commands->CmdDownloadImage(frame.Get());
  ObjPtr<IDownloadToken> plane = commands->CmdDownloadImage(image.Get(), {0, 0, 1, 1});
  ObjPtr<IDownloadToken> layer = commands->CmdDownloadImage(layers.Get(), {0, 0, 1, 1, 0, 1});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(drawn && plane && layer && done && done->WaitHost());
  uint32_t pixel{};
  ASSERT_TRUE(drawn->CopyTo(&pixel, sizeof(pixel)));
  EXPECT_EQ(pixel, 0xff00ffffu);
  for (auto read : {plane.Get(), layer.Get()}) {
    ASSERT_TRUE(read->CopyTo(&pixel, sizeof(pixel)));
    EXPECT_EQ(pixel, 0xffff0000u);
  }
}

TEST_P(RhiMip, DimensionsValidateAttachmentAndClearRanges) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  constexpr auto format = IMAGE_FORMAT_R8G8B8A8_UNORM;
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 8, 8, 1, 3});
  ObjPtr<IImage> cube = device->CreateImage({IMAGE_TYPE_2D, format, 4, 4, 6, 2});
  ObjPtr<IImage> rectangle = device->CreateImage({IMAGE_TYPE_2D, format, 4, 2, 6});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup({{{0, BINDING_TEXTURECUBE}, {1, BINDING_TEXTURE2DARRAY}}});
  ASSERT_TRUE(image && cube && rectangle && queue && group);
  ASSERT_TRUE(group->BindResource(1, rectangle.Get()));
  EXPECT_FALSE(group->BindResource(0, rectangle.Get()));
  EXPECT_FALSE(group->BindResource(0, ImageView{cube.Get(), 0, 1, 1, 5}));
  EXPECT_FALSE(group->BindResource(0, ImageView{cube.Get(), 0, 1, 2, UINT32_MAX}));
  EXPECT_TRUE(group->BindResource(0, cube.Get()));
  ObjPtr<IImage> layers = device->CreateImage({IMAGE_TYPE_2D, format, 4, 4, 13});
  ASSERT_TRUE(layers);
  EXPECT_FALSE(group->BindResource(0, ImageView{layers.Get(), 0, 1, 0, 12}));
  EXPECT_FALSE(group->BindResource(0, ImageView{layers.Get(), 0, 1, 8, 6}));
  EXPECT_FALSE(group->BindResource(0, ImageView{layers.Get(), 0, 1, 6}));
  EXPECT_TRUE(group->BindResource(0, ImageView{layers.Get(), 0, 1, 6, 6}));
  EXPECT_TRUE(group->BindResource(0, ImageView{layers.Get(), 0, 1, 7}));
  ObjPtr<IBindingGroup> arrays = device->CreateBindingGroup({{{0, BINDING_TEXTURECUBEARRAY}}});
  ASSERT_EQ(bool(arrays), SupportsCubeArrays(device.Get()));
  if (arrays) {
    EXPECT_FALSE(arrays->BindResource(0, rectangle.Get()));
    EXPECT_FALSE(arrays->BindResource(0, layers.Get()));
    EXPECT_FALSE(arrays->BindResource(0, ImageView{layers.Get(), 0, 1, 2}));
    EXPECT_FALSE(arrays->BindResource(0, ImageView{layers.Get(), 0, 1, 6, 12}));
    EXPECT_TRUE(arrays->BindResource(0, cube.Get()));
    EXPECT_TRUE(arrays->BindResource(0, ImageView{layers.Get(), 0, 1, 0, 12}));
    EXPECT_TRUE(arrays->BindResource(0, ImageView{layers.Get(), 0, 1, 6, 6}));
    EXPECT_TRUE(arrays->BindResource(0, ImageView{layers.Get(), 0, 1, 1}));
  }
  auto invalid = [&](const RenderingInfo &info) {
    ObjPtr<ICommandContext> context = queue->CreateCommandContext();
    ASSERT_TRUE(context);
    EXPECT_FALSE(context->CmdBeginRendering(info));
  };
  ColorAttachmentInfo plane{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {{1, 0, 0, 1}}, 2};
  ColorAttachmentInfo face{cube.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {{0, 1, 0, 1}}, 1, 5};
  invalid({{face, face}});
  invalid({{plane, {cube.Get()}}});
  auto bad = face;
  bad.slice = 6;
  invalid({{bad}});
  bad = plane;
  bad.mip_level = 3;
  invalid({{bad}});
  for (const ImageView view :
       {ImageView{cube.Get(), 1, UINT32_MAX}, ImageView{cube.Get(), 0, 1, 5, 2}, ImageView{image.Get(), 0, 1, 1}}) {
    ObjPtr<ICommandContext> context = queue->CreateCommandContext();
    ASSERT_TRUE(context);
    EXPECT_FALSE(context->CmdClearImage(view, {}));
  }
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdBeginRendering({{plane, face}}));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> red = commands->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 2});
  ObjPtr<IDownloadToken> green = commands->CmdDownloadImage(cube.Get(), {0, 0, 1, 1, 1, 5});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(red && green && done && done->WaitHost());
  uint32_t value{};
  ASSERT_TRUE(red->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 0xff0000ffu);
  ASSERT_TRUE(green->CopyTo(&value, sizeof(value)));
  EXPECT_EQ(value, 0xff00ff00u);
}

TEST_P(RhiMip, DimensionsDemoSamplesCubeDiscreteArrayAndContinuousVolume) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  constexpr uint32_t side = 129, width = side * 3;
  ObjPtr<IImage> frame = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, width, side});
  ASSERT_TRUE(frame);
  rhi_dimensions_demo::Scene scene;
  ASSERT_TRUE(scene.Initialize(device.Get(), frame->GetDesc().format));
  // At t = 0 the mirror center points to +Z, the array rounds up to layer 3
  // and the volume samples exactly half way between slices 2 and 3.
  const int expected[][3] = {{68, 147, 243}, {35, 212, 172}, {141, 215, 123}};
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && scene.Draw(commands.Get(), frame.Get(), 0));
  ObjPtr<IDownloadToken> read = commands->CmdDownloadImage(frame.Get());
  ASSERT_TRUE(read);
  ObjPtr<ISubmissionToken> submitted = commands->Submit();
  ASSERT_TRUE(submitted && submitted->WaitHost());
  std::vector<uint8_t> pixels(width * side * 4);
  ASSERT_TRUE(read->CopyTo(pixels.data(), pixels.size()));
  for (int col = 0; col < 3; ++col) {
    const auto offset = 4 * (side / 2 * width + col * side + side / 2);
    for (int c = 0; c < 3; ++c)
      EXPECT_NEAR(pixels[offset + c], expected[col][c], 1) << col << " " << c;
  }
}

#if defined(LONGMARCH_D3D12_ENABLED)
TEST_P(RhiMip, DimensionsComputeFirstUseWaitsForOneAssistBatch) {
  if (GetParam() != BACKEND_API_D3D12)
    GTEST_SKIP() << "D3D12 Direct-only metadata initialization.";
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  Track(device.Get());
  auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
  ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
  ASSERT_TRUE(native && compute && assist);
  ObjPtr<ICommandContext> commands = compute->CreateCommandContext();
  ObjPtr<ICommandContext> recorded_first = compute->CreateCommandContext();
  ObjPtr<ICommandContext> blocked = assist->CreateCommandContext();
  ObjPtr<ICommandContext> marker = assist->CreateCommandContext();
  ASSERT_TRUE(commands && recorded_first && blocked && marker);
  const ImageDesc desc{IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4, 4};
  ObjPtr<IImage> a = device->CreateImage(desc);
  ObjPtr<IImage> b = device->CreateImage(desc);
  ObjPtr<IImage> color = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32_UINT, 4, 4, 2});
  ASSERT_TRUE(a && b && color);
  // Metadata discards leave undefined texels. Only verify the depth download tokens.
  ObjPtr<IDownloadToken> later = recorded_first->CmdDownloadImage(a.Get());
  ObjPtr<IDownloadToken> first = commands->CmdDownloadImage(a.Get());
  ObjPtr<IDownloadToken> second = commands->CmdDownloadImage(b.Get());
  ASSERT_TRUE(later && first && second);
  ASSERT_TRUE(commands->CmdClearImage({color.Get(), 0, 1, 1, 1}, {37u, 0u, 0u, 0u}));
  ObjPtr<IDownloadToken> value = commands->CmdDownloadImage(color.Get(), {0, 0, 1, 1, 0, 1});
  ASSERT_TRUE(value);

  // Hold Assist on an independent fence. Submit must return without a CPU wait,
  // while the Compute timeline cannot advance until Assist completes.
  auto gate = backend::d3d12::ID3D12Timeline::Create(native.Get());
  ASSERT_TRUE(gate);
  ObjPtr<ISubmissionToken> start = blocked->Submit({{{QueryInterfacePtr<ITimeline>(gate.Get()).Get(), 1}}});
  ASSERT_TRUE(start);
  auto submit = std::async(std::launch::async, [&] { return ObjPtr<ISubmissionToken>(commands->Submit()); });
  const auto returned = submit.wait_for(std::chrono::seconds(3));
  ObjPtr<ISubmissionToken> done;
  if (returned == std::future_status::ready) {
    done = submit.get();
    if (done) {
      uint64_t completed{};
      const auto event = done->GetEvent();
      EXPECT_TRUE(event.timeline->GetCompletedValue(completed));
      EXPECT_LT(completed, event.value);
    }
  }
  ASSERT_TRUE(SUCCEEDED(gate->NativeFence()->Signal(1)));
  ASSERT_EQ(returned, std::future_status::ready);
  ASSERT_TRUE(done);
  commands.Release();
  ObjPtr<ISubmissionToken> next = recorded_first->Submit();
  ObjPtr<ISubmissionToken> finish = marker->Submit();
  ASSERT_TRUE(next && finish && next->WaitHost() && finish->WaitHost() && done->WaitHost());
  EXPECT_EQ(finish->GetEvent().value, start->GetEvent().value + 2);
  EXPECT_EQ(first->GetStatus(), SUBMISSION_STATUS_COMPLETED);
  EXPECT_EQ(second->GetStatus(), SUBMISSION_STATUS_COMPLETED);
  EXPECT_EQ(later->GetStatus(), SUBMISSION_STATUS_COMPLETED);
  uint32_t pixel{};
  ASSERT_TRUE(value->CopyTo(&pixel, sizeof(pixel)));
  EXPECT_EQ(pixel, 37u);
}

#endif

INSTANTIATE_TEST_SUITE_P(Backends, RhiMip, testing::ValuesIn(MipBackends()));

#if defined(LONGMARCH_D3D12_ENABLED)
TEST(RhiD3D12Image, FirstComputeUploadDependsOnRenderTargetSupport) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12, {true});
  ASSERT_TRUE(core);
  // RGB32 has no typed UAV. It can be a render target on WARP and a plain texture on hardware.
  constexpr auto format = IMAGE_FORMAT_R32G32B32_UINT;
  const auto adapters = core->GetPhysicalDevices();
  for (size_t i = 0; i < adapters.size(); ++i) {
    if (!adapters[i].format_features[format].max_mip_levels)
      continue;
    SCOPED_TRACE(adapters[i].name);
    ObjPtr<IDevice> device = core->CreateDevice(static_cast<int32_t>(i));
    ASSERT_TRUE(device);
    auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get());
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{DXGI_FORMAT_R32G32B32_UINT};
    ASSERT_TRUE(SUCCEEDED(
        native->NativeDevice()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))));
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, format, 1, 1, 2});
    ObjPtr<IQueue> compute = device->GetQueue(QUEUE_TYPE_COMPUTE);
    ASSERT_TRUE(image && compute);
    const std::array<uint32_t, 3> pixel{5, 7, 11};
    ObjPtr<ICommandContext> upload = compute->CreateCommandContext();
    ASSERT_TRUE(upload);
    for (uint32_t layer = 0; layer < 2; ++layer)
      ASSERT_TRUE(upload->CmdUploadImage(image.Get(), pixel.data(), sizeof(pixel), 0, layer));
    ObjPtr<IQueue> assist = device->GetQueue(QUEUE_TYPE_ASSIST);
    ObjPtr<ICommandContext> mark = assist->CreateCommandContext();
    ObjPtr<ISubmissionToken> before = mark->Submit();
    ASSERT_TRUE(before);
    ObjPtr<IDownloadToken> result = upload->CmdDownloadImage(image.Get(), {0, 0, 1, 1, 0, 1});
    ASSERT_TRUE(result);
    ObjPtr<ISubmissionToken> done = upload->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    std::array<uint32_t, 3> actual{};
    ASSERT_TRUE(result->CopyTo(actual.data(), sizeof(actual)));
    EXPECT_EQ(actual, pixel);
    ObjPtr<ICommandContext> probe = assist->CreateCommandContext();
    ObjPtr<ISubmissionToken> after = probe->Submit();
    ASSERT_TRUE(after && after->WaitHost());
    const bool needs_assist = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0;
    EXPECT_EQ(after->GetEvent().value, before->GetEvent().value + 1 + needs_assist);
  }
}
#endif
}  // namespace grassland::rhi
#if defined(LONGMARCH_VULKAN_ENABLED)

namespace grassland::rhi {
TEST(RhiVulkanImageView, RetiresOnlyDependentFramebuffers) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_VULKAN, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get());
  ASSERT_TRUE(native);
  EXPECT_EQ(native->RenderTargets() == nullptr, native->Procedures().CmdBeginRendering != nullptr);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  const ImageDesc color{IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4};
  ObjPtr<IImage> layers = device->CreateImage({IMAGE_TYPE_2D, color.format, 4, 4, 2});
  ObjPtr<IImage> left = device->CreateImage(color);
  ObjPtr<IImage> right = device->CreateImage(color);
  ObjPtr<IImage> unused = device->CreateImage(color);
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4, 4});
  ASSERT_TRUE(queue && layers && left && right && unused && depth);

  auto layer = [&](uint32_t index) -> ObjPtr<IImageView> {
    return device->CreateImageView(layers.Get(),
                                   {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT, {0, 1, index, 1}});
  };
  auto first = layer(0);
  auto second = layer(1);
  ASSERT_TRUE(first && second);
  ColorAttachmentInfo a{}, b{};
  a.view = first.Get();
  b.view = second.Get();
  auto record = [&](ColorAttachmentInfo x, ColorAttachmentInfo y) {
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    RenderingInfo info{{x, y}, {depth.Get()}};
    if (!commands || !commands->CmdBeginRendering(info) || !commands->CmdEndRendering())
      return ObjPtr<ICommandContext>{};
    return commands;
  };
  ASSERT_TRUE(record(a, b));
  ASSERT_TRUE(record(a, {left.Get()}));
  ASSERT_TRUE(record(b, {right.Get()}));
  ASSERT_TRUE(record({left.Get()}, {right.Get()}));
  a.load_op = ATTACHMENT_LOAD_OP_CLEAR;
  auto held = record(a, b);
  ASSERT_TRUE(held);
  first.Release();
  unused.Release();
  // Abandoning this recording retires two framebuffers without retiring the other layer.
  held.Release();
  ASSERT_TRUE(record(b, {right.Get()}));
  second.Release();
  layers.Release();
  ASSERT_TRUE(record({left.Get()}, {right.Get()}));
  depth.Release();
  left.Release();
  right.Release();
}

TEST(RhiVulkanImageView, ReusesImplicitLayersWithinRecording) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_VULKAN, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 2});
  ASSERT_TRUE(queue && image);
  for (int recording = 0; recording < 2; ++recording) {
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    RenderingInfo pass{{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR}}};
    for (uint32_t i = 0; i < 16; ++i) {
      pass.color_attachments[0].slice = i % 2;
      ASSERT_TRUE(commands->CmdBeginRendering(pass) && commands->CmdEndRendering());
    }
  }
}

TEST(RhiVulkanImageView, SubmissionRetainsSelectedAttachment) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_VULKAN, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> array = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8, 2, 2});
  ObjPtr<IImage> depth = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_D32_SFLOAT, 4, 4});
  ASSERT_TRUE(queue && array && depth);
  ObjPtr<IImageView> layer =
      device->CreateImageView(array.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT, {1, 1, 1, 1}});
  ObjPtr<IImageView> z =
      device->CreateImageView(depth.Get(), {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_DEPTH_STENCIL_ATTACHMENT});
  ASSERT_TRUE(layer && z);
  array.Release();
  depth.Release();
  ColorAttachmentInfo target{nullptr, ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {{1, 0, 0, 1}}};
  target.view = layer.Get();
  RenderingInfo info{{target}};
  info.depth_stencil.view = z.Get();
  info.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdBeginRendering(info));
  z.Release();
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> read = commands->CmdDownloadImage(layer->BorrowedImage(), {0, 0, 1, 1, 1, 1});
  ASSERT_TRUE(read);
  layer.Release();
  ObjPtr<ISubmissionToken> done = commands->Submit();
  commands.Release();
  ASSERT_TRUE(done && done->WaitHost());
  uint32_t pixel{};
  ASSERT_TRUE(read->CopyTo(&pixel, sizeof(pixel)));
  EXPECT_EQ(pixel, 0xff0000ffu);
}

TEST(RhiVulkanImageView, PreservesExplicitViewTypesAndBindings) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_VULKAN, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IImage> layers = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 4, 6});
  ASSERT_TRUE(layers);
  auto create = [&](ImageViewType type, uint32_t base = 0, uint32_t count = 6) -> ObjPtr<IImageView> {
    return device->CreateImageView(layers.Get(), {type, IMAGE_VIEW_USAGE_SAMPLED, {0, 1, base, count}});
  };
  auto native = [](IImageView *view) {
    auto vulkan = QueryInterfacePtr<backend::vulkan::IVulkanImageView>(view);
    return vulkan ? vulkan->NativeView() : VK_NULL_HANDLE;
  };
  auto array = create(IMAGE_VIEW_TYPE_2D_ARRAY);
  auto cube = create(IMAGE_VIEW_TYPE_CUBE);
  auto slice = create(IMAGE_VIEW_TYPE_2D, 2, 1);
  auto slice_array = create(IMAGE_VIEW_TYPE_2D_ARRAY, 2, 1);
  ASSERT_TRUE(array && cube && slice && slice_array);
  ASSERT_TRUE(native(array.Get()) && native(cube.Get()) && native(slice.Get()) && native(slice_array.Get()));
  EXPECT_NE(native(array.Get()), native(cube.Get()));
  EXPECT_NE(native(slice.Get()), native(slice_array.Get()));
  auto cubes = create(IMAGE_VIEW_TYPE_CUBE_ARRAY);
  ASSERT_EQ(bool(cubes), SupportsCubeArrays(device.Get()));
  if (cubes) {
    EXPECT_NE(native(cubes.Get()), native(array.Get()));
    EXPECT_NE(native(cubes.Get()), native(cube.Get()));
  }
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup({{{0, BINDING_TEXTURECUBE}}});
  ASSERT_TRUE(group && group->BindResource(0, cube.Get()));
  auto bindings = QueryInterfacePtr<backend::vulkan::IVulkanBindingGroup>(group.Get());
  ASSERT_TRUE(bindings);
  auto handle = native(cube.Get());
  cube.Release();
  auto retained = QueryInterfacePtr<IImageView>(bindings->CurrentVersion()->GetReferences()[0][0].Get());
  ASSERT_TRUE(retained);
  EXPECT_EQ(native(retained.Get()), handle);
  EXPECT_EQ(retained->BorrowedImage(), layers.Get());
}

TEST(RhiVulkanImageView, ReusesDefaultAndMipViewsAcrossBindingGroups) {
  ObjPtr<ICore> core = CreateCore(BACKEND_API_VULKAN, {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  for (uint32_t levels : {1u, 4u}) {
    ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, levels});
    ASSERT_TRUE(image);
    auto native = QueryInterfacePtr<backend::vulkan::IVulkanImage>(image.Get());
    ASSERT_TRUE(native);
    auto full = native->BindingView();
    ASSERT_NE(full, VK_NULL_HANDLE);
    EXPECT_EQ(full, native->BindingView(0, levels));
    EXPECT_EQ(native->AttachmentView(), native->BindingView(0, 1));
    EXPECT_EQ(native->BindingView(levels, 1), VK_NULL_HANDLE);
    EXPECT_EQ(native->BindingView(0, levels + 1), VK_NULL_HANDLE);
    BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
    auto selected = native->BindingView(levels - 1, 1);
    ASSERT_NE(selected, VK_NULL_HANDLE);
    for (int iteration = 0; iteration < 3; ++iteration) {
      ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
      ASSERT_TRUE(group);
      ASSERT_TRUE(group->BindResource(0, ImageView{image.Get(), levels - 1, 1}));
      EXPECT_EQ(selected, native->BindingView(levels - 1, 1));
      ASSERT_TRUE(group->BindResource(0, image.Get()));
      EXPECT_EQ(full, native->BindingView());
    }
    // Releasing or rewriting groups must not discard the image's cached views.
    EXPECT_EQ(selected, native->BindingView(levels - 1, 0));
    if (levels > 1) {
      EXPECT_NE(full, selected);
      EXPECT_EQ(selected, native->AttachmentView(levels - 1));
      EXPECT_EQ(native->BindingView(1, 2), VK_NULL_HANDLE);
      ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
      ASSERT_TRUE(group && group->BindResource(0, ImageView{image.Get(), 1, 2}));
      auto bindings = QueryInterfacePtr<backend::vulkan::IVulkanBindingGroup>(group.Get());
      ASSERT_TRUE(bindings);
      auto range = QueryInterfacePtr<IImageView>(bindings->CurrentVersion()->GetReferences()[0][0].Get());
      ASSERT_TRUE(range);
      EXPECT_EQ(range->GetDesc().range.base_mip, 1u);
      EXPECT_EQ(range->GetDesc().range.mip_count, 2u);
    }
    // All cache paths retain their handles across ownership transfer and reset.
    backend::vulkan::VulkanImageViews views;
    auto device_native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device.Get());
    ASSERT_TRUE(
        views.Initialize(device_native->NativeDevice(), native->NativeImage(), image->GetDesc().format, true, levels));
    auto attachment = views.Attachment();
    auto complete = views.Binding();
    std::vector<VkImageView> singles;
    for (uint32_t mip = 0; mip < levels; ++mip)
      singles.push_back(views.Binding(mip, 1));
    backend::vulkan::VulkanImageViews moved(std::move(views));
    views = std::move(moved);
    moved.Reset();
    EXPECT_EQ(views.Attachment(), attachment);
    EXPECT_EQ(views.Binding(), complete);
    for (uint32_t mip = 0; mip < levels; ++mip) {
      ASSERT_NE(singles[mip], VK_NULL_HANDLE);
      EXPECT_EQ(views.Binding(mip, 1), singles[mip]);
    }
    views.Reset();
    EXPECT_EQ(views.Attachment(), VK_NULL_HANDLE);
    EXPECT_EQ(views.Binding(), VK_NULL_HANDLE);
  }
}
}  // namespace grassland::rhi
#endif
