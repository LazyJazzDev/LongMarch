#if defined(LONGMARCH_CUDA_RUNTIME) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "grassland/rhi/backend/vulkan/vulkan_util.h"
#if defined(LONGMARCH_CUDA_RUNTIME) && defined(_WIN32)
#include <vulkan/vulkan_win32.h>
#endif

namespace grassland::rhi::backend::vulkan {
VkPrimitiveTopology NativePrimitiveTopology(PrimitiveTopology topology) {
  const VkPrimitiveTopology types[] = {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                                       VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
                                       VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
  return types[topology];
}

VkBlendFactor NativeBlendFactor(BlendFactor factor, bool alpha) {
  // Alpha equations use the alpha component of color factors as well.
  if (alpha && factor >= BLEND_FACTOR_SRC_COLOR && factor <= BLEND_FACTOR_ONE_MINUS_DST_COLOR)
    factor = static_cast<BlendFactor>(factor + BLEND_FACTOR_SRC_ALPHA - BLEND_FACTOR_SRC_COLOR);
  const VkBlendFactor factors[] = {VK_BLEND_FACTOR_ZERO,      VK_BLEND_FACTOR_ONE,
                                   VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
                                   VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
                                   VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                                   VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA};
  return factors[factor];
}

VkBlendOp NativeBlendOp(BlendOp op) {
  const VkBlendOp operations[] = {VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN,
                                  VK_BLEND_OP_MAX};
  return operations[op];
}

size_t DescriptorTypeIndex(BindingType type) {
  constexpr size_t indices[] = {0, 1, 1, 1, 1, 2, 3, 4, 5, 2, 2, 2};
  return indices[type];
}

VkDescriptorType DescriptorTypeFromIndex(size_t index) {
  constexpr VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
  return types[index];
}

VkDescriptorType NativeDescriptorType(BindingType type) {
  return DescriptorTypeFromIndex(DescriptorTypeIndex(type));
}

bool SupportsImageStorage(VkPhysicalDevice device, ImageFormat format) {
  const auto native = NativeImageFormat(format);
  if (native == VK_FORMAT_UNDEFINED || IsDepthFormat(format) || IsBlockCompressed(format) || IsSRGBFormat(format))
    return false;
  VkFormatProperties properties{};
  vkGetPhysicalDeviceFormatProperties(device, native, &properties);
  return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

VkFormat NativeImageFormat(ImageFormat format) {
  switch (format) {
    case IMAGE_FORMAT_R8_UINT:
      return VK_FORMAT_R8_UINT;
    case IMAGE_FORMAT_R8_INT:
      return VK_FORMAT_R8_SINT;
    case IMAGE_FORMAT_R8_UNORM:
      return VK_FORMAT_R8_UNORM;
    case IMAGE_FORMAT_R8G8_UINT:
      return VK_FORMAT_R8G8_UINT;
    case IMAGE_FORMAT_R8G8_INT:
      return VK_FORMAT_R8G8_SINT;
    case IMAGE_FORMAT_R8G8_UNORM:
      return VK_FORMAT_R8G8_UNORM;
    case IMAGE_FORMAT_R8G8B8_UINT:
      return VK_FORMAT_R8G8B8_UINT;
    case IMAGE_FORMAT_R8G8B8_INT:
      return VK_FORMAT_R8G8B8_SINT;
    case IMAGE_FORMAT_R8G8B8_UNORM:
      return VK_FORMAT_R8G8B8_UNORM;
    case IMAGE_FORMAT_R8G8B8A8_UINT:
      return VK_FORMAT_R8G8B8A8_UINT;
    case IMAGE_FORMAT_R8G8B8A8_INT:
      return VK_FORMAT_R8G8B8A8_SINT;
    case IMAGE_FORMAT_R8G8B8A8_UNORM:
      return VK_FORMAT_R8G8B8A8_UNORM;
    case IMAGE_FORMAT_R32_UINT:
      return VK_FORMAT_R32_UINT;
    case IMAGE_FORMAT_R32_INT:
      return VK_FORMAT_R32_SINT;
    case IMAGE_FORMAT_R32_SFLOAT:
      return VK_FORMAT_R32_SFLOAT;
    case IMAGE_FORMAT_R32G32_UINT:
      return VK_FORMAT_R32G32_UINT;
    case IMAGE_FORMAT_R32G32_INT:
      return VK_FORMAT_R32G32_SINT;
    case IMAGE_FORMAT_R32G32_SFLOAT:
      return VK_FORMAT_R32G32_SFLOAT;
    case IMAGE_FORMAT_R32G32B32_UINT:
      return VK_FORMAT_R32G32B32_UINT;
    case IMAGE_FORMAT_R32G32B32_INT:
      return VK_FORMAT_R32G32B32_SINT;
    case IMAGE_FORMAT_R32G32B32_SFLOAT:
      return VK_FORMAT_R32G32B32_SFLOAT;
    case IMAGE_FORMAT_R32G32B32A32_UINT:
      return VK_FORMAT_R32G32B32A32_UINT;
    case IMAGE_FORMAT_R32G32B32A32_INT:
      return VK_FORMAT_R32G32B32A32_SINT;
    case IMAGE_FORMAT_R32G32B32A32_SFLOAT:
      return VK_FORMAT_R32G32B32A32_SFLOAT;
    case IMAGE_FORMAT_B8G8R8A8_UNORM:
      return VK_FORMAT_B8G8R8A8_UNORM;
    case IMAGE_FORMAT_R16G16B16A16_SFLOAT:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case IMAGE_FORMAT_R10G10B10A2_UNORM:
      return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case IMAGE_FORMAT_B10G10R10A2_UNORM:
      return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    case IMAGE_FORMAT_R8G8B8A8_SRGB:
      return VK_FORMAT_R8G8B8A8_SRGB;
    case IMAGE_FORMAT_B8G8R8A8_SRGB:
      return VK_FORMAT_B8G8R8A8_SRGB;
    case IMAGE_FORMAT_BC1_UNORM:
      return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case IMAGE_FORMAT_BC1_SRGB:
      return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case IMAGE_FORMAT_BC2_UNORM:
      return VK_FORMAT_BC2_UNORM_BLOCK;
    case IMAGE_FORMAT_BC2_SRGB:
      return VK_FORMAT_BC2_SRGB_BLOCK;
    case IMAGE_FORMAT_BC3_UNORM:
      return VK_FORMAT_BC3_UNORM_BLOCK;
    case IMAGE_FORMAT_BC3_SRGB:
      return VK_FORMAT_BC3_SRGB_BLOCK;
    case IMAGE_FORMAT_BC4_UNORM:
      return VK_FORMAT_BC4_UNORM_BLOCK;
    case IMAGE_FORMAT_BC4_SNORM:
      return VK_FORMAT_BC4_SNORM_BLOCK;
    case IMAGE_FORMAT_BC5_UNORM:
      return VK_FORMAT_BC5_UNORM_BLOCK;
    case IMAGE_FORMAT_BC5_SNORM:
      return VK_FORMAT_BC5_SNORM_BLOCK;
    case IMAGE_FORMAT_BC6H_UFLOAT:
      return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case IMAGE_FORMAT_BC6H_SFLOAT:
      return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case IMAGE_FORMAT_BC7_UNORM:
      return VK_FORMAT_BC7_UNORM_BLOCK;
    case IMAGE_FORMAT_BC7_SRGB:
      return VK_FORMAT_BC7_SRGB_BLOCK;
    case IMAGE_FORMAT_D16_UNORM:
      return VK_FORMAT_D16_UNORM;
    case IMAGE_FORMAT_D32_SFLOAT:
      return VK_FORMAT_D32_SFLOAT;
    case IMAGE_FORMAT_D24_UNORM_S8_UINT:
      return VK_FORMAT_D24_UNORM_S8_UINT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

VkImageAspectFlags ImageAspect(ImageFormat format) {
  return IsDepthFormat(format) ? VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                               : VK_IMAGE_ASPECT_COLOR_BIT;
}

DeviceFeatures::DeviceFeatures(VkPhysicalDevice device, uint32_t api_version) {
  std::vector<VkExtensionProperties> available;
  if (!EnumerateList(
          [device](uint32_t *count, VkExtensionProperties *data) {
            return vkEnumerateDeviceExtensionProperties(device, nullptr, count, data);
          },
          available))
    return;
  const auto has = [&](const char *name) {
    return std::any_of(available.begin(), available.end(),
                       [&](const auto &entry) { return std::strcmp(entry.extensionName, name) == 0; });
  };
#if defined(LONGMARCH_CUDA_RUNTIME)
#if defined(_WIN32)
  const char *external_memory = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
#else
  const char *external_memory = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
#endif
  if (has(external_memory)) {
    extensions_.push_back(external_memory);
    external_memory_ = true;
  }
#if defined(_WIN32)
  const char *external_semaphore = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
#else
  const char *external_semaphore = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif
  if (has(external_semaphore)) {
    extensions_.push_back(external_semaphore);
    external_semaphore_ = true;
  }
#endif
  features_.pNext = &v11_;
  if (has(VK_KHR_SWAPCHAIN_EXTENSION_NAME))
    extensions_.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  v11_.pNext = &v12_;
  void **tail = &v12_.pNext;
#ifdef VK_VERSION_1_3
  if (api_version >= VK_API_VERSION_1_3) {
    *tail = &v13_;
    tail = &v13_.pNext;
  }
#endif
#ifdef VK_VERSION_1_4
  if (api_version >= VK_API_VERSION_1_4) {
    *tail = &v14_;
    tail = &v14_.pNext;
  }
#endif
  // Vulkan 1.2 uses the extension feature instead of the promoted 1.3 structure.
  if (api_version < VK_API_VERSION_1_3 && has(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)) {
    extensions_.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    *tail = &dynamic_rendering_;
    tail = &dynamic_rendering_.pNext;
  }
  // Query the core features first: acceleration structures require bufferDeviceAddress.
  vkGetPhysicalDeviceFeatures2(device, &features_);
  if (v12_.bufferDeviceAddress && has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
      has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
    *tail = &acceleration_;
    vkGetPhysicalDeviceFeatures2(device, &features_);
    if (acceleration_.accelerationStructure) {
      extensions_.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
      extensions_.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
      tail = &acceleration_.pNext;
      if (has(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)) {
        extensions_.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        *tail = &ray_pipeline_;
        tail = &ray_pipeline_.pNext;
      }
      if (has(VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
        extensions_.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        *tail = &ray_query_;
        tail = &ray_query_.pNext;
      }
    } else {
      *tail = nullptr;
    }
  }
  // Mandatory when advertised by a portability implementation.
  if (has("VK_KHR_portability_subset"))
    extensions_.push_back("VK_KHR_portability_subset");
  // Enable every supported bit in the negotiated core and RHI extension feature chains.
  // No selection requirement is involved in this query or in vkCreateDevice.
  vkGetPhysicalDeviceFeatures2(device, &features_);
  valid_ = true;
}

bool Check(VkResult result, const char *operation) {
  if (result == VK_SUCCESS)
    return true;
  ReportError(result, operation);
  return false;
}

DeviceFeatures::operator bool() const noexcept {
  return valid_;
}

const VkPhysicalDeviceFeatures2 &DeviceFeatures::Features() const noexcept {
  return features_;
}

const std::vector<const char *> &DeviceFeatures::Extensions() const noexcept {
  return extensions_;
}

bool DeviceFeatures::RayTracingPipeline() const {
  return ray_pipeline_.rayTracingPipeline == VK_TRUE;
}

bool DeviceFeatures::ScalarBlockLayout() const {
  return v12_.scalarBlockLayout == VK_TRUE;
}

bool DeviceFeatures::TimelineSemaphore() const {
  return v12_.timelineSemaphore == VK_TRUE;
}

bool DeviceFeatures::ExternalSemaphore() const {
  return external_semaphore_;
}

bool DeviceFeatures::ExternalMemory() const {
  return external_memory_;
}

bool DeviceFeatures::DynamicRendering() const {
#ifdef VK_VERSION_1_3
  if (v13_.dynamicRendering)
    return true;
#endif
  return dynamic_rendering_.dynamicRendering == VK_TRUE;
}

bool DeviceFeatures::RayQuery() const {
  return ray_query_.rayQuery == VK_TRUE;
}

}  // namespace grassland::rhi::backend::vulkan
