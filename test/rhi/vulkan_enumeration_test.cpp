#include <gtest/gtest.h>

#include "grassland/rhi/backend/vulkan/vulkan_core.h"
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#include "grassland/rhi/backend/vulkan/vulkan_util.h"
#include "grassland/rhi/rhi.h"

namespace grassland::rhi::backend::vulkan {
namespace {

TEST(RhiVulkanDeathTest, NativeErrorsAreFatal) {
  EXPECT_DEATH_IF_SUPPORTED(Check(VK_ERROR_OUT_OF_DEVICE_MEMORY, "Allocate buffer"), "");
  EXPECT_DEATH_IF_SUPPORTED(Check(VK_ERROR_DEVICE_LOST, "Query timeline completion"), "");
  EXPECT_DEATH_IF_SUPPORTED(Check(VK_ERROR_FORMAT_NOT_SUPPORTED, "Create image"), "");
}

TEST(RhiVulkanDeathTest, EnumerationErrorsAreFatalAtEitherStep) {
  std::vector<uint32_t> values;
  auto fail_count = [](uint32_t *, uint32_t *) { return VK_ERROR_INITIALIZATION_FAILED; };
  auto fail_fetch = [](uint32_t *count, uint32_t *data) {
    if (!data) {
      *count = 2;
      return VK_SUCCESS;
    }
    data[0] = 42;
    return VK_ERROR_DEVICE_LOST;
  };
  EXPECT_DEATH_IF_SUPPORTED(EnumerateList(fail_count, values), "");
  EXPECT_DEATH_IF_SUPPORTED(EnumerateList(fail_fetch, values), "");

  int calls = 0;
  auto fail_retry = [&](uint32_t *count, uint32_t *data) {
    if (++calls == 3)
      return VK_ERROR_DEVICE_LOST;
    *count = 1;
    return data ? VK_INCOMPLETE : VK_SUCCESS;
  };
  EXPECT_DEATH_IF_SUPPORTED(EnumerateList(fail_retry, values), "");
}

TEST(RhiVulkanCheck, PositiveStatusIsNotCompletion) {
  EXPECT_TRUE(Check(VK_SUCCESS, "Completed"));
  EXPECT_FALSE(Check(VK_TIMEOUT, "Poll queue"));
  EXPECT_FALSE(Check(VK_NOT_READY, "Query compacted size"));
}

TEST(RhiEnumeration, RequiresBothDrawFeatures) {
  ObjPtr<ICore> core = rhi::CreateCore(BACKEND_API_VULKAN, {false});
  ASSERT_TRUE(core);
  auto native = QueryInterfacePtr<IVulkanCore>(core.Get());
  ASSERT_TRUE(native);
  std::vector<VkPhysicalDevice> devices;
  auto enumerate = [&](uint32_t *count, VkPhysicalDevice *data) {
    return vkEnumeratePhysicalDevices(native->Instance(), count, data);
  };
  ASSERT_TRUE(EnumerateList(enumerate, devices));
  std::vector<std::string> expected;
  for (auto device : devices) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_2)
      continue;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    vkGetPhysicalDeviceFeatures2(device, &features);
    if (!v12.timelineSemaphore)
      continue;
    if (features.features.drawIndirectFirstInstance && v11.shaderDrawParameters) {
      expected.emplace_back(properties.deviceName);
      continue;
    }
    // Bypass the filtered adapter list to exercise the device creation guard too.
    EXPECT_FALSE(ObjPtr<IDevice>(IVulkanDevice::CreateVulkanDevice({}, native.Get(), device, VK_API_VERSION_1_2)));
  }
  std::vector<std::string> actual;
  for (const auto &device : core->GetPhysicalDevices())
    actual.push_back(device.name);
  EXPECT_EQ(actual, expected);
  if (expected.empty())
    EXPECT_FALSE(ObjPtr<IDevice>(core->CreateDeviceByAutoSelection()));
}

TEST(RhiEnumeration, EmptySuccessClearsPreviousResults) {
  std::vector<uint32_t> values{123};
  EXPECT_TRUE(EnumerateList(
      [](uint32_t *count, uint32_t *) {
        *count = 0;
        return VK_SUCCESS;
      },
      values));
  EXPECT_TRUE(values.empty());
}

TEST(RhiEnumeration, IncompleteResultsAreRetried) {
  std::vector<uint32_t> values;
  int calls = 0;
  EXPECT_TRUE(EnumerateList(
      [&](uint32_t *count, uint32_t *data) {
        ++calls;
        if (!data) {
          *count = calls == 1 ? 1 : 2;
          return VK_SUCCESS;
        }
        data[0] = 7;
        if (calls == 2)
          return VK_INCOMPLETE;
        data[1] = 9;
        return VK_SUCCESS;
      },
      values));
  EXPECT_EQ(values, (std::vector<uint32_t>{7, 9}));
  EXPECT_EQ(calls, 4);
}

}  // namespace
}  // namespace grassland::rhi::backend::vulkan
