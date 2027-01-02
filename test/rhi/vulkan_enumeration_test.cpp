#include <gtest/gtest.h>

#include "grassland/rhi/backend/vulkan/vulkan_util.h"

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
