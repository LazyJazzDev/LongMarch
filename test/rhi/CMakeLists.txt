add_executable(test_rhi rasterizer_test.cpp format_test.cpp download_test.cpp core_test.cpp rhi_test.cpp object_ptr_test.cpp obj_ptr_test.cpp raw_api_test.cpp window_test.cpp program_test.cpp buffer_test.cpp image_test.cpp descriptor_pool_test.cpp ray_tracing_test.cpp)
target_link_libraries(test_rhi PRIVATE grassland_rhi GTest::gtest_main)
target_sources(test_rhi PRIVATE timeline_test.cpp query_interface_test.cpp)
target_sources(test_rhi PRIVATE mip_test.cpp image_state_test.cpp resource_state_test.cpp shader_cache_test.cpp)
include(GoogleTest)
gtest_discover_tests(test_rhi)

if (LONGMARCH_VULKAN_ENABLED)
    target_sources(test_rhi PRIVATE vulkan_enumeration_test.cpp vulkan_timeline_test.cpp)
    target_include_directories(test_rhi PRIVATE ${Vulkan_INCLUDE_DIRS})
endif ()

if (LONGMARCH_METAL_ENABLED)
    add_executable(test_rhi_metal_allocation metal_allocation_test.cpp)
    target_link_libraries(test_rhi_metal_allocation PRIVATE grassland_rhi GTest::gtest_main)
    target_include_directories(test_rhi_metal_allocation PRIVATE ${LONGMARCH_METAL_CPP_DIR})
    gtest_discover_tests(test_rhi_metal_allocation)
    target_sources(test_rhi PRIVATE metal_test.cpp metal_hdr_test.mm)
    target_include_directories(test_rhi PRIVATE ${LONGMARCH_METAL_CPP_DIR})
endif ()

if (APPLE)
    target_sources(test_rhi PRIVATE cocoa_hdr_test.mm cocoa_gesture_test.mm)
    target_link_libraries(test_rhi PRIVATE "-framework Cocoa")
endif ()

# CUDA buffer and graphics/CUDA timeline interoperability validation.
if (LONGMARCH_CUDA_RUNTIME)
    add_executable(test_rhi_cuda_timeline cuda_timeline_test.cpp)
    target_link_libraries(test_rhi_cuda_timeline PRIVATE grassland_rhi CUDA::cudart_static GTest::gtest_main)
    gtest_discover_tests(test_rhi_cuda_timeline)
    add_executable(test_rhi_cuda_buffer cuda_buffer_test.cpp)
    target_link_libraries(test_rhi_cuda_buffer PRIVATE grassland_rhi CUDA::cudart_static GTest::gtest_main)
    if (LONGMARCH_CUDA_ENABLED)
        target_compile_definitions(test_rhi_cuda_timeline PRIVATE LONGMARCH_CUDA_ENABLED)
        target_sources(test_rhi_cuda_timeline PRIVATE cuda_buffer_kernel.cu ${PROJECT_SOURCE_DIR}/demo/rhi_hello/modules/nbody/cuda_simulation.cu)
    endif ()
    gtest_discover_tests(test_rhi_cuda_buffer)
endif ()

# Exercise the exact mip demo renderer without requiring a desktop session.
target_sources(test_rhi PRIVATE
    ${PROJECT_SOURCE_DIR}/demo/rhi_hello/modules/mip/scene.cpp
    ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/mip/shaders/mip.slang.h)
target_include_directories(test_rhi PRIVATE ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/mip)

add_dependencies(test_rhi rhi_mip_shader_header)

target_sources(test_rhi PRIVATE pcf_test.cpp
    ${PROJECT_SOURCE_DIR}/demo/rhi_hello/modules/pcf/scene.cpp
    ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/pcf/shaders/pcf_shader.slang.h)
target_include_directories(test_rhi PRIVATE ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/pcf)
add_dependencies(test_rhi rhi_pcf_shader_header)

target_sources(test_rhi PRIVATE
    ${PROJECT_SOURCE_DIR}/demo/rhi_hello/modules/dimensions/scene.cpp
    ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/dimensions/shaders/dimensions.slang.h)
target_include_directories(test_rhi PRIVATE ${PROJECT_BINARY_DIR}/demo/rhi_hello/modules/dimensions)
add_dependencies(test_rhi rhi_dimensions_shader_header)
