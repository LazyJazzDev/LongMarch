"""Exercise native, KHR and fallback rendering on a dynamic-rendering-capable GPU.

Requires the Vulkan SDK API-dump, validation and Profiles layers.
Runs existing offscreen rasterizer tests; no desktop is required.
Usage: python test_vulkan_rendering_paths.py <test_rhi>
Profiles only constrain capabilities; the real driver still executes the commands.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check_path(executable, mode, directory):
    settings = [
        "khronos_validation.validate_sync = true",
        "khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG",
        "khronos_validation.report_flags = error,warn",
        "khronos_validation.log_filename = stdout",
        "lunarg_api_dump.detailed = false",
        "lunarg_api_dump.file = false",
    ]
    layers = ["VK_LAYER_LUNARG_api_dump", "VK_LAYER_KHRONOS_validation"]
    if mode != "core":
        profile = {
            "$schema": "https://schema.khronos.org/vulkan/profiles-0.8.2-312.json#",
            "capabilities": {
                "rendering": {
                    "features": {
                        "VkPhysicalDeviceDynamicRenderingFeatures": {
                            "dynamicRendering": mode == "khr"
                        }
                    }
                }
            },
            "profiles": {
                "VP_LONGMARCH_rendering": {
                    "version": 1,
                    "api-version": "1.2.0",
                    "label": "RHI rendering regression",
                    "description": "Constrain dynamic rendering on real hardware",
                    "capabilities": ["rendering"],
                }
            },
        }
        (directory / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
        settings += [
            f"khronos_profiles.profile_dirs = {directory.as_posix()}",
            "khronos_profiles.profile_name = VP_LONGMARCH_rendering",
            "khronos_profiles.simulate_capabilities = SIMULATE_API_VERSION_BIT,SIMULATE_FEATURES_BIT",
            "khronos_profiles.default_feature_values = DEFAULT_FEATURE_VALUES_DEVICE",
        ]
        layers.append("VK_LAYER_KHRONOS_profiles")
    (directory / "vk_layer_settings.txt").write_text("\n".join(settings), encoding="utf-8")
    env = os.environ.copy()
    env["VK_INSTANCE_LAYERS"] = os.pathsep.join(layers)
    env["VK_LAYER_SETTINGS_PATH"] = str(directory)
    env.pop("LONGMARCH_RHI_WINDOW_TESTS", None)
    retirement = "RhiVulkanImageView.RetiresOnlyDependentFramebuffers"
    implicit = "RhiVulkanImageView.ReusesImplicitLayersWithinRecording"
    fragmented = "Backends/RhiMip.DimensionsComputeInitializesFragmentedArrayInPlace"
    result = subprocess.run(
        [str(executable), "--gtest_filter=Backends/RhiRasterizer.WindingCullAndViewportAgreeWithGraphicsConvention/*"
         ":Backends/RhiPCF.LateBindingSamplesPreviousDepthAndPreservesUntouchedMip/*"
         ":Backends/RhiImage.ExplicitView*/*:RhiVulkanImageView.SubmissionRetainsSelectedAttachment"
         ":RhiVulkanImageView.BindingVersionsOwnDefaultAndMipViews"
         ":Backends/RhiPCF.BindsNonOverlappingDepthMipBeforeAndDuringRendering/*"
         ":Backends/RhiMip.DimensionsDrawCapturesCubeArrayFaceRange/*"
         ":Backends/RhiMip.DimensionsDrawToSelectedMipAndLayers/*"
         ":Backends/RhiMip.DimensionsClearUntouchedMipAfterLateBinding/*"
         f":Backends/RhiMip.DimensionsValidateAttachmentAndClearRanges/*:{retirement}:{implicit}:{fragmented}/*"],
        env=env, capture_output=True, timeout=120,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")
    if result.returncode or re.search(r"Validation Error|VUID-|SYNC-HAZARD|PROFILES ERROR", output):
        raise RuntimeError(f"{executable.name}/{mode}: execution or validation failed\n{output}")
    commands = {
        "core": ("vkCmdBeginRendering(", "vkCmdEndRendering("),
        "khr": ("vkCmdBeginRenderingKHR(", "vkCmdEndRenderingKHR("),
        "fallback": ("vkCmdBeginRenderPass(", "vkCmdEndRenderPass("),
    }
    for path, (begin, end) in commands.items():
        count = output.count(begin)
        if output.count(end) != count or (count > 0) != (path == mode):
            raise RuntimeError(f"{executable.name}/{mode}: unexpected {path} begin/end counts\n{output}")
    for command in ("vkCreateRenderPass(", "vkCreateFramebuffer("):
        if bool(output.count(command)) != (mode == "fallback"):
            raise RuntimeError(f"{executable.name}/{mode}: unexpected {command} usage\n{output}")
    # Disjoint array uploads need no intervening barriers. The final copy
    # overwrites one of those layers and must be ordered after its first write.
    copies = [run.split("[       OK ]", 1)[0].split("vkCmdCopyBufferToImage(")
              for run in output.split(f"[ RUN      ] {fragmented}/")[1:]]
    vulkan_copies = [parts for parts in copies if len(parts) > 1]
    if len(vulkan_copies) != 1 or len(vulkan_copies[0]) != 1026:
        raise RuntimeError("Expected 1024 layer uploads and one overwrite")
    gaps = vulkan_copies[0][1:-1]
    if any("vkCmdPipelineBarrier(" in gap for gap in gaps[:-1]) or "vkCmdPipelineBarrier(" not in gaps[-1]:
        raise RuntimeError("Expected only the overlapping upload to require a barrier")
    trace = output.split(f"[ RUN      ] {implicit}", 1)[-1].split(f"[       OK ] {implicit}", 1)[0]
    # Two implicit layer views per recording, independent of pass count. The image owns no views.
    if trace.count("vkCreateImageView(") != 4 or trace.count("vkDestroyImageView(") != 4:
        raise RuntimeError(f"Unexpected implicit layer view lifetime\n{trace}")
    if mode == "fallback":
        if trace.count("vkCreateFramebuffer(") != 4 or trace.count("vkDestroyFramebuffer(") != 4:
            raise RuntimeError(f"Unexpected implicit layer framebuffer lifetime\n{trace}")
        trace = output.split(f"[ RUN      ] {retirement}", 1)[-1].split(f"[       OK ] {retirement}", 1)[0]
        # Retire the unused view, each slice, shared depth, and two remaining colors.
        destroyed = [batch.count("vkDestroyFramebuffer(") for batch in trace.split("vkDestroyImageView(")]
        if trace.count("vkCreateFramebuffer(") != 4 or destroyed != [0, 2, 1, 1, 0, 0, 0]:
            raise RuntimeError(f"Unexpected framebuffer reuse or retirement order: {destroyed}\n{trace}")
    ownership = "RhiVulkanImageView.BindingVersionsOwnDefaultAndMipViews"
    trace = output.split(f"[ RUN      ] {ownership}", 1)[-1].split(f"[       OK ] {ownership}", 1)[0]
    # Two independent full views, two single-level views and one intermediate range.
    # Reusing the explicit full view across binding groups does not create another native view.
    if trace.count("vkCreateImageView(") != 5 or trace.count("vkDestroyImageView(") != 5:
        raise RuntimeError(f"Unexpected number of shader views\n{trace}")
    for command in ("vkCreateSwapchainKHR(", "vkAcquireNextImageKHR(", "vkQueuePresentKHR(",
                    "vkCreateWin32SurfaceKHR(", "vkCreateXlibSurfaceKHR(", "vkCreateXcbSurfaceKHR(",
                    "vkCreateWaylandSurfaceKHR(", "vkCreateMetalSurfaceEXT("):
        if command in output:
            raise RuntimeError(f"Offscreen rendering used {command}")
    print(f"{executable.name}/{mode}: passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", nargs="+", type=Path)
    args = parser.parse_args()
    for executable in args.executables:
        for mode in ("core", "khr", "fallback"):
            with tempfile.TemporaryDirectory(prefix="longmarch-rendering-") as temporary:
                check_path(executable.resolve(), mode, Path(temporary))
