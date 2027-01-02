"""Check device selection and native, KHR and fallback rendering on a Vulkan GPU.

Requires the Vulkan SDK API-dump, validation and Profiles layers.
Requires dynamic rendering and both RHI draw features. No desktop is required.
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


DRAW_FEATURES = {
    "drawIndirectFirstInstance": "VkPhysicalDeviceFeatures",
    "shaderDrawParameters": "VkPhysicalDeviceVulkan11Features",
}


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
        if mode in DRAW_FEATURES:
            features = {DRAW_FEATURES[mode]: {mode: False}}
            if mode == "shaderDrawParameters":
                settings.append("khronos_profiles.exclude_device_extensions = VK_KHR_shader_draw_parameters")
        else:
            features = {"VkPhysicalDeviceDynamicRenderingFeatures": {"dynamicRendering": mode == "khr"}}
        profile = {
            "$schema": "https://schema.khronos.org/vulkan/profiles-0.8.2-312.json#",
            "capabilities": {"rendering": {"features": features}},
            "profiles": {
                "VP_LONGMARCH_rendering": {
                    "version": 1,
                    "api-version": "1.2.0",
                    "label": "RHI rendering regression",
                    "description": "Constrain Vulkan features on real hardware",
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
    if mode in DRAW_FEATURES:
        tests = "RhiEnumeration.RequiresBothDrawFeatures"
    else:
        tests = (
            "Backends/RhiRasterizer.WindingCullAndViewportAgreeWithGraphicsConvention/*"
            ":Backends/RhiPCF.LateBindingSamplesPreviousDepthAndPreservesUntouchedMip/*"
            ":Backends/RhiIndirect.ComputeGeneratesBothDraws/*"
            ":Backends/RhiIndirect.AssistDrawsRetainCpuRecordsAndApplyFirstInstance/*"
        )
    result = subprocess.run(
        [str(executable), f"--gtest_filter={tests}"],
        env=env, capture_output=True, timeout=120,
    )
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")
    if result.returncode or re.search(r"Validation Error|VUID-|SYNC-HAZARD|PROFILES ERROR", output):
        raise RuntimeError(f"{executable.name}/{mode}: execution or validation failed\n{output}")
    if mode in DRAW_FEATURES:
        # The mask applies to every adapter, including machines with multiple GPUs.
        if "No physical device satisfies" not in output or f"requires {mode} support" not in output:
            raise RuntimeError(f"{executable.name}: expected all adapters to lack {mode}\n{output}")
        if "vkEnumeratePhysicalDevices(" not in output or "vkCreateDevice(" in output:
            raise RuntimeError(f"{executable.name}: missing {mode} was not rejected before vkCreateDevice\n{output}")
        print(f"{executable.name}: rejected device without {mode}", flush=True)
        return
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
    for command in ("vkCmdDispatchIndirect(", "vkCmdDrawIndirect(", "vkCmdDrawIndexedIndirect("):
        if command not in output:
            raise RuntimeError(f"{executable.name}/{mode}: missing {command} call")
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
        for mode in ("core", "khr", "fallback", *DRAW_FEATURES):
            with tempfile.TemporaryDirectory(prefix="longmarch-rendering-") as temporary:
                check_path(executable.resolve(), mode, Path(temporary))
