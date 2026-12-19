#include <chrono>
#include <thread>

#include "imgui.h"
#include "scene.h"

int RunIndirect(grassland::rhi::IDevice *device) {
  using namespace grassland::rhi;
  ObjPtr<IWindow> window = device->CreateGLFWWindow({960, 720, "RHI DispatchIndirect - Space: pause; Escape: close"});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  if (!window || !queue || !window->EnableImGui())
    return 1;
  rhi_indirect_demo::Scene scene;
  {
    ObjPtr<IImage> frame = window->GetNextImage();
    if (!frame || !scene.Initialize(device, frame->GetDesc().format))
      return 1;
  }
  bool paused = false;
  window->KeyEvent().RegisterCallback([&](int key, int, int action, int) {
    if (action != GLFW_PRESS)
      return;
    if (key == GLFW_KEY_ESCAPE)
      glfwSetWindowShouldClose(window->GLFWWindow(), GLFW_TRUE);
    if (key == GLFW_KEY_SPACE)
      paused = !paused;
  });
  auto previous = std::chrono::steady_clock::now();
  float seconds = 0;
  while (true) {
    if (!PollEvents())
      return 1;
    if (window->ShouldClose())
      break;
    auto now = std::chrono::steady_clock::now();
    if (!paused)
      seconds += std::chrono::duration<float>(now - previous).count();
    previous = now;
    if (!window->UpdateImGui([&] {
          auto *draw = ImGui::GetBackgroundDrawList();
          const auto size = ImGui::GetIO().DisplaySize;
          const char *titles[] = {"DrawIndirect", "DrawIndexedIndirect"};
          for (int col = 0; col < 2; ++col) {
            const float x = (0.3f + 0.4f * col) * size.x;
            const auto text = ImGui::CalcTextSize(titles[col]);
            draw->AddText({x - text.x / 2, 18}, IM_COL32(235, 240, 255, 255), titles[col]);
          }
          draw->AddText({18, size.y - 30}, IM_COL32(165, 180, 205, 255),
                        "DispatchIndirect: 2 groups generate 2 draw records | Space: pause/resume | Escape: close");
        }))
      return 1;
    if (window->IsSwapChainInvalid() && !window->RebuildSwapChain())
      return 1;
    ObjPtr<IImage> frame = window->GetNextImage();
    if (!frame) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    const uint32_t step = uint32_t(seconds * 4) % 14;
    if (!commands || !scene.Draw(commands.Get(), frame.Get(), step <= 7 ? step + 1 : 15 - step) ||
        !commands->CmdPresent(window.Get()))
      return 1;
    ObjPtr<ISubmissionToken> done = commands->Submit();
    if (!done)
      return 1;
  }
  return 0;
}
