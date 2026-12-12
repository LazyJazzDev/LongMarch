#include <chrono>
#include <iostream>
#include <thread>

#include "imgui.h"
#include "scene.h"

int RunDimensions(grassland::rhi::IDevice *device) {
  using namespace grassland::rhi;
  ObjPtr<IWindow> window = device->CreateGLFWWindow({1350, 560, "RHI dimensions - Space: pause; Escape: close"});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  if (!window || !queue || !window->EnableImGui())
    return 1;
  rhi_dimensions_demo::Scene scene;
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
          const char *titles[] = {"TextureCube  /  reflection", "Texture2DArray  /  discrete",
                                  "Texture3D  /  continuous"};
          for (int col = 0; col < 3; ++col) {
            const float x = (col + 0.5f) * size.x / 3;
            const auto text = ImGui::CalcTextSize(titles[col]);
            draw->AddText({x - text.x / 2, 18}, IM_COL32(235, 240, 255, 255), titles[col]);
          }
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
    if (!commands || !scene.Draw(commands.Get(), frame.Get(), seconds) || !commands->CmdPresent(window.Get()))
      return 1;
    ObjPtr<ISubmissionToken> done = commands->Submit();
    if (!done)
      return 1;
  }
  return 0;
}
