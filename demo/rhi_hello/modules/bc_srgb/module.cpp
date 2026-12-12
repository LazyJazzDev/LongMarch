#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

#include "grassland/rhi/rhi.h"
#include "imgui.h"

namespace {
#include "shaders/bc_srgb.slang.h"

using namespace grassland::rhi;
constexpr uint32_t side = 512;

struct Panel {
  ImageFormat format;
  const char *label;
};

constexpr Panel panels[] = {
    {IMAGE_FORMAT_BC1_UNORM, "BC1   /   UNORM"},
    {IMAGE_FORMAT_BC1_SRGB, "BC1   /   sRGB   -   same bytes"},
    {IMAGE_FORMAT_BC2_SRGB, "BC2   /   sRGB + 4-bit alpha"},
    {IMAGE_FORMAT_BC3_SRGB, "BC3   /   sRGB + 8-bit endpoint"},
    {IMAGE_FORMAT_BC4_UNORM, "BC4   /   red"},
    {IMAGE_FORMAT_BC5_UNORM, "BC5   /   red + green"},
    {IMAGE_FORMAT_BC6H_UFLOAT, "BC6H   /   unsigned float"},
    {IMAGE_FORMAT_BC7_SRGB, "BC7   /   sRGB"},
};

// A procedural sunset. One sample per 4x4 block keeps the block layouts
// visible and lets us write valid blocks without shipping an encoder.
struct Color {
  uint8_t r, g, b, a;
};

Color Sunset(float x, float y) {
  const float dx = x - .63f, dy = y - .41f;
  Color c{uint8_t(57 + 190 * y), uint8_t(47 + 92 * y), uint8_t(128 - 27 * y), uint8_t(64 + 191 * x)};
  if (dx * dx + dy * dy < .032f)
    c = {255, 218, 130, c.a};
  if (y > .58f + .07f * std::sin(x * 10) + .025f * std::sin(x * 26))
    c = {91, 56, 115, c.a};
  if (y > .68f - .06f * std::cos(x * 9))
    c = {41, 42, 85, c.a};
  if (y > .74f) {
    const float wave = std::sin(y * 166 + x * 6);
    c = {uint8_t(42 + 10 * wave), uint8_t(88 + 24 * wave), uint8_t(131 + 19 * wave), c.a};
    if (std::abs(dx + .04f * wave) < .05f + .25f * (y - .74f) && wave > -.3f)
      c = {250, 160, 104, c.a};
  }
  return c;
}

// Endpoint zero alone determines the color because every selector is zero.
void WriteBlock(ImageFormat format, Color c, uint8_t *block) {
  auto bits = [&](unsigned offset, unsigned count, unsigned value) {
    for (unsigned i = 0; i < count; ++i)
      block[(offset + i) / 8] |= ((value >> i) & 1u) << ((offset + i) % 8);
  };
  switch (format) {
    case IMAGE_FORMAT_BC4_UNORM:
    case IMAGE_FORMAT_BC5_UNORM:
      block[0] = c.r;
      if (format == IMAGE_FORMAT_BC5_UNORM)
        block[8] = c.g;
      return;
    case IMAGE_FORMAT_BC6H_UFLOAT:
      // Mode 11 stores explicit 10-bit endpoints. Approximate the sRGB
      // palette in linear light, then quantize the positive half-float bits.
      bits(0, 5, 3);
      for (unsigned i = 0; i < 3; ++i) {
        const uint8_t rgb[] = {c.r, c.g, c.b};
        const float linear = std::pow((rgb[i] / 255.f + .055f) / 1.055f, 2.4f);
        int exponent;
        const float fraction = std::frexp(linear, &exponent);
        const float half = (exponent + 14 + (fraction * 2 - 1)) * 1024;
        bits(5 + 10 * i, 10, unsigned(half / 31));
      }
      return;
    case IMAGE_FORMAT_BC7_SRGB:
      // Mode 6: R0 R1 G0 G1 B0 B1 A0 A1, then two shared endpoint p-bits.
      bits(0, 7, 64);
      bits(7, 7, c.r >> 1);
      bits(21, 7, c.g >> 1);
      bits(35, 7, c.b >> 1);
      bits(49, 7, 127);
      bits(63, 1, 1);
      return;
    case IMAGE_FORMAT_BC2_SRGB:
      for (int i = 0; i < 8; ++i)
        block[i] = (c.a >> 4) * 17;
      block += 8;
      break;
    case IMAGE_FORMAT_BC3_SRGB:
      block[0] = c.a;
      block += 8;
      break;
    default:
      break;
  }
  const uint16_t rgb565 = ((c.r >> 3) << 11) | ((c.g >> 2) << 5) | (c.b >> 3);
  block[0] = uint8_t(rgb565);
  block[1] = uint8_t(rgb565 >> 8);
}

bool Upload(ICommandContext *commands, IImage *image) {
  const auto format = image->GetDesc().format;
  const auto pitch = ImageRowBytes(format, side);
  const auto block = ImageFormatBlock(format);
  const auto rows = ImageRowCount(format, side);
  std::vector<uint8_t> data(pitch * rows);
  for (uint32_t y = 0; y < rows; ++y)
    for (uint32_t x = 0; x < side / block.width; ++x)
      WriteBlock(format, Sunset((x + .5f) / rows, (y + .5f) / rows), data.data() + y * pitch + x * block.bytes);
  return commands->CmdUploadImage(image, data.data(), pitch);
}

void Labels() {
  auto *draw = ImGui::GetBackgroundDrawList();
  const auto size = ImGui::GetIO().DisplaySize;
  for (unsigned i = 0; i < std::size(panels); ++i) {
    const float x = (i % 4 + .5f) * size.x / 4;
    const float y = (i / 4 + .06f) * size.y / 2;
    const auto text = ImGui::CalcTextSize(panels[i].label);
    draw->AddText({x - text.x / 2, y - text.y / 2}, IM_COL32(225, 233, 248, 255), panels[i].label);
  }
}
}  // namespace

int RunBCSRGB(grassland::rhi::IDevice *device) {
  using namespace grassland::rhi;
  for (const auto &panel : panels) {
    if (!device->GetPhysicalDevice().format_features[panel.format].sampled) {
      std::cerr << "Sampling unavailable for " << ImageFormatName(panel.format) << "\n";
      return 1;
    }
  }
  ObjPtr<IWindow> window = device->CreateGLFWWindow({1280, 720, "RHI BC textures and sRGB - Escape: close"});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  if (!window || !queue || !window->EnableImGui())
    return 1;
  std::string source(reinterpret_cast<const char *>(shaders_bc_srgb_slang), shaders_bc_srgb_slang_len);
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  if (!vs || !ps)
    return 1;
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {
      {{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}, {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  {
    ObjPtr<IImage> frame = window->GetNextImage();
    if (!frame)
      return 1;
    desc.color_formats = {frame->GetDesc().format};
  }
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  std::array<ObjPtr<IBindingGroup>, std::size(panels)> groups;
  {
    ObjPtr<ICommandContext> upload = queue->CreateCommandContext();
    if (!program || !sampler || !upload)
      return 1;
    for (size_t i = 0; i < groups.size(); ++i) {
      ObjPtr<IImage> image = device->CreateImage({side, side, panels[i].format});
      groups[i] = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
      if (!image || !groups[i] || !Upload(upload.Get(), image.Get()) || !groups[i]->BindResource(0, image.Get()) ||
          !groups[i]->BindResource(1, sampler.Get()))
        return 1;
    }
    ObjPtr<ISubmissionToken> done = upload->Submit();
    if (!done || !done->WaitHost())
      return 1;
  }
  window->KeyEvent().RegisterCallback([&](int key, int, int action, int) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
      glfwSetWindowShouldClose(window->GLFWWindow(), GLFW_TRUE);
  });
  while (true) {
    if (!PollEvents())
      return 1;
    if (window->ShouldClose())
      return 0;
    if (!window->UpdateImGui(Labels) || (window->IsSwapChainInvalid() && !window->RebuildSwapChain()))
      return 1;
    ObjPtr<IImage> frame = window->GetNextImage();
    if (!frame) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    const auto extent = frame->GetDesc();
    ObjPtr<ICommandContext> cmd = queue->CreateCommandContext();
    if (!cmd || !cmd->CmdBindProgram(program.Get()) || !cmd->CmdBindGroup(0, groups[0].Get()) ||
        !cmd->CmdBeginRendering(
            {{{frame.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {.055f, .07f, .115f, 1}}}}))
      return 1;
    const float w = extent.width / 4.f, h = extent.height / 2.f;
    for (unsigned i = 0; i < groups.size(); ++i) {
      // Snap each panel to device pixels and clip the oversized triangle.
      const uint32_t x = uint32_t((i % 4 + .025f) * w), y = uint32_t((i / 4 + .12f) * h);
      const uint32_t width = uint32_t(.95f * w), height = uint32_t(.85f * h);
      if (!width || !height)
        continue;
      if (!cmd->CmdBindGroup(0, groups[i].Get()) ||
          !cmd->CmdSetViewport({float(x), float(y), float(width), float(height)}) ||
          !cmd->CmdSetScissor({int32_t(x), int32_t(y), width, height}) || !cmd->CmdDraw(3))
        return 1;
    }
    if (!cmd->CmdEndRendering() || !cmd->CmdPresent(window.Get()))
      return 1;
    ObjPtr<ISubmissionToken> done = cmd->Submit();
    if (!done)
      return 1;
  }
}
