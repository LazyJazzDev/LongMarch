#include "scene.h"

#include <array>
#include <cmath>

namespace rhi_dimensions_demo {
using namespace grassland::rhi;

namespace {
#include "shaders/dimensions.slang.h"

constexpr uint32_t size = 128;
using Pixel = std::array<uint8_t, 4>;
constexpr Pixel palette[] = {{245, 89, 93, 255},  {255, 177, 62, 255}, {247, 218, 74, 255},
                             {35, 212, 172, 255}, {68, 147, 243, 255}, {175, 98, 255, 255}};

// The same six plates make the different meanings of the third coordinate visible.
void MakePlate(uint32_t slice, std::array<Pixel, size * size> &pixels) {
  for (uint32_t y = 0; y < size; ++y)
    for (uint32_t x = 0; x < size; ++x) {
      const float u = (x + 0.5f) / size - 0.5f, v = (y + 0.5f) / size - 0.5f;
      const float angle = std::atan2(v, u);
      const float radius = std::sqrt(u * u + v * v) * (1 + 0.13f * std::sin((slice + 3) * angle));
      const float gain = radius < 0.1f ? 1 : 0.66f + 0.34f * std::cos(radius * 55);
      auto &pixel = pixels[y * size + x];
      pixel = palette[slice];
      for (int channel = 0; channel < 3; ++channel)
        pixel[channel] = static_cast<uint8_t>(pixel[channel] * gain);
    }
}
}  // namespace

bool Scene::Initialize(IDevice *device, ImageFormat format) {
  std::string source(reinterpret_cast<const char *>(shaders_dimensions_slang), shaders_dimensions_slang_len);
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  if (!vs || !ps)
    return false;
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {format};
  desc.pipeline_layout.groups = {{{{0, BINDING_TEXTURECUBE, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {1, BINDING_TEXTURE2DARRAY, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {2, BINDING_TEXTURE3D, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {3, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT},
                                   {4, BINDING_UNIFORM_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  program_ = device->CreateProgram(desc);
  group_ = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  animation_ = device->CreateBuffer({256});
  SamplerDesc sampling{SAMPLER_FILTER_LINEAR, SAMPLER_ADDRESS_CLAMP_TO_EDGE, SAMPLER_ADDRESS_CLAMP_TO_EDGE};
  ObjPtr<ISampler> sampler = device->CreateSampler(sampling);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  if (!program_ || !group_ || !animation_ || !sampler || !queue || !group_->BindResource(3, sampler.Get()) ||
      !group_->BindResource(4, animation_.Get()))
    return false;
  ObjPtr<ICommandContext> upload = queue->CreateCommandContext();
  if (!upload)
    return false;
  ObjPtr<IImage> layers = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, size, size, 6});
  ObjPtr<IImage> volume = device->CreateImage({IMAGE_TYPE_3D, IMAGE_FORMAT_R8G8B8A8_UNORM, size, size, 6});
  if (!layers || !volume)
    return false;
  // Two interpretations of the same six layers. The group retains the views
  // and each view retains its image after these local handles go out of scope.
  ObjPtr<IImageView> cube = device->CreateImageView(layers.Get(), {IMAGE_VIEW_TYPE_CUBE});
  ObjPtr<IImageView> array = device->CreateImageView(layers.Get(), {IMAGE_VIEW_TYPE_2D_ARRAY});
  ObjPtr<IImageView> texture = device->CreateImageView(volume.Get(), {IMAGE_VIEW_TYPE_3D});
  if (!cube || !array || !texture || !group_->BindResource(0, cube.Get()) || !group_->BindResource(1, array.Get()) ||
      !group_->BindResource(2, texture.Get()))
    return false;
  std::array<Pixel, size * size> pixels;
  for (uint32_t slice = 0; slice < 6; ++slice) {
    MakePlate(slice, pixels);
    if (!upload->CmdUploadImage(layers.Get(), pixels.data(), size * sizeof(Pixel), 0, slice) ||
        !upload->CmdUploadImage(volume.Get(), pixels.data(), size * sizeof(Pixel), 0, slice))
      return false;
  }
  ObjPtr<ISubmissionToken> submitted = upload->Submit();
  return bool(submitted);
}

bool Scene::Draw(ICommandContext *commands, IImage *frame, float seconds) {
  const auto &extent = frame->GetDesc();
  const float animation[4] = {seconds, float(extent.width) / (3 * extent.height), 0, 0};
  return commands->CmdUploadBuffer(animation_.Get(), 0, animation, sizeof(animation)) &&
         commands->CmdBindProgram(program_.Get()) && commands->CmdBindGroup(0, group_.Get()) &&
         commands->CmdBeginRendering({{{frame, ATTACHMENT_LOAD_OP_DISCARD}}}) &&
         commands->CmdSetViewport({0, 0, float(extent.width), float(extent.height), 0, 1}) &&
         commands->CmdSetScissor({0, 0, extent.width, extent.height}) && commands->CmdDraw(3) &&
         commands->CmdEndRendering();
}
}  // namespace rhi_dimensions_demo
