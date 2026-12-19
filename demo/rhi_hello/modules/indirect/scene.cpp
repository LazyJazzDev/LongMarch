#include "scene.h"

namespace rhi_indirect_demo {
using namespace grassland::rhi;

namespace {
#include "shaders/bars.slang.h"
#include "shaders/generate.slang.h"
}  // namespace

bool Scene::Initialize(IDevice *device, ImageFormat format) {
  const std::string bars(reinterpret_cast<const char *>(shaders_bars_slang), shaders_bars_slang_len);
  const std::string generate(reinterpret_cast<const char *>(shaders_generate_slang), shaders_generate_slang_len);
  ObjPtr<IShader> vs = device->CreateShaderFromSource(bars, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(bars, "PSMain", SHADER_STAGE_FRAGMENT);
  ObjPtr<IShader> cs = device->CreateShaderFromSource(generate, "Generate", SHADER_STAGE_COMPUTE);
  if (!vs || !ps || !cs)
    return false;
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.vertex_bindings = {{2 * sizeof(float), false}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT2, 0}};
  desc.color_formats = {format};
  draw_ = device->CreateProgram(desc);
  BindingLayoutDesc layout{{{0, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 4}}};
  generate_ = device->CreateComputeProgram({cs.Get(), {{layout}}});
  group_ = device->CreateBindingGroup(layout);

  // Exercise nonzero firstVertex and firstIndex plus a negative base vertex.
  const float vertices[][2] = {{0, 0},         {-0.4f, 0.08f},  {-0.68f, -0.08f}, {-0.12f, -0.08f},
                               {0.12f, 0.08f}, {0.12f, -0.08f}, {0.68f, -0.08f},  {0.68f, 0.08f}};
  const uint32_t indices[] = {0, 0, 5, 6, 7, 5, 7, 8};
  const DispatchIndirectArgs dispatch{2};
  vertices_ = device->CreateBuffer({sizeof(vertices)});
  indices_ = device->CreateBuffer({sizeof(indices)});
  dispatch_args_ = device->CreateBuffer({sizeof(dispatch)});
  draw_args_ = device->CreateBuffer({sizeof(uint32_t) + sizeof(DrawIndirectArgs) + sizeof(DrawIndexedIndirectArgs)});
  if (!draw_ || !generate_ || !group_ || !vertices_ || !indices_ || !dispatch_args_ || !draw_args_ ||
      !group_->BindResource(0, draw_args_.Get()))
    return false;
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  if (!queue)
    return false;
  ObjPtr<ICommandContext> upload = queue->CreateCommandContext();
  if (!upload || !upload->CmdUploadBuffer(vertices_.Get(), 0, vertices, sizeof(vertices)) ||
      !upload->CmdUploadBuffer(indices_.Get(), 0, indices, sizeof(indices)) ||
      !upload->CmdUploadBuffer(dispatch_args_.Get(), 0, &dispatch, sizeof(dispatch)))
    return false;
  ObjPtr<ISubmissionToken> done = upload->Submit();
  return bool(done);
}

bool Scene::Draw(ICommandContext *commands, IImage *target, uint32_t left_count) {
  if (left_count < 1 || left_count > 8 ||
      !commands->CmdUploadBuffer(draw_args_.Get(), 0, &left_count, sizeof(left_count)) ||
      !commands->CmdBindComputeProgram(generate_.Get()) || !commands->CmdBindGroup(0, group_.Get()) ||
      !commands->CmdDispatchIndirect(dispatch_args_.Get()))
    return false;
  const auto extent = target->GetDesc();
  return commands->CmdBindProgram(draw_.Get()) &&
         commands->CmdBeginRendering(
             {{{target, ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0.035f, 0.055f, 0.11f, 1}}}}) &&
         commands->CmdBindVertexBuffer(0, vertices_.Get()) &&
         commands->CmdBindIndexBuffer(indices_.Get(), INDEX_FORMAT_UINT32, sizeof(uint32_t)) &&
         commands->CmdSetViewport({0, 0, float(extent.width), float(extent.height)}) &&
         commands->CmdSetScissor({0, 0, extent.width, extent.height}) &&
         commands->CmdDrawIndirect(draw_args_.Get(), sizeof(uint32_t)) &&
         commands->CmdDrawIndexedIndirect(draw_args_.Get(), sizeof(uint32_t) + sizeof(DrawIndirectArgs)) &&
         commands->CmdEndRendering();
}
}  // namespace rhi_indirect_demo
