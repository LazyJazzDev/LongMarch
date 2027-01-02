#include <gtest/gtest.h>

#include "../../demo/rhi_hello/modules/indirect/scene.h"

namespace grassland::rhi {
class RhiIndirect : public testing::TestWithParam<BackendAPI> {
 protected:
  void SetUp() override {
    core_ = CreateCore(GetParam(), {true});
    ASSERT_TRUE(core_);
    device_ = core_->CreateDeviceByAutoSelection();
    ASSERT_TRUE(device_);
  }

  ObjPtr<ICore> core_;
  ObjPtr<IDevice> device_;
};

TEST_P(RhiIndirect, ComputeGeneratesBothDraws) {
  constexpr uint32_t width = 200, height = 200;
  ObjPtr<IImage> target = device_->CreateImage({width, height, IMAGE_FORMAT_R8G8B8A8_UNORM});
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(target && queue);
  rhi_indirect_demo::Scene scene;
  ASSERT_TRUE(scene.Initialize(device_.Get(), target->GetDesc().format));
  for (auto left : {1u, 5u, 8u}) {
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands && scene.Draw(commands.Get(), target.Get(), left));
    ObjPtr<IDownloadToken> image = commands->CmdDownloadImage(target.Get());
    ASSERT_TRUE(image);
    ObjPtr<ISubmissionToken> token = commands->Submit();
    ASSERT_TRUE(token && token->WaitHost());
    std::vector<uint8_t> pixels(width * height * 4);
    ASSERT_TRUE(image->CopyTo(pixels.data(), pixels.size()));
    for (uint32_t row = 0; row < 8; ++row) {
      const auto y = 170 - row * 20;
      const auto triangle = (y * width + 60) * 4;
      const auto rectangle = (y * width + 140) * 4;
      EXPECT_EQ(pixels[triangle + 1] > 120, row < left) << left << " / " << row;
      EXPECT_EQ(pixels[rectangle] > 120, row < 9 - left) << left << " / " << row;
    }
  }
}

TEST_P(RhiIndirect, DispatchOffsetAndWorkgroupSizeOnComputeQueue) {
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(queue);
  ObjPtr<IShader> shader = device_->CreateShaderFromSource(R"(
    RHI_RW_STRUCTURED_BUFFER(0, 0, uint, results);
    [numthreads(4,1,1)]
    void Write(uint3 id : SV_DispatchThreadID) {
      uint i = id.x + id.y * 12 + id.z * 24;
      results[i] = 100 + i;
    }
  )",
                                                           "Write", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 4}}};
  ObjPtr<IComputeProgram> program = device_->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device_->CreateBindingGroup(layout);
  const DispatchIndirectArgs records[] = {{1, 1, 1}, {3, 2, 2}};
  uint32_t values[48]{};
  ObjPtr<IBuffer> args = device_->CreateBuffer({sizeof(records)});
  ObjPtr<IBuffer> output = device_->CreateBuffer({sizeof(values)});
  ASSERT_TRUE(program && group && args && output && group->BindResource(0, output.Get()));
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdUploadBuffer(args.Get(), 0, records, sizeof(records)));
  ASSERT_TRUE(commands->CmdUploadBuffer(output.Get(), 0, values, sizeof(values)));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDispatchIndirect(args.Get(), sizeof(DispatchIndirectArgs)));
  args = nullptr;
  ObjPtr<IDownloadToken> data = commands->CmdDownloadBuffer(output.Get(), 0, sizeof(values));
  ASSERT_TRUE(data);
  ObjPtr<ISubmissionToken> token = commands->Submit();
  ASSERT_TRUE(token && token->WaitHost());
  ASSERT_TRUE(data->CopyTo(values, sizeof(values)));
  for (uint32_t i = 0; i < 48; ++i)
    EXPECT_EQ(values[i], 100 + i);

  for (uint64_t offset : {uint64_t(2), uint64_t(16), UINT64_MAX - 3}) {
    ObjPtr<IBuffer> bad = device_->CreateBuffer({sizeof(records)});
    commands = queue->CreateCommandContext();
    ASSERT_TRUE(bad && commands && commands->CmdBindComputeProgram(program.Get()));
    ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    EXPECT_FALSE(commands->CmdDispatchIndirect(bad.Get(), offset));
    EXPECT_FALSE(ObjPtr<ISubmissionToken>(commands->Submit()));
  }
}

TEST_P(RhiIndirect, AssistDrawsRetainCpuRecordsAndApplyFirstInstance) {
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_ASSIST);
  ObjPtr<IImage> image = device_->CreateImage({8, 4, IMAGE_FORMAT_R8G8B8A8_UNORM});
  const std::string source = R"(
    struct Varying { float4 position : SV_Position; float3 color : COLOR0; };
    Varying VSMain(RHI_INPUT(0, float2, color), uint id : SV_VertexID, uint instance : SV_InstanceID) {
      Varying result;
      result.position = float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
      result.color = float3(color, float(instance));
      return result;
    }
    float4 PSMain(Varying input) : SV_Target0 { return float4(input.color, 1); }
  )";
  ObjPtr<IShader> vs = device_->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device_->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(queue && image && vs && ps);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {image->GetDesc().format};
  desc.vertex_bindings = {{2 * sizeof(float), true}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT2, 0}};
  ObjPtr<IProgram> program = device_->CreateProgram(desc);
  // Slot zero is black so ignoring either first_instance fails the pixel check.
  const float colors[][2] = {{0, 0}, {1, 0}, {0, 1}};
  const DrawIndirectArgs draw{3, 1, 0, 1};
  const DrawIndexedIndirectArgs indexed{3, 1, 0, 0, 2};
  const uint16_t indices[] = {0, 1, 2, 0};
  ObjPtr<IBuffer> args = device_->CreateBuffer({sizeof(draw) + sizeof(indexed)});
  ObjPtr<IBuffer> index = device_->CreateBuffer({sizeof(indices)});
  ObjPtr<IBuffer> instances = device_->CreateBuffer({sizeof(colors)});
  ObjPtr<IQueue> main_queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(program && args && index && instances && main_queue);
  Event ready;
  {
    ObjPtr<ICommandContext> upload = main_queue->CreateCommandContext();
    ASSERT_TRUE(upload && upload->CmdUploadBuffer(args.Get(), 0, &draw, sizeof(draw)));
    ASSERT_TRUE(upload->CmdUploadBuffer(args.Get(), sizeof(draw), &indexed, sizeof(indexed)));
    ASSERT_TRUE(upload->CmdUploadBuffer(index.Get(), 0, indices, sizeof(indices)));
    ASSERT_TRUE(upload->CmdUploadBuffer(instances.Get(), 0, colors, sizeof(colors)));
    ObjPtr<ISubmissionToken> done = upload->Submit();
    ASSERT_TRUE(done);
    // The Main timeline remains alive and supplies the Assist queue dependency.
    ready = done->GetEvent();
  }
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands && commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 4}));
  ASSERT_TRUE(commands->CmdBindVertexBuffer(0, instances.Get()));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 4, 4}));
  ASSERT_TRUE(commands->CmdDrawIndirect(args.Get()));
  ASSERT_TRUE(commands->CmdSetScissor({4, 0, 4, 4}));
  ASSERT_TRUE(commands->CmdBindIndexBuffer(index.Get(), INDEX_FORMAT_UINT16));
  ASSERT_TRUE(commands->CmdDrawIndexedIndirect(args.Get(), sizeof(draw)));
  args.Release();
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> data = commands->CmdDownloadImage(image.Get());
  ASSERT_TRUE(data);
  ObjPtr<ISubmissionToken> token = commands->Submit({{ready}});
  ASSERT_TRUE(token && token->WaitHost());
  uint8_t pixels[8 * 4 * 4]{};
  ASSERT_TRUE(data->CopyTo(pixels, sizeof(pixels)));
  for (size_t i = 0; i < sizeof(pixels); i += 4) {
    const bool left = (i / 4) % 8 < 4;
    EXPECT_EQ(pixels[i], left ? 255 : 0);
    EXPECT_EQ(pixels[i + 1], left ? 0 : 255);
    EXPECT_EQ(pixels[i + 2], 0);  // SV_InstanceID starts at zero in each draw.
  }
}

TEST_P(RhiIndirect, RejectMissingScopeOrProgram) {
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IBuffer> args = device_->CreateBuffer({sizeof(DrawIndexedIndirectArgs)});
  ASSERT_TRUE(queue && args);
  for (auto call : {&ICommandContext::CmdDrawIndirect, &ICommandContext::CmdDrawIndexedIndirect,
                    &ICommandContext::CmdDispatchIndirect}) {
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    EXPECT_FALSE((commands.Get()->*call)(args.Get(), 0));
    EXPECT_FALSE(ObjPtr<ISubmissionToken>(commands->Submit()));
  }
}

namespace {
const std::vector<BackendAPI> kIndirectBackends{
#if defined(LONGMARCH_D3D12_ENABLED)
    BACKEND_API_D3D12,
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
    BACKEND_API_VULKAN,
#endif
#if defined(LONGMARCH_METAL_ENABLED)
    BACKEND_API_METAL,
#endif
};
}  // namespace

INSTANTIATE_TEST_SUITE_P(Backends, RhiIndirect, testing::ValuesIn(kIndirectBackends));
}  // namespace grassland::rhi
