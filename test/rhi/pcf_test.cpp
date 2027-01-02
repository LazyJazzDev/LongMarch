#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>

#include "../../demo/rhi_hello/modules/pcf/scene.h"
#if defined(LONGMARCH_D3D12_ENABLED)
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_device.h"
#endif

namespace grassland::rhi {
// Keep native validation active for depth attachment -> sampled image transitions.
class RhiPCF : public testing::TestWithParam<BackendAPI> {
 protected:
  void SetUp() override {
    core_ = CreateCore(GetParam(), {true});
    ASSERT_TRUE(core_);
    device_ = core_->CreateDeviceByAutoSelection();
    ASSERT_TRUE(device_);
#if defined(LONGMARCH_D3D12_ENABLED)
    if (GetParam() == BACKEND_API_D3D12)
      ASSERT_TRUE(SUCCEEDED(QueryInterfacePtr<backend::d3d12::ID3D12Device>(device_.Get())
                                ->NativeDevice()
                                ->QueryInterface(IID_PPV_ARGS(&messages_))));
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (GetParam() == BACKEND_API_VULKAN) {
      instance_ = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device_.Get())->Instance();
      auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
      ASSERT_TRUE(create);
      VkDebugUtilsMessengerCreateInfoEXT desc{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
      desc.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      desc.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
      desc.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                const VkDebugUtilsMessengerCallbackDataEXT *data, void *) -> VkBool32 {
        ADD_FAILURE() << data->pMessage;
        return VK_FALSE;
      };
      ASSERT_EQ(create(instance_, &desc, nullptr, &messenger_), VK_SUCCESS);
    }
#endif
  }

  void TearDown() override {
#if defined(LONGMARCH_VULKAN_ENABLED)
    if (messenger_) {
      auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      destroy(instance_, messenger_, nullptr);
    }
#endif
#if defined(LONGMARCH_D3D12_ENABLED)
    if (messages_) {
      for (UINT64 i = 0; i < messages_->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
        SIZE_T size = 0;
        messages_->GetMessage(i, nullptr, &size);
        std::vector<uint8_t> bytes(size);
        auto message = reinterpret_cast<D3D12_MESSAGE *>(bytes.data());
        messages_->GetMessage(i, message, &size);
        if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
          ADD_FAILURE() << message->pDescription;
      }
    }
#endif
  }

  ObjPtr<ICore> core_;
  ObjPtr<IDevice> device_;
#if defined(LONGMARCH_D3D12_ENABLED)
  backend::d3d12::ComPtr<ID3D12InfoQueue> messages_;
#endif
#if defined(LONGMARCH_VULKAN_ENABLED)
  VkInstance instance_{};
  VkDebugUtilsMessengerEXT messenger_{};
#endif
};

TEST_P(RhiPCF, ComparisonOperatorsUseReferenceAgainstDepth) {
  ObjPtr<IImage> depth = device_->CreateImage({2, 2, IMAGE_FORMAT_D32_SFLOAT});
  ObjPtr<IBuffer> output = device_->CreateBuffer({3 * 4 * sizeof(float)});
  ASSERT_TRUE(depth && output);
  ObjPtr<IShader> shader = device_->CreateShaderFromSource(R"(
    #define GROUP_INDEX 0
    #define DEPTH_BINDING 0
    #define COMPARISON_BINDING 1
    #define ORDINARY_BINDING 2
    #define ARRAY_BINDING 4
    RHI_TEXTURE2D(GROUP_INDEX,DEPTH_BINDING,float,depth);
    RHI_COMPARISON_SAMPLER(GROUP_INDEX,COMPARISON_BINDING,comparison);
    RHI_SAMPLER(GROUP_INDEX,ORDINARY_BINDING,ordinary);
    RHI_RW_STRUCTURED_BUFFER(0,3,float4,results);
    RHI_COMPARISON_SAMPLER_ARRAY(GROUP_INDEX,ARRAY_BINDING,comparisons);
    [numthreads(1,1,1)] void Main(uint3 id:SV_DispatchThreadID) {
      float reference = .25 * (id.x + 1);
      results[id.x] = float4(depth.SampleCmpLevelZero(comparison,float2(.5,.5),reference),
                             depth.SampleLevel(ordinary,float2(.5,.5),0),
                             depth.SampleCmpLevelZero(comparisons[0],float2(.5,.5),.75),
                             depth.SampleCmpLevelZero(comparisons[1],float2(.5,.5),.25));
    }
  )",
                                                           "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {3, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 16},
                            {4, BINDING_SAMPLER, 2, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device_->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device_->CreateBindingGroup(layout);
  ObjPtr<ISampler> ordinary = device_->CreateSampler({SAMPLER_FILTER_NEAREST});
  ASSERT_TRUE(program && group && ordinary);
  ASSERT_TRUE(group->BindResource(0, depth.Get()));
  ASSERT_TRUE(group->BindResource(2, ordinary.Get()));
  ASSERT_TRUE(group->BindResource(3, output.Get()));
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  SamplerDesc desc{SAMPLER_FILTER_NEAREST};
  desc.compare_enable = true;
#if !defined(NDEBUG)
  desc.compare_op = static_cast<CompareOp>(99);
  EXPECT_FALSE(device_->CreateSampler(desc));
#endif
  const float expected[][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
  for (int op = COMPARE_NEVER; op <= COMPARE_ALWAYS; ++op) {
    desc.compare_op = static_cast<CompareOp>(op);
    ObjPtr<ISampler> sampler = device_->CreateSampler(desc);
    ASSERT_TRUE(sampler);
    ASSERT_TRUE(group->BindResource(1, sampler.Get()));
    ASSERT_TRUE(group->BindResource(4, std::vector<ISampler *>{sampler.Get(), sampler.Get()}));
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    RenderingInfo clear;
    clear.depth_stencil.image = depth.Get();
    clear.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
    clear.depth_stencil.clear_value.depth = .5f;
    ASSERT_TRUE(commands->CmdBeginRendering(clear));
    ASSERT_TRUE(commands->CmdEndRendering());
    ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
    ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdDispatch(3));
    ObjPtr<IDownloadToken> download = commands->CmdDownloadBuffer(output.Get(), 0, 3 * 4 * sizeof(float));
    ASSERT_TRUE(download);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    float values[3][4]{};
    ASSERT_TRUE(download->CopyTo(values, sizeof(values)));
    for (int i = 0; i < 3; ++i) {
      EXPECT_FLOAT_EQ(values[i][0], expected[op][i]) << "op " << op << ", reference index " << i;
      EXPECT_FLOAT_EQ(values[i][1], .5f);
      EXPECT_FLOAT_EQ(values[i][2], expected[op][2]);
      EXPECT_FLOAT_EQ(values[i][3], expected[op][0]);
    }
  }
}

TEST_P(RhiPCF, LateBindingSamplesPreviousDepthAndPreservesUntouchedMip) {
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> depth = device_->CreateImage({1, 1, IMAGE_FORMAT_D32_SFLOAT});
  ObjPtr<IImage> texture = device_->CreateImage({2, 2, IMAGE_FORMAT_R32_SFLOAT, 2});
  ObjPtr<IImage> target = device_->CreateImage({1, 1, IMAGE_FORMAT_R32_SFLOAT});
  ObjPtr<IImage> intermediate = device_->CreateImage({1, 1, IMAGE_FORMAT_R32_SFLOAT});
  ASSERT_TRUE(queue && depth && texture && target && intermediate);
  // Populate both mips in another recording. The first binding below only sees mip 1.
  const float base[]{.125f, 0.f, 0.f, 0.f}, mip = .25f;
  ObjPtr<ICommandContext> upload = queue->CreateCommandContext();
  ASSERT_TRUE(upload && upload->CmdUploadImage(texture.Get(), base, 2 * sizeof(float)));
  ASSERT_TRUE(upload->CmdUploadImage(texture.Get(), &mip, sizeof(float), 1));
  ObjPtr<ISubmissionToken> ready = upload->Submit();
  ASSERT_TRUE(ready && ready->WaitHost());

  const std::string source = R"(
    RHI_TEXTURE2D(0,0,float,input_image);
    RHI_TEXTURE2D(0,1,float,plane);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, .5, 1);
    }
    float PSMain():SV_Target0 { return input_image.Load(int3(0,0,0)) + plane.Load(int3(0,0,0)); }
  )";
  ObjPtr<IShader> vs = device_->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device_->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}, {1, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}}};
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {IMAGE_FORMAT_R32_SFLOAT};
  desc.pipeline_layout = {{layout}};
  ObjPtr<IProgram> program = device_->CreateProgram(desc);
  ObjPtr<IBindingGroup> group = device_->CreateBindingGroup(layout);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(program && group && commands);
  auto draw = [&](IImage *output, IImage *input, uint32_t base_mip) {
    ASSERT_TRUE(group->BindResource(0, input));
    ASSERT_TRUE(group->BindResource(1, ImageView{texture.Get(), base_mip}));
    // Rebinding the program clears the previous group so every draw binds late.
    ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
    ASSERT_TRUE(commands->CmdBeginRendering({{{output, ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE}}}));
    ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 1, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 1, 1}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
  };

  RenderingInfo pass;
  pass.depth_stencil.image = depth.Get();
  pass.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  pass.depth_stencil.clear_value.depth = .5f;
  ASSERT_TRUE(commands->CmdBeginRendering(pass));
  ASSERT_TRUE(commands->CmdEndRendering());
  pass.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_LOAD;
  ASSERT_TRUE(commands->CmdBeginRendering(pass));
  ASSERT_TRUE(commands->CmdEndRendering());
  ASSERT_NO_FATAL_FAILURE(draw(target.Get(), depth.Get(), 1));
  // Transition mip 0 by itself so no other mip can contribute a source stage.
  ObjPtr<IDownloadToken> untouched = commands->CmdDownloadImage(texture.Get(), {0, 0, 1, 1});
  ObjPtr<IDownloadToken> drawn = commands->CmdDownloadImage(target.Get());
  ASSERT_TRUE(untouched && drawn);

  // The next view spans both a downloaded mip and an uploaded mip.
  const float updated = .5f;
  ASSERT_TRUE(commands->CmdUploadImage(texture.Get(), &updated, sizeof(updated), 1));
  ASSERT_TRUE(commands->CmdClearImage(depth.Get(), ClearDepthStencilValue{.25f, 0}));
  ASSERT_NO_FATAL_FAILURE(draw(intermediate.Get(), depth.Get(), 0));
  ASSERT_NO_FATAL_FAILURE(draw(target.Get(), intermediate.Get(), 1));
  ObjPtr<IDownloadToken> combined = commands->CmdDownloadImage(target.Get());
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(combined && done && done->WaitHost());
  float value{};
  ASSERT_TRUE(untouched->CopyTo(&value, sizeof(value)));
  EXPECT_FLOAT_EQ(value, base[0]);
  ASSERT_TRUE(drawn->CopyTo(&value, sizeof(value)));
  EXPECT_FLOAT_EQ(value, .75f);
  ASSERT_TRUE(combined->CopyTo(&value, sizeof(value)));
  EXPECT_FLOAT_EQ(value, .25f + base[0] + updated);
}

TEST_P(RhiPCF, ComputeQueueSamplesDepthAndChecksReadbackFamily) {
  ObjPtr<IQueue> assist = device_->GetQueue(QUEUE_TYPE_ASSIST);
  ObjPtr<IQueue> compute = device_->GetQueue(QUEUE_TYPE_COMPUTE);
  ObjPtr<IImage> depth = device_->CreateImage({1, 1, IMAGE_FORMAT_D32_SFLOAT});
  ASSERT_TRUE(assist && compute && depth);
  ObjPtr<ICommandContext> write = assist->CreateCommandContext();
  ASSERT_TRUE(write && write->CmdClearImage(depth.Get(), ClearDepthStencilValue{.75f, 0}));
  ObjPtr<IDownloadToken> graphics_copy = write->CmdDownloadImage(depth.Get());
  ObjPtr<ISubmissionToken> ready = write->Submit();
  ASSERT_TRUE(graphics_copy && ready);

  ObjPtr<IShader> shader = device_->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,float,depth);
    RHI_RW_TEXTURE2D(0,1,float,result);
    [numthreads(1,1,1)] void Main() {
      result[uint2(0,0)] = depth.Load(int3(0,0,0));
    }
  )",
                                                           "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{
      {{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}, {1, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device_->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device_->CreateBindingGroup(layout);
  ObjPtr<IImage> result = device_->CreateImage({1, 1, IMAGE_FORMAT_R32_SFLOAT});
  ASSERT_TRUE(result && program && group);
  ASSERT_TRUE(group->BindResource(0, depth.Get()) && group->BindResource(1, result.Get()));
  ObjPtr<ICommandContext> read = compute->CreateCommandContext();
  ASSERT_TRUE(read && read->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(read->CmdBindGroup(0, group.Get()) && read->CmdDispatch(1));
  ObjPtr<IDownloadToken> pixels = read->CmdDownloadImage(result.Get());
  ObjPtr<ISubmissionToken> done = read->Submit({{ready->GetEvent()}});
  ASSERT_TRUE(pixels && done && done->WaitHost() && ready->WaitHost());
  float value{};
  for (auto copy : {graphics_copy.Get(), pixels.Get()}) {
    ASSERT_TRUE(copy->CopyTo(&value, sizeof(value)));
    EXPECT_FLOAT_EQ(value, .75f);
  }
#if defined(LONGMARCH_VULKAN_ENABLED)
  if (auto native = QueryInterfacePtr<backend::vulkan::IVulkanDevice>(device_.Get())) {
    ObjPtr<ICommandContext> copy = compute->CreateCommandContext();
    ASSERT_TRUE(copy);
    ObjPtr<IDownloadToken> download = copy->CmdDownloadImage(depth.Get());
    ObjPtr<ISubmissionToken> submission = copy->Submit();
    if (native->QueueFamily(QUEUE_TYPE_COMPUTE) != native->QueueFamily(QUEUE_TYPE_MAIN)) {
      EXPECT_FALSE(download);
      EXPECT_FALSE(submission);
    } else {
      ASSERT_TRUE(download && submission && submission->WaitHost());
      ASSERT_TRUE(download->CopyTo(&value, sizeof(value)));
      EXPECT_FLOAT_EQ(value, .75f);
    }
  }
#endif
}

TEST_P(RhiPCF, RejectsSamplingTheActiveDepthAttachment) {
#if defined(NDEBUG)
  GTEST_SKIP() << "Attachment feedback diagnostics require a Debug build.";
#endif
  ObjPtr<IImage> depth = device_->CreateImage({16, 16, IMAGE_FORMAT_D32_SFLOAT});
  ASSERT_TRUE(depth);
  const std::string source = R"(
    RHI_TEXTURE2D(0,0,float,depth);
    RHI_COMPARISON_SAMPLER(0,1,comparison);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],.5,1);
    }
    float PSMain():SV_Depth { return depth.SampleCmpLevelZero(comparison,float2(.5,.5),.5); }
  )";
  ObjPtr<IShader> vs = device_->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device_->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats.clear();
  desc.depth_stencil.format = IMAGE_FORMAT_D32_SFLOAT;
  desc.depth_stencil.depth_test = desc.depth_stencil.depth_write = true;
  desc.pipeline_layout.groups = {
      {{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_FRAGMENT}, {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device_->CreateProgram(desc);
  ObjPtr<IBindingGroup> group = device_->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  SamplerDesc sampling{SAMPLER_FILTER_NEAREST};
  sampling.compare_enable = true;
  ObjPtr<ISampler> sampler = device_->CreateSampler(sampling);
  ASSERT_TRUE(program && group && sampler);
  ASSERT_TRUE(group->BindResource(0, depth.Get()));
  ASSERT_TRUE(group->BindResource(1, sampler.Get()));
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  RenderingInfo render;
  render.depth_stencil.image = depth.Get();
  render.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  ASSERT_TRUE(commands->CmdBeginRendering(render));
  ASSERT_TRUE(commands->CmdSetViewport({0, 0, 16, 16, 0, 1}));
  ASSERT_TRUE(commands->CmdSetScissor({0, 0, 16, 16}));
  EXPECT_FALSE(commands->CmdDraw(3));
  EXPECT_FALSE(commands->Submit());
}

TEST_P(RhiPCF, DemoRendersHardAndFilteredShadows) {
  rhi_pcf_demo::Scene scene;
  ASSERT_TRUE(scene.Initialize(device_.Get(), IMAGE_FORMAT_R8G8B8A8_UNORM));
  ObjPtr<IQueue> queue = device_->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  // Render the same scene normally, then at a second size with visibility shown.
  for (bool visibility : {false, true}) {
    const uint32_t width = visibility ? 960 : 1440, height = visibility ? 640 : 900;
    ObjPtr<IImage> target = device_->CreateImage({width, height, IMAGE_FORMAT_R8G8B8A8_UNORM});
    ASSERT_TRUE(target);
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands && scene.Draw(commands.Get(), target.Get(), visibility));
    ObjPtr<IDownloadToken> download = commands->CmdDownloadImage(target.Get());
    ASSERT_TRUE(download);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    std::vector<uint8_t> pixels(width * height * 4);
    ASSERT_TRUE(download->CopyTo(pixels.data(), pixels.size()));
    if (visibility) {
      uint32_t dark[2]{}, light[2]{}, soft[2]{};
      for (uint32_t y = 72; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x) {
          const auto i = (y * width + x) * 4, side = x / (width / 2);
          if (pixels[i] != pixels[i + 1] || pixels[i] != pixels[i + 2])
            continue;
          dark[side] += pixels[i] < 3;
          light[side] += pixels[i] > 252;
          soft[side] += pixels[i] > 8 && pixels[i] < 247;
        }
      for (int side = 0; side < 2; ++side) {
        EXPECT_GT(dark[side], 100u);
        EXPECT_GT(light[side], 1000u);
      }
      EXPECT_EQ(soft[0], 0u);
      EXPECT_GT(soft[1], 100u);
    }
    if (const char *directory = std::getenv("LONGMARCH_RHI_CAPTURE_DIR")) {
      std::ofstream file(
          std::string(directory) + "/pcf-" + BackendAPIName(GetParam()) + (visibility ? "-visibility.ppm" : ".ppm"),
          std::ios::binary);
      ASSERT_TRUE(file);
      file << "P6\n" << width << ' ' << height << "\n255\n";
      for (size_t i = 0; i < pixels.size(); i += 4)
        file.write(reinterpret_cast<const char *>(pixels.data() + i), 3);
      ASSERT_TRUE(file);
    }
  }
}

namespace {
const std::vector<BackendAPI> kPCFBackends{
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

INSTANTIATE_TEST_SUITE_P(Backends, RhiPCF, testing::ValuesIn(kPCFBackends));
}  // namespace grassland::rhi
