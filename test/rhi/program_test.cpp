#include <gtest/gtest.h>

#include <cstdlib>

#include "grassland/rhi/backend/backend_binding_group.h"
#include "grassland/rhi/backend/backend_shader_compiler.h"
#include "grassland/util/virtual_file_system.h"
#include "native_binding_test_util.h"
#if defined(LONGMARCH_VULKAN_ENABLED)
#include "grassland/rhi/backend/vulkan/vulkan_util.h"
#endif
#if defined(LONGMARCH_D3D12_ENABLED)
#include <d3d12sdklayers.h>

#include "grassland/rhi/backend/d3d12/d3d12_binding_group.h"
#include "grassland/rhi/backend/d3d12/d3d12_device.h"
#include "grassland/rhi/backend/d3d12/d3d12_program.h"
#endif

#include "grassland/rhi/rhi.h"

#if defined(LONGMARCH_D3D12_ENABLED) || defined(LONGMARCH_VULKAN_ENABLED) || defined(LONGMARCH_METAL_ENABLED)
namespace grassland::rhi {
namespace {
struct SamplerArray {
  std::vector<ObjPtr<ISampler>> owners;
  std::vector<ISampler *> handles;

  operator const std::vector<ISampler *> &() const {
    return handles;
  }
};

SamplerArray CreateSamplers(IDevice *device, std::initializer_list<SamplerDesc> descriptions) {
  SamplerArray result;
  for (const auto &desc : descriptions) {
    result.owners.emplace_back(device->CreateSampler(desc));
    result.handles.push_back(result.owners.back().Get());
  }
  return result;
}
}  // namespace

class RhiProgram : public testing::TestWithParam<BackendAPI> {};

TEST_P(RhiProgram, AdvertisedComputeSubgroupVoteExecutes) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
#if defined(LONGMARCH_D3D12_ENABLED)
  if (GetParam() == BACKEND_API_D3D12) {
    auto native = QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get())->NativeDevice();
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options{};
    D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_0};
    const bool supported =
        SUCCEEDED(native->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options, sizeof(options))) &&
        options.WaveOps && SUCCEEDED(native->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) &&
        model.HighestShaderModel >= D3D_SHADER_MODEL_6_0;
    ASSERT_EQ(device->SupportComputeSubgroupVote(), supported);
  }
#endif
  if (!device->SupportComputeSubgroupVote())
    GTEST_SKIP() << "Compute subgroup vote is unavailable";
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_RW_STRUCTURED_BUFFER(0, 0, uint, results);
    [numthreads(64, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) {
      uint lane = WaveGetLaneIndex(), count = WaveGetLaneCount();
      uint result = WaveActiveAllTrue(lane < count) ? 1 : 0;
      result |= WaveActiveAnyTrue(lane == 0) ? 2 : 0;
      result |= !WaveActiveAnyTrue(lane >= count) ? 4 : 0;
      result |= !WaveActiveAllTrue(lane != 0) ? 8 : 0;
      result |= WaveReadLaneFirst(lane) == 0 ? 16 : 0;
      results[id.x] = result;
    }
  )",
                                                          "CSMain", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  ComputeProgramDesc desc;
  desc.compute_shader = shader.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 4}}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram(desc);
  ASSERT_TRUE(program);
  std::vector<uint32_t> output(128, 0);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({output.size() * sizeof(uint32_t)});
  ASSERT_TRUE(buffer);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, buffer.Get()));
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_COMPUTE);
  ASSERT_TRUE(queue);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, output.data(), output.size() * sizeof(uint32_t)));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDispatch(2));
  ObjPtr<IDownloadToken> download = commands->CmdDownloadBuffer(buffer.Get(), 0, output.size() * sizeof(uint32_t));
  ASSERT_TRUE(download);
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  ASSERT_TRUE(download->CopyTo(output.data(), output.size() * sizeof(uint32_t)));
  for (size_t i = 0; i < output.size(); ++i)
    EXPECT_EQ(output[i], 31u) << "thread " << i;
}

TEST_P(RhiProgram, FileShadersOwnPreprocessedIncludesAndDeferLayoutMacros) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IShader> vertex, fragment;
  {
    VirtualFileSystem fs;
    ASSERT_EQ(fs.WriteFile(R"(shaders\include\types.slang)", "#pragma once\nstruct Settings { float4 color; };\n"), 0);
    ASSERT_EQ(
        fs.WriteFile("shaders/common.slang", "#include \"include/types.slang\"\nRHI_UNIFORM(0,0,Settings,settings);\n"),
        0);
    ASSERT_EQ(fs.WriteFile("shaders/main.slang", R"(
#include "common.slang"
#include "include/types.slang"
struct Input { RHI_INPUT(0,float3,position); };
float4 VSMain(Input input):SV_Position { return float4(input.position,1); }
float4 PSMain():SV_Target0 { return settings.color; }
)"),
              0);
    vertex = device->CreateShader(R"(shaders\main.slang)", "VSMain", SHADER_STAGE_VERTEX, &fs);
    fragment = device->CreateShader("shaders/main.slang", "PSMain", SHADER_STAGE_FRAGMENT, &fs);
    ASSERT_TRUE(vertex);
    EXPECT_EQ(vertex->GetStage(), SHADER_STAGE_VERTEX);
    EXPECT_EQ(vertex->GetEntry(), "VSMain");
    ASSERT_TRUE(fragment);
    const auto &expanded = vertex->GetPreprocessedCode();
    EXPECT_EQ(expanded.find("#include"), std::string::npos);
    EXPECT_NE(expanded.find("RHI_INPUT"), std::string::npos);
    EXPECT_NE(expanded.find("RHI_UNIFORM"), std::string::npos);
  }  // Compilation below must not dereference the destroyed filesystem.
  ProgramDesc desc;
  desc.vertex_shader = vertex.Get();
  desc.fragment_shader = fragment.Get();
  desc.vertex_bindings = {{12, false}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT3, 0}};
  desc.pipeline_layout.groups = {{{{0, BINDING_UNIFORM_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
}

TEST_P(RhiProgram, DiskAndMemoryShadersUseOfficialPreprocessing) {
  ObjPtr<ICore> core = rhi::CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  const auto filename = (std::filesystem::path(__FILE__).parent_path() / "shaders/include_compute.slang").string();
  ObjPtr<IShader> shader = device->CreateShader(filename, "CSMain", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get()});
  ASSERT_TRUE(program);
  ObjPtr<IShader> memory =
      device->CreateShaderFromSource("[numthreads(1,1,1)] void CSMain() {}", "CSMain", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(memory);
  EXPECT_EQ(memory->GetStage(), SHADER_STAGE_COMPUTE);
  EXPECT_EQ(memory->GetEntry(), "CSMain");
  EXPECT_NE(memory->GetPreprocessedCode().find("CSMain"), std::string::npos);
  // The helper's temporary VFS has already been destroyed.
  EXPECT_TRUE(ObjPtr<IComputeProgram>(device->CreateComputeProgram({memory.Get()})));
  VirtualFileSystem fs;
  fs.WriteFile("lib/settings.slang", "#if ENABLED\n#define GROUP_SIZE 1\n#else\n#error missing define\n#endif\n");
  fs.WriteFile("main.slang", "#include <settings.slang>\n[numthreads(GROUP_SIZE,1,1)] void CSMain() {}");
  ShaderDesc desc;
  desc.entry_point = "CSMain";
  desc.stage = SHADER_STAGE_COMPUTE;
  desc.file_system = &fs;
  desc.include_paths = {"lib"};
  desc.defines = {{"ENABLED", "1"}};
  ObjPtr<IShader> configured = device->CreateShader(desc);
  ASSERT_TRUE(configured);
  EXPECT_TRUE(ObjPtr<IComputeProgram>(device->CreateComputeProgram({configured.Get()})));
  ObjPtr<IShader> file_overload =
      device->CreateShader("main.slang", "CSMain", SHADER_STAGE_COMPUTE, &fs, {"lib"}, {{"ENABLED", "1"}});
  ASSERT_TRUE(file_overload);
  EXPECT_TRUE(ObjPtr<IComputeProgram>(device->CreateComputeProgram({file_overload.Get()})));
  const std::string source_with_include =
      "#if ENABLED != 7\n#error missing define\n#endif\n"
      "#include <include_settings.slang>\n[numthreads(GROUP_SIZE,1,1)] void CSMain() {}";
  const std::vector<std::string> disk_paths{std::filesystem::path(filename).parent_path().generic_u8string()};
  ObjPtr<IShader> source_overload = device->CreateShaderFromSource(source_with_include, "CSMain", SHADER_STAGE_COMPUTE,
                                                                   disk_paths, {{"ENABLED", "7"}});
  ASSERT_TRUE(source_overload);
  EXPECT_TRUE(ObjPtr<IComputeProgram>(device->CreateComputeProgram({source_overload.Get()})));
  EXPECT_FALSE(ObjPtr<IShader>(
      device->CreateShaderFromSource(source_with_include, "CSMain", SHADER_STAGE_COMPUTE, {}, {{"ENABLED", "7"}})));
  EXPECT_FALSE(ObjPtr<IShader>(device->CreateShaderFromSource(source_with_include, "CSMain", SHADER_STAGE_COMPUTE,
                                                              disk_paths, {{"ENABLED", "0"}})));
}

TEST_P(RhiProgram, ShaderPreprocessingReportsMissingIncludesAndDirectiveErrors) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  VirtualFileSystem fs;
  ObjPtr<IShader> missing = device->CreateShader("missing.slang", "Main", SHADER_STAGE_COMPUTE, &fs);
  EXPECT_FALSE(missing);
  fs.WriteFile("main.slang", "#include \"missing.slang\"\n");
  ShaderDesc desc{"main.slang", "Main", SHADER_STAGE_COMPUTE};
  desc.file_system = &fs;
  ObjPtr<IShader> include = device->CreateShader(desc);
  EXPECT_FALSE(include);
  ObjPtr<IShader> error = device->CreateShaderFromSource("#error preprocessing failed\n", "Main", SHADER_STAGE_COMPUTE);
  EXPECT_FALSE(error);
  ObjPtr<IShader> warning = device->CreateShaderFromSource("#warning harmless\n[numthreads(1,1,1)] void Main() {}",
                                                           "Main", SHADER_STAGE_COMPUTE);
  EXPECT_TRUE(warning);
}

TEST_P(RhiProgram, SlangPlatformMacrosMatchExecutionPlatform) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
#ifdef _WIN32
  const std::string expected = "#define EXPECT_WINDOWS 1\n#define EXPECT_MACOS 0\n#define EXPECT_LINUX 0\n";
#elif defined(__APPLE__)
  const std::string expected = "#define EXPECT_WINDOWS 0\n#define EXPECT_MACOS 1\n#define EXPECT_LINUX 0\n";
#else
  const std::string expected = "#define EXPECT_WINDOWS 0\n#define EXPECT_MACOS 0\n#define EXPECT_LINUX 1\n";
#endif
  const auto source = expected + R"(
#if !defined(RHI_PLATFORM_WINDOWS) || !defined(RHI_PLATFORM_MACOS) || !defined(RHI_PLATFORM_LINUX)
#error Missing platform macro
#endif
#if RHI_PLATFORM_WINDOWS != EXPECT_WINDOWS || RHI_PLATFORM_MACOS != EXPECT_MACOS || RHI_PLATFORM_LINUX != EXPECT_LINUX
#error Incorrect execution platform
#endif
float4 VSMain(uint id : SV_VertexID) : SV_Position { return float4(0,0,0,1); }
float4 PSMain() : SV_Target0 { return float4(1,1,1,1); }
)";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vs && ps);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.color_formats = {IMAGE_FORMAT_R8G8B8A8_UNORM};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  EXPECT_TRUE(program);
}

TEST_P(RhiProgram, SamplersAreReusableAndRetainedByCapturedVersions) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  SamplerDesc desc;
#if !defined(NDEBUG)
  EXPECT_FALSE(device->CreateSampler({static_cast<SamplerFilter>(-1)}));
  desc.address_u = static_cast<SamplerAddressMode>(-1);
  EXPECT_FALSE(device->CreateSampler(desc));
  desc = {};
#endif
  ObjPtr<ISampler> first = device->CreateSampler(desc);
  ObjPtr<ISampler> second = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  desc.min_filter = desc.mag_filter = desc.mip_filter = SAMPLER_FILTER_NEAREST;
  EXPECT_EQ(first->GetDesc().min_filter, SAMPLER_FILTER_LINEAR);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup({{{0, BINDING_SAMPLER, 2}}});
  ObjPtr<IBindingGroup> other = device->CreateBindingGroup({{{0, BINDING_SAMPLER}}});
  ASSERT_TRUE(group);
  ASSERT_TRUE(other);
  ASSERT_TRUE(group->BindResource(0, std::vector<ISampler *>{first.Get(), second.Get()}));
  ASSERT_TRUE(other->BindResource(0, first.Get()));
  WithNativeBindingGroup(group.Get(), [&](auto *native) {
    auto captured = RetainBindingVersion(native->CurrentVersion());
    auto first_ptr = first.Get();
    auto second_ptr = second.Get();
    first.Release();
    second.Release();
    ASSERT_TRUE(group->BindResource(0, std::vector<ISampler *>{second_ptr, first_ptr}));
    EXPECT_EQ(captured->GetReferences()[0][0].Get(), first_ptr);
    EXPECT_EQ(native->CurrentVersion()->GetReferences()[0][0].Get(), second_ptr);
    auto current = native->CurrentVersion();
    EXPECT_FALSE(group->BindResource(0, std::vector<ISampler *>{first_ptr, nullptr}));
    EXPECT_EQ(native->CurrentVersion(), current);
    ObjPtr<IDevice> foreign = core->CreateDeviceByAutoSelection();
    ASSERT_TRUE(foreign);
    ObjPtr<ISampler> foreign_sampler = foreign->CreateSampler();
    ASSERT_TRUE(foreign_sampler);
    EXPECT_FALSE(group->BindResource(0, foreign_sampler.Get()));
    group.Release();
    other.Release();
    EXPECT_EQ(static_cast<ISampler *>(captured->GetReferences()[0][0].Get())->GetDesc().min_filter,
              SAMPLER_FILTER_LINEAR);
    EXPECT_EQ(static_cast<ISampler *>(captured->GetReferences()[0][1].Get())->GetDesc().min_filter,
              SAMPLER_FILTER_NEAREST);
  });
}

TEST_P(RhiProgram, CreationCompilesAndOwnsSourcesUsingInputMacros) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  const std::string source =
      "\xef\xbb\xbf"
      R"(
 struct Input { RHI_INPUT(0,float3,position); RHI_INPUT(1,float3,color); };
 struct Varying { float4 position : SV_Position; float3 color : COLOR0; };
 Varying VSMain(Input input) { Varying output; output.position=float4(input.position,1); output.color=input.color; return output; }
 float4 PSMain(Varying input) : SV_Target0 { return float4(input.color,1); }
 )";
  ObjPtr<IShader> vertex = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> fragment = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vertex);
  ASSERT_TRUE(fragment);
  ProgramDesc desc;
  desc.vertex_shader = vertex.Get();
  desc.fragment_shader = fragment.Get();
  desc.vertex_bindings = {{24, false}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT3, 0}, {1, 0, INPUT_TYPE_FLOAT3, 12}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  vertex.Release();
  fragment.Release();
  EXPECT_EQ(program->GetDesc().vertex_shader->GetEntry(), "VSMain");
  EXPECT_EQ(program->GetDesc().fragment_shader->GetEntry(), "PSMain");
}

TEST_P(RhiProgram, InvalidShaderIsRejectedAtProgramCreationNotSourceCreation) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IShader> vertex = device->CreateShaderFromSource("invalid shader code", "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> fragment = device->CreateShaderFromSource("invalid shader code", "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(vertex);
  ASSERT_TRUE(fragment);
  ProgramDesc desc;
  desc.vertex_shader = vertex.Get();
  desc.fragment_shader = fragment.Get();
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
}

TEST_P(RhiProgram, IntegerTextureSamplingIsRejected) {
  if (GetParam() != BACKEND_API_VULKAN && GetParam() != BACKEND_API_D3D12)
    GTEST_SKIP() << "D3D12/Vulkan sampling contract.";
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 2, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 16}}};
  for (const std::string type : {"uint4", "int4"}) {
    for (const std::string operation :
         {"SampleLevel(sampling, float2(-1, .5), 0)", "GatherRed(sampling, float2(-1, .5))"}) {
      // D3D12 rejects integer SampleLevel, but accepts the existing Gather path.
      if (GetParam() == BACKEND_API_D3D12 && operation.find("Gather") == 0)
        continue;
      SCOPED_TRACE(type + " " + operation);
      const std::string source = "typedef " + type + R"( Texel;
        RHI_TEXTURE2D_ARRAY(0,0,Texel,images);
        RHI_SAMPLER(0,1,sampling);
        RHI_RW_STRUCTURED_BUFFER(0,2,Texel,output);
        Texel Read() { return images[1].)" +
                                 operation + R"(; }
        [numthreads(1,1,1)] void Main() { output[0] = Read(); }
      )";
      ObjPtr<IShader> shader = device->CreateShaderFromSource(source, "Main", SHADER_STAGE_COMPUTE);
      ASSERT_TRUE(shader);
      ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
      EXPECT_FALSE(program);
    }
  }
}

TEST_P(RhiProgram, IntegerTextureLoadWorksAlongsideFloatSampling) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,int4,integers);
    RHI_TEXTURE2D(0,1,float4,colors);
    RHI_SAMPLER(0,2,sampling);
    RHI_RW_TEXTURE2D(0,3,int4,output);
    [numthreads(1,1,1)] void Main() {
      output[uint2(0,0)] = integers.Load(int3(0,0,0)) + int4(colors.SampleLevel(sampling,float2(.5,.5),0));
    }
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {3, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ObjPtr<IImage> integers = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_INT, 1, 1});
  ObjPtr<IImage> colors = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ObjPtr<IImage> output = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R32G32B32A32_INT, 1, 1});
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ASSERT_TRUE(program && group && integers && colors && output && sampler);
  ASSERT_TRUE(group->BindResource(0, integers.Get()));
  ASSERT_TRUE(group->BindResource(1, colors.Get()));
  ASSERT_TRUE(group->BindResource(2, sampler.Get()));
  ASSERT_TRUE(group->BindResource(3, output.Get()));
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  ASSERT_TRUE(commands);
  const int32_t values[]{-7, 42, -1000, 123456};
  const uint8_t white[]{255, 255, 255, 255};
  ASSERT_TRUE(commands->CmdUploadImage(integers.Get(), values, sizeof(values)));
  ASSERT_TRUE(commands->CmdUploadImage(colors.Get(), white, sizeof(white)));
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(commands->CmdDispatch(1));
  ObjPtr<IDownloadToken> download = commands->CmdDownloadImage(output.Get());
  ASSERT_TRUE(download);
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  int32_t actual[4]{};
  ASSERT_TRUE(download->CopyTo(actual, sizeof(actual)));
  for (int i = 0; i < 4; ++i)
    EXPECT_EQ(actual[i], values[i] + 1);
}

TEST_P(RhiProgram, DrawAndIndexedDrawRetainResourcesUntilCompletion) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP();
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
#if defined(LONGMARCH_D3D12_ENABLED)
  backend::d3d12::ComPtr<ID3D12InfoQueue> messages;
  if (GetParam() == BACKEND_API_D3D12) {
    ASSERT_TRUE(SUCCEEDED(rhi::QueryInterfacePtr<backend::d3d12::ID3D12Device>(device.Get())
                              .Get()
                              ->NativeDevice()
                              ->QueryInterface(IID_PPV_ARGS(&messages))));
  }
#endif
  ObjPtr<IWindow> window = device->CreateGLFWWindow({320, 240, "RHI draw regression"});
  ASSERT_TRUE(window);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  const std::string source = R"(
    struct Input { RHI_INPUT(0,float3,position); };
    float4 VSMain(Input input) : SV_Position { return float4(input.position,1); }
    float4 PSMain() : SV_Target0 { return float4(1,0,0,1); }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ASSERT_TRUE(vs);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ASSERT_TRUE(ps);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.vertex_bindings = {{12, false}};
  desc.vertex_attributes = {{0, 0, INPUT_TYPE_FLOAT3, 0}};
  {
    ObjPtr<IImage> frame = window->GetNextImage();
    ASSERT_TRUE(frame);
    desc.color_formats = {frame->GetDesc().format};
  }
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  vs.Release();
  ps.Release();
  const float vertices[] = {0, 0.5f, 0, -0.5f, -0.5f, 0, 0.5f, -0.5f, 0};
  const uint32_t indices[] = {0, 1, 2};
  ObjPtr<IBuffer> geometry = device->CreateBuffer({sizeof(vertices) + sizeof(indices)});
  ASSERT_TRUE(geometry);
  ObjPtr<ISubmissionToken> done;
  for (int frame = 0; frame < 12; ++frame) {
    ASSERT_TRUE(PollEvents());
    ObjPtr<IImage> image = window->GetNextImage();
    ASSERT_TRUE(image);
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
    ASSERT_TRUE(commands->CmdBindVertexBuffer(0, geometry.Get()));
    ASSERT_TRUE(commands->CmdBindIndexBuffer(geometry.Get(), INDEX_FORMAT_UINT32, sizeof(vertices)));
    // Upload after binding exercises restoration of bound resources' draw usages.
    ASSERT_TRUE(commands->CmdUploadBuffer(geometry.Get(), 0, vertices, sizeof(vertices)));
    ASSERT_TRUE(commands->CmdUploadBuffer(geometry.Get(), sizeof(vertices), indices, sizeof(indices)));
    ASSERT_TRUE(commands->CmdSetViewport({0, 0, 320, 240, 0, 1}));
    ASSERT_TRUE(commands->CmdSetScissor({0, 0, 320, 240}));
    ASSERT_TRUE(commands->CmdBeginRendering(
        {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0.6f, 0.7f, 0.8f, 1}}}}));
    ASSERT_TRUE(commands->CmdDraw(3));
    ASSERT_TRUE(commands->CmdEndRendering());
    // A LOAD pass is compatible with the same Program and framebuffer as CLEAR.
    ASSERT_TRUE(commands->CmdBeginRendering({{{image.Get()}}}));
    // Rebinding inside a scope must not split it or emit illegal Vulkan barriers.
    ASSERT_TRUE(commands->CmdBindVertexBuffer(0, geometry.Get()));
    ASSERT_TRUE(commands->CmdBindIndexBuffer(geometry.Get(), INDEX_FORMAT_UINT32, sizeof(vertices)));
    ASSERT_TRUE(commands->CmdDrawIndexed(3));
    ASSERT_TRUE(commands->CmdEndRendering());
    ASSERT_TRUE(commands->CmdPresent(window.Get()));
    if (frame == 11) {
      program.Release();
      geometry.Release();
      image.Release();
    }
    done = commands->Submit();
    ASSERT_TRUE(done);
  }
  ASSERT_TRUE(done->WaitHost());
#if defined(LONGMARCH_D3D12_ENABLED)
  if (messages) {
    for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i) {
      SIZE_T size{};
      ASSERT_TRUE(SUCCEEDED(messages->GetMessage(i, nullptr, &size)));
      std::vector<uint8_t> storage(size);
      auto message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
      ASSERT_TRUE(SUCCEEDED(messages->GetMessage(i, message, &size)));
      EXPECT_NE(message->Severity, D3D12_MESSAGE_SEVERITY_ERROR) << message->pDescription;
      EXPECT_NE(message->Severity, D3D12_MESSAGE_SEVERITY_CORRUPTION) << message->pDescription;
    }
  }
#endif
}

TEST_P(RhiProgram, ExplicitRenderingSupportsEmptyScopesAndAttachmentOperations) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP();
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "RHI rendering scopes"});
  ASSERT_TRUE(window);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<IImage> image = window->GetNextImage();
  ASSERT_TRUE(image);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  for (auto load : {ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_LOAD_OP_LOAD, ATTACHMENT_LOAD_OP_DISCARD}) {
    for (auto store : {ATTACHMENT_STORE_OP_STORE, ATTACHMENT_STORE_OP_DISCARD}) {
      // Initialize before LOAD, including after a previous DISCARD store.
      ASSERT_TRUE(commands->CmdClearImage(image.Get(), {0.0f, 0.0f, 0.0f, 1.0f}));
      ASSERT_TRUE(commands->CmdBeginRendering({{{image.Get(), load, store, {0.6f, 0.7f, 0.8f, 1}}}}));
      ASSERT_TRUE(commands->CmdEndRendering());
    }
  }
  ASSERT_TRUE(commands->CmdBeginRendering(
      {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0.6f, 0.7f, 0.8f, 1}}}}));
  ASSERT_TRUE(commands->CmdEndRendering());
  ASSERT_TRUE(commands->CmdPresent(window.Get()));
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done);
  ASSERT_TRUE(done->WaitHost());
}

#if !defined(NDEBUG)
TEST_P(RhiProgram, ExplicitRenderingRejectsUnbalancedScopesAndOutsideCommands) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP();
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "RHI scope contract"});
  ASSERT_TRUE(window);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  ObjPtr<IImage> image = window->GetNextImage();
  ASSERT_TRUE(image);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({16});
  ASSERT_TRUE(buffer);
  for (int operation = 0; operation < 7; ++operation) {
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands);
    if (operation == 0) {
      EXPECT_FALSE(commands->CmdEndRendering());
    } else if (operation == 1) {
      EXPECT_FALSE(commands->CmdDraw(3));
    } else {
      ASSERT_TRUE(commands->CmdBeginRendering({{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR}}}));
      switch (operation) {
        case 2:
          EXPECT_FALSE(commands->CmdBeginRendering({{{image.Get()}}}));
          break;
        case 3:
          EXPECT_FALSE(commands->CmdClearImage(image.Get(), {0.0f, 0.0f, 0.0f, 1.0f}));
          break;
        case 4:
          EXPECT_FALSE(commands->CmdPresent(window.Get()));
          break;
        case 5: {
          const uint32_t value = 0;
          EXPECT_FALSE(commands->CmdUploadBuffer(buffer.Get(), 0, &value, sizeof(value)));
          break;
        }
        case 6:
          break;  // Submission must not implicitly end an open scope.
      }
    }
    ObjPtr<ISubmissionToken> rejected = commands->Submit();
    EXPECT_FALSE(rejected);
  }
}
#endif

static const BackendAPI program_backends[] = {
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

TEST_P(RhiProgram, BindingLayoutRejectsIncorrectStageTypeCountAndRange) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  const std::string source = R"(
    struct Data {float4 color;};RHI_UNIFORM(0,0,Data,data);
    float4 VSMain(uint id:SV_VertexID):SV_Position {return float4(0,0,0,1);}
    float4 PSMain():SV_Target0 {return data.color;}
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_UNIFORM_BUFFER, 1, SHADER_VISIBILITY_VERTEX}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
  desc.pipeline_layout.groups[0].bindings[0].visibility = SHADER_VISIBILITY_FRAGMENT;
  program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  desc.pipeline_layout.groups[0].bindings[0].type = BINDING_TEXTURE2D;
  program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
  // Reflection also checks declarations that bypass the generated macro.
  const std::string manual = (GetParam() == BACKEND_API_VULKAN ? "[[vk::binding(0,0)]] Texture2D<float4> textures[3];"
                                                               : "Texture2D<float4> textures[3]:register(t0,space0);") +
                             std::string(R"(
    float4 VSMain(uint id:SV_VertexID):SV_Position {return float4(0,0,0,1);}
    float4 PSMain():SV_Target0 {return textures[2].Load(int3(0,0,0));}
  )");
  vs = device->CreateShaderFromSource(manual, "VSMain", SHADER_STAGE_VERTEX);
  ps = device->CreateShaderFromSource(manual, "PSMain", SHADER_STAGE_FRAGMENT);
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups[0].bindings[0].count = 2;
  program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({512});
  ASSERT_TRUE(buffer);
  BindingLayoutDesc layout{{{0, BINDING_UNIFORM_BUFFER}}};
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(group);
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 1, 256}));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 512, 256}));
  EXPECT_TRUE(group->BindResource(0, BufferView{buffer.Get(), 256, 256}));
  EXPECT_FALSE(group->BindResource(1, buffer.Get()));
  layout.bindings[0].count = 2;
  EXPECT_EQ(group->GetLayout().bindings[0].count, 1u);
  ObjPtr<IBindingGroup> array = device->CreateBindingGroup(layout);
  ASSERT_TRUE(array);
  EXPECT_TRUE(array->BindResource(0, std::vector<IBuffer *>{buffer.Get(), buffer.Get()}));
  EXPECT_FALSE(array->BindResource(0, std::vector<IBuffer *>{buffer.Get(), buffer.Get()}, 1));
}

TEST_P(RhiProgram, BindingUpdatesAreTransactionalAndForkOnlyCapturedVersions) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IBuffer> a = device->CreateBuffer({512});
  ObjPtr<IBuffer> b = device->CreateBuffer({256});
  ObjPtr<IImage> image = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  ASSERT_TRUE(image);
  BindingLayoutDesc layout{{{2, BINDING_UNIFORM_BUFFER, 2}, {7, BINDING_TEXTURE2D}, {9, BINDING_SAMPLER}}};
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(group);
  WithNativeBindingGroup(group.Get(), [&](auto *native) {
    auto initial = native->CurrentVersion();
    const auto *stable_layout = &group->GetLayout();
    EXPECT_FALSE(initial->IsComplete());
    ASSERT_TRUE(group->BindResource(2, std::vector<BufferView>{{a.Get(), 0, 256}}, 1));
    ASSERT_TRUE(group->BindResource(2, BufferView{b.Get()}));
    ASSERT_TRUE(group->BindResource(7, image.Get()));
    ASSERT_TRUE(group->BindResource(9, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{})).Get()));
    EXPECT_TRUE(initial->IsComplete());
    EXPECT_EQ(native->CurrentVersion(), initial);
    // Native validation rejects the second slot; the first must not change either.
    EXPECT_FALSE(group->BindResource(2, std::vector<BufferView>{{a.Get(), 256, 256}, {a.Get(), 1, 256}}));
    EXPECT_EQ(initial->GetReferences()[0][0].Get(), b.Get());
    EXPECT_EQ(initial->GetReferences()[0][1].Get(), a.Get());
    EXPECT_FALSE(group->BindResource(7, b.Get()));
#if !defined(NDEBUG)
    EXPECT_FALSE(group->BindResource(2, image.Get()));
    EXPECT_FALSE(group->BindResource(9, CreateSamplers(device.Get(), {{static_cast<SamplerFilter>(-1)}})));
#endif
    // A command's use-reference is the only reason to fork.
    auto captured = RetainBindingVersion(initial);
    EXPECT_FALSE(group->BindResource(2, BufferView{a.Get(), 1, 256}));
    EXPECT_EQ(native->CurrentVersion(), initial);
    ASSERT_TRUE(group->BindResource(2, BufferView{a.Get(), 256, 256}));
    auto next = native->CurrentVersion();
    EXPECT_NE(next, initial);
    EXPECT_EQ(&group->GetLayout(), stable_layout);
    EXPECT_EQ(captured->GetReferences()[0][0].Get(), b.Get());
    EXPECT_EQ(next->GetReferences()[0][0].Get(), a.Get());
    ASSERT_TRUE(
        group->BindResource(9, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{SAMPLER_FILTER_NEAREST})).Get()));
    EXPECT_EQ(native->CurrentVersion(), next);
    EXPECT_TRUE(bool(captured->GetReferences()[2][0]));
    ASSERT_EQ(captured->GetReferences()[2].size(), 1u);
    EXPECT_EQ(static_cast<ISampler *>(captured->GetReferences()[2][0].Get())->GetDesc().min_filter,
              SAMPLER_FILTER_LINEAR);
    // Capture of the unchanged version shares all descriptors and resources.
    auto again = RetainBindingVersion(next);
    EXPECT_EQ(again.Get(), next);
    again.Reset();
    ASSERT_TRUE(group->BindResource(2, BufferView{a.Get(), 0, 256}));
    EXPECT_EQ(native->CurrentVersion(), next);
    ObjPtr<IBuffer> left = device->CreateBuffer({256});
    ObjPtr<IBuffer> right = device->CreateBuffer({512});
    ASSERT_TRUE(left);
    ASSERT_TRUE(right);
    ObjPtr<IBindingGroup> swap = device->CreateBindingGroup({{{0, BINDING_UNIFORM_BUFFER, 2}}});
    ASSERT_TRUE(swap);
    auto left_ptr = left.Get();
    auto right_ptr = right.Get();
    ASSERT_TRUE(swap->BindResource(0, std::vector<IBuffer *>{left_ptr, right_ptr}));
    left.Release();
    right.Release();
    ASSERT_TRUE(swap->BindResource(0, std::vector<IBuffer *>{right_ptr, left_ptr}));
    EXPECT_EQ(left_ptr->GetDesc().size, 256u);
    EXPECT_EQ(right_ptr->GetDesc().size, 512u);
    group.Release();
    a.Release();
    b.Release();
    image.Release();
    EXPECT_EQ(static_cast<IBuffer *>(captured->GetReferences()[0][0].Get())->GetDesc().size, 256u);
    EXPECT_EQ(static_cast<IImageView *>(captured->GetReferences()[1][0].Get())->BorrowedImage()->GetDesc().width, 1u);
  });
}

TEST_P(RhiProgram, TypedBindingArraysPreserveSparseVersionsAndPartialUpdates) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({512});
  ObjPtr<IImage> first = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, 1});
  ObjPtr<IImage> second = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 2, 2});
  ASSERT_TRUE(buffer);
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  // Unsorted binding numbers and holes exercise cloning without reading unwritten descriptors.
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(
      {{{9, BINDING_SAMPLER, 3}, {2, BINDING_UNIFORM_BUFFER, 3}, {7, BINDING_TEXTURE2D, 3}}});
  ASSERT_TRUE(group);
  WithNativeBindingGroup(group.Get(), [&](auto *native) {
    ASSERT_TRUE(group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 256, 0}}, 1));
    ASSERT_TRUE(group->BindResource(7, std::vector<IImage *>{first.Get()}, 2));
    ASSERT_TRUE(group->BindResource(9, CreateSamplers(device.Get(), {{SAMPLER_FILTER_NEAREST}}), 1));
    auto sparse = RetainBindingVersion(native->CurrentVersion());
    ASSERT_FALSE(sparse->IsComplete());
    ASSERT_TRUE(
        group->BindResource(9, CreateSamplers(device.Get(), {{SAMPLER_FILTER_LINEAR}, {SAMPLER_FILTER_NEAREST}}), 1));
    auto next = native->CurrentVersion();
    EXPECT_NE(next, sparse.Get());
    EXPECT_FALSE(bool(next->GetReferences()[0][0]));
    EXPECT_EQ(next->GetReferences()[0][1].Get(), buffer.Get());
    EXPECT_FALSE(bool(next->GetReferences()[0][2]));
    EXPECT_EQ(static_cast<IImageView *>(next->GetReferences()[1][2].Get())->BorrowedImage(), first.Get());
    EXPECT_TRUE(bool(sparse->GetReferences()[2][1]));
    EXPECT_TRUE(bool(next->GetReferences()[2][1]));
    EXPECT_FALSE(bool(sparse->GetReferences()[2][2]));
    EXPECT_TRUE(bool(next->GetReferences()[2][2]));
    ASSERT_TRUE(group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 0, 256}, {buffer.Get(), 256, 256}}, 0));
    ASSERT_TRUE(group->BindResource(2, std::vector<BufferView>{{buffer.Get(), 0, 256}}, 2));
    ASSERT_TRUE(group->BindResource(7, std::vector<IImage *>{first.Get(), second.Get()}, 0));
    ASSERT_TRUE(group->BindResource(9, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{})).Get()));
    EXPECT_TRUE(next->IsComplete());
    EXPECT_EQ(native->CurrentVersion(), next);
#if !defined(NDEBUG)
    EXPECT_FALSE(group->BindResource(7, std::vector<IImage *>{second.Get(), nullptr}));
    EXPECT_EQ(static_cast<IImageView *>(next->GetReferences()[1][0].Get())->BorrowedImage(), first.Get());
    EXPECT_FALSE(group->BindResource(
        9, CreateSamplers(device.Get(), {{SAMPLER_FILTER_NEAREST}, {static_cast<SamplerFilter>(-1)}})));
#endif
    EXPECT_EQ(native->CurrentVersion(), next);
    // Image array replacement must retain all inputs before dropping any old slot.
    auto first_ptr = first.Get();
    auto second_ptr = second.Get();
    first.Release();
    second.Release();
    ASSERT_TRUE(group->BindResource(7, std::vector<IImage *>{second_ptr, first_ptr}, 0));
    EXPECT_EQ(static_cast<IImageView *>(next->GetReferences()[1][0].Get())->BorrowedImage()->GetDesc().width, 2u);
    EXPECT_EQ(static_cast<IImageView *>(next->GetReferences()[1][1].Get())->BorrowedImage()->GetDesc().width, 1u);
  });
}

TEST_P(RhiProgram, StructuredStridesMustMatchExplicitLayoutAcrossStages) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  const std::string vertex = R"(
    RHI_STRUCTURED_BUFFER(0,0,float4,positions);
    float4 VSMain(uint id:SV_VertexID):SV_Position { return positions[id]; }
  )";
  const std::string fragment = R"(
    RHI_STRUCTURED_BUFFER(0,0,float2,colors);
    float4 PSMain():SV_Target0 { return float4(colors[0],0,1); }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(vertex, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(fragment, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_ALL, 16}}}};
  ObjPtr<IProgram> mismatch = device->CreateProgram(desc);
  EXPECT_FALSE(mismatch);
  // Repeated creation must still reject the incompatible shader.
  mismatch = device->CreateProgram(desc);
  EXPECT_FALSE(mismatch);
  ps = device->CreateShaderFromSource(R"(
    RHI_STRUCTURED_BUFFER(0,0,float4,colors);
    float4 PSMain():SV_Target0 { return colors[0]; }
  )",
                                      "PSMain", SHADER_STAGE_FRAGMENT);
  desc.fragment_shader = ps.Get();
  ObjPtr<IProgram> matching = device->CreateProgram(desc);
  ASSERT_TRUE(matching);

  const std::string source = R"(
    struct Element { float4 color; float scale; };
    RHI_STRUCTURED_BUFFER_ARRAY(0,0,Element,values);
    RHI_RW_STRUCTURED_BUFFER(0,1,Element,outputValues);
    RHI_STRUCTURED_BUFFER(0,2,float4,unusedValues);
    float4 VSMain(uint id:SV_VertexID):SV_Position {
      float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
      return float4(p[id],0,1);
    }
    float4 PSMain():SV_Target0 {
      outputValues[0]=values[1][1];return outputValues[0].color*outputValues[0].scale;
    }
  )";
  vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_STRUCTURED_BUFFER, 2, SHADER_VISIBILITY_FRAGMENT, 20},
                                   {1, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 20},
                                   {2, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16}}}};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  desc.pipeline_layout.groups[0].bindings[0].stride = 32;
  ObjPtr<IProgram> padded = device->CreateProgram(desc);
  EXPECT_FALSE(padded);
}

TEST_P(RhiProgram, StructuredLayoutStrideControlsCompatibilityAndRanges) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  BindingLayoutDesc layout{{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_ALL, 16}}};
  auto other = layout;
  other.bindings[0].stride = 8;
  EXPECT_FALSE(backend::SameBindingLayout(layout, other));
  other.bindings[0].stride = 0;
  EXPECT_FALSE(device->CreateBindingGroup(other));
  ObjPtr<IBuffer> buffer = device->CreateBuffer({256});
  ASSERT_TRUE(buffer);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(group);
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 4, 16}));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 0, 17}));
  EXPECT_TRUE(group->BindResource(0, BufferView{buffer.Get(), 0, 32}));
  layout.bindings[0].type = BINDING_BYTE_ADDRESS_BUFFER;
  other = layout;
  other.bindings[0].stride = 123;
  EXPECT_TRUE(backend::SameBindingLayout(layout, other));
  group = device->CreateBindingGroup(other);
  ASSERT_TRUE(group);
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 1, 4}));
  EXPECT_FALSE(group->BindResource(0, BufferView{buffer.Get(), 0, 3}));
  EXPECT_TRUE(group->BindResource(0, BufferView{buffer.Get(), 0, 4}));

  const std::string source = R"(
    RHI_STRUCTURED_BUFFER(0,0,float2,values);
    float4 VSMain(uint id:SV_VertexID):SV_Position { return float4(values[id],0,1); }
    float4 PSMain():SV_Target0 { return 1; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  layout.bindings[0].type = BINDING_STRUCTURED_BUFFER;
  layout.bindings[0].stride = 8;
  desc.pipeline_layout.groups = {layout};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  ASSERT_TRUE(program);
  layout.bindings[0].stride = 16;
  group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, buffer.Get()));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands);
  ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
  EXPECT_FALSE(commands->CmdBindGroup(0, group.Get()));
}

#if defined(LONGMARCH_VULKAN_ENABLED)
TEST(IBindingGroup, VulkanDescriptorTypesMatchBindingKinds) {
  auto check = [](BindingType type, VkDescriptorType expected) {
    SCOPED_TRACE(type);
    EXPECT_EQ(backend::vulkan::NativeDescriptorType(type), expected);
    EXPECT_EQ(backend::IsImageBinding(type),
              expected == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || expected == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    EXPECT_EQ(backend::IsStorageImageBinding(type), expected == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
  };
  check(BINDING_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
  for (auto type : {BINDING_STRUCTURED_BUFFER, BINDING_RW_STRUCTURED_BUFFER, BINDING_BYTE_ADDRESS_BUFFER,
                    BINDING_RW_BYTE_ADDRESS_BUFFER})
    check(type, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
  for (auto type :
       {BINDING_TEXTURE2D, BINDING_TEXTURE2DARRAY, BINDING_TEXTURE3D, BINDING_TEXTURECUBE, BINDING_TEXTURECUBEARRAY})
    check(type, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
  for (auto type : {BINDING_RW_TEXTURE2D, BINDING_RW_TEXTURE2DARRAY, BINDING_RW_TEXTURE3D})
    check(type, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
  check(BINDING_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLER);
  check(BINDING_ACCELERATION_STRUCTURE, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
}
#endif

#if defined(LONGMARCH_D3D12_ENABLED)
TEST(IBindingGroup, CpuDescriptorsAreFinalBeforeProgramBinding) {
  using namespace backend::d3d12;
  ObjPtr<ICore> core = CreateCore(BACKEND_API_D3D12);
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IBuffer> buffer = device->CreateBuffer({256});
  ASSERT_TRUE(buffer);
  BindingLayoutDesc layout{{{0, BINDING_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_FRAGMENT, 16},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_FRAGMENT}}};
  auto make_program = [&](bool wide) {
    std::string source =
        wide ? "RHI_STRUCTURED_BUFFER(0,0,float4,values);" : "RHI_STRUCTURED_BUFFER(0,0,float2,values);";
    source += "float4 VSMain(uint id:SV_VertexID):SV_Position { return float4(0,0,0,1); }";
    source += wide ? "float4 PSMain():SV_Target0 { return values[0]; }"
                   : "float4 PSMain():SV_Target0 { return float4(values[0],0,1); }";
    ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
    ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
    ProgramDesc desc;
    desc.vertex_shader = vs.Get();
    desc.fragment_shader = ps.Get();
    desc.pipeline_layout.groups = {layout};
    desc.pipeline_layout.groups[0].bindings[0].stride = wide ? 16 : 8;
    return ObjPtr<IProgram>(device->CreateProgram(desc));
  };
  auto wide = make_program(true);
  auto narrow = make_program(false);
  auto same = make_program(true);
  ASSERT_TRUE(wide);
  ASSERT_TRUE(narrow);
  ASSERT_TRUE(same);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(group);
  ASSERT_TRUE(group->BindResource(0, buffer.Get()));
  ASSERT_TRUE(group->BindResource(1, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{})).Get()));
  auto native = rhi::QueryInterfacePtr<backend::d3d12::ID3D12BindingGroup>(group.Get()).Get();
  auto version = rhi::QueryInterfacePtr<ID3D12BindingVersion>(native->CurrentVersion()).Get();
  auto a = version->ResourceDescriptors();
  ASSERT_TRUE(a);
  EXPECT_EQ(a->Heap()->GetDesc().Flags, D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
  EXPECT_EQ(version->SamplerDescriptors()->Heap()->GetDesc().Flags, D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
  auto sampler = version->SamplerDescriptors()->CPU().ptr;
  ObjPtr<ICommandContext> first = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ObjPtr<ICommandContext> second = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  ASSERT_TRUE(first->CmdBindProgram(wide.Get()));
  ASSERT_TRUE(first->CmdBindGroup(0, group.Get()));
  ASSERT_TRUE(second->CmdBindProgram(same.Get()));
  ASSERT_TRUE(second->CmdBindGroup(0, group.Get()));
  EXPECT_EQ(native->CurrentVersion(), version);
  EXPECT_EQ(version->ResourceDescriptors(), a);
  EXPECT_EQ(version->SamplerDescriptors()->CPU().ptr, sampler);
  ASSERT_TRUE(
      group->BindResource(1, ObjPtr<ISampler>(device->CreateSampler(SamplerDesc{SAMPLER_FILTER_NEAREST})).Get()));
  auto replacement = rhi::QueryInterfacePtr<ID3D12BindingVersion>(native->CurrentVersion()).Get();
  EXPECT_NE(replacement, version);
  EXPECT_NE(replacement->SamplerDescriptors()->CPU().ptr, sampler);
  EXPECT_EQ(version->ResourceDescriptors(), a);
  ObjPtr<ICommandContext> rejected = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(rejected);
  ASSERT_TRUE(rejected->CmdBindProgram(narrow.Get()));
  EXPECT_FALSE(rejected->CmdBindGroup(0, group.Get()));
  // Discarding recorded commands must return their version leases, without submission.
  first.Release();
  second.Release();
}
#endif

TEST_P(RhiProgram, InvalidBlendStateFailsCreation) {
  ObjPtr<ICore> core = CreateCore(GetParam());
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  const std::string source = R"(
    float4 VSMain(uint id:SV_VertexID):SV_Position { return float4(0,0,0,1); }
    float4 PSMain():SV_Target0 { return 1; }
  )";
  ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
  ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
  ProgramDesc desc;
  desc.vertex_shader = vs.Get();
  desc.fragment_shader = ps.Get();
  desc.blend_states = {true, true};
  ObjPtr<IProgram> program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
  desc.blend_states = {true};
  desc.blend_states[0].src_color = static_cast<BlendFactor>(-1);
  program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
  desc.blend_states = {true};
  desc.blend_states[0].alpha_op = static_cast<BlendOp>(99);
  program = device->CreateProgram(desc);
  EXPECT_FALSE(program);
}

INSTANTIATE_TEST_SUITE_P(Backends, RhiProgram, testing::ValuesIn(program_backends));
}  // namespace grassland::rhi

#endif
