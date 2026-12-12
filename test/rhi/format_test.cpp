#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "grassland/rhi/rhi.h"
#include "grassland/rhi/rhi_image.h"
#include "native_image_test_util.h"

namespace grassland::rhi {
namespace {
struct FormatCase {
  ImageFormat format;
  uint32_t channels, bytes;
};

const FormatCase formats[] = {
    {IMAGE_FORMAT_R8_UINT, 1, 1},          {IMAGE_FORMAT_R8_INT, 1, 1},
    {IMAGE_FORMAT_R8_UNORM, 1, 1},         {IMAGE_FORMAT_R8G8_UINT, 2, 1},
    {IMAGE_FORMAT_R8G8_INT, 2, 1},         {IMAGE_FORMAT_R8G8_UNORM, 2, 1},
    {IMAGE_FORMAT_R8G8B8_UINT, 3, 1},      {IMAGE_FORMAT_R8G8B8_INT, 3, 1},
    {IMAGE_FORMAT_R8G8B8_UNORM, 3, 1},     {IMAGE_FORMAT_R8G8B8A8_UINT, 4, 1},
    {IMAGE_FORMAT_R8G8B8A8_INT, 4, 1},     {IMAGE_FORMAT_R8G8B8A8_UNORM, 4, 1},
    {IMAGE_FORMAT_R32_UINT, 1, 4},         {IMAGE_FORMAT_R32_INT, 1, 4},
    {IMAGE_FORMAT_R32_SFLOAT, 1, 4},       {IMAGE_FORMAT_R32G32_UINT, 2, 4},
    {IMAGE_FORMAT_R32G32_INT, 2, 4},       {IMAGE_FORMAT_R32G32_SFLOAT, 2, 4},
    {IMAGE_FORMAT_R32G32B32_UINT, 3, 4},   {IMAGE_FORMAT_R32G32B32_INT, 3, 4},
    {IMAGE_FORMAT_R32G32B32_SFLOAT, 3, 4}, {IMAGE_FORMAT_R32G32B32A32_UINT, 4, 4},
    {IMAGE_FORMAT_R32G32B32A32_INT, 4, 4}, {IMAGE_FORMAT_R32G32B32A32_SFLOAT, 4, 4},
};
}  // namespace

class RhiFormats : public testing::TestWithParam<BackendAPI> {};

TEST_P(RhiFormats, ColorUploadsAndSubrectangleDownloadsPreserveNativeBytes) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  for (auto c : formats) {
    SCOPED_TRACE(to_string(c.format));
    EXPECT_EQ(ImageFormatSize(c.format), c.channels * c.bytes);
    ObjPtr<IImage> image = device->CreateImage({11, 7, c.format});
    if (c.channels == 3 && !image)
      continue;  // Three-channel textures are not required by every native API.
    ASSERT_TRUE(image);
    const auto pixel = c.channels * c.bytes, pitch = 11 * pixel + 16;
    std::vector<uint8_t> source(pitch * 7);
    // Finite float bit patterns and nontrivial integer channel bytes.
    for (size_t i = 0; i < source.size(); ++i)
      source[i] = uint8_t(i % 61 + 1);
    ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
    ASSERT_TRUE(commands->CmdUploadImage(image.Get(), source.data(), pitch));
    ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {2, 1, 5, 3});
    ASSERT_TRUE(token);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    ASSERT_EQ(token->GetSize(), 5 * 3 * pixel);
    std::vector<uint8_t> actual(token->GetSize());
    ASSERT_TRUE(token->CopyTo(actual.data(), actual.size()));
    for (int y = 0; y < 3; ++y)
      EXPECT_EQ(std::memcmp(actual.data() + y * 5 * pixel, source.data() + (y + 1) * pitch + 2 * pixel, 5 * pixel), 0);
  }
}

TEST_P(RhiFormats, IntegerClearsUseNumericValuesForTransferAndRenderPass) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  for (auto c : formats) {
    const bool signed_integer = IsSignedIntegerFormat(c.format);
    if (!signed_integer && !IsUnsignedIntegerFormat(c.format))
      continue;
    SCOPED_TRACE(to_string(c.format));
    ObjPtr<IImage> image = device->CreateImage({8, 8, c.format});
    if (c.channels == 3 && !image)
      continue;
    ASSERT_TRUE(image);
    ClearValue values;
    if (signed_integer)
      values = c.bytes == 1 ? ClearValue{-7, 23, -65, 101} : ClearValue{-16777217, INT32_MAX, INT32_MIN, 16777217};
    else
      values =
          c.bytes == 1 ? ClearValue{7u, 23u, 65u, 255u} : ClearValue{UINT32_MAX, 16777217u, 0x80000001u, 0x12345678u};
    for (bool render_pass : {false, true}) {
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      if (GetParam() == BACKEND_API_D3D12 && !NativeImageSupportsStorage(image.Get())) {
        if (render_pass)
          EXPECT_FALSE(commands->CmdBeginRendering(
              {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, values.color}}}));
        else
          EXPECT_FALSE(commands->CmdClearImage(image.Get(), values));
        EXPECT_FALSE(commands->Submit());
        continue;
      }
      if (render_pass) {
        ASSERT_TRUE(commands->CmdBeginRendering(
            {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, values.color}}}));
        ASSERT_TRUE(commands->CmdEndRendering());
      } else {
        ASSERT_TRUE(commands->CmdClearImage(image.Get(), values));
      }
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {3, 2, 1, 1});
      ASSERT_TRUE(token);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::array<uint8_t, 16> actual{};
      ASSERT_TRUE(token->CopyTo(actual.data(), actual.size()));
      for (uint32_t i = 0; i < c.channels; ++i) {
        const auto expected = signed_integer ? static_cast<uint32_t>(values.color.int32[i]) : values.color.uint32[i];
        if (c.bytes == 1)
          EXPECT_EQ(actual[i], static_cast<uint8_t>(expected));
        else {
          uint32_t v;
          std::memcpy(&v, actual.data() + 4 * i, 4);
          EXPECT_EQ(v, expected);
        }
      }
    }
  }
}

TEST_P(RhiFormats, FloatClearValuesPreserveFloatAndNormalizedColors) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  for (auto c : formats) {
    if (IsSignedIntegerFormat(c.format) || IsUnsignedIntegerFormat(c.format))
      continue;
    SCOPED_TRACE(to_string(c.format));
    ObjPtr<IImage> image = device->CreateImage({7, 5, c.format});
    if (c.channels == 3 && !image)
      continue;
    ASSERT_TRUE(image);
    const ClearValue value =
        c.bytes == 1 ? ClearValue{0.25f, 0.5f, 0.75f, 1.0f} : ClearValue{-1.25f, 0.5f, 16777216.0f, 4.0f};
    for (bool render_pass : {false, true}) {
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      if (render_pass) {
        ASSERT_TRUE(commands->CmdBeginRendering(
            {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, value.color}}}));
        ASSERT_TRUE(commands->CmdEndRendering());
      } else
        ASSERT_TRUE(commands->CmdClearImage(image.Get(), value));
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {2, 1, 1, 1});
      ASSERT_TRUE(token);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::array<uint8_t, 16> pixel{};
      ASSERT_TRUE(token->CopyTo(pixel.data(), pixel.size()));
      for (uint32_t channel = 0; channel < c.channels; ++channel) {
        if (c.bytes == 1)
          EXPECT_NEAR(pixel[channel], value.color.float32[channel] * 255, 0.5f);
        else {
          float actual;
          std::memcpy(&actual, pixel.data() + channel * 4, 4);
          EXPECT_FLOAT_EQ(actual, value.color.float32[channel]);
        }
      }
    }
  }
}

TEST_P(RhiFormats, D16DepthSubrectangleKeepsTwoBytePixels) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IImage> image = device->CreateImage({13, 7, IMAGE_FORMAT_D16_UNORM});
  ASSERT_TRUE(image);
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  RenderingInfo info;
  info.depth_stencil.image = image.Get();
  info.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
  info.depth_stencil.clear_value.depth = 0.25f;
  ASSERT_TRUE(commands->CmdBeginRendering(info));
  ASSERT_TRUE(commands->CmdEndRendering());
  ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {3, 2, 5, 3});
  ASSERT_TRUE(token);
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  ASSERT_EQ(token->GetSize(), 30);
  std::array<uint16_t, 15> actual{};
  ASSERT_TRUE(token->CopyTo(actual.data(), sizeof(actual)));
  for (auto value : actual)
    EXPECT_NEAR(value, 16384, 1);
}

TEST_P(RhiFormats, FloatSignedAndUnsignedVertexInputsRenderEveryDimension) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IImage> image = device->CreateImage({8, 8, IMAGE_FORMAT_R8G8B8A8_UNORM});
  ASSERT_TRUE(image);
  for (int kind = 0; kind < 3; ++kind) {
    for (uint32_t n = 1; n <= 4; ++n) {
      const auto type = static_cast<InputType>(kind * 4 + n - 1);
      SCOPED_TRACE(to_string(type));
      EXPECT_EQ(InputTypeSize(type), n * 4);
      const std::string scalar = kind == 0 ? "float" : kind == 1 ? "int" : "uint";
      const std::string vector = scalar + (n == 1 ? "" : std::to_string(n));
      std::string expression;
      for (uint32_t j = 0; j < n; ++j) {
        if (j)
          expression += " && ";
        const int value = kind == 1 ? -int(j + 2) : int(j + 2);
        expression +=
            "input.value" + (n == 1 ? std::string{} : "." + std::string(1, "xyzw"[j])) + " == " + std::to_string(value);
      }
      const std::string source = "struct Input { RHI_INPUT(0," + vector + ",value); };" + R"(
        struct Output { float4 position:SV_Position; float ok:TEXCOORD0; };
        Output VSMain(Input input, uint id:SV_VertexID) {
          float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
          Output o; o.position=float4(p[id],0,1); o.ok=()" +
                                 expression + R"() ? 1.0 : 0.0; return o;
        }
        float4 PSMain(Output o):SV_Target0 { return float4(0,o.ok,0,1); }
      )";
      ObjPtr<IShader> vs = device->CreateShaderFromSource(source, "VSMain", SHADER_STAGE_VERTEX);
      ObjPtr<IShader> ps = device->CreateShaderFromSource(source, "PSMain", SHADER_STAGE_FRAGMENT);
      ProgramDesc desc;
      desc.vertex_shader = vs.Get();
      desc.fragment_shader = ps.Get();
      desc.vertex_bindings = {{n * 4, false}};
      desc.vertex_attributes = {{0, 0, type, 0}};
      ObjPtr<IProgram> program = device->CreateProgram(desc);
      ASSERT_TRUE(program);
      std::vector<uint32_t> vertices(n * 3);
      for (uint32_t v = 0; v < 3; ++v)
        for (uint32_t j = 0; j < n; ++j) {
          if (kind == 0) {
            float value = float(j + 2);
            std::memcpy(&vertices[v * n + j], &value, 4);
          } else
            vertices[v * n + j] = kind == 1 ? uint32_t(-int(j + 2)) : j + 2;
        }
      ObjPtr<IBuffer> buffer = device->CreateBuffer({vertices.size() * 4});
      ASSERT_TRUE(buffer);
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands->CmdUploadBuffer(buffer.Get(), 0, vertices.data(), vertices.size() * 4));
      ASSERT_TRUE(commands->CmdBindProgram(program.Get()));
      ASSERT_TRUE(commands->CmdBindVertexBuffer(0, buffer.Get()));
      ASSERT_TRUE(commands->CmdBeginRendering(
          {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, {0, 0, 0, 1}}}}));
      ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 8, 0, 1}));
      ASSERT_TRUE(commands->CmdSetScissor({0, 0, 8, 8}));
      ASSERT_TRUE(commands->CmdDraw(3));
      ASSERT_TRUE(commands->CmdEndRendering());
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {4, 4, 1, 1});
      ASSERT_TRUE(token);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::array<uint8_t, 4> pixel{};
      ASSERT_TRUE(token->CopyTo(pixel.data(), pixel.size()));
      EXPECT_EQ(pixel, (std::array<uint8_t, 4>{0, 255, 0, 255}));
    }
  }
}

TEST_P(RhiFormats, IntegerStorageWritesAndRenderTargetsPreserveValues) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  for (auto c : formats) {
    const bool signed_integer = IsSignedIntegerFormat(c.format);
    if (!signed_integer && !IsUnsignedIntegerFormat(c.format))
      continue;
    SCOPED_TRACE(to_string(c.format));
    ObjPtr<IImage> image = device->CreateImage({8, 8, c.format});
    if (c.channels == 3 && !image)
      continue;
    ASSERT_TRUE(image);
    const std::string scalar = signed_integer ? "int" : "uint";
    const std::string type = scalar + (c.channels == 1 ? "" : std::to_string(c.channels));
    const std::string literal = signed_integer ? "-17" : c.bytes == 4 ? "0xfedcba98u" : "201u";
    const std::string value = type + "(" + literal + ")";
    const std::string image_format = std::string(c.channels == 1   ? "r"
                                                 : c.channels == 2 ? "rg"
                                                                   : "rgba") +
                                     std::to_string(c.bytes * 8) + (signed_integer ? "i" : "ui");
    const std::string source =
        "[[vk::image_format(\"" + image_format + "\")]] RHI_RW_TEXTURE2D(0,0," + type + ", target);\n" +
        "[numthreads(8,8,1)] void CSMain(uint3 id:SV_DispatchThreadID) { target[id.xy]=" + value + "; }\n" +
        "float4 VSMain(uint id:SV_VertexID):SV_Position { float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};return float4(p[id],0,1); }\n" +
        type + " PSMain():SV_Target0 { return " + value + "; }";
    ObjPtr<IShader> cs = device->CreateShaderFromSource(source, "CSMain", SHADER_STAGE_COMPUTE);
    ComputeProgramDesc cd;
    cd.compute_shader = cs.Get();
    cd.pipeline_layout.groups = {{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}}};
    ObjPtr<IComputeProgram> compute = device->CreateComputeProgram(cd);
    ASSERT_TRUE(compute);
    ObjPtr<IBindingGroup> group = device->CreateBindingGroup(cd.pipeline_layout.groups[0]);
    ASSERT_TRUE(group && group->BindResource(0, image.Get()));
    ObjPtr<IShader> vs =
        device->CreateShaderFromSource(source.substr(source.find("float4 VSMain")), "VSMain", SHADER_STAGE_VERTEX);
    ObjPtr<IShader> ps =
        device->CreateShaderFromSource(source.substr(source.find("float4 VSMain")), "PSMain", SHADER_STAGE_FRAGMENT);
    ProgramDesc pd;
    pd.vertex_shader = vs.Get();
    pd.fragment_shader = ps.Get();
    pd.color_formats = {c.format};
    ObjPtr<IProgram> graphics = device->CreateProgram(pd);
    ASSERT_TRUE(graphics);
    ClearValue zero;
    if (signed_integer)
      zero.color.int32 = {};
    else
      zero.color.uint32 = {};
    for (bool storage : {true, false}) {
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      // Initialize attachment metadata before using a newly allocated image as storage.
      ASSERT_TRUE(commands->CmdClearImage(image.Get(), zero));
      if (storage) {
        ASSERT_TRUE(commands->CmdBindComputeProgram(compute.Get()));
        ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
        ASSERT_TRUE(commands->CmdDispatch(1));
      } else {
        ASSERT_TRUE(commands->CmdBindProgram(graphics.Get()));
        ASSERT_TRUE(commands->CmdBeginRendering(
            {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, zero.color}}}));
        ASSERT_TRUE(commands->CmdSetViewport({0, 0, 8, 8, 0, 1}));
        ASSERT_TRUE(commands->CmdSetScissor({0, 0, 8, 8}));
        ASSERT_TRUE(commands->CmdDraw(3));
        ASSERT_TRUE(commands->CmdEndRendering());
      }
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {4, 4, 1, 1});
      ASSERT_TRUE(token);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::array<uint8_t, 16> actual{};
      ASSERT_TRUE(token->CopyTo(actual.data(), actual.size()));
      for (uint32_t i = 0; i < c.channels; ++i) {
        if (c.bytes == 1)
          EXPECT_EQ(actual[i], signed_integer ? uint8_t(-17) : uint8_t(201));
        else {
          uint32_t v;
          std::memcpy(&v, actual.data() + 4 * i, 4);
          EXPECT_EQ(v, signed_integer ? uint32_t(-17) : 0xfedcba98u);
        }
      }
    }
  }
}

TEST_P(RhiFormats, ClearValueSelectsDepthForStandaloneAndRendering) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  // Stencil rendering is tested through color output; do not read back stencil images.
  for (auto format : {IMAGE_FORMAT_D16_UNORM, IMAGE_FORMAT_D32_SFLOAT}) {
    SCOPED_TRACE(to_string(format));
    ObjPtr<IImage> image = device->CreateImage({7, 5, format});
    ASSERT_TRUE(image);
    for (bool render_pass : {false, true}) {
      ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
      ASSERT_TRUE(commands);
      const ClearValue value{ClearDepthStencilValue{0.25f, 0xa5}};
      ASSERT_TRUE(commands->CmdClearImage(image.Get(), ClearDepthStencilValue{0.75f, 0x12}));
      if (render_pass) {
        RenderingInfo info;
        info.depth_stencil.image = image.Get();
        info.depth_stencil.depth_load_op = ATTACHMENT_LOAD_OP_CLEAR;
        info.depth_stencil.clear_value = value.depth_stencil;
        ASSERT_TRUE(commands->CmdBeginRendering(info));
        ASSERT_TRUE(commands->CmdEndRendering());
      } else
        ASSERT_TRUE(commands->CmdClearImage(image.Get(), value));
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {2, 1, 3, 2});
      ASSERT_TRUE(token);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      std::vector<uint8_t> pixels(token->GetSize());
      ASSERT_TRUE(token->CopyTo(pixels.data(), pixels.size()));
      for (size_t i = 0; i < 6; ++i) {
        if (format == IMAGE_FORMAT_D16_UNORM) {
          uint16_t depth;
          std::memcpy(&depth, pixels.data() + 2 * i, 2);
          EXPECT_NEAR(depth, 16384, 1);
        } else {
          float depth;
          std::memcpy(&depth, pixels.data() + 4 * i, 4);
          EXPECT_FLOAT_EQ(depth, 0.25f);
        }
      }
    }
  }
}

TEST_P(RhiFormats, IntegerClearsPreserveBoundDescriptorTablesAndOrderWrites) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IImage> image = device->CreateImage({4, 4, IMAGE_FORMAT_R32_UINT});
  ASSERT_TRUE(image);
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_RW_TEXTURE2D(0, 0, uint, target);
    [numthreads(4, 4, 1)] void CSMain(uint3 id:SV_DispatchThreadID) {
      target[id.xy] += 1u;
    }
  )",
                                                          "CSMain", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader);
  ComputeProgramDesc desc;
  desc.compute_shader = shader.Get();
  desc.pipeline_layout.groups = {{{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram(desc);
  ASSERT_TRUE(program);
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(desc.pipeline_layout.groups[0]);
  ASSERT_TRUE(group && group->BindResource(0, image.Get()));
  ObjPtr<ICommandContext> commands = ObjPtr<IQueue>(device->GetQueue(QUEUE_TYPE_MAIN))->CreateCommandContext();
  ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()));
  ASSERT_TRUE(commands->CmdBindGroup(0, group.Get()));
  std::array<ObjPtr<IDownloadToken>, 4> tokens;
  for (uint32_t i = 0; i < tokens.size(); ++i) {
    ClearValue value;
    value.color.uint32 = {0x80000001u + i * 4, 0, 0, 0};
    if (i % 2) {
      ASSERT_TRUE(commands->CmdBeginRendering(
          {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, value.color}}}));
      ASSERT_TRUE(commands->CmdEndRendering());
    } else
      ASSERT_TRUE(commands->CmdClearImage(image.Get(), value));
    // Keep the same program/group bound across the clear, including its heap changes.
    ASSERT_TRUE(commands->CmdDispatch(1));
    tokens[i] = commands->CmdDownloadImage(image.Get());
    ASSERT_TRUE(tokens[i]);
  }
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(done && done->WaitHost());
  for (uint32_t i = 0; i < tokens.size(); ++i) {
    std::array<uint32_t, 16> pixels{};
    ASSERT_TRUE(tokens[i]->CopyTo(pixels.data(), sizeof(pixels)));
    for (auto pixel : pixels)
      EXPECT_EQ(pixel, 0x80000002u + i * 4);
  }
}

TEST(RhiBlockLayout, SizesAreInTexelsButTransfersUseWholeBlocks) {
  EXPECT_EQ(ImageFormatSize(IMAGE_FORMAT_BC1_UNORM), 0u);
  EXPECT_EQ(ImageRowBytes(IMAGE_FORMAT_BC1_UNORM, 5), 16u);
  EXPECT_EQ(ImageRowBytes(IMAGE_FORMAT_BC4_SNORM, 1), 8u);
  EXPECT_EQ(ImageRowBytes(IMAGE_FORMAT_BC6H_SFLOAT, UINT32_MAX), 1ull << 34);
  EXPECT_EQ(ImageRowCount(IMAGE_FORMAT_BC3_UNORM, 9), 3u);
  EXPECT_EQ(ImageRowCount(IMAGE_FORMAT_BC7_SRGB, 1), 1u);
  EXPECT_EQ(ImageRowBytes(IMAGE_FORMAT_B8G8R8A8_SRGB, 5), 20u);
  EXPECT_EQ(ImageRowCount(IMAGE_FORMAT_R8G8B8A8_SRGB, 9), 9u);
  ImageDesc resolved;
  EXPECT_FALSE(NormalizeImageDesc({7, 4, IMAGE_FORMAT_BC2_UNORM}, resolved));
  EXPECT_FALSE(NormalizeImageDesc({4, 6, IMAGE_FORMAT_BC5_SNORM}, resolved));
}

TEST_P(RhiFormats, CompressedMipTailsKeepFacesAndLayersIndependent) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  constexpr auto format = IMAGE_FORMAT_BC1_SRGB;
  if (!device->GetPhysicalDevice().format_features[format].sampled)
    GTEST_SKIP() << "BC1 sRGB sampling unavailable";
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  EXPECT_FALSE(ObjPtr<IImage>(device->CreateImage({8, 8, format, 1, IMAGE_TYPE_3D, 2})));
  for (auto type : {IMAGE_TYPE_CUBE, IMAGE_TYPE_2D_ARRAY}) {
    SCOPED_TRACE(type);
    ObjPtr<IImage> image = device->CreateImage({8, 8, format, 0, type, 6});
    ASSERT_TRUE(image);
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands);
    // A 1x1 tail still occupies one whole BC1 block. Each slice has a distinct endpoint.
    std::array<std::array<uint8_t, 8>, 6> blocks{};
    std::array<ObjPtr<IDownloadToken>, 6> reads;
    for (uint32_t layer = 0; layer < blocks.size(); ++layer) {
      blocks[layer][0] = uint8_t(1 + layer);
      ASSERT_TRUE(commands->CmdUploadImage(image.Get(), blocks[layer].data(), 8, 3, layer));
    }
    for (uint32_t layer = 0; layer < reads.size(); ++layer) {
      reads[layer] = commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, 3, layer});
      ASSERT_TRUE(reads[layer]);
    }
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(done && done->WaitHost());
    for (uint32_t layer = 0; layer < reads.size(); ++layer) {
      std::array<uint8_t, 8> actual{};
      ASSERT_EQ(reads[layer]->GetSize(), actual.size());
      ASSERT_TRUE(reads[layer]->CopyTo(actual.data(), actual.size()));
      EXPECT_EQ(actual, blocks[layer]);
    }
  }
}

TEST_P(RhiFormats, BlockRowsPreservePaddedUploadsEdgeRegionsAndMipTails) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  for (int i = IMAGE_FORMAT_R8G8B8A8_SRGB; i <= IMAGE_FORMAT_BC7_SRGB; ++i) {
    const auto format = static_cast<ImageFormat>(i);
    SCOPED_TRACE(ImageFormatName(format));
    const auto &feature = device->GetPhysicalDevice().format_features[i];
    ObjPtr<IImage> image = device->CreateImage({12, 8, format, 0});
    if (!feature.sampled) {
      EXPECT_FALSE(image);
      continue;
    }
    ASSERT_TRUE(image);
    EXPECT_FALSE(feature.storage);
    EXPECT_FALSE(feature.mip_compute_generation);
    EXPECT_FALSE(NativeImageSupportsStorage(image.Get()));
    ObjPtr<IBindingGroup> rw = device->CreateBindingGroup({{{0, BINDING_RW_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE}}});
    ASSERT_TRUE(rw);
    EXPECT_FALSE(rw->BindResource(0, image.Get()));
    if (IsBlockCompressed(format)) {
      ObjPtr<ICommandContext> clear = queue->CreateCommandContext();
      ASSERT_TRUE(clear);
      EXPECT_FALSE(clear->CmdClearImage(image.Get(), {}));
      ObjPtr<ICommandContext> render = queue->CreateCommandContext();
      ASSERT_TRUE(render);
      EXPECT_FALSE(render->CmdBeginRendering({{{image.Get()}}}));
      ObjPtr<ICommandContext> invalid = queue->CreateCommandContext();
      ASSERT_TRUE(invalid);
      EXPECT_FALSE(invalid->CmdDownloadImage(image.Get(), {1, 0, 4, 4}));
      ObjPtr<ICommandContext> partial = queue->CreateCommandContext();
      ASSERT_TRUE(partial);
      EXPECT_FALSE(partial->CmdDownloadImage(image.Get(), {4, 0, 3, 4}));
      ObjPtr<ICommandContext> short_row = queue->CreateCommandContext();
      ASSERT_TRUE(short_row);
      uint8_t data[96]{};
      EXPECT_FALSE(short_row->CmdUploadImage(image.Get(), data, 1));
    }
    for (uint32_t mip = 0; mip < 4; ++mip) {
      SCOPED_TRACE(mip);
      const uint32_t width = 12 >> mip, height = 8 >> mip;
      const uint64_t packed = ImageRowBytes(format, width), pitch = packed + 7;
      const uint32_t rows = ImageRowCount(format, height);
      std::vector<uint8_t> data(pitch * rows);
      for (size_t j = 0; j < data.size(); ++j)
        data[j] = uint8_t(j * 17 + i + mip);
      ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
      ASSERT_TRUE(commands && commands->CmdUploadImage(image.Get(), data.data(), pitch, mip));
      ObjPtr<IDownloadToken> all = commands->CmdDownloadImage(image.Get(), {0, 0, 0, 0, mip});
      ASSERT_TRUE(all);
      const uint32_t x = width > 4 ? 4 : 0, y = height > 4 ? 4 : 0;
      ObjPtr<IDownloadToken> edge = commands->CmdDownloadImage(image.Get(), {x, y, 0, 0, mip});
      ASSERT_TRUE(edge);
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && done->WaitHost());
      ASSERT_EQ(all->GetSize(), packed * rows);
      std::vector<uint8_t> actual(all->GetSize());
      ASSERT_TRUE(all->CopyTo(actual.data(), actual.size()));
      for (uint32_t row = 0; row < rows; ++row)
        EXPECT_EQ(std::memcmp(actual.data() + row * packed, data.data() + row * pitch, packed), 0);
      const auto edge_bytes = ImageRowBytes(format, width - x);
      ASSERT_EQ(edge->GetSize(), edge_bytes * ImageRowCount(format, height - y));
      ASSERT_TRUE(edge->CopyTo(actual.data(), actual.size()));
      for (uint32_t row = 0; row < ImageRowCount(format, height - y); ++row)
        EXPECT_EQ(
            std::memcmp(actual.data() + row * edge_bytes,
                        data.data() + (row + ImageRowCount(format, y)) * pitch + ImageRowBytes(format, x), edge_bytes),
            0);
    }
  }
}

TEST_P(RhiFormats, NativeSamplingDecodesBCAndSRGBButLeavesAlphaLinear) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IShader> shader = device->CreateShaderFromSource(R"(
    RHI_TEXTURE2D(0,0,float4,image);
    RHI_SAMPLER(0,1,sampling);
    RHI_RW_STRUCTURED_BUFFER(0,2,float4,output);
    [numthreads(1,1,1)] void Main() {output[0]=image.SampleLevel(sampling,float2(.5,.5),0);}
  )",
                                                          "Main", SHADER_STAGE_COMPUTE);
  ASSERT_TRUE(shader && queue);
  BindingLayoutDesc layout{{{0, BINDING_TEXTURE2D, 1, SHADER_VISIBILITY_COMPUTE},
                            {1, BINDING_SAMPLER, 1, SHADER_VISIBILITY_COMPUTE},
                            {2, BINDING_RW_STRUCTURED_BUFFER, 1, SHADER_VISIBILITY_COMPUTE, 16}}};
  ObjPtr<IComputeProgram> program = device->CreateComputeProgram({shader.Get(), {{layout}}});
  ObjPtr<ISampler> sampler = device->CreateSampler({SAMPLER_FILTER_NEAREST});
  ObjPtr<IBuffer> output = device->CreateBuffer({16});
  ObjPtr<IBindingGroup> group = device->CreateBindingGroup(layout);
  ASSERT_TRUE(program && sampler && output && group);
  ASSERT_TRUE(group->BindResource(1, sampler.Get()) && group->BindResource(2, output.Get()));

  // All indices select endpoint zero. BC6H uses one-subset mode 11, BC7 mode 6.
  struct Sample {
    ImageFormat format;
    std::array<uint8_t, 16> block;
    std::array<float, 4> expected;
  };

  const Sample samples[] = {
      {IMAGE_FORMAT_R8G8B8A8_SRGB, {128, 64, 192, 128}, {.216f, .051f, .527f, .502f}},
      {IMAGE_FORMAT_B8G8R8A8_SRGB, {192, 64, 128, 128}, {.216f, .051f, .527f, .502f}},
      {IMAGE_FORMAT_BC1_UNORM, {0x10, 0x84}, {.518f, .51f, .518f, 1}},
      {IMAGE_FORMAT_BC1_SRGB, {0x10, 0x84}, {.231f, .223f, .231f, 1}},
      {IMAGE_FORMAT_BC2_UNORM,
       {0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x10, 0x84},
       {.518f, .51f, .518f, .533f}},
      {IMAGE_FORMAT_BC2_SRGB,
       {0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x10, 0x84},
       {.231f, .223f, .231f, .533f}},
      {IMAGE_FORMAT_BC3_UNORM, {128, 0, 0, 0, 0, 0, 0, 0, 0x10, 0x84}, {.518f, .51f, .518f, .502f}},
      {IMAGE_FORMAT_BC3_SRGB, {128, 0, 0, 0, 0, 0, 0, 0, 0x10, 0x84}, {.231f, .223f, .231f, .502f}},
      {IMAGE_FORMAT_BC4_UNORM, {128}, {.502f, 0, 0, 1}},
      {IMAGE_FORMAT_BC4_SNORM, {192}, {-.504f, 0, 0, 1}},
      {IMAGE_FORMAT_BC5_UNORM, {128, 0, 0, 0, 0, 0, 0, 0, 64}, {.502f, .251f, 0, 1}},
      {IMAGE_FORMAT_BC5_SNORM, {192, 0, 0, 0, 0, 0, 0, 0, 64}, {-.504f, .504f, 0, 1}},
      // Mode 11 endpoints 495 (unsigned) and -248 (signed) unquantize
      // to half-float bit patterns 0x3bff and 0xbc2f respectively.
      {IMAGE_FORMAT_BC6H_UFLOAT, {0xe3, 0x3d}, {.99951171875f, 0, 0, 1}},
      {IMAGE_FORMAT_BC6H_SFLOAT, {0x03, 0x61}, {-1.0458984375f, 0, 0, 1}},
      {IMAGE_FORMAT_BC7_UNORM, {0x40, 0x20, 0, 0x08, 0, 2, 0x80, 0}, {.502f, .502f, .502f, .502f}},
      {IMAGE_FORMAT_BC7_SRGB, {0x40, 0x20, 0, 0x08, 0, 2, 0x80, 0}, {.216f, .216f, .216f, .502f}},
  };
  for (const auto &sample : samples) {
    SCOPED_TRACE(ImageFormatName(sample.format));
    if (!device->GetPhysicalDevice().format_features[sample.format].sampled) {
      EXPECT_TRUE(IsBlockCompressed(sample.format));
      continue;
    }
    const uint32_t side = IsBlockCompressed(sample.format) ? 4 : 1;
    ObjPtr<IImage> image = device->CreateImage({side, side, sample.format});
    ASSERT_TRUE(image && group->BindResource(0, image.Get()));
    ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
    ASSERT_TRUE(commands &&
                commands->CmdUploadImage(image.Get(), sample.block.data(), ImageRowBytes(sample.format, side)));
    ASSERT_TRUE(commands->CmdBindComputeProgram(program.Get()) && commands->CmdBindGroup(0, group.Get()));
    ASSERT_TRUE(commands->CmdDispatch(1));
    ObjPtr<IDownloadToken> download = commands->CmdDownloadBuffer(output.Get(), 0, 16);
    ObjPtr<ISubmissionToken> done = commands->Submit();
    ASSERT_TRUE(download && done && done->WaitHost());
    float actual[4]{};
    ASSERT_TRUE(download->CopyTo(actual, sizeof(actual)));
    for (int c = 0; c < 4; ++c)
      EXPECT_NEAR(actual[c], sample.expected[c], .006f) << c;
  }
}

TEST_P(RhiFormats, SRGBTargetsEncodeLinearRGBAndPreserveAlpha) {
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ASSERT_TRUE(queue);
  for (auto format : {IMAGE_FORMAT_R8G8B8A8_SRGB, IMAGE_FORMAT_B8G8R8A8_SRGB}) {
    SCOPED_TRACE(ImageFormatName(format));
    ObjPtr<IImage> image = device->CreateImage({4, 4, format});
    ASSERT_TRUE(image);
    const ClearValue color{.216f, .051f, .527f, .502f};
    for (bool pass : {false, true}) {
      ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
      ASSERT_TRUE(commands);
      if (pass) {
        ASSERT_TRUE(commands->CmdBeginRendering(
            {{{image.Get(), ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_STORE_OP_STORE, color.color}}}));
        ASSERT_TRUE(commands->CmdEndRendering());
      } else {
        ASSERT_TRUE(commands->CmdClearImage(image.Get(), color));
      }
      ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(image.Get(), {0, 0, 1, 1});
      ObjPtr<ISubmissionToken> done = commands->Submit();
      ASSERT_TRUE(done && token && done->WaitHost());
      uint8_t pixel[4]{};
      ASSERT_TRUE(token->CopyTo(pixel, sizeof(pixel)));
      EXPECT_NEAR(pixel[0], format == IMAGE_FORMAT_R8G8B8A8_SRGB ? 128 : 192, 1);
      EXPECT_NEAR(pixel[1], 64, 1);
      EXPECT_NEAR(pixel[2], format == IMAGE_FORMAT_R8G8B8A8_SRGB ? 192 : 128, 1);
      EXPECT_NEAR(pixel[3], 128, 1);
    }
  }
}

TEST_P(RhiFormats, PresentSRGBTextureEncodesExactlyOnce) {
  if (!std::getenv("LONGMARCH_RHI_WINDOW_TESTS"))
    GTEST_SKIP() << "Requires a desktop.";
  ObjPtr<ICore> core = CreateCore(GetParam(), {true});
  ASSERT_TRUE(core);
  ObjPtr<IDevice> device = core->CreateDeviceByAutoSelection();
  ASSERT_TRUE(device);
  ObjPtr<IWindow> window = device->CreateGLFWWindow({160, 120, "sRGB texture presentation"});
  ObjPtr<IQueue> queue = device->GetQueue(QUEUE_TYPE_MAIN);
  ObjPtr<IImage> source = device->CreateImage({1, 1, IMAGE_FORMAT_R8G8B8A8_SRGB});
  ASSERT_TRUE(window && queue && source);
  ObjPtr<IImage> frame = window->GetNextImage();
  ASSERT_TRUE(frame);
  ObjPtr<ICommandContext> commands = queue->CreateCommandContext();
  const uint8_t pixel[]{128, 128, 128, 255};
  ASSERT_TRUE(commands && commands->CmdUploadImage(source.Get(), pixel, sizeof(pixel)));
  ASSERT_TRUE(commands->CmdPresentImage(window.Get(), source.Get(), COLOR_SPACE_SRGB_NONLINEAR));
  ObjPtr<IDownloadToken> token = commands->CmdDownloadImage(frame.Get(), {10, 10, 1, 1});
  ObjPtr<ISubmissionToken> done = commands->Submit();
  ASSERT_TRUE(token && done && done->WaitHost());
  uint8_t actual[4]{};
  ASSERT_TRUE(token->CopyTo(actual, sizeof(actual)));
  for (int i = 0; i < 3; ++i)
    EXPECT_NEAR(actual[i], 128, 1);
}

const BackendAPI format_backends[] = {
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
INSTANTIATE_TEST_SUITE_P(Backends, RhiFormats, testing::ValuesIn(format_backends));
}  // namespace grassland::rhi
