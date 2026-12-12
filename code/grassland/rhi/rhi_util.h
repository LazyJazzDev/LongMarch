#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace grassland::rhi {
struct InterfaceID {
  uint64_t high{};
  uint64_t low{};

  constexpr bool operator==(InterfaceID other) const noexcept {
    return high == other.high && low == other.low;
  }

  constexpr bool operator!=(InterfaceID other) const noexcept {
    return !(*this == other);
  }
};

// Canonical UUID spelling, interpreted in textual order, independent of host endianness.
// This is a value representation, not the Windows GUID memory layout.
constexpr std::optional<InterfaceID> ParseInterfaceID(std::string_view text) noexcept {
  if (text.size() != 36)
    return std::nullopt;
  InterfaceID result;
  unsigned digits = 0;
  for (unsigned i = 0; i < text.size(); ++i) {
    if (i == 8 || i == 13 || i == 18 || i == 23) {
      if (text[i] != '-')
        return std::nullopt;
      continue;
    }
    const char c = text[i];
    unsigned value{};
    if (c >= '0' && c <= '9')
      value = unsigned(c - '0');
    else if (c >= 'a' && c <= 'f')
      value = unsigned(c - 'a') + 10;
    else if (c >= 'A' && c <= 'F')
      value = unsigned(c - 'A') + 10;
    else
      return std::nullopt;
    auto &half = digits++ < 16 ? result.high : result.low;
    half = (half << 4) | value;
  }
  return result;
}

template <typename T>
InterfaceID uuid() = delete;

template <typename T>
struct InterfaceTraits;
class IAccelerationStructure;
class IBottomLevelAccelerationStructure;
class ITopLevelAccelerationStructure;
class IBindingGroup;
class IBuffer;
#if defined(LONGMARCH_CUDA_RUNTIME)
class ICUDABuffer;
class ICUDATimeline;
#endif
class ICommandContext;
class IComputeProgram;
class ICore;
class IDevice;
class IDownloadToken;
class IImage;
class IObject;
class IProgram;
class IQueue;
class IShaderBindingTable;
class IRayTracingProgram;
class ISampler;
class IShader;
class ISubmissionToken;
class ITimeline;
class IWindow;

typedef enum {
  BACKEND_API_D3D12 = 0,
  BACKEND_API_VULKAN = 1,
  BACKEND_API_METAL = 2,
  BACKEND_API_DEFAULT =

// Windows: D3D12 Apple(macOS, iOS): Metal, Linux: Vulkan
#if defined(LONGMARCH_D3D12_ENABLED)
      BACKEND_API_D3D12
#elif defined(LONGMARCH_METAL_ENABLED)
      BACKEND_API_METAL
#else
      BACKEND_API_VULKAN
#endif
} BackendAPI;

std::string to_string(BackendAPI api);
std::string BackendAPIName(BackendAPI api);

typedef enum {
  PHYSICAL_DEVICE_TYPE_INTEGRATED = 0,
  PHYSICAL_DEVICE_TYPE_DEDICATED = 1,
  PHYSICAL_DEVICE_TYPE_SOFTWARE = 2,
  PHYSICAL_DEVICE_TYPE_OTHER = 3,
} PhysicalDeviceType;

std::string to_string(PhysicalDeviceType type);
std::string PhysicalDeviceTypeName(PhysicalDeviceType type);

typedef enum {
  PRESENT_MODE_VSYNC,
  PRESENT_MODE_CONTINUOUS,
} PresentMode;

std::string to_string(PresentMode value);
std::string PresentModeName(PresentMode value);

typedef enum {
  QUEUE_TYPE_MAIN,
  QUEUE_TYPE_ASSIST,
  // Compute, ray tracing and transfer commands; no graphics or presentation.
  QUEUE_TYPE_COMPUTE,
} QueueType;

std::string to_string(QueueType value);
std::string QueueTypeName(QueueType value);

typedef enum {
  SUBMISSION_STATUS_PENDING,
  SUBMISSION_STATUS_COMPLETED,
  SUBMISSION_STATUS_FAILED,
  SUBMISSION_STATUS_CANCELED,
} SubmissionStatus;

std::string to_string(SubmissionStatus value);
std::string SubmissionStatusName(SubmissionStatus value);

typedef enum {
  IMAGE_FORMAT_UNKNOWN,
  IMAGE_FORMAT_R8_UINT,
  IMAGE_FORMAT_R8_INT,
  IMAGE_FORMAT_R8_UNORM,
  IMAGE_FORMAT_R8G8_UINT,
  IMAGE_FORMAT_R8G8_INT,
  IMAGE_FORMAT_R8G8_UNORM,
  IMAGE_FORMAT_R8G8B8_UINT,
  IMAGE_FORMAT_R8G8B8_INT,
  IMAGE_FORMAT_R8G8B8_UNORM,
  IMAGE_FORMAT_R8G8B8A8_UINT,
  IMAGE_FORMAT_R8G8B8A8_INT,
  IMAGE_FORMAT_R8G8B8A8_UNORM,
  IMAGE_FORMAT_R32_UINT,
  IMAGE_FORMAT_R32_INT,
  IMAGE_FORMAT_R32_SFLOAT,
  IMAGE_FORMAT_R32G32_UINT,
  IMAGE_FORMAT_R32G32_INT,
  IMAGE_FORMAT_R32G32_SFLOAT,
  IMAGE_FORMAT_R32G32B32_UINT,
  IMAGE_FORMAT_R32G32B32_INT,
  IMAGE_FORMAT_R32G32B32_SFLOAT,
  IMAGE_FORMAT_R32G32B32A32_UINT,
  IMAGE_FORMAT_R32G32B32A32_INT,
  IMAGE_FORMAT_R32G32B32A32_SFLOAT,
  IMAGE_FORMAT_B8G8R8A8_UNORM,
  IMAGE_FORMAT_R16G16B16A16_SFLOAT,
  IMAGE_FORMAT_R10G10B10A2_UNORM,
  IMAGE_FORMAT_B10G10R10A2_UNORM,
  IMAGE_FORMAT_D16_UNORM,
  IMAGE_FORMAT_D32_SFLOAT,
  IMAGE_FORMAT_D24_UNORM_S8_UINT,
  IMAGE_FORMAT_R8G8B8A8_SRGB,
  IMAGE_FORMAT_B8G8R8A8_SRGB,
  IMAGE_FORMAT_BC1_UNORM,
  IMAGE_FORMAT_BC1_SRGB,
  IMAGE_FORMAT_BC2_UNORM,
  IMAGE_FORMAT_BC2_SRGB,
  IMAGE_FORMAT_BC3_UNORM,
  IMAGE_FORMAT_BC3_SRGB,
  IMAGE_FORMAT_BC4_UNORM,
  IMAGE_FORMAT_BC4_SNORM,
  IMAGE_FORMAT_BC5_UNORM,
  IMAGE_FORMAT_BC5_SNORM,
  IMAGE_FORMAT_BC6H_UFLOAT,
  IMAGE_FORMAT_BC6H_SFLOAT,
  IMAGE_FORMAT_BC7_UNORM,
  IMAGE_FORMAT_BC7_SRGB,
  IMAGE_FORMAT_COUNT,
} ImageFormat;

// Native optimal-tiled 2D image capabilities. Unsupported/query-failed formats
// remain zero. These describe hardware support, not an initialized mip chain.
struct PhysicalDeviceFormatFeature {
  uint32_t max_mip_levels{};
  bool sampled{};
  bool linear_filter{};
  bool storage{};
  bool linear_blit{};
  bool mip_compute_generation{};
};

struct PhysicalDeviceMipFeature {
  uint32_t max_image_dimension_2d{};
  uint32_t max_anisotropy{1};
  float min_lod_bias{};
  float max_lod_bias{};
};

struct PhysicalDevice {
  std::string name;
  // Bytes of host/shared memory accessible to the GPU (not additional VRAM).
  uint64_t unified_memory{};
  uint64_t dedicated_memory{};
  PhysicalDeviceType type{PHYSICAL_DEVICE_TYPE_INTEGRATED};
  bool ray_tracing_pipeline_feature{};
  bool ray_query_feature{};
  bool geometry_shader_feature{};
  // Compute-stage subgroup vote and basic lane operations; callers need a fallback.
  bool compute_subgroup_vote_feature{};
  // Process-local CUDA ordinal; -1 when unavailable.
  int cuda_device{-1};
  PhysicalDeviceMipFeature mip_feature;
  PhysicalDeviceFormatFeature format_features[IMAGE_FORMAT_COUNT]{};
};

std::string to_string(ImageFormat value);
std::string ImageFormatName(ImageFormat value);
bool IsDepthFormat(ImageFormat format);
bool HasStencil(ImageFormat format);
// Bytes per texel. BC has no integral texel size and returns zero.
uint32_t ImageFormatSize(ImageFormat format);
bool IsBlockCompressed(ImageFormat format);
bool IsSRGBFormat(ImageFormat format);

struct ImageFormatBlockInfo {
  uint32_t width, height, bytes;
};

ImageFormatBlockInfo ImageFormatBlock(ImageFormat format);
// Tight transfer layout for one mip, given its logical dimensions in texels.
uint64_t ImageRowBytes(ImageFormat format, uint32_t width);
uint32_t ImageRowCount(ImageFormat format, uint32_t height);
bool IsColorFormat(ImageFormat format);
bool IsSignedIntegerFormat(ImageFormat format);
bool IsUnsignedIntegerFormat(ImageFormat format);

union ClearColorValue {
  std::array<float, 4> float32;
  std::array<int32_t, 4> int32;
  std::array<uint32_t, 4> uint32;
};

struct ClearDepthStencilValue {
  float depth;
  uint32_t stencil;
};

// The image format selects the member: depth_stencil for depth formats,
// color.int32/uint32 for integer formats, color.float32 for all other colors.
// Initialize the matching member; no numeric conversion from float to integer
// is implied by the public interface.
union ClearValue {
  ClearColorValue color;
  ClearDepthStencilValue depth_stencil;

  ClearValue();
  ClearValue(float r, float g, float b, float a);
  ClearValue(int32_t r, int32_t g, int32_t b, int32_t a);
  ClearValue(uint32_t r, uint32_t g, uint32_t b, uint32_t a);
  ClearValue(const ClearColorValue &value);
  ClearValue(const ClearDepthStencilValue &value);
};

typedef enum {
  PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
  PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
  PRIMITIVE_TOPOLOGY_LINE_LIST,
  PRIMITIVE_TOPOLOGY_LINE_STRIP,
  PRIMITIVE_TOPOLOGY_POINT_LIST,
} PrimitiveTopology;

typedef enum { CULL_MODE_NONE, CULL_MODE_FRONT, CULL_MODE_BACK } CullMode;

// Winding in NDC (+X right, +Y up), before the viewport Y transform.
// Matches graphics: Vulkan CCW + negative-height viewport; D3D12
// FrontCounterClockwise=TRUE and Metal CCW + positive-height viewport.
typedef enum { FRONT_FACE_COUNTER_CLOCKWISE, FRONT_FACE_CLOCKWISE } FrontFace;

typedef enum { FILL_MODE_SOLID, FILL_MODE_WIREFRAME } FillMode;

struct RasterizerDesc {
  CullMode cull_mode{CULL_MODE_NONE};
  FrontFace front_face{FRONT_FACE_COUNTER_CLOCKWISE};
  FillMode fill_mode{FILL_MODE_SOLID};
};

typedef enum {
  COMPARE_NEVER,
  COMPARE_LESS,
  COMPARE_EQUAL,
  COMPARE_LESS_EQUAL,
  COMPARE_GREATER,
  COMPARE_NOT_EQUAL,
  COMPARE_GREATER_EQUAL,
  COMPARE_ALWAYS
} CompareOp;

typedef enum {
  STENCIL_KEEP,
  STENCIL_ZERO,
  STENCIL_REPLACE,
  STENCIL_INCREMENT_CLAMP,
  STENCIL_DECREMENT_CLAMP,
  STENCIL_INVERT,
  STENCIL_INCREMENT_WRAP,
  STENCIL_DECREMENT_WRAP
} StencilOp;

struct StencilFaceDesc {
  StencilOp fail_op{STENCIL_KEEP}, depth_fail_op{STENCIL_KEEP}, pass_op{STENCIL_KEEP};
  CompareOp compare{COMPARE_ALWAYS};
};

struct DepthStencilDesc {
  ImageFormat format{IMAGE_FORMAT_UNKNOWN};
  bool depth_test{}, depth_write{}, stencil_test{};
  CompareOp depth_compare{COMPARE_LESS};
  uint8_t stencil_read_mask{0xff}, stencil_write_mask{0xff};
  uint32_t stencil_reference{};
  StencilFaceDesc front, back;
};

// Values written to a swapchain must use its declared encoding. No implicit
// tonemapping or color conversion is performed by CmdPresent; CmdPresentImage
// explicitly converts from the supplied source encoding.
typedef enum {
  COLOR_SPACE_SRGB_NONLINEAR,
  // Linear Rec.709/scRGB: 1.0 corresponds to 80 cd/m^2; values may exceed 1.
  COLOR_SPACE_EXTENDED_SRGB_LINEAR,
  // Rec.2020 primaries, ST.2084/PQ encoded absolute luminance (0..10000 cd/m^2).
  COLOR_SPACE_HDR10_ST2084,
  // Linear Rec.709 with platform-defined luminance mapping; not the scRGB contract.
  COLOR_SPACE_BT709_LINEAR,
} ColorSpace;

std::string to_string(ColorSpace value);
std::string ColorSpaceName(ColorSpace value);

struct WindowPresentationOption {
  PresentMode present_mode;
  ImageFormat format;
  ColorSpace color_space{COLOR_SPACE_SRGB_NONLINEAR};
};

struct WindowDesc {
  int width{1280};
  int height{720};
  std::string title{"LongMarch RHI"};
  PresentMode present_mode{PRESENT_MODE_VSYNC};
  ColorSpace color_space{COLOR_SPACE_SRGB_NONLINEAR};
};

typedef enum { IMAGE_TYPE_2D, IMAGE_TYPE_CUBE, IMAGE_TYPE_2D_ARRAY, IMAGE_TYPE_3D } ImageType;

// BC supports 2D, array and cube textures only. Require a 4-aligned base extent. Supply precompressed blocks
// for every sampled mip, including partial blocks at smaller levels.
struct ImageDesc {
  uint32_t width{};
  uint32_t height{};
  ImageFormat format{IMAGE_FORMAT_UNKNOWN};
  // 0 requests the complete chain; GetDesc() always returns the resolved count.
  uint32_t mip_levels{1};
  // Non-2D images support color sampling and per-slice transfers only.
  ImageType type{IMAGE_TYPE_2D};
  // 1 for 2D, 6 for cube (+X,-X,+Y,-Y,+Z,-Z), array length, or base volume depth.
  uint32_t depth_or_layers{1};
};

uint32_t ImageMipLevelCount(uint32_t width, uint32_t height, uint32_t depth = 1);
bool NormalizeImageDesc(const ImageDesc &requested, ImageDesc &resolved);
bool ImageMipDesc(const ImageDesc &image, uint32_t mip_level, ImageDesc &level);

typedef enum {
  SHADER_STAGE_VERTEX,
  SHADER_STAGE_FRAGMENT,
  SHADER_STAGE_COMPUTE,
  SHADER_STAGE_RAY_GENERATION,
  SHADER_STAGE_MISS,
  SHADER_STAGE_CLOSEST_HIT,
  SHADER_STAGE_ANY_HIT,
  SHADER_STAGE_INTERSECTION,
  SHADER_STAGE_CALLABLE,
} ShaderStage;

std::string to_string(ShaderStage stage);

typedef enum {
  INPUT_TYPE_FLOAT,
  INPUT_TYPE_FLOAT2,
  INPUT_TYPE_FLOAT3,
  INPUT_TYPE_FLOAT4,
  INPUT_TYPE_INT,
  INPUT_TYPE_INT2,
  INPUT_TYPE_INT3,
  INPUT_TYPE_INT4,
  INPUT_TYPE_UINT,
  INPUT_TYPE_UINT2,
  INPUT_TYPE_UINT3,
  INPUT_TYPE_UINT4,
} InputType;

std::string to_string(InputType format);
uint32_t InputTypeSize(InputType format);

typedef enum { ATTACHMENT_LOAD_OP_LOAD, ATTACHMENT_LOAD_OP_CLEAR, ATTACHMENT_LOAD_OP_DISCARD } AttachmentLoadOp;

typedef enum { ATTACHMENT_STORE_OP_STORE, ATTACHMENT_STORE_OP_DISCARD } AttachmentStoreOp;

std::string to_string(AttachmentLoadOp op);
std::string to_string(AttachmentStoreOp op);

typedef enum { INDEX_FORMAT_UINT16, INDEX_FORMAT_UINT32 } IndexFormat;

std::string to_string(IndexFormat format);

typedef enum {
  BLEND_FACTOR_ZERO,
  BLEND_FACTOR_ONE,
  BLEND_FACTOR_SRC_COLOR,
  BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
  BLEND_FACTOR_DST_COLOR,
  BLEND_FACTOR_ONE_MINUS_DST_COLOR,
  BLEND_FACTOR_SRC_ALPHA,
  BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
  BLEND_FACTOR_DST_ALPHA,
  BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
} BlendFactor;

typedef enum {
  BLEND_OP_ADD,
  BLEND_OP_SUBTRACT,
  BLEND_OP_REVERSE_SUBTRACT,
  BLEND_OP_MIN,
  BLEND_OP_MAX,
} BlendOp;

struct BlendState {
  bool blend_enable;
  BlendFactor src_color, dst_color;
  BlendOp color_op;
  BlendFactor src_alpha, dst_alpha;
  BlendOp alpha_op;

  BlendState();
  // Standard source-alpha blending, including source-over alpha accumulation.
  BlendState(bool enabled);
  BlendState(BlendFactor src_color,
             BlendFactor dst_color,
             BlendOp color_op,
             BlendFactor src_alpha,
             BlendFactor dst_alpha,
             BlendOp alpha_op);
};

std::string to_string(BlendFactor value);
std::string to_string(BlendOp value);

typedef enum {
  ACCELERATION_STRUCTURE_BOTTOM_LEVEL,
  ACCELERATION_STRUCTURE_TOP_LEVEL,
} AccelerationStructureType;

typedef enum {
  ACCELERATION_STRUCTURE_BUILD,
  ACCELERATION_STRUCTURE_UPDATE,
} AccelerationStructureBuildMode;

std::string to_string(AccelerationStructureType value);
std::string to_string(AccelerationStructureBuildMode value);

}  // namespace grassland::rhi

// Register in the owning interface header at global namespace scope.
#define LONGMARCH_RHI_INTERFACE(Type, Parent, Text)                  \
  template <>                                                        \
  inline grassland::rhi::InterfaceID grassland::rhi::uuid<Type>() {  \
    constexpr auto parsed = grassland::rhi::ParseInterfaceID(Text);  \
    static_assert(parsed.has_value(), "Invalid RHI interface UUID"); \
    return *parsed;                                                  \
  }                                                                  \
  template <>                                                        \
  struct grassland::rhi::InterfaceTraits<Type> {                     \
    using Base = Parent;                                             \
  };
