# BC 压缩纹理与 sRGB 采样

`demo_rhi_hello --backend vulkan --device auto --module bc_srgb` 打开八格对照。后端可换为 `d3d12` 或支持 BC 的 `metal`。按 Escape 返回菜单。

每个面板是一张 512×512 纹理，使用最近邻采样、显式 LOD 0。CPU 为一幅日落图逐块写入常色端点，GPU 负责原生解压和采样。示例只演示特定编码模式，不包含通用压缩器或 DDS 加载器。

- 第一排前两张使用**完全相同的 BC1 字节**。UNORM 把编码值直接当线性值，因而显示更亮。sRGB 先由采样器解码，再由着色器为 SDR UNORM 交换链编码一次。
- 第一排后两张使用 BC2、BC3 的 sRGB 变体，在线性空间叠加棋盘底色，对比 4 位显式 alpha 与 8 位 alpha 端点。
- 第二排从左到右展示 BC4 的红通道、BC5 的红绿通道、BC6H 无符号浮点和 BC7 sRGB。示例将 BC6H 限制在 SDR 可见范围内。

## 前端与原生格式

沿用 `ImageDesc::format` 和现有按纹理形状区分的绑定。颜色编码属于存储格式，无需额外的采样器开关。新枚举追加在 `IMAGE_FORMAT_COUNT` 前，既有格式编号不变。`PhysicalDevice::format_features` 数组随之增长，调用方需重新编译。下表省略 `IMAGE_FORMAT_`、`DXGI_FORMAT_`、`VK_FORMAT_`、`MTL::PixelFormat` 前缀。

| 前端 | D3D12 | Vulkan | Metal | 每块字节 |
| --- | --- | --- | --- | --- |
| R8G8B8A8_SRGB / B8G8R8A8_SRGB | R8G8B8A8_UNORM_SRGB / B8G8R8A8_UNORM_SRGB | R8G8B8A8_SRGB / B8G8R8A8_SRGB | RGBA8Unorm_sRGB / BGRA8Unorm_sRGB | 4，1×1 |
| BC1_UNORM / BC1_SRGB | BC1_UNORM / BC1_UNORM_SRGB | BC1_RGBA_UNORM_BLOCK / BC1_RGBA_SRGB_BLOCK | BC1_RGBA / BC1_RGBA_sRGB | 8 |
| BC2_UNORM / BC2_SRGB | BC2_UNORM / BC2_UNORM_SRGB | BC2_UNORM_BLOCK / BC2_SRGB_BLOCK | BC2_RGBA / BC2_RGBA_sRGB | 16 |
| BC3_UNORM / BC3_SRGB | BC3_UNORM / BC3_UNORM_SRGB | BC3_UNORM_BLOCK / BC3_SRGB_BLOCK | BC3_RGBA / BC3_RGBA_sRGB | 16 |
| BC4_UNORM / BC4_SNORM | BC4_UNORM / BC4_SNORM | BC4_UNORM_BLOCK / BC4_SNORM_BLOCK | BC4_RUnorm / BC4_RSnorm | 8 |
| BC5_UNORM / BC5_SNORM | BC5_UNORM / BC5_SNORM | BC5_UNORM_BLOCK / BC5_SNORM_BLOCK | BC5_RGUnorm / BC5_RGSnorm | 16 |
| BC6H_UFLOAT / BC6H_SFLOAT | BC6H_UF16 / BC6H_SF16 | BC6H_UFLOAT_BLOCK / BC6H_SFLOAT_BLOCK | BC6H_RGBUfloat / BC6H_RGBFloat | 16 |
| BC7_UNORM / BC7_SRGB | BC7_UNORM / BC7_UNORM_SRGB | BC7_UNORM_BLOCK / BC7_SRGB_BLOCK | BC7_RGBAUnorm / BC7_RGBAUnorm_sRGB | 16 |

BC 块都是 4×4。Vulkan 对 BC1 区分 RGB 和 RGBA，统一选择 RGBA 以保留与 D3D12、Metal 一致的透明选择器。BC4/5 存标量或双通道数据，按实际范围选择 UNORM 或 SNORM。BC6H 用于线性 HDR，包含负值时使用 SFLOAT。这些数据格式没有 sRGB 变体。

| 后端 | 能力与创建 | 传输与前端约束的由来 |
| --- | --- | --- |
| D3D12 | 通过 `CheckFeatureSupport` 检查格式、维度和采样支持。BC 资源不申请 RTV/UAV，不执行附件初始化 | 基级宽高须为完整块。用 `GetCopyableFootprints` 取得原生行数和对齐行距。读取 BC 子矩形时先复制所选完整子资源，令下载令牌按块坐标裁取，避免小 mip 的物理填充进入调用方数据 |
| Vulkan | 检查并使用设备已启用的 `textureCompressionBC`，同时检查 optimal tiling 的采样与双向传输能力。BC 图像仅申请 sampled 和 transfer 用途 | `VkBufferImageCopy` 的 extent 和 offset 以 texel 计，缓冲区按块行紧排。内部区域必须对齐，触及 mip 边界时允许尾块 |
| Metal | 先查 `supportsBCTextureCompression()`，再用私有纹理探测格式。BC 只申请 `TextureUsageShaderRead` | blit 的区域按 texel 指定，`bytesPerRow` 是一排块的字节数。`bytesPerImage` 使用块行数计算。设备不支持时返回空句柄 |

## 上传、读回与一致性

```cpp
constexpr auto format = IMAGE_FORMAT_BC7_SRGB;
const auto &caps = device->GetPhysicalDevice().format_features[format];
if (!caps.sampled || caps.max_mip_levels < 4)
  return false;
ObjPtr<IImage> image = device->CreateImage({12, 8, format, 4});
if (!image)
  return false;
for (uint32_t mip = 0; mip < 4; ++mip) {
  ImageDesc level;
  if (!ImageMipDesc(image->GetDesc(), mip, level))
    return false;
  const uint64_t pitch = ImageRowBytes(format, level.width);
  if (blocks[mip].size() != pitch * ImageRowCount(format, level.height) ||
      !commands->CmdUploadImage(image.Get(), blocks[mip].data(), pitch, mip))
    return false;
}
```

1. `IsBlockCompressed`、`IsSRGBFormat` 可分别判断布局和编码。`ImageFormatSize` 仍表示每个 texel 的字节数，对 BC 返回 0。统一使用 `ImageFormatBlock`、`ImageRowBytes` 和 `ImageRowCount`，按两个方向分别向上取整。例中的 12×8、6×4、3×2、1×1 分别占 96、32、16、16 字节。上传行距可带 CPU 填充，原生对齐由后端处理。
2. BC 支持 2D、Cube 和 2DArray。统一拒绝 BC 3D。未压缩 sRGB 也可按设备能力创建 3D。逐层、逐面上传时使用 `CmdUploadImage` 最后的 `slice` 参数。各层每个被采样的 mip 都应预先填好。声明完整链不会填充数据。
3. `CmdDownloadImage` 的原点必须在块边界，终点必须落在块边界或当前 mip 边缘。宽高为 0 表示读到边缘。提交并等待完成后，`CopyTo` 返回紧排的原始块或像素，传输不做解压、色彩转换或 BGRA 通道重排。
4. BC 仅供采样和传输，不可清屏、作渲染附件或绑定可写纹理。未压缩 sRGB 2D 可作颜色附件，传入线性 RGB 和线性 alpha，由原生附件写入时编码 RGB。两类新格式均不提供 storage 和计算生成 mip。生成 sRGB mip 时先在线性空间过滤，再编码、压缩各级。
5. 使用浮点类型采样。sRGB 采样只解码 RGB，alpha 保持线性，例如字节 128 的 RGB 约为 0.216，alpha 约为 0.502。法线、掩码和粗糙度应使用线性格式。`CmdPresentImage` 接收 sRGB 纹理时声明 `COLOR_SPACE_SRGB_NONLINEAR`，呈现器会考虑硬件已完成的解码。自行绘制到 SDR UNORM 交换链时需要一次输出编码，绘制到 sRGB 附件时交给硬件。
6. 对比后端时固定编码块、采样器、UV 和 mip。使用 texel 中心、最近邻和显式 LOD 排除导数与过滤差异。原始传输应逐字节相等，采样和附件量化按误差阈值判断。若 `sampled` 不可用或创建失败，由调用方选择已解码的替代资源，保持相同颜色空间。

## 验证方法

```powershell
cmake --build cmake-build-release --target demo_rhi_hello test_rhi -j 6
$env:LONGMARCH_RHI_WINDOW_TESTS = "1"
.\cmake-build-release\test\rhi\test_rhi.exe --gtest_filter="*RhiBlockLayout*:*RhiFormats*:*RhiMip*:*RhiImage*:*RhiDownload*"
foreach ($api in "d3d12", "vulkan") {
  python test/rhi/test_demo_launcher.py cmake-build-release/demo/rhi_hello/demo_rhi_hello.exe --backend $api
  .\cmake-build-release\demo\rhi_hello\demo_rhi_hello.exe --backend $api --device auto --module bc_srgb
}
```

`RhiFormats` 以已知编码块校验硬件采样，绝对误差上限 0.006，清屏和呈现回读容差为 1 个 8 位码值。测试还覆盖带填充的行、完整 mip 链、边缘区域、非法局部块、过短行距和只读限制。本次执行结果见 PR 测试报告。
