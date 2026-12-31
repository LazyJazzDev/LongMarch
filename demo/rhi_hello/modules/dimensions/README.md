# 多维纹理的采样、读写和渲染

`demo_rhi_hello --backend vulkan --device auto --module dimensions` 打开三栏对照，也可将后端换为 `d3d12` 或 `metal`。Space 暂停或继续，Escape 返回菜单。

三栏共享六张程序生成的 128×128 RGBA8 图案。左侧镜面球以反射方向查询立方体贴图。中、右两栏共用往返于 0 至 5 的浮点位置，分别显示最近的数组层和在相邻切片之间连续插值的体纹理。暂停在两层之间，最容易看出配色和轮廓差异。

## 前端约定

`ImageDesc{type, format, width, height, depth_or_layers, mip_levels}` 只区分二维和三维存储。二维层数在各级 mip 保持不变，三维深度随 mip 缩小。层数或深度与 mip 级数均默认为 1。旧版聚合初始化需要按新顺序改写并重新编译。

通过 `IDevice::CreateImageView` 指定形状、用途和子资源范围。示例左侧与中间共用一张六层二维图，分别创建 Cube 和 2DArray 采样视图，一份上传数据同时用于方向采样和按层采样。绑定时 `BindingType` 必须与视图的形状和用途匹配。

### 视图的所有权

`CreateImageView` 成功时返回一个拥有引用，失败时返回空指针。视图持有原图，`BorrowedImage()` 返回借用指针，`GetDesc()` 返回只读描述，其中 mip 和层数已经展开为非零值。视图用途在创建时固定，分别为采样、存储、颜色附件和深度模板附件。同一范围用于不同操作时可创建多个视图。

绑定组保留所绑定的视图。命令在 `CmdBindGroup` 时捕获当前绑定版本，在 `CmdBeginRendering` 时保留附件。前端可以随后释放句柄或更改绑定。批量绑定失败时原有绑定保持不变。放弃未提交的录制会解除对应引用。已提交的录制会保留资源直到执行完成并退役。设备仍需由调用方保持存活。

`BindResource(binding, image)` 和 `BindResource(binding, image, range)` 根据槽位推断形状与用途，创建 `IImageView` 后再绑定。原来使用 `ImageView{image, base_mip, mip_count, base_layer, layer_count}` 的地方改为分别传入图像和 `ImageSubresourceRange`。需要不同范围的数组槽可传入 `std::vector<IImageView *>`。普通图像不缓存原生视图。高频使用的范围可以预建视图并复用，未指定视图的普通附件由命令上下文在本次录制内复用。交换链帧仅使用默认颜色附件入口，不接受自定义视图。

| 资源类型 | 视图要求 | C++ BindingType | Slang 宏 | 采样坐标 |
| --- | --- | --- | --- | --- |
| IMAGE_TYPE_2D | 任意单层或单个立方体面 | BINDING_TEXTURE2D | RHI_TEXTURE2D | UV |
| IMAGE_TYPE_2D | 任意连续层，允许单层资源 | BINDING_TEXTURE2DARRAY | RHI_TEXTURE2DARRAY | UV 和层号 |
| IMAGE_TYPE_2D | 宽高相等，从任意层起选连续 6 层 | BINDING_TEXTURECUBE | RHI_TEXTURECUBE | 方向向量 |
| IMAGE_TYPE_2D | 宽高相等，选取连续的 6 × N 层 | BINDING_TEXTURECUBEARRAY | RHI_TEXTURECUBEARRAY | 方向向量和从 0 开始的立方体序号 |
| IMAGE_TYPE_3D | 整个 mip 的深度范围 | BINDING_TEXTURE3D | RHI_TEXTURE3D | 归一化 UVW |

一个 `TextureCubeArray` 占用一个绑定，`BindingDesc::count` 为 1。`RHI_TEXTURECUBE_ARRAY` 则声明多个独立的 Cube 描述符。

Cube 和 CubeArray 的 `base_layer` 均可从任意有效层开始，无需按 6 对齐。Cube 必须选中 6 层，CubeArray 选中的层数必须是 6 的正整数倍。以下示例将第 1 到 12 层绑定为两个立方体，再将第 7 到 12 层单独绑定为 Cube。用 `float4(direction, 1)` 采样 `probes` 与用 `direction` 采样 `probe` 访问相同的六个面。

~~~cpp
ObjPtr<IImage> faces = device->CreateImage({IMAGE_TYPE_2D, IMAGE_FORMAT_R8G8B8A8_UNORM, 128, 128, 13});
if (!faces)
  return false;
// 上传完成后，可将图像的所有权交给两个视图。
ObjPtr<IImageView> probes = device->CreateImageView(
    faces.Get(), {IMAGE_VIEW_TYPE_CUBE_ARRAY, IMAGE_VIEW_USAGE_SAMPLED, {0, 1, 1, 12}});
ObjPtr<IImageView> probe = device->CreateImageView(
    faces.Get(), {IMAGE_VIEW_TYPE_CUBE, IMAGE_VIEW_USAGE_SAMPLED, {0, 1, 7, 6}});
if (!probes || !probe)
  return false;
faces.Release();
if (!group->BindResource(0, probes.Get()) || !group->BindResource(1, probe.Get()))
  return false;
probes.Release();
probe.Release();
~~~

~~~hlsl
RHI_TEXTURECUBEARRAY(0, 0, float4, probes);
RHI_TEXTURECUBE(0, 1, float4, probe);
~~~

三维纹理按 Z 切片上传，着色器可在相邻切片间连续采样。

~~~cpp
ObjPtr<IImage> volume = device->CreateImage({IMAGE_TYPE_3D, IMAGE_FORMAT_R8G8B8A8_UNORM, 128, 128, 6});
if (!volume)
  return false;
for (uint32_t z = 0; z < 6; ++z)
  if (!commands->CmdUploadImage(volume.Get(), slices[z], 128 * 4, 0, z))
    return false;
if (!group->BindResource(2, volume.Get()))
  return false;
~~~

- `CmdUploadImage(image, data, row_pitch, mip_level, slice)` 每次上传指定 mip 的完整 XY 平面，行跨度以字节计，允许行尾填充。默认 mip 和 slice 都是 0。传入数据必须覆盖所有行，函数会立即复制输入。
- `CmdDownloadImage(image, {x, y, width, height, mip_level, slice})` 读回一个平面内的矩形。提交成功并等待 GPU 完成后再用 `CopyTo` 取出紧密排列的行。录制失败时放弃该上下文。
- `mip_levels = 0` 只分配完整链。立方体和数组仅缩小 XY，体纹理还将深度缩小为 `max(1, depth >> mip)`。可用 `ImageMipDesc` 查询当前层级。手动填充所有会被采样的层级，或通过 `IImageView` 限定访问范围。自动生成 mip 和深度附件仍限单层二维资源。

## 读写、视图和清除

| 资源 | 读写绑定 | Slang 宏 | 可选范围 |
| --- | --- | --- | --- |
| 二维纹理、数组层或立方体面 | `BINDING_RW_TEXTURE2D` | `RHI_RW_TEXTURE2D` | 单个 mip 的任意一层或一面 |
| 二维数组、Cube、CubeArray | `BINDING_RW_TEXTURE2DARRAY` | `RHI_RW_TEXTURE2DARRAY` | 单个 mip，可选连续层或面 |
| 体纹理 | `BINDING_RW_TEXTURE3D` | `RHI_RW_TEXTURE3D` | 单个 mip 的完整体积，着色器按 XYZ 寻址 |

使用 `ImageSubresourceRange{base_mip, mip_count, base_layer, layer_count}` 指定视图范围。着色器的层号和 LOD 从视图起点重新计数。省略层数或填 0 选到末层。采样时省略 mip 数选到末级，读写和清除默认选一级。清除允许显式指定多级。三维纹理只有一个数组层，Z 不受层范围控制。

Cube 和 CubeArray 都按 +X、−X、+Y、−Y、+Z、−Z 的顺序排列每组六个面。绑定任意单层或单面时可使用 `Texture2D` 或 `RWTexture2D`，着色器直接使用二维坐标。显式指定 `layer_count = 1`，只有最后一层可以省略层数。要在着色器中按层号寻址，使用 `Texture2DArray` 或 `RWTexture2DArray`。

下面的计算着色器向 Cube 的 +Z 面写入红色。C++ 绑定布局中，组 0 的绑定 0 对应 `BINDING_RW_TEXTURE2D`，设备需支持该格式的存储写入。

~~~cpp
// cube 是 128×128、至少两个 mip 的 RGBA8_UNORM 纹理。
ObjPtr<IImageView> face = device->CreateImageView(
    cube, {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_STORAGE, {1, 1, 4, 1}});
if (!face || !group->BindResource(0, face.Get()) || !commands->CmdBindComputeProgram(program) ||
    !commands->CmdBindGroup(0, group) || !commands->CmdDispatch(8, 8))
  return false;
~~~

~~~hlsl
RHI_RW_TEXTURE2D(0, 0, float4, face);
[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID) {
  face[id.xy] = float4(1, 0, 0, 1);
}
~~~

`CmdClearImage(image, value)` 清除 mip 0 的所有层、面或 Z 切片。按范围清除使用 `CmdClearImage(image, range, value)`，可一次选择多个 mip。渲染附件每次选择一个 mip 的单层或单面，可将同图不同层同时设为多个颜色输出。附件按所选 mip 的尺寸匹配。3D 纹理支持独立清除和计算写入，不能作为颜色附件。

~~~cpp
// 只清除第 2、3 层，不会改变其他层。
if (!commands->CmdClearImage(array, {1, 1, 2, 2}, {0.f, 0.f, 0.f, 1.f}))
  return false;
ObjPtr<IImageView> output = device->CreateImageView(
    cube, {IMAGE_VIEW_TYPE_2D, IMAGE_VIEW_USAGE_COLOR_ATTACHMENT, {1, 1, 4, 1}});
if (!output)
  return false;
ColorAttachmentInfo target;
target.load_op = ATTACHMENT_LOAD_OP_CLEAR;
target.view = output.Get();
if (!commands->CmdBeginRendering({{target}}))
  return false;
output.Release();
// 在此设置和执行绘制。
return commands->CmdEndRendering();
~~~

- 颜色附件的 `view` 与 `color_attachment`、额外的 mip 或 slice 偏移互斥。深度模板附件同样从 `view` 或 `image` 二选一，只能使用单层二维图的第 0 级。
- 图像格式及设备能力决定可用的存储写入和颜色附件。检查创建、绑定和录制的返回值。使用参数缓冲区 Tier 1 的 macOS 设备不支持存储纹理绑定，iOS 目标使用独立的可写纹理槽位。
- 同一次计算可读取和写入同一 mip 的不同数组层。写视图不得与其他访问范围重叠。绘制时可以采样同一图像的其他 mip 或同一 mip 的其他层。着色器视图不能包含正在写入的附件子资源。

## 为什么用一个 slice 参数

三种 API 都支持对整个纹理视图采样、按 mip 选择范围，但把数组层和体深度放在不同位置。前端把传输单位统一为一个 XY 平面，后端按类型决定 slice 对应哪一个原生参数。这样不需要调用者计算原生子资源号、体积跨度或暂存对齐。

| 操作 | D3D12 | Vulkan | Metal |
| --- | --- | --- | --- |
| 创建 | 立方体和数组用 TEXTURE2D，体用 TEXTURE3D，DepthOrArraySize 按类型解释 | 正方形且至少六层的图像优先启用 CUBE_COMPATIBLE。若设备只支持普通数组，仍保留普通数组用法。CubeArray 需要 imageCubeArray | 多层二维图使用 TextureType2DArray，体纹理使用 TextureType3D |
| 采样视图 | TextureCube、TextureCubeArray、Texture2DArray 和 Texture3D 共用 SRV 寄存器类 | 视图分别为 CUBE、CUBE_ARRAY、2D_ARRAY、3D，共用 SAMPLED_IMAGE 描述符 | 按绑定类型、mip 和层范围创建纹理视图 |
| 上传和回读 | 对颜色数组和立方体用 mip + slice × mipLevels，体用 mip 与 CopyTextureRegion 的 Z 坐标或源盒。暂存行按 256 字节对齐 | VkBufferImageCopy 选择 baseArrayLayer 或 imageOffset.z，单次复制深度为 1 | blit 编码器使用 slice 或 origin.z，另一项固定为 0 |
| 同步 | Enhanced Barriers 按视图或传输范围转换，提交结束时恢复 COMMON | 按视图或传输范围跟踪布局和访问，提交结束时恢复 GENERAL | 由带依赖追踪的纹理与命令编码器排序 |

同一纹理按生产者到消费者的顺序提交，跨队列使用显式等待。可以先录制消费者，但不能让多个上下文并发使用同一纹理，即使写入不同切片。后端自动安排的队列依赖只覆盖首次初始化。

## 保持跨后端结果一致

1. 立方体按 +X、−X、+Y、−Y、+Z、−Z 上传六面。统一素材的每面朝向和世界坐标约定，不要因为 Vulkan 的视口变换再次翻转纹理。使用非零方向，精确比较时避开主轴绝对值相等的边界和角点。
2. 数组层不参与线性过滤。显式取整并限制层号，避免依赖半整数舍入方式。体纹理第 z 个切片中心在 `(z + 0.5) / 当前 mip 深度`。使用相同的 U/V/W 地址模式，三参数采样器构造函数会让 W 沿用 V 的地址模式，避免重复寻址混入另一端。
3. 比较时统一格式、纹理坐标、过滤模式、LOD 与可见 mip。示例用 UNORM、三轴 clamp、线性过滤及 SampleLevel 的显式 LOD 0，排除隐式导数和各向异性差异。线性插值和写回量化可产生末位差异，测试使用数值容差。

## 同步与回归测试

D3D12 和 Vulkan 共用四级状态追踪。整图状态一致时只存一份，局部修改后按 mip 和平面拆分。每个 mip 只在层状态不同时分出连续区间，区间过多才将该行展开成稠密数组。相邻区间会合并，状态趋同时逐级收回。体纹理同一 mip 的 Z 切片共用布局。重复写入同一子资源时仍保留必要的访问依赖。

首次使用按实际提交顺序判断。Vulkan 将初始布局转换放在当前提交的前置命令缓冲区。D3D12 在首次完整覆盖所有子资源时跳过额外的元数据初始化。仍需初始化时优先使用当前队列，Compute 无法处理的图像交给 Assist，Compute 在 GPU 上等待其信号。详见[队列约定](../../../../docs/rhi-queues.md#image-state-and-first-use)。

Vulkan 数组各层首次上传使用 GENERAL，互不重叠的切片可乱序写入。体纹理按递增 Z 上传完整 XY 平面时复用传输布局。进入渲染作用域前将附件转换到目标布局，恢复其他待采样纹理的 GENERAL 布局，允许在作用域内首次绑定。

维度测试还覆盖 1,024 层交错上传后覆盖和读回、64 层非零 mip 的交错写入与读回、先进入渲染作用域再绑定、乱序覆盖后复用原绑定、跨提交读回，以及计算队列中覆盖一层后重复派发。

## 验证命令

在启用 D3D12 与 Vulkan 的 Windows 构建下，维度专项会核对连续层读写、体纹理 Z 寻址、先录后交、非零 mip、交换两个附件层后的实际像素，以及未触及的相邻层。Vulkan 三路径测试还需要 SDK 的 Profiles、API Dump 和验证层。

~~~powershell
cmake --build cmake-build-release --target demo_rhi_hello test_rhi -j 6
cmake-build-release/test/rhi/test_rhi.exe --gtest_filter=*Dimensions*
python test/rhi/test_vulkan_rendering_paths.py cmake-build-release/test/rhi/test_rhi.exe
python test/rhi/test_demo_launcher.py cmake-build-release/demo/rhi_hello/demo_rhi_hello.exe --backend d3d12
python test/rhi/test_demo_launcher.py cmake-build-release/demo/rhi_hello/demo_rhi_hello.exe --backend vulkan
~~~
