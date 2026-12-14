# 三种采样纹理与切片传输

`demo_rhi_hello --backend vulkan --device auto --module dimensions` 打开三栏对照，也可将后端换为 `d3d12` 或 `metal`。Space 暂停或继续，Escape 返回菜单。

三栏共享六张程序生成的 128×128 RGBA8 图案。左侧镜面球以反射方向查询立方体贴图。中、右两栏共用往返于 0 至 5 的浮点位置，分别显示最近的数组层和在相邻切片之间连续插值的体纹理。暂停在两层之间，最容易看出配色和轮廓差异。

## 前端约定

`ImageDesc` 在原有 width、height、format、mip_levels 后增加 `type` 和 `depth_or_layers`，默认仍是单层二维图。形状独立于图像大小，所以长度为 1 的数组仍保留数组视图。旧的源代码调用可继续使用，命令接口签名和结构体大小有变化，使用方应重新编译。

| 图像类型 | depth_or_layers | C++ BindingType | Slang 宏 | 第三个坐标 |
| --- | --- | --- | --- | --- |
| IMAGE_TYPE_CUBE | 6，宽高必须相等 | BINDING_TEXTURECUBE | RHI_TEXTURECUBE | 三个分量共同组成方向向量 |
| IMAGE_TYPE_2D_ARRAY | 正整数层数 | BINDING_TEXTURE2DARRAY | RHI_TEXTURE2DARRAY | 从 0 开始的整数层号 |
| IMAGE_TYPE_3D | 正整数深度 | BINDING_TEXTURE3D | RHI_TEXTURE3D | 归一化 W |

三个宏使用相同的 `(group, binding, T, name)` 形参。单个 Texture2DArray 仅占一个绑定，`BindingDesc::count` 设为 1。原有的 `RHI_TEXTURE2D_ARRAY` 声明多个独立 Texture2D 描述符，`RHI_TEXTURE2DARRAY_ARRAY` 则声明多个独立 Texture2DArray。编译时按 Slang 反射匹配资源形状，绑定时也检查图像类型。

~~~cpp
ObjPtr<IImage> volume = device->CreateImage({128, 128, IMAGE_FORMAT_R8G8B8A8_UNORM, 1, IMAGE_TYPE_3D, 6});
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
- `mip_levels = 0` 只分配完整链。立方体和数组仅缩小 XY，体纹理还将深度缩小为 `max(1, depth >> mip)`。可用 `ImageMipDesc` 查询当前层级。手动填充所有会被采样的层级，或通过 `ImageView{image, base_mip, mip_count}` 限定访问范围。视图覆盖全部面、层或 Z 切片，shader LOD 0 对应 base_mip。
- 新类型提供颜色纹理采样和传输。深度、RW、渲染附件、独立清屏、自动生成 mip 仍限现有二维路径。设备的二维格式能力不足以推断特定维度或深度一定可用，需检查 `CreateImage` 结果。

## 为什么用一个 slice 参数

三种 API 都支持对整个纹理视图采样、按 mip 选择范围，但把数组层和体深度放在不同位置。前端把传输单位统一为一个 XY 平面，后端按类型决定 slice 对应哪一个原生参数。这样不需要调用者计算原生子资源号、体积跨度或暂存对齐。

| 操作 | D3D12 | Vulkan | Metal |
| --- | --- | --- | --- |
| 创建 | 立方体和数组用 TEXTURE2D，体用 TEXTURE3D，DepthOrArraySize 按类型解释 | 立方体须在 2D 图像创建时设置 CUBE_COMPATIBLE，并有 6 个 arrayLayers。3D 用 extent.depth 和单个 array layer | TextureTypeCube 本身含六个面，TextureType2DArray 设置 arrayLength，TextureType3D 设置 depth |
| 采样视图 | SRV 的 TextureCube、Texture2DArray 或 Texture3D，共用 t 寄存器类 | 视图分别为 CUBE、2D_ARRAY、3D，共用 SAMPLED_IMAGE 描述符 | 参数缓冲区声明匹配的 textureType，限制 mip 时派生同形状纹理视图 |
| 上传和回读 | 对颜色数组和立方体用 mip + slice × mipLevels，体用 mip 与 CopyTextureRegion 的 Z 坐标或源盒。暂存行按 256 字节对齐 | VkBufferImageCopy 选择 baseArrayLayer 或 imageOffset.z，单次复制深度为 1 | blit 编码器使用 slice 或 origin.z，另一项固定为 0 |
| 同步 | 数组和立方体传输只转换指定 mip 的单层，采样覆盖视图内全部层，体纹理按 mip 跟踪 | 按 mip 跟踪布局，递增上传不同切片时共用传输布局，覆盖写或换向时重新同步 | 由带依赖追踪的纹理与命令编码器排序 |

请把上传和后续使用按顺序提交到同一队列，跨队列使用显式等待。避免多个上下文同时修改同一纹理，即使写入不同切片。各后端的同步粒度不同，前端不能依赖切片之间独立同步。

## 保持跨后端结果一致

1. 立方体按 +X、−X、+Y、−Y、+Z、−Z 上传六面。统一素材的每面朝向和世界坐标约定，不要因为 Vulkan 的视口变换再次翻转纹理。使用非零方向，精确比较时避开主轴绝对值相等的边界和角点。
2. 数组层不参与线性过滤。显式取整并限制层号，避免依赖半整数舍入方式。体纹理第 z 个切片中心在 `(z + 0.5) / 当前 mip 深度`。使用相同的 U/V/W 地址模式，三参数采样器构造函数会让 W 沿用 V 的地址模式，避免重复寻址混入另一端。
3. 比较时统一格式、纹理坐标、过滤模式、LOD 与可见 mip。示例用 UNORM、三轴 clamp、线性过滤及 SampleLevel 的显式 LOD 0，排除隐式导数和各向异性差异。线性插值和写回量化可产生末位差异，测试使用数值容差。

## 同步与回归测试

D3D12 的内部状态转换接收起始 mip、mip 数量、起始层和层数。数量为 0 表示到末尾。更新单层后，下一次覆盖所有层的采样会重新检查该 mip。层状态一致时，连续绘制和计算只需判断视图内每个 mip 的代表状态。只有请求覆盖全部子资源且原状态一致时才合并屏障。二维 RW 的写入依赖保留。

Vulkan 同一 mip 上向前连续上传互不重叠的 XY 平面时，复用已有的传输布局。后续采样、读回和提交结束按跟踪的状态同步。进入渲染作用域前还要恢复待采样的传输布局，以便在作用域内首次绑定纹理。

维度测试还覆盖 64 层非零 mip 的交错写入与读回、先进入渲染作用域再绑定、乱序覆盖后复用原绑定、跨提交读回，以及计算队列中覆盖一层后重复派发。

## 最初版本的本机验证

Windows 原生、NVIDIA GeForce RTX 3090 Ti、驱动 32.0.16.2147、MSVC 14.44、Ninja Release。Metal 已实现，本机未编译或运行。

~~~powershell
cmake --build cmake-build-release --target demo_rhi_hello test_rhi -j 6
cmake-build-release/test/rhi/test_rhi.exe --gtest_filter=*Dimensions*
python test/rhi/test_demo_launcher.py cmake-build-release/demo/rhi_hello/demo_rhi_hello.exe --backend d3d12
python test/rhi/test_demo_launcher.py cmake-build-release/demo/rhi_hello/demo_rhi_hello.exe --backend vulkan
~~~

| 检查 | 实测结果 |
| --- | --- |
| 维度专项 | 共 7 项通过，包含描述符规则 1 项，以下 3 项分别运行于 D3D12 和 Vulkan，开启原生验证 |
| 切片传输 | 6×6 基图 mip 1，带行填充上传，逐面或逐层回读 2×2 子矩形，逐字节一致。非法视图和越界切片被拒绝 |
| Compute | mip 1 作为视图 LOD 0，六个轴向、六个数组层和六个体切片中心的 18 个读数均符合独立预期，按 255 倍数值比较，容差 0.01 |
| 共享 demo 离屏绘制 | 387×129，t=0，左中右中心 RGB 分别匹配 (68,147,243)、(35,212,172)、(141,215,123)，各通道容差 1 |
| 启动器与窗口 | 两后端 CLI 各 4/4 通过。实际窗口各运行约 2 秒，发送 WM_CLOSE 后返回菜单，EOF 正常退出，退出码 0 |
| Release 回归 | 在增加最后两个 Compute 用例前运行 test_rhi，286 项中 241 通过、45 按测试条件跳过、0 失败。追加后重新构建并运行上述 7 项维度专项 |
