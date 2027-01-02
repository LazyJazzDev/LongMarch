# 用 GPU 生成间接绘制参数

`demo_rhi_hello --backend vulkan --device auto --module indirect` 启动演示。可将后端换成 `d3d12` 或 `metal`。空格暂停或继续，Escape 返回菜单。

每帧 CPU 更新一个 1 到 8 的整数。GPU 执行一次 `CmdDispatchIndirect`，两个工作组各写一条记录。左侧 `CmdDrawIndirect` 绘制青色三角形，右侧 `CmdDrawIndexedIndirect` 绘制橙色矩形。两列此消彼长，总数始终为 9。整个过程无需将绘制参数读回 CPU。

## 统一接口

在 `ICommandContext` 上增加三个纯虚函数，均返回 `bool`，参数均为 `IBuffer *arguments, uint64_t offset = 0`。每次调用读取一条记录，允许同一缓冲区按字节偏移放置多条记录。直接绘制和派发的签名不变，使用者需要重新编译。参数缓冲使用现有 `CreateBuffer`，可上传 C++ 结构体，也可由着色器按下表写入。

| 命令 | 记录类型 | 字节数 | 依次存放的 32 位字段 |
| --- | --- | ---: | --- |
| CmdDrawIndirect | DrawIndirectArgs | 16 | vertex_count, instance_count, first_vertex, first_instance |
| CmdDrawIndexedIndirect | DrawIndexedIndirectArgs | 20 | index_count, instance_count, first_index, vertex_offset, first_instance |
| CmdDispatchIndirect | DispatchIndirectArgs | 12 | x, y, z |

只有 `vertex_offset` 为有符号整数。示例中 `draw_args_` 的字节 0–3 放动画输入，字节 4–19 放普通绘制记录，字节 20–39 放索引绘制记录。计算着色器用 `asuint(-1)` 保留负基址的位模式。可对照 [scene.cpp](scene.cpp) 和 [generate.slang](shaders/generate.slang)。

## 原生差异及其影响

| 后端 | 调用及参数 | 同步及资源 |
| --- | --- | --- |
| Vulkan | `vkCmdDrawIndirect` 和 `vkCmdDrawIndexedIndirect` 可指定条数与步长，`vkCmdDispatchIndirect` 读取一条。绘制固定为 1 条，步长取记录大小，无需开启 multiDrawIndirect。 | 普通及 CUDA 共享缓冲增加 INDIRECT_BUFFER 用途。计算派发通过 DRAW_INDIRECT 阶段、INDIRECT_COMMAND_READ 访问同步。绘制的依赖并入开始渲染前的全图形阶段屏障，渲染中不额外插入缓冲屏障。 |
| D3D12 | 都使用 `ExecuteIndirect`。设备预建 DRAW、DRAW_INDEXED、DISPATCH 三个签名，各只含一项操作，步长等于原生结构大小。执行上限为 1，无计数缓冲，无需修改根参数。 | 图形和计算队列的增强缓冲屏障都将 `EXECUTE_INDIRECT` 同步阶段和 `INDIRECT_ARGUMENT` 访问纳入读取范围，覆盖上传或 UAV 写入后的间接读取以及读完后的再次写入。 |
| Metal | 渲染编码器调用 `drawPrimitives` 和 `drawIndexedPrimitives` 的间接重载。后者还接收当前索引缓冲、索引格式及绑定偏移。计算编码器调用 `dispatchThreadgroups` 的间接重载。 | 组内线程尺寸由计算程序提供。使用独立串行计算编码器与受跟踪资源，写完参数后结束编码，再由渲染编码器读取。 |

三个后端都能从 GPU 内存直接取参数，记录字段顺序相同。Metal 普通间接调用消费单条记录，Vulkan 多条绘制依赖可选特性，D3D12 可描述更复杂的签名。因此前端逐条调用，管线、绑定、拓扑和索引格式继续使用直接命令的设置。没有增加多命令计数缓冲或可编程签名接口。

Vulkan 后端要求设备同时支持两项独立特性。缺少任一项的设备不会出现在 `ICore::GetPhysicalDevices()` 中，直接创建设备也会失败。

- `drawIndirectFirstInstance` 允许普通和索引间接绘制使用非零的 `first_instance`。
- `shaderDrawParameters` 允许 Slang 生成的着色器读取 `BaseVertex` 和 `BaseInstance`。Slang 用 `VertexIndex - BaseVertex` 计算 `SV_VertexID`，用 `InstanceIndex - BaseInstance` 计算 `SV_InstanceID`。直接绘制或将 `first_instance` 设为 0 也可能用到这项能力。

## 保持结果一致

- `offset` 以字节计，须为 4 的倍数，且整条记录都在缓冲区内。设备、范围和偏移在录制时检查。失败应立即停止录制。GPU 在执行时读取记录，前端会保活缓冲区，但不会校验其中的计数和索引。
- `first_index` 按索引元素计，叠加在绑定索引缓冲时指定的字节偏移上。读取索引后再加带符号的 `vertex_offset`。示例绑定偏移 4 字节，UINT32 索引从第 1 个元素偏移处读取，故首个索引在字节 8，值 5 减 1 得到顶点 4。检查所有结果均在顶点缓冲内。
- `first_instance` 与直接绘制含义相同，按元素偏移逐实例顶点数据。例如 `first_instance = 5`、`instance_count = 3` 时，从绑定起点读取下标 5、6、7 的元素，Slang 的 `SV_InstanceID` 依次为 0、1、2。生成参数时应确保整个范围有效。示例用 `SV_InstanceID` 计算位置，不需要偏移实例数据，所以两条记录都写 0。
- 派发记录写工作组数，组内线程数由同一个着色器的 `numthreads` 决定。各轴组数须满足目标设备上限，D3D12 每轴最多 65535。处理尾组时在着色器内检查边界。
- 在渲染区间外派发，绑定计算程序和资源组。在 Main 或 Assist 队列的渲染区间内绘制，提前设置图形程序、视口、裁剪、顶点及所需索引缓冲。Compute 队列仅支持这三项中的派发。不要同时将同一命令的参数缓冲用作顶点、索引或着色器资源。
- 在开始渲染前完成参数写入。跨队列先提交生产者，将其 `GetEvent()` 放入消费者的 `SubmitInfo::waits`。复用参数空间前也须保证前一批消费者已结束。多线程生成记录时避免并发覆盖相同字段。

## Windows 验证报告

在 GeForce RTX 4060 Laptop GPU 上，Debug 和 Release 的 D3D12、Vulkan 均通过 [间接命令测试](../../../../test/rhi/indirect_test.cpp)。Main 队列上传黑、红、绿三个实例，Assist 队列分别以 `first_instance = 1` 和 `2` 执行普通和索引间接绘制。回读图像左半为红色、右半为绿色，两次绘制的 `SV_InstanceID` 都从 0 开始。GPU 生成参数的示例继续覆盖零偏移。

使用 [Vulkan Profiles 回归测试](../../../../test/rhi/test_vulkan_rendering_paths.py) 分别关闭 `drawIndirectFirstInstance` 和 `shaderDrawParameters`。两种情况下，唯一的适配器均从枚举结果中消失，自动选卡返回空，直接创建也在调用 `vkCreateDevice` 前被拒绝。两项均可用时，设备创建和间接绘制均通过。Metal 未在本机编译或运行。

以下为加入非零实例偏移测试前的验证记录，使用 Windows 原生 Release、Ninja、MSVC、NVIDIA GeForce RTX 3090 Ti，驱动 621.47。

| 项目 | 实际结果 |
| --- | --- |
| `test_rhi --gtest_filter=*RhiIndirect*`，显式开启后端诊断 | D3D12、Vulkan 各 4/4。200×200 离屏图检查 1、5、8 三种动画状态下两列的 16 个采样位置。另测 CPU 上传、Main → Assist 事件、UINT16 索引、提交前释放句柄、Compute 队列按 3×2×2 组和每组 4 线程回读 48 个整数，以及错误范围、未对齐、溢出、缺少渲染区间或程序。 |
| 设置 `LONGMARCH_RHI_WINDOW_TESTS=1`，筛选 `*RhiIndirect*:*RhiRasterizer*:*RhiProgram*:*ComputeQueue*` | 60/60，包含上面的专项验证。 |
| `python test/rhi/test_demo_launcher.py <demo_rhi_hello路径> --backend <后端>` | D3D12、Vulkan 各 4/4。另分别启动 indirect 窗口，约两秒后发送关闭消息，均正常返回菜单并退出。 |
| 额外 Vulkan 同步验证 | SDK 1.4.321.0 常规验证通过，额外开启同步检查时 Assist 用例触发验证层 DLL 内部 `GetResourceUsageInfoFromRecord` 访问异常。单独加载官方 SDK 1.4.363.1 验证层，启用 `VK_LAYER_VALIDATE_SYNC=1` 和 `VK_LAYER_SYNCVAL_SUBMIT_TIME_VALIDATION=1`，专项测试连续三轮均 8/8，未报告同步错误。 |

D3D12 调试层提示 820，离屏目标创建时未指定优化清除值，可能影响清屏性能。测试检查像素及整数结果，未测量性能。
