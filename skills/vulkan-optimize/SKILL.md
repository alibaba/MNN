---
name: vulkan-optimize
description: 优化 MNN Vulkan 算子和 GLSL shader，接入协作矩阵、subgroup 或设备扩展，核对 SPIR-V、权重布局、调度、缓存及 Android 真机性能。
---

# Vulkan 后端

## 选择优化方向

- **A 模型。** 用[真实输入建立基准](benchmark.md)。先比较 CPU 命令录制、调度和 GPU 耗时。prefill 若受 CPU 限制，优先看命令复用和 dispatch 次数。
- **B 指定算子。** 先确认选路。多个 shader 或转换耗时高就查算子组织、融合和访存。单个 shader 是热点时按[优化手册](optimization-handbook.md)判断带宽、计算或占用率，再进入[内核实验](kernel-opt.md)。每轮只改一个因素，通过后做[集成回归](integrate.md)。
- **C 新特性。** 按[接入流程](new-feature.md)在目标设备跑通示例，缺示例时向用户索取。通过 `VulkanDevice` 的 `getCoopMatInfo()`、`getSubgroupInfo()` 和 `getSubgroupSize()` 查询能力，核对 spec constant 与 host 的 `getPipeline` 参数。支持和不支持的设备都验证，保留原回退。

## 入口定位

1. 先查 `CMakeCache.txt`。`MNN_VULKAN_IMAGE=OFF` 对应 `source/backend/vulkan/buffer/`，LLM 走此树。`ON` 对应 `image/`。在选中的 `execution/` 查 `OpType`，追 `onCreate` 和 `onEncode` 到实际 shader。
2. 低比特 1×1 看 `VulkanConvolution.cpp`。核对 Adreno 协作矩阵能力、int4/int8 限制及非对称逐通道 S8S8S32 条件，区分 `VulkanConv1x1CoopA8`、`VulkanConv1x1Coop` 和 `VulkanConv1x1General`。以实际生产路径作基线。
3. Attention prefill 看 `VulkanAttention.cpp` 的 Q 重排、状态初始化、分块 QK、softmax、QKV 和收尾。检查 coop、subgroup 和 nosubgroup 的命中条件。

## Shader 修改流程

修改 `execution/glsl/*.comp` 后同步生成嵌入的 SPIR-V。新文件在 `glsl/macro.json` 核对 `useFP16`。按对应 `compiler/makeshader.py` 的头部与参数生成 FP32、FP16 和必要的 nosubgroup 变体。

- 对目标 shader 走 `glslangValidator -V`、`spirv-opt -O`、`xxd -i`，涉及 coop/subgroup 时核实目标环境。可用 `spirv-val` 检查。工具链版本会重排其他字节数组，隔离生成并只更新目标数组及长度。
- 检查 `AllShader.cpp`、`AllShader.h`、`VulkanShaderMap.cpp`、host pipeline 和回退。逐位核对权重准备与解包、stride、分配大小和 workgroup 单位，检查 diff 是否带入无关生成物。

## 编译与真机运行

以下为 Android arm64 合并库示例。设置 `ANDROID_NDK`、`ANDROID_SERIAL`，把设备上的配置和输入文件路径分别赋给 `VK_CONFIG`、`PROMPT`。在独立测试目录切换 shader 时先清理该测试的旧 pipeline cache，避免加载失效数据。

```bash
mkdir -p project/android/build_64
cd project/android/build_64
../build_64.sh -DMNN_VULKAN=ON -DMNN_VULKAN_IMAGE=OFF -DMNN_BUILD_LLM=ON -DMNN_ARM82=ON -DMNN_GPU_TIME_PROFILE=OFF
cmake --build . --target llm_demo --parallel 8
adb devices
adb -s "$ANDROID_SERIAL" shell mkdir -p /data/local/tmp/MNN/vk-bench
adb -s "$ANDROID_SERIAL" push libMNN.so llm_demo /data/local/tmp/MNN/vk-bench/
adb -s "$ANDROID_SERIAL" shell "cd /data/local/tmp/MNN/vk-bench && rm -f tmp/mnn_cachefile.bin && LD_LIBRARY_PATH=. ./llm_demo '$VK_CONFIG' '$PROMPT' 32"
```

## 正确性验证

先对照 CPU 张量，再用 `MNNV2Basic.out` 单层，最后同输入 greedy 对照整模。CPU 本身异常时，用冻结的原 GPU 库做回归对照。常用 fp16 绝对误差上限 `1e-2`，反量化加 fp16 为 `1e-1`，以既有验收要求为准。数学等价改动检查逐 token 一致。

融合保留原逐元素运算的类型和舍入位置。GEMM 的 FP32 累加不能推导出后续 SiLU 的精度。逐项核对 exp、加除乘和 cast，用未融合实现覆盖较大正负值，必要时比较固定输入的完整 logits。

## 性能测量

`MNN_GPU_TIME_PROFILE=ON` 只看占比。正式跑分关掉 profile，确认目标 GPU 无回退，隔离变体缓存，单列冷启动。预热后交替配对 A/B，报告每轮与端到端收益。Adreno、Mali 和 MoltenVK 的结果分别记录。可复用结论更新到优化手册。
