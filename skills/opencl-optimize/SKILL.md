---
name: opencl-optimize
description: 优化 MNN OpenCL 模型、算子或 kernel，接入新扩展，排查 Buffer/Image 选路、权重打包、代码生成和调优缓存问题，在 Android GPU 上验证。
---

# OpenCL 后端

## 选择优化方向

- **A 模型。** 按[基准流程](benchmark.md)用真实输入 profile，分开看 prefill 和 decode。
- **B 指定算子。** 复现目标 shape、精度和内存模式。与模型路径执行相同的选路检查。
- **C 新特性。** 按[扩展接入](new-feature.md)在目标设备先跑通示例。缺少样例时向用户索取。在 `OpenCLRuntime` 核实版本、扩展和设备能力，默认关闭未确认的能力。能力条件同时控制 build options、扩展声明和 dispatch，保留原路径并验证支持与不支持的设备。

### Step A.2 判断优化级别

多次 dispatch、格式转换、raster 或串行工作占主导，先改算子组织与数据流。单核占主导，按[优化手册](optimization-handbook.md)测带宽利用率、计算强度和占用率，再做[内核实验](kernel-opt.md)。可在框架内迭代，或用独立 demo 缩短测试，再回框架按[集成检查](integrate.md)复验。每次只改一个因素。

## 入口定位

1. 在 `source/backend/opencl/execution/` 查 `OpType` 对应的 Buffer 或 Image Execution。把 batch、量化位数、权重存储、尾通道和工作组大小代入 `onResize`，追到 `buildKernel`。确认真实函数名和编译选项。
2. 低比特卷积查 `ConvBufLowMemoryExecution`。量化权重在 2/3/4/8 bit 间分派。prefill 时 `useFPWeightGemmLowMemory` 等调优结果可能选择先解量化再走 FP GEMM，确认原生 int4 路径实际命中。
3. `numThread` 在这里编码内存模式。`68 = 64 + 4` 强制 Buffer，适合 LLM 或仅支持 Buffer 的用例。其他算子按生产配置验证，例如 `4` 为自动选择。仅传后端 `3` 仍可能选错模式或退回 CPU。

## .cl 修改流程

在 `source/backend/opencl/execution/cl/` 修改 `.cl` 后运行 `python3 opencl_codegen.py . .`。检查对应 `*_mnn_cl.cpp`、映射和构建后库中的新宏或内核名，审查其他生成差异。运行时读取嵌入字符串。

- 新增 `QUANT_BIT` 同时检查 `WGS >= 8` 与小工作组的主循环和尾部。核对 host pack、kernel unpack、步长、符号和零点，避免 helper 与调用点重复加偏移。确认宏拼写、尾通道和向量单位。
- 复用 `FLOAT`、`FLOAT4`、`CONVERT_FLOAT4`、`onAcquireBuffer`、`buildKernel` 和 `runKernel2D/3D`。扩展 pragma 用 host 传入的宏保护。注意老驱动编译、首次使用成本及 Adreno/Mali 差异。

## 编译与真机运行

从仓库根目录开始。设置 `ANDROID_NDK`、已授权的 `ANDROID_SERIAL` 和注册测试名 `TEST_CASE`。以下示例使用合并库，分离构建需一并推送对应依赖。

```bash
mkdir -p project/android/build_64
cd project/android/build_64
../build_64.sh -DMNN_OPENCL=ON -DMNN_BUILD_TEST=ON -DMNN_ARM82=ON -DMNN_BUILD_LLM=ON -DMNN_GPU_TIME_PROFILE=OFF
adb devices
adb -s "$ANDROID_SERIAL" shell mkdir -p /data/local/tmp/MNN
adb -s "$ANDROID_SERIAL" push libMNN.so run_test.out /data/local/tmp/MNN/
adb -s "$ANDROID_SERIAL" shell "cd /data/local/tmp/MNN && LD_LIBRARY_PATH=. ./run_test.out '$TEST_CASE' 3 2 68"
```

`precision` 为 1 时测 fp32，2 时测 fp16。端到端推送同版 `llm_demo` 和依赖，设置 `backend_type=opencl` 后在设备工作目录执行 `LD_LIBRARY_PATH=. timeout 180 ./llm_demo <config> <prompt>`。掉线先查设备状态和内存，避免重复提交。

## 正确性验证

核对执行数和 profiler 或日志中的实际 GPU 路径。依次比较 CPU 张量、`MNNV2Basic.out` 单层和整模。典型绝对/相对误差上限为 fp32 的 `1e-5 / 1e-4`、fp16 的 `1e-2 / 5e-3`、反量化加 fp16 的 `1e-1 / 1e-2`，遵循具体算子的既定标准。固定输入与 greedy，对照前 N 个 token。CPU 基线异常时用已验证的原 GPU 库作回归对照，说明该对照的局限。

## 性能测量

`MNN_GPU_TIME_PROFILE=ON` 只用于定位，确认聚合的 op 对应实际 kernel。最终用关闭 profile 的构建。各版本用独立工作目录隔离 `tmp/mnn_cachefile.bin`，固定 shape 顺序，分别预热至编译和调优稳定，再交替配对 A/B，单列冷启动。若换库触发重调优，分别连续跑至稳态再配对。报告设备、模式、精度和整模结果。可复用的技巧和陷阱归入手册。
