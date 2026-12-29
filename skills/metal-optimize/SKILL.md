---
name: metal-optimize
description: 开发或优化 MNN Metal 算子、着色器、图融合和调度。用于定位 Apple GPU 瓶颈、核对选路、排查数值错误和验证真机收益。
---

# Metal 后端

性能问题先做[算子基准与诊断](op-bench-and-diagnosis.md)。确认实际设备、精度和 pipeline，比较 GPU 忙碌时间与端到端耗时。跨框架对齐工作量和惰性图执行边界。用多个长度拟合 `t = a + b·N`，区分固定开销和随输入增长的成本。

| 观察 | 下一步 |
|---|---|
| 单个 kernel 占主要时间 | 读[内核规范与优化](kernel-dev-and-optimize.md)第 1 部分和 2.0。临时移除一类工作估算其成本，分清带宽、指令、占用率和同步。消融产物只做诊断。 |
| decode GEMV、prefill GEMM 或长 KV 变慢 | 同一分册 2.1–2.4 对应 GEMV、GEMM、Attention、LinearAttention。2.3.8 核对路由，2.3.4 查 coop-tensor。 |
| dispatch 太多、融合未命中或融合后输出异常 | [图融合](graph-fusion.md)从导出、转换、后端到 `setupFusion`。检查其他消费者和[内存别名](../general-debug/memory-aliasing.md)，尤其前驱输入被后继输出复用的情况。 |
| decode 期间 CPU 阻塞、GPU 空闲或上传等待 | [运行时调度](runtime-scheduling.md)核对 resize、commit、fence、H2D 和 Encode Replay。命令失败先排查[越界](../general-debug/gpu-oob.md)。 |

## 写或改 kernel

1. 先读[算子改动自查](../add-new-op/SKILL.md#算子改动自查)。核对 dtype、布局、线程组与同步，复用 shader、pipeline 和编码函数。变更布局要同时改所有读写方。按实际 dispatch 的线程组数和字节步长命名，临时缓冲在循环外准备，按线程复用。
2. 先查 `architecture.name`、`isSupportTensorApi()` 和 [环境开关](env-registry.md)。列出命中与回退。用 `preprocessorMacros` 控制变体，同步 shader 条件、pipeline 缓存 key、宏字典和 `onResize` 的 grid/threadgroup。需要 half 吞吐的 simdgroup MMA 两个乘数均保留 half，累加可用 float。
3. 内嵌代码用 [MNN_METAL_SHADER](../../docs/compile/embedded_sources.md#新增-metal-shader)，检查[压缩表和残留明文](../binary-size/SKILL.md)。独立 `.metal` 按生成脚本更新。遵守[代码规范](../../AGENTS.md)，涉及 iOS 构建时核对 [podspec](../test-ci/SKILL.md#ios-podspec) 的实现、ARC、着色器头和框架。

## 验证与记录

按[构建和测试](build-and-test.md)先对拍再计时。确认没有回退到 CPU，区分 fp32 逐位相同和 fp16 greedy token 一致。用算子标定内核参数，用整模验证选路。在[目标设备](../test-ci/ios-llm-bench.md)关闭 profile，预热后交替运行同配置的基线与优化构建，不跨芯片外推。

当下游在 resize 后段决定是否融合时，记录每个新形状的首次 forward，复测稳态和未融合路径。普通模式和 Shader Validation 分开对拍，多阶段内核还要检查中间张量和持久状态。

**提交前移除为本次 A/B 测试新增的环境变量开关、读取代码和临时分支。** 严控[新增环境变量](env-registry.md#新增开关的规范)。按设备能力和输入形状自动选路，保留必要的安全回退，不为将来回滚预留开关。

分册只记可复用的原理、适用边界与验证方法。单次数据和实验过程留在评审记录。
