---
name: cpu
description: 处理 MNN CPU 后端的性能、选路和正确性问题，按任务进入 ARM、x86_64、RISC-V 的性能诊断或 kernel 实现。
---

# CPU 后端

| 当前问题 | 从这里开始 |
|---|---|
| 性能慢、跨框架对比、怀疑退回通用实现 | [性能定位](optimize/SKILL.md) · [从模型缩到算子](optimize/diagnose-and-route.md) |
| 已定位热点，要改 SIMD、汇编、pack 或派发表 | [内核开发](kernel/SKILL.md) · [正确性矩阵](kernel/correctness-gate.md) |
| 固定线程数、精度、长度或 ISA 才错 | [CPU 回归](optimize/bugfix.md)，先查调度与布局的 stride、pack 与 tile、函数表与 ABI |
| 同输入多次运行不同 | [非确定性](../general-debug/nondeterminism.md) |
| 构建、跑分、查开关或上板 | [构建与基准](shared/build-test-and-benchmark.md) · [开关表](shared/env-registry.md) · [RISC-V 板端](shared/riscv-remote-validation.md) · [CI](../test-ci/SKILL.md) |

## 三侧不同构对照表

先确认构建包含目标实现，再看运行时函数表、执行器和实际调用。ARM 和 x86_64 使用 `MNN_CPU_TARGET` 降档前需以 `-DMNN_PIPELINE_PROFILE=ON` 重建。对比时同时核实 `MNN_CPU_USE_DEFAULT_BACKEND` 的影响。

| 平台 | 精度和注册 | 对照方式 |
|---|---|---|
| ARM [诊断](optimize/arch/arm.md) · [实现](kernel/arch/arm.md) | NEON、sdot、smmla、SME2 与 fp32、fp16、bf16 分开看。Arm82 的 fp16 表逐字段设置，`bytes=2`、`pack=8`。漏项可能无效。 | 目标档 0–3。fp16 在默认后端开关之前选择。 |
| x86_64 [诊断](optimize/arch/x86_64.md) · [实现](kernel/arch/x86_64.md) | SSE 在基表，AVX2/AVX512 复制后覆盖。漏项可能沿用 SSE。Low 仍为 4 字节。 | 目标档 0–4，区分 FMA、VNNI。强制默认后端会绕过 AVX2/AVX512，pack 回到 4。 |
| RISC-V [诊断](optimize/arch/riscv.md) · [实现](kernel/arch/riscv.md) | RVV 和厂商实现覆盖同一基表，`RVVBackend::onCreate` 选专用执行器。张量仍是 FP32、pack 4。K3 Low 可在 W4 投影和因果注意力内部用 FP16 面板、FP32 累加。 | `MNN_RVV_SPACEMIT_IME2` 开关需两个独立构建。默认后端跳过专用执行器，基表仍保留。仅隔离 K3 half prefill 时进程启动前设 `MNN_CPU_DISABLE_IME2_HALF_PREFILL=1`。 |

## 共用的前置纪律

- 先查[算子职责](../add-new-op/SKILL.md#算子改动自查)和[内核复用与命名](optimize/SKILL.md#内核复用与命名)。`CPU*.cpp` 只编排，架构宏、intrinsic、汇编和 `__fp16` 计算放架构层，经 `functions()` 或 `int8Functions()` 调用。
- 循环外备好数组和向量容量，按线程复用独立缓冲。遵守[分支大括号和文件头规范](../../AGENTS.md)。涉及 iOS 文件、编译或依赖时核对 [podspec](../test-ci/SKILL.md#ios-podspec) 中的 CPU、汇编和 ARM82 子规格。
- 先对齐输出，再记录设备、ISA、shape、精度和线程数。低比特核还要验证模型 prefill 和 decode。可复用的结论[回写](../retrospective/SKILL.md)对应分册。
