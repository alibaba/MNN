---
name: cpu-optimize
description: 定位 MNN CPU 算子或 LLM 的性能瓶颈，区分线程、调度、布局、派发和内核问题，验证实际 ISA 并对齐跨框架基准。
---

# CPU 性能定位

先按[诊断流程](diagnose-and-route.md)固定模型、输入、线程、精度与预热方式，核对[开关](../shared/env-registry.md)和真实路径。按平台看 [ARM](arch/arm.md)、[x86_64](arch/x86_64.md) 或 [RISC-V](arch/riscv.md)。共用约束见 [CPU 入口](../SKILL.md)。

1. **缩到算子。** 从端到端耗时找时间占比相对工作量偏高的算子。用真实 shape、布局和精度复现。跨框架对齐融合边界，把打包、转换和同步计入同一范围。
2. **判断瓶颈。** 线程扩展差、任务过碎看[运行时与调度](runtime-and-scheduling.md)。重排、拷贝、缓存或内存带宽看[布局与内存](layout-and-memory.md)。查到派发错误先修选路。确认热点在计算内核且有收益空间再进[内核开发](../kernel/SKILL.md)。
3. **回到原场景。** 按[构建与跑分](../shared/build-test-and-benchmark.md)对照局部和整模结果，区分 prefill 与 decode。固定档位错查[跨层回归](bugfix.md)，上板按 [RISC-V 验证](../shared/riscv-remote-validation.md)。改测试阶段看 [CI](../../test-ci/SKILL.md)。

## 内核复用与命名

按实际运算在 [CoreFunctions](../../../source/backend/cpu/compute/CommonOptFunction.h) 和 [CoreInt8Functions](../../../source/backend/cpu/compute/Int8FunctionsOpt.h) 查已有内核。沿指针赋值找到目标架构和精度的实现，对照调用方核实布局、转置、累加精度、原地读写、尾块和量化后处理。小 shape 比较打包后计算和直接循环的总耗时。复用会增加访存时，评估扩展现有入口以保留融合。

新增内核按实际运算命名，必要时注明输入输出排列、精度或指令集。禁止按调用场景命名。例如 Flash Attention 中只做乘加的内核，名称写明乘加和布局，不带 `FlashAttention`。
