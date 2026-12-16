---
name: cpu-kernel
description: 在性能定位后实现或移植 MNN CPU kernel，核对 SIMD、汇编、低比特权重布局、ABI、函数表、运行时派发与回退。
---

# CPU 内核开发

未定位热点先做[性能诊断](../optimize/SKILL.md)。按[内核复用与命名](../optimize/SKILL.md#内核复用与命名)查两张函数表。现有实现无法满足需求时才增加函数，按运算和布局命名。

## 1. 分级实现和验证

| 阶段 | 进入下一步前的证据 |
|---|---|
| 标量参考 | 优先复用现有标量版，按[正确性检查](correctness-gate.md)的四个比较点对齐 |
| C++ 模拟 | 按指令实际分组、lane 广播和寄存器布局模拟，对照标量各阶段。简单逐元素计算可略过 |
| intrinsic | 目标 ISA 与参考结果一致，最小矩阵通过。达到性能目标即可停止 |
| 最小汇编 | 仅在实测寄存器分配、解包或流水限制收益时使用。每次迁移一个 tile 或 ISA，保留安全路径，跑完整矩阵并复核注册 |

按 [CPU 平台差异](../SKILL.md#三侧不同构对照表)选择 [ARM](arch/arm.md)、[x86_64](arch/x86_64.md) 或 [RISC-V](arch/riscv.md)。ARM 的 ISA 与精度交叉验证，x86_64 分清 VNNI 和 FMA，RVV 与 IME2 用独立构建。展开循环前列寄存器存活区间，保护累加器、上下界、scale、bias、零点和解包常量直至最后使用。

## 2. 同步检查调用方

- [布局和 ABI](pack-and-abi.md)。同时核对 packer、tile、cell stride、`MNNGetGemmUnit`、权重重排、mixed/online 选择和核指针。W2/W3/W4 还要看 metadata 步进。用实际指针算术核对元素、字节、块和通道等单位。
- [派发和注册](dispatch-and-register.md)。`CPU*.cpp` 经 `functions()` 或 `int8Functions()` 调用，不写 ISA 条件或底层实现。新函数指针初始化为 `nullptr`。内核仅供可选功能使用时，调用、声明、实现、函数表成员和指针赋值必须用同一功能宏保护。检查基表、架构覆盖和 Arm82/BF16 二级表，验证宏开、关两种构建。
- [构建和测试](../shared/build-test-and-benchmark.md)。核实实际命中和回退，按 ISA、精度、线程和尾块对照，低比特还要跑整模。RISC-V 按[板端流程](../shared/riscv-remote-validation.md)。固定档位错误查[跨层契约](../optimize/bugfix.md)，非确定错误查[通用排查](../../general-debug/SKILL.md)。新增算子或改变 iOS 目标时遵循[算子检查](../../add-new-op/SKILL.md#算子改动自查)。
