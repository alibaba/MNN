---
name: add-new-op
description: 为 MNN 框架新增算子。包含 Schema 定义、形状计算、几何计算、后端实现、单元测试的完整 TDD 流程。分 5 步执行，每步有独立测试标准。
---

# MNN 新增算子 SKILL

> **触发条件**：当用户请求为 MNN 添加/实现一个新的算子时触发。常见表述包括："添加xxx算子"、"实现xxx op"、"支持xxx操作"等。

## 概述

本 SKILL 指导 AI Agent 为 MNN 框架新增算子支持。采用 **TDD（测试驱动）模式**，每一步都有明确的测试标准。

### 算子改动自查

- **先复用。** 扩展已有算子和测试前先查同类实现、`CoreFunctions` 和共享 kernel。能复用就不新增函数、文件或管理类。因性能保留专用实现时要有对比数据。NEON 等指令放在架构实现层，由函数表派发。
- **分清职责。** 静态图融合优先复用 Converter。新增融合算子由各目标后端直接实现，禁止在 Geometry 按后端能力决定是否拆图。回归检查实际执行后端、算子数量和数值。不要为单个模型或后端改写 `Schedule`、`Pipeline`、`Session` 的通用语义。克隆候选由 `StaticModule` 筛选，实际能力由后端 `onClone` 决定。
- **分离算法和计算。** 例如 Indexer 选 token，Attention 消费索引。用显式参数表达语义，输入个数只用于校验和读取可选项。公共配置统一解析，字段用驼峰命名并写明对象和用途，如 `keyCacheQuantMode`。
- **按阶段校验。** 静态约束在形状推导或 resize 检查，保留静态图绕过推导时必需的校验。执行时只检查动态数据和状态。禁用 resize 缓存前，先验证固定形状下复用命令是否会读到过期参数。
- **清理过渡代码。** 先核实已发布模型和接口。首次引入的功能无需兼容开发中的旧图。重构后全局查找失效的保护分支、别名、注册、派发表和重复测试。
- **检查开销与集成。** 循环外备好临时数组和向量，并行时按线程复用。新增 OpType 沿用同类编号区间，核对各构建使用的 Schema、生成物和注册，验证可选宏开关两种构建。

### 核心原则

**iOS 打包检查。** 增删、移动或重命名 iOS SDK 文件，或改变编译条件、链接依赖时，提交前执行 [podspec 检查](../test-ci/SKILL.md#ios-podspec)。新增算子时核对注册、形状推导、几何计算和后端实现，需要更新的 `MNN.podspec` 随代码一并提交。

**提交前检查代码风格。** 算子、后端、着色器（含内嵌源码）和测试中的 `if`、`else if`、`else` 分支体必须用 `{}` 包围，禁止省略单条语句的大括号。新增手写源码按同目录惯例补齐文件头，生成文件从源文件重新生成。

**优先级顺序**：几何计算 > 后端实现

- **几何计算**：如果新算子可以通过已有算子的拆解、组合实现，优先用几何计算，不需要为每个后端单独实现
- **后端实现**：如果算子无法拆解，或性能敏感需要原生实现，则添加后端实现

### 注意事项

> **严禁访问以下目录**：`schema/private/` 和 `source/internal/`，包含内部私有代码，**不得读取、修改或引用**。

> **名字必须等于真实物理量**：新增或修改任何后端算子 / kernel 代码时，变量、字段、宏名指代的必须是代码里真正装的那个量——`blockSize` 是"块内元素数"还是"每行块数"、`step` 是元素数还是字节数、shape 门禁的自变量是通道数还是 tile 数。名字骗人不会报错（编译、对拍、单测都过），但后续基于它写的阈值、门控、分档会一起错。写完对着实际索引 / 指针算术复核一遍，不符就改名。

> **不要加多余打印**：失败路径先返回上游能拿到的 `ErrorCode`，不要再补一条 `MNN_ERROR`。错误码上抛后上游已经打印——`StaticModule::onForward` 的 `FUNC_PRINT(code)`（`express/module/StaticModule.cpp:837`），Metal 侧 `source/backend/metal/MetalAttention.mm:605` / `:665` 也已有 OOM 打印；后端再打一遍是重复噪声（`MNN_ERROR` 在 macOS 就是 printf）。只有上游拿不到的信息才值得打：具体文件路径、被违反的不变量、不中断执行的警告。改失败路径时顺带检查旧打印是否已失效——回退语义变了，原来那句描述就不成立。

> **临时 owning 指针用智能指针**：函数内新建、用完即弃或最终交给成员的 `Tensor*` 一律用 `std::unique_ptr<Tensor>`，不要裸指针 + 显式 `delete` + 手动置空（写法见 `source/backend/cpu/CPUKVCacheManager.cpp:33` / `:94` / `:592`、`source/backend/metal/MetalKVCacheManager.mm:161` / `:337`）。提交时 `release()` 移交给 `shared_ptr` 成员。**关键区分**：`onAcquireBuffer` 成功之后再失败，必须先 `onReleaseBuffer` 归还后端缓冲，再让析构 `delete` Tensor 对象——这是两次不同的释放，智能指针只负责后者，只写 `delete` 会泄漏后端缓冲。非 owning 别名（指向 `inputs[i]` 或成员 `.get()`）不适用，保持裸指针。

> **算子边界与文件组织**：独立新 `OpType` 应按通用算子设计，并在各后端单独建文件，不附加在特定模型或其他算子的文件中；已有算子的模式扩展（如 `Attention` 的 sparse 分支）应合入原算子，且不得给未启用该特性的模型增加额外 schema 字段或包体积开销。公共辅助结构与汇编 `extern "C"` 声明归入既有公共头文件（如 `source/core/AttentionCommon.hpp`、`CommonOptFunction.h`、`Arm82OptFunc.hpp`），不随意新增零散头文件。

> **Geometry 层保持后端无关**：`source/geometry/` 不得 `#include` 后端私有头文件、引入后端编译宏（如 `MNN_METAL_ENABLED`）或硬编码单后端调试开关与性能 hack；仅允许在必要处通过 `context.support(...)` 或 `context.forwardType()` 做能力分流。

> **条件编译、函数表与命名规范**：仅在可选宏（如 `MNN_SUPPORT_TRANSFORMER_FUSE`）开启时存在的函数，其声明、定义与函数指针赋值必须受同一宏保护，并尽量合并为连续的 `#ifdef` 块；低精度函数表（`Arm82` / `BF16`）继承自 FP32 表时，未提供对应低精度实现的指针必须显式置 `nullptr`（防止将 2 字节数据误按 4 字节读取）。整型极值统一使用 `INT_MAX` / `INT_MIN`（`<climits>`），后端局部变量使用项目惯用简称（`cpuBn` / `mtbn` / `vkBn` / `cudaBn`），避免直接使用 `cpu` / `metal` / `vk` / `cuda`。

> **验证优化。** 用单测和真实模型对拍，确认融合或缓存实际命中并覆盖未命中路径。固定模型、量化、设备和输入长度，分别对比 prefill 和 decode。

---

## 核心文件清单

| 目录/文件 | 作用 | 何时修改 |
|----------|------|---------|
| `schema/default/MNN.fbs` | 算子类型和参数定义（开源版） | **每个新算子都需要**；内部仓库实际生成走 `schema/private/`，计划开源发布的算子**两份都要改**，详见 `step1-schema.md` §1.5 |
| `schema/default/CaffeOps.fbs` | Caffe 框架算子参数 | 有参数时 |
| `schema/default/TensorflowOp.fbs` | TF 框架算子参数 | 有参数时 |
| `source/shape/Shape*.cpp` | 形状（维度）计算 | 输出形状与输入不同时 |
| `source/geometry/Geometry*.cpp` | 几何计算（算子拆解） | 优先实现 |
| `source/backend/cpu/CPU*.cpp/.hpp` | CPU 后端实现 | 无法几何拆解时 |
| `source/backend/metal/Metal*.cpp/.hpp/.metal` | Metal 后端实现 | 扩展到 Metal |
| `source/backend/opencl/execution/*.cpp/.h/.cl` | OpenCL 后端实现 | 扩展到 OpenCL |
| `source/backend/vulkan/image/execution/Vulkan*.cpp/.hpp` | Vulkan 后端实现 | 扩展到 Vulkan |
| `source/backend/cuda/execution/*.cu/.cuh` | CUDA 后端实现 | 扩展到 CUDA |
| `include/MNN/expr/ExprCreator.hpp` | 表达式 API 函数 | 需要用户可调用时 |
| `test/op/*Test.cpp` | 单元测试 | **每个新算子都需要** |
| `tools/script/register.py` | 注册脚本 | 添加 shape/geometry/backend 后运行 |

---

## 分步流程总览

```
┌──────────────────────────────────────────────────────────┐
│  步骤 1: Schema 定义 (step1-schema.md)                    │
│  输入: 算子名称、语义、输入输出定义                          │
│  输出: MNN.fbs 中的 OpType + 可选的参数 table              │
│  测试: flatc 编译通过                                      │
├──────────────────────────────────────────────────────────┤
│  步骤 2: 形状计算 (step2-shape.md)                        │
│  输入: 算子的输入输出维度关系                                │
│  输出: source/shape/Shape*.cpp                             │
│  测试: register.py 运行成功 + cmake 编译通过               │
├──────────────────────────────────────────────────────────┤
│  步骤 3: 几何计算或 CPU 实现 (step3-compute.md)            │
│  输入: 算子的计算逻辑                                      │
│  输出: Geometry*.cpp 或 CPU*.cpp                           │
│  测试: register.py + 编译通过                              │
├──────────────────────────────────────────────────────────┤
│  步骤 4: 单元测试 (step4-test.md)                         │
│  输入: 算子的预期行为                                      │
│  输出: test/op/*Test.cpp                                  │
│  测试: ./run_test.out op/MyOp 全部通过                     │
├──────────────────────────────────────────────────────────┤
│  步骤 5: 扩展后端与优化 (step5-optimize.md)                │
│  输入: 步骤 4 通过                                        │
│  输出: Metal/OpenCL/Vulkan/CUDA 实现                      │
│  测试: 各后端单元测试通过                                   │
└──────────────────────────────────────────────────────────┘
```

### 步骤选择指南

| 情况 | 需要执行的步骤 |
|------|--------------|
| 输出形状与输入完全一致，可几何拆解 | 1 → 3(几何) → 4 |
| 输出形状与输入不同，可几何拆解 | 1 → 2 → 3(几何) → 4 |
| 输出形状与输入不同，需要后端实现 | 1 → 2 → 3(CPU) → 4 → 5 |
| 输出形状与输入完全一致，需要后端实现 | 1 → 3(CPU) → 4 → 5 |

---

## 开始执行

**现在请打开 `skills/add-new-op/step1-schema.md`，开始步骤 1。**
