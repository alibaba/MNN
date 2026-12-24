---
name: test-ci
description: 运行或调整 MNN 静态检查、主机和 Android 回归，从摩天轮提测单跑手淘 Android 或 iPhone 的 Walle / UniAPI 回归，验证 iOS podspec，实测 LLM 性能，审查测试覆盖与跳过项。
---

# MNN 测试与 CI

从仓库根目录调用脚本。自行构建或运行测试二进制时，使用当前工作区的构建目录，并在产物所在目录运行。

| 目标 | 入口 |
|---|---|
| 手淘摩天轮提测单（`submitTestId`）、Android / iPhone 端侧大模型业务回归 | 按 [mtl-release](../mtl-release/SKILL.md) 进入 [Walle / UniAPI 真机回归](../mtl-release/walle-regression.md)，直接用提测包，无需本地编译 |
| 静态检查、主机 CPU 回归 | [test.sh](../../test.sh) 的 `./test.sh static` 或 `./test.sh local` |
| Android arm64 真机 | `adb devices` 确认授权，再跑 `./test.sh android <serial> [filter]`。默认 `all`，可选 `cpu`、`opencl`、`opencl-image`、`opencl-buffer`、`vulkan`、`gpu`、`unit`、`lowmem`、`android-ci` |
| 配置阶段、增补用例或查日志 | [回归分册](test-suite.md) · [测试矩阵](../../test_stages.json) · [字段和示例](../../docs/testing.md) |
| iPhone/iPad 的 Metal 或 CPU 跑分 | 按 [iOS LLM 实测](ios-llm-bench.md) 运行 `ios_llm_bench.sh`，分开报告 prefill 和 decode |

## 判断是否通过

- 看退出码、阶段汇总和 `logs/test-<UTC-timestamp>/<stage>.log`。分清通过、失败和跳过。`run_test.out` 过滤为空也会报成功，核对注册名、`passed:N` 和实际后端。动态形状从运行时张量或 dump 核实选中的 shape。
- `LLM_MODEL_DIR` 指向已有模型可免下载，也可设 `LLM_MODEL_SOURCE=modelscope`。模型准备失败可能只跳过 LLM 阶段。Android 用 `ANDROID_NDK`、`ANDROID_EXTRA_CMAKE` 固定构建条件。
- 后端或布局改动再跑 `llm_demo`，用短输入和跨过 prefill 分支阈值的长输入。固定模型、提示字节、greedy 和后端，隔离缓存。多行默认按行提问，检查截断、答案语义，代码答案需编译验证。出现 `Init Metal Error` 或 `Can't Find type=1 backend, use 0 instead` 就没有验证到 Metal。
- 修复先看[单测提交原则](test-suite.md#bugfix-单测提交原则)。优先复用现有断言和输入，新建测试文件后重新配置 CMake。[新算子](../add-new-op/SKILL.md)要有独立参考。改阶段优先编辑 JSON，跳过项用精确名称并写入 `_documentation.skip_rationale`。删旧脚本前查外部 CI、打包和手动入口，改名同步产物前缀、配置和文档。

## iOS podspec

1. 看相对目标分支的完整改动。核对新增、删除、移动和改名的 SDK 文件在 CMake 与 `MNN.podspec` 的 `s.source_files`、ARM82 子规格、`s.requires_arc` 中是否一致。顺注册查实现、宏、头文件和系统框架。两边都漏的文件生成器查不出。排除测试和未集成的后端。
2. 在装有 Xcode 的 macOS 上从仓库根目录执行。检查也会重建 `build_podspec_gen/` 并临时改写 spec，先保护本地修改。源码调整保留版本，正式升版用目标版本。

```bash
version=$(awk -F'"' '/s[.]version[[:space:]]*=/ {print $2; exit}' MNN.podspec)
test -n "$version" && ./tools/script/generate_podspec.sh --check --version "$version"
```

3. 有差异先修目标归属或[生成器](../../cmake/generate_podspec.cmake)，再跑 `./tools/script/generate_podspec.sh --version "$version"`，审阅完整 diff、复查并一并提交。影响编译或链接时，运行 `pod lib lint MNN.podspec --allow-warnings --verbose` 或按 Pod 源文件、宏和依赖实际链接 iOS 目标。明确未验证项及原因。
