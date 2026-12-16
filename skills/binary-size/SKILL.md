---
name: binary-size
description: 评估 MNN 新功能的包体成本，定位 iOS LinkMap 或 Android 共享库增量，验证集成预算，按指定模型裁剪部署包。模型权重压缩另行处理。
---

# MNN 包大小

先确定交付物、基线、架构和预算。**提交前量本次改动，集成时按业务实际包验收。** 通用 SDK 保留已支持的模型和后端。只有部署范围明确时才[按模型和必要算子裁剪](references/model-pruning.md)。

## iOS 提交前怎么量

1. 用目标分支与候选的共同祖先作基线。排查累计增长时，另取上次验收的确切提交。固定 Xcode、SDK、arm64 真机 Release、功能宏、优化级别与链接参数，记录两端有意改变的选项。
2. 用同一份宿主目标文件分别链接两个静态 framework。让宿主实际引用业务入口，例如 LLM 的加载和生成、CV 的颜色转换。空 `main` 容易把目标代码全部裁掉。对齐 `-dead_strip`、`-ObjC` 或 `-all_load` 及 strip 方式，链接时用 `-Wl,-map,app.map` 各留一份 LinkMap。
3. 分开报宿主 Mach-O 文件字节和 MNN 链入的符号字节。用 [compare_linkmap.py](scripts/compare_linkmap.py) 逐层查库、对象和符号。LTO 把多数实现合成 `MNN.lto.o` 时，直接看符号。

已有两份宿主 LinkMap 时直接运行最后三条，按需展开。缺少宿主构建时，可用以下最小链接实验。假设 `build/probe.o` 引用了实际入口，两份静态 framework 分别在 `build/base` 和 `build/candidate`。部署版本、依赖和链接参数以目标应用为准。

```bash
for dir in build/base build/candidate; do
    xcrun --sdk iphoneos clang++ -target arm64-apple-ios12.0 -Oz -ObjC -Wl,-dead_strip \
        -Wl,-map,"$dir/app.map" build/probe.o "$dir/MNN.framework/MNN" \
        -framework UIKit -framework Foundation -framework Metal -framework CoreGraphics -lz -o "$dir/app" || exit 1
    xcrun strip -x "$dir/app" || exit 1
done
wc -c build/base/app build/candidate/app
xcrun size -m build/base/app build/candidate/app
python3 skills/binary-size/scripts/compare_linkmap.py build/base/app.map build/candidate/app.map
python3 skills/binary-size/scripts/compare_linkmap.py build/base/app.map build/candidate/app.map --library MNN
python3 skills/binary-size/scripts/compare_linkmap.py build/base/app.map build/candidate/app.map --library MNN --symbols
```

脚本只计 `# Symbols:` 的存活项，按名称合计并显示变化绝对值最大的十项。核对正增长和抵消项，警惕编译器生成的符号重新编号。一次实测把 5,600 B 的 Metal 明文并入压缩块，MNN 符号少了 4,504 B，宿主 `__TEXT` 段对齐后文件大小未变。静态归档、分发 zip、IPA 下载量和业务模块卡口各有口径，分别记录。

## 增量落在哪里

| 线索 | 先做的改动与验证 |
|---|---|
| 模板、汇编核、注册 | 查精度、tile、架构的重复实例。共用准备和尾部处理，让可选实现、注册与数据受同一能力开关控制。对照通用路径与快路径的体积和延迟。 |
| Metal 字符串或压缩数组 | 统一用 [MNN_METAL_SHADER](../../docs/compile/embedded_sources.md#新增-metal-shader)，检查生成表里的偏移和 LinkMap 残留明文。`MNN_METAL_COMPRESS_SHADER_SOURCE` 开启时，iOS 减包配置用系统 zlib，其余压缩配置用 LZ4。逐项比对解压结果与末尾 NUL，实测首次访问和常驻内存。 |
| 大表和依赖 | 避免在头文件重复实例化或引入全局动态初始化。Unicode 区间可合并，旧 BPE 改扫描逻辑要用同一输入比较 token ID，兼顾 `tokenizer.txt`、`.mtok`、非 ASCII 和特殊 token。 |
| 大量小函数 | 先查 [CMake](../../docs/compile/cmake.md) 实际选项和死代码消除。`MNN_IOS_FRAMEWORK_LTO` 用[原生预链接](../../package_scripts/ios/finalize_lto.py)保留汇编和外部符号，宿主可照常链接。只传 `-flto` 会把 bitcode 留给宿主。 |
| 模型专用能力 | 文本包仍可能依赖 OpenCV。分开核对 `MNN_BUILD_LLM_OMNI`、`MNN_LLM_SUPPORT_SPECULATIVE_DECODING` 和 `MNN_SUPPORT_SUB4BIT_WEIGHT`（2/3-bit 专用核），保留所需 ARM82、Metal、4/8-bit 与低比特回退。改变功能或默认值前先说明代价并取得同意。 |

Android 固定 ABI、构建选项和 strip 状态比较 `.so`，用 `llvm-size -A` 看段，用 `llvm-nm -S --size-sort` 在保留符号的副本上定位。安装包还需单列资源和压缩变化。

## 集成验收

固定实际构建实例、源码提交、客户端和依赖版本。按同一次 Release 记录各模块的基线、候选、差值和合计，缺项标为未核实。按本次业务预算判断，单次 CR 无需套用历史零增长目标。一次只改一个因素，报告功能范围、体积收益和启动、内存、推理的实测代价，分清本地链接、真机运行和正式卡口。
