# 压缩内嵌源码和只读资源

`tools/script/pack_embedded_sources.py` 将多个文件无损打包为一个压缩的 C++ 字节数组。可用于由程序在运行时解释或编译的源码（例如 shader、脚本）和只读查找表；**不用于压缩已经编译的 C++ / Objective-C 机器码**，也不会自动去掉调用方原来的明文资源。

## 构建时生成

在仓库根目录运行（只需 Python 3.6+，无第三方依赖）：

```sh
python3 tools/script/pack_embedded_sources.py \
    --header build/generated/MySources.hpp \
    --source build/generated/MySources.cpp \
    --namespace MNN::MySources --symbol gSource \
    --null-terminate \
    --entry KernelA=assets/kernel_a.metal \
    --entry KernelB=assets/kernel_b.metal
```

- `--entry NAME=FILE` 可重复，按参数顺序打包；名称必须唯一。`--null-terminate` 在每份内容结尾添加一个 NUL，并拒绝已含 NUL 的输入。二进制内容不传该参数。
- 头文件生成 `gSourceCompressed`、`gSourceCompressedSize` 和 `gSourceOriginalSize`，以及每项的 `NAMEOffset` 和 `NAMESize`。`NAMESize` 是原文件字节数，不含追加的 NUL。
- 将生成的 `.cpp` 编入目标，并加入生成头文件所在目录。用 CMake 接入时，把脚本、输入资源列入 `add_custom_command(DEPENDS ...)`，并保证使用生成头文件的目标在编译前已完成生成。开启此路径时不要再链接同一批内容的明文副本。
- 已有生成器可以在 Python 中复用 `write_cpp_blob`，直接传 `(name, bytes)`；Metal 的 `generate_compressed_shaders.py` 就是从 C++ 提取字符串后走同一个入口。

## 新增 Metal shader

在 `source/backend/metal/` 顶层的 `.mm/.cpp/.h/.hpp` 中，新内嵌 shader 用同一份声明：

```cpp
#include "MetalShaderSource.hpp"

static inline MNN_METAL_SHADER(myKernelSource, R"metal(
kernel void myKernel(uint tid [[thread_position_in_grid]]) { /* ... */ }
)metal");
```

调用处用 `myKernelSource()`。CMake 默认自动提取、压缩，目标文件不保留该明文；显式关闭压缩时，同一调用直接返回原字符串。不用登记名字或写两份条件分支。CMake 3.12+ 会发现新增文件，旧版新增文件后需重跑 CMake。普通 C++ 字符串不会自动改写调用。

FP8 专用的整段 shader 用 `MNN_METAL_FP8_SHADER` 声明，并和调用处一起放在 `#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)` 内。普通 shader 中的 FP8 片段用 `MNN_METAL_FP8_SOURCE(source, fallback)`。打包脚本按声明和片段筛选，同一文件可以包含两类 shader，无需在 CMake 登记文件名。

独立的 `shader/*.metal` 仍按原流程运行 `makeshader.py` 更新 `AllShader.*`，生成器使用同一套 `MNN_METAL_SHADER` 声明。只有启用 `MNN_SUPPORT_RENDER` 才会打包 `render/` 的 shader。源码 Pod 不执行 CMake 生成步骤，仍走明文。

## 运行时解压

用仓库内部头文件 `core/EmbeddedSourceLz4.hpp`（include 路径需包含 `source/`），在读取任意条目之前解压整个块：

```cpp
#include <vector>
#include "MySources.hpp"
#include "core/EmbeddedSourceLz4.hpp"

// 例：在已有的首次访问初始化函数中调用。若会被多线程并发访问，
// 用 std::call_once 等机制保证只解压一次。
std::vector<uint8_t> decoded(MNN::MySources::gSourceOriginalSize);
if (!MNN::EmbeddedSource::decodeLz4Block(
        MNN::MySources::gSourceCompressed, MNN::MySources::gSourceCompressedSize,
        decoded.data(), decoded.size())) {
    // 报错并退出初始化；不要发布或使用已部分写入的缓冲。
    return false;
}
// KernelA 的内容是 decoded.data() + KernelAOffset 起的 KernelASize 字节。
// 只有使用 --null-terminate 时才能直接当成 C 字符串。缓冲必须比视图活得更久。
```

默认压缩块是内部 LZ4 token 格式，不是 `.lz4` 帧，不依赖系统压缩库。iOS 的 `MNN_REDUCE_SIZE` 构建改用 zlib 打包 Metal 源码，使用系统 libz 解压；静态 framework 自带链接选项。两种格式均在生成时逐字节校验，只在首次访问时解压。

运行工具回归测试：`python3 -B tools/script/test_pack_embedded_sources.py`（需要 C++11 编译器，可通过 `CXX` 选择）。
