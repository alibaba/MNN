# 玄铁 TORQ-Tile · MNN RISC-V CPU

[玄铁 TORQ-Tile](https://github.com/XUANTIE-RV/torq-tile) 提供面向 RISC-V CPU 的微内核。MNN 在运行时检测到 RVV 后，按算子、形状和内存布局选择以下 FP32 路径。

## 适配范围

| MNN 运算 | TORQ-Tile 的调用条件 |
| --- | --- |
| 逐元素加、减、乘、除 | 输入、输出为连续片段。标量广播仅在操作数顺序和除法舍入与 MNN 一致时使用向量与标量内核。 |
| 深度卷积 | 单个 C4 平面的步长、卷积核形状和裁剪边界满足内核要求。裁剪范围为 `[-Inf, +Inf]` 时使用原有 RVV 内核，以保留 NaN 的处理方式。 |
| 矩阵乘的 B 矩阵打包 | 输出通道数为 4 的倍数时，两种权重排列均可打包。矩阵乘本身由 MNN 内核执行。 |
| 列求和与均值 | 内侧维度连续，按 MNN 原有顺序累加。满足舍入要求的两行归约可直接使用上游列归约内核。 |

其他形状走 MNN 原有路径。[固定版本的上游内核目录](https://github.com/XUANTIE-RV/torq-tile/tree/e3fccdf5464c91ba0e2a59bc29b6b912247a81f2/src) 还包含稠密和量化 GEMM、普通卷积、激活、低精度与 Ztt 内核。MNN 要调用这些内核，还需适配相应的数据布局、打包格式、浮点语义和运行时指令集检测。

下面用同一个 MobileNetV2 模型和同一张图片对照两个 CPU 构建。示例使用标准 RVV 1.0。A210 上使用 NPU 执行预编译大模型的入口另见 [A210 TORQ delegate](../../../../../transformers/llm/engine/delegates/torq/README.md)。

## 准备模型

从 MNN 仓库根目录运行。使用训练好的 MobileNetV2 FP32 分类模型和仓库自带的 `resource/images/cat.jpg`。[模型发布页](https://github.com/wangzhaode/mnn-mobilenet/releases/tag/v1.0)

```sh
curl -fL -o mobilenet_v2.mnn \
  https://github.com/wangzhaode/mnn-mobilenet/releases/download/v1.0/mobilenet_v2.mnn
echo 'eec5c31faa3a88ffdb38203d29aaf4691752e150bee1226bc873d29a19788f4e  mobilenet_v2.mnn' | sha256sum -c -
```

## 构建

在支持 RVV 1.0 的 riscv64 Linux 上使用 CMake 3.16 或更新版本，以及支持 C++17 和 RVV 1.0 intrinsics 的编译器。下列命令生成两个静态链接 MNN 的分类程序。交叉编译时，在两次配置命令中都加上同一个 `-DCMAKE_TOOLCHAIN_FILE=/绝对路径/riscv64-linux.cmake`，并在兼容该工具链运行库的目标系统上运行。

```sh
set -e
for mode in OFF ON; do
  cmake -S . -B "build-torq-$mode" -DCMAKE_BUILD_TYPE=Release \
    -DMNN_USE_RVV=ON -DMNN_RVV_MARCH=rv64gcv -DMNN_RVV_TORQ_TILE="$mode" \
    -DMNN_BUILD_DEMO=ON -DMNN_BUILD_SHARED_LIBS=OFF -DMNN_SEP_BUILD=OFF
  cmake --build "build-torq-$mode" --target pictureRecognition.out -j2
done
```

TORQ-Tile 的测试和基准程序无需参与 MNN 构建。上游 CMake 根据 `MNN_RVV_MARCH` 选择内核组。默认的 `rv64gcv` 适用于标准 RVV 1.0 目标，选择额外扩展时，部署设备也须支持这些扩展。

`MNN_RVV_TORQ_TILE` 默认关闭。开启时 CMake 获取并校验固定版本的源码。离线构建可预先检出[对应提交](https://github.com/XUANTIE-RV/torq-tile/tree/e3fccdf5464c91ba0e2a59bc29b6b912247a81f2)，并在开启配置时传入 `-DTORQ_TILE_SRC_DIR=/绝对路径/torq-tile`。

父项目已用 `add_subdirectory` 编译同一版本时，MNN 会复用现有的 `torq_tile` 目标。父项目须启用基础 RVV 内核，并选择与目标 CPU、ABI 兼容的编译参数。将静态 TORQ 库链接进共享 MNN 时，父项目需要启用位置无关代码（PIC）。父项目提供共享 TORQ 库时，MNN 通过 CMake 链接该库。即使 MNN 构建为静态库，部署时也需提供 `libtorq_tile.so` 及其版本链接。

## 运行模型

将两个构建目录中的程序、模型和图片按下列相对路径放到目标机。分别在各自构建目录中运行，使两个程序各用自己的模型缓存。

```sh
set -e
for mode in OFF ON; do
  (cd "build-torq-$mode" && \
    ./pictureRecognition.out ../mobilenet_v2.mnn ../resource/images/cat.jpg > classification.log)
  grep 'backendType is 0' "build-torq-$mode/classification.log"
  grep -E '^[0-9]+, ' "build-torq-$mode/classification.log" > "build-torq-$mode/top10.txt"
  test "$(wc -l < "build-torq-$mode/top10.txt")" -eq 10 || exit 1
done
diff -u build-torq-OFF/top10.txt build-torq-ON/top10.txt
```

`backendType is 0` 表示 MNN 使用 CPU。程序打印前十个类别编号和分数。上述对照检查它们的顺序和显示精度。在 QEMU 的 VLEN 128 和 512 下，这张图的两份结果均以 `285, 0.195493` 开头，前十行完全一致。开启 `MNN_RVV_FAST_MATH` 会改变部分末位数字，做对照时两边应使用相同的设置和向量长度。要确认该模型实际调用了 TORQ-Tile，还需要检查内核执行。

本示例需要启用 V 的 CPU。关闭 V 时，示例的 RGBA → BGR 预处理在两个构建中均触发非法指令。绕过这一步、直接输入预处理后的张量时，两个构建都能完成推理，在无 V 的 QEMU 中 1,000 个 FP32 输出逐位一致。

## 验证内核命中

在目标机上使用 GDB 和保留符号的启用版程序。从仓库根目录运行以下命令。一次性断点会在 MobileNetV2 第一次执行 TORQ-Tile 深度卷积时停下，打印调用栈，然后继续完成分类。

```sh
cd build-torq-ON
gdb -q -batch \
  -ex 'tbreak tqt_run_dwconv_dwconvcl_1xnbias_clamp_f32_f32_f32t_1x1vl_rvv' \
  -ex run -ex 'bt 5' -ex continue \
  --args ./pictureRecognition.out ../mobilenet_v2.mnn ../resource/images/cat.jpg
```

以运行后出现的 `Temporary breakpoint 1,` 和栈顶的 `tqt_run_dwconv_…` 为命中证据。也可将断点改成 `tqt_run_addvv_f32_f32_f32_8vl_rvv` 检查逐元素加法。只看到设置断点的地址或程序直接退出时，尚未证明内核执行。可检查 CPU 的 RVV 能力、构建开关和模型是否包含适配的形状。

在上述两种 QEMU 配置下，执行轨迹均命中了深度卷积、逐元素加法、标量乘法和矩阵 B 打包。这些结果验证了模型输出和内核选择。板端耗时需要在目标设备上测量。

## 回归验证

在 RVV 1.0 Linux 目标机上运行 MNN 的归约和深度卷积测试。以下静态构建启用了 fast-math。列均值用例只在启用 TORQ-Tile 且运行时支持 RVV 时检查注册内核在 32 列与 33 列上的 FP32 舍入。深度卷积用例通过函数表验证含 NaN 的输入在有限、无限两种裁剪范围下的结果。

```sh
cmake -S . -B build-torq-tests -DMNN_BUILD_TEST=ON -DMNN_USE_RVV=ON \
  -DMNN_RVV_TORQ_TILE=ON -DMNN_RVV_FAST_MATH=ON -DMNN_BUILD_SHARED_LIBS=OFF -DMNN_SEP_BUILD=OFF
cmake --build build-torq-tests --target run_test.out -j2
(cd build-torq-tests && ./run_test.out op/reduction 0 1 1 && ./run_test.out op/convolution/depthwise_conv 0 1 1)
```

以下 CMake 回归均从仓库根目录运行，使用固定版本的 TORQ-Tile 源码。交叉编译时给配置命令加上 `-DCMAKE_TOOLCHAIN_FILE`。

[Release 指令集回归](../../../../../test/backend/riscv/torq_release/CMakeLists.txt) 为普通 C++ 代码设置 `-march=rv64gc`，并构建指定使用 `rv64gcv` 的 TORQ 目标。

```sh
cmake -S test/backend/riscv/torq_release -B build-torq-release -DCMAKE_BUILD_TYPE=Release \
  -DTORQ_TILE_SRC_DIR=/absolute/path/to/pinned/torq-tile
cmake --build build-torq-release --config Release --target torq_tile -j2
```

[父工程集成回归](../../../../../test/backend/riscv/torq_parent/CMakeLists.txt) 先创建上游目标，再引入 MNN，检查内核适配是否启用以及父目标的编译选项是否保留。在 ELF 共享库构建中，父工程使用自己的 version script 给 MNN 的公开接口加上版本标记。测试检查该标记，并确认动态符号表中没有导出 `tqt_*`。将下方选项改为 `-DMNN_BUILD_SHARED_LIBS=OFF -DTORQ_TILE_BUILD_SHARED=ON` 可检查静态 MNN 仅链接父工程的共享 TORQ 库，不重复打包内核对象。

```sh
cmake -S test/backend/riscv/torq_parent -B build-torq-parent -DMNN_BUILD_SHARED_LIBS=ON \
  -DPARENT_TORQ_SOURCE=/absolute/path/to/pinned/torq-tile
cmake --build build-torq-parent --target check_torq_parent -j2
```
