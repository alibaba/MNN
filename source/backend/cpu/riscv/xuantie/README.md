# 玄铁 TORQ-Tile · MNN RISC-V CPU

[TORQ-Tile](https://github.com/XUANTIE-RV/torq-tile) 提供面向 RISC-V CPU 的微内核。MNN 在运行时检测到 RVV 后，可将 FP32 逐元素运算、列求和与均值、部分 C4 深度卷积和矩阵乘的 B 矩阵打包交给 TORQ-Tile。具体选择取决于算子、形状和数据布局，其余情况走 MNN 原有路径。[内核适配范围](torq-tile/README.md#mnn-execution-paths)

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

`MNN_RVV_TORQ_TILE` 默认关闭。开启时 CMake 获取并校验固定版本的源码。离线构建可预先检出[对应提交](https://github.com/XUANTIE-RV/torq-tile/tree/e3fccdf5464c91ba0e2a59bc29b6b912247a81f2)，并在开启配置时传入 `-DTORQ_TILE_SRC_DIR=/绝对路径/torq-tile`。

父项目已用 `add_subdirectory` 编译同一版本时，MNN 会复用现有的 `torq_tile` 目标。父项目须启用基础 RVV 内核，并选择与目标 CPU、ABI 兼容的编译参数。将静态 TORQ 库链接进共享 MNN 时，父项目需要启用位置无关代码（PIC）。如果两者都构建为共享库，部署时还需提供父项目的 `libtorq_tile.so` 及其版本链接。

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
