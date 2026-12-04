# XuanTie TORQ-Tile for MNN

MNN embeds the [TORQ-Tile](https://github.com/XUANTIE-RV/torq-tile) library as an optional RISC-V CPU dependency. Enable both `MNN_USE_RVV` and `MNN_RVV_TORQ_TILE` in a riscv64 build. This requires CMake 3.16 or newer and a C++17 RISC-V toolchain for the dependency. The default build does not download it.

CMake fetches a verified archive of [the pinned revision](https://github.com/XUANTIE-RV/torq-tile/tree/e3fccdf5464c91ba0e2a59bc29b6b912247a81f2). To build offline, set `-DTORQ_TILE_SRC_DIR=/absolute/path/to/torq-tile` to a checkout of that revision. Upstream CMake selects its kernel groups for the build ISA (`MNN_RVV_MARCH`); its tests and benchmarks are not needed. Use the default `rv64gcv` for standard RVV 1.0 targets. If you choose additional ISA extensions, deploy that build only to CPUs that support them.

For a complete build, a MobileNetV2 example and instructions for tracing kernel execution, see the [XuanTie CPU guide](../README.md).

## MNN execution paths

| MNN operation | When the CPU backend calls TORQ-Tile |
| --- | --- |
| FP32 elementwise add, subtract, multiply and divide | Contiguous spans. Scalar broadcasts use upstream vector-scalar kernels where operand order and division rounding match MNN. |
| FP32 depthwise convolution | A C4 plane with compatible strides, filter geometry and clamp bounds. |
| FP32 MatMul weight packing | Complete groups of four output channels, with either weight orientation. The matrix product still uses MNN's kernel. |
| FP32 sum and mean | Column reductions with contiguous inner spans. The adapter preserves the order of the original MNN sum; it uses the dedicated column kernels only for compatible two-row reductions. |

All of these paths require MNN's runtime RVV check. Other shapes use the existing kernels. The [upstream catalog](https://github.com/XUANTIE-RV/torq-tile/tree/e3fccdf5464c91ba0e2a59bc29b6b912247a81f2/src) also includes dense and quantized GEMM, regular convolution, activations, low-precision and Ztt kernels. Building these source groups does not register them as MNN graph operators. They require matching tensor layouts, packing, floating-point behavior and runtime ISA detection before dispatch.

## Regression tests

On an RVV 1.0 Linux target, run the existing reduction and depthwise suites with the fast-math build. The FP32 mean case checks both C4 and non-C4 column counts. The depthwise case uses finite and infinite clamp bounds with a NaN input.

```sh
cmake -S . -B build-torq-tests -DMNN_BUILD_TEST=ON -DMNN_USE_RVV=ON \
  -DMNN_RVV_TORQ_TILE=ON -DMNN_RVV_FAST_MATH=ON -DMNN_BUILD_SHARED_LIBS=OFF -DMNN_SEP_BUILD=OFF
cmake --build build-torq-tests --target run_test.out -j2
(cd build-torq-tests && ./run_test.out op/reduction 0 1 1 && ./run_test.out op/convolution/depthwise_conv 0 1 1)
```

To check embedding, configure the [parent project fixture](../../../../../../test/backend/riscv/torq_parent/CMakeLists.txt) from the MNN repository root. It creates the upstream target before adding MNN, then checks that the adapters are enabled and the parent target retains its compilation options.

```sh
cmake -S test/backend/riscv/torq_parent -B build-torq-parent \
  -DPARENT_TORQ_SOURCE=/absolute/path/to/pinned/torq-tile
cmake --build build-torq-parent --target check_torq_parent -j2
```
