# 编译宏介绍
MNN使用CMake构建项目，CMake中的宏定义列表如下：

|          宏名         |         宏说明         |
| -------------------- | ---------------------- |
| MNN_USE_SYSTEM_LIB   | 在使用`opencl`和`vulkan`时，使用系统库（`ON`）还是通过`dlopen`引入动态库（`OFF`），默认为`OFF` |
| MNN_BUILD_HARD       | 是否使用`-mfloat-abi=hard`，默认为`OFF` |
| MNN_BUILD_SHARED_LIBS   | 是否构建为动态库，默认为`ON` |
| MNN_WIN_RUNTIME_MT      | 在Windows上构建`dll`时是否使用`/MT`，默认为`OFF` |
| MNN_FORBID_MULTI_THREAD | 是否禁止多线程，默认为`OFF` |
| MNN_OPENMP           | 是否使用`OpenMP`的线程池，该选项在`Mac/iOS`平台无效，默认为`OFF` |
| MNN_USE_THREAD_POOL  | 是否使用MNN内部线程池，默认为`ON` |
| MNN_BUILD_TRAIN      | 是否构建MNN的训练框架，默认为`OFF` |
| MNN_BUILD_DEMO       | 是否构建MNN的demo，默认为`OFF` |
| MNN_BUILD_TOOLS      | 是否构建MNN的测试工具，默认为`ON` |
| MNN_BUILD_QUANTOOLS  | 是否构建MNN的量化工具，默认为`OFF` |
| MNN_EVALUATION       | 是否构建MNN的评估工具，默认为`OFF` |
| MNN_BUILD_CONVERTER  | 是否构建MNN的转换工具，默认为`OFF` |
| MNN_SUPPORT_QUANT_EXTEND    | 是否编译非核心算子（Binary/Unary/LayerNorm等）的量化版本，默认为`ON` |
| MNN_SUPPORT_DEPRECATED_OP   | 是否支持Tflite的量化算子等已经废弃的算子，用于兼容历史模型(1.1.0版本之前)，默认为`OFF` |
| MNN_SUPPORT_DEPRECATED_OPV2 | 是否编译MNN更新到3.0之后已经废弃的算子，用于兼容历史模型(3.0.0版本之前)，比如 `Convolution3D` / `ConvTranspose3D`，在3.0.0 版本之后改由模型转换器转化为对应2D算子，不再需要运行时支持，默认为`ON` |
| MNN_REDUCE_SIZE      | 是否裁剪MNN库大小，去除求导相关算子，减少优化策略，默认为`OFF` ，开启时，`MNN_SUPPORT_QUANT_EXTEND` / `MNN_SUPPORT_DEPRECATED_OP` / `MNN_SUPPORT_DEPRECATED_OPV2` / `MNN_USE_SPARSE_COMPUTE` 都会设成 `OFF` |
| MNN_DEBUG_MEMORY     | 是否开启MNN内存调试，默认为`OFF` |
| MNN_DEBUG_TENSOR_SIZE | 是否开启MNN tensor size调试，默认为`OFF` |
| MNN_GPU_TRACE        | 是否开启MNN GPU调试，默认为`OFF` |
| MNN_SEP_BUILD        | 是否构建MNN的后端和表达式分离版本，只在`MNN_BUILD_SHARED_LIBS=ON`时生效，默认为`ON` |
| NATIVE_LIBRARY_OUTPUT | 如果构建为动态库，则指定动态库的输出路径，默认为`OFF` |
| NATIVE_INCLUDE_OUTPUT | 如果构建为动态库，则指定动态库的头文件路径，默认为`OFF` |
| MNN_AAPL_FMWK        | 是否构建`MNN.framework`替代`*.dylib`，默认为`OFF` |
| MNN_IOS_FRAMEWORK_LTO | 用 AppleClang 编译 arm64 真机 Release 静态 framework 且开启 `MNN_REDUCE_SIZE` 时默认 `ON`，其他配置默认 `OFF`。打包机完成 LTO 并验证可链接符号，输出原生机器码，宿主无需开启 LTO。需要 Python 3.6+；可显式设为 `OFF`。 |
| MNN_GENERATE_PODSPEC  | 是否构建`MNN.podspec`以支持CocoaPods发布，默认为`OFF` |
| MNN_WITH_PLUGIN      | 是否支持`Plugin算子`，默认为`OFF` |
| MNN_SKIPBUILD_GEOMETRY   | 是否跳过MNN的几何计算编译，若是，MNN引擎仅支持在模型转换工具时加上 --saveStaticModel 转换出来的固定输入形状的模型，默认为`OFF` |
| MNN_BUILD_MINI       | 是否构建MNN的最小化版本，若是，开启 `MNN_SKIPBUILD_GEOMETRY` 和 `MNN_REDUCE_SIZE`，默认为`OFF` |
| MNN_USE_SSE          | 在x86上是否使用SSE指令集，默认为`OFF` |
| MNN_BUILD_CODEGEN    | 是否构建MNN的代码生成部分，该功能提供了算子融合与代码生成能力，为实验性功能，默认为`OFF` |
| MNN_ENABLE_COVERAGE  | 是否开启MNN的代码覆盖率，默认为`OFF` |
| MNN_BUILD_PROTOBUFFER | 是否使用MNN中的`protobuffer`，默认为`ON` |
| MNN_BUILD_OPENCV     | 是否构建MNN的OpenCV功能，默认为`OFF` |
| MNN_BUILD_AUDIO      | 是否构建MNN的Audio功能，默认为`OFF` |
| MNN_INTERNAL         | 是否构建MNN的一些内部功能，如：日志；默认为`OFF` |
| MNN_JNI              | 是否构建MNN的JNI支持，默认为`OFF` |
| MNN_METAL            | 是否构建`Metal`后端，默认为`OFF` |
| MNN_METAL_TENSOR     | 是否启用`Metal Tensor`接口，该宏仅在`MNN_METAL=ON`时生效，默认为`ON` |
| MNN_METAL_FP8 | 默认 `ON`，仅在 Apple 平台启用 Metal 时生效。Metal 原生 FP8 计算和 E4M3 KV 缓存还需开启 `MNN_METAL_TENSOR`。设置 `-DMNN_METAL_FP8=OFF` 可同时移除 E4M3 权重解码，保留普通 Tensor 和 INT4/INT8 路径。直接配置 Xcode 预处理宏时，关闭此功能需移除该宏，定义为 `0` 仍会被视为开启。 |
| MNN_METAL_OP_PROFILE | 是否启用`Metal`后端的逐算子GPU耗时profiling，该宏仅在`MNN_METAL=ON`时生效，默认为`OFF` |
| MNN_METAL_COMPRESS_SHADER_SOURCE | Metal 的 CMake 构建默认 `ON`：构建时压缩内嵌 shader，首次使用时解压。只在启用 Metal 压缩时需要 Python 3.6+；可显式设为 `OFF` 保留明文。[新增 shader 的写法](embedded_sources.md#新增-metal-shader) |
| MNN_OPENCL           | 是否构建`OpenCL`后端，默认为`OFF` |
| MNN_OPENGL           | 是否构建`OpenGL`后端，默认为`OFF` |
| MNN_VULKAN           | 是否构建`Vulkan`后端，默认为`OFF` |
| MNN_ARM82            | 编译ARM架构时，是否构建`Armv8.2`后端，以支持FP16计算，默认为`ON` |
| MNN_SME2             | 编译ARM架构时，是否构建`ArmSme2`后端，以支持使用sme2指令集计算，默认为`ON` |
| MNN_SUPPORT_FP16_ARMV7            | 编译armeabi-v7a架构时，是否构建`Armv8.2`后端，以支持FP16计算，默认为`OFF` |
| MNN_ONEDNN           | 是否使用`oneDNN`，默认为`OFF` |
| MNN_AVX2             | 在`MNN_USE_SSE`开启的基础上，是否增加AVX2指令的支持，默认为`ON` |
| MNN_AVX512           | 在`MNN_USE_SSE`和`MNN_AVX2`开启的基础上，是否增加`avx512`指令集的支持，默认为`OFF` |
| MNN_CUDA             | 是否构建`Cuda`后端，默认为`OFF` |
| MNN_CUDA_PROFILE     | 是否打开CUDA profile工具，默认为`OFF` |
| MNN_CUDA_QUANT       | 是否打开CUDA 量化文件编译，默认为`OFF` |
| MNN_CUDA_BF16        | 是否打开CUDA Bf16文件编译，默认为`OFF` |
| MNN_CUDA_TUNE_PARAM  | 是否打开CUDA TUNE相关文件编译，目前仅支持安培及以上架构，默认为`OFF` |
| MNN_CUDA_NATIVE_ARCH | 是否仅编译本机检测到的CUDA架构(单显卡环境下加快构建)，默认为`OFF` |
| MNN_TENSORRT         | 是否构建`TensorRT`后端，默认为`OFF` |
| MNN_COREML           | 是否构建`CoreML`后端，默认为`OFF` |
| MNN_NNAPI            | 是否构建`NNAPI`后端，默认为`OFF`  |
| MNN_QNN              | 是否构建`QNN`后端，默认为`OFF` |
| MNN_QNN_ONLINE_FINALIZE | 在`MNN_QNN`开启的基础上,是否构建在线编译模式的QNN后端，默认为`ON` |
| MNN_QNN_CONVERT_MODE | 在`MNN_QNN`开启的基础上,是否构建Convert模式的QNN后端，默认为`OFF` |
| MNN_QNN_OFFLINE_CONTEXT | 是否构建按 Session 显式启用的 QNN Context 离线模型兼容能力，默认为`OFF` |
| MNN_NPU_BACKENDS_SHARED | 是否将已启用的 QNN、Hexagon、NeuroPilot、HiAI、CANN 后端构建为各自独立的显式加载插件，默认为`OFF` |
| MNN_RKNN             | 是否构建`RKNN`运行时与模型转换支持，依赖`MNN_WITH_PLUGIN=ON`和`RKNN_API_INCLUDE_DIR`，默认为`OFF` |
| MNN_HEXAGON          | 是否构建高通`Hexagon DSP`后端，默认为`OFF` ，使用说明见 `source/backend/hexagon/README.md` |
| MNN_HEXAGON_ASAN     | 是否开启Hexagon后端内部内存一致性检查，该宏仅在`MNN_HEXAGON=ON`时生效，默认为`OFF` |
| MNN_HEXAGON_APP_POWER_HOLD | 是否在命令flush之间保持DSP电源投票并在空闲后释放（面向App进程），该宏仅在`MNN_HEXAGON=ON`时生效，默认为`OFF` |
| MNN_CANN             | 是否构建华为麒麟`CANN / AscendC` NPU后端，默认为`OFF`，使用说明见 `source/backend/cann/README.md` |
| MNN_CANN_EMBED_OMC   | 是否将预编译的AscendC VM `.omc`字节码内嵌进`MNN_CANN`库中（关闭时由运行时外部按需加载`.omc`），默认为`ON` |
| MNN_NEUROPILOT            | 是否构建MLA的`NPU`离线转换后端或执行插件，默认为`OFF`  |
| MNN_NPU            | 是否构建HIAI的`NPU`后端，默认为`OFF`  |
| MNN_USE_SPARSE_COMPUTE | 是否使用稀疏计算，默认为`ON` |
| MNN_BUILD_BENCHMARK  | 是否构建MNN的性能测试，默认为`OFF` |
| MNN_BUILD_TEST       | 是否构建MNN的单元测试，默认为`OFF` |
| MNN_BUILD_FOR_ANDROID_COMMAND | 是否使用命令行构建`Android`，默认为`OFF` |
| MNN_STRIP_ANDROID_SHARED | 使用命令行构建`Android`（`MNN_BUILD_FOR_ANDROID_COMMAND=ON`）时是否在链接阶段移除动态库符号，默认为`ON` |
| MNN_USE_LOGCAT       | 是否使用`logcat`代替`printf`输出日志，默认为`ON` |
| MNN_USE_CPP11        | 是否使用`C++11`编译MNN，默认为`ON` |
| MNN_SUPPORT_BF16     | 是否支持`BF16`，默认为`OFF` |
| MNN_SSE_USE_FP16_INSTEAD | 在X86平台是否使用`FP16`替代`BF16`，默认为`OFF` |
| MNN_AVX512_VNNI      | 是否使用`avx512_vnni`指令，该宏仅在`MNN_AVX512=ON`时生效，默认为`OFF` |
| MNN_OPENCL_SIZE_CUT  | 是否为了降低OpenCL大小而关闭OpenCL Buffer实现，该宏仅在`MNN_OPENCL=ON`时生效，默认为`OFF` |
| MNN_GPU_TIME_PROFILE | 是否打开OpenCL后端及Vulkan后端的Kernel性能Profile，该宏仅在`MNN_OPENCL=ON`或`MNN_VULKAN=ON`时生效，默认为`OFF` |
| MNN_GPU_PROFILE_SILENT | 在GPU性能Profile开启时，仅累计总耗时而不打印每个Kernel的详细信息，可通过`Executor::getLastGpuTimeMs()`获取最近一次推理的GPU总耗时（毫秒），该宏仅在`MNN_GPU_TIME_PROFILE=ON`时生效，默认为`OFF` |
| MNN_OPENGL_REGEN     | 是否重新生成OpenGL Kenel，该宏仅在`MNN_OPENGL=ON`时生效，默认为`OFF` |
| MNN_TRT_DYNAMIC      | 是否通过dlopen的方式引入TRT的动态库，该宏仅在`MNN_TENSORRT=ON`时生效，默认为`OFF` |
| MNN_BUILD_TORCH      | 构建的`MNNConvert`是否支持`TorchScript`，该宏仅在`MNN_BUILD_CONVERTER=ON`时生效，默认为`OFF` |
| MNN_TRAIN_DEBUG      | 构建的训练模块是否支持调试，该宏仅在`MNN_BUILD_TRAIN=ON`时生效，默认为`OFF` |
| MNN_USE_OPENCV       | 构建的训练Demo是否使用`OpenCV`依赖，该宏仅在`MNN_BUILD_TRAIN=ON`时生效，默认为`OFF` |
| MNN_IMGPROC_COLOR    | 构建MNN的OpenCV功能是否开启`颜色空间转换`，默认为`ON` |
| MNN_IMGPROC_GEOMETRIC | 构建MNN的OpenCV功能是否开启`形变`，默认为`ON` |
| MNN_IMGPROC_DRAW     | 构建MNN的OpenCV功能是否开启`画图`，默认为`ON` |
| MNN_IMGPROC_FILTER   | 构建MNN的OpenCV功能是否开启`滤波`，默认为`ON` |
| MNN_IMGPROC_MISCELLANEOUS | 构建MNN的OpenCV功能是否开启`混合`，默认为`ON` |
| MNN_IMGPROC_STRUCTRAL | 构建MNN的OpenCV功能是否开启`结构`，默认为`ON` |
| MNN_IMGPROC_HISTOGRAMS | 构建MNN的OpenCV功能是否开启`直方图`，默认为`ON` |
| MNN_CALIB3D          | 构建MNN的OpenCV功能是否开启`3d`，默认为`ON` |
| MNN_IMGCODECS        | 构建MNN的OpenCV功能是否开启`图像编解码`，默认为`OFF` |
| MNN_CVCORE           | 构建MNN的OpenCV功能是否开启`core`功能，默认为`ON` |
| MNN_OPENCV_TEST      | 构建MNN的OpenCV功能是否开启单元测试，默认为`OFF` |
| MNN_OPENCV_BENCH     | 构建MNN的OpenCV功能是否开启性能benchmark，默认为`OFF` |
| MNN_AUDIO_TEST       | 构建MNN的Audio功能是否开启单元测试，默认为`OFF` |
| MNN_VULKAN_IMAGE     | 构建MNN的Vulkan后端时采用Image内存模式，以便支持FP16和部分移动端上GPU的加速，默认为`ON` |
| MNN_LOW_MEMORY       | 是否支持低内存模式，支持低内存模式使用权值量化模型并设置`low_memory`则会使用计算时反量化，默认为`OFF` |
| MNN_SUPPORT_SUB4BIT_WEIGHT | 是否构建低内存模式下针对 2/3-bit 权值优化的 CPU、Metal、OpenCL、Vulkan 路径，默认为`OFF`；关闭后 2/3-bit 模型使用通用 8-bit 权值路径，仍保留 4-bit 优化 |
| MNN_SUPPORT_RENDER   | 是否支持图形渲染相关算子实现，默认为 `OFF` |
| MNN_SUPPORT_TRANSFORMER_FUSE | 是否支持Fuse Transformer相关OP实现，默认为 `OFF` |
| MNN_EXPERT_STREAMING | 是否编译 MoE 专家权重卸载支持，默认为 `OFF`。开启时自动启用 `MNN_SUPPORT_TRANSFORMER_FUSE`，依赖 POSIX 文件 I/O，不支持 Windows。支持 Metal 和 OpenCL Buffer（`MNN_OPENCL_SIZE_CUT=OFF`）。运行时还需设置 `"expert_offload": true`，详见 [MoE 专家卸载](../transformers/llm.md#moe-专家卸载)。 |
| MNN_GATED_RMS_NORM   | 是否启用 GatedRMSNorm 的 Metal 原生融合 kernel，默认为 `ON` 。仅在 MNN_SUPPORT_TRANSFORMER_FUSE 打开时生效；关闭时仅去掉原生 kernel，shape 推导与 geometry 兜底分解（LayerNorm+SILU+MUL）仍然可用，含该算子的模型可正常运行 |
| MNN_BUILD_LLM        | 是否构建基于MNN的llm库和demo，默认为`OFF` ，打开时 MNN_LOW_MEMORY , MNN_SUPPORT_TRANSFORMER_FUSE 对应开启|
| MNN_BUILD_LLM_OMNI | 编译 LLM 多模态推理（图像、音频），默认 `OFF`。开启时一并启用 OpenCV、IMGCODECS 和 AUDIO；关闭时仍可单独使用 OpenCV 或 AUDIO。 |
| MNN_LLM_SUPPORT_SPECULATIVE_DECODING | 是否编译 dflash / eagle / lookahead / mtp 投机解码。默认 `ON`，iOS 的 `MNN_REDUCE_SIZE` 构建默认 `OFF`，关闭后使用常规自回归。 |
| MNN_LLM_TOKEN_COMPRESS | 是否启用LLM分词后的Token压缩，默认为`OFF`，仅在`MNN_BUILD_LLM=ON`时生效。运行时需在模型`config.json`中设置正整数`token_compress`，作为触发阈值和压缩后完整输入的Token上限；缺省或`0`关闭。用法和限制见[Token压缩](../transformers/llm.md#token压缩) |
| MNN_BUILD_DIFFUSION  | 是否构建基于MNN的diffusion demo，默认为`OFF` . 打开时MNN_BUILD_OPENCV , MNN_IMGCODECS, MNN_LOW_MEMORY, MNN_SUPPORT_TRANSFORMER_FUSE 同步开启|
| MNN_KLEIDIAI         | 是否集成ARM的klediAI加速库，默认为`OFF` |
| MNN_KLEIDIAI_DEFAULT_ON | 是否默认使用KLEIDIAI的Kernel, 默认为`OFF` |
| MNN_USE_RVV          | 是否启用RISC-V向量扩展支持，默认为`OFF` |
| MNN_RVV_FAST_MATH    | 是否为RISC-V RVV优化Kernel启用`-ffast-math`，默认为`OFF` |
| MNN_RVV_SPACEMIT_IME2 | 是否构建独立的SpacemiT K3 IME2专用目标；vendor宏和ISA不会传播到`MNNCPU`或标准`MNNRVV`，默认为`OFF` |
| MNN_MUSA_QUANT       | 是否开启 MUSA 量化相关代码编译，默认为`OFF` |
| MNN_MUSA_BF16        | 是否开启 MUSA BFloat16 代码编译，默认为`OFF` |
| MNN_MUSA_COMPAT_STUB | MUSA 兼容存根模式，仅编译不依赖真实 GPU，默认为`ON` |
| MNN_MUSA_COMPAT_CUDA | 将 MUSA API 映射到 CUDA 进行编译测试，默认为`OFF` |
| MNN_MUSA_NATIVE      | 使用原生 MUSA SDK 编译，默认为`OFF` |
