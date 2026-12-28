---
name: qnn-debug
description: 定位 MNN QNN/HTP 在线建图、离线转换、运行错误、精度和性能问题，借助中间张量对照和 SDK 约束适配算子。
---

# QNN 定位与适配

先确认模型走在线 `graphFinalize` 还是离线 Plugin 图，核实设备实际使用的后端。[运行机制和案例](reference.md)列出了输入拷贝、布局与错误模式的区别。

| 现象 | 第一项检查 |
|---|---|
| 在线 1002、`could not create op` | 在 `source/backend/qnn/backend/QNNBackend.cpp` 采集 QNN 错误日志，按报错节点核对输入数、顺序、类型和 HTP 约束 |
| 在线 6000、首层全零或恒为 bias | 观察 `onCopyBuffer`、`inputIO` 和原生张量的实际值。固定形状可用 `shapeMutable=false` 做对照。检查首层输出是否等于 bias |
| 离线 1003/6004 | 对照预编译图和运行时 I/O 的数量、名称、维度、类型与大小，见参考案例 7 |
| `validateOpConfig failed` 或生成乱码 | 前者按 SDK 定义核对参数，后者逐层查校准、量化编码和激活范围，见案例 8、9 |

## 建立可复现的对照

1. 主机 `build/` 准备 `MNNConvert`、onnx、onnxruntime 和 numpy。在该目录运行 `python3 ../tools/script/testMNNFromOnnx.py <model.onnx>`，源文件放在生成的 `onnx/` 外。确认 `TEST_SUCCESS`，用同一轮的 `convert_cache.mnn`、`input*.txt`、`input.json` 和输出参考在设备复查 CPU fp32。
2. 设备库来自 `project/android/build_64`，确认 `MNN_QNN=ON` 和实际 `QNN_SDK_ROOT`。改后端后在该目录重建 MNN，推送本次 `libMNN.so` 和匹配的 `ModuleBasic.out`、HTP、System、对应架构 Stub/Skel 和 C++ 运行库。设备工作目录设置 `LD_LIBRARY_PATH=.`。
3. `./ModuleBasic.out <model.mnn> <dir> <runMask> <forwardType> <loops> <threads> <precision>`。CPU 为 0，OpenCL 为 3，专用 [MNN_FORWARD_QNN](../../include/MNN/MNNForwardType.h) 为 16。旧探测脚本传 5，只有确认 [registerQNNRuntimeCreator](../../source/backend/qnn/backend/QNNBackend.cpp) 注册了旧别名且实际命中 HTP 才使用。High 为 1，Low 为 2，检查图与实际累加精度。

离线 LLM 先加载 QAIRT 环境，用 `llmexport.py --export mnn --generate_for_npu` 和模型要求的量化配置导出，再用 `transformers/llm/export/npu/generate_llm_qnn.py` 指定实际 `--soc_id`、`--dsp_arch`，推送整套模型，用 `llm_demo` 跑 `config_qnn.json`。

## 找第一个异常张量

1. 用 `MNN2QNNModel <sdk> <soc> <arch> <model.mnn> <out> --dump_intermediate_outputs` 生成调试模型，把模型、二进制和同轮输入一起推到目标设备。设置 `MNN_QNN_DUMP_DIR`，执行一次后取回 `manifest_*.tsv` 和 raw 文件。自有在线 runner 可设置 `MNN_QNN_DUMP_INTERMEDIATE_OUTPUTS`，`ModuleBasic.out` 不透传该标志。注意离线复现可能改变在线拷贝路径。
2. 按[导出格式](reference.md#qnn-中间张量-dump定位主力)还原 dtype、NHWC 和量化 scale/offset，按执行顺序找输入正确而输出首次偏离的算子。每次单独保存结果，下一轮可能覆盖 `output/0_0.txt`。
3. 无法全量导出时，用 [qnn_probe.sh](scripts/qnn_probe.sh) 截断二分，必要时用 [cmp_probe.sh](scripts/cmp_probe.sh) 加 OpenCL 对照。先设实际 `MNN_ROOT`、`MNN_BUILD`、`MNN_ONNX`、`MNN_VENV`、`MNN_DEVDIR`，核对旧别名，隔离测试缓存。脚本会固定 `shapeMutable=false`。
4. 对照 QNN、CPU fp16、CPU fp32 的[误差模式](reference.md#误差模式速查)。单点突跳优先查实现，逐层平滑积累或池化后下降再验证舍入与动态范围。用具体数值验证，修复后在真机复查该点和整图。

## 新增算子与性能

- 在实际 SDK 的 `docs/` 查 `SupportedOps.html`、`MasterOpDef.html`、`HtpOpDefSupplement.html`，核实 HTP 支持、参数、rank 和量化限制。缺支持时评估组合分解和回退。
- 参考 `source/backend/qnn/execution/` 中同类 `QNNCommonExecution::onEncode`，创建参数、常量并加图节点。在 `REGISTER_QNN_OP_CREATOR` 和 `registerQNNOps()` 两处核对注册。查转换器写入的真实字段、NC4HW4 到 NHWC、卷积 OIHW 与反卷积 IOHW 到 HWIO 的重排。
- 精度通过后用 `QNN_PROFILE_OP` 和 `QNN_PROFILE_SUMMARIZE` 找重复量化、转置或 CPU 回退。检查校准遗漏的 scale 和零点。关掉诊断后复测正确性和延迟。可复用结论补到[参考分册](reference.md)，同类案例合并。
