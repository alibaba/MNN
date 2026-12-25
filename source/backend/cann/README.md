# MNN CANN Backend

本目录包含面向华为麒麟移动端达芬奇 NPU（如 Kirin 9020 / 9030 / X90）的 `MNN_CANN` 推理后端实现（`MNN_FORWARD_CANN`），主要用于端侧大语言模型（LLM）推理加速。

后端采用片上指令驱动的预编译 AscendC 虚拟机架构（固件内置于 `omc/`），运行时通过 `dlopen` 动态加载系统内置驱动（HarmonyOS NEXT `libneural_network_core.so` 或 Android `libhiairuntime.so`），**编译 MNN 主库或插件时无需安装外部 CANN / HiAI SDK**。不支持的算子自动回退至 CPU 后端执行。

## 目录结构

```text
source/backend/cann/
├── CMakeLists.txt           # 构建脚本
├── CannBackendPlugin.cpp    # 独立插件显式注册入口 (MNNRegisterCANNRuntime)
├── include/                 # 独立插件公开头文件 (MNNCannBackend.h / MNNCannPlugin.hpp / MNNCannSession.hpp)
├── omc/                     # 预编译 AscendC 虚拟机 .omc 固件与多芯片路由表
├── backend/                 # 运行时调度、跨系统驱动加载、ION 零拷贝内存池与超配额异构分页解码
├── execution/               # MNN 算子指令发射层 (Attention / LinearAttention / RoPE / LayerNorm / 量化线性层 / MoE)
└── ascendc_ops/             # 离线 AscendC 核函数工程源码（仅重编 .omc 固件时使用）
```

## 1. 模型导出

使用 `transformers/llm/export/llmexport.py` 导出 4-bit（Block-64）或 8-bit 量化并开启 Transformer C4 融合的 MNN 模型：

```bash
python3 transformers/llm/export/llmexport.py \
  --path /path/to/hf_model \
  --export mnn \
  --dst_path ./model_mnn \
  --quant_bit 4 \
  --quant_block 64 \
  --transformer_c4
```

## 2. 编译 MNN

### 方式一：常规构建（编入 `libMNN.so`）

无需外部 NPU SDK，使用 HarmonyOS NDK（`OHOS_ARCH=arm64-v8a`）或 Android NDK（`ANDROID_ABI=arm64-v8a`）交叉编译时开启 `-DMNN_CANN=ON` 即可：

```bash
mkdir build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DMNN_CANN=ON \
  -DMNN_LOW_MEMORY=ON \
  -DMNN_BUILD_LLM=ON \
  -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
make -j8
```

### 方式二：编译为独立显式加载插件（`libMNN_Backend_CANN.so`）

开启 `-DMNN_NPU_BACKENDS_SHARED=ON` 后，`libMNN.so` 不包含任何 CANN 符号，后端单独产出为 `libMNN_Backend_CANN.so`（与 QNN / HiAI / NeuroPilot 插件机制一致）：

```bash
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DMNN_CANN=ON \
  -DMNN_NPU_BACKENDS_SHARED=ON \
  -DMNN_CANN_EMBED_OMC=ON \
  -DMNN_LOW_MEMORY=ON \
  -DMNN_BUILD_LLM=ON \
  -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
make -j8
```

- `-DMNN_CANN_EMBED_OMC=ON`（默认）：将预编译 `.omc` 固件直接内嵌至二进制中，开箱即用。
- `-DMNN_CANN_EMBED_OMC=OFF`：不内嵌 `.omc` 固件以减小库体积，运行时需将目标芯片对应的 `cann_prefill_vm.omc`、`cann_decode_vm.omc`（及 MoE 模型所需的 `cann_moe_vm.omc`）放置于配置目录中。

## 3. 部署与运行

### LLM 引擎配置（`config.json`）

将导出模型目录下的 `config.json` 中的 `backend_type` 设为 `"cann"`：

```json
{
  "llm_model": "llm.mnn",
  "llm_weight": "llm.mnn.weight",
  "backend_type": "cann",
  "precision": "low",
  "memory": "low",
  "power": "normal",
  "thread_num": 4
}
```

- 默认 `"power": "normal"` 兼顾能效并严格遵循 `thread_num` 线程数上限；对于 `> 2B`（如 4B）超配额异构分页解码场景，将 `"power"` 设为 `"high"` 可开启物理大核满并发与 NPU-CPU 协同热频以获得最高解码吞吐。

随后可直接使用 `llm_demo`、`llm_bench` 或 `MNN::Transformer::Llm::createLLM("config.json")` 加载推理。

### 独立插件模式显式加载示例

当使用 `-DMNN_NPU_BACKENDS_SHARED=ON` 构建时，在创建 `RuntimeManager` 或 `Llm::load()` 之前显式加载插件即可：

```cpp
#include "MNNCannPlugin.hpp"

std::string err;
const auto* cannApi = MNN::loadCannBackendPlugin(&err);
if (!cannApi || cannApi->registerRuntime() != MNN_CANN_STATUS_SUCCESS) {
    // 插件未安装或当前设备不支持，回退 CPU / GPU
}
```

若启用了 `-DMNN_CANN_EMBED_OMC=OFF`，可通过 `MNNCannBackendConfigV1::acceleratorResourceDirectory` 或环境变量 `MNN_CANN_OMC_DIR` 指定外部 `.omc` 文件所在目录。

### 可选运行时环境变量

| 环境变量 | 说明 |
| :--- | :--- |
| `MNN_CANN_OMC_DIR` | 指定外部 `.omc` 固件加载目录（优先于内嵌固件） |
| `MNN_CANN_SOC` | 显式指定目标芯片代号（如 `kirin9030`、`kirin9020`），默认自动探测 |
| `MNN_CANN_MAX_SEQ` | 预分配 KV Cache 最大序列长度（默认 `1536`，范围 `128 ~ 32768`） |
| `MNN_CANN_PERF_MODE` | NPU 功耗/性能档位（默认 `extreme`，可选 `high` / `medium` / `low`） |
| `MNN_CANN_PROFILE` | 设为 `1` 时输出 ION 内存水位与 `RunSync` 调度耗时统计 |

## 4. 离线重编 AscendC 固件（可选）

`omc/` 目录已提交预编译固件头文件，常规编译无需执行此步骤。仅在修改 `ascendc_ops/` 下的 AscendC 核函数源码后，需在安装有华为 CANN Toolkit（9.2.0+）的 Linux 环境中重新生成：

```bash
CANN_HOME=/path/to/cann-9.2.0 \
CANN_PLATFORMS="kirin9030" \
bash source/backend/cann/ascendc_ops/build_vm_omc.sh all
```

脚本会自动编译三颗虚拟机 `.omc`、校验 AI Core 指令缓存预算（Decode `<= 64 KB`，Prefill / MoE `<= 96 KB`）并更新 `omc/CANN*VmOmcData.hpp`。
