---
name: support-new-llm
description: 把 Hugging Face、ModelScope 或本地 LLM 适配到 MNN，完成模型映射、逐层数值对齐、导出与 C++ 推理验证，涵盖 MoE、混合架构、视觉和音频。
---

# 接入新模型

从 [分析原模型](step1-analyze.md) 开始。固定模型版本、输入、模板和生成参数，先跑通原版。读实际 `config.json`、`modeling_*.py` 和 [model_mapper.py](../../transformers/llm/export/utils/model_mapper.py)，按 `model_type` 查已有支持。列出结构、权重、位置编码、缓存和分词差异，已有映射先验证。

## 按差异选择步骤

| 模型特征 | 实现和验证 |
|---|---|
| Llama 类或轻微差异（Tier 1/2） | [映射字段](step2-mapping.md)，检查 norm、缩放、QKV 和 RoPE。`LlmModel.from_pretrained` 应能加载。 |
| 新 Attention、卷积或循环状态（Tier 6） | 映射后先[实现基础层](step6-new-architecture.md)。优先复用 `model.py`、`transformers.py` 和现有推理模块。涉及新算子时做[分层自查](../add-new-op/SKILL.md#算子改动自查)。 |
| MoE（Tier 3） | 在基础层上核对 expert 权重与路由。检查 top-k、softmax 或 sigmoid 的先后顺序和归一化，见[常见问题](common-pitfalls.md)。 |
| 音频或视觉（Tier 4/5） | 文本路径对齐后接入 [audio.py 或 vision.py](step5-multimodal.md)。新架构影响模态输入时，先补齐所需模块再对齐整图。分别测试真实输入和输出。 |

组合架构逐项覆盖。每步按分册验证，首个差异未解释前先定位原因。

1. **[Python 对齐](step3-test-python.md)**。用相同 token 做 Hook，对照 embedding、首层、末层、norm、logits。检查映射静默缺失、dtype、残差和融合前后的布局。逐头广播要查 NHWC 标记进入 NCHW reshape 时的通道顺序。
2. **[导出和 C++ 验收](step4-export.md)**。恢复正式依赖和包导入，复用 Decoder、Rotary、FakeLinear 等组件，去掉临时补丁。走 `llmexport.py --export mnn`，用 `MNNDump2Json` 按大小查 `Const`，确认 embedding、lm_head 和 projection 按预期外置。用 `llm_demo` 或 `embedding_demo` 对照原版的真实任务结果，同时验证 prefill 和 decode。异常时先查输入与首个数值分歧，再用浮点和量化对照定位。

## 容易漏掉的路径

- **模板与工具。** 先用临时配置覆盖 `base_dir` 和 `jinja/context`，核对 C++ 模板、token ID、post_processor、特殊标记的编码和解码。工具调用跑完 `tools → assistant.tool_calls / reasoning_content → tool 结果 → 下一轮`。注意词表外 added_tokens 及 Jinja 的 `and`、`or` 短路返回值。
- **状态回滚。** 分开当步计划和跨步缓存。延迟删除按实际保留长度定位。只提交已接受 token，KV、Indexer、N-gram 和卷积状态同步回滚。部分拒绝、全部拒绝和删历史后续写，都和相同有效前缀重算的下一步 logits 比。ASR 默认单轮，`response` 后 `reset`，除非明确需要多轮。
- **集成。** 遵守[仓库代码规范](../../AGENTS.md)。变更 iOS SDK 源文件、目标或引擎依赖时核对 [podspec](../test-ci/SKILL.md#ios-podspec)，同步必要的清单改动。
