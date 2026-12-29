//
//  llm_attention_state.cpp
//  MNN
//
//  Created by MNN on 2026/12/25.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#include "prompt_cache_utils.hpp"
#include "diskembedding.hpp"
#include "ple_state.hpp"
#include "speculative_decoding/generate.hpp"
#include <MNN/expr/ExprCreator.hpp>
#include <algorithm>

namespace MNN {
namespace Transformer {
using namespace Express;

// One prompt boundary per model. Dense KV rows stay in place. Only recurrent
// tensors, the PLE window and the outputs needed to resume sampling are copied.
struct HistoryCheckpoint {
    struct Layer {
        std::shared_ptr<SessionState> graph;
        size_t index;
        LinearCheckpoint buffers;
    };
    std::vector<Layer> layers;
    int length = 0;
    VARPS outputs;
    int logitStart = 0;
    int logitSize = 0;
    std::vector<float> pleConv;
    std::vector<int> pleHistory;

    bool transfer(bool restore) {
        std::vector<Backend*> backends;
        for (auto& layer : layers) {
            auto backend = layer.graph->entries[layer.index].backend();
            if (std::find(backends.begin(), backends.end(), backend) == backends.end()) {
                if (backend->onSync(Tensor::MAP_TENSOR_READ, true, nullptr) != NO_ERROR) {
                    return false;
                }
                backends.push_back(backend);
            }
        }
        bool ok = true;
        for (auto& layer : layers) {
            auto& entry = layer.graph->entries[layer.index];
            auto transfer = AttentionStateOps::get(entry).transfer;
            if (!transfer || !transfer(entry.data(), entry.backend(), layer.buffers, restore)) {
                ok = false;
                break;
            }
        }
        for (auto backend : backends) {
            if (backend->onSync(Tensor::MAP_TENSOR_READ, true, nullptr) != NO_ERROR) {
                ok = false;
            }
        }
        return ok;
    }
};

void LlmAttentionState::invalidateCheckpoint(size_t unchangedPrefix) {
    if (checkpoint && unchangedPrefix < checkpoint->length) {
        checkpoint->length = 0;
    }
}

size_t LlmAttentionState::restoreCheckpoint(Llm& llm, const ModuleContext& context,
                                            const std::vector<int>& kept, size_t begin, size_t previous) {
    if (ple && !llm.mPleConvState.get()) {
        return 0;
    }
    auto& saved = checkpoint;
    const size_t boundary = saved && saved->length > 0 && saved->length <= begin ? saved->length : 0;
    // Without saved logits, tail deletion must evaluate the last retained token.
    const size_t windowPrefix = begin == kept.size() ? begin - 1 : begin;
    size_t prefix = boundary;
    if (ple && ple->trackWindow && windowPrefix > boundary &&
        ple->rewind(llm.mPleConvState, previous - windowPrefix)) {
        prefix = windowPrefix;
        auto& history = llm.mPleHistory;
        const size_t n = std::min(prefix, history.size());
        std::fill(history.begin(), history.end() - n, llm.mNgramEmbedding->eosTokenId());
        std::copy(kept.begin() + prefix - n, kept.begin() + prefix, history.end() - n);
    } else {
        if (!boundary || !saved->transfer(true)) {
            return 0;
        }
        if (ple) {
            auto data = llm.mPleConvState->writeMap<float>();
            if (!data || saved->pleConv.size() != llm.mPleConvState->getInfo()->size) {
                return 0;
            }
            std::copy(saved->pleConv.begin(), saved->pleConv.end(), data);
            llm.mPleHistory = saved->pleHistory;
            ple->available = 0;
        }
    }
    // A partial restore must reset every layer before the next forward.
    if (model.hasSparseCache && !rewindSparse(context, static_cast<int>(prefix))) {
        return 0;
    }
    if (prefix == kept.size()) {
        auto& current = *llm.mGenerateParam;
        current.outputs = std::move(saved->outputs);
        current.validLogitStart = saved->logitStart;
        current.validLogitSize = saved->logitSize;
        current.input_embeds = nullptr;
        saved->length = 0;
    }
    return prefix;
}

void LlmAttentionState::saveCheckpoint(Llm& llm) {
    if (!llm.mConfig->config_.value("history_checkpoint", false) || !llm.mHistoryTokensAligned) {
        return;
    }
    const auto& plan = *llm.mModuleContext->get<SequenceStatePolicy>();
    if (!llm.mModule || (checkpoint && checkpoint->length == plan.currentLength) ||
        (llm.mInSpec && llm.mConfig->speculative_type() != "dflash") ||
        llm.mPrefixCacheMode || llm.mContext->gen_seq_len != 0 || llm.mContext->all_seq_len <= 0 ||
        llm.mContext->all_seq_len != plan.currentLength || !llm.inspectCacheLayout()) {
        return;
    }
    const auto& current = *llm.mGenerateParam;
    if (!model.supported || !needsReplayOnErase() ||
        !plan.actions().empty() || llm.mModuleContext->get<RecurrentStatePolicy>()->verifyLength || plan.needsRebuild ||
        plan.prefixAction != SequenceStatePolicy::PrefixAction::None || current.outputs.empty()) {
        return;
    }
    auto& saved = checkpoint;
    if (!saved) {
        saved = std::make_shared<HistoryCheckpoint>();
        for (const auto& weak : llm.mModuleContext->sessions) {
            if (auto graph = weak.lock()) {
                for (size_t i = 0; i < graph->entries.size(); ++i) {
                    if (AttentionStateOps::get(graph->entries[i]).transfer) {
                        saved->layers.push_back({graph, i, {}});
                    }
                }
            }
        }
        if (saved->layers.size() != model.recurrentWriters) {
            saved.reset();
            return;
        }
    }
    // Invalidate before overwriting any buffer. Publish only a complete snapshot.
    saved->length = 0;
    // Module outputs may be reused by the next forward. Materializing them
    // also waits for the active clone before the allocating backend copies state.
    saved->outputs = current.outputs;
    saved->logitStart = current.validLogitStart;
    saved->logitSize = current.validLogitSize;
    for (auto& output : saved->outputs) {
        if (!output.get() || !output->readMap<void>()) {
            return;
        }
        output = _Clone(output, true);
        if (!output.get() || !output->readMap<void>()) {
            return;
        }
    }
    if (ple) {
        auto data = llm.mPleConvState.get() ? llm.mPleConvState->readMap<float>() : nullptr;
        if (!data) {
            return;
        }
        saved->pleConv.assign(data, data + llm.mPleConvState->getInfo()->size);
        saved->pleHistory = llm.mPleHistory;
    }
    if (saved->transfer(false)) {
        saved->length = plan.currentLength;
    }
}

void LlmAttentionState::decode(Llm& llm, int maxTokens) {
    if (llm.mContext->status == LlmStatus::MAX_TOKENS_FINISHED) {
        llm.mContext->status = LlmStatus::RUNNING;
    }
    saveCheckpoint(llm);
    if (llm.mConfig->backend_type() == "opencl") {
        llm.mRuntimeManager->setHint(Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 512);
    }
    llm.mGenerateParam->max_new_tokens = maxTokens;
    llm.mGenerationStrategy->generate(*llm.mGenerateParam);
}

} // namespace Transformer
} // namespace MNN
