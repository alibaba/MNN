//
//  ple_state.cpp
//  MNN
//
//  Created by MNN on 2026/12/25.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#include "ple_state.hpp"
#include "diskembedding.hpp"
#include "llm/llm.hpp"
#include "prompt_cache_utils.hpp"
#include <MNN/expr/ExprCreator.hpp>
#include <algorithm>
#include <cstring>

namespace MNN {
namespace Transformer {
using namespace Express;

void PleState::remember(const VARP& conv, size_t length) {
    const size_t rows = conv->getInfo()->dim[1];
    if (!rows || length > rows) {
        available = 0;
        return;
    }
    const size_t width = conv->getInfo()->dim[2];
    evicted.resize(rows * width);
    for (size_t i = 0; i < length; ++i) {
        ::memcpy(evicted.data() + cursor * width, destination + i * width, width * sizeof(float));
        cursor = (cursor + 1) % rows;
    }
    available = std::min(rows, available + length);
}

bool PleState::rewind(const VARP& conv, size_t count) {
    if (count > available) {
        return false;
    }
    auto data = conv->writeMap<float>();
    if (!data) {
        return false;
    }
    const size_t rows = conv->getInfo()->dim[1], width = conv->getInfo()->dim[2];
    ::memmove(data + count * width, data, (rows - count) * width * sizeof(float));
    for (size_t i = count; i > 0; --i) {
        cursor = (cursor + rows - 1) % rows;
        ::memcpy(data + (i - 1) * width, evicted.data() + cursor * width, width * sizeof(float));
    }
    available -= count;
    return true;
}

bool LlmAttentionState::stagePle(Llm& llm, StepScope& scope, const VARPS& outputs, int length) {
    const int index = llm.mPleStateIndex;
    if (index < 0 || size_t(index) >= outputs.size()) {
        return false;
    }
    auto output = outputs[index];
    if (!output.get() || !output->getInfo() || output->getInfo()->size != llm.mPleConvState->getInfo()->size) {
        return false;
    }
    auto next = output->readMap<float>();
    auto destination = llm.mPleConvState->writeMap<float>();
    if (!next || !destination) {
        return false;
    }
    // Publish the convolution and token window together with the KV update.
    ple->next = next;
    ple->destination = destination;
    scope.stage([&llm, length](bool publish) {
        auto& state = *llm.mAttentionStates->ple;
        if (publish) {
            if (state.trackWindow) {
                state.remember(llm.mPleConvState, length);
            }
            ::memmove(state.destination, state.next, llm.mPleConvState->getInfo()->size * sizeof(float));
            auto& history = llm.mPleHistory;
            const size_t count = std::min<size_t>(length, history.size());
            std::move(history.begin() + count, history.end(), history.begin());
            state.consumed += length;
            auto end = state.pending.begin() + state.consumed;
            std::copy(end - count, end, history.end() - count);
        }
        state.next = nullptr;
        state.destination = nullptr;
    });
    return true;
}

void Llm::bindNgramTokens(const VARP& embeds, const std::vector<int>& ids) {
    // Lookups may be interleaved. Keep the ids only while their embedding is live, without pinning its tensor.
    for (auto& input : mPleInputs) {
        if (input.first.expired()) {
            input.first = embeds->expr().first;
            input.second = ids;
            return;
        }
    }
    mPleInputs.emplace_back(embeds->expr().first, ids);
}

void Llm::prepareNgramInput(const std::vector<int>& input_ids) {
    if (!mModule) {
        return;
    }
    const auto& info = mConfig->config_["ple_ngram"];
    const int context = mNgramEmbedding->ngramSize() - 1;
    auto& ple = *mAttentionStates->ple;
    ple.trackWindow = mConfig->config_.value("history_checkpoint", false) && inspectCacheLayout() &&
                      mAttentionStates->model.supported && !mAttentionStates->model.recurrentWriters;
    const auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (!mPleConvState.get() || sequence.currentLength == sequence.totalErased()) {
        ple.available = 0;
        mPleHistory.assign(context, mNgramEmbedding->eosTokenId());
        mPleConvState = _Input({1, info.value("conv_state_len", 0), info.value("conv_channels", 0)}, NCHW);
        ::memset(mPleConvState->writeMap<float>(), 0, mPleConvState->getInfo()->size * sizeof(float));
    }
    mPleInput = _Input({1, static_cast<int>(input_ids.size()), mNgramEmbedding->embedDim()}, NCHW);
    mNgramEmbedding->embedding(mPleHistory, input_ids, mPleInput->writeMap<float>());
    ple.pending = input_ids;
    ple.consumed = 0;
}

} // namespace Transformer
} // namespace MNN
