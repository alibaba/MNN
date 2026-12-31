//
//  mtp.cpp
//
//  Created by MNN on 2025/05/09.
//
//

#include "generate.hpp"
#include "llm/attention_mask.hpp"
#include <numeric>

using namespace MNN::Express;
namespace MNN {
namespace Transformer {

MtpGeneration::MtpGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    mQwen35 = config->config_.value("qwen35_mtp", false);
}
    
bool MtpGeneration::load(Module::Config module_config) {
    if (mQwen35 && (mLlm->mDraftLength != 1 || mLlm->mConfig->sampler_type() != "greedy")) {
        MNN_ERROR("Qwen3.5 MTP requires one prediction head and greedy sampling.\n");
        return false;
    }
    auto mtp_path = mLlm->mConfig->mtp_model();
    
    std::vector<std::string> inputNames{"input_embed", "hidden_states", "attention_mask", \
        "position_ids", "logits_index"};
    std::vector<std::string> outputNames {"logits"};
    mMtpModule.reset(
        mLlm->mConfig->loadModule(inputNames, outputNames, mtp_path, mLlm->mRuntimeManager, &module_config, "", makeSequenceContext()));
    if (mMtpModule == nullptr) {
        MNN_ERROR("MTP: failed to load mtp model %s\n", mtp_path.c_str());
        return false;
    }
    mDecodeModules.resize(std::max(0, mLlm->mDraftLength) + 1);
    for (auto& clone : mDecodeModules) {
        clone.reset(Module::clone(mMtpModule.get()));
        if (!clone) {
            return false;
        }
    }
    mHiddenStateIndex = mLlm->getOutputIndex("hidden_states");
    if (mHiddenStateIndex < 0) {
        MNN_ERROR("MTP requires the target hidden_states output.\n");
        return false;
    }
    return true;
}

bool MtpGeneration::beforeForward(const GenerationParams* previous, VARP next, int kept) {
    if (kept == 0 || !previous || previous->outputs.empty()) {
        // Disk restores and raw KV edits lack matching target hidden states.
        mTargetOnly = kept != 0;
        moduleContext(mMtpModule)->get<SequenceStatePolicy>()->eraseHistory();
        mPendingEmbeds.clear();
        mPendingHidden.clear();
        return true;
    }
    return mTargetOnly || advance(*previous, next, kept, nullptr);
}

// Draft row i consumes target hidden[i] and embedding[i+1]. The next block
// supplies the boundary embedding, including across turns and chunked prefill.
bool MtpGeneration::advance(const GenerationParams& param, VARP next, int end, VARP* logits) {
    auto* sequence = moduleContext(mMtpModule)->get<SequenceStatePolicy>();
    SequenceStatePolicy::Step step;
    if (sequence->analyze(step) != SequenceStateError::None) {
        return false;
    }
    const int start = static_cast<int>(step.keptLen);
    const int width = mLlm->mConfig->hidden_size();
    const int length = end - start;
    const int pending = static_cast<int>(mPendingEmbeds.size() / width);
    const int rows = length - pending;
    if (rows == 0 && !logits) {
        return true; // Already advanced while proposing this block.
    }
    if (rows <= 0 || !param.input_embeds.get() || size_t(mHiddenStateIndex) >= param.outputs.size() || !next.get()) {
        return false;
    }
    auto hidden = param.outputs[mHiddenStateIndex];
    if (param.input_embeds->getInfo()->size / width < rows || hidden->getInfo()->size / width < rows) {
        MNN_ERROR("MTP requires one hidden state per target token\n");
        return false;
    }
    if (hidden->getInfo()->order == NC4HW4) {
        hidden = _Convert(hidden, NCHW);
    }
    auto last = next->readMap<float>();
    auto states = hidden->readMap<float>();
    if (!last || !states) {
        return false;
    }
    // Batch single-token continuations until drafting resumes. Bound the
    // retained history even when the caller only ever uses generate(1).
    constexpr int maxPendingRows = 32;
    if (!logits && rows == 1 && length < maxPendingRows) {
        mPendingEmbeds.insert(mPendingEmbeds.end(), last, last + width);
        mPendingHidden.insert(mPendingHidden.end(), states, states + width);
        return true;
    }
    auto shifted = _Input({length, 1, width}, NCHW);
    auto dst = shifted->writeMap<float>();
    dst = std::copy(mPendingEmbeds.begin(), mPendingEmbeds.end(), dst);
    if (rows > 1) {
        auto input = param.input_embeds->readMap<float>();
        if (!input) {
            return false;
        }
        dst = std::copy(input + width, input + rows * width, dst);
    }
    std::copy_n(last, width, dst);
    if (pending || hidden->getInfo()->size != rows * width) {
        auto joined = _Input({length, 1, width}, NCHW);
        auto out = std::copy(mPendingHidden.begin(), mPendingHidden.end(), joined->writeMap<float>());
        std::copy_n(states, rows * width, out);
        hidden = joined;
    }

    auto scores = forwardMtp(shifted, hidden, start);
    if (!scores.get()) {
        return false;
    }
    mPendingEmbeds.clear();
    mPendingHidden.clear();
    if (logits) {
        *logits = scores;
    }
    return true;
}

VARP MtpGeneration::forwardMtp(VARP shifted, VARP hidden, int start) {
    const int length = shifted->getInfo()->dim[0];
    const int end = start + length;
    const auto& config = mLlm->mConfig;
    const int axes = mQwen35 && config->is_mrope() ? config->mrope_axes() : 1;
    if (axes <= 0) {
        return nullptr;
    }
    // The text-only NextN head uses the same absolute position on every M-RoPE axis.
    hidden = mQwen35 ? _Reshape(hidden, {1, length, config->hidden_size()})
                     : _Reshape(hidden, shifted->getInfo()->dim);
    auto positions = _Input({axes, length}, NCHW, halide_type_of<int>());
    auto ids = positions->writeMap<int>();
    for (int i = 0; i < axes; ++i) {
        std::iota(ids + i * length, ids + (i + 1) * length, start);
    }
    VARP mask;
    const auto type = mLlm->mConfig->attention_mask();
    if (type == "float" || type == "none") {
        mask = mLlm->gen_attention_mask(length);
    } else {
        mask = _Input({1, 1, length, end}, NCHW, halide_type_of<int>());
        fillCausalInt(mask->writeMap<int>(), length, end, start);
    }
    auto& module = size_t(length) <= mDecodeModules.size() ? mDecodeModules[length - 1] : mMtpModule;
    auto outputs = forwardDraft(module, {shifted, hidden, mask, positions, mLlm->logitsLastIdx});
    return outputs.empty() ? VARP() : outputs[0];
}

void MtpGeneration::generate(GenerationParams& param) {
    generateDrafts(param, [&](std::vector<int>& drafts, int limit, int) {
        if (mTargetOnly) {
            return true;
        }
        VARP scores;
        if (!advance(param, draftEmbedding(drafts), mContext->all_seq_len, &scores)) {
            return false;
        }
        const auto* logits = scores->getInfo();
        const int vocab = logits->dim.empty() ? 0 : logits->dim.back();
        if (vocab <= 0 || logits->size < vocab) {
            return false;
        }
        const int heads = std::min(limit - 1, static_cast<int>(logits->size / vocab));
        for (int i = 0; i < heads; ++i) {
            const int token = mLlm->sample(scores, i * vocab, vocab);
            if (token < 0) {
                return false;
            }
            drafts.push_back(token);
        }
        return true;
    });
}

} // namespace Transformer
} // namespace MNN
