//
//  generate.hpp
//
//  Created by MNN on 2025/06/09.
//

#include "generate.hpp"
#include <MNN/AutoTime.hpp>
#include "llm/llm.hpp"
#include "../llmconfig.hpp"
#include "../kvmeta.hpp"
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
#include <algorithm>
#include "lookahead.hpp"
#endif

using namespace MNN::Express;

namespace MNN {
namespace Transformer {

std::shared_ptr<Generation> GenerationStrategyFactory::create(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config, bool canSpec) {
    std::shared_ptr<Generation> res;
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    if(canSpec) {
        if(config->speculative_type() == "lookahead") {
            res.reset(new LookaheadGeneration(llm, context, config));
        } else if(config->speculative_type() == "mtp") {
            res.reset(new MtpGeneration(llm, context, config));
        } else if(config->speculative_type() == "eagle") {
            res.reset(new EagleGeneration(llm, context, config));
        } else if(config->speculative_type() == "dflash") {
            res.reset(new DFlashGeneration(llm, context, config));
        } else {
            // autoregressive generation
            res.reset(new ArGeneration(llm, context, config));
        }
    } else {
        // autoregressive generation
        res.reset(new ArGeneration(llm, context, config));
    }
#else
    (void)canSpec;
    res.reset(new ArGeneration(llm, context, config));
#endif
    return res;
}

ArGeneration::ArGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    // do nothing
}
void ArGeneration::generate(GenerationParams& param) {
    int max_token = param.max_new_tokens;
    int len = 0;
#ifdef DUMP_PROFILE_INFO
    int64_t ar_forward_us = 0, ar_sample_us = 0, ar_other_us = 0;
#endif
    while (len < max_token) {
        if(mContext->status == LlmStatus::USER_CANCEL || mContext->status == LlmStatus::INTERNAL_ERROR) {
            break;
        }
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            break;
        }
        AUTOTIME;
        // Update gen seq
#ifdef DUMP_PROFILE_INFO
        MNN::Timer _t_sample;
#endif
        if (param.outputs.empty()) {
            MNN_ERROR("[LLM] Missing logits for autoregressive decoding\n");
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        mContext->current_token = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);
#ifdef DUMP_PROFILE_INFO
        ar_sample_us += _t_sample.durationInUs();
#endif
        if (mContext->current_token < 0) {
            // Sampling failed (backend execution stopped); abort the loop
            // instead of feeding an invalid token id to decode/embedding.
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->history_tokens.push_back(mContext->current_token);
            mContext->output_tokens.push_back(mContext->current_token);
        }
        mLlm->updateContext(0, 1);
        if (mLlm->is_stop(mContext->current_token)) {
            if (nullptr != mContext->os) {
                *mContext->os << mContext->end_with << std::flush;
            }
            break;
        }
        // Decode and Output
        MNN::Timer _t;
        auto decodeStr = mLlm->tokenizer_decode(mContext->current_token);
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->generate_str += decodeStr;
        }
        if (nullptr != mContext->os) {
            *mContext->os << decodeStr;
            *mContext->os << std::flush;
        }
        // Compute Next Logits
#ifdef DUMP_PROFILE_INFO
        MNN::Timer _t_fwd;
#endif
        auto outputs = mLlm->forwardVec({mContext->current_token});
        if(outputs.empty()) {
            break;
        }
#ifdef DUMP_PROFILE_INFO
        ar_forward_us += _t_fwd.durationInUs();
#endif
        // Update input seq
        mLlm->updateContext(1, 0);
        mContext->decode_us += _t.durationInUs();
        len++;
    }
    if(len >= max_token) {
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
    }
#ifdef DUMP_PROFILE_INFO
    ar_other_us = mContext->decode_us - ar_forward_us - ar_sample_us;
    MNN_PRINT("\n============== AR Decoding Statistics Start ===============\n");
    MNN_PRINT("Total tokens: %d\n", len);
    MNN_PRINT("Phase timing (ms): forward=%.1f, sample=%.1f, other=%.1f\n",
              ar_forward_us / 1000.0f, ar_sample_us / 1000.0f, ar_other_us / 1000.0f);
    MNN_PRINT("Per-token avg (ms): forward=%.2f, sample=%.2f, other=%.2f, total=%.2f\n",
              len > 0 ? ar_forward_us / 1000.0f / len : 0,
              len > 0 ? ar_sample_us / 1000.0f / len : 0,
              len > 0 ? ar_other_us / 1000.0f / len : 0,
              len > 0 ? mContext->decode_us / 1000.0f / len : 0);
    MNN_PRINT("============== AR Decoding Statistics End =================\n");
#endif
}

#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
bool Generation::emitToken(int token) {
    if (token < 0) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return false;
    }
    const bool stop = mLlm->is_stop(token);
    const auto text = stop ? mContext->end_with : mLlm->tokenizer_decode(token);
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        mContext->current_token = token;
        mContext->history_tokens.push_back(token);
        mContext->output_tokens.push_back(token);
        ++mContext->gen_seq_len;
        if (!stop) {
            mContext->generate_str += text;
        }
    }
    if (mContext->os) {
        *mContext->os << text << std::flush;
    }
    return !stop;
}

int Generation::commitBlock(const std::vector<int>& draft, const std::vector<int>& predictions, int budget, bool& stop) {
    // Row zero verifies draft[1]. The first mismatch supplies the next known token.
    int committed = 0;
    int matched = 0;
    while (committed < budget && committed < (int)predictions.size()) {
        const int token = predictions[committed];
        if (token < 0 || mContext->status == LlmStatus::USER_CANCEL) {
            if (token < 0) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
            }
            stop = true;
            break;
        }
        ++committed;
        stop = !emitToken(token);
        if (committed >= (int)draft.size() || token != draft[committed]) {
            break;
        }
        ++matched;
        if (stop) {
            break;
        }
    }
    if (!predictions.empty()) {
        traceBlock(draft, predictions.front(), matched, committed);
    }
    return committed;
}

void Generation::traceBlock(const std::vector<int>& draft, int target, int matched, int committed) const {
    if (mTraceBlocks) {
        MNN_PRINT("SpecBlock rows=%d offered=%d matched=%d committed=%d remove=%d draft1=%d target1=%d serial=%d\n",
                  (int)draft.size(), (int)draft.size() - 1, matched, committed,
                  mSerialVerification ? 0 : (int)draft.size() - committed,
                  draft.size() > 1 ? draft[1] : -1, target, (int)mSerialVerification);
    }
}

// Quantized batch and single-row kernels can choose different maxima. For exact AR replay,
// verify only confirmed inputs, retaining a copy of each row before the next forward.
VARP Generation::verifySerial(const std::vector<int>& draft, int budget, int hiddenIndex,
                              std::vector<int>& tokens, bool& stop) {
    std::vector<VARP> features;
    int matched = 0;
    for (int i = 0; i < (int)draft.size() && i < budget; ++i) {
        if (mContext->status == LlmStatus::USER_CANCEL) {
            stop = true;
            return nullptr;
        }
        auto outputs = forwardDraft({draft[i]});
        if (hiddenIndex < 0 || (int)outputs.size() <= hiddenIndex || !outputs[hiddenIndex].get() || !outputs[0].get()) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            stop = true;
            return nullptr;
        }
        mLlm->updateContext(1, 0);
        const int token = mLlm->sample(outputs[0]);
        if (token < 0) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            stop = true;
            return nullptr;
        }
        tokens.push_back(token);
        features.push_back(_Clone(outputs[hiddenIndex], true));
        // Update the rotary position before the next single-token forward.
        stop = !emitToken(token);
        if (i + 1 == (int)draft.size() || token != draft[i + 1]) {
            break;
        }
        ++matched;
        if (stop) {
            break;
        }
    }
    if (tokens.empty()) {
        return nullptr;
    }
    traceBlock(draft, tokens.front(), matched, (int)tokens.size());
    return features.size() == 1 ? features.front() : _Concat(features, 1);
}

VARP Generation::draftEmbedding(const std::vector<int>& ids) {
    if (!mLlm->mNgramEmbedding) {
        return mLlm->embedding(ids);
    }
    // Draft models consume only token embeddings and must not advance the target's history.
    ExecutorScope scope(mLlm->mExecutor);
    return mLlm->tokenEmbedding(ids);
}

VARPS Generation::forwardDraft(const std::vector<int>& ids) {
    if (!mLlm->mNgramEmbedding) {
        return mLlm->forwardVec(ids);
    }
    ExecutorScope scope(mLlm->mExecutor);
    auto state = mLlm->mPleConvState;
    if (!state.get() || state->getInfo()->dim[1] <= 0 || state->getInfo()->dim[2] <= 0) {
        MNN_ERROR("Missing PLE convolution window for draft verification\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    const int window = state->getInfo()->dim[1];
    const int channels = state->getInfo()->dim[2];
    const int length = static_cast<int>(ids.size());
    const int limit = mLlm->mBlockSize > 0 ? std::min(window, mLlm->mBlockSize) : window;
    mPleTokens = mLlm->mPleHistory;
    mPleTokens.insert(mPleTokens.end(), ids.begin(), ids.end());
    mPleFrames.resize(size_t(window + length) * channels);
    ::memcpy(mPleFrames.data(), state->readMap<float>(), state->getInfo()->size * sizeof(float));

    // Each forward exposes only the last window of raw convolution inputs. Keep every
    // new frame so that even a rejection in the first chunk can select its exact window.
    VARPS outputs;
    std::vector<VARPS> chunks;
    const int specBlock = mLlm->mMeta->spec_block;
    int offset = 0;
    while (offset < length) {
        int count = std::min(limit, length - offset);
        if (length <= limit) {
            outputs = mLlm->forwardVec(ids);
        } else {
            std::vector<int> part(ids.begin() + offset, ids.begin() + offset + count);
            if (specBlock > 0) {
                mLlm->mMeta->spec_block = count;
            }
            mLlm->updateContext(offset, 0);
            outputs = mLlm->forwardVec(part);
            mLlm->updateContext(-offset, 0);
            mLlm->mMeta->spec_block = specBlock;
        }
        if (outputs.empty()) {
            commitDraft(offset, 0);
            return {};
        }
        auto tail = state->readMap<float>() + (window - count) * channels;
        ::memcpy(mPleFrames.data() + (window + offset) * channels, tail, count * channels * sizeof(float));
        offset += count;
        if (length > limit) {
            chunks.resize(mLlm->mPleStateIndex);
            for (int i = 0; i < mLlm->mPleStateIndex; ++i) {
                chunks[i].push_back(_Clone(outputs[i], true));
            }
        }
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        outputs[i] = _Concat(chunks[i], 1);
    }
    return outputs;
}

void Generation::commitDraft(int verified, int accepted) {
    MNN_ASSERT(accepted >= 0 && accepted <= verified);
    if (verified > 0) {
        mLlm->mMeta->remove = verified - accepted;
    }
    if (!mLlm->mNgramEmbedding) {
        return;
    }
    auto& history = mLlm->mPleHistory;
    if (accepted + history.size() == mPleTokens.size()) {
        return;
    }
    std::copy_n(mPleTokens.begin() + accepted, history.size(), history.begin());
    auto state = mLlm->mPleConvState;
    ::memcpy(state->writeMap<float>(), mPleFrames.data() + accepted * state->getInfo()->dim[2],
             state->getInfo()->size * sizeof(float));
}

int Generation::draftVerify(VARP logits, const std::vector<int> &drafts, bool& stop) {
    // verify draft token whether be accepted
    int i_dft = 1;
    {
        //AUTOTIME;
        for(; i_dft < drafts.size(); i_dft++) {
            auto sample_size = logits->getInfo()->dim[logits->getInfo()->dim.size() - 1];
            auto sample_offset = logits->getInfo()->size - (drafts.size() - i_dft + 1) * sample_size;

            auto predict = mLlm->sample(logits, sample_offset, sample_size);

            // stop token just break the process
            if (mLlm->is_stop(predict)) {
                mContext->current_token = predict;
                if (nullptr != mContext->os) {
                    *mContext->os << mContext->end_with << std::flush;
                }
                stop = true;
                break;
            }
            // draft token id not match
            if(predict != drafts[i_dft]) {
                mContext->current_token = predict;
                break;
            }

            if (nullptr != mContext->os) {
                *mContext->os << mLlm->tokenizer_decode(predict);
                *mContext->os << std::flush;
            }
        }
        // all drafts are corrcet!
        if(i_dft == drafts.size()) {
            auto sample_size = logits->getInfo()->dim[logits->getInfo()->dim.size() - 1];
            auto sample_offset = logits->getInfo()->size -  sample_size;

            auto predict = mLlm->sample(logits, sample_offset, sample_size);
            mContext->current_token = predict;
        }
    }

    commitDraft(drafts.size(), i_dft);
    return i_dft;
}
#endif



} // namespace Transformer
} // namespace MNN
