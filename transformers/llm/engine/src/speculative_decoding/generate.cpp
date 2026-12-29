//
//  generate.hpp
//
//  Created by MNN on 2025/06/09.
//

#include "generate.hpp"
#include <MNN/AutoTime.hpp>
#include "llm/llm.hpp"
#include "../llmconfig.hpp"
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
void Generation::reset() {
    mContext->current_token = -1;
    mContext->gen_seq_len = 0;
    if (mContext->status == LlmStatus::MAX_TOKENS_FINISHED || mContext->status == LlmStatus::NORMAL_FINISHED) {
        mContext->status = LlmStatus::RUNNING;
    }
    std::lock_guard<std::mutex> lock(mContext->mutex);
    mContext->output_tokens.clear();
    mContext->generate_str.clear();
}

bool Generation::emitToken(int token) {
    if (token < 0) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return true;
    }
    const bool stop = mLlm->is_stop(token);
    writeToken(token, stop);
    return stop;
}

void Generation::writeToken(int token, bool stop) {
    mContext->current_token = token;
    mLlm->updateContext(0, 1);
    const auto text = stop ? mContext->end_with : mLlm->tokenizer_decode(token);
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        mContext->history_tokens.push_back(token);
        mContext->output_tokens.push_back(token);
        if (!stop) {
            mContext->generate_str += text;
        }
    }
    if (mContext->os) {
        *mContext->os << text << std::flush;
    }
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
        const int token = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);
#ifdef DUMP_PROFILE_INFO
        ar_sample_us += _t_sample.durationInUs();
#endif
        MNN::Timer _t;
        if (emitToken(token)) {
            break;
        }
        // Compute Next Logits
#ifdef DUMP_PROFILE_INFO
        MNN::Timer _t_fwd;
#endif
        auto outputs = mLlm->forwardVec({token});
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
VARP Generation::draftEmbedding(const std::vector<int>& ids) {
    if (!mLlm->mNgramEmbedding) {
        return mLlm->embedding(ids);
    }
    // Draft models consume only token embeddings and must not advance the target's history.
    ExecutorScope scope(mLlm->mExecutor);
    return mLlm->tokenEmbedding(ids);
}

VARPS Generation::forwardDraft(const std::shared_ptr<Module>& module, const VARPS& inputs) {
    auto* context = moduleContext(module);
    auto* sequence = context ? context->get<SequenceStatePolicy>() : nullptr;
    if (!sequence || sequence->busy()) {
        return {};
    }
    // MTP and Eagle both put token embeddings first, with sequence length on axis zero.
    const auto* info = !inputs.empty() && inputs.front().get() ? inputs.front()->getInfo() : nullptr;
    if (!info || info->dim.empty()) {
        return {};
    }
    sequence->setAppend(info->dim[0]);
    StepScope scope;
    if (sequence->prepare(scope) != SequenceStateError::None || !scope.beginExecution()) {
        return {};
    }
    auto outputs = module->onForward(inputs);
    for (const auto& output : outputs) {
        if (!output.get() || !output->getInfo()) {
            return {};
        }
    }
    if (outputs.empty() || !scope.commit()) {
        return {};
    }
    return outputs;
}

// Verification runs on the target model and may later discard a rejected suffix.
VARPS Generation::verifyDraft(const std::vector<int>& ids, int blockLength) {
    if (!mLlm->mModule) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    auto& verifyLength = mLlm->mModuleContext->get<RecurrentStatePolicy>()->verifyLength;
    struct RestoreLength {
        int& length;
        int saved;
        ~RestoreLength() { length = saved; }
    } restore{verifyLength, verifyLength};
    verifyLength = blockLength;
    if (!mLlm->mNgramEmbedding) {
        return mLlm->forwardVec(ids);
    }
    ExecutorScope scope(mLlm->mExecutor);
    auto state = mLlm->mPleConvState;
    const auto* info = state.get() ? state->getInfo() : nullptr;
    if (!info || info->dim.size() < 3 || info->dim[1] <= 0 || info->dim[2] <= 0) {
        MNN_ERROR("Missing PLE convolution window for draft verification\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    const int window = info->dim[1];
    const int channels = info->dim[2];
    const int length = static_cast<int>(ids.size());
    const int limit = mLlm->mBlockSize > 0 ? std::min(window, mLlm->mBlockSize) : window;
    mPleTokens = mLlm->mPleHistory;
    mPleTokens.insert(mPleTokens.end(), ids.begin(), ids.end());
    mPleFrames.resize(size_t(window + length) * channels);
    ::memcpy(mPleFrames.data(), state->readMap<float>(), info->size * sizeof(float));

    // Each forward exposes only the last window of raw convolution inputs. Keep every
    // new frame so that even a rejection in the first chunk can select its exact window.
    VARPS outputs;
    std::vector<VARPS> chunks;
    int offset = 0;
    while (offset < length) {
        int count = std::min(limit, length - offset);
        if (length <= limit) {
            outputs = mLlm->forwardVec(ids);
        } else {
            std::vector<int> part(ids.begin() + offset, ids.begin() + offset + count);
            if (blockLength > 0) {
                verifyLength = count;
            }
            mLlm->updateContext(offset, 0);
            outputs = mLlm->forwardVec(part);
            mLlm->updateContext(-offset, 0);
            verifyLength = blockLength;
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

void Generation::commitDraft(int verified, int accepted, SequenceStatePolicy::EraseReason reason) {
    MNN_ASSERT(accepted >= 0 && accepted <= verified);
    if (verified > 0) {
        if (!mLlm->mModule) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        mLlm->mModuleContext->get<SequenceStatePolicy>()->setEraseTail(verified - accepted, reason);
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

void Generation::generateDrafts(GenerationParams& param, const Propose& propose) {
    int remaining = param.max_new_tokens;
    int accepted = 0;
    int next = -1;
    while (remaining > 0 && mContext->status == LlmStatus::RUNNING) {
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            return;
        }
        MNN::Timer timer;
        if (next < 0) {
            next = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);
        }
        if (next < 0) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        if (mLlm->is_stop(next)) {
            writeToken(next, true);
            return;
        }
        std::vector<int> drafts{next};
        int limit = std::min(remaining, mLlm->mDraftLength + 1);
        if (mLlm->mBlockSize > 0) {
            limit = std::min(limit, mLlm->mBlockSize);
        }
        if (limit > 1 && !propose(drafts, limit, accepted)) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        writeToken(next, false);
        const int count = static_cast<int>(drafts.size());
        // Defer recurrent writes until the accepted prefix is known for marked blocks.
        auto outputs = verifyDraft(drafts, marksSpecBlock() && count > 1 ? count : 0);
        if (outputs.empty()) {
            return;
        }
        auto logits = outputs[0];
        const auto* info = logits->getInfo();
        const int vocab = info->dim.empty() ? 0 : info->dim.back();
        if (vocab <= 0 || info->size / vocab < count) {
            commitDraft(count, 0);
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        // A mismatch is the next seed. At the budget boundary defer sampling
        // until generate(n) resumes, so even EOS consumes exactly one slot.
        next = -1;
        accepted = 1;
        while (accepted < count) {
            const int token = mLlm->sample(logits, (accepted - 1) * vocab, vocab);
            if (token < 0) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                break;
            }
            if (token != drafts[accepted]) {
                next = token;
                break;
            }
            if (emitToken(token)) {
                break;
            }
            ++accepted;
        }
        commitDraft(count, accepted, SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail);
        mLlm->updateContext(accepted, 0);
        param.validLogitStart = (accepted - 1) * vocab;
        param.validLogitSize = vocab;
        remaining -= accepted;
        mContext->decode_us += timer.durationInUs();
    }
    if (remaining == 0 && mContext->status == LlmStatus::RUNNING) {
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
    }
}
#endif

} // namespace Transformer
} // namespace MNN
