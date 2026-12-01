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

    return i_dft;
}
#endif



} // namespace Transformer
} // namespace MNN
