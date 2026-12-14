//
//  lookahead.cpp
//
//  Created by MNN on 2025/04/09.
//

#include "ngram.hpp"
#include <algorithm>
#include "lookahead.hpp"
#include "generate.hpp"

//#define DUMP_PROFILE_INFO

using namespace MNN::Express;
namespace MNN {
namespace Transformer {

LookaheadGeneration::LookaheadGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    mNgramKeyMaxLen = config->ngram_match_maxlen();
    if (mNgramKeyMaxLen < 1 || mNgramKeyMaxLen > MNN_NGRAM_KEY_MAX) {
        MNN_PRINT("Warning: clamping ngram_match_maxlen to [1, %d]\n", MNN_NGRAM_KEY_MAX);
        mNgramKeyMaxLen = std::max(1, std::min(mNgramKeyMaxLen, MNN_NGRAM_KEY_MAX));
    }
    auto strictness = config->draft_match_strictness();
    mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    if (strictness == "high") {
        mStrictLevel = MatchStrictLevel::HIGH_LEVEL;
    } else if (strictness == "medium") {
        mStrictLevel = MatchStrictLevel::MEDIUM_LEVEL;
    } else if (strictness == "low") {
        mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    } else {
        MNN_PRINT("Warning: draft_match_strictness value set error!, use default param instead\n");
    }

    auto selectRule = config->draft_selection_rule();
    mSelectRule = NgramSelectRule::FreqxLen_RULE;
    if (selectRule == "fcfs") {
        mSelectRule = NgramSelectRule::FCFS_RULE;
    } else if (selectRule == "freqxlen") {
        mSelectRule = NgramSelectRule::FreqxLen_RULE;
    } else {
        MNN_PRINT("Warning: draft_selection_rule value set error!, use default param instead\n");
    }
    mUpdateNgram = config->ngram_update();
}

void LookaheadGeneration::generate(GenerationParams& param) {
    const int limit = param.max_new_tokens;
    auto interrupted = [&]() {
        return mContext->status == LlmStatus::USER_CANCEL ||
               mContext->status == LlmStatus::INTERNAL_ERROR ||
               mContext->status == LlmStatus::TIMEOUT;
    };
    if (limit <= 0 || interrupted()) {
        return;
    }
    // An oversized draft can never fit the remaining output budget.
    const int width = (mLlm->mDraftLength > 0 && mLlm->mDraftLength < limit) ? (mLlm->mDraftLength + 1) : 1;
    const bool freq = (mSelectRule == NgramSelectRule::FreqxLen_RULE);
    int len = 0;
#ifdef DUMP_PROFILE_INFO
    int spl_decode = 0;
    int spl_accept = 0;
    int arg_count = 0;
    int spl_count = 0;
#endif
    ngram_cache<ngram_value> counts;
    ngram_cache<ngram_ordered_value> ordered;
    auto index = [&](const std::vector<int>& ids, int added) {
        if (freq) {
            ngram_cache_update(counts, 1, mNgramKeyMaxLen, ids, added);
        } else {
            ngram_cache_update(ordered, 1, mNgramKeyMaxLen, ids, added);
        }
    };
    // Avoid rebuilding the prompt n-gram index on single-step generate(1) calls.
    const bool canBatch = width > 1 && width <= limit && (mLlm->mBlockSize == 0 || width <= mLlm->mBlockSize);
    if (canBatch) {
        index(mContext->history_tokens, mContext->history_tokens.size());
        const auto path = mLlm->mConfig->lookup_file();
        if (!path.empty() && path.back() != '/' && path.back() != '\\') {
            std::ifstream file(path);
            if (file) {
                std::stringstream buffer;
                buffer << file.rdbuf();
                const auto ids = mLlm->tokenizer_encode(buffer.str());
                index(ids, ids.size());
            }
        }
    }

    // Single commit path for current tokens, accepted drafts, and stop IDs.
    // Release the context mutex before writing to the user stream.
    auto emit = [&](int token, const std::string& text, bool eos) {
        {
            std::lock_guard<std::mutex> lock(mContext->mutex);
            mContext->history_tokens.push_back(token);
            mContext->output_tokens.push_back(token);
            if (!eos) {
                mContext->generate_str += text;
            }
        }
        mLlm->updateContext(0, 1);
        ++len;
        if (mContext->os) {
            *mContext->os << (eos ? mContext->end_with : text) << std::flush;
        }
    };

    // Both prefill and resumed calls may index into a multi-row logits tensor.
    if (param.outputs.empty() || !param.outputs[0].get()) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return;
    }
    mContext->current_token = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);

    std::vector<int> drafts;
    if (canBatch) {
        drafts.reserve(width);
    }
    while (len < limit && !interrupted()) {
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            break;
        }
        MNN::Timer timer;
        const int current = mContext->current_token;
        if (current < 0) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        if (mLlm->is_stop(current)) {
            if (!interrupted()) {
                emit(current, "", true);
            }
            break;
        }
        const auto text = mLlm->tokenizer_decode(current);
        drafts.clear();
        drafts.push_back(current);
        if (canBatch && limit - len >= width) {
            const bool punctuation = text == "," || text == "." || text == ":" || text == ";" ||
                text == "、" || text == "，" || text == "。" || text == "：" || text == "；";
            const auto level = punctuation ? MatchStrictLevel::HIGH_LEVEL : mStrictLevel;
            if (freq) {
                ngram_cache_search(counts, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, width, level);
            } else {
                ngram_cache_search(ordered, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, width, level);
            }
        }
        const int valid = static_cast<int>(drafts.size());
        if (valid > 1) {
            drafts.resize(width, 0);
        }
        const int sent = static_cast<int>(drafts.size());
        emit(current, text, false);
        if (interrupted()) {
            break;
        }

        AUTOTIME;
        auto outputs = mLlm->forwardVec(drafts);
        if (outputs.empty() || !outputs[0].get() || !outputs[0]->getInfo() ||
            outputs[0]->getInfo()->dim.empty()) {
            if (!interrupted()) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
            }
            break;
        }
        auto logits = outputs[0];
        const auto info = logits->getInfo();
        const int vocab = info->dim.back();
        // chunk_limits may append padding rows after the actual verification block.
        const int totalSize = static_cast<int>(info->size);
        const int endRow = param.validLogitSize ? param.validLogitStart + param.validLogitSize : totalSize;
        if (vocab <= 0 || endRow > totalSize || endRow / vocab < sent || endRow % vocab != 0) {
            mLlm->mMeta->remove = sent;
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }

        int committed = 1;
        bool stop = false;
        while (!interrupted()) {
            const int offset = endRow - (sent - committed + 1) * vocab;
            if (len == limit) {
                // Keep current_token as the last committed token for stoped().
                // The next generate() call will sample this unsampled row once.
                param.validLogitStart = offset;
                param.validLogitSize = vocab;
                break;
            }
            const int next = mLlm->sample(logits, offset, vocab);
            if (interrupted()) {
                break;
            }
            if (next < 0) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                break;
            }
            mContext->current_token = next;
            if (mLlm->is_stop(next)) {
                if (!interrupted()) {
                    emit(next, "", true);
                }
                stop = true;
                break;
            }
            // Never accept padding slots, even if the model predicts token ID 0.
            if (committed == valid || next != drafts[committed]) {
                break;
            }
            ++committed;
            emit(next, mLlm->tokenizer_decode(next), false);
        }

        mLlm->mMeta->remove = sent - committed;
        mLlm->updateContext(committed, 0);
        if (!stop && !interrupted() && mUpdateNgram && canBatch && limit - len >= width) {
            index(mContext->history_tokens, committed);
        }
        mContext->decode_us += timer.durationInUs();
#ifdef DUMP_PROFILE_INFO
        MNN_PRINT("\ndraft num:%d, adopt num:%d\n", sent, committed);
        if (sent > 1) {
            spl_decode += sent;
            spl_accept += committed;
            spl_count++;
        } else {
            arg_count++;
        }
#endif
        if (stop) {
            break;
        }
    }
    if (len == limit && !interrupted() && mContext->status != LlmStatus::NORMAL_FINISHED) {
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
    }
#ifdef DUMP_PROFILE_INFO
    if (spl_count + arg_count > 0) {
        float spl_rate = 100.0f * spl_count / (spl_count + arg_count);
        float spl_accept_rate = spl_decode > 0 ? 100.0f * spl_accept / spl_decode : 0.0f;
        float spl_cost_rate = 1.0f + (width * 0.1f);
        float arg_time = spl_accept + arg_count;
        float spl_time = spl_count * spl_cost_rate + arg_count;
        float speed_up = spl_time > 0.0f ? arg_time / spl_time : 1.0f;
        MNN_PRINT("\n============== Speculative Decoding Statistics Start ===============\n");
        MNN_PRINT("Adopt speculative decode rate: %.2f%%\n", spl_rate);
        MNN_PRINT("Average speculative decode accept rate: %.2f%%\n", spl_accept_rate);
        MNN_PRINT("Verify length is: %d\n", width);
        MNN_PRINT("Assume decode %d token is %.2f times consumption than single token decoding\n", width, spl_cost_rate);
        MNN_PRINT("Total speed up is around: %.2fx\n", speed_up);
        MNN_PRINT("============== Speculative Decoding Statistics End =================\n");
    }
#endif
}

} // namespace Transformer
} // namespace MNN
