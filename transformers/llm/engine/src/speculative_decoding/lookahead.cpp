//
//  lookahead.cpp
//
//  Created by MNN on 2025/04/09.
//

#include <algorithm>
#include "ngram.hpp"
#include "lookahead.hpp"
#include "generate.hpp"
namespace MNN {
namespace Transformer {

LookaheadGeneration::LookaheadGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    mNgramKeyMaxLen = config->ngram_match_maxlen();
    // 0 keeps meaning "no n-gram drafting"; negative values are treated the same way.
    if (mNgramKeyMaxLen < 0 || mNgramKeyMaxLen > MNN_NGRAM_KEY_MAX) {
        MNN_PRINT("Warning: clamping ngram_match_maxlen %d to [0, %d]\n", mNgramKeyMaxLen, MNN_NGRAM_KEY_MAX);
        mNgramKeyMaxLen = std::max(0, std::min(mNgramKeyMaxLen, MNN_NGRAM_KEY_MAX));
    }
    auto strictness = config->draft_match_strictness();
    mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    if(strictness == "high") {
        mStrictLevel = MatchStrictLevel::HIGH_LEVEL;
    } else if(strictness == "medium") {
        mStrictLevel = MatchStrictLevel::MEDIUM_LEVEL;
    } else if(strictness == "low"){
        mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    } else {
        MNN_PRINT("Warning: draft_match_strictness value set error!, use default param instead\n");
    }

    auto selectRule = config->draft_selection_rule();
    mSelectRule = NgramSelectRule::FreqxLen_RULE;
    if(selectRule == "fcfs") {
        mSelectRule = NgramSelectRule::FCFS_RULE;
    } else if(selectRule == "freqxlen"){
        mSelectRule = NgramSelectRule::FreqxLen_RULE;
    } else {
        MNN_PRINT("Warning: draft_selection_rule value set error!, use default param instead\n");
    }
    mUpdateNgram = config->ngram_update();
}

void LookaheadGeneration::generate(GenerationParams& param) {
    ngram_cache<ngram_value> prompt_ngram_cache;
    ngram_cache<ngram_ordered_value> prompt_ngram_ordered_cache;

    auto update = [&](const std::vector<int>& tokens, int count) {
        if (mSelectRule == NgramSelectRule::FreqxLen_RULE) {
            ngram_cache_update(prompt_ngram_cache, 1, mNgramKeyMaxLen, tokens, count);
        } else {
            ngram_cache_update(prompt_ngram_ordered_cache, 1, mNgramKeyMaxLen, tokens, count);
        }
    };
    // Same bound as generateDrafts(): when no step can carry a draft (e.g. generate(1),
    // draft_predict_length 0 or ngram_match_maxlen 0), skip rebuilding the prompt n-gram index.
    int width = std::min(param.max_new_tokens, mLlm->mDraftLength + 1);
    if (mLlm->mBlockSize > 0) {
        width = std::min(width, mLlm->mBlockSize);
    }
    if (width > 1 && mNgramKeyMaxLen > 0) {
        update(mContext->history_tokens, mContext->history_tokens.size());

        // user provided info to create ngram
        auto prior_prompt_file = mLlm->mConfig->lookup_file();
        std::ifstream file(prior_prompt_file);

        if (file.is_open()) {
            std::stringstream buffer;
            buffer << file.rdbuf();
            std::string user_set_prompt = buffer.str();
            file.close();
            std::vector<int> user_ids = mLlm->tokenizer_encode(user_set_prompt);

            update(user_ids, user_ids.size());
        }
    }
    generateDrafts(param, [&](std::vector<int>& drafts, int limit, int accepted) {
        if (accepted && mUpdateNgram) {
            update(mContext->history_tokens, accepted);
        }
        const auto text = mLlm->tokenizer_decode(drafts.front());
        const bool punctuation = text == "," || text == "." || text == ":" || text == ";" ||
                                 text == "、" || text == "，" || text == "。" || text == "：" || text == "；";
        const auto level = punctuation ? MatchStrictLevel::HIGH_LEVEL : mStrictLevel;
        if (mSelectRule == NgramSelectRule::FreqxLen_RULE) {
            ngram_cache_search(prompt_ngram_cache, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, limit, level);
        } else {
            ngram_cache_search(prompt_ngram_ordered_cache, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, limit, level);
        }
        return true;
    });
}

} // namespace Transformer
} // namespace MNN
