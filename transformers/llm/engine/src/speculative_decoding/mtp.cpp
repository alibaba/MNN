//
//  mtp.cpp
//
//  Created by MNN on 2025/05/09.
//
//

#include "generate.hpp"
#include <algorithm>

using namespace MNN::Express;
namespace MNN {
namespace Transformer {

MtpGeneration::MtpGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    mQwen35 = config->config_.value("qwen35_mtp", false);
    mSerialVerification = config->config_.value("speculative_verify_serial", false);
    mTraceBlocks = config->config_.value("speculative_trace", false);
}

void MtpGeneration::reset() {
    mNextDraft = -1;
    if (mQwen35 && mMtpMeta) {
        mMtpMeta->remove = mMtpMeta->previous;
    }
}
    
bool MtpGeneration::load(Module::Config module_config) {
    mHiddenStateIndex = mLlm->getOutputIndex("hidden_states");
    if (mHiddenStateIndex < 0 || (mQwen35 && mLlm->mDraftLength != 1)) {
        MNN_ERROR("MTP requires hidden_states and a matching number of prediction heads.\n");
        return false;
    }
    if (mQwen35 && mLlm->mConfig->sampler_type() != "greedy") {
        MNN_ERROR("Qwen3.5 MTP currently requires greedy sampling.\n");
        return false;
    }
    mMtpMeta.reset(new KVMeta);
    mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mMtpMeta.get());
    
    mMtpModules.resize(1);
    auto mtp_path = mLlm->mConfig->mtp_model();
    
    std::vector<std::string> inputNames{"input_embed", "hidden_states", "attention_mask", \
        "position_ids", "logits_index"};
    std::vector<std::string> outputNames {"logits"};
    mMtpModules[0].reset(
        mLlm->mConfig->loadModule(inputNames, outputNames, mtp_path, mLlm->mRuntimeManager, &module_config));
    if (mMtpModules[0] == nullptr) {
        mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mLlm->mMeta.get());
        MNN_ERROR("MTP: failed to load mtp model %s\n", mtp_path.c_str());
        return false;
    }
    int verify_length = mLlm->mDraftLength + 1;
    // speculative decode module
    for(int i = 1; i <= verify_length; i++) {
        mMtpModulePool[std::make_pair(i, true)].reset(Module::clone(mMtpModules[0].get()));
    }
    // prefill module
    mMtpModulePool[std::make_pair(mLlm->mPrefillKey, false)] = mMtpModules[0];
    mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mLlm->mMeta.get());
    return true;
}

std::vector<VARP> MtpGeneration::mtpForward(const std::vector<int>& input_ids, VARP hidden_states) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    
    auto input_embeds = draftEmbedding(input_ids);
    if(input_embeds == nullptr) {
        return {};
    }
    auto outputs = mtpForward(input_embeds, hidden_states);
    return outputs;
}
    
std::vector<VARP> MtpGeneration::mtpForward(Express::VARP input_embeds, VARP hidden_states) {
    int seq_len         = input_embeds->getInfo()->dim[0];
    mMtpMeta->add          = seq_len;
    auto attention_mask = mLlm->gen_attention_mask(seq_len);
    VARP position_ids;
    if (mQwen35) {
        const auto& config = mLlm->mConfig;
        const int axes = config->is_mrope() ? config->mrope_axes() : 1;
        position_ids = _Input({axes, seq_len}, NCHW, halide_type_of<int>());
        auto ptr = position_ids->writeMap<int>();
        for (int i = 0; i < axes * seq_len; ++i) {
            ptr[i] = mMtpMeta->previous - mMtpMeta->remove + i % seq_len;
        }
    } else {
        position_ids = mLlm->gen_position_ids(seq_len);
    }

    VARP logitsIndex;
    bool inDecode = mQwen35 ? mMtpMeta->previous > mMtpMeta->remove : mContext->gen_seq_len > 0;
    bool isAllLogists = inDecode ? true : false;
    int seqLenKey = inDecode ? seq_len : mLlm->mPrefillKey;
    auto moduleKey = std::make_pair(seqLenKey, isAllLogists);
    
    if(mMtpModulePool.find(moduleKey) == mMtpModulePool.end()) {
        MNN_PRINT("Warning: mtp module need new clone, cloning now.\n");
        mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mMtpMeta.get());
        mMtpModulePool[moduleKey].reset(Module::clone(mMtpModules[0].get()));
        mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mLlm->mMeta.get());
    }
    
    // The single Qwen3.5 head only proposes from the last committed row.
    if (isAllLogists && !mQwen35) {
        logitsIndex = mLlm->logitsAllIdx;
    } else {
        logitsIndex = mLlm->logitsLastIdx;
    }
    std::vector<Express::VARP> outputs;
    std::vector<Express::VARP> inputs = {input_embeds, hidden_states, attention_mask, \
        position_ids, logitsIndex};
    outputs = mMtpModulePool[moduleKey]->onForward(inputs);
    
    if (!outputs.empty()) {
        mMtpMeta->sync();
    }
    
#if DEBUG_MODE == 3
    {
        std::ofstream outFile("input_embed.txt");
        auto temp = input_embeds->readMap<float>();
        for (size_t i = 0; i < input_embeds->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
    {
        std::ofstream outFile("hidden_states.txt");
        auto temp = hidden_states->readMap<float>();
        for (size_t i = 0; i < hidden_states->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
    {
        std::ofstream outFile("attention_mask.txt");
        auto temp = attention_mask->readMap<float>();
        for (size_t i = 0; i < attention_mask->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
    {
        std::ofstream outFile("position_ids.txt");
        auto temp = position_ids->readMap<int>();
        for (size_t i = 0; i < position_ids->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
#endif
   
    return outputs;
}
    
    
void MtpGeneration::generateQwen35(GenerationParams& param) {
    const int limit = param.max_new_tokens;
    if (limit <= 0) {
        return;
    }
    auto propose = [&](VARP embeddings, VARP features) {
        if (embeddings == nullptr || features == nullptr || features->getInfo()->dim.size() != 3 ||
            features->getInfo()->dim[1] != embeddings->getInfo()->dim[0]) {
            return false;
        }
        auto outputs = mtpForward(embeddings, features);
        if (outputs.empty() || outputs[0] == nullptr || outputs[0]->getInfo()->size <= 0) {
            return false;
        }
        const auto info = outputs[0]->getInfo();
        if (info->dim.empty() || info->size != info->dim.back()) {
            return false;
        }
        auto scores = outputs[0]->readMap<float>();
        if (!scores) {
            return false;
        }
        mNextDraft = std::max_element(scores, scores + info->size) - scores;
        return true;
    };

    int generated = 0;
    if (mNextDraft < 0) {
        if (param.input_embeds == nullptr || param.outputs.size() <= size_t(mHiddenStateIndex)) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        if (!emitToken(mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize))) {
            return;
        }
        ++generated;
        // Pair target hidden[i] with the already known embedding[i+1] exactly once.
        const int length = param.input_embeds->getInfo()->dim[0];
        auto shifted = draftEmbedding({mContext->current_token});
        if (!shifted.get()) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        if (length > 1) {
            auto tail = _Split(param.input_embeds, {1, length - 1}, 0)[1];
            shifted = _Concat({tail, shifted}, 0);
        }
        if (!propose(shifted, param.outputs[mHiddenStateIndex])) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
    }
    while (generated < limit) {
        if (mContext->status == LlmStatus::USER_CANCEL || mContext->status == LlmStatus::INTERNAL_ERROR) {
            return;
        }
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            return;
        }
        MNN::Timer timer;
        const int rows = std::min(2, limit - generated);
        std::vector<int> block{mContext->current_token};
        if (rows > 1) {
            block.push_back(mNextDraft);
        }
        std::vector<int> predictions;
        VARP features;
        bool stop = false;
        if (mSerialVerification) {
            features = verifySerial(block, limit - generated, mHiddenStateIndex, predictions, stop);
        } else {
            mLlm->mMeta->spec_block = rows > 1 ? rows : 0;
            auto outputs = forwardDraft(block);
            mLlm->mMeta->spec_block = 0;
            if (outputs.size() <= size_t(mHiddenStateIndex) || !outputs[mHiddenStateIndex].get() ||
                !outputs[0].get() || outputs[0]->getInfo()->dim.empty() ||
                outputs[0]->getInfo()->size != rows * outputs[0]->getInfo()->dim.back()) {
                if (!outputs.empty()) {
                    commitDraft(rows, 0);
                }
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return;
            }
            const int vocab = outputs[0]->getInfo()->dim.back();
            auto scores = outputs[0]->readMap<float>();
            if (!scores || vocab <= 0) {
                commitDraft(rows, 0);
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return;
            }
            for (int i = 0; i < rows; ++i) {
                auto row = scores + i * vocab;
                predictions.push_back(std::max_element(row, row + vocab) - row);
            }
            const int used = commitBlock(block, predictions, limit - generated, stop);
            commitDraft(rows, used);
            mLlm->updateContext(used, 0);
            predictions.resize(used);
            features = outputs[mHiddenStateIndex];
            if (used == 1 && rows == 2) {
                features = _Split(features, {1, 1}, 1)[0];
            }
        }
        generated += (int)predictions.size();
        if (stop) {
            mContext->decode_us += timer.durationInUs();
            return;
        }
        // Only committed rows enter the MTP cache.
        if (!propose(draftEmbedding(predictions), features)) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        mContext->decode_us += timer.durationInUs();
    }
    mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
}

void MtpGeneration::generate(GenerationParams& param) {
    if (mQwen35) {
        generateQwen35(param);
        return;
    }
    int max_token = param.max_new_tokens;
    VARP input_embeds = param.input_embeds;
    if(input_embeds == nullptr && !param.input_ids.empty()) {
        auto input_ids = param.input_ids;
        std::vector<int> current_ids(input_ids.begin()+1, input_ids.end());
        current_ids.push_back(mContext->current_token);
        input_embeds = draftEmbedding(current_ids);
    }
    VARP prev_hidden_states = param.outputs[mHiddenStateIndex];
    
    // generate first draft
    std::vector<int> mtp_draft(mLlm->mDraftLength);
    {
        mMtpMeta->remove = 0;
        auto cur_embed = draftEmbedding({mContext->current_token});
        auto pre_embeds = _Split(input_embeds, {1, input_embeds->getInfo()->dim[0]-1}, 0);
        auto prefill_embeds = _Concat({pre_embeds[1], cur_embed}, 0);

        auto mtpDraft = mtpForward(prefill_embeds, prev_hidden_states);
        
        auto sample_size = mtpDraft[0]->getInfo()->dim[mtpDraft[0]->getInfo()->dim.size() - 1];
        for(int i = 0; i < mLlm->mDraftLength; i++) {
            auto sample_offset = i * sample_size;
            mtp_draft[i] = mLlm->sample(mtpDraft[0], sample_offset, sample_size);
        }
    }

    bool stop = false;
    int len = 0;
    // speculative total decode token numbers
    int spl_decode = 0;
    // speculative accept token numbers
    int spl_accept = 0;
    // speculative number of times
    int spl_count = 0;

    while (len < max_token) {
        if(mContext->status == LlmStatus::USER_CANCEL || mContext->status == LlmStatus::INTERNAL_ERROR) {
            break;
        }
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            break;
        }
        MNN::Timer _t;
        std::vector<int> drafts;
        drafts.push_back(mContext->current_token);
        
        auto decodeStr = mLlm->tokenizer_decode(mContext->current_token);
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->generate_str += decodeStr;
        }
        if (nullptr != mContext->os) {
            *mContext->os << decodeStr;
            *mContext->os << std::flush;
        }
        // mContext->current_token add to gen_seq_len
        mLlm->updateContext(0, 1);

        {
            drafts.insert(drafts.end(), mtp_draft.begin(), mtp_draft.end());
            mLlm->mMeta->add = drafts.size();

            AUTOTIME;
            // do draft token parallel verify
            auto outputs = forwardDraft(drafts);
            if(outputs.empty()) {
                break;
            }
            auto logits = outputs[0];
            if (logits->getInfo()->size == 0) {
                commitDraft(drafts.size(), 0);
                break;
            }

            // verify draft token whether be accepted
            int i_dft = draftVerify(logits, drafts, stop);
            
            // MTP Draft Generate
            {
                AUTOTIME;
                std::vector<int> currentIds;
                for(int i = 1; i < i_dft; i++) {
                    currentIds.push_back(drafts[i]);
                }
                currentIds.push_back(mContext->current_token);
                auto prev_hidden_states = outputs[mHiddenStateIndex];
                auto mtpDraft = mtpForward(currentIds, prev_hidden_states);
                mMtpMeta->remove         = drafts.size() - i_dft;

                auto sample_size = mtpDraft[0]->getInfo()->dim[mtpDraft[0]->getInfo()->dim.size() - 1];
                
                for(int i = 0; i < mLlm->mDraftLength; i++) {
                    auto sample_offset = (i * mtpDraft[0]->getInfo()->dim[1] + i_dft - 1) * sample_size;
                    mtp_draft[i] = mLlm->sample(mtpDraft[0], sample_offset, sample_size);
                }
                
            }
            len += i_dft;

            // update context state
            mLlm->updateContext(i_dft, i_dft-1);
            
            // count time cost
            mContext->decode_us += _t.durationInUs();

            // add all accept tokens to string
            {
                std::lock_guard<std::mutex> _l(mContext->mutex);
                mContext->history_tokens.insert(mContext->history_tokens.end(), drafts.begin(), drafts.begin() + i_dft);
                mContext->output_tokens.insert(mContext->output_tokens.end(), drafts.begin(), drafts.begin() + i_dft);
            }
            
        #ifdef DUMP_PROFILE_INFO
            spl_decode += drafts.size();
            spl_accept += i_dft;
            spl_count++;
        #endif
            if(stop) {
                {
                    std::lock_guard<std::mutex> _l(mContext->mutex);
                    mContext->history_tokens.push_back(mContext->current_token);
                    mContext->output_tokens.push_back(mContext->current_token);
                }
                mLlm->updateContext(0, 1);
                break;
            }
            if (mLlm->is_stop(mContext->current_token)) {
                {
                    std::lock_guard<std::mutex> _l(mContext->mutex);
                    mContext->history_tokens.push_back(mContext->current_token);
                    mContext->output_tokens.push_back(mContext->current_token);
                }
                mLlm->updateContext(0, 1);
                if (nullptr != mContext->os) {
                    *mContext->os << mContext->end_with << std::flush;
                }
                break;
            }
        }
    }
    if(len >= max_token) {
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
    }
#ifdef DUMP_PROFILE_INFO
    // draft accept rate if adopt speculative decoding
    float spl_accept_rate = 100.0 * spl_accept / spl_decode;
    int verify_length = mLlm->mDraftLength + 1;

    MNN_PRINT("\n============== MTP Decoding Statistics Start ===============\n");
    MNN_PRINT("Average mtp decode accept rate: %.2f%%\n", spl_accept_rate);
    MNN_PRINT("Verify length is: %d\n", verify_length);

    // speculative decoding vs autoregressive decoding cost time rate
    // assume add 10% time with every additional token decoding
    float overhead = 0.2;
    for(int i = 0; i < 3; i++) {
        float spl_cost_rate = 1.0 + (verify_length * overhead);
        // original autoregressive decoding cost times
        float arg_time = spl_accept;
        // speculative decoding cost times
        float spl_time = spl_count * spl_cost_rate;
        // add mtp head cost time, assume mtp need 10% main cost each mtp layer
        spl_time *= spl_cost_rate;
        float speed_up = 1.0 * arg_time / spl_time;
        MNN_PRINT("\nIf assume0: decode each mtp head need %.2f%% of main model cost\n", overhead*100);
        MNN_PRINT("If assume1: decode %d token is %.2f times consumption than single token decoding\n", verify_length, spl_cost_rate);
        MNN_PRINT("Total speed up is around: %.2fx\n", speed_up);
        
        overhead -= 0.05;
    }
    MNN_PRINT("============== MTP Decoding Statistics End =================\n");

#endif
    return;
}

    
} // namespace Transformer
} // namespace MNN
