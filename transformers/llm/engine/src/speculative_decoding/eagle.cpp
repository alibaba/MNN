//
//  mtp.cpp
//
//  Created by MNN on 2025/05/09.
//
//

#include "generate.hpp"
#include "tokentree.hpp"
#include <numeric>
#include <algorithm>

#define EAGLE_DEBUG 0

using namespace MNN::Express;
namespace MNN {
namespace Transformer {

template <typename T>
static inline VARP _var(std::vector<T> vec, const std::vector<int> &dims) {
    return _Const(vec.data(), dims, NHWC, halide_type_of<T>());
}

EagleGeneration::EagleGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    // do nothing
}

bool EagleGeneration::load(Module::Config module_config) {
    mEagleMeta.reset(new KVMeta);
    mLlm->mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mEagleMeta.get());

    std::vector<std::string> inputNames{"input_embed", "hidden_states", "attention_mask", "position_ids", "logits_index"};
    std::vector<std::string> outputNames {"logits", "out_hidden_states"};
    mEagleModules.resize(2);
    mEagleModules[0].reset(mLlm->mConfig->loadModule(inputNames, outputNames, mLlm->mConfig->eagle_model(),
                                                     mLlm->mRuntimeManager, &module_config));
    if (mEagleModules[0] == nullptr) {
        MNN_ERROR("Eagle: failed to load eagle model %s\n", mLlm->mConfig->eagle_model().c_str());
        return false;
    }
    mEagleModules[1].reset(mLlm->mConfig->loadModule({"fc_hidden"}, {"hidden_states"}, mLlm->mConfig->eagle_fc(),
                                                     mLlm->mRuntimeManager, &module_config));
    if (mEagleModules[1] == nullptr) {
        MNN_ERROR("Eagle: failed to load eagle fc model %s\n", mLlm->mConfig->eagle_fc().c_str());
        return false;
    }

    const auto variables = mLlm->mConfig->loadVariables(mLlm->mConfig->eagle_d2t());
    if (variables.empty()) {
        MNN_ERROR("Eagle: missing d2t resource\n");
        return false;
    }
    mD2t = variables.begin()->second;

    // init
    mTopK = mLlm->mConfig->eagle_topk();
    mDepth = mLlm->mConfig->eagle_depth();
    mTreePosition = _Input({1, mTopK}, NCHW, halide_type_of<int>());
    return true;
}

MNN::Express::VARP EagleGeneration::getMask(std::vector<std::vector<bool>> mask, int seqLen) {
    // A non-square matrix is preceded by `seqLen` committed keys visible to every query.
    MaskRequest req;
    req.type = AttentionMaskType::Tree;
    req.tree = &mask;
    req.rank = 4;
    const int rows = mask.empty() ? 0 : (int)mask.size();
    const int cols = rows == 0 ? 0 : (int)mask[0].size();
    req.visiblePrefix = (rows == cols) ? 0 : seqLen;
    return buildAttentionMask(req, mLlm->mConfig->backend_type());
}

void EagleGeneration::setPosition(int position) {
    auto positionPtr = mTreePosition->writeMap<int>();
    for (int i = 0; i < mTopK; i++) {
        positionPtr[i] = position;
    }
}

std::vector<MNN::Express::VARP> EagleGeneration::eagleForwardRaw(const std::vector<MNN::Express::VARP>& inputs) {
    int seq_len     = inputs[0]->getInfo()->dim[0];
    mEagleMeta->add = seq_len;
#if EAGLE_DEBUG
    printf("pos: "); for (auto i = 0; i < seq_len; i++) printf("%d, ", inputs[3]->readMap<int>()[i]); printf("\n");
#endif
    auto outputs    = mEagleModules[0]->onForward(inputs);
    mEagleMeta->sync();
    return outputs;
}

std::vector<VARP> EagleGeneration::eagleForward(Express::VARP input_embeds, VARP hidden_states, bool all_logits) {
    int seq_len         = input_embeds->getInfo()->dim[0];
    auto attention_mask = mLlm->gen_attention_mask(seq_len);
    auto position_ids = _Input({1, seq_len}, NCHW, halide_type_of<int>());
    for (int i = 0; i < seq_len; i++) {
        position_ids->writeMap<int>()[i] = mEaglePastLen + i;
    }
    auto logits_index = all_logits ? mLlm->logitsAllIdx : mLlm->logitsLastIdx;
    std::vector<Express::VARP> inputs = {input_embeds, hidden_states, attention_mask, position_ids, logits_index};
    return eagleForwardRaw(inputs);
}

std::vector<VARP> EagleGeneration::eagleForward(const std::vector<int>& input_ids, VARP hidden_states, bool all_logits) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    
    auto input_embeds = draftEmbedding(input_ids);
    if(input_embeds == nullptr) {
        return {};
    }
    auto outputs = eagleForward(input_embeds, hidden_states, all_logits);
    return outputs;
}

EagleGeneration::DraftInfo EagleGeneration::topkGenerate(const std::vector<int>& inputIds, MNN::Express::VARP hiddenStates, MNN::Express::VARP inputEmbeds) {
    auto d2tPtr = mD2t->readMap<int>();
    TokenTree tokenTree(mTopK, d2tPtr);
#if EAGLE_DEBUG
    for (int i = 0; i < inputIds.size(); i++) {
        auto token = inputIds[i];
        printf("# input-%d: %d, %s\n", i, token, tokenStr(token).c_str());
    }
#endif
    int sampleToken = inputIds.back();
    if(inputEmbeds == nullptr) {
        inputEmbeds = draftEmbedding(inputIds);
        if(inputEmbeds == nullptr) {
            // Return empty DraftInfo - will cause generation to stop
            DraftInfo info;
            return info;
        }
    }
    int seqLen       = mEaglePastLen + inputEmbeds->getInfo()->dim[0];
    auto inputHidden = mEagleModules[1]->forward(hiddenStates);
    // first token
    mEagleMeta->remove = mEagleRemove;
    auto outputs      = eagleForward(inputEmbeds, inputHidden);
    mEaglePastLen     = seqLen;
    mEagleRemove      = mTopK * (mDepth - 1);
    auto lastP        = outputs[0];
    auto lastHidden   = outputs[1];
    auto topKV = MNN::Express::_TopKV2(lastP, MNN::Express::_Scalar<int>(mTopK));
    auto scores = topKV[0]->readMap<float>();
    auto indices = topKV[1]->readMap<int>();
#if EAGLE_DEBUG
    for (int i = 0; i < topKV[0]->getInfo()->size; i++) {
        auto token = indices[i];
        token = token + d2tPtr[token];
        printf("# top-%d: %d[%f], %s\n", i, token, scores[i], tokenStr(token).c_str());
    }
#endif
    tokenTree.init(indices, scores);
    inputHidden = MNN::Express::_Tile(lastHidden, _var<int>({1, mTopK, 1}, {3}));
    for (int d = 0; d < mDepth - 1; d++) {
        setPosition(seqLen + d);
        inputEmbeds   = draftEmbedding(tokenTree.getIds());
        if(inputEmbeds == nullptr) {
            // Return empty DraftInfo - will cause generation to stop
            DraftInfo info;
            return info;
        }
        auto attentionMask = getMask(tokenTree.getMask(), seqLen);
        mEagleMeta->remove = 0;
        outputs = eagleForwardRaw({inputEmbeds, inputHidden, attentionMask, mTreePosition, mLlm->logitsAllIdx});
        lastP   = outputs[0];
        inputHidden  = outputs[1];
        auto topKV   = MNN::Express::_TopKV2(lastP, MNN::Express::_Scalar<int>(mTopK));
        auto scores  = topKV[0]->readMap<float>();
        auto indices = topKV[1]->readMap<int>();
        tokenTree.grow(indices, scores);
    }
    auto output = tokenTree.finalize(sampleToken, mLlm->mDraftLength);
#if EAGLE_DEBUG
    {
        std::cout << tokenTree.toString([&](int token){
            return mLlm->tokenizer_decode(token);
        });
        printf("draftTokens: \n");
        for (auto token : output.draftTokens) {
            printf("%d: %s\n", token, tokenStr(token).c_str());
        }
        printf("positionIds: ");
        for (auto id : output.positionIds) {
            printf("%d, ", id);
        }
        printf("\nattentionMask: \n");
        for (auto mask : output.attentionMask) {
            for (auto m : mask) {
                printf("%d, ", (bool)m);
            }
            printf("\n");
        }
        printf("retrieveIndices: \n");
        for (auto vec : output.retrieveIndices) {
            for (auto i : vec) {
                printf("%d, ", i);
            }
            printf(" : ");
            for (auto i : vec) {
                printf("%d, ", output.draftTokens[i]);
            }
            printf(" : ");
            for (auto i : vec) {
                printf("%s, ", tokenStr(output.draftTokens[i]).c_str());
            }
            printf("\n");
        }
    }
#endif
    int inputLen = output.draftTokens.size();
    DraftInfo info;
    if (mLlm->mNgramEmbedding) {
        // A causal convolution cannot consume siblings as adjacent tokens.
        auto& paths = output.retrieveIndices;
        if (!paths.empty()) {
            auto path = std::max_element(paths.begin(), paths.end(), [](const std::vector<int>& a,
                                                                       const std::vector<int>& b) {
                return a.size() < b.size();
            });
            for (int index : *path) {
                info.draftTokens.push_back(output.draftTokens[index]);
            }
        } else {
            info.draftTokens.push_back(sampleToken);
        }
        info.retrieveIndices.emplace_back(info.draftTokens.size());
        std::iota(info.retrieveIndices.front().begin(), info.retrieveIndices.front().end(), 0);
        return info;
    }
    info.draftTokens = std::move(output.draftTokens);
    info.retrieveIndices = std::move(output.retrieveIndices);
    // Square tree mask: the accepted draft is re-verified against itself, so there is no
    // committed-history prefix. Same producer as the draft step's getMask call above.
    info.attentionMask = getMask(output.attentionMask, 0);
    if (mLlm->mConfig->is_mrope()) {
        info.positionIds = _Input({3, inputLen}, NCHW, halide_type_of<int>());
        for (int i = 0; i < inputLen; i++) {
            int pos = seqLen + output.positionIds[i];
            info.positionIds->writeMap<int>()[i] = pos;
            info.positionIds->writeMap<int>()[inputLen + i] = pos;
            info.positionIds->writeMap<int>()[2 * inputLen + i] = pos;
        }
    } else {
        info.positionIds = _Input({1, inputLen}, NCHW, halide_type_of<int>());
        for (int i = 0; i < inputLen; i++) {
            info.positionIds->writeMap<int>()[i] = seqLen + output.positionIds[i];
        }
    }
    return info;
}

VARPS EagleGeneration::treeDecoding(const EagleGeneration::DraftInfo& drafInfo) {
    if (mLlm->mNgramEmbedding) {
        return forwardDraft(drafInfo.draftTokens);
    }
    auto inputEmbeds   = mLlm->embedding(drafInfo.draftTokens);
    int inputLen = drafInfo.draftTokens.size();
    mLlm->mMeta->add = inputLen;
    auto outputs = mLlm->forwardRaw(inputEmbeds, drafInfo.attentionMask, drafInfo.positionIds);
    return outputs;
}

EagleGeneration::AcceptInfo EagleGeneration::evaluatePosterior(const EagleGeneration::DraftInfo& drafInfo, VARP logits) {
    auto sampleTokens = MNN::Express::_ArgMax(logits, -1);
    std::vector<int> samples(drafInfo.draftTokens.size());
    ::memcpy(samples.data(), sampleTokens->readMap<int>(), samples.size() * sizeof(int));
    std::vector<int> bestCandidate;
    int nextSample = 0;
    for (auto indices : drafInfo.retrieveIndices) {
        std::vector<int> candidate;
        int next = -1;
        for (int i = 0; i < indices.size() - 1; i++) {
            int sampleIdx = indices[i];
            int draftIdx  = indices[i + 1];
            if (samples[sampleIdx] != drafInfo.draftTokens[draftIdx]) {
                break;
            }
            candidate.push_back(sampleIdx);
            next = draftIdx;
        }
        if (candidate.size() > bestCandidate.size()) {
            bestCandidate = candidate;
            nextSample = next;
        }
    }
    bestCandidate.push_back(nextSample);
    std::vector<int> acceptTokens(bestCandidate.size());
    for (int i = 0; i < bestCandidate.size(); i++) {
        acceptTokens[i] = samples[bestCandidate[i]];
    }
#if EAGLE_DEBUG
    printf("samples: ");
    for (int i = 0; i < samples.size(); i++) {
        printf("%d[%s], ", samples[i], tokenStr(samples[i]).c_str());
    }
    printf("\n");
    printf("accepted: ");
    for (int i = 0; i < bestCandidate.size(); i++) {
        printf("%d[%d]: %s, ", bestCandidate[i], samples[bestCandidate[i]], tokenStr(samples[bestCandidate[i]]).c_str());
    }
    printf("\n");
#endif
    AcceptInfo acceptInfo;
    acceptInfo.sampleTokens  = std::move(samples);
    acceptInfo.acceptIndices = std::move(bestCandidate);
    acceptInfo.acceptTokens  = std::move(acceptTokens);
    return acceptInfo;
}

EagleGeneration::DraftInfo EagleGeneration::updateDraft(const AcceptInfo& acceptInfo, VARP hiddenStates) {
    int acceptLen = static_cast<int>(acceptInfo.acceptTokens.size());
    if (!mLlm->mNgramEmbedding) {
        mLlm->updateContext(acceptLen, acceptLen);
        mLlm->mMeta->remove = acceptInfo.sampleTokens.size();
        mLlm->mMeta->n_reserve = acceptLen;
        mLlm->mMeta->reserveHost.resize(acceptLen * 2);
        mLlm->mMeta->reserve = mLlm->mMeta->reserveHost.data();
        for (size_t i = 0; i < acceptLen; i++) {
            mLlm->mMeta->reserve[2 * i] = acceptInfo.acceptIndices[i];
            mLlm->mMeta->reserve[2 * i + 1] = 1;
        }
    }
    auto acceptHiddenState = _GatherV2(hiddenStates, _var<int>(acceptInfo.acceptIndices, {acceptLen}), _Scalar<int>(1));
    return topkGenerate(acceptInfo.acceptTokens, acceptHiddenState);
}

bool EagleGeneration::processTokens(const std::vector<int>& acceptTokens) {
    for (int i = 0; i < acceptTokens.size(); i++) {
        auto token = acceptTokens[i];
        if (mLlm->is_stop(token)) {
            return true;
        }
        if (nullptr != mContext->os) {
            auto tokenStr = mLlm->tokenizer_decode(token);
            *mContext->os << tokenStr << std::flush;
        }
    }
    return false;
}

void EagleGeneration::generate(GenerationParams& param) {
    mEaglePastLen = 0;
    mEagleRemove  = mEagleMeta->previous;
    int64_t treeDecodingTime = 0, eagleGenerateTime = 0;
    MNN::Timer _t;
    VARP inputEmbeds  = param.input_embeds;
    auto inputIds     = param.input_ids;
    auto sampleToken  = mLlm->sample(param.outputs[0]);
    mContext->current_token = sampleToken;
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        mContext->history_tokens.push_back(mContext->current_token);
        mContext->output_tokens.push_back(mContext->current_token);
    }
    mLlm->updateContext(0, 1);
    if (nullptr != mContext->os) {
        *mContext->os << mLlm->tokenizer_decode(sampleToken) << std::flush;
    }
    inputIds.push_back(sampleToken);
    VARP hiddenStates = param.outputs[1];
    // push sampleToken to inputEmbeds
    int seqLen      = inputEmbeds->getInfo()->dim[0];
    auto cur_embed  = draftEmbedding({sampleToken});
    auto pre_embeds = _Split(inputEmbeds, {1, seqLen - 1}, 0);
    inputEmbeds     = _Concat({pre_embeds[1], cur_embed}, 0);
    // eagle generate
    MNN::Timer _gt;
    auto draftInfo  = topkGenerate(inputIds, hiddenStates, inputEmbeds);
    eagleGenerateTime += _gt.durationInUs();
    std::vector<int> accpetLens;
    auto newTokens = 0, steps = 0;
    while (true) {
        if(mContext->status == LlmStatus::USER_CANCEL || mContext->status == LlmStatus::INTERNAL_ERROR) {
            break;
        }
        if (param.timeout_ms > 0 && (mContext->prefill_us + _t.durationInUs()) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            break;
        }
        steps++;
        MNN::Timer _dt;
        auto decodingInfo = treeDecoding(draftInfo);
        for (auto o : decodingInfo) {
            if(nullptr == o->readMap<float>()) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                break;
            }
        }
        if(decodingInfo.empty()) {
            break;
        }
        
        treeDecodingTime += _dt.durationInUs();
        auto acceptInfo = evaluatePosterior(draftInfo, decodingInfo[0]);
        if (mLlm->mNgramEmbedding) {
            int accepted = static_cast<int>(acceptInfo.acceptIndices.size());
            commitDraft(draftInfo.draftTokens.size(), accepted);
            mLlm->updateContext(accepted, accepted);
        }
        newTokens += acceptInfo.acceptTokens.size();
        accpetLens.push_back(acceptInfo.acceptTokens.size());
        {
            mContext->current_token = acceptInfo.acceptTokens.back();
            std::lock_guard<std::mutex> _l(mContext->mutex);
            for (auto token : acceptInfo.acceptTokens) {
                mContext->history_tokens.push_back(token);
                mContext->output_tokens.push_back(token);
            }
        }
        bool stop = processTokens(acceptInfo.acceptTokens);
        if (stop || newTokens >= param.max_new_tokens) {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->output_tokens.push_back(steps);
            break;
        }
        MNN::Timer _gt;
        draftInfo = updateDraft(acceptInfo, decodingInfo[1]);
        eagleGenerateTime += _gt.durationInUs();
    }
    mContext->decode_us += _t.durationInUs();
    if(newTokens >= param.max_new_tokens) {
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
    }
#if EAGLE_DEBUG
    printf("\n### Tree Decoding Time: %f s, Eagle Generate Time: %f s\n", (float)treeDecodingTime / 1000000.0, (float)eagleGenerateTime / 1000000.0);
    printf("\n### Tree Decoding Avg Time: %f ms, steps: %d\n", (float)treeDecodingTime / 1000.0 / steps, steps);
    printf("\n### Compression Ratio: %f\n", (float)newTokens / steps);
    for (auto acceptLen : accpetLens) {
        printf("%d, ", acceptLen);
    }
    printf("\n");
#endif
    return;
}

std::string EagleGeneration::tokenStr(int token) {
    auto str = mLlm->tokenizer_decode(token);
    std::string::size_type pos = 0;
    while ((pos = str.find('\n', pos)) != std::string::npos) {
        str.replace(pos, 1, "\\n");
        pos += 2;
    }
    return str;
}

} // namespace Transformer
} // namespace MNN
