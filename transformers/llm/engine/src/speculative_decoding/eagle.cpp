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
    std::vector<std::string> inputNames{"input_embed", "hidden_states", "attention_mask", "position_ids", "logits_index"};
    std::vector<std::string> outputNames {"logits", "out_hidden_states"};
    auto context = makeSequenceContext();
    mEagleModule.reset(mLlm->mConfig->loadModule(inputNames, outputNames, mLlm->mConfig->eagle_model(),
                                                     mLlm->mRuntimeManager, &module_config, "", context));
    if (mEagleModule == nullptr) {
        MNN_ERROR("Eagle: failed to load eagle model %s\n", mLlm->mConfig->eagle_model().c_str());
        return false;
    }
    mHiddenProjection.reset(mLlm->mConfig->loadModule({"fc_hidden"}, {"hidden_states"}, mLlm->mConfig->eagle_fc(),
                                                     mLlm->mRuntimeManager, &module_config, "", context));
    if (mHiddenProjection == nullptr) {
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
#if EAGLE_DEBUG
    int seq_len = inputs[0]->getInfo()->dim[0];
    printf("pos: "); for (auto i = 0; i < seq_len; i++) printf("%d, ", inputs[3]->readMap<int>()[i]); printf("\n");
#endif
    return forwardDraft(mEagleModule, inputs);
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
            mContext->status = LlmStatus::INTERNAL_ERROR;
            DraftInfo info;
            return info;
        }
    }
    const int length = inputEmbeds->getInfo()->dim[0];
    auto inputHidden = mHiddenProjection->forward(hiddenStates);
    auto positions = _Input({1, length}, NCHW, halide_type_of<int>());
    auto pos = positions->writeMap<int>();
    std::iota(pos, pos + length, mEaglePastLen);
    // The draft cache also contains the speculative tree from the previous round.
    auto* draftContext = moduleContext(mEagleModule);
    if (!draftContext) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    auto& sequence = *draftContext->get<SequenceStatePolicy>();
    sequence.setEraseTail(sequence.currentLength - mEaglePastLen);
    auto outputs = eagleForwardRaw({inputEmbeds, inputHidden, mLlm->gen_attention_mask(length), positions,
                                    mLlm->logitsLastIdx});
    if (outputs.size() < 2) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    mEaglePastLen = sequence.currentLength;
    const int seqLen = mEaglePastLen;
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
            mContext->status = LlmStatus::INTERNAL_ERROR;
            DraftInfo info;
            return info;
        }
        auto attentionMask = getMask(tokenTree.getMask(), seqLen);
        outputs = eagleForwardRaw({inputEmbeds, inputHidden, attentionMask, mTreePosition, mLlm->logitsAllIdx});
        if (outputs.size() < 2) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return {};
        }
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

VARPS EagleGeneration::treeDecoding(const EagleGeneration::DraftInfo& drafInfo, SequenceStatePolicy& sequence) {
    if (mLlm->mNgramEmbedding) {
        return verifyDraft(drafInfo.draftTokens);
    }
    auto inputEmbeds   = mLlm->embedding(drafInfo.draftTokens);
    if (inputEmbeds == nullptr) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    int inputLen = drafInfo.draftTokens.size();
    sequence.setAppend(inputLen);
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
    auto acceptHiddenState = _GatherV2(hiddenStates, _var<int>(acceptInfo.acceptIndices, {acceptLen}), _Scalar<int>(1));
    return topkGenerate(acceptInfo.acceptTokens, acceptHiddenState);
}

void EagleGeneration::commitAccepted(const AcceptInfo& acceptInfo, int verified, int emitted) {
    if (emitted <= 0) {
        return;
    }
    // writeToken already counted each emitted token in gen_seq_len; only committed KV rows advance all_seq_len.
    mLlm->updateContext(emitted, 0);
    if (mLlm->mNgramEmbedding) {
        // ngram verification commits a contiguous prefix and rolls back the PLE window to match it.
        commitDraft(verified, emitted, SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail);
        return;
    }
    auto& sequence = *mLlm->mModuleContext->get<SequenceStatePolicy>();
    // Keep rows covering the previously pending token and the first emitted - 1 new tokens. The last
    // emitted token (pending or EOS) is not evaluated into KV by this pass.
    const int tailStart = sequence.currentLength - verified;
    bool contiguous = true;
    for (int i = 0; i < emitted; ++i) {
        if (acceptInfo.acceptIndices[i] != i) {
            contiguous = false;
            break;
        }
    }
    if (contiguous) {
        const int keepEnd = tailStart + emitted;
        if (sequence.currentLength > keepEnd) {
            sequence.erase(keepEnd, sequence.currentLength - keepEnd,
                           SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail);
        }
        return;
    }
    int prevKeep = tailStart;
    for (int i = 0; i < emitted; ++i) {
        const int keepPos = tailStart + acceptInfo.acceptIndices[i];
        if (keepPos > prevKeep) {
            sequence.erase(prevKeep, keepPos - prevKeep);
        }
        prevKeep = keepPos + 1;
    }
    if (sequence.currentLength > prevKeep) {
        sequence.erase(prevKeep, sequence.currentLength - prevKeep);
    }
}

void EagleGeneration::generate(GenerationParams& param) {
    mEaglePastLen = 0;
    int64_t treeDecodingTime = 0, eagleGenerateTime = 0;
    MNN::Timer _t;
    VARP inputEmbeds = param.input_embeds;
    const auto* info = inputEmbeds.get() ? inputEmbeds->getInfo() : nullptr;
    if (!mLlm->mModule || !info || info->dim.empty() || info->dim[0] <= 0 || param.outputs.size() < 2 ||
        !param.outputs[0].get() || !param.outputs[1].get()) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return;
    }
    if (param.max_new_tokens <= 0) {
        if (mContext->status == LlmStatus::RUNNING) {
            mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
        }
        return;
    }
    int remaining = param.max_new_tokens;
    const int sampleToken = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);
    if (emitToken(sampleToken)) {
        mContext->decode_us += _t.durationInUs();
        return;
    }
    --remaining;
    std::vector<int> accpetLens;
    int steps = 0;
    if (remaining > 0) {
        auto inputIds = param.input_ids;
        inputIds.push_back(sampleToken);
        VARP hiddenStates = param.outputs[1];
        // push sampleToken to inputEmbeds
        const int seqLen = info->dim[0];
        auto cur_embed = draftEmbedding({sampleToken});
        if (!cur_embed.get()) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            mContext->decode_us += _t.durationInUs();
            return;
        }
        VARP draftEmbeds = cur_embed;
        if (seqLen > 1) {
            auto pre_embeds = _Split(inputEmbeds, {1, seqLen - 1}, 0);
            draftEmbeds = _Concat({pre_embeds[1], cur_embed}, 0);
        }
        // eagle generate
        MNN::Timer _gt;
        auto draftInfo = topkGenerate(inputIds, hiddenStates, draftEmbeds);
        eagleGenerateTime += _gt.durationInUs();
        while (remaining > 0 && mContext->status == LlmStatus::RUNNING) {
            if (draftInfo.draftTokens.empty()) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                break;
            }
            if (param.timeout_ms > 0 && (mContext->prefill_us + _t.durationInUs()) / 1000 >= param.timeout_ms) {
                mContext->status = LlmStatus::TIMEOUT;
                break;
            }
            steps++;
            MNN::Timer _dt;
            auto decodingInfo = treeDecoding(draftInfo, *mLlm->mModuleContext->get<SequenceStatePolicy>());
            for (auto o : decodingInfo) {
                if (!o.get() || !o->readMap<float>()) {
                    mContext->status = LlmStatus::INTERNAL_ERROR;
                    break;
                }
            }
            if (decodingInfo.size() < 2 || mContext->status == LlmStatus::INTERNAL_ERROR) {
                break;
            }
            treeDecodingTime += _dt.durationInUs();
            auto acceptInfo = evaluatePosterior(draftInfo, decodingInfo[0]);
            // Emit in order so the token budget and EOS stop mid-batch without leaking tokens past EOS.
            int emitted = 0;
            bool stop = false;
            bool failed = false;
            for (auto token : acceptInfo.acceptTokens) {
                if (remaining <= 0) {
                    break;
                }
                const bool tokenStop = emitToken(token);
                if (token < 0) {
                    failed = true;
                    break;
                }
                ++emitted;
                --remaining;
                if (tokenStop) {
                    stop = true;
                    break;
                }
            }
            accpetLens.push_back(emitted);
            commitAccepted(acceptInfo, static_cast<int>(draftInfo.draftTokens.size()), emitted);
            if (failed) {
                break;
            }
            if (stop || remaining <= 0) {
                std::lock_guard<std::mutex> _l(mContext->mutex);
                mContext->output_tokens.push_back(steps);
                break;
            }
            MNN::Timer _gt;
            draftInfo = updateDraft(acceptInfo, decodingInfo[1]);
            eagleGenerateTime += _gt.durationInUs();
        }
    }
    if (remaining == 0 && mContext->status == LlmStatus::RUNNING) {
        if (!mLlm->mNgramEmbedding) {
            // Evaluate the last emitted token like AR so a following generate(1) samples fresh logits.
            // PLE rejects a 1-token step that erases part of history, so PLE keeps it pending and lets
            // the next prefill evaluate it (same deferred tail handling as DFlash).
            auto outputs = mLlm->forwardVec(std::vector<int>{mContext->current_token});
            if (!outputs.empty() && mContext->status == LlmStatus::RUNNING) {
                mLlm->updateContext(1, 0);
            }
        }
        if (mContext->status == LlmStatus::RUNNING) {
            mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
        }
    }
    mContext->decode_us += _t.durationInUs();
#if EAGLE_DEBUG
    int acceptedTotal = 0;
    for (auto acceptLen : accpetLens) {
        acceptedTotal += acceptLen;
    }
    printf("\n### Tree Decoding Time: %f s, Eagle Generate Time: %f s\n", (float)treeDecodingTime / 1000000.0, (float)eagleGenerateTime / 1000000.0);
    printf("\n### Tree Decoding Avg Time: %f ms, steps: %d\n",
           steps > 0 ? (float)treeDecodingTime / 1000.0 / steps : 0.0f, steps);
    printf("\n### Compression Ratio: %f\n", steps > 0 ? (float)acceptedTotal / steps : 0.0f);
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
