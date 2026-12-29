//
//  generate.hpp
//
//  Created by MNN on 2025/06/09.
//

#ifndef SPEC_GENERATE_HPP
#define SPEC_GENERATE_HPP

#include <functional>
#include "RuntimeAttr.hpp"
#include "core/StatePolicies.hpp"
#include <MNN/AutoTime.hpp>
#include "llm/llm.hpp"
#include "../llmconfig.hpp"

// Source integrations without CMake keep the full set of decoding strategies.
#ifndef MNN_LLM_SUPPORT_SPECULATIVE_DECODING
#define MNN_LLM_SUPPORT_SPECULATIVE_DECODING 1
#endif

//#define DUMP_PROFILE_INFO

namespace MNN {
namespace Transformer {
struct GenerationParams {
    int max_new_tokens;
    int timeout_ms = -1; // -1 means no timeout
    std::vector<int> input_ids;
    MNN::Express::VARP input_embeds;
    std::vector<MNN::Express::VARP> outputs;
    int validLogitStart = 0;
    int validLogitSize = 0;

    void clearForward() {
        input_embeds = nullptr;
        outputs.clear();
        validLogitStart = validLogitSize = 0;
    }
};

class Generation {
public:
    Generation(Llm* llm, std::shared_ptr<LlmContext> context) {
        mLlm = llm;
        mContext = context;
    };
    virtual ~Generation() = default;
    // Returns false when a module the strategy's generate() depends on failed to
    // load; Llm::load() must then abort instead of entering RUNNING.
    virtual bool load(Express::Module::Config module_config) {
        // do nothing
        return true;
    };
    virtual void generate(GenerationParams& param) = 0;
    // True when the strategy tags its verify forward with RecurrentStatePolicy::verifyLength.
    virtual bool marksSpecBlock() const {
        return false;
    };
    virtual void reset();
    virtual bool requiresFullReplay() const { return false; }
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    // Consume the previous block before the target overwrites its hidden states.
    virtual bool beforeForward(const GenerationParams*, Express::VARP, int) { return true; }
#endif
protected:
    bool emitToken(int token);
    void writeToken(int token, bool stop);
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    Express::VARP draftEmbedding(const std::vector<int>& ids);
    Express::VARPS verifyDraft(const std::vector<int>& ids, int blockLength = 0);
    Express::VARPS forwardDraft(const std::shared_ptr<Express::Module>& module, const Express::VARPS& inputs);
    void commitDraft(int verified, int accepted,
                     SequenceStatePolicy::EraseReason reason = SequenceStatePolicy::EraseReason::Ordinary);
    std::vector<int> mPleTokens;
    std::vector<float> mPleFrames;
    // Append up to limit - 1 candidates to the target's first token.
    using Propose = std::function<bool(std::vector<int>& drafts, int limit, int previousAccepted)>;
    void generateDrafts(GenerationParams& param, const Propose& propose);
#endif
    std::shared_ptr<LlmContext> mContext;
    Llm* mLlm;
};

class ArGeneration: public Generation {
public:
    ArGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config);
    virtual ~ArGeneration() = default;
    virtual void generate(GenerationParams& param);
};

#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
class LookaheadGeneration: public Generation {
public:
    LookaheadGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config);
    virtual ~LookaheadGeneration() = default;
    bool marksSpecBlock() const override { return mLlm->mConfig->expert_offload(); }
    virtual void generate(GenerationParams& param) override;
private:
    int mNgramKeyMaxLen = 4;
    MatchStrictLevel mStrictLevel;
    bool mUpdateNgram = false;
    NgramSelectRule mSelectRule;
};

class MtpGeneration: public Generation {
public:
    MtpGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config);
    virtual ~MtpGeneration() = default;
    virtual bool load(Express::Module::Config module_config) override;
    virtual void generate(GenerationParams& param) override;
    bool marksSpecBlock() const override { return mQwen35; }
    // Draft row i depends on token i+1, including at the edit boundary.
    bool requiresFullReplay() const override { return true; }
    bool beforeForward(const GenerationParams* previous, Express::VARP next, int kept) override;
private:
    bool advance(const GenerationParams& param, Express::VARP next, int end, Express::VARP* logits);
    Express::VARP forwardMtp(Express::VARP shifted, Express::VARP hidden, int start);
    std::shared_ptr<Express::Module> mMtpModule;
    std::vector<std::shared_ptr<Express::Module>> mDecodeModules;
    std::vector<float> mPendingEmbeds, mPendingHidden;
    bool mQwen35 = false;
    bool mTargetOnly = false;
    int mHiddenStateIndex = -1;
};

class EagleGeneration: public Generation {
public:
    EagleGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config);
    virtual ~EagleGeneration() = default;
    virtual bool load(Express::Module::Config module_config) override;
    virtual void generate(GenerationParams& param) override;
private:
    struct DraftInfo {
        std::vector<int> draftTokens;
        std::vector<std::vector<int>> retrieveIndices;
        Express::VARP attentionMask;
        Express::VARP positionIds;
    };
    struct AcceptInfo {
        std::vector<int> sampleTokens;
        std::vector<int> acceptIndices;
        std::vector<int> acceptTokens;
    };
    MNN::Express::VARPS eagleForwardRaw(const MNN::Express::VARPS& inputs);
    DraftInfo topkGenerate(const std::vector<int>& inputIds, MNN::Express::VARP hiddenStates, MNN::Express::VARP inputEmbeds = nullptr);
    Express::VARPS treeDecoding(const DraftInfo& draftInfo, SequenceStatePolicy& sequence);
    AcceptInfo evaluatePosterior(const DraftInfo& drafInfo, Express::VARP logits);
    DraftInfo updateDraft(const AcceptInfo& acceptInfo, Express::VARP hiddenStates);
    void commitAccepted(const AcceptInfo& acceptInfo, int verified, int emitted);
    MNN::Express::VARP getMask(std::vector<std::vector<bool>> mask, int seqLen);
    void setPosition(int position);
    std::string tokenStr(int token);
    std::shared_ptr<Express::Module> mEagleModule, mHiddenProjection;
    MNN::Express::VARP mD2t, mTreePosition;
    int mTopK, mDepth;
    int mEaglePastLen = 0;
};


class DFlashGeneration : public Generation {
public:
    DFlashGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config);
    virtual ~DFlashGeneration() = default;
    virtual bool load(Express::Module::Config module_config) override;
    virtual void generate(GenerationParams& param) override;
    virtual bool marksSpecBlock() const override {
        return true;
    }
    virtual void reset() override;
private:
    // Row-wise argmax, shared by draft sampling and target verify; only the element count is read, so any rank binds.
    // False when the on-device argmax module could not be built: the caller must abort the step.
    bool rowArgmax(MNN::Express::VARP logits, int rows, std::vector<int>& out);

    // --- The verify / accept / emit / rollback half of the speculation step ---
    struct VerifyResult {
        int totalAccepted = 0;                  // verified rows committed this step
        MNN::Express::VARP newHiddenStates;     // target hidden_states, for the context update
    };
    // Target verify + greedy accept + emit + KV rollback for one speculation step.
    VerifyResult verifyAcceptCommit(const std::vector<int>& block_ids, int remaining);

    // --- Draft production and context update ---
    MNN::Express::VARP dflashForward(const std::vector<int>& block_ids);
    // startPos is the draft-local RoPE position of the first new row.
    void appendDraftKv(MNN::Express::VARP newContext, int startPos);
    void ensureKvConcatModule(int kvHeads, int headDim);
    std::vector<int> buildBlock(int currentToken) const;

    std::shared_ptr<MNN::Express::Module> mDFlashModule;   // dflash.mnn (transformer, no lm_head)
    std::shared_ptr<MNN::Express::Module> mFcModule;       // dflash_fc.mnn
    std::shared_ptr<MNN::Express::Module> mLmHeadModule;   // target lm_head subgraph (shared-from-target)
    std::shared_ptr<MNN::Express::Module> mKvMatModule;    // dflash_kvmat.mnn: context rows -> per-layer K/V
    std::shared_ptr<MNN::Express::Module> mKvConcatModule; // one dispatch appending all K/V pairs
    std::shared_ptr<MNN::Express::Module> mArgmaxModule;   // single _ArgMax over [rows, vocab]
    // Draft KV cache, interleaved [K_0, V_0, K_1, V_1, ...], each [1, ctx_len, kv_heads, head_dim].
    std::vector<MNN::Express::VARP> mDraftKv;
    // mDraftKv slot -> mKvMatModule output slot (the kvmat graph declares its own order).
    std::vector<int> mKvMatSlot;
    int mBlockSize;
    int mMaskTokenId;
    int mShiftLabel = 0;   // 1 when the draft head was trained with shift_label
    int mHiddenStateIndex = -1;
#ifdef DUMP_PROFILE_INFO
    int spl_decode = 0, spl_accept = 0, spl_count = 0;
    int64_t phase_sample_us = 0, phase_verify_us = 0, phase_verify_fwd_us = 0, phase_verify_match_us = 0;
    int64_t phase_argmax_us = 0;
#endif
};

#endif

class GenerationStrategyFactory {
public:
    static std::shared_ptr<Generation> create(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config, bool canSpec);
};


} // namespace Transformer
} // namespace MNN
#endif
