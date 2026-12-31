#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <unordered_map>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <MNN/AutoTime.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/MathOp.hpp>
#include <MNN/expr/NeuralNetWorkOp.hpp>

#include "llm/llm.hpp"
#include "sampler.hpp"
#include "llmconfig.hpp"

namespace MNN {
namespace Transformer {

// Fast-math can fold floating-point classification to constants. Inspect IEEE 754
// bits instead so NaNs cannot break the strict weak ordering required by sort.
static constexpr uint32_t kPositiveInfinity = 0x7f800000U;

static inline uint32_t floatBits(const float& value) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559,
                  "Sampler requires IEEE 754 binary32");
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static inline bool isNanBits(const float& value) {
    return (floatBits(value) & 0x7fffffffU) > kPositiveInfinity;
}

static inline bool isFiniteBits(const float& value) {
    return (floatBits(value) & 0x7fffffffU) < kPositiveInfinity;
}

template <typename Compare>
static inline bool compareNaNLast(float a, float b) {
    return !isNanBits(a) && (isNanBits(b) || Compare{}(a, b));
}

// SamplerState methods
void SamplerState::ensureProbs(float temperature) {
    if (!probs.empty() || logits.empty()) {
        return;
    }
    const size_t n = logits.size();
    probs.assign(n, 0.0f);

    bool hasFinite = false;
    size_t posInfCount = 0;
    float maxLogit = std::numeric_limits<float>::lowest();
    size_t bestIdx = 0;
    for (size_t i = 0; i < n; ++i) {
        float v = logits[i];
        if (!isFiniteBits(v)) {
            if (floatBits(v) == kPositiveInfinity) {
                if (posInfCount == 0) {
                    bestIdx = i;
                }
                ++posInfCount;
            }
            continue;
        }
        if (!hasFinite || v > maxLogit) {
            maxLogit = v;
            if (posInfCount == 0) {
                bestIdx = i;
            }
            hasFinite = true;
        }
    }

    // Degenerate temperature (<= 0 or NaN): fall back to one-hot on best token
    // to avoid 1/0 = +Inf producing 0 * Inf = NaN.
    if (isNanBits(temperature) || !(temperature > 0.0f)) {
        probs[bestIdx] = 1.0f;
        return;
    }
    if (!isFiniteBits(temperature) || (!hasFinite && posInfCount == 0)) {
        const float uniform = 1.0f / static_cast<float>(n);
        probs.assign(n, uniform);
        return;
    }
    if (posInfCount > 0) {
        const float invCount = 1.0f / static_cast<float>(posInfCount);
        for (size_t i = 0; i < n; ++i) {
            if (floatBits(logits[i]) == kPositiveInfinity) {
                probs[i] = invCount;
            }
        }
        return;
    }

    float invTemp = 1.0f / temperature;
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float v = logits[i];
        if (!isFiniteBits(v)) {
            continue;
        }
        float p = std::exp((v - maxLogit) * invTemp);
        if (!isFiniteBits(p) || p < 0.0f) {
            p = 0.0f;
        }
        probs[i] = p;
        sum += p;
    }
    if (!isFiniteBits(sum) || !(sum > 0.0f)) {
        const float uniform = 1.0f / static_cast<float>(n);
        probs.assign(n, uniform);
        return;
    }
    float invSum = 1.0f / sum;
    for (auto& p : probs) {
        p *= invSum;
    }
}

void SamplerState::invalidateProbs() {
    probs.clear();
}

// Helper: build index→position map for subset
static std::unordered_map<int, int> buildIndexMap(const SamplerState& state) {
    std::unordered_map<int, int> map;
    if (state.is_subset) {
        map.reserve(state.indices.size());
        for (int i = 0; i < (int)state.indices.size(); ++i) {
            map[state.indices[i]] = i;
        }
    }
    return map;
}

// Exact top-k by value (descending; lower index wins ties) over host logits.
// Threshold-scan: the fast path only compares each 16-wide block's max against
// the running k-th value; sorted insertion happens only for the rare element
// that beats it. The previous Express::_TopKV2 form ran the generic CPU TopKV2
// op at ~350-500us/token (vocab=151936, k=40, M4 Pro) even though the logits
// are already host-resident by sample time; this scan costs ~20-30us.
// Tokens with skip[i] set are left out; fewer than k remain only when n is that small.
// NaN ranks last, as in stepTopK, so the result matches the full-vocab path.
static void topKSubset(const float* x, int n, int k, std::vector<float>& vals, std::vector<int>& idxs,
                       const uint8_t* skip = nullptr) {
    vals.resize(k);
    idxs.resize(k);
    int filled = 0;
    int i = 0;
    for (; i < n && filled < k; ++i) {
        if (skip && skip[i]) {
            continue;
        }
        float v = x[i];
        int j = filled++;
        while (j > 0 && compareNaNLast<std::greater<float>>(v, vals[j - 1])) {
            vals[j] = vals[j - 1];
            idxs[j] = idxs[j - 1];
            --j;
        }
        vals[j] = v;
        idxs[j] = i;
    }
    if (filled < k) {
        vals.resize(filled);
        idxs.resize(filled);
        return;
    }
    float threshold = vals[k - 1];
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        // maxnm ignores NaN lanes, so a NaN cannot hide a larger value in the block.
        float32x4_t m0 = vmaxnmq_f32(vld1q_f32(x + i), vld1q_f32(x + i + 4));
        float32x4_t m1 = vmaxnmq_f32(vld1q_f32(x + i + 8), vld1q_f32(x + i + 12));
        if (!isNanBits(threshold) && vmaxnmvq_f32(vmaxnmq_f32(m0, m1)) <= threshold) {
            continue;
        }
        for (int u = 0; u < 16; ++u) {
            float v = x[i + u];
            if (compareNaNLast<std::greater<float>>(v, threshold) && !(skip && skip[i + u])) {
                int j = k - 1;
                while (j > 0 && compareNaNLast<std::greater<float>>(v, vals[j - 1])) {
                    vals[j] = vals[j - 1];
                    idxs[j] = idxs[j - 1];
                    --j;
                }
                vals[j] = v;
                idxs[j] = i + u;
                threshold = vals[k - 1];
            }
        }
    }
#endif
    for (; i < n; ++i) {
        float v = x[i];
        if (compareNaNLast<std::greater<float>>(v, threshold) && !(skip && skip[i])) {
            int j = k - 1;
            while (j > 0 && compareNaNLast<std::greater<float>>(v, vals[j - 1])) {
                vals[j] = vals[j - 1];
                idxs[j] = idxs[j - 1];
                --j;
            }
            vals[j] = v;
            idxs[j] = i;
            threshold = vals[k - 1];
        }
    }
}

// First history position the penalty applies to; stepPenalty and the penalty prefilter must agree on it.
static int penaltyWindowStart(int historySize, int window) {
    return (window > 0 && historySize > window) ? historySize - window : 0;
}

static bool isTopKSampler(const std::string& name) {
    return name == "topK" || name == "top_k";
}

static bool isTopPSampler(const std::string& name) {
    return name == "topP" || name == "top_p";
}

// SamplerConfig methods
void Sampler::SamplerConfig::configSampler(std::string sampler_type, std::shared_ptr<LlmConfig> llmConfig) {
    if (sampler_type == "greedy") {
        configGreedy(llmConfig);
    } else if (sampler_type == "temperature") {
        configTemperature(llmConfig);
    } else if (isTopKSampler(sampler_type)) {
        configTopK(llmConfig);
    } else if (isTopPSampler(sampler_type)) {
        configTopP(llmConfig);
    } else if (sampler_type == "minP" || sampler_type == "min_p") {
        configMinP(llmConfig);
    } else if (sampler_type == "tfs") {
        configTFS(llmConfig);
    } else if (sampler_type == "typical") {
        configTypical(llmConfig);
    } else if (sampler_type == "penalty") {
        configPenalty(llmConfig);
    } else if (sampler_type == "mixed") {
        configMixed(llmConfig);
    }
}

void Sampler::SamplerConfig::configGreedy(std::shared_ptr<LlmConfig> llmConfig) {
    select_type = "greedy";
}

void Sampler::SamplerConfig::configTemperature(std::shared_ptr<LlmConfig> llmConfig) {
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configTopK(std::shared_ptr<LlmConfig> llmConfig) {
    topK = llmConfig->topK();
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configTopP(std::shared_ptr<LlmConfig> llmConfig) {
    topP = llmConfig->topP();
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configMinP(std::shared_ptr<LlmConfig> llmConfig) {
    minP = llmConfig->minP();
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configTFS(std::shared_ptr<LlmConfig> llmConfig) {
    tfsZ = llmConfig->tfsZ();
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configTypical(std::shared_ptr<LlmConfig> llmConfig) {
    typical = llmConfig->typical();
    temperature = llmConfig->temperature();
    select_type = "temperature";
}

void Sampler::SamplerConfig::configPenalty(std::shared_ptr<LlmConfig> llmConfig) {
    repetition_penalty = llmConfig->repetition_penalty();
    presence_penalty = llmConfig->presence_penalty();
    frequency_penalty = llmConfig->frequency_penalty();
    penalty_window = llmConfig->penalty_window();
    ngram = llmConfig->ngram();
    ngram_factor = llmConfig->ngram_factor();
    sampler = llmConfig->penalty_sampler();
    // The final draw can be "temperature" here and in configMixed, which calls this.
    temperature = llmConfig->temperature();
    select_type = sampler;
}

bool Sampler::SamplerConfig::isPenaltyActive() const {
    // Mirror what stepPenalty actually applies (the "heavier penalty"
    // direction): repetition_penalty scales logits only when > 1 (its apply
    // guard skips <= 1), presence / frequency subtract only when positive, and
    // the n-gram term fires only when ngram_factor > 1. Any other value is a
    // no-op in stepPenalty, so it does not count as active here.
    return repetition_penalty > 1.0f || presence_penalty > 0.0f ||
           frequency_penalty > 0.0f || ngram_factor > 1.0f;
}

void Sampler::SamplerConfig::configMixed(std::shared_ptr<LlmConfig> llmConfig) {
    mixedSamplers = llmConfig->mixed_samplers();
    for (const auto& samplerName : mixedSamplers) {
        configSampler(samplerName, llmConfig);
    }
    // Load penalty fields via configPenalty so the field list lives in one
    // place (adding a new penalty knob later can't drift between here and
    // configPenalty). Its select_type write is recomputed at the end below.
    // logit_bias / banned_tokens are mixed-only, so load them here.
    configPenalty(llmConfig);
    logit_bias = llmConfig->logit_bias();
    banned_tokens = llmConfig->banned_tokens();
    // move penalty to front if present; also auto-enable it when a penalty is
    // configured but "penalty" was left out of mixed_samplers (the default list
    // omits it), so an active penalty takes effect regardless of the list.
    std::vector<std::string> newSamplers;
    bool hasPenalty = false;
    for (const auto& s : mixedSamplers) {
        if (s != "penalty") {
            newSamplers.push_back(s);
        } else {
            hasPenalty = true;
        }
    }
    if (hasPenalty || isPenaltyActive()) {
        newSamplers.insert(newSamplers.begin(), "penalty");
    }
    mixedSamplers = std::move(newSamplers);
    // set select type from last sampler
    if (!mixedSamplers.empty() && mixedSamplers.back() == "greedy") {
        select_type = "greedy";
    } else {
        select_type = "temperature";
    }
}

Sampler* Sampler::createSampler(std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) {
    return new Sampler(context, config);
}

Sampler::Sampler(std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config)
    : mContext(context), mRng(std::random_device{}()) {
    setConfig(config);
}

void Sampler::setConfig(std::shared_ptr<LlmConfig> config) {
    mConfig = SamplerConfig();
    mConfig.max_all_tokens = config->max_all_tokens();
    mConfig.max_new_tokens = config->max_new_tokens();
    mConfig.type = config->sampler_type();
    mDeviceSampleCache.clear();
    mConfig.configSampler(mConfig.type, config);
    mPipeline.clear();
    mTopKPrefilter = false;
    mPenaltyPrefilter = false;
    buildPipeline();
}

void Sampler::setRuntimeManager(std::shared_ptr<Express::Executor::RuntimeManager> runtimeManager) {
    mRuntimeManager = std::move(runtimeManager);
    mDeviceSampleCache.clear();
    mDeviceArgMaxModule.reset();
    mDeviceTopKModule.reset();
    mDeviceTopKValue = 0;
}

bool Sampler::canUseDeviceSampling(Express::VARP logits) const {
    if (nullptr == mRuntimeManager) {
        return false;
    }
    if (nullptr == logits.get() || nullptr == logits->getInfo() || nullptr == logits->getTensor()) {
        return false;
    }
    const auto* info = logits->getInfo();
    if (info->order == Express::NC4HW4 || info->dim.empty()) {
        return false;
    }
    const int lastDim = info->dim.back();
    if (lastDim < 4096 || info->size != lastDim) {
        return false;
    }
    if (logits->getTensor()->deviceId() == 0) {
        return false;
    }
    if (mConfig.type == "greedy") {
        return true;
    }
    return mTopKPrefilter && !mPenaltyPrefilter && mConfig.topK > 0 && mConfig.topK <= 64 &&
           mConfig.topK < lastDim;
}

bool Sampler::runDeviceSampling(Express::VARP logits) {
    const int lastDim = logits->getInfo()->dim.back();
    Express::Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.rearrange = false;
    if (mConfig.type == "greedy") {
        if (nullptr == mDeviceArgMaxModule) {
            auto x = Express::_Input({1, 1, 4096}, Express::NCHW, halide_type_of<float>());
            x->setName("logits");
            auto y = Express::_ArgMax(x, -1);
            y->setName("token");
            auto buf = Express::Variable::save({y});
            mDeviceArgMaxModule.reset(Express::Module::load(
                {"logits"}, {"token"}, (const uint8_t*)buf.data(), buf.size(), mRuntimeManager, &cfg));
            if (nullptr == mDeviceArgMaxModule) {
                return false;
            }
        }
        auto res = mDeviceArgMaxModule->onForward({logits});
        if (res.empty() || nullptr == res[0].get()) {
            return false;
        }
        const int* tokenPtr = res[0]->readMap<int>();
        if (nullptr == tokenPtr) {
            return false;
        }
        mDeviceSampleCache.logitsPtr = logits.get();
        mDeviceSampleCache.isGreedy = true;
        mDeviceSampleCache.token = tokenPtr[0];
        mDeviceSampleCache.vocabSize = lastDim;
        return true;
    }
    const int k = mConfig.topK;
    if (nullptr == mDeviceTopKModule || mDeviceTopKValue != k) {
        mDeviceTopKModule.reset();
        auto x = Express::_Input({1, 1, 4096}, Express::NCHW, halide_type_of<float>());
        x->setName("logits");
        auto kVar = Express::_Scalar<int>(k);
        auto outs = Express::_TopKV2(x, kVar);
        if (outs.size() != 2) {
            return false;
        }
        outs[0]->setName("values");
        outs[1]->setName("indices");
        auto buf = Express::Variable::save(outs);
        mDeviceTopKModule.reset(Express::Module::load(
            {"logits"}, {"values", "indices"}, (const uint8_t*)buf.data(), buf.size(), mRuntimeManager, &cfg));
        if (nullptr == mDeviceTopKModule) {
            return false;
        }
        mDeviceTopKValue = k;
    }
    auto res = mDeviceTopKModule->onForward({logits});
    if (res.size() != 2 || nullptr == res[0].get() || nullptr == res[1].get()) {
        return false;
    }
    const float* vals = res[0]->readMap<float>();
    const int* idxs = res[1]->readMap<int>();
    if (nullptr == vals || nullptr == idxs) {
        return false;
    }
    mDeviceSampleCache.logitsPtr = logits.get();
    mDeviceSampleCache.isGreedy = false;
    mDeviceSampleCache.vocabSize = lastDim;
    mDeviceSampleCache.topValues.assign(vals, vals + k);
    mDeviceSampleCache.topIndices.assign(idxs, idxs + k);
    return true;
}

bool Sampler::prepareDeviceSample(Express::VARP logits) {
    mDeviceSampleCache.clear();
    return canUseDeviceSampling(logits) && runDeviceSampling(logits);
}

SamplerState Sampler::createState(Express::VARP logits) {
    SamplerState state;
    auto ptr = logits->readMap<float>();
    if (nullptr == ptr) {
        MNN_ERROR("[LLM] sampler: logits read failed, backend execution stopped\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return state;
    }
    int lastDim = logits->getInfo()->dim.back();
    state.vocab_size = lastDim;
    state.logits.assign(ptr, ptr + lastDim);
    state.is_subset = false;
    return state;
}

SamplerState Sampler::createState(Express::VARP logits, const std::vector<int>& indices) {
    SamplerState state;
    auto ptr = logits->readMap<float>();
    auto info = logits->getInfo();
    if (!ptr || !info) {
        return state;
    }
    state.vocab_size = info->dim.empty() ? 0 : info->dim.back();
    state.indices.reserve(indices.size());
    state.logits.reserve(indices.size());
    for (int index : indices) {
        if (index < 0 || index >= info->size) {
            continue;
        }
        state.indices.push_back(index);
        state.logits.push_back(ptr[index]);
    }
    state.is_subset = true;
    return state;
}

void Sampler::buildPipeline() {
    auto addStep = [this](const std::string& name) {
        if (name == "penalty") {
            mPipeline.push_back([this](SamplerState& s) { stepPenalty(s); });
        } else if (isTopKSampler(name)) {
            mPipeline.push_back([this](SamplerState& s) { stepTopK(s); });
        } else if (isTopPSampler(name)) {
            mPipeline.push_back([this](SamplerState& s) { stepTopP(s); });
        } else if (name == "minP" || name == "min_p") {
            mPipeline.push_back([this](SamplerState& s) { stepMinP(s); });
        } else if (name == "tfs") {
            mPipeline.push_back([this](SamplerState& s) { stepTfs(s); });
        } else if (name == "typical") {
            mPipeline.push_back([this](SamplerState& s) { stepTypical(s); });
        }
        // greedy/temperature handled by stepSelect
    };

    if (mConfig.type == "mixed") {
        // logit_bias and banned_tokens before other steps
        if (!mConfig.logit_bias.empty()) {
            mPipeline.push_back([this](SamplerState& s) { stepLogitBias(s); });
        }
        if (!mConfig.banned_tokens.empty()) {
            mPipeline.push_back([this](SamplerState& s) { stepBannedTokens(s); });
        }
        for (const auto& name : mConfig.mixedSamplers) {
            addStep(name);
        }
    } else if (mConfig.type == "greedy") {
        // no filtering steps needed
    } else {
        // single sampler type
        addStep(mConfig.type);
    }
    // final select step
    mPipeline.push_back([this](SamplerState& s) { stepSelect(s); });

    // The top-k prefilter is exact only when topK is the first
    // effective filter step: logit_bias / banned_tokens are applied before
    // topK on CPU. A leading penalty step only changes tokens in the penalty
    // window, so sample() adds all of them to the top k of the rest.
    if (mConfig.type == "mixed" && mConfig.topK > 0 && mConfig.logit_bias.empty() &&
        mConfig.banned_tokens.empty()) {
        const auto& ms = mConfig.mixedSamplers;
        if (!ms.empty() && isTopKSampler(ms[0])) {
            mTopKPrefilter = true;
        } else if (ms.size() > 1 && ms[0] == "penalty" && isTopKSampler(ms[1])) {
            mTopKPrefilter = true;
            mPenaltyPrefilter = mConfig.isPenaltyActive();
        }
    }
}

int Sampler::sample(Express::VARP logits) {
    Timer _t;
    if (mDeviceSampleCache.logitsPtr == logits.get() ||
        (canUseDeviceSampling(logits) && runDeviceSampling(logits))) {
        int token = -1;
        if (mDeviceSampleCache.isGreedy) {
            token = mDeviceSampleCache.token;
            mContext->sample_us += _t.durationInUs();
        } else {
            token = sampleFromTopK(mDeviceSampleCache.topValues.data(),
                                   mDeviceSampleCache.topIndices.data(),
                                   (int)mDeviceSampleCache.topIndices.size(),
                                   mDeviceSampleCache.vocabSize);
        }
        mDeviceSampleCache.clear();
        return token;
    }
    mDeviceSampleCache.clear();
    int lastDim = logits->getInfo()->dim.back();
    if (mConfig.type == "greedy") {
        // Direct two-pass first-max on the host-mapped logits. The previous
        // Express::_ArgMax form never actually ran on the GPU: the Llm executor
        // is CPU, so the one-off expr cost ~330us/token in expr-session
        // machinery on M4 Pro while this loop costs ~12us (full token period
        // 10265us -> 9746us, +5.3%; note the sampling interval is excluded from
        // the reported `decode speed`, so only wall clock shows it).
        // Pass 1 is a pure max reduction; pass 2 takes the first index equal to
        // it -- identical tie-break to the classic scalar first-max loop.
        auto ptr = logits->readMap<float>();
        if (nullptr == ptr) {
            // The backend refused the read (e.g. a discarded GPU command
            // buffer): fail the session instead of dereferencing nullptr or
            // sampling garbage.
            MNN_ERROR("[LLM] sampler: logits read failed, backend execution stopped\n");
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return -1;
        }
        float bestV = ptr[0];
#if defined(__aarch64__)
        {
            float32x4_t m0 = vdupq_n_f32(ptr[0]), m1 = m0, m2 = m0, m3 = m0;
            int i = 0;
            for (; i + 16 <= lastDim; i += 16) {
                m0 = vmaxq_f32(m0, vld1q_f32(ptr + i));
                m1 = vmaxq_f32(m1, vld1q_f32(ptr + i + 4));
                m2 = vmaxq_f32(m2, vld1q_f32(ptr + i + 8));
                m3 = vmaxq_f32(m3, vld1q_f32(ptr + i + 12));
            }
            bestV = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            for (; i < lastDim; ++i) {
                bestV = std::max(bestV, ptr[i]);
            }
        }
#else
        for (int i = 1; i < lastDim; ++i) {
            bestV = std::max(bestV, ptr[i]);
        }
#endif
        int best = 0;
        for (int i = 0; i < lastDim; ++i) {
            if (ptr[i] == bestV) {
                best = i;
                break;
            }
        }
        mContext->sample_us += _t.durationInUs();
        return best;
    }
    SamplerState state;
    if (mTopKPrefilter && mConfig.topK < lastDim) {
        // Top-k prefilter: run the remaining pipeline steps on the k-sized
        // subset. Equivalent to the CPU path because topK is the first
        // effective filter step after any penalty.
        auto ptr = logits->readMap<float>();
        if (nullptr != ptr && mPenaltyPrefilter) {
            // The top k after stepPenalty lie in the top k of the unpenalized tokens plus the penalized ones,
            // so stepPenalty and stepTopK run on that set instead of the whole vocabulary.
            const auto& prev = mContext->history_tokens;
            if ((int)mPenaltySkip.size() != lastDim) {
                mPenaltySkip.assign(lastDim, 0);
            }
            mPenalized.clear();
            for (int i = penaltyWindowStart((int)prev.size(), mConfig.penalty_window); i < (int)prev.size(); ++i) {
                int tok = prev[i];
                if (tok >= 0 && tok < lastDim && !mPenaltySkip[tok]) {
                    mPenaltySkip[tok] = 1;
                    mPenalized.push_back(tok);
                }
            }
            topKSubset(ptr, lastDim, mConfig.topK, state.logits, state.indices, mPenaltySkip.data());
            state.logits.reserve(state.logits.size() + mPenalized.size());
            state.indices.reserve(state.indices.size() + mPenalized.size());
            for (int tok : mPenalized) {
                state.logits.push_back(ptr[tok]);
                state.indices.push_back(tok);
                mPenaltySkip[tok] = 0;
            }
            state.is_subset = true;
            state.vocab_size = lastDim;
        } else if (nullptr != ptr) {
            topKSubset(ptr, lastDim, mConfig.topK, state.logits, state.indices);
            state.is_subset = true;
            state.vocab_size = lastDim;
        } else {
            state = createState(logits);
        }
    } else {
        state = createState(logits);
    }
    if (mContext->status == LlmStatus::INTERNAL_ERROR) {
        // createState failed to read logits (backend execution stopped).
        return -1;
    }
    for (auto& step : mPipeline) {
        step(state);
    }
    mContext->sample_us += _t.durationInUs();
    return state.selected_token;
}

int Sampler::sample(Express::VARP logits, const std::vector<int>& indices) {
    Timer _t;
    SamplerState state = createState(logits, indices);
    if (state.logits.empty()) {
        return -1;
    }
    for (auto& step : mPipeline) {
        step(state);
    }
    mContext->sample_us += _t.durationInUs();
    return state.selected_token;
}

int Sampler::sampleFromTopK(const float* values, const int* indices, int k, int vocabSize) {
    Timer _t;
    if (nullptr == values || nullptr == indices || k <= 0) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return -1;
    }
    SamplerState state;
    state.logits.assign(values, values + k);
    state.indices.assign(indices, indices + k);
    state.vocab_size = vocabSize;
    state.is_subset = true;
    for (auto& step : mPipeline) {
        step(state);
    }
    mContext->sample_us += _t.durationInUs();
    return state.selected_token;
}

// --- Step implementations ---

void Sampler::stepPenalty(SamplerState& state) {
    float repPenalty = mConfig.repetition_penalty;
    float presPenalty = mConfig.presence_penalty;
    float freqPenalty = mConfig.frequency_penalty;
    int ngram = mConfig.ngram;
    float ngram_factor = mConfig.ngram_factor;
    bool penalizeNgram = (ngram_factor > 1.0f);
    if (!mConfig.isPenaltyActive()) return;
    repPenalty = std::min(repPenalty, mConfig.max_penalty);

    const std::vector<int>& prev = mContext->history_tokens;
    if (prev.empty()) return;

    int start = penaltyWindowStart((int)prev.size(), mConfig.penalty_window);

    // count occurrences and compute penalty
    std::unordered_map<int, float> penalty_map;
    std::unordered_map<int, int> freq_map;

    // ngram info (reversed order)
    std::vector<int> ngram_info;
    if (penalizeNgram && (int)prev.size() >= ngram) {
        ngram_info.resize(ngram - 1);
        for (int n = 0; n < (int)ngram_info.size(); ++n) {
            ngram_info[n] = prev[prev.size() - 1 - n];
        }
    } else {
        penalizeNgram = false;
    }

    for (int i = start; i < (int)prev.size(); ++i) {
        int tok = prev[i];
        freq_map[tok]++;
        if (penalty_map.count(tok) == 0) {
            penalty_map[tok] = repPenalty;
        }
        if (penalizeNgram) {
            float ngram_penalty = repPenalty;
            for (int j = i - 1; i - j < ngram && j >= 0; --j) {
                int idx = i - j - 1;
                if (prev[j] != ngram_info[idx]) break;
                ngram_penalty *= ngram_factor;
                if (idx == (int)ngram_info.size() - 1) ngram_penalty = mConfig.max_penalty;
            }
            if (ngram_penalty > penalty_map[tok]) penalty_map[tok] = ngram_penalty;
        }
    }

    // build reverse index for subset mode
    auto indexMap = buildIndexMap(state);

    for (auto& kv : penalty_map) {
        int tokenId;
        if (state.is_subset) {
            auto it = indexMap.find(kv.first);
            if (it == indexMap.end()) continue;
            tokenId = it->second;
        } else {
            tokenId = kv.first;
        }
        if (tokenId < 0 || tokenId >= (int)state.logits.size()) continue;
        float& logit = state.logits[tokenId];
        // repetition_penalty: multiplicative
        if (kv.second > 1.0f) {
            logit = (logit >= 0.0f) ? (logit / kv.second) : (logit * kv.second);
        }
        // presence_penalty: additive, applied once per token
        logit -= presPenalty;
        // frequency_penalty: additive, proportional to count
        if (freqPenalty > 0.0f) {
            logit -= freqPenalty * freq_map[kv.first];
        }
    }
    state.invalidateProbs();
}

void Sampler::stepTopK(SamplerState& state) {
    int K = mConfig.topK;
    int size = (int)state.logits.size();
    if (K <= 0 || K >= size) {
        return;
    }

    // Use nth_element for O(n) average
    std::vector<int> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + K, idx.end(),
        [&](int a, int b) { return compareNaNLast<std::greater<float>>(state.logits[a], state.logits[b]); });

    std::vector<int> newIndices(K);
    std::vector<float> newLogits(K);
    for (int i = 0; i < K; ++i) {
        newLogits[i] = state.logits[idx[i]];
        newIndices[i] = state.is_subset ? state.indices[idx[i]] : idx[i];
    }
    state.logits = std::move(newLogits);
    state.indices = std::move(newIndices);
    state.is_subset = true;
    state.invalidateProbs();
}

void Sampler::stepTopP(SamplerState& state) {
    float p = mConfig.topP;
    state.ensureProbs(mConfig.temperature);
    int size = (int)state.probs.size();
    if (size == 0) {
        return;
    }

    // sort by prob descending
    std::vector<int> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
        [&](int a, int b) { return compareNaNLast<std::greater<float>>(state.probs[a], state.probs[b]); });

    std::vector<int> newIndices;
    std::vector<float> newLogits;
    float cumulative = 0.0f;
    for (int i = 0; i < size; ++i) {
        int id = idx[i];
        cumulative += state.probs[id];
        newIndices.push_back(state.is_subset ? state.indices[id] : id);
        newLogits.push_back(state.logits[id]);
        if (cumulative >= p && !newIndices.empty()) break;
    }
    state.logits = std::move(newLogits);
    state.indices = std::move(newIndices);
    state.is_subset = true;
    state.invalidateProbs();
}

void Sampler::stepMinP(SamplerState& state) {
    float p = mConfig.minP;
    state.ensureProbs(mConfig.temperature);
    int size = (int)state.probs.size();
    if (size == 0) {
        return;
    }

    // sort by prob descending
    std::vector<int> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
        [&](int a, int b) { return compareNaNLast<std::greater<float>>(state.probs[a], state.probs[b]); });

    std::vector<int> newIndices;
    std::vector<float> newLogits;
    for (int i = 0; i < size; ++i) {
        int id = idx[i];
        if (state.probs[id] < p && !newIndices.empty()) break;
        newIndices.push_back(state.is_subset ? state.indices[id] : id);
        newLogits.push_back(state.logits[id]);
    }
    state.logits = std::move(newLogits);
    state.indices = std::move(newIndices);
    state.is_subset = true;
    state.invalidateProbs();
}

void Sampler::stepTfs(SamplerState& state) {
    float z = mConfig.tfsZ;
    // z >= 1 means no trimming; the cutoff loop below would still drop the token that completes the sum.
    if (z >= 1.0f) {
        return;
    }
    state.ensureProbs(mConfig.temperature);
    int size = (int)state.probs.size();
    if (size < 3) return;

    // sort by prob descending
    std::vector<int> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
        [&](int a, int b) { return compareNaNLast<std::greater<float>>(state.probs[a], state.probs[b]); });

    // second derivatives
    std::vector<float> derivatives(size - 2);
    for (int i = 0; i < size - 2; ++i) {
        float first = state.probs[idx[i]] - state.probs[idx[i + 1]];
        float second = state.probs[idx[i + 1]] - state.probs[idx[i + 2]];
        derivatives[i] = std::fabs(first - second);
    }
    // normalize
    float sum = 0.0f;
    for (auto d : derivatives) sum += d;
    if (sum > 0.0f) {
        float invSum = 1.0f / sum;
        for (auto& d : derivatives) d *= invSum;
    }

    std::vector<int> newIndices;
    std::vector<float> newLogits;
    float cumulative = 0.0f;
    for (int i = 0; i < size - 2; ++i) {
        cumulative += derivatives[i];
        if (cumulative >= z && !newIndices.empty()) break;
        int id = idx[i];
        newIndices.push_back(state.is_subset ? state.indices[id] : id);
        newLogits.push_back(state.logits[id]);
    }
    if (newIndices.empty()) {
        // keep at least the top token
        int id = idx[0];
        newIndices.push_back(state.is_subset ? state.indices[id] : id);
        newLogits.push_back(state.logits[id]);
    }
    state.logits = std::move(newLogits);
    state.indices = std::move(newIndices);
    state.is_subset = true;
    state.invalidateProbs();
}

void Sampler::stepTypical(SamplerState& state) {
    float p = mConfig.typical;
    // p >= 1 means no trimming.
    if (p >= 1.0f) {
        return;
    }
    state.ensureProbs(mConfig.temperature);
    int size = (int)state.probs.size();
    if (size <= 1) {
        return;
    }

    // entropy
    float entropy = 0.0f;
    for (int i = 0; i < size; ++i) {
        if (state.probs[i] > 0.0f) {
            entropy -= state.probs[i] * std::log(state.probs[i]);
        }
    }

    // distance from entropy for each token
    std::vector<float> distances(size);
    for (int i = 0; i < size; ++i) {
        float prob = state.probs[i];
        if (prob > 0.0f) {
            distances[i] = std::fabs(entropy + std::log(prob));
        } else {
            distances[i] = std::numeric_limits<float>::max();
        }
    }
    std::vector<int> idx(size);
    std::iota(idx.begin(), idx.end(), 0);
    // sort by distance ascending (closest to entropy first)
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return compareNaNLast<std::less<float>>(distances[a], distances[b]);
    });

    std::vector<int> newIndices;
    std::vector<float> newLogits;
    float cumulative = 0.0f;
    for (int i = 0; i < size; ++i) {
        int id = idx[i];
        cumulative += state.probs[id];
        newIndices.push_back(state.is_subset ? state.indices[id] : id);
        newLogits.push_back(state.logits[id]);
        if (cumulative >= p && !newIndices.empty()) break;
    }
    state.logits = std::move(newLogits);
    state.indices = std::move(newIndices);
    state.is_subset = true;
    state.invalidateProbs();
}

void Sampler::stepLogitBias(SamplerState& state) {
    if (mConfig.logit_bias.empty()) return;
    if (state.is_subset) {
        auto indexMap = buildIndexMap(state);
        for (const auto& kv : mConfig.logit_bias) {
            auto it = indexMap.find(kv.first);
            if (it != indexMap.end()) {
                state.logits[it->second] += kv.second;
            }
        }
    } else {
        for (const auto& kv : mConfig.logit_bias) {
            if (kv.first >= 0 && kv.first < (int)state.logits.size()) {
                state.logits[kv.first] += kv.second;
            }
        }
    }
    state.invalidateProbs();
}

void Sampler::stepBannedTokens(SamplerState& state) {
    if (mConfig.banned_tokens.empty()) return;
    const float NEG_INF = -std::numeric_limits<float>::infinity();
    if (state.is_subset) {
        auto indexMap = buildIndexMap(state);
        for (int tok : mConfig.banned_tokens) {
            auto it = indexMap.find(tok);
            if (it != indexMap.end()) {
                state.logits[it->second] = NEG_INF;
            }
        }
    } else {
        for (int tok : mConfig.banned_tokens) {
            if (tok >= 0 && tok < (int)state.logits.size()) {
                state.logits[tok] = NEG_INF;
            }
        }
    }
    state.invalidateProbs();
}

void Sampler::stepSelect(SamplerState& state) {
    if (state.logits.empty()) {
        state.selected_token = -1;
        return;
    }
    if (mConfig.select_type == "greedy") {
        // argmax
        int bestIdx = 0;
        float bestScore = state.logits[0];
        for (int i = 1; i < (int)state.logits.size(); ++i) {
            if (compareNaNLast<std::greater<float>>(state.logits[i], bestScore)) {
                bestScore = state.logits[i];
                bestIdx = i;
            }
        }
        state.selected_token = state.is_subset ? state.indices[bestIdx] : bestIdx;
    } else {
        // temperature random sampling
        state.ensureProbs(mConfig.temperature);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float target = dist(mRng);
        float cumulative = 0.0f;
        int idx = (int)state.probs.size() - 1;
        for (int i = 0; i < (int)state.probs.size(); ++i) {
            cumulative += state.probs[i];
            if (target < cumulative) {
                idx = i;
                break;
            }
        }
        state.selected_token = state.is_subset ? state.indices[idx] : idx;
    }
}

} // Transformer
} // MNN
