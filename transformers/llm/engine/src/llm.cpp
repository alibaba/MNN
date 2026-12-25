//
//  llm.cpp
//
//  Created by MNN on 2023/08/25.
//  ZhaodeWang
//
// #define MNN_OPEN_TIME_TRACE 1

#include <algorithm>
#include <fstream>
#include <limits>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <unordered_set>

#include "RuntimeAttr.hpp"
#include "prompt_cache_utils.hpp"
#include <MNN/AutoTime.hpp>
#include "core/TensorUtils.hpp"
#include "core/Backend.hpp"
#include "core/AttentionCommon.hpp"
#include "core/StatePolicies.hpp"
#include "cpp/ExprDebug.hpp"
#include "llm/llm.hpp"
#include "llmconfig.hpp"
#ifdef MNN_LLM_DELEGATES
#include "../delegates/LlmDelegate.hpp"
#endif
#include "tokenizer/tokenizer.hpp"
#ifdef MNN_LLM_TOKEN_COMPRESS
#include "token_compressor.hpp"
#endif
#include "diskembedding.hpp"
#include "sampler.hpp"
#if MNN_BUILD_LLM_OMNI
#include "omni.hpp"
#endif
#include "speculative_decoding/generate.hpp"
#include "core/MNNFileUtils.h"

// 0: no debug, 1: test op time, 2: print tensor info, 3: print tensor in output
#define DEBUG_MODE 0
//#define DEBUG_IMAGE

namespace MNN {
using namespace Express;
namespace Transformer {
struct PleState {
    std::vector<int> pending;
    size_t consumed = 0;
    const float* next = nullptr;
    float* destination = nullptr;

    // Keep at most one extra window of frames evicted from the convolution.
    // A step longer than the window hides intermediate frames from the runtime.
    std::vector<float> evicted;
    size_t cursor = 0, available = 0;
    bool trackWindow = false;

    void remember(const VARP& conv, size_t length) {
        const size_t rows = conv->getInfo()->dim[1];
        if (!rows || length > rows) {
            available = 0;
            return;
        }
        const size_t width = conv->getInfo()->dim[2];
        evicted.resize(rows * width);
        for (size_t i = 0; i < length; ++i) {
            ::memcpy(evicted.data() + cursor * width, destination + i * width, width * sizeof(float));
            cursor = (cursor + 1) % rows;
        }
        available = std::min(rows, available + length);
    }

    bool rewind(const VARP& conv, size_t count) {
        if (count > available) {
            return false;
        }
        auto data = conv->writeMap<float>();
        if (!data) {
            return false;
        }
        const size_t rows = conv->getInfo()->dim[1], width = conv->getInfo()->dim[2];
        ::memmove(data + count * width, data, (rows - count) * width * sizeof(float));
        for (size_t i = count; i > 0; --i) {
            cursor = (cursor + rows - 1) % rows;
            ::memcpy(data + (i - 1) * width, evicted.data() + cursor * width, width * sizeof(float));
        }
        available -= count;
        return true;
    }
};

inline bool LlmAttentionState::stagePle(Llm& llm, StepScope& scope, const VARPS& outputs, int length) {
    const int index = llm.mPleStateIndex;
    if (index < 0 || size_t(index) >= outputs.size()) {
        return false;
    }
    auto output = outputs[index];
    if (!output.get() || !output->getInfo() || output->getInfo()->size != llm.mPleConvState->getInfo()->size) {
        return false;
    }
    auto next = output->readMap<float>();
    auto destination = llm.mPleConvState->writeMap<float>();
    if (!next || !destination) {
        return false;
    }
    // Publish the convolution and token window together with the KV update.
    ple->next = next;
    ple->destination = destination;
    scope.stage([&llm, length](bool publish) {
        auto& state = *llm.mAttentionStates->ple;
        if (publish) {
            if (state.trackWindow) {
                state.remember(llm.mPleConvState, length);
            }
            ::memmove(state.destination, state.next, llm.mPleConvState->getInfo()->size * sizeof(float));
            auto& history = llm.mPleHistory;
            const size_t count = std::min<size_t>(length, history.size());
            std::move(history.begin() + count, history.end(), history.begin());
            state.consumed += length;
            auto end = state.pending.begin() + state.consumed;
            std::copy(end - count, end, history.end() - count);
        }
        state.next = nullptr;
        state.destination = nullptr;
    });
    return true;
}

// One prompt boundary per model. Dense KV rows stay in place. Only recurrent
// tensors, the PLE window and the outputs needed to resume sampling are copied.
struct HistoryCheckpoint {
    struct Layer {
        std::shared_ptr<SessionState> graph;
        size_t index;
        LinearCheckpoint buffers;
    };
    std::vector<Layer> layers;
    int length = 0;
    VARPS outputs;
    int logitStart = 0;
    int logitSize = 0;
    std::vector<float> pleConv;
    std::vector<int> pleHistory;

    bool transfer(bool restore) {
        std::vector<Backend*> backends;
        for (auto& layer : layers) {
            auto backend = layer.graph->entries[layer.index].backend();
            if (std::find(backends.begin(), backends.end(), backend) == backends.end()) {
                if (backend->onSync(Tensor::MAP_TENSOR_READ, true, nullptr) != NO_ERROR) {
                    return false;
                }
                backends.push_back(backend);
            }
        }
        bool ok = true;
        for (auto& layer : layers) {
            auto& entry = layer.graph->entries[layer.index];
            auto transfer = AttentionStateOps::get(entry).transfer;
            if (!transfer || !transfer(entry.data(), entry.backend(), layer.buffers, restore)) {
                ok = false;
                break;
            }
        }
        for (auto backend : backends) {
            if (backend->onSync(Tensor::MAP_TENSOR_READ, true, nullptr) != NO_ERROR) {
                ok = false;
            }
        }
        return ok;
    }
};

inline size_t LlmAttentionState::restoreCheckpoint(Llm& llm, const ModuleContext& context,
                                                   const std::vector<int>& kept, size_t begin, size_t previous) {
    if (ple && !llm.mPleConvState.get()) {
        return 0;
    }
    auto& saved = checkpoint;
    const size_t boundary = saved && saved->length > 0 && saved->length <= begin ? saved->length : 0;
    // Without saved logits, tail deletion must evaluate the last retained token.
    const size_t windowPrefix = begin == kept.size() ? begin - 1 : begin;
    size_t prefix = boundary;
    if (ple && ple->trackWindow && windowPrefix > boundary &&
        ple->rewind(llm.mPleConvState, previous - windowPrefix)) {
        prefix = windowPrefix;
        auto& history = llm.mPleHistory;
        const size_t n = std::min(prefix, history.size());
        std::fill(history.begin(), history.end() - n, llm.mNgramEmbedding->eosTokenId());
        std::copy(kept.begin() + prefix - n, kept.begin() + prefix, history.end() - n);
    } else {
        if (!boundary || !saved->transfer(true)) {
            return 0;
        }
        if (ple) {
            auto data = llm.mPleConvState->writeMap<float>();
            if (!data || saved->pleConv.size() != llm.mPleConvState->getInfo()->size) {
                return 0;
            }
            std::copy(saved->pleConv.begin(), saved->pleConv.end(), data);
            llm.mPleHistory = saved->pleHistory;
            ple->available = 0;
        }
    }
    // A partial restore must reset every layer before the next forward.
    if (model.hasSparseCache && !rewindSparse(context, static_cast<int>(prefix))) {
        return 0;
    }
    if (prefix == kept.size()) {
        auto& current = *llm.mGenerateParam;
        current.outputs = std::move(saved->outputs);
        current.validLogitStart = saved->logitStart;
        current.validLogitSize = saved->logitSize;
        current.input_embeds = nullptr;
        saved->length = 0;
    }
    return prefix;
}

inline void LlmAttentionState::saveCheckpoint(Llm& llm) {
    if (!llm.mConfig->config_.value("history_checkpoint", false) || !llm.mHistoryTokensAligned) {
        return;
    }
    const auto& plan = *llm.mModuleContext->get<SequenceStatePolicy>();
    if (!llm.mModule || (checkpoint && checkpoint->length == plan.currentLength) ||
        (llm.mInSpec && llm.mConfig->speculative_type() != "dflash") ||
        llm.mPrefixCacheMode || llm.mContext->gen_seq_len != 0 || llm.mContext->all_seq_len <= 0 ||
        llm.mContext->all_seq_len != plan.currentLength || !llm.inspectCacheLayout()) {
        return;
    }
    const auto& current = *llm.mGenerateParam;
    if (!model.supported || !needsReplayOnErase() ||
        !plan.actions().empty() || llm.mModuleContext->get<RecurrentStatePolicy>()->verifyLength || plan.needsRebuild ||
        plan.prefixAction != SequenceStatePolicy::PrefixAction::None || current.outputs.empty()) {
        return;
    }
    auto& saved = checkpoint;
    if (!saved) {
        saved = std::make_shared<HistoryCheckpoint>();
        for (const auto& weak : llm.mModuleContext->sessions) {
            if (auto graph = weak.lock()) {
                for (size_t i = 0; i < graph->entries.size(); ++i) {
                    if (AttentionStateOps::get(graph->entries[i]).transfer) {
                        saved->layers.push_back({graph, i, {}});
                    }
                }
            }
        }
        if (saved->layers.size() != model.recurrentWriters) {
            saved.reset();
            return;
        }
    }
    // Invalidate before overwriting any buffer. Publish only a complete snapshot.
    saved->length = 0;
    // Module outputs may be reused by the next forward. Materializing them
    // also waits for the active clone before the allocating backend copies state.
    saved->outputs = current.outputs;
    saved->logitStart = current.validLogitStart;
    saved->logitSize = current.validLogitSize;
    for (auto& output : saved->outputs) {
        if (!output.get() || !output->readMap<void>()) {
            return;
        }
        output = _Clone(output, true);
        if (!output.get() || !output->readMap<void>()) {
            return;
        }
    }
    if (ple) {
        auto data = llm.mPleConvState.get() ? llm.mPleConvState->readMap<float>() : nullptr;
        if (!data) {
            return;
        }
        saved->pleConv.assign(data, data + llm.mPleConvState->getInfo()->size);
        saved->pleHistory = llm.mPleHistory;
    }
    if (saved->transfer(false)) {
        saved->length = plan.currentLength;
    }
}

inline void LlmAttentionState::decode(Llm& llm, int maxTokens) {
    saveCheckpoint(llm);
    if (llm.mConfig->backend_type() == "opencl") {
        llm.mRuntimeManager->setHint(Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 512);
    }
    llm.mGenerateParam->max_new_tokens = maxTokens;
    llm.mGenerationStrategy->generate(*llm.mGenerateParam);
}

namespace {
class ScopedHistoryTracking {
public:
    explicit ScopedHistoryTracking(bool& tracking) : mTracking(tracking), mPrevious(tracking) { mTracking = true; }
    ~ScopedHistoryTracking() { mTracking = mPrevious; }
private:
    bool& mTracking;
    bool mPrevious;
};
} // namespace

bool LlmResources::Resource::valid() const {
    if (data) {
        return size > 0 && size <= std::numeric_limits<size_t>::max() && path.empty() && !bounded && offset == 0;
    }
    if (path.empty()) {
        return false;
    }
    if (!bounded) {
        return offset == 0 && size == 0;
    }
    return size > 0 && offset <= INT64_MAX && size <= uint64_t(INT64_MAX) - offset;
}

std::string LlmResources::Resource::filePath() const {
    if (!valid() || data) {
        return {};
    }
    return bounded ? FileLoader::fileRegion(path, int64_t(offset), int64_t(size)) : path;
}

Llm* Llm::createLLM(std::shared_ptr<LlmResources> resources) {
    if (!resources) {
        return nullptr;
    }
    std::shared_ptr<LlmConfig> config(new LlmConfig(resources));
    if (!config->config_.is_object()) {
        MNN_ERROR("Invalid resource model configuration.\n");
        return nullptr;
    }
#ifdef MNN_LLM_DELEGATES
    if (!config->delegate().empty()) {
        return createLlmDelegate(config);
    }
#endif
    if (config->is_visual() || config->is_audio() || config->has_talker()) {
#if MNN_BUILD_LLM_OMNI
        return new Omni(config);
#else
        MNN_ERROR("Multimodal model requires MNN_BUILD_LLM_OMNI=ON.\n");
        return nullptr;
#endif
    }
    return new Llm(config);
}

static MNNForwardType backend_type_convert(const std::string& type_str) {
    if (type_str == "cpu")
        return MNN_FORWARD_CPU;
    if (type_str == "metal")
        return MNN_FORWARD_METAL;
    if (type_str == "cuda")
        return MNN_FORWARD_CUDA;
    if (type_str == "opencl")
        return MNN_FORWARD_OPENCL;
    if (type_str == "opengl")
        return MNN_FORWARD_OPENGL;
    if (type_str == "vulkan")
        return MNN_FORWARD_VULKAN;
    if (type_str == "hexagon")
        return MNN_FORWARD_HEXAGON;
    if (type_str == "qnn")
        return MNN_FORWARD_QNN;
    if (type_str == "npu")
        return MNN_FORWARD_NN;
    return MNN_FORWARD_AUTO;
}

template <typename T>
static inline VARP _var(std::vector<T> vec, const std::vector<int> &dims) {
    return _Const(vec.data(), dims, NHWC, halide_type_of<T>());
}
// Redefine MNN_PRINT/MNN_ERROR for Llm member methods to capture log into mContext->log_buffer.
// All code below this point that uses MNN_PRINT/MNN_ERROR must be Llm class member methods.
#ifdef LLM_LOG_TO_STRING
static inline void _llmOrigPrint(const char* msg) {
    MNN_PRINT("%s", msg);
}
static inline void _llmOrigError(const char* msg) {
    MNN_ERROR("%s", msg);
}
#undef MNN_PRINT
#undef MNN_ERROR
#define MNN_PRINT(format, ...)                                       \
    do {                                                             \
        char _log_buf[4096];                                         \
        snprintf(_log_buf, sizeof(_log_buf), format, ##__VA_ARGS__); \
        _llmOrigPrint(_log_buf);                                     \
        mContext->log_buffer += _log_buf;                            \
    } while (0)
#define MNN_ERROR(format, ...)                                       \
    do {                                                             \
        char _log_buf[4096];                                         \
        snprintf(_log_buf, sizeof(_log_buf), format, ##__VA_ARGS__); \
        _llmOrigError(_log_buf);                                     \
        mContext->log_buffer += _log_buf;                            \
    } while (0)
#endif // LLM_LOG_TO_STRING

#if defined(MNN_LLM_PACKAGE_EXT) && MNN_LLM_PACKAGE_EXT
bool openPackageFormat(const std::string& path, std::shared_ptr<LlmResources>& result);
#else
static bool openPackageFormat(const std::string& path, std::shared_ptr<LlmResources>& result) {
    return tryReadLlmPackage(path, result);
}
#endif

bool tryOpenLlmFile(const std::string& path, std::shared_ptr<LlmResources>& result) {
    if (openPackageFormat(path, result)) {
        return true;
    }
    return (has_suffix(path, ".mpack") || has_suffix(path, ".llm") || has_suffix(path, ".mnnllm")) &&
           !MNNDirExist(path.c_str());
}

Llm* Llm::createLLM(const std::string& config_path) {
    std::shared_ptr<LlmResources> resources;
    if (tryOpenLlmFile(config_path, resources)) {
        return createLLM(std::move(resources));
    }
    std::shared_ptr<LlmConfig> config(new LlmConfig(config_path));
    Llm* llm = nullptr;
#ifdef MNN_LLM_DELEGATES
    if (!config->delegate().empty()) {
        return createLlmDelegate(config);
    }
#endif
    if (config->is_visual() || config->is_audio() || config->has_talker()) {
#if MNN_BUILD_LLM_OMNI
        llm = new Omni(config);
#elif defined(LLM_LOG_TO_STRING)
        _llmOrigError("Multimodal model requires MNN_BUILD_LLM_OMNI=ON.\n");
#else
        MNN_ERROR("Multimodal model requires MNN_BUILD_LLM_OMNI=ON.\n");
#endif
    } else {
        llm = new Llm(config);
    }
    return llm;
}
void Llm::destroy(Llm* llm) {
    delete llm;
}

std::string Llm::getLog() {
    std::string log = std::move(mContext->log_buffer);
    return log;
}

std::string Llm::dump_config() {
    return mConfig->config_.dump();
}

void Llm::setChatTemplate() {
    if (!mTokenizer || !mConfig->config_.contains("jinja")) return;
    auto jinja = mConfig->config_["jinja"];

    auto context = ujson::json::object();
    if (jinja.contains("bos") && jinja["bos"].is_string()) {
        context["bos_token"] = jinja["bos"];
    }
    if (jinja.contains("context") && jinja["context"].is_object()) {
        context.merge(jinja["context"]);
    }
    if (mConfig->config_.contains("asr_language")) {
        context["asr_language"] = mConfig->asr_language();
    }

    if (jinja.contains("chat_template")) {
        mTokenizer->set_chat_template(jinja["chat_template"].get<std::string>(), jinja.value("eos", ""),
                                      context.dump());
    } else if (jinja.contains("bos") || jinja.contains("context") || mConfig->config_.contains("asr_language")) {
        mTokenizer->set_chat_template_context(context.dump());
    }
}

bool Llm::set_config(const std::string& content) {
    auto config = ujson::json::parse(content);
    mConfig->config_.merge(config);
    if (!mConfig->config_.value("history_checkpoint", false)) {
        mAttentionStates->checkpoint.reset();
        if (auto ple = mAttentionStates->ple.get()) {
            ple->trackWindow = false;
            ple->available = 0;
            std::vector<float>().swap(ple->evicted);
        }
    }
    if (mSampler) {
        // Applied at the next generate_init, so a running generation keeps its sampling values.
        mSampler->updateConfig(config);
    }
    mConfig->mllm_config_ = mConfig->config_.contains("mllm") ? mConfig->config_["mllm"] : ujson::json();
    setChatTemplate();
    mAsync = mConfig->config_.value("async", true);
    mGenerateParam->timeout_ms = mConfig->timeout_ms();
    mValidBlockSize.clear();
    mBlockSize = mConfig->config_.value("chunk", 0);
    if (mConfig->config_.contains("chunk_limits")) {
        auto size_limit = mConfig->config_["chunk_limits"];
        do {
            if (!size_limit.is_array()) {
                MNN_ERROR("size_limit must be array, eg: [128, 1]\n");
                break;
            }
            for (size_t i = 0; i < size_limit.size(); i++) {
                mValidBlockSize.emplace_back(size_limit[i].get<int>());
            }
            if (mValidBlockSize.size() < 2) {
                MNN_ERROR("size_limit must be array larger than 1, eg: [128, 1]\n");
                mValidBlockSize.clear();
                break;
            }
            std::sort(mValidBlockSize.begin(), mValidBlockSize.end());
            mBlockSize = mValidBlockSize[mValidBlockSize.size()-1];
        } while (false);
    }
    return true;
}

void Llm::setDebugCallback(MNN::TensorCallBackWithInfo&& before, MNN::TensorCallBackWithInfo&& after) {
    if (!mConfig->debugCallbacksEnabled()) {
        MNN_ERROR("Debug callbacks are disabled for this resource provider.\n");
        return;
    }
    mExecutor->setCallBack(std::move(before), std::move(after));
}

bool Llm::generateTTS(const std::string& text, const std::string& language, int max_new_tokens,
                      const std::string& ref_audio) {
    (void)text;
    (void)language;
    (void)max_new_tokens;
    (void)ref_audio;
    MNN_ERROR("[Error]: current model does not support TTS generation\n");
    return false;
}

void Llm::setRuntimeHint(std::shared_ptr<Express::Executor::RuntimeManager> &rtg, bool mllm) {
    rtg->setHint(MNN::Interpreter::INIT_THREAD_NUMBER, 4);

    rtg->setHint(MNN::Interpreter::MEM_ALLOCATOR_TYPE, 0);

    rtg->setHint(MNN::Interpreter::ATTENTION_OPTION, mConfig->attention_mode());
    if (mConfig->use_cached_mmap()) {
        rtg->setHint(MNN::Interpreter::USE_CACHED_MMAP, 1);
    }
    std::string tmpPath = mConfig->tmp_path();
    if (mConfig->diskCacheEnabled() && !tmpPath.empty() && !MNNCreateDir(tmpPath.c_str())) {
        // Everything below only writes into tmpPath, so a missing directory
        // costs the GPU shader cache and the mmap'd weight / KV cache -- a
        // silent per-run recompile, not a failure. Say so once, with the name,
        // because callers derive it programmatically (llm_demo hashes the config
        // path) and cannot be expected to guess it from the error alone.
        MNN_ERROR("Llm: cannot create cache dir '%s' (no write permission?). Continuing without "
                  "disk cache; create the directory yourself to restore it.\n",
                  tmpPath.c_str());
    }
    if (mConfig->kvcache_mmap()) {
        rtg->setExternalPath(tmpPath, MNN::Interpreter::EXTERNAL_PATH_KVCACHE_DIR);
    }
    auto cachePath = mConfig->prefix_cache_path();
    rtg->setExternalPath(cachePath, MNN::Interpreter::EXTERNAL_PATH_PREFIXCACHE_DIR);
    if (mConfig->use_mmap()) {
        rtg->setExternalPath(tmpPath, MNN::Interpreter::EXTERNAL_WEIGHT_DIR);
    }
    // set npu model dir
    rtg->setExternalPath(mConfig->npu_model_dir(), MNN::Interpreter::EXTERNAL_NPU_FILE_DIR);
    rtg->setHint(MNN::Interpreter::DYNAMIC_QUANT_OPTIONS, mConfig->config_.value("dynamic_option", 0));

    if (mConfig->diskCacheEnabled() && backend_type_convert(mConfig->backend_type(mllm)) != 0) { // not cpu
        std::string cacheFilePath = tmpPath.length() != 0 ? tmpPath : ".";
        std::string cacheFileName =
            (mBaseModule != nullptr || mConfig->lora_ != nullptr) ? "/mnn_cachefile_lora.bin" : "/mnn_cachefile.bin";
        rtg->setCache(cacheFilePath + cacheFileName);
    }
    rtg->setHint(MNN::Interpreter::CPU_SME2_NEON_DIVISION_RATIO, mConfig->config_.value("cpu_sme2_neon_division_ratio", 41));
    rtg->setHint(MNN::Interpreter::MMAP_FILE_SIZE, mConfig->mmap_size());
}

void Llm::initRuntime() {
    ScheduleConfig config;
    BackendConfig cpuBackendConfig;
    config.type      = backend_type_convert(mConfig->backend_type());
    config.numThread = mConfig->thread_num();
    if(config.type == 3){
        // opencl need set numThread = 64(buffer mode)
        config.numThread |= 64;
        config.numThread |= 512;
    }
    if (mConfig->power() == "high") {
        cpuBackendConfig.power = BackendConfig::Power_High;
    } else if (mConfig->power() == "low") {
        cpuBackendConfig.power = BackendConfig::Power_Low;
    }
    if (mConfig->memory() == "high") {
        cpuBackendConfig.memory = BackendConfig::Memory_High;
    } else if (mConfig->memory() == "low") {
        cpuBackendConfig.memory = BackendConfig::Memory_Low;
    }
    if (mConfig->precision() == "high") {
        cpuBackendConfig.precision = BackendConfig::Precision_High;
    } else if (mConfig->precision() == "low") {
        cpuBackendConfig.precision = BackendConfig::Precision_Low;
    }
    config.backendConfig = &cpuBackendConfig;

    mRuntimeManager.reset(Executor::RuntimeManager::createRuntimeManager(config));
    if (!mRuntimeManager) {
        return;
    }
    setRuntimeHint(mRuntimeManager);

#if DEBUG_MODE == 1
    mRuntimeManager->setMode(MNN::Interpreter::Session_Debug);
    _initTimeTrace();
#endif
#if DEBUG_MODE == 2
    mRuntimeManager->setMode(MNN::Interpreter::Session_Debug);
    _initTensorStatic();
#endif
#if DEBUG_MODE == 3
    mRuntimeManager->setMode(MNN::Interpreter::Session_Debug);
    _initDebug();
#endif
    // get linear input thresholds and max values
    if (mConfig->debugCallbacksEnabled() && mConfig->config_.value("enable_debug", false)) {
        mRuntimeManager->setMode(MNN::Interpreter::Session_Debug);
    }
}

#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
static bool canSpecDecode(const std::shared_ptr<Express::Module>& module) {
    bool canSpec = false;
    auto info = module ? module->getInfo() : nullptr;
    if (!info) {
        return false;
    }
    // check from mnn model
    for (int i=0; i<info->inputNames.size(); ++i) {
        auto& varInfo = info->inputs[i];
        if(info->inputNames[i] == "logits_index") {
            if (varInfo.dim.size() > 0) {
                canSpec = true;
            }
        }
    }
    return canSpec;
}
#endif

void Llm::setSpeculativeConfig(const ModuleContext& context) {
    mInSpec = false;
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    auto specultive_type = mConfig->speculative_type();
    if(!specultive_type.empty()) {
        if(!canSpecDecode(mModule)) {
            return;
        }
        const bool taggedVerify = specultive_type == "dflash";
        if (!inspectCacheLayout() || !mAttentionStates->canVerify(context, taggedVerify)) {
            MNN_PRINT("State rollback unavailable for speculative verification, using autoregressive decode.\n");
            return;
        }
        if (specultive_type == "dflash") {
            // DFlash verifies a full dflash_block_size block; pool/mask/tuning
            // key off (mDraftLength+1, all_logits), so this must be block-1.
            int block = mConfig->dflash_block_size();
            mDraftLength = block > 1 ? block - 1 : 1;
            if (mConfig->config_.contains("draft_predict_length") &&
                mConfig->draft_predict_length() != mDraftLength) {
                MNN_PRINT("Warning: draft_predict_length is ignored for DFlash; "
                          "verify length is dflash_block_size=%d.\n", block);
            }
        } else {
            mDraftLength = mConfig->draft_predict_length();
        }
        mInSpec = true;
    }
#else
    mInSpec = false;
#endif
}

bool Llm::checkFile(const std::string& path, const char* name) {
    if (!MNNFileExist(path.c_str())) {
        MNN_ERROR("[Error]: %s not found: %s\n", name, path.c_str());
        return false;
    }
    std::ifstream f(path);
    if (!f.is_open()) {
        MNN_ERROR("[Error]: Failed to open %s (permission denied?): %s\n", name, path.c_str());
        return false;
    }
    return true;
}

// Before the first successful load only an append and a prefix request can be pending.
static std::shared_ptr<ModuleContext> pendingModuleContext(const ModuleContext& previous, int layers) {
    auto next = makeSequenceContext(layers);
    const auto& source = *previous.get<SequenceStatePolicy>();
    auto& sequence = *next->get<SequenceStatePolicy>();
    sequence.setActions(source.actions());
    sequence.prefixSessionId = source.prefixSessionId;
    return next;
}

bool Llm::prepareModuleLoad() {
    const auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (sequence.busy()) {
        return false;
    }
    const int layers = mConfig->layer_nums();
    if (!mModule) {
        // set_config() may change the graph configuration between construction and load.
        if (sequence.layerCount != layers || !mModuleContext->sessions.empty()) {
            mModuleContext = pendingModuleContext(*mModuleContext, layers);
        }
        return true;
    }

    // External clones may still own the previous context. Never reset their policies in place.
    clearGenerationHistory();
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        mContext->generate_str.clear();
    }
    mContext->prompt_len = 0;
    mPrefixSaveMode = PrefixSaveMode::Backend;
    mPrefixCacheMode = false;
    mRequiresReset = false;
    mContext->current_token = -1;
    mContext->status = LlmStatus::NOT_LOADED;
    // Executions must release their backends before initRuntime replaces the runtime.
    mGenerationStrategy.reset();
    mModulePool.clear();
    mModule.reset();
    mModuleContext = makeSequenceContext(layers);
    return true;
}

bool Llm::load() {
    // check required files before loading
    std::string tokenizer_path = mConfig->tokenizer_file();
    std::string model_path = mConfig->llm_model();
    std::string weight_path = mConfig->llm_weight();
    auto readable = [&](const std::string& path) {
        const auto r = mConfig->resource(path);
        if (!r.valid() || (!r.data && !FileLoader(r.filePath().c_str(), true).valid())) {
            MNN_ERROR("Cannot read model resource: %s\n", path.c_str());
            return false;
        }
        return true;
    };
    if (!readable(model_path) || !readable(tokenizer_path) || !readable(weight_path) ||
        (mConfig->needsEmbeddingFile() && !readable(mConfig->embedding_file())) ||
        (mConfig->has_ple() && !readable(mConfig->ple_embed_file()))) {
        return false;
    }
    MNN::Express::ExecutorScope s(mExecutor);
    Timer _t;
    if (!prepareModuleLoad()) {
        return false;
    }
    *mAttentionStates = LlmAttentionState();
    mMaskCache.clear();
    mPleInput = nullptr;
    mPleInputs.clear();
    mPleHistory.clear();
    mPleConvState = nullptr;
    mPleEmbedding.reset();
    mNgramEmbedding.reset();
    initRuntime();
    if (!mRuntimeManager) {
        return false;
    }
    // A failed graph may have registered sessions. Only
    // pre-load sequence requests can be carried into the next attempt.
    struct LoadGuard {
        Llm* model;
        ~LoadGuard() {
            if (!model) {
                return;
            }
            model->mGenerationStrategy.reset();
            model->mModulePool.clear();
            model->mModule.reset();
            auto& context = model->mModuleContext;
            const auto& sequence = *context->get<SequenceStatePolicy>();
            context = pendingModuleContext(*context, sequence.layerCount);
            model->mDiskEmbedding.reset();
            model->mInSpec = false;
            model->mContext->status = LlmStatus::NOT_LOADED;
            model->mSampler.reset();
            model->mRuntimeManager.reset();
        }
    } guard{this};
    // init module status
    // 1. load vocab
    mTokenizer.reset(Tokenizer::createTokenizer(mConfig->resource(tokenizer_path)));
    if (mTokenizer == nullptr) {
        MNN_ERROR("[Error]: Failed to load tokenizer from: %s\n", tokenizer_path.c_str());
        return false;
    }
    // 2. load context
    if (!mConfig->resources_) {
        std::ifstream contextFile(mConfig->context_file());
        if (contextFile.is_open()) {
            std::ostringstream contextStream;
            contextStream << contextFile.rdbuf();
            auto contextStr = contextStream.str();
            // check valid json
            auto contextJson = ujson::json::parse(contextStr);
            if (!contextJson.is_null()) {
                std::string config_json = R"({
                    "jinja": {
                        "context": )" + contextStr + R"(
                    }
                })";
                mConfig->config_.merge(ujson::json::parse(config_json));
            }
        }
    }
    mDiskEmbedding.reset(new DiskEmbedding(mConfig));
    if (!mDiskEmbedding->valid()) {
        return false;
    }
    // PLE (Per-Layer Embeddings) for gemma4
    if (mConfig->has_ple()) {
        mPleEmbedding.reset(new DiskEmbedding(mConfig, mConfig->ple_embed_file(), mConfig->ple_embed_dim(), mConfig->ple_quant()));
        if (!mPleEmbedding->valid()) {
            return false;
        }
    }
    // Qwen4 PLE: n-gram rows come from the runtime and the conv state is fed back through the graph.
    mNgramEmbedding.reset();
    if (mConfig->config_.contains("ple_ngram")) {
        if (mConfig->has_ple()) {
            return false;
        }
        mAttentionStates->ple = std::make_shared<PleState>();
        mNgramEmbedding.reset(new NgramEmbedding(mConfig));
        if (!mNgramEmbedding->valid()) {
            return false;
        }
    }
    setChatTemplate();
    mSampler.reset(Sampler::createSampler(mContext, mConfig));
    if (mConfig->backend_type() == "metal") {
        mSampler->setRuntimeManager(mRuntimeManager);
    }
    // 3. load model
    Module::Config module_config;
    if (mConfig->backend_type() == "opencl" || mConfig->backend_type() == "vulkan" ||
        mConfig->backend_type() == "npu" || mConfig->backend_type() == "qnn") {
        module_config.shapeMutable = false;
    } else {
        module_config.shapeMutable = true;
    }
    module_config.rearrange    = true;
    // using base module for lora module
    if (mBaseModule != nullptr) {
        module_config.base = mBaseModule.get();
    }
    // load single model
    std::vector<std::string> inputNames {"input_ids", "attention_mask", "position_ids", "logits_index"};
    std::vector<std::string> outputNames {"logits"};
    if (mConfig->has_talker()) {
        outputNames.emplace_back("talker_embeds");
    }
    bool needHiddenState = mConfig->config_.value("hidden_states", false);
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    const auto specType = mConfig->speculative_type();
    if (specType == "mtp" || (mNgramEmbedding && (specType == "eagle" || specType == "dflash"))) {
        needHiddenState = true;
    }
#endif
    if (needHiddenState) {
        outputNames.emplace_back("hidden_states");
    }

    if (mConfig->has_deepstack()) {
        inputNames.emplace_back("deepstack_embeds");
    }
    if (mConfig->has_ple() || mNgramEmbedding) {
        inputNames.emplace_back("ple_embeddings");
    }
    if (mNgramEmbedding) {
        inputNames.emplace_back("ple_conv_state");
        mPleStateIndex = static_cast<int>(outputNames.size());
        outputNames.emplace_back("ple_conv_state_next");
    }
    const auto& context = mModuleContext;
    mModule.reset(mConfig->loadModule(inputNames, outputNames, model_path, mRuntimeManager, &module_config,
                                      weight_path, context));
    if(nullptr == mModule) {
        MNN_ERROR("[Error]: Load module failed, please check model.\n");
        if(outputNames.size() > 1) {
            MNN_ERROR("[Warning]: Set module multi outputs, please double check.\n");
        }
        return false;
    }
    // set speculative decoding params
    setSpeculativeConfig(*context);
    // create generation strategy
    mGenerationStrategy = GenerationStrategyFactory::create(this, mContext, mConfig, mInSpec);

    int decode_type_num = 1;
    int verify_length = 1;
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    if(mInSpec) {
        // decode one token or mDraftLength token
        decode_type_num = 2;
        verify_length = mDraftLength + 1;
        // speculative decode module
        auto& verify = mModulePool[std::make_pair(verify_length, true)];
        verify.reset(Module::clone(mModule.get()));
        if (!verify) {
            return false;
        }
    }
#endif

    // autoregressive decode module
    auto& decode = mModulePool[std::make_pair(1, false)];
    decode.reset(Module::clone(mModule.get()));
    if (!decode) {
        return false;
    }
    // prefill module
    mModulePool[std::make_pair(mPrefillKey, mConfig->all_logits())] = mModule;

    // module input varp setting
    logitsLastIdx = _var<int>({-1}, {1});
    logitsAllIdx = _var<int>({0}, {1});
    // index match with seq_len
    mPositionIdsVarVec.resize(decode_type_num);
    for(int i = 0; i < decode_type_num; i++) {
        int index = 1;
        if(i > 0) {
            index = verify_length;
        }
        if (mConfig->is_mrope()) {
            mPositionIdsVarVec[i] = _Input({mConfig->mrope_axes(), index}, NCHW, halide_type_of<int>());
        } else {
            mPositionIdsVarVec[i] = _Input({1, index}, NCHW, halide_type_of<int>());
        }
    }

    // Generation strategy modules (MTP / EAGLE / DFlash drafts)
    if (!mGenerationStrategy->load(module_config)) {
        MNN_ERROR("Llm::load: generation strategy failed to load\n");
        return false;
    }
    guard.model = nullptr;
    mContext->load_us += _t.durationInUs();
    mContext->status = LlmStatus::RUNNING;  // Set status to RUNNING after successful load
    // init deepstack placeholder for visual models, same as Omni::load
    if (mConfig->has_deepstack()) {
        mDeepstackInput = Express::_Fill(_var<int>({3, 1, 1}, {3}), _Scalar<float>(0.0));
    }
    return true;
}

Llm* Llm::create_lora(const std::string& lora_path) {
    if (!mModule || mConfig->lora_) {
        MNN_ERROR("Create LoRA adapters from a loaded base model.\n");
        return nullptr;
    }
    auto llm = new Llm(std::make_shared<LlmConfig>(*mConfig));
    std::shared_ptr<LlmResources> adapter;
    const bool qualified = LlmConfig::isQualifiedPath(lora_path);
    const auto adapterPath = !qualified && !mConfig->resources_ ? mConfig->base_dir_ + lora_path : lora_path;
    if (tryOpenLlmFile(adapterPath, adapter)) {
        if (!adapter || !adapter->resource("lora.mnn").valid()) {
            MNN_ERROR("Invalid LoRA package.\n");
            delete llm;
            return nullptr;
        }
        llm->mConfig->lora_ = adapter;
        llm->mConfig->resource_policy_.diskCache &= adapter->policy().diskCache;
        llm->mConfig->resource_policy_.debugCallbacks &= adapter->policy().debugCallbacks;
        llm->set_config("{\"use_mmap\": false, \"use_cached_mmap\": false}");
    } else if (mConfig->resources_) {
        struct LoraResources final : LlmResources {
            std::shared_ptr<LlmResources> base;
            std::string model, adapter;
            Resource resource(const std::string& path) const override {
                if (path != model) {
                    return base->resource(path);
                }
                Resource result;
                result.path = adapter;
                return result;
            }
            Policy policy() const override { return base->policy(); }
        };
        auto resources = std::make_shared<LoraResources>();
        resources->base = mConfig->resources_;
        resources->model = LlmConfig::relativeResourcePath("", mConfig->llm_model());
        resources->adapter = lora_path;
        llm->mConfig->resources_ = std::move(resources);
        llm->set_config("{\"use_mmap\": false, \"use_cached_mmap\": false}");
    } else {
        ujson::json patch = ujson::json::object();
        patch["llm_model"] = lora_path;
        patch["use_mmap"] = false;
        patch["use_cached_mmap"] = false;
        llm->set_config(patch.dump());
    }
    llm->mBaseModule = mModule;
    auto res = llm->load();
    if (!res) {
        MNN_ERROR("[MNN:LLM] Load Lora error\n");
        delete llm;
        return nullptr;
    }
    return llm;
}

void Llm::tuning(TuneType type, std::vector<int> candidates) {
    if (!mModule || mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return;
    }
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (type != OP_ENCODER_NUMBER) {
        MNN_ERROR("tuning type not supported\n");
        return;
    }
    if (!mRuntimeManager || mConfig->backend_type() == "opencl") {
        return;
    }
    // The tuned hint (OP_ENCODER_NUMBER_FOR_COMMIT) is only read by the Metal and OpenCL backends. On Hexagon
    // the 7 x 3 decode forwards below change nothing and cost about a second of startup on Qwen3.5-4B.
    if (mConfig->backend_type() == "hexagon") {
        return;
    }
    int decode_seq = 1;
    // Set to decode mode
    mContext->gen_seq_len = 1;
    if(mInSpec) {
        // start autoregressive decoding
        std::vector<int> input_ids = {0};
        auto logits = forwardVec(input_ids);
        if(logits.empty()) {
            return;
        }
        int verify_length = mDraftLength + 1;
        decode_seq = verify_length;
    }
    // Tag the tuning forwards like a real verify block, or they measure another path.
    const bool tuneSpecBlock = mInSpec && decode_seq > 1 && nullptr != mGenerationStrategy &&
                               mGenerationStrategy->marksSpecBlock();
    int64_t min_time     = INT64_MAX;
    int prefer_candidate = 10;
    for (auto& candidate : candidates) {
        mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, candidate);
        // Perf noise is additive-positive, so min-of-reps is the robust pick.
        int64_t candidate_time = INT64_MAX;
        for (int rep = 0; rep < 3; ++rep) {
            Timer _t;
            std::vector<int> input_ids(decode_seq, 0);
            if (tuneSpecBlock) {
                mModuleContext->get<RecurrentStatePolicy>()->verifyLength = decode_seq;
            }
            auto outputs = forwardVec(input_ids);
            mModuleContext->get<RecurrentStatePolicy>()->verifyLength = 0; // before any early return: a stale tag breaks the next prefill
            if(outputs.empty()) {
                return;
            }
            auto logits = outputs[0];
            if (nullptr == logits.get()) {
                return;
            }
            if (logits->getInfo()->size == 0) {
                return;
            }
            auto token   = sample(logits);
            auto rep_time = _t.durationInUs();
            if (rep_time < candidate_time) {
                candidate_time = rep_time;
            }
        }
        if (candidate_time < min_time) {
            prefer_candidate = candidate;
            min_time         = candidate_time;
        }
    }
    mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, prefer_candidate);
    // clear dirty tuning kv history
    setKVCacheInfo(0, mModuleContext->get<SequenceStatePolicy>()->currentLength);
    reset();
}

void Llm::switchMode(Llm::Stage stage) {
    if (mConfig->backend_type() == "opencl") {
        if (stage == Prefill) {
            // Disable record queue during prefill
            mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 0);
        } else if (stage == Decode) {
            // Enable record queue during decode for better performance, use max record queue size 512 for decode stage
            mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 512);
        }
    }
}

void Llm::setKVCacheInfo(size_t add, size_t remove, int* reserve, int n_reserve) {
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (sequence.busy()) {
        return;
    }
    // The legacy API replaces all pending mutations. It can retain spans, but
    // action-list erases cannot represent a reordering of the retained rows.
    auto fail = [this](const char* reason) {
        MNN_ERROR("Invalid KV cache info: %s\n", reason);
        if (mContext->status != LlmStatus::NOT_LOADED) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
        }
    };
    const int current = sequence.currentLength;
    if (current < 0 || add > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        n_reserve < 0 || (n_reserve > 0 && reserve == nullptr)) {
        fail("invalid length or reserve array");
        return;
    }
    const int drop = static_cast<int>(std::min(remove, static_cast<size_t>(current)));
    const int start = current - drop;
    int cursor = start;
    SequenceStatePolicy staged;
    staged.currentLength = current;
    for (size_t i = 0; i < static_cast<size_t>(n_reserve); ++i) {
        const int off = reserve[2 * i];
        const int len = reserve[2 * i + 1];
        if (off < cursor - start || off > drop || len <= 0 || len > drop - off) {
            fail("reserve spans must be in range, non-overlapping and in history order");
            return;
        }
        const int begin = start + off;
        staged.erase(cursor, begin - cursor);
        cursor = begin + len;
    }
    staged.erase(cursor, current - cursor);
    staged.append(static_cast<int>(add));
    SequenceStatePolicy::Step step;
    if (staged.analyze(step) != SequenceStateError::None) {
        fail("committed length exceeds the int limit");
        return;
    }
    if (step.removedLen > 0) {
        // This low-level API does not edit the token transcript.
        mHistoryTokensAligned = false;
    }
    sequence.setActions(staged.actions());
}

std::vector<Express::VARP> Llm::forwardRaw(Express::VARP hiddenState, Express::VARP mask, Express::VARP inputPos, Express::VARPS extraArgs) {
    if (!mModule) {
        return {};
    }
    CHECK_LLM_RUNNING_RET(mContext, std::vector<Express::VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    // Replay can mutate history before StepScope rejects a nested forward.
    if (sequence.hasHistoryEdit() && (sequence.busy() || !replayPendingSuffix())) {
        return {};
    }
    StepScope scope(&mAttentionStates->participants);
    const int diskLength = sequence.prefixAction == SequenceStatePolicy::PrefixAction::Load ? sequence.prefixLength : 0;
    const auto kvError = sequence.prepare(scope, diskLength);
    if (kvError == SequenceStateError::TransactionActive) {
        return {};
    }
    const auto& kvStep = sequence.step();
    if (kvError != SequenceStateError::None) {
        MNN_ERROR("Invalid KV cache update: plan error=%d, prefix length=%d\n", static_cast<int>(kvError), diskLength);
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }

    const int seqLen = hiddenState->getInfo()->dim[mSeqLenIndex];
    auto ple = mAttentionStates->ple.get();
    if (ple && (!mPleConvState.get() || seqLen != kvStep.appendLen || (kvStep.removedLen && kvStep.keptLen) ||
                ple->consumed + seqLen > ple->pending.size())) {
        MNN_ERROR("PLE requires an unpadded token step or a full history replay\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    const bool inDecode = mContext->gen_seq_len > 0;
    const int seqLenKey = inDecode ? seqLen : mPrefillKey;
    const bool allLogits = seqLenKey != 1 && (mConfig->all_logits() || (inDecode && mInSpec));
    std::shared_ptr<Module> selectModule = mModule;
    if (mValidBlockSize.empty()) {
        auto& module = mModulePool[{seqLenKey, allLogits}];
        if (!module) {
            module.reset(Module::clone(mModule.get()));
            if (!module) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return {};
            }
        }
        selectModule = module;
    }

    // Padded blocks need all logits to select the last valid token.
    auto logitsIndex = (allLogits || kvStep.appendLen != seqLen) ? logitsAllIdx : logitsLastIdx;

    mGenerateParam->input_embeds = nullptr;
    mGenerateParam->outputs.clear();
    mGenerateParam->validLogitSize = 0;
    mGenerateParam->validLogitStart = 0;
    std::vector<Express::VARP> inputs {hiddenState, mask, inputPos, logitsIndex};
    // deepstack arg for visual models; when Omni has not supplied via mExtraArgs, add here
    if (mConfig->has_deepstack() && mDeepstackInput.get() && extraArgs.empty()) {
        extraArgs.push_back(mDeepstackInput);
    }
    inputs.insert(inputs.end(), extraArgs.begin(), extraArgs.end());
    if (!scope.beginExecution()) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    auto& checkpoint = mAttentionStates->checkpoint;
    if (checkpoint && (!mForwardTracksHistory || kvStep.unchangedPrefixLen < checkpoint->length)) {
        checkpoint->length = 0;
    }
    if (!mForwardTracksHistory) {
        // Low-level forwards do not register their tokens.
        mHistoryTokensAligned = false;
    }
    mRequiresReset = true;
    std::vector<Express::VARP> outputs = selectModule->onForward(inputs);

    if (outputs.empty()) {
        MNN_ERROR("[Error]: onForward returned no outputs. seqLen=%d, inDecode=%d, inputs=%zu, moduleKey=(%d,%d)\n",
                  seqLen, (int)inDecode, inputs.size(), seqLenKey, (int)allLogits);
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return outputs;
    }
    if (mSampler) {
        mSampler->clearDeviceSampleCache();
    }
    const bool deviceSampled = (mConfig->backend_type() == "metal" && outputs.size() == 1 && mSampler &&
                                mSampler->prepareDeviceSample(outputs[0]));
    if (!deviceSampled) {
        // Validate output VARP and readMap
        for (auto o : outputs) {
            if(nullptr == o || nullptr == o->readMap<float>()) {
                MNN_ERROR("[Error]: invalid output tensor from onForward. output_count=%zu\n", outputs.size());
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return {};
            }
        }
        if (!mAsync) {
            ((MNN::Tensor*)(outputs[0]->getTensor()))->wait(Tensor::MAP_TENSOR_READ, true);
        }
    }

#if DEBUG_MODE == 3
    VARP logits = outputs[0];
    if(logits->getInfo()->dim[1] < 10 && logits->getInfo()->dim[1] >= 1) {
        for (int j = 0; j < logits->getInfo()->dim[1]; j++) {
            {
                int length = hiddenState->getInfo()->dim[2];
                float total = 0.0;
                float max_ = std::numeric_limits<float>::lowest();
                float min_ = std::numeric_limits<float>::max();
                for (int i = 0; i < length; i++) {
                    int index = j * length + i;
                    float temp = hiddenState->readMap<float>()[index];
                    total += temp;
                    max_ = fmax(max_, temp);
                    min_ = fmin(min_, temp);
                }
                MNN_PRINT("\nhiddenState statistic value:%6f, %6f, %6f\n", total, max_, min_);
            }

            {
                int length = mask->getInfo()->dim[3];
                float total = 0.0;
                float max_ = std::numeric_limits<float>::lowest();
                float min_ = std::numeric_limits<float>::max();
                for (int i = 0; i < length; i++) {
                    int index = j * length + i;
                    float temp = mask->readMap<float>()[index];
                    total += (temp / length);
                    max_ = fmax(max_, temp);
                    min_ = fmin(min_, temp);
                }
                MNN_PRINT("mask statistic value:%6f, %6f, %6f\n", total, max_, min_);
            }
            MNN_PRINT("position statistic value:%d\n", inputPos->readMap<int>()[j]);
            {
                int length = logits->getInfo()->dim[2];
                float total = 0.0;
                float max_ = std::numeric_limits<float>::lowest();
                float min_ = std::numeric_limits<float>::max();
                for (int i = 0; i < length; i++) {
                    int index = j * length + i;
                    float temp = logits->readMap<float>()[index];
                    total += temp;
                    max_ = fmax(max_, temp);
                    min_ = fmin(min_, temp);
                }
                auto ptr = logits->readMap<float>() + j * logits->getInfo()->dim[2];
                //            MNN_PRINT("\noutput data value:%6f %6f %6f %6f %6f\n", ptr[0], ptr[length/5], ptr[length/10], ptr[length/20], ptr[length/100]);
                MNN_PRINT("output statistic value:%6f, %6f, %6f\n", total, max_, min_);
            }
        }
    }
#endif
    if (ple && !mAttentionStates->stagePle(*this, scope, outputs, seqLen)) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    const int editedLength = sequence.hasHistoryEdit() ? evaluatedHistoryLength(sequence) : 0;
    if (!scope.commit()) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    // A successful chat response will re-render the cache for the new KV contents.
    mCachedPromptText.clear();
    // An erase can be replaced before the next forward. Apply only the committed edit to token history.
    if (editedLength > 0) {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        const size_t eraseEnd = std::min<size_t>(editedLength, history.size());
        if (kvStep.keptLen < eraseEnd) {
            history.erase(history.begin() + kvStep.keptLen, history.begin() + eraseEnd);
        }
    }
    mRequiresReset = false;
    mGenerateParam->input_embeds = hiddenState;
    mGenerateParam->outputs = outputs;
    if (diskLength) {
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
        sequence.prefixLength = 0;
    }
    return outputs;
}

VARP Llm::forward(const std::vector<int>& input_ids, bool is_prefill) {
    CHECK_LLM_RUNNING_RET(mContext, nullptr);
    MNN::Express::ExecutorScope s(mExecutor);
    auto hidden_states = embedding(input_ids);
    if(hidden_states == nullptr) {
        return nullptr;
    }
    // The token overload records the transcript after a successful forward.
    ScopedHistoryTracking tracking(mForwardTracksHistory);
    auto logits = forward(hidden_states);
    if (logits.get()) {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        if (history.size() + input_ids.size() == static_cast<size_t>(mModuleContext->get<SequenceStatePolicy>()->currentLength)) {
            history.insert(history.end(), input_ids.begin(), input_ids.end());
        } else {
            mHistoryTokensAligned = false;
        }
    }
    return logits;
}
VARP Llm::forward(MNN::Express::VARP input_embeds) {
    MNN::Express::ExecutorScope s(mExecutor);
    int seq_len         = input_embeds->getInfo()->dim[mSeqLenIndex];
    auto out = forwardVec(input_embeds);
    if (out.empty()) {
        return nullptr;
    }
    auto logits = out[0];
    updateContext(seq_len, 1);
    return logits;
}

std::vector<VARP> Llm::forwardVec(const std::vector<int>& input_ids) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    if (mRequiresReset) {
        return {};
    }
    MNN::Express::ExecutorScope s(mExecutor);
    return forwardVec(embedding(input_ids));
}

std::vector<VARP> Llm::forwardVec(MNN::Express::VARP input_embeds) {
    return forwardVec(std::move(input_embeds), false);
}

std::vector<VARP> Llm::forwardVec(MNN::Express::VARP input_embeds, bool validateLogits) {
    if (mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return {};
    }
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    if (hasPendingHistoryErase() && !replayPendingSuffix()) {
        return {};
    }
    auto usable = [this, validateLogits](const std::vector<VARP>& outputs) {
        if (mContext->status == LlmStatus::INTERNAL_ERROR || outputs.empty()) {
            return false;
        }
        // Replay must evaluate output even when Metal's device sampler defers the read.
        if (validateLogits) {
            for (auto output : outputs) {
                if (output == nullptr || output->readMap<float>() == nullptr) {
                    return false;
                }
            }
        }
        return true;
    };
    
    const int seq_len = input_embeds->getInfo()->dim[mSeqLenIndex];
    if (mNgramEmbedding) {
        const std::vector<int>* pleIds = nullptr;
        auto expr = input_embeds->expr().first;
        for (const auto& input : mPleInputs) {
            if (input.first.lock() == expr) {
                pleIds = &input.second;
                break;
            }
        }
        if (!pleIds || pleIds->size() != size_t(seq_len)) {
            MNN_ERROR("PLE forward requires the matching token embeddings\n");
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return {};
        }
        prepareNgramInput(*pleIds);
    }
    auto forwardBlock = [&](VARP embed, VARP ple, int valid) {
        const int length = embed->getInfo()->dim[mSeqLenIndex];
        mModuleContext->get<SequenceStatePolicy>()->setAppend(valid);
        VARPS args;
        if (ple.get()) {
            args.push_back(ple);
        }
        if (mNgramEmbedding) {
            args.push_back(mPleConvState);
        }
        auto mask = gen_attention_mask(length);
        auto outputs = forwardRaw(embed, mask, gen_position_ids(length), args);
        if (!usable(outputs)) {
            return std::vector<VARP>();
        }
        return outputs;
    };
    if (mBlockSize <= 0) {
        return forwardBlock(input_embeds, mPleInput, seq_len);
    }
    MNN_ASSERT(mContext->gen_seq_len <= 0 || seq_len <= mBlockSize);
    const int tail = seq_len % mBlockSize;
    int padded = tail;
    if (tail && !mValidBlockSize.empty() && !mPleInput.get()) {
        padded = *std::lower_bound(mValidBlockSize.begin(), mValidBlockSize.end(), tail);
        // Padding would advance sparse state past the valid prefix.
        if (padded > tail) {
            if (!inspectCacheLayout()) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return {};
            }
            if (mAttentionStates->model.hasSparseCache) {
                padded = tail;
            }
        }
    }
    if (seq_len <= mBlockSize && padded == tail) {
        return forwardBlock(input_embeds, mPleInput, seq_len);
    }
    INTS sizes(seq_len / mBlockSize, mBlockSize);
    if (tail) {
        sizes.push_back(tail);
    }
    auto embeddings = sizes.size() > 1 ? _Split(input_embeds, sizes, mSeqLenIndex) : VARPS{input_embeds};
    VARPS ple;
    if (mPleInput.get()) {
        ple = _Split(mPleInput, sizes, 1);
    }
    VARPS logits;
    int consumed = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        auto embed = embeddings[i];
        if (sizes[i] < padded) {
            auto dim = embed->getInfo()->dim;
            dim[mSeqLenIndex] = padded;
            auto buffer = _Input(dim, NCHW);
            const int count = embed->getInfo()->size;
            auto data = buffer->writeMap<float>();
            ::memcpy(data, embed->readMap<float>(), count * sizeof(float));
            std::fill(data + count, data + buffer->getInfo()->size, 0.0f);
            embed = buffer;
        }
        logits = forwardBlock(embed, ple.empty() ? VARP{} : ple[i], sizes[i]);
        if (logits.empty() || i + 1 == sizes.size()) {
            break;
        }
        updateContext(sizes[i], 0);
        consumed += sizes[i];
    }
    updateContext(-consumed, 0);
    if (!logits.empty() && padded > tail) {
        auto logitSize = logits[0]->getInfo()->dim[2];
        mGenerateParam->validLogitStart = (tail - 1) * logitSize;
        mGenerateParam->validLogitSize = logitSize;
    }
    return logits;
}

void Llm::updateContext(int seq_len, int gen_len) {
    mContext->all_seq_len += seq_len;
    mContext->gen_seq_len += gen_len;
}

int Llm::sample(VARP logits, int offset, int size) {
    MNN::Express::ExecutorScope s(mExecutor);
    auto info = logits.get() ? logits->getInfo() : nullptr;
    if (nullptr == info) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return -1;
    }
    if (offset && size) {
        MNN_ASSERT(info->size >= offset + size);
        auto logitsPtr = logits->readMap<float>();
        if (nullptr == logitsPtr) {
            MNN_ERROR("[LLM] sample: logits read failed, backend execution stopped\n");
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return -1;
        }
        logits = _Const(logitsPtr + offset, {size}, NHWC, halide_type_of<float>());
    }
    auto token_id = mSampler->sample(logits);
    return token_id;
}

void Llm::clearGenerationHistory() {
    mAttentionStates->checkpoint.reset();
    mPleConvState = nullptr;
    mPleHistory.clear();
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        mContext->output_tokens.clear();
        mContext->history_tokens.clear();
    }
    mContext->all_seq_len = 0;
    mContext->gen_seq_len = 0;
    mContext->vision_us = 0;
    mContext->pixels_mp = 0.0f;
    mContext->audio_us = 0;
    mContext->audio_input_s = 0.0f;
    mHistoryTokensAligned = true;
    mCachedPromptText.clear();
    mGenerateParam->outputs.clear();
    mGenerateParam->input_embeds = nullptr;
    mGenerateParam->input_ids.clear();
}

void Llm::reset() {
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (sequence.busy()) {
        return;
    }
    // Before load this only clears the pending append, preserving the prefix request.
    sequence.eraseHistory();
    if (mContext->status == LlmStatus::NOT_LOADED) {
        return;
    }
    clearGenerationHistory();
    mModuleContext->get<RecurrentStatePolicy>()->verifyLength = 0;
    if (mRequiresReset || sequence.needsRebuild) {
        mPrefixCacheMode = false;
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
        sequence.prefixLength = 0;
        sequence.layerIndex = 0;
        mRequiresReset = false;
        mContext->status = LlmStatus::RUNNING;
        mContext->current_token = -1;
        if (mGenerationStrategy) {
            mGenerationStrategy->reset();
        }
    }
}

void Llm::generate_init(std::ostream* os, const char* end_with) {
    if (mContext->status == LlmStatus::NOT_LOADED || mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return;
    }
    if (mRequiresReset) {
        MNN_ERROR("MNN-LLM: call reset() before reusing a session after a failed state update\n");
        return;
    }
    // init status
    mContext->os = os;
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        if (nullptr != end_with) {
            mContext->end_with = end_with;
        }
        if (!mContext->generate_str.empty()) {
            mContext->generate_str.clear();
        }
        if (!mConfig->reuse_kv()) {
            mContext->history_tokens.clear();
        } else if (!hasPendingHistoryErase() && mContext->all_seq_len >= 0 &&
                   mContext->history_tokens.size() > size_t(mContext->all_seq_len)) {
            // A sampled stop token was returned to the caller but never entered KV.
            mContext->history_tokens.resize(mContext->all_seq_len);
        }
        mContext->output_tokens.clear();
    }
    mContext->gen_seq_len = 0;
    mContext->prefill_us  = 0;
    mContext->decode_us   = 0;
    mContext->current_token = -1;
    mContext->sample_us = 0;
    if (!mConfig->reuse_kv()) {
        mContext->all_seq_len = 0;
        auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
        sequence.setEraseTail(sequence.currentLength);
    }
    if (mGenerationStrategy) {
        mGenerationStrategy->reset();
    }
    if (mSampler) {
        mSampler->refresh();
    }
    mContext->status = LlmStatus::RUNNING;
}

size_t Llm::getCurrentHistory() const {
    return static_cast<size_t>(mModuleContext->get<SequenceStatePolicy>()->currentLength);
}
bool Llm::hasPendingHistoryErase() const {
    return mModuleContext->get<SequenceStatePolicy>()->hasHistoryEdit();
}

void Llm::eraseHistory(size_t begin, size_t end) {
    if (!mModule || mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return;
    }
    if (mRequiresReset) {
        MNN_ERROR("MNN-LLM: call reset() before editing history again\n");
        return;
    }
    if (mModuleContext->get<RecurrentStatePolicy>()->verifyLength != 0) {
        MNN_ERROR("MNN-LLM: cannot edit history during speculative verification\n");
        return;
    }
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    const auto physicalLength = static_cast<size_t>(sequence.currentLength);
    const auto current = static_cast<size_t>(evaluatedHistoryLength(sequence));
    // Keep the legacy explicit full erase [0, getCurrentHistory()) working.
    if (end == 0 || (begin == 0 && end == physicalLength)) {
        end = current;
    }
    if (begin >= end || end > current) {
        MNN_ERROR("MNN-LLM: invalid history erase range\n");
        return;
    }
    if (begin != 0 || end != current) {
        if (!inspectCacheLayout() || !mAttentionStates->model.supported) {
            MNN_ERROR("Cannot inspect model graph for partial history removal.\n");
            return;
        }
        if (mAttentionStates->needsReplayOnErase()) {
            replayRecurrentHistory(*mModuleContext, begin, end, static_cast<int>(current));
            return;
        }
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        if (!mHistoryTokensAligned || history.size() < current) {
            if (end != current) {
                MNN_ERROR("MNN-LLM: replay needs the full token history to erase part of it\n");
                return;
            }
            // A raw embedding can be truncated without reconstructing its tokens.
            history.resize(std::min(begin, history.size()));
            mCachedPromptText.clear();
            mGenerateParam->outputs.clear();
            sequence.setEraseTail(physicalLength - begin);
        } else {
            history.resize(current); // Drop a sampled token that has no KV row.
            queueHistoryEdit(sequence, begin, end);
        }
        mContext->all_seq_len = static_cast<int>(current - (end - begin));
        return;
    }
    mAttentionStates->checkpoint.reset();
    mPleConvState = nullptr;
    mPleHistory.clear();
    mGenerateParam->outputs.clear();
    sequence.setEraseTail(physicalLength);
    mContext->all_seq_len = 0;
    std::lock_guard<std::mutex> lock(mContext->mutex);
    mContext->history_tokens.clear();
}

bool Llm::canReuseHistoryPrefix() const {
    // A quantized prefix computed in a different prefill block can change the next logits.
    return !AttentionConfig::parseAttentionOption(mConfig->attention_mode()).quantizedKVCache();
}

bool Llm::replayPendingSuffix(std::vector<int>* prefill, bool needLogits) {
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    SequenceStatePolicy::Step step;
    if (sequence.analyze(step) != SequenceStateError::None) {
        return false;
    }
    const size_t prefix = canReuseHistoryPrefix() ? historyReplayPrefix(step, needLogits) : 0;
    if (prefix == step.keptLen) {
        return !needLogits;
    }
    std::vector<int> suffix;
    suffix.reserve(step.keptLen - prefix);
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        const auto& history = mContext->history_tokens;
        if (history.size() < size_t(evaluatedHistoryLength(sequence))) {
            return false;
        }
        suffix.assign(history.begin() + prefix, history.begin() + step.unchangedPrefixLen);
        for (const auto& span : step.reserves) {
            suffix.insert(suffix.end(), history.begin() + span.srcBegin, history.begin() + span.srcBegin + span.length);
        }
    }
    if (!prepareHistoryReplay(suffix)) {
        MNN_ERROR("MNN-LLM: replay cannot erase part of a multimodal history; erase all of it instead\n");
        return false;
    }
    if (prefill) {
        // The next token prefill replaces the old suffix and appends the new prompt in one pass.
        *prefill = std::move(suffix);
        queueHistoryEdit(sequence, prefix);
        mContext->all_seq_len = static_cast<int>(prefix);
        return true;
    }
    // Raw inputs cannot be concatenated with token IDs. Replay before the caller's append.
    MNN::Express::ExecutorScope s(mExecutor);
    // embedding() also prepares Gemma's per-layer inputs for the replayed tokens.
    auto ple = mPleInput;
    auto embeds = embedding(suffix);
    if (embeds == nullptr) {
        mPleInput = ple;
        return false;
    }
    auto actions = sequence.actions();
    const int genSeqLen = mContext->gen_seq_len;
    mContext->gen_seq_len = 0;
    mContext->all_seq_len = static_cast<int>(prefix);
    queueHistoryEdit(sequence, prefix);
    ScopedHistoryTracking tracking(mForwardTracksHistory);
    auto outputs = forwardVec(embeds);
    mPleInput = ple;
    mContext->gen_seq_len = genSeqLen;
    mContext->all_seq_len = static_cast<int>(step.keptLen);
    if (outputs.empty()) {
        if (!sequence.hasHistoryEdit()) {
            // A split replay already committed a block. Its original KV rows cannot be restored.
            mRequiresReset = true;
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return false;
        }
        sequence.setActions(std::move(actions));
        return false;
    }
    sequence.setAppend(static_cast<int>(step.appendLen));
    std::lock_guard<std::mutex> lock(mContext->mutex);
    auto& history = mContext->history_tokens;
    history.insert(history.end(), suffix.begin(), suffix.end());
    return true;
}

void Llm::replayRecurrentHistory(const ModuleContext& context, size_t begin, size_t end, int previous) {
    auto& sequence = *context.get<SequenceStatePolicy>();
    if (mContext->status == LlmStatus::NOT_LOADED || mContext->status == LlmStatus::INTERNAL_ERROR ||
        mPrefixCacheMode || sequence.prefixAction != SequenceStatePolicy::PrefixAction::None || context.get<RecurrentStatePolicy>()->verifyLength != 0 ||
        (!sequence.actions().empty() && !sequence.hasVerifiedSpeculativeTail(previous)) ||
        mContext->all_seq_len != previous || !mHistoryTokensAligned) {
        MNN_ERROR("MNN-LLM: replay requires a verified, token-backed history\n");
        return;
    }
    std::vector<int> kept;
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        const auto& history = mContext->history_tokens;
        // Sampling can leave one final token that was never written to KV.
        if (history.size() < static_cast<size_t>(previous) || history.size() - previous > 1) {
            MNN_ERROR("MNN-LLM: replay needs the complete evaluated token history\n");
            return;
        }
        if (!prepareHistoryReplay(history)) {
            MNN_ERROR("MNN-LLM: replay cannot rebuild this multimodal history\n");
            return;
        }
        kept.assign(history.begin(), history.begin() + begin);
        kept.insert(kept.end(), history.begin() + end, history.begin() + previous);
    }
    MNN::Express::ExecutorScope s(mExecutor);
    ScopedHistoryTracking tracking(mForwardTracksHistory);
    mContext->status = LlmStatus::RUNNING;
    mContext->gen_seq_len = 0;
    const auto prefix = mConfig->config_.value("history_checkpoint", false)
                            ? mAttentionStates->restoreCheckpoint(*this, context, kept, begin, previous)
                            : 0;
    mContext->all_seq_len = static_cast<int>(prefix);
    sequence.clearErases();
    if (prefix) {
        sequence.currentLength = static_cast<int>(prefix);
        if (auto ple = mAttentionStates->ple.get()) {
            ple->pending.clear();
            ple->consumed = 0;
        }
    } else {
        mPleConvState = nullptr;
        mPleHistory.clear();
        sequence.erase(0, sequence.currentLength);
    }
    SequenceStatePolicy::CapacityScope capacityScope(sequence, kept.size() - prefix, 0);
    if (mConfig->backend_type() == "opencl") {
        mRuntimeManager->setHint(Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 0);
    }
    // Follow token prefill's chunk boundaries so embeddings and PLE inputs
    // are prepared per chunk, with the same padding and absolute positions.
    const size_t chunkSize = mBlockSize > 0 ? static_cast<size_t>(mBlockSize) : kept.size();
    bool replayed = true;
    for (size_t start = prefix; start < kept.size();) {
        const size_t end = start + std::min(chunkSize, kept.size() - start);
        std::vector<int> chunk(kept.begin() + start, kept.begin() + end);
        auto embeds = embedding(chunk);
        if (embeds == nullptr || forwardVec(embeds, true).empty()) {
            replayed = false;
            break;
        }
        updateContext(static_cast<int>(end - start), 0);
        start = end;
    }
    mCachedPromptText.clear();
    mGenerateParam->input_ids.clear();
    mGenerateParam->max_new_tokens = 0;
    mContext->current_token = -1;
    const bool success = replayed && mContext->status == LlmStatus::RUNNING &&
                         mContext->all_seq_len == static_cast<int>(kept.size()) &&
                         sequence.currentLength == mContext->all_seq_len && sequence.actions().empty();
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        mContext->output_tokens.clear();
        mContext->generate_str.clear();
        if (success) {
            mContext->history_tokens = std::move(kept);
        } else {
            mContext->history_tokens.clear();
        }
    }
    if (!success) {
        mGenerateParam->outputs.clear();
        mGenerateParam->input_embeds = nullptr;
        mContext->all_seq_len = 0;
        mContext->status = LlmStatus::INTERNAL_ERROR;
        mRequiresReset = true;
        MNN_ERROR("MNN-LLM: history replay failed; call reset() before reuse\n");
        return;
    }
    mContext->all_seq_len = sequence.currentLength;
    mContext->prompt_len = sequence.currentLength;
    if (mGenerationStrategy) {
        mGenerationStrategy->reset();
    }
}

bool Llm::stoped() {
    return is_stop(mContext->current_token);
}

void Llm::generate(int max_token) {
    if (max_token == 0) {
        return;
    }
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (hasPendingHistoryErase() && !replayPendingSuffix(nullptr, true)) {
        return;
    }
    if (mGenerateParam->outputs.empty() || is_stop(mContext->current_token)) {
        return;
    }
    ScopedHistoryTracking tracking(mForwardTracksHistory);
    mAttentionStates->decode(*this, max_token);
}

std::vector<int> Llm::generate(const std::vector<int>& tokens, int max_tokens) {
    if (mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return {};
    }
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
    MNN::Express::ExecutorScope s(mExecutor);
    if (!sequence.hasHistoryEdit()) {
        return generateTokens(tokens, max_tokens, tokens.size());
    }
    auto actions = sequence.actions();
    const int length = mContext->all_seq_len;
    std::vector<int> combined;
    if (!replayPendingSuffix(&combined, tokens.empty())) {
        return {};
    }
    if (!combined.empty()) {
        combined.insert(combined.end(), tokens.begin(), tokens.end());
    }
    auto result = generateTokens(combined.empty() ? tokens : combined, max_tokens, tokens.size());
    if (sequence.hasHistoryEdit()) {
        // No step committed. Undo the staged prefill so the original edit can be retried.
        sequence.setActions(std::move(actions));
        mContext->all_seq_len = length;
        std::lock_guard<std::mutex> lock(mContext->mutex);
        mContext->history_tokens.resize(evaluatedHistoryLength(sequence));
    } else if (static_cast<size_t>(mContext->all_seq_len) < length + tokens.size()) {
        // The first block committed the edit, but the combined prefill did not finish.
        mRequiresReset = true;
        mContext->status = LlmStatus::INTERNAL_ERROR;
    }
    return result;
}

std::vector<int> Llm::generateTokens(const std::vector<int>& input_ids, int max_tokens, size_t promptLength) {
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (max_tokens < 0) {
        max_tokens = mConfig->max_new_tokens();
    }

    if (input_ids.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        MNN_ERROR("Input sequence exceeds the int length limit\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    // A prefill-only call has no decode boundary. Save it before the next prompt.
    if (max_tokens == 0 && sequence.actions().empty()) {
        mAttentionStates->saveCheckpoint(*this);
    }
    bool passExecute = false;
    if(mPrefixCacheMode) {
        mCallIndex++;

        // first time execute generate function
        if(mCallIndex == 1) {
            passExecute = mIsPrefixFileExist;

            if (!mIsPrefixFileExist && mPrefixSaveMode == PrefixSaveMode::Backend) {
                // save prefix kvcache file
                sequence.prefixFileName = mPrefixCacheFileName;
                sequence.prefixWriteFailed = false;
                sequence.prefixAction = SequenceStatePolicy::PrefixAction::Save;
            }
            mPrefixLength = static_cast<int>(input_ids.size());
        }
        // second time execute generate function
        else if(mCallIndex == 2) {
            // second time and cachefile exist, load prefix file
            if(mIsPrefixFileExist) {
                sequence.prefixFileName = mPrefixCacheFileName;
                sequence.prefixAction = SequenceStatePolicy::PrefixAction::Load;
                sequence.prefixLength = mPrefixLength;
            }
        }
    }

    SequenceStatePolicy::CapacityScope capacityScope(sequence, input_ids.size(), max_tokens);
    ScopedHistoryTracking tracking(mForwardTracksHistory);
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        SequenceStatePolicy::Step step;
        // An edit keeps the old transcript intact until the first prefill step commits.
        if (mPrefixCacheMode || sequence.analyze(step) != SequenceStateError::None) {
            mHistoryTokensAligned = false;
        } else if (!sequence.hasHistoryEdit()) {
            // A full reset starts a new transcript. Otherwise, stale or unevaluated
            // history before this prompt would shift the mapping of later KV rows.
            auto& history = mContext->history_tokens;
            const auto kept = static_cast<size_t>(step.keptLen);
            if (step.resetsHistory()) {
                mHistoryTokensAligned = history.empty();
            } else if (kept != history.size()) {
                if (mHistoryTokensAligned && step.keptLen == mContext->all_seq_len && history.size() == kept + 1 &&
                    (step.removedLen == 0 || (!mModuleContext->get<RecurrentStatePolicy>()->verifyLength &&
                                             sequence.hasVerifiedSpeculativeTail(step.keptLen))) &&
                    mInSpec && mConfig->speculative_type() == "dflash") {
                    // A new prompt replaces DFlash's sampled but unevaluated last token.
                    // Leaving it in the transcript would shift the KV/token mapping.
                    history.pop_back();
                } else {
                    mHistoryTokensAligned = false;
                }
            }
        }
        mContext->history_tokens.insert(mContext->history_tokens.end(), input_ids.begin(), input_ids.end()); // push to history_ids_
    }
    if(!passExecute) {
        if (0 == mBlockSize || input_ids.size() <= mBlockSize) {
            auto hidden_states = embedding(input_ids);
            if(hidden_states == nullptr) {
                return {};
            }
            auto result = generate(hidden_states, max_tokens);
            mContext->prompt_len = static_cast<int>(promptLength);
            // With decode, the graph snapshot was already taken at the prefill boundary.
            if (max_tokens <= 0 || mPrefixSaveMode == PrefixSaveMode::Backend) {
                completePrefixWrite(*mModuleContext);
            }
            return result;
        }
        int total_size = (int)input_ids.size();
        int loop_size = UP_DIV(total_size, mBlockSize);
        for (int i = 0; i < loop_size; i++) {
            auto start = i * mBlockSize;
            auto end = (i+1) * mBlockSize;
            if (end >= total_size) {
                end = total_size;
            }
            std::vector<int> chunk_ids(input_ids.begin() + start, input_ids.begin() + end);
            auto input_embeds = embedding(chunk_ids);
            if(input_embeds == nullptr) {
                return {};
            }
            generate(input_embeds, 0);
            if (mContext->status == LlmStatus::INTERNAL_ERROR) {
                return {};
            }
        }
        completePrefixWrite(*mModuleContext);
    } else {
        // update states
        updateContext((int)input_ids.size(), 0);
    }

    generate(max_tokens);
    mContext->prompt_len = static_cast<int>(promptLength);
    return mContext->output_tokens;
}

bool Llm::has_chat_template() const {
    return !mTokenizer->chat_template().empty();
}

std::string Llm::apply_chat_template(const std::string& user_content) const {
    return mTokenizer->apply_chat_template(user_content, mConfig->system_prompt());
}

std::string Llm::apply_chat_template(const ChatMessages& chat_prompts) const {
    return mTokenizer->apply_chat_template(chat_prompts, true);
}

std::vector<int> Llm::tokenizer_encode(const std::string& user_content, bool add_special_tokens) {
#ifdef MNN_LLM_TOKEN_COMPRESS
    return TokenCompression::encodePrompt(mTokenizer.get(), user_content, mConfig->token_compress(),
                                          add_special_tokens);
#else
    return mTokenizer->encode(user_content, add_special_tokens);
#endif
}

std::vector<int> Llm::tokenizer_encode(const MultimodalPrompt& multimodal_input, bool add_special_tokens) {
    return Llm::tokenizer_encode(multimodal_input.prompt_template, add_special_tokens);
}

void Llm::response(const MultimodalPrompt& multimodal_input,
                   std::ostream* os, const char* end_with, int max_new_tokens) {
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    auto multimodal_input_copy = multimodal_input;
    if (mConfig->use_template()) {
        multimodal_input_copy.prompt_template = apply_chat_template(multimodal_input_copy.prompt_template);
    }
    const bool add_special_tokens = !mConfig->use_template() || mTokenizer->chat_template().empty();
    std::vector<int> input_ids = tokenizer_encode(multimodal_input_copy, add_special_tokens);
    response(input_ids, os, end_with, max_new_tokens);
}

std::vector<int> Llm::generate(MNN::Express::VARP input_embeds, int max_tokens) {
    if (mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return {};
    }
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
    MNN::Express::ExecutorScope s(mExecutor);
    
    if (max_tokens < 0) {
        max_tokens = mConfig->max_new_tokens();
    }
    int seqLen = input_embeds->getInfo()->dim[mSeqLenIndex];
    SequenceStatePolicy::CapacityScope capacityScope(sequence, seqLen, max_tokens);
    mContext->prompt_len = seqLen;

    // Disable record queue during prefill for better performance
    if (mConfig->backend_type() == "opencl") {
        mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 0);
    }
    Timer _t;
    auto outputs = forwardVec(input_embeds);
    if (outputs.empty()) {
        mGenerateParam->outputs.clear();
        mGenerateParam->input_embeds = nullptr;
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    updateContext(seqLen, 0);
    mContext->prefill_us += _t.durationInUs();
    MNN::Express::ExecutorScope::Current()->gc(); // after prefill
    if (mPrefixCacheMode && mCallIndex == 1 && max_tokens > 0 &&
        mPrefixSaveMode == PrefixSaveMode::AfterPrefill) {
        completePrefixWrite(*mModuleContext);
    }

    // Clear prefixAction after prefill, before the decode loop. Otherwise each
    // L=1 decode step re-enters op-level Save and overwrites the
    // on-disk prefix with post-decode state.
    //
    // The max_tokens > 0 gate distinguishes the two call paths:
    //   non-chunked (max_tokens > 0, prefill+decode in one call): clear here
    //   chunked (max_tokens == 0 per chunk): don't clear — chunks 2..N must
    //   keep writing; completePrefixWrite() in the caller clears after the loop.
    if (mPrefixCacheMode && mCallIndex == 1 && max_tokens > 0 &&
        sequence.prefixAction == SequenceStatePolicy::PrefixAction::Save) {
        sequence.prefixFileName = "";
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
        sequence.layerIndex = 0;
    }

    // prefix cache mode and response second time
    if(mPrefixCacheMode && mCallIndex == 2) {
        // recover meta status
        sequence.prefixLength = 0;
        sequence.prefixFileName = "";
        sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
        sequence.layerIndex = 0;
        // recover normal mode
        mPrefixCacheMode = false;
    }


#if DEBUG_MODE == 3
    {
        std::ofstream outFile("input_embeds.txt");
        auto temp = input_embeds->readMap<float>();
        for (size_t i = 0; i < input_embeds->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
    {
        std::ofstream outFile("logits.txt");
        auto temp = mGenerateParam->outputs[0]->readMap<float>();
        for (size_t i = 0; i < mGenerateParam->outputs[0]->getInfo()->size; ++i) {
            outFile << temp[i] << " "; // 每个数字后加空格
        }
        outFile.close();
    }
#endif

    // check timeout after prefill
    if (mGenerateParam->timeout_ms > 0 && mContext->prefill_us / 1000 >= mGenerateParam->timeout_ms) {
        mContext->status = LlmStatus::TIMEOUT;
        return mContext->output_tokens;
    }
    // call generation function
    if (0 < max_tokens) {
        mAttentionStates->decode(*this, max_tokens);
    }
    return mContext->output_tokens;
}

void Llm::response(const std::vector<int>& input_ids, std::ostream* os, const char* end_with, int max_new_tokens) {
    MNN::Express::ExecutorScope s(mExecutor);
    if (!end_with) { end_with = "\n"; }
    generate_init(os, end_with);
    CHECK_LLM_RUNNING(mContext);
    if (input_ids.empty()) {
        MNN_ERROR("[Error]: empty input_ids in Llm::response\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return;
    }
    generate(input_ids, max_new_tokens);
}

void Llm::response(MNN::Express::VARP input_embeds, std::ostream* os, const char* end_with, int max_new_tokens) {
    MNN::Express::ExecutorScope s(mExecutor);
    if (!end_with) { end_with = "\n"; }
    generate_init(os, end_with);
    CHECK_LLM_RUNNING(mContext);
    generate(input_embeds, max_new_tokens);
}

void Llm::response(const std::string& user_content, std::ostream* os, const char* end_with, int max_new_tokens) {
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    auto prompt = user_content;
    bool add_special_tokens = true;
    if (mConfig->use_template()) {
        prompt = apply_chat_template(user_content);
        if (prompt.empty()) {
            prompt = user_content;
        } else {
            add_special_tokens = mTokenizer->chat_template().empty();
        }
    }
    std::vector<int> input_ids = tokenizer_encode(prompt, add_special_tokens);
    if (input_ids.empty()) {
        MNN_ERROR("[Error]: empty input_ids after tokenizer_encode in Llm::response(text)\n");
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return;
    }
    response(input_ids, os, end_with, max_new_tokens);
}

void Llm::response(const ChatMessages& chat_prompts, std::ostream* os, const char* end_with, int max_new_tokens) {
    if (mModuleContext->get<SequenceStatePolicy>()->busy()) {
        return;
    }
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (chat_prompts.empty()) {
        return;
    }
    std::string prompt = apply_chat_template(chat_prompts);
    const bool add_special_tokens = mTokenizer->chat_template().empty();

    // A text prefix alone cannot restore the PLE convolution and n-gram history.
    const bool cachePrompt = mConfig->prompt_cache() && !mNgramEmbedding;
    if (cachePrompt && !mCachedPromptText.empty()) {
        // An edited KV prefix may no longer match the previously rendered chat.
        const bool edited = hasPendingHistoryErase();
        bool reuse = !edited || canReuseHistoryPrefix();
        if (!edited) {
            // Omit the generation prompt to compare historical assistant messages consistently.
            const auto rendered = mTokenizer->apply_chat_template(chat_prompts, false);
            reuse = rendered.compare(0, mCachedPromptText.size(), mCachedPromptText) == 0;
        }
        reuse = reuse && preparePromptCache(prompt);
        auto full_tokens = tokenizer_encode(prompt, add_special_tokens);
        size_t token_split = 0;
        if (reuse && edited) {
            std::lock_guard<std::mutex> lock(mContext->mutex);
            auto& history = mContext->history_tokens;
            token_split = matchEditedPromptPrefix(history, full_tokens, sequence);
            reuse = token_split != 0;
        }
        if (!reuse) {
            mCachedPromptText.clear();
            mContext->all_seq_len = 0;
            {
                std::lock_guard<std::mutex> lock(mContext->mutex);
                mContext->history_tokens.clear();
            }
            sequence.eraseHistory();
            response(full_tokens, os, end_with, max_new_tokens);
            updateCachedPromptText(chat_prompts, full_tokens.size());
            return;
        }

        if (!edited) {
            // Split the full encoding at a token boundary, including automatically inserted prefix tokens.
            token_split = tokenizer_encode("", add_special_tokens).size();
            size_t char_pos = 0;
            while (token_split < full_tokens.size()) {
                const auto piece = tokenizer_decode(full_tokens[token_split]);
                if (char_pos + piece.size() > mCachedPromptText.size()) {
                    break;
                }
                char_pos += piece.size();
                ++token_split;
            }
        }
        std::vector<int> delta(full_tokens.begin() + token_split, full_tokens.end());
        MNN_PRINT("[prompt_cache] cached=%d, edited=%d, token_split=%d, delta=%d\n",
                  (int)mCachedPromptText.size(), (int)edited, (int)token_split, (int)delta.size());

        // Save/restore KV state across generate_init — only the delta path
        // should preserve KV; other response() overloads clear as normal.
        // Also preserve sequence.actions() so that a pending eraseHistory() (from
        // a prior cancelled decode) is not silently cleared before sync().
        int saved_all_seq_len = mContext->all_seq_len;
        std::vector<int> saved_history;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            saved_history = std::move(mContext->history_tokens);
        }
        const int saved_currentLength = sequence.currentLength;
        auto savedActions = sequence.actions();
        generate_init(os, end_with);
        mContext->all_seq_len = saved_all_seq_len;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->history_tokens = std::move(saved_history);
        }
        sequence.currentLength = saved_currentLength;
        if (edited && mContext->status == LlmStatus::RUNNING) {
            // The rendered prompt supplies the entire suffix. Keep the original edit until commit.
            sequence.setActions(savedActions);
            queueHistoryEdit(sequence, token_split);
            mContext->all_seq_len = token_split;
        } else {
            sequence.setActions(std::move(savedActions));
        }
        CHECK_LLM_RUNNING(mContext);
        // After the erase commits, only the matched prefix and delta precede the reply.
        const size_t history_before = edited ? full_tokens.size() : mContext->history_tokens.size() + delta.size();
        generate(delta, max_new_tokens);
        if (hasPendingHistoryErase()) {
            sequence.setActions(std::move(savedActions));
            mContext->all_seq_len = saved_all_seq_len;
            return;
        }

        // Update cache after generation so non-Android callers (llm_demo,
        // mls) don't need to call syncPromptCache() externally.
        updateCachedPromptText(chat_prompts, history_before);
    } else {
        // First turn or prompt_cache disabled: full tokenization, full prefill.
        // Clear any existing KV state before a full re-prefill. generate_init()
        // only clears KV when reuse_kv=false, so handle reuse_kv=true here.
        if (mContext->all_seq_len > 0 || hasPendingHistoryErase()) {
            mContext->all_seq_len = 0;
            {
                std::lock_guard<std::mutex> _l(mContext->mutex);
                mContext->history_tokens.clear();
            }
            sequence.eraseHistory();
        }
        std::vector<int> input_ids = tokenizer_encode(prompt, add_special_tokens);
        // history_before accounts for input_ids that generate() pushes first
        size_t history_before = input_ids.size();
        response(input_ids, os, end_with, max_new_tokens);
        if (cachePrompt) {
            updateCachedPromptText(chat_prompts, history_before);
        } else {
            // Cache text must not survive while caching is disabled —
            // if re-enabled later, stale text would mismatch the KV state
            // that was rebuilt from scratch on each turn while disabled.
            mCachedPromptText.clear();
        }
    }
}

void Llm::updateCachedPromptText(const ChatMessages& chat_prompts, size_t history_before) {
    if (hasPendingHistoryErase() || mContext->status == LlmStatus::INTERNAL_ERROR) {
        mCachedPromptText.clear();
        return;
    }
    // Re-render the template with the assistant response included.
    // Response tokens = history_tokens[history_before:] — the entries added
    // during generate(). Using history_before (snapshot before generate) rather
    // than gen_seq_len because Eagle's gen_seq_len can be stale on the final
    // accepted batch (updateDraft is not called on the terminal iteration).
    // history_tokens is correct for ALL decode paths:
    // - ArGeneration, Lookahead, MTP, Eagle all write to it
    // - Eagle's step counter is only in output_tokens, not history_tokens
    // - mTokenizer->is_stop() avoids Llm::is_stop() TIMEOUT/CANCEL guard
    ChatMessages msgs_with_response(chat_prompts.begin(), chat_prompts.end());
    std::string response_text;
    // DFlash may trim one stale token from the transcript during prefill, so
    // its response is taken directly from the per-turn output token list.
    const bool dflash = mInSpec && mConfig->speculative_type() == "dflash";
    const auto& tokens = dflash ? mContext->output_tokens : mContext->history_tokens;
    for (size_t i = dflash ? 0 : history_before; i < tokens.size(); i++) {
        int tok = tokens[i];
        if (mTokenizer->is_stop(tok)) {
            continue;
        }
        response_text += tokenizer_decode(tok);
    }
    if (!response_text.empty()) {
        msgs_with_response.emplace_back("assistant", response_text);
    }
    syncPromptCache(msgs_with_response);
}

Llm::Llm(std::shared_ptr<LlmConfig> config)
    : mModuleContext(makeSequenceContext(config->layer_nums())), mConfig(config) {
    static_assert(sizeof(mModuleContext) == 2 * sizeof(size_t) && alignof(decltype(mModuleContext)) == alignof(size_t),
                  "ModuleContext ownership must preserve the Llm ABI");
    MNN::BackendConfig backendConfig;
    mExecutor = MNN::Express::Executor::newExecutor(MNN_FORWARD_CPU, backendConfig, 1);
    mContext.reset(new LlmContext);
    mAttentionStates = std::make_shared<LlmAttentionState>();
    // KV-shared layers reuse their owner's cache file.
    mPrefixCacheNums = mConfig->layer_nums() - mConfig->num_kv_shared_layers();
    mGenerateParam.reset(new GenerationParams);
    mGenerateParam->timeout_ms = mConfig->timeout_ms();
}

Llm::~Llm() {
#if DEBUG_MODE == 1
    if (nullptr != gTimeTraceInfo) {
        gTimeTraceInfo->dump();
    }
#endif
    mAttentionStates->checkpoint.reset();
    mGenerateParam.reset();
    mSampler.reset();
    mGenerationStrategy.reset();
    mModulePool.clear();
    mModule.reset();
    mModuleContext.reset();
    mRuntimeManager.reset();
    mProcessorRuntimeManager.reset();
    mExecutor.reset();
}
int Llm::getOutputIndex(const std::string& name) const {
    const auto it = mModulePool.begin();
    const auto* info = it != mModulePool.end() && it->second ? it->second->getInfo() : nullptr;
    if (!info) {
        return -1;
    }
    for (int i=0; i<info->outputNames.size(); ++i) {
        if (info->outputNames[i] == name) {
            return i;
        }
    }
    return -1;
}
std::vector<Express::VARP> Llm::getOutputs() const {
    return mGenerateParam->outputs;
}

bool Llm::inspectCacheLayout() {
    auto& model = mAttentionStates->model;
    if (!model.inspected) {
        const auto graph = mConfig->resource(mConfig->llm_model());
        model.load(graph.filePath(), graph.data, graph.size);
        if (!model.inspected) {
            MNN_ERROR("Cannot inspect model cache layout.\n");
        }
    }
    return model.inspected;
}

bool Llm::setPrefixCacheFile(const std::string& filename, int flag) {
    auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (sequence.busy()) {
        return false;
    }
    // Prefix cache requires kvcache_mmap. Without it mKVCacheDir is unset and
    // the disk-backed alloc in CPUKVCache::onAlloc crashes with a
    // nullptr mmap. Reject up-front instead of crashing deep in the backend.
    if (!mConfig->kvcache_mmap()) {
        MNN_ERROR(
            "setPrefixCacheFile requires kvcache_mmap=true in config. "
            "Prefix cache is a disk-backed feature; please enable kvcache_mmap.\n");
        return false;
    }

    // Before load(), the PLE state has not been allocated yet.
    if (mConfig->config_.contains("ple_ngram") || !inspectCacheLayout() || mPrefixCacheNums <= 0 ||
        !mAttentionStates->supportsPrefix(mPrefixCacheNums)) {
        mPrefixCacheMode = false;
        return false;
    }
    std::lock_guard<std::mutex> lock(prefixFileMutex());
    mPrefixSaveMode = mModule && !mConfig->tmp_path().empty() && mAttentionStates->exportGraph(*mModuleContext) != nullptr
        ? PrefixSaveMode::AfterPrefill : PrefixSaveMode::Backend;
    mPrefixCacheFileName = filename;
    mCallIndex = 0;
    mPrefixCacheMode = true;
    sequence.layerIndex = 0;
    ++sequence.prefixSessionId;

    const auto prefixPath = MNNFilePathConcat(mConfig->prefix_cache_path(), mPrefixCacheFileName);
    mIsPrefixFileExist = validatePrefixCacheFiles(prefixPath, mAttentionStates->model.requiresValueFile);
    // If the cache is deemed unusable (missing / truncated / size-mismatched /
    // partially written), wipe all related files under prefix_cache_path for this
    // filename so that the subsequent Save path starts from a clean slate.
    // This is especially important for the _sync.k / _sync.v markers, which would
    // otherwise remain and mislead the next run into thinking the cache is valid.
    // MNNRemoveFile is a no-op on non-existent files, so this is safe to run
    // unconditionally whenever mIsPrefixFileExist is false.
    if (!mIsPrefixFileExist) {
        for (int i = 0; i < mConfig->layer_nums(); i++) {
            auto base = prefixPath + "_" + std::to_string(i);
            MNNRemoveFile((base + ".k").c_str());
            MNNRemoveFile((base + ".v").c_str());
            MNNRemoveFile((base + "_sync.k").c_str());
            MNNRemoveFile((base + "_sync.v").c_str());
        }
        MNN_PRINT("Prefix cache unusable, cleaned up stale files under %s for %s\n",
                  mConfig->prefix_cache_path().c_str(), mPrefixCacheFileName.c_str());
    }

    return mIsPrefixFileExist;
}

void Llm::completePrefixWrite(const ModuleContext& context) {
    auto& sequence = *context.get<SequenceStatePolicy>();
    if (!mPrefixCacheMode || mCallIndex != 1 || mIsPrefixFileExist) {
        return;
    }
    sequence.prefixAction = SequenceStatePolicy::PrefixAction::None;
    sequence.prefixFileName = "";
    sequence.layerIndex = 0;
    CHECK_LLM_RUNNING(mContext);
    if (mPrefixSaveMode == PrefixSaveMode::AfterPrefill) {
        const auto dir = mConfig->prefix_cache_path();
        const auto& outputs = mGenerateParam->outputs;
        if (outputs.empty() || outputs[0] == nullptr || !outputs[0]->readMap<float>()) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return;
        }
        if (sequence.currentLength != mPrefixLength || !MNNCreateDir(dir.c_str()) ||
            !exportPrefixFiles(*mAttentionStates, context, MNNFilePathConcat(dir, mPrefixCacheFileName))) {
            MNN_ERROR("MNN-LLM: prefix snapshot unavailable, continuing with live state\n");
        }
        return;
    }
    if (sequence.prefixWriteFailed) {
        MNN_ERROR("MNN-LLM: skipping failed prefix snapshot\n");
        return;
    }
    const auto& outputs = mGenerateParam->outputs;
    if (outputs.empty() || !outputs.front().get() || !outputs.front()->readMap<void>()) {
        MNN_ERROR("MNN-LLM: prefix output unavailable, skipping snapshot\n");
        return;
    }
    std::lock_guard<std::mutex> lock(prefixFileMutex());
    const auto path = MNNFilePathConcat(mConfig->prefix_cache_path(), mPrefixCacheFileName);
    std::vector<std::string> markers;
    if (!validatePrefixCacheFiles(path, mAttentionStates->model.requiresValueFile, &markers) ||
        !publishPrefixMarkers(markers)) {
        MNN_ERROR("MNN-LLM: incomplete prefix snapshot, continuing with live state\n");
    }
}

bool Llm::reuse_kv() { return mConfig->reuse_kv(); }

bool Llm::preparePromptCache(const std::string& prompt) {
    if (!mConfig->prompt_cache_preserve_template()) {
        return true;
    }
    if (!mModule) {
        return false;
    }
    const auto tokens = Llm::tokenizer_encode(prompt);
    std::lock_guard<std::mutex> lock(mContext->mutex);
    const size_t cached = mContext->all_seq_len;
    auto& history = mContext->history_tokens;
    if (mModuleContext->get<SequenceStatePolicy>()->totalErased() != 0 || cached == 0 || cached >= tokens.size() ||
        cached > history.size() ||
        !std::equal(history.begin(), history.begin() + cached, tokens.begin())) {
        return false;
    }
    history.resize(cached);
    return true;
}

void Llm::syncPromptCache(const ChatMessages& chat_prompts) {
    if (mNgramEmbedding || !mConfig->prompt_cache() || chat_prompts.empty()) {
        return;
    }
    mCachedPromptText = mTokenizer->apply_chat_template(chat_prompts, false);
    if (mConfig->prompt_cache_preserve_template()) {
        mCachedPromptText = evaluatedPromptText(mCachedPromptText, mContext->history_tokens, mContext->all_seq_len,
                                              Llm::tokenizer_encode("").size(),
                                              [this](int token) { return tokenizer_decode(token); });
    } else {
        MNN::Transformer::stripThinkBlocks(mCachedPromptText);
    }
}

static inline bool needNewVar(VARP var, int axis, int seq_len, int kv_seq_len = 0) {
    if (var == nullptr) {
        return true;
    }
    if (var->getInfo()->dim[axis] != seq_len) {
        return true;
    }
    if (kv_seq_len != 0 && var->getInfo()->dim[axis + 1] != kv_seq_len) {
        return true;
    }
    return false;
}

VARP Llm::tokenEmbedding(const std::vector<int>& input_ids) {
    int hidden_size = mConfig->hidden_size();
    int seq_len = static_cast<int>(input_ids.size());

    VARP res = _Input({seq_len, 1, hidden_size}, NCHW);
    // disk embedding to save memory
    if (!mDiskEmbedding->embedding(input_ids, res->writeMap<float>())) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return nullptr;
    }
    // scale_emb is in ONNX model, not here. C++ passes raw embedding.
    return res;
}

VARP Llm::embedding(const std::vector<int>& input_ids) {
    MNN::Express::ExecutorScope s(mExecutor);
    AUTOTIME;
    auto res = tokenEmbedding(input_ids);
    if (res.get() == nullptr) {
        return nullptr;
    }
    int seq_len = static_cast<int>(input_ids.size());

    // PLE embedding lookup (gemma4). Omni::embedding overrides it for multimodal prefill.
    if (mPleEmbedding) {
        int ple_dim = mConfig->ple_embed_dim();
        float ple_scale = mConfig->ple_embed_scale();
        mPleInput = _Input({1, seq_len, ple_dim}, NCHW);
        if (!mPleEmbedding->embedding(input_ids, mPleInput->writeMap<float>())) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return nullptr;
        }
        if (ple_scale != 1.0f) {
            mPleInput = mPleInput * _Scalar<float>(ple_scale);
        }
    }
    if (mNgramEmbedding) {
        bindNgramTokens(res, input_ids);
    }
    return res;
}

void Llm::bindNgramTokens(const VARP& embeds, const std::vector<int>& ids) {
    // Lookups may be interleaved. Keep the ids only while their embedding is live, without pinning its tensor.
    for (auto& input : mPleInputs) {
        if (input.first.expired()) {
            input.first = embeds->expr().first;
            input.second = ids;
            return;
        }
    }
    mPleInputs.emplace_back(embeds->expr().first, ids);
}

void Llm::prepareNgramInput(const std::vector<int>& input_ids) {
    if (!mModule) {
        return;
    }
    const auto& info = mConfig->config_["ple_ngram"];
    const int context = mNgramEmbedding->ngramSize() - 1;
    auto& ple = *mAttentionStates->ple;
    ple.trackWindow = mConfig->config_.value("history_checkpoint", false) && inspectCacheLayout() &&
                      mAttentionStates->model.supported && !mAttentionStates->model.recurrentWriters;
    const auto& sequence = *mModuleContext->get<SequenceStatePolicy>();
    if (!mPleConvState.get() || sequence.currentLength == sequence.totalErased()) {
        ple.available = 0;
        mPleHistory.assign(context, mNgramEmbedding->eosTokenId());
        mPleConvState = _Input({1, info.value("conv_state_len", 0), info.value("conv_channels", 0)}, NCHW);
        ::memset(mPleConvState->writeMap<float>(), 0, mPleConvState->getInfo()->size * sizeof(float));
    }
    mPleInput = _Input({1, static_cast<int>(input_ids.size()), mNgramEmbedding->embedDim()}, NCHW);
    mNgramEmbedding->embedding(mPleHistory, input_ids, mPleInput->writeMap<float>());
    ple.pending = input_ids;
    ple.consumed = 0;
}

std::string Llm::tokenizer_decode(int id) {
    std::string word = mTokenizer->decode(id);
    // Fix utf-8 garbled characters
    if (word.length() == 6 && word[0] == '<' && word[word.length() - 1] == '>' && word[1] == '0' && word[2] == 'x') {
        int num = std::stoi(word.substr(3, 2), nullptr, 16);
        word    = static_cast<char>(num);
    }
    return word;
}

VARP Llm::gen_attention_mask(int seq_len) {
    MNN::Express::ExecutorScope s(mExecutor);
    int kv_seq_len = mContext->all_seq_len + seq_len;
    if (mConfig->attention_mask() == "none") {
        if (!attentionMask.get()) {
            attentionMask = _Scalar<float>(0.0f);
        }
        return attentionMask;
    }
    if (mConfig->attention_mask() == "float") {
        // Use square mask just for new generation token, save memory of attention mask
        kv_seq_len = seq_len;

        MaskRequest req;
        req.type     = AttentionMaskType::Causal;
        req.seqLen   = seq_len;
        req.kvSeqLen = kv_seq_len;
        req.rank     = 4;
        // chunk_limits needs a stable mask rank across chunked forwards.
        req.forceDense = !mValidBlockSize.empty();
        if (seq_len == 1 || (mInSpec && seq_len == mDraftLength + 1)) {
            return mMaskCache.obtain(req, mConfig->backend_type());
        }
        attentionMask = buildAttentionMask(req, mConfig->backend_type());
        return attentionMask;
    } else {
        // Reused across steps, refilled only when the shape changes.
        if (needNewVar(attentionMask, 2, seq_len, kv_seq_len)) {
            attentionMask = _Input({1, 1, seq_len, kv_seq_len}, NCHW, halide_type_of<int>());
        } else {
            return attentionMask;
        }
        fillCausalInt(attentionMask->writeMap<int>(), seq_len, kv_seq_len, mContext->all_seq_len);
        return attentionMask;
    }
}

VARP Llm::gen_position_ids(int seq_len) {
    MNN::Express::ExecutorScope s(mExecutor);
    int maxPos = mConfig->max_position_embeddings();
    if (maxPos > 0 && mContext->all_seq_len <= maxPos && mContext->all_seq_len + seq_len > maxPos) {
        MNN_PRINT("[MNN:LLM] Warning: sequence length %d exceeds max_position_embeddings (%d), output quality may degrade.\n",
                  mContext->all_seq_len + seq_len, maxPos);
    }
    if (mConfig->attention_mask() == "glm") {
        // chatglm
        if (needNewVar(positionIds, 2, seq_len)) {
            positionIds = _Input({1, 2, seq_len}, NCHW, halide_type_of<int>());
        }
        auto ptr = positionIds->writeMap<int>();
        if (seq_len == 1) {
            ptr[0] = mContext->all_seq_len - mContext->gen_seq_len - 2;
            ptr[1] = mContext->gen_seq_len + 1;
        } else {
            for (int i = 0; i < seq_len - 1; i++) {
                ptr[i]           = i;
                ptr[seq_len + i] = 0;
            }
            ptr[seq_len - 1]     = seq_len - 2;
            ptr[2 * seq_len - 1] = 1;
        }
        return positionIds;
    } else {
        bool is_glm2 = mConfig->attention_mask() == "glm2";
        if (seq_len == 1) {
            auto ptr = mPositionIdsVarVec[0]->writeMap<int>();
            ptr[0] = is_glm2 ? mContext->gen_seq_len : mContext->all_seq_len;
            if (mConfig->is_mrope()) {
                for (int axis = 1; axis < mConfig->mrope_axes(); axis++) {
                    ptr[axis] = ptr[0];
                }
            }
            return mPositionIdsVarVec[0];
        }
        if (mPositionIdsVarVec.size() > 1 && seq_len == mDraftLength + 1) {
            auto ptr = mPositionIdsVarVec[1]->writeMap<int>();
            for (int i = 0; i < seq_len; i++) {
                ptr[i] = i + mContext->all_seq_len;
            }
            if (mConfig->is_mrope()) {
                for (int axis = 1; axis < mConfig->mrope_axes(); axis++) {
                    ::memcpy(ptr + axis * seq_len, ptr, seq_len * sizeof(int));
                }
            }
            return mPositionIdsVarVec[1];
        }

        if (mConfig->is_mrope()) {
            positionIds = _Input({mConfig->mrope_axes(), seq_len}, NCHW, halide_type_of<int>());
            auto ptr = positionIds->writeMap<int>();
            for (int axis = 0; axis < mConfig->mrope_axes(); axis++) {
                for (int i = 0; i < seq_len; i++) {
                    ptr[axis * seq_len + i] = i + mContext->all_seq_len;
                }
            }
            return positionIds;
        }

        positionIds = _Input({1, seq_len}, NCHW, halide_type_of<int>());
        auto ptr = positionIds->writeMap<int>();
        if (seq_len == 1) {
            ptr[0] = is_glm2 ? mContext->gen_seq_len : mContext->all_seq_len;
        } else {
            for (int i = 0; i < seq_len; i++) {
                ptr[i] = i + mContext->all_seq_len;
            }
        }
        return positionIds;
    }
}

bool Llm::is_stop(int token_id) {
    CHECK_LLM_RUNNING_RET(mContext, true);
    bool stop = !mConfig->ignore_eos() && mTokenizer->is_stop(token_id);
    if (stop) {
        mContext->status = LlmStatus::NORMAL_FINISHED;
    }
    return stop;
}
} // namespace Transformer
} // namespace MNN
