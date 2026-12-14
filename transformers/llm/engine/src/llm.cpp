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

#include "prompt_cache_utils.hpp"
#include <MNN/AutoTime.hpp>
#include "core/TensorUtils.hpp"
#include "core/AttentionCommon.hpp"
#include "cpp/ExprDebug.hpp"
#include "llm/llm.hpp"
#include "kvmeta.hpp"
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
#include "core/SharedAttentionModule.hpp"

// 0: no debug, 1: test op time, 2: print tensor info, 3: print tensor in output
#define DEBUG_MODE 0
//#define DEBUG_IMAGE

namespace MNN {
using namespace Express;
namespace Transformer {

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
    MNN::Express::ExecutorScope scope(mExecutor);
    mGenerateParam->prefillTrunk.reset();
    mGenerateParam->skipPrefillLogits = false;
    auto config = ujson::json::parse(content);
    mConfig->config_.merge(config);
    if (mSampler) {
        mSampler->setConfig(mConfig);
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

    /* 'quant_qkv' is deprecated, use 'attention_mode '*/
    int legacyAttentionMode = mConfig->config_.value("quant_qkv", 8); // compatibility
    int attentionMode = mConfig->config_.value("attention_mode", legacyAttentionMode); // try to read 'attention_mode'

    // 3. 设置 Hint
    rtg->setHint(MNN::Interpreter::ATTENTION_OPTION, attentionMode);
    if (mConfig->reuse_kv() && attentionMode == 10) {
        rtg->setHint(MNN::Interpreter::ATTENTION_OPTION, 9);
    }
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

    if (!mllm) {
        rtg->setHintPtr(Interpreter::KVCACHE_INFO, mMeta.get());
    }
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
static bool canSpecDecode(std::shared_ptr<Express::Module> module) {
    bool canSpec = false;
    auto info = module->getInfo();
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

void Llm::setSpeculativeConfig() {
#if MNN_LLM_SUPPORT_SPECULATIVE_DECODING
    auto specultive_type = mConfig->speculative_type();
    if(!specultive_type.empty()) {
        if(!canSpecDecode(mModule)) {
            mInSpec = false;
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
    // Must release old module before runtime, because module's Execution objects
    // reference Backend owned by RuntimeManager. Releasing runtime first would
    // destroy the Backend, causing use-after-free when module destructor runs.
    mGenerateParam->prefillTrunk.reset();
    mGenerateParam->skipPrefillLogits = false;
    mModulePool.clear();
    mModule.reset();
    mMaskCache.clear();
    initRuntime();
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
    if(mConfig->speculative_type() == "mtp") {
        needHiddenState = true;
    }
#endif
    if (needHiddenState) {
        outputNames.emplace_back("hidden_states");
    }

    if (mConfig->has_deepstack()) {
        inputNames.emplace_back("deepstack_embeds");
    }
    if (mConfig->has_ple()) {
        inputNames.emplace_back("ple_embeddings");
    }
    mModule.reset(
        mConfig->loadModule(inputNames, outputNames, model_path, mRuntimeManager, &module_config, weight_path));
    if(nullptr == mModule) {
        MNN_ERROR("[Error]: Load module failed, please check model.\n");
        if(outputNames.size() > 1) {
            MNN_ERROR("[Warning]: Set module multi outputs, please double check.\n");
        }
        return false;
    }
    // Unsupported graphs keep the complete-model path before any KV execution.
    if (mConfig->config_.value("prefill_skip_logits", false) && mBlockSize > 0 && mValidBlockSize.empty() &&
        mConfig->backend_type() == "cpu" && mConfig->thread_num() == 1 && mConfig->is_single() &&
        !mConfig->all_logits() && !needHiddenState && outputNames.size() == 1 && mBaseModule == nullptr &&
        mConfig->speculative_type().empty() && !mConfig->is_visual() && !mConfig->is_audio() &&
        !mConfig->has_talker() && !mConfig->has_deepstack() && !mConfig->has_ple() && !mConfig->is_mrope()) {
        Module::Config trunkConfig = module_config;
        trunkConfig.base = mModule.get();
        mRuntimeManager->setExternalFile(weight_path);
        SharedAttentionOwners owners{mModule, mRuntimeManager, mMeta, mExecutor};
        mGenerateParam->prefillTrunk.reset(loadSharedAttentionModule(inputNames, {"hidden_states"}, model_path.c_str(),
                                                                  owners, &trunkConfig));
        mRuntimeManager->setExternalFile("");
    }
    // set speculative decoding params
    setSpeculativeConfig();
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
        mModulePool[std::make_pair(verify_length, true)].reset(Module::clone(mModule.get()));
    }
#endif

    // autoregressive decode module
    mModulePool[std::make_pair(1, false)].reset(Module::clone(mModule.get()));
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
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (type != OP_ENCODER_NUMBER) {
        MNN_ERROR("tuning type not supported\n");
        return;
    }
    // FIXME: Currently OpenCL Don't support KVMeta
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
                mMeta->spec_block = decode_seq;
            }
            auto outputs = forwardVec(input_ids);
            mMeta->spec_block = 0; // before any early return: a stale tag breaks the next prefill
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
    setKVCacheInfo(0, getCurrentHistory());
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
    if (remove > mMeta->previous) {
        remove = mMeta->previous;
    }

    mMeta->remove = remove;
    mMeta->reserve = reserve;
    mMeta->n_reserve = n_reserve;
    mMeta->add = add;
}

std::vector<Express::VARP> Llm::forwardRaw(Express::VARP hiddenState, Express::VARP mask, Express::VARP inputPos, Express::VARPS extraArgs) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<Express::VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    
    Express::VARP logitsIndex;
    bool inDecode = mContext->gen_seq_len > 0;
    bool isAllLogists = mConfig->all_logits() ? true : (inDecode ? mInSpec : false);
    auto seqLen = hiddenState->getInfo()->dim[mSeqLenIndex];
    int seqLenKey = inDecode ? hiddenState->getInfo()->dim[mSeqLenIndex] : mPrefillKey;
    isAllLogists = seqLenKey == 1 ? false : isAllLogists;
    auto moduleKey = std::make_pair(seqLenKey, isAllLogists);
    std::shared_ptr<Module> selectModule = mModule;
    if (mValidBlockSize.empty()) {
        if(mModulePool.find(moduleKey) == mModulePool.end()) {
            MNN_PRINT("Warning: module need new clone, cloning now.\n");
            mRuntimeManager->setHintPtr(Interpreter::KVCACHE_INFO, mMeta.get());
            mModulePool[moduleKey].reset(Module::clone(mModule.get()));
        }
        selectModule = mModulePool[moduleKey];
    }

    if (mGenerateParam->skipPrefillLogits && !inDecode && mGenerateParam->prefillTrunk) {
        selectModule = mGenerateParam->prefillTrunk;
    }
    if (isAllLogists) {
        logitsIndex = logitsAllIdx;
    } else {
        logitsIndex = logitsLastIdx;
    }
    if (mMeta->add != seqLen) {
        // Has Pad, need all logits
        logitsIndex = logitsAllIdx;
    }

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
    std::vector<Express::VARP> outputs = selectModule->onForward(inputs);

    if (outputs.empty()) {
        MNN_ERROR("[Error]: onForward returned no outputs. seqLen=%d, inDecode=%d, inputs=%zu, moduleKey=(%d,%d)\n",
                  seqLen, (int)inDecode, inputs.size(), seqLenKey, (int)isAllLogists);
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
                return outputs;
            }
        }
        if (!mAsync) {
            ((MNN::Tensor*)(outputs[0]->getTensor()))->wait(Tensor::MAP_TENSOR_READ, true);
        }
    }
    mGenerateParam->input_embeds = hiddenState;
    mGenerateParam->outputs = outputs;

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
    mMeta->sync();
    return outputs;
}

VARP Llm::forward(const std::vector<int>& input_ids, bool is_prefill) {
    MNN::Express::ExecutorScope s(mExecutor);
    auto hidden_states = embedding(input_ids);
    if(hidden_states == nullptr) {
        return nullptr;
    }
    return forward(hidden_states);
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
    MNN::Express::ExecutorScope s(mExecutor);
    auto input_embeds = embedding(input_ids);
    auto outputs = forwardVec(input_embeds);
    return outputs;
}

std::vector<VARP> Llm::forwardVec(MNN::Express::VARP input_embeds) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    
    int seq_len         = input_embeds->getInfo()->dim[mSeqLenIndex];
    // Prepare PLE extra arg
    Express::VARPS extraArgs;
    if (mPleInput.get()) {
        extraArgs.push_back(mPleInput);
    }
    if (0 == mBlockSize) {
        mMeta->add = seq_len;
        auto attention_mask = gen_attention_mask(seq_len);
        auto position_ids = gen_position_ids(seq_len);
        auto res = forwardRaw(input_embeds, attention_mask, position_ids, extraArgs);
        return res;
    }
    // For decode can't support seq_len <= mBlockSize
    MNN_ASSERT(mContext->gen_seq_len <= 0 || seq_len <= mBlockSize);
    auto blockNumber = seq_len / mBlockSize;
    auto blockRemain = seq_len % mBlockSize;
    std::vector<VARP> logits;
    std::vector<VARP> embeddings;
    auto blockSize = mBlockSize;
    INTS sizeSplits;
    if (0 < blockNumber) {
        sizeSplits.resize(blockNumber);
        for (int i=0; i<blockNumber; ++i) {
            sizeSplits[i] = blockSize;
        }
        if (blockRemain > 0) {
            sizeSplits.emplace_back(blockRemain);
        }
    }
    if (sizeSplits.size() > 1) {
        embeddings = MNN::Express::_Split(input_embeds, sizeSplits);
    } else {
        embeddings = {input_embeds};
    }
    int addSize = blockSize;
    // Split PLE if needed
    std::vector<VARP> pleChunks;
    if (mPleInput.get() && sizeSplits.size() > 1) {
        pleChunks = MNN::Express::_Split(mPleInput, sizeSplits, 1); // split on seq_len dim (dim=1)
    } else if (mPleInput.get()) {
        pleChunks = {mPleInput};
    }
    for (int i=0; i<blockNumber; ++i) {
        logits.clear();
        mMeta->add = blockSize;
        auto embed = embeddings[i];
        auto attention_mask = gen_attention_mask(blockSize);
        auto position_ids = gen_position_ids(blockSize);
        Express::VARPS blockExtraArgs;
        if (!pleChunks.empty()) blockExtraArgs.push_back(pleChunks[i]);
        logits = forwardRaw(embed, attention_mask, position_ids, blockExtraArgs);
        if(logits.empty()) {
            return logits;
        }
        updateContext(blockSize, 0);
    }
    bool hasPad = false;
    if (blockRemain != 0) {
        logits.clear();
        mMeta->add = blockRemain;
        addSize = blockRemain;
        int forwardSize = blockRemain;
        input_embeds = embeddings[embeddings.size()-1];
        if (!mValidBlockSize.empty()) {
            forwardSize = mValidBlockSize[mValidBlockSize.size()-1];
            for (int j=mValidBlockSize.size()-2; j>=0; --j) {
                if (mValidBlockSize[j] < blockRemain) {
                    break;
                }
                forwardSize = mValidBlockSize[j];
            }
            if (blockRemain < forwardSize) {
                // Pad
                hasPad = true;
                auto dim = input_embeds->getInfo()->dim;
                dim[mSeqLenIndex] = forwardSize;
                auto newEmbed = _Input(dim, NCHW);
                ::memcpy(newEmbed->writeMap<void>(), input_embeds->readMap<void>(), input_embeds->getInfo()->size * sizeof(float));
                ::memset(newEmbed->writeMap<float>() + input_embeds->getInfo()->size, 0, (newEmbed->getInfo()->size - input_embeds->getInfo()->size) * sizeof(float));
                input_embeds = newEmbed;
            }
        }
        auto attention_mask = gen_attention_mask(forwardSize);
        auto position_ids = gen_position_ids(forwardSize);
        Express::VARPS remainExtraArgs;
        if (!pleChunks.empty()) remainExtraArgs.push_back(pleChunks.back());
        logits = forwardRaw(input_embeds, attention_mask, position_ids, remainExtraArgs);
        if(logits.empty()) {
            return logits;
        }
    }
    updateContext(-blockSize * blockNumber, 0);
    if (hasPad) {
        auto logitSize = logits[0]->getInfo()->dim[2];
        // encode
        mGenerateParam->validLogitStart = ((int)addSize - 1) * logitSize;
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
    auto logitsShape = logits->getInfo()->dim;
    if (offset && size) {
        MNN_ASSERT(logits->getInfo()->size >= offset + size);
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

void Llm::reset() {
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
    mMeta->remove = mMeta->previous;
    mCachedPromptText.clear();
}

void Llm::generate_init(std::ostream* os, const char* end_with) {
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
        mMeta->remove = mMeta->previous;
    }
    if (mGenerationStrategy) {
        mGenerationStrategy->reset();
    }
    if(mContext->status != LlmStatus::NOT_LOADED) {
        mContext->status = LlmStatus::RUNNING;
    }
}

size_t Llm::getCurrentHistory() const {
    return mMeta->previous;
}
void Llm::eraseHistory(size_t begin, size_t end) {
    if (0 == end) {
        end = mMeta->previous;
    }
    if (end > mMeta->previous || begin >= end) {
        MNN_ERROR("Invalid erase range history larger than current\n");
        return;
    }
    if (mMeta->remove != 0) {
        MNN_ERROR("MNN-LLM: erase history hasn't been executed by response, override erase info\n");
    }
    if (begin > 0 || end < mMeta->previous) {
        if (mHasLinearAttention < 0) {
            bool graphValid = false;
            const auto graph = mConfig->resource(mConfig->llm_model());
            const bool hasLinear = modelHasLinearAttention(graph.filePath(), graph.data, graph.size, &graphValid);
            if (!graphValid) {
                MNN_ERROR("Cannot inspect model graph for partial history removal.\n");
                return;
            }
            mHasLinearAttention = hasLinear ? 1 : 0;
        }
        if (mHasLinearAttention == 1 && replayKeptHistory(begin, end)) {
            return;
        }
    }
    mMeta->remove = mMeta->previous - begin;
    int revertNumber = 0;
    if (end != mMeta->previous) {
        mMeta->reserveHost.resize(2);
        mMeta->reserve = mMeta->reserveHost.data();
        mMeta->n_reserve = 1;
        mMeta->reserve[0] = end - begin;
        mMeta->reserve[1] = mMeta->previous - end;
        revertNumber = mMeta->reserve[1];
    }
    mContext->all_seq_len = mMeta->previous - mMeta->remove + revertNumber;
    // FIXME: support history_tokens erease the tokens with correct position
    if(revertNumber == 0 && mMeta->remove <  mContext->history_tokens.size()){
        std::lock_guard<std::mutex> _l(mContext->mutex);
        mContext->history_tokens.resize(mContext->history_tokens.size() - mMeta->remove);
    }
}

// Linear-attention state folds every past token and cannot drop a span, so the kept tokens are prefilled again
// from an empty state. Returns false, leaving everything untouched, when the tokens cannot be replayed.
bool Llm::replayKeptHistory(size_t begin, size_t end) {
    if (mContext->status == LlmStatus::NOT_LOADED || mContext->status == LlmStatus::INTERNAL_ERROR) {
        return false;
    }
    const size_t previous = mMeta->previous;
    std::vector<int> kept;
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        if (mContext->history_tokens.size() < previous) {
            MNN_ERROR("MNN-LLM: linear attention needs the full token history to erase part of it\n");
            return false;
        }
        kept.assign(mContext->history_tokens.begin(), mContext->history_tokens.begin() + begin);
        kept.insert(kept.end(), mContext->history_tokens.begin() + end, mContext->history_tokens.begin() + previous);
    }
    if (!prepareHistoryReplay(kept)) {
        MNN_ERROR("MNN-LLM: linear attention cannot erase part of a multimodal history; erase all of it instead\n");
        return false;
    }
    MNN::Express::ExecutorScope s(mExecutor);
    auto embeds = embedding(kept);
    if (embeds == nullptr) {
        return false;
    }
    const auto status = mContext->status;
    const int genSeqLen = mContext->gen_seq_len;
    // A cancelled or finished generation must not block the rebuild; zero gen_seq_len selects the prefill module.
    mContext->status = LlmStatus::RUNNING;
    mContext->gen_seq_len = 0;
    mContext->all_seq_len = 0;
    mMeta->remove = previous;
    mMeta->reserve = nullptr;
    mMeta->n_reserve = 0;
    auto outputs = forwardVec(embeds);
    mContext->gen_seq_len = genSeqLen;
    std::lock_guard<std::mutex> _l(mContext->mutex);
    if (outputs.empty()) {
        // Leave a pending full reset so the next prefill starts from an empty, consistent history.
        mMeta->remove = mMeta->previous;
        mContext->history_tokens.clear();
        return true;
    }
    mContext->status = status;
    updateContext((int)kept.size(), 0);
    mContext->history_tokens = std::move(kept);
    return true;
}

bool Llm::stoped() {
    return is_stop(mContext->current_token);
}

void Llm::generate(int max_token) {
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (is_stop(mContext->current_token)) {
        return;
    }
    // Enable record queue during decode for better performance
    if (mConfig->backend_type() == "opencl") {
        mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 512);
    }
    mGenerateParam->max_new_tokens = max_token;
    mGenerationStrategy->generate(*mGenerateParam);
}

std::vector<int> Llm::generate(const std::vector<int>& input_ids, int max_tokens) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
    MNN::Express::ExecutorScope s(mExecutor);
    if (max_tokens < 0) {
        max_tokens = mConfig->max_new_tokens();
    }

    bool passExecute = false;
    if(mPrefixCacheMode) {
        mCallIndex++;

        // first time execute generate function
        if(mCallIndex == 1) {
            passExecute = mIsPrefixFileExist;

            if(!mIsPrefixFileExist) {
                // save prefix kvcache file
                mMeta->file_name = mPrefixCacheFileName;
                mMeta->file_flag = KVMeta::PendingWrite; // write
            } else {
                // first time and cachefile exist, pass this time
            }
            mPrefixLength = input_ids.size();
        }
        // second time execute generate function
        else if(mCallIndex == 2) {
            // second time and cachefile exist, load prefix file
            if(mIsPrefixFileExist) {
                mMeta->file_name = mPrefixCacheFileName;
                mMeta->file_flag = KVMeta::PendingRead; // read
                mMeta->seqlen_in_disk = mPrefixLength; // set_length
            }
        }
    }

    KVMeta::CapacityScope capacityScope(mMeta.get(), input_ids.size(), max_tokens);
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        mContext->history_tokens.insert(mContext->history_tokens.end(), input_ids.begin(), input_ids.end()); // push to history_ids_
    }
    if(!passExecute) {
        if (0 == mBlockSize || input_ids.size() <= mBlockSize) {
            auto hidden_states = embedding(input_ids);
            if(hidden_states == nullptr) {
                return {};
            }
            auto result = generate(hidden_states, max_tokens);
            completePrefixWrite();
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
            const bool skipLogits = i + 1 < loop_size && mGenerateParam->prefillTrunk && !mPrefixCacheMode &&
                mMeta->file_flag == KVMeta::NoChange && !mConfig->all_logits() &&
                !mConfig->config_.value("hidden_states", false);
            mGenerateParam->skipPrefillLogits = skipLogits;
            generate(input_embeds, 0);
            mGenerateParam->skipPrefillLogits = false;
            if (skipLogits && mContext->status != LlmStatus::RUNNING) {
                return mContext->output_tokens;
            }
        }
        completePrefixWrite();
    } else {
        // update states
        updateContext((int)input_ids.size(), 0);
    }

    generate(max_tokens);
    mContext->prompt_len = static_cast<int>(input_ids.size());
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
    CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
    MNN::Express::ExecutorScope s(mExecutor);
    
    if (max_tokens < 0) {
        max_tokens = mConfig->max_new_tokens();
    }
    int seqLen = input_embeds->getInfo()->dim[mSeqLenIndex];
    KVMeta::CapacityScope capacityScope(mMeta.get(), seqLen, max_tokens);
    mContext->prompt_len = seqLen;

    // Disable record queue during prefill for better performance
    if (mConfig->backend_type() == "opencl") {
        mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 0);
    }
    Timer _t;
    auto outputs = forwardVec(input_embeds);
    if(mGenerateParam->outputs.size() < 1) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return {};
    }
    updateContext(seqLen, 0);
    mContext->prefill_us += _t.durationInUs();
    MNN::Express::ExecutorScope::Current()->gc(); // after prefill

    // Clear file_flag after prefill, before the decode loop. Otherwise each
    // L=1 decode step re-enters op-level PendingWrite and overwrites the
    // on-disk prefix with post-decode state.
    //
    // The max_tokens > 0 gate distinguishes the two call paths:
    //   non-chunked (max_tokens > 0, prefill+decode in one call): clear here
    //   chunked (max_tokens == 0 per chunk): don't clear — chunks 2..N must
    //   keep writing; completePrefixWrite() in the caller clears after the loop.
    if (mPrefixCacheMode && mCallIndex == 1 && mMeta->file_flag == KVMeta::PendingWrite && max_tokens > 0) {
        mMeta->file_name = "";
        mMeta->file_flag = KVMeta::NoChange;
        mMeta->layer_index = 0;
    }

    // prefix cache mode and response second time
    if(mPrefixCacheMode && mCallIndex == 2) {
        if(mIsPrefixFileExist) {
            // when cachefile exist, after second time prefill, updata previous length
            mMeta->previous += mMeta->seqlen_in_disk;
        }
        // recover meta status
        mMeta->seqlen_in_disk = 0;
        mMeta->file_name = "";
        mMeta->file_flag = KVMeta::NoChange;
        mMeta->layer_index = 0;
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
        // Enable record queue during decode for better performance
        if (mConfig->backend_type() == "opencl") {
            mRuntimeManager->setHint(MNN::Interpreter::OP_ENCODER_NUMBER_FOR_COMMIT, 512);
        }
        mGenerateParam->max_new_tokens = max_tokens;
        mGenerationStrategy->generate(*mGenerateParam);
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
    CHECK_LLM_RUNNING(mContext);
    MNN::Express::ExecutorScope s(mExecutor);
    if (chat_prompts.empty()) {
        return;
    }
    std::string prompt = apply_chat_template(chat_prompts);
    const bool add_special_tokens = mTokenizer->chat_template().empty();

    // Prompt cache: compare current prompt text against the previous turn's to
    // find the common prefix, then only tokenize and prefill the new suffix.
    if (mConfig->prompt_cache() && !mCachedPromptText.empty()) {
        // Use add_generation_prompt=false for comparison to avoid enable_thinking
        // asymmetry: the template adds <think> to the LAST assistant message only
        // when true. Using false renders all messages consistently.
        std::string prompt_for_compare = mTokenizer->apply_chat_template(chat_prompts, false);
        size_t text_common = 0;
        size_t text_max = std::min(mCachedPromptText.size(), prompt_for_compare.size());
        while (text_common < text_max && mCachedPromptText[text_common] == prompt_for_compare[text_common])
            text_common++;

        // If history was trimmed (text_common < cached), fall back to full
        // re-prefill rather than conditioning on stale KV entries.
        if (text_common < mCachedPromptText.size() || !preparePromptCache(prompt)) {
            // History was trimmed — clear all stale state and do full re-prefill.
            mCachedPromptText.clear();
            mContext->all_seq_len = 0;
            {
                std::lock_guard<std::mutex> _l(mContext->mutex);
                mContext->history_tokens.clear();
            }
            mMeta->remove = mMeta->previous;
            std::vector<int> input_ids = tokenizer_encode(prompt, add_special_tokens);
            size_t history_before = input_ids.size(); // generate() pushes these first
            response(input_ids, os, end_with, max_new_tokens);
            if (mConfig->prompt_cache()) {
                updateCachedPromptText(chat_prompts, history_before);
            }
            return;
        }

        // Tokenize the full prompt and split at a token boundary rather than
        // tokenizing a text substring (which can land mid-token for BPE/UTF-8).
        std::vector<int> full_tokens = tokenizer_encode(prompt, add_special_tokens);
        // Template control tokens correspond to text bytes; only skip automatically inserted tokens.
        size_t prefix_count = tokenizer_encode("", add_special_tokens).size();
        size_t char_pos = 0;
        size_t token_split = prefix_count; // start after prefix tokens
        for (size_t i = prefix_count; i < full_tokens.size(); i++) {
            std::string piece = tokenizer_decode(full_tokens[i]);
            if (char_pos + piece.size() > text_common)
                break;
            char_pos += piece.size();
            token_split++;
        }
        std::vector<int> delta(full_tokens.begin() + token_split, full_tokens.end());
        MNN_PRINT("[prompt_cache] cached=%d, compare=%d, common=%d, token_split=%d, delta=%d\n",
                  (int)mCachedPromptText.size(), (int)prompt_for_compare.size(), (int)text_common, (int)token_split,
                  (int)delta.size());

        // Save/restore KV state across generate_init — only the delta path
        // should preserve KV; other response() overloads clear as normal.
        // Also preserve mMeta->remove so that a pending eraseHistory() (from
        // a prior cancelled decode) is not silently cleared before sync().
        int saved_all_seq_len = mContext->all_seq_len;
        std::vector<int> saved_history;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            saved_history = std::move(mContext->history_tokens);
        }
        size_t saved_previous = mMeta->previous;
        size_t saved_remove = mMeta->remove;
        generate_init(os, end_with);
        mContext->all_seq_len = saved_all_seq_len;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->history_tokens = std::move(saved_history);
        }
        mMeta->previous = saved_previous;
        mMeta->remove = saved_remove;
        CHECK_LLM_RUNNING(mContext);
        // history_before must account for the delta tokens that generate()
        // pushes into history_tokens before decode starts, so that
        // updateCachedPromptText only sees the assistant response tokens.
        size_t history_before = mContext->history_tokens.size() + delta.size();
        generate(delta, max_new_tokens);

        // Update cache after generation so non-Android callers (llm_demo,
        // mls) don't need to call syncPromptCache() externally.
        updateCachedPromptText(chat_prompts, history_before);
    } else {
        // First turn or prompt_cache disabled: full tokenization, full prefill.
        // Clear any existing KV state before a full re-prefill. generate_init()
        // only clears KV when reuse_kv=false, so handle reuse_kv=true here.
        if (mContext->all_seq_len > 0) {
            mContext->all_seq_len = 0;
            {
                std::lock_guard<std::mutex> _l(mContext->mutex);
                mContext->history_tokens.clear();
            }
            mMeta->remove = mMeta->previous;
        }
        std::vector<int> input_ids = tokenizer_encode(prompt, add_special_tokens);
        // history_before accounts for input_ids that generate() pushes first
        size_t history_before = input_ids.size();
        response(input_ids, os, end_with, max_new_tokens);
        if (mConfig->prompt_cache()) {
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
    for (size_t i = history_before; i < mContext->history_tokens.size(); i++) {
        int tok = mContext->history_tokens[i];
        if (mTokenizer->is_stop(tok))
            continue;
        response_text += tokenizer_decode(tok);
    }
    if (!response_text.empty()) {
        msgs_with_response.emplace_back("assistant", response_text);
    }
    syncPromptCache(msgs_with_response);
}

Llm::Llm(std::shared_ptr<LlmConfig> config) : mConfig(config) {
    MNN::BackendConfig backendConfig;
    mExecutor = MNN::Express::Executor::newExecutor(MNN_FORWARD_CPU, backendConfig, 1);
    mContext.reset(new LlmContext);
    mMeta.reset(new KVMeta);
    mMeta->layer_nums = mConfig->layer_nums();
    // KV-shared layers reuse their owner's cache file.
    mPrefixCacheNums = mConfig->layer_nums() - mConfig->num_kv_shared_layers();
    mMeta->attn_scale = mConfig->attn_scale();
    mGenerateParam.reset(new GenerationParams);
    mGenerateParam->timeout_ms = mConfig->timeout_ms();
}

Llm::~Llm() {
#if DEBUG_MODE == 1
    if (nullptr != gTimeTraceInfo) {
        gTimeTraceInfo->dump();
    }
#endif
    {
        MNN::Express::ExecutorScope scope(mExecutor);
        mGenerateParam.reset();
        mSampler.reset();
        mModulePool.clear();
        mModule.reset();
        mRuntimeManager.reset();
        mProcessorRuntimeManager.reset();
    }
    mExecutor.reset();
}
int Llm::getOutputIndex(const std::string& name) const {
    if (mModulePool.empty()) {
        return -1;
    }
    auto info = mModulePool.begin()->second->getInfo();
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

bool Llm::setPrefixCacheFile(const std::string& filename, int flag) {
    // Prefix cache requires kvcache_mmap. Without it mKVCacheDir is unset and
    // the disk-backed alloc in CPUKVCacheManager::onAlloc crashes with a
    // nullptr mmap. Reject up-front instead of crashing deep in the backend.
    if (!mConfig->kvcache_mmap()) {
        MNN_ERROR(
            "setPrefixCacheFile requires kvcache_mmap=true in config. "
            "Prefix cache is a disk-backed feature; please enable kvcache_mmap.\n");
        return false;
    }

    mPrefixCacheFileName = filename;
    mCallIndex = 0;
    mPrefixCacheMode = true;
    mMeta->layer_index = 0;
    ++mMeta->prefix_session_id;

    mIsPrefixFileExist = true;
    // check kvcache, validate file existence
    for(int i = 0; i < mPrefixCacheNums; i++) {
        auto k_file = MNNFilePathConcat(mConfig->prefix_cache_path(), mPrefixCacheFileName) + "_" + std::to_string(i) + "_sync.k";
        if(!MNNFileExist(k_file.c_str())) {
            mIsPrefixFileExist = false;
            break;
        }
    }

    if (mIsPrefixFileExist) {
        bool graphValid = false;
        const auto graph = mConfig->resource(mConfig->llm_model());
        mIsPrefixFileExist = validatePrefixCacheFiles(
            graph.filePath(), MNNFilePathConcat(mConfig->prefix_cache_path(), mPrefixCacheFileName), mPrefixCacheNums,
            graph.data, graph.size, &graphValid);
        if (!graphValid) {
            MNN_ERROR("Cannot validate model graph or prefix cache layer layout.\n");
            mPrefixCacheMode = false;
            return false;
        }
    }

    // If the cache is deemed unusable (missing / truncated / size-mismatched /
    // partially written), wipe all related files under prefix_cache_path for this
    // filename so that the subsequent PendingWrite path starts from a clean slate.
    // This is especially important for the _sync.k / _sync.v markers, which would
    // otherwise remain and mislead the next run into thinking the cache is valid.
    // MNNRemoveFile is a no-op on non-existent files, so this is safe to run
    // unconditionally whenever mIsPrefixFileExist is false.
    if (!mIsPrefixFileExist) {
        for (int i = 0; i < mConfig->layer_nums(); i++) {
            auto base = MNNFilePathConcat(mConfig->prefix_cache_path(), mPrefixCacheFileName) + "_" + std::to_string(i);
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

void Llm::completePrefixWrite() {
    if (!mPrefixCacheMode || mCallIndex != 1 || mIsPrefixFileExist) {
        return;
    }
    mMeta->file_flag = KVMeta::NoChange;
    mMeta->file_name = "";
    mMeta->layer_index = 0;
    CHECK_LLM_RUNNING(mContext);
    // Create sync files to mark prefix cache as valid
    auto prefixDir = mConfig->prefix_cache_path();
    for (int i = 0; i < mPrefixCacheNums; i++) {
        auto base = MNNFilePathConcat(prefixDir, mPrefixCacheFileName) + "_" + std::to_string(i);
        auto k_file = base + ".k";
        if (MNNFileExist(k_file.c_str())) {
            auto k_sync = base + "_sync.k";
            auto fd = MNNCreateFile(k_sync.c_str());
            if (fd != INVALID_FILE) { MNNCloseFile(fd); }
        }
        auto v_file = base + ".v";
        if (MNNFileExist(v_file.c_str())) {
            auto v_sync = base + "_sync.v";
            auto fd = MNNCreateFile(v_sync.c_str());
            if (fd != INVALID_FILE) { MNNCloseFile(fd); }
        }
    }
}

bool Llm::reuse_kv() { return mConfig->reuse_kv(); }

bool Llm::preparePromptCache(const std::string& prompt) {
    if (!mConfig->prompt_cache_preserve_template()) {
        return true;
    }
    const auto tokens = Llm::tokenizer_encode(prompt);
    const size_t cached = mContext->all_seq_len;
    std::lock_guard<std::mutex> lock(mContext->mutex);
    auto& history = mContext->history_tokens;
    if (mMeta->remove != 0 || cached == 0 || cached >= tokens.size() || cached > history.size() ||
        !std::equal(history.begin(), history.begin() + cached, tokens.begin())) {
        return false;
    }
    history.resize(cached);
    return true;
}

void Llm::syncPromptCache(const ChatMessages& chat_prompts) {
    if (!mConfig->prompt_cache() || chat_prompts.empty())
        return;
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

VARP Llm::embedding(const std::vector<int>& input_ids) {
    MNN::Express::ExecutorScope s(mExecutor);
    AUTOTIME;
    int hidden_size = mConfig->hidden_size();
    int seq_len = static_cast<int>(input_ids.size());

    VARP res = _Input({seq_len, 1, hidden_size}, NCHW);
    // disk embedding to save memory
    mDiskEmbedding->embedding(input_ids, res->writeMap<float>());
    // scale_emb is in ONNX model, not here. C++ passes raw embedding.

    // PLE embedding lookup (gemma4). Omni::embedding overrides it for multimodal prefill.
    if (mPleEmbedding) {
        int ple_dim = mConfig->ple_embed_dim();
        float ple_scale = mConfig->ple_embed_scale();
        mPleInput = _Input({1, seq_len, ple_dim}, NCHW);
        mPleEmbedding->embedding(input_ids, mPleInput->writeMap<float>());
        if (ple_scale != 1.0f) {
            mPleInput = mPleInput * _Scalar<float>(ple_scale);
        }
    }
    return res;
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
    if (mConfig->attention_mask() == "float") {
        // full and sliding mix, using normal mask
        if (mConfig->attention_type() == "mix") {
            // Plane 0 full causal, plane 1 sliding window; the graph picks one per layer.
            MaskRequest req;
            req.seqLen   = seq_len;
            req.kvSeqLen = kv_seq_len;
            req.rank     = 4;  // -> {2, 1, 1, seq_len, kv_seq_len}
            MaskPlane full;
            full.type = AttentionMaskType::Causal;
            MaskPlane sliding;
            sliding.type          = AttentionMaskType::SlidingWindow;
            sliding.slidingWindow = mConfig->sliding_window();
            attentionMask = buildTwoPlaneMask(req, full, sliding);
            return attentionMask;
        }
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
