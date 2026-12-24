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
#include "core/Backend.hpp"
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
    if (!mTokenizer) {
        return;
    }
    if (!mConfig->config_.contains("jinja")) {
        // Older Qwen2.5-VL exports declare ChatML per role instead of embedding a tokenizer template.
        const auto& config = mConfig->config_;
        if (mTokenizer->chat_template().empty() && mConfig->is_visual() && mConfig->bos().empty() &&
            config.value("system_prompt_template", "") == "<|im_start|>system\n%s<|im_end|>\n" &&
            config.value("user_prompt_template", "") == "<|im_start|>user\n%s<|im_end|>\n" &&
            config.value("assistant_prompt_template", "") == "<|im_start|>assistant\n%s<|im_end|>\n") {
            mTokenizer->set_chat_template(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
                "<|im_end|>");
        }
        return;
    }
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
        rtg->setExternalPath(mConfig->weightMmapPath(false), MNN::Interpreter::EXTERNAL_WEIGHT_DIR);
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
    if (mModule) {
        mCacheInspected = false;
        mPrefixCacheMode = false;
    }
    mModulePool.clear();
    mModule.reset();
    mMaskCache.clear();
    mPleInput = nullptr;
    mPleInputs.clear();
    mPleConvState = nullptr;
    mPleEmbedding.reset();
    mNgramEmbedding.reset();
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
    // Qwen4 PLE: n-gram rows come from the runtime and the conv state is fed back through the graph.
    if (mConfig->config_.contains("ple_ngram")) {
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
    mModule.reset(
        mConfig->loadModule(inputNames, outputNames, model_path, mRuntimeManager, &module_config, weight_path));
    if(nullptr == mModule) {
        MNN_ERROR("[Error]: Load module failed, please check model.\n");
        if(outputNames.size() > 1) {
            MNN_ERROR("[Warning]: Set module multi outputs, please double check.\n");
        }
        return false;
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

    mPendingEraseEnd = 0;
    mMeta->remove = remove;
    mMeta->reserve = reserve;
    mMeta->n_reserve = n_reserve;
    mMeta->add = add;
}

std::vector<Express::VARP> Llm::forwardRaw(Express::VARP hiddenState, Express::VARP mask, Express::VARP inputPos, Express::VARPS extraArgs) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<Express::VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    if (mPendingEraseEnd && !replayPendingSuffix()) {
        return {};
    }
    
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
        mMeta->finishStates(false);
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
                mMeta->finishStates(false);
                MNN_ERROR("[Error]: invalid output tensor from onForward. output_count=%zu\n", outputs.size());
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return {};
            }
        }
        if (!mAsync) {
            ((MNN::Tensor*)(outputs[0]->getTensor()))->wait(Tensor::MAP_TENSOR_READ, true);
        }
    }
    if (mNgramEmbedding) {
        if (!mPleConvState.get() || mPleStateIndex < 0 || size_t(mPleStateIndex) >= outputs.size() ||
            outputs[mPleStateIndex]->getInfo()->dim != mPleConvState->getInfo()->dim) {
            MNN_ERROR("Missing or invalid PLE convolution state\n");
            mMeta->finishStates(false);
            mContext->status = LlmStatus::INTERNAL_ERROR;
            return {};
        }
        ::memcpy(mPleConvState->writeMap<float>(), outputs[mPleStateIndex]->readMap<float>(),
                 mPleConvState->getInfo()->size * sizeof(float));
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
    // A successful chat response will re-render the cache for the new KV contents.
    mCachedPromptText.clear();
    // An erase can be replaced before the next forward. Apply only the committed edit to token history.
    if (mPendingEraseEnd) {
        const size_t begin = mMeta->previous - mMeta->remove;
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        if (begin < mPendingEraseEnd && mPendingEraseEnd <= history.size()) {
            history.erase(history.begin() + begin, history.begin() + mPendingEraseEnd);
        }
        mPendingEraseEnd = 0;
    }
    mMeta->sync();
    return outputs;
}

VARP Llm::forward(const std::vector<int>& input_ids, bool is_prefill) {
    MNN::Express::ExecutorScope s(mExecutor);
    auto hidden_states = embedding(input_ids);
    if(hidden_states == nullptr) {
        return nullptr;
    }
    auto logits = forward(hidden_states);
    if (logits.get()) {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        if (history.size() + input_ids.size() == mMeta->previous) {
            history.insert(history.end(), input_ids.begin(), input_ids.end());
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
    MNN::Express::ExecutorScope s(mExecutor);
    auto input_embeds = embedding(input_ids);
    auto outputs = forwardVec(input_embeds);
    return outputs;
}

std::vector<VARP> Llm::forwardVec(MNN::Express::VARP input_embeds) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<VARP>());
    MNN::Express::ExecutorScope s(mExecutor);
    if (mPendingEraseEnd && !replayPendingSuffix()) {
        return {};
    }
    
    const int seq_len = input_embeds->getInfo()->dim[mSeqLenIndex];
    int pleOffset = 0;
    const std::vector<int>* pleIds = nullptr;
    if (mNgramEmbedding) {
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
        mMeta->add = valid;
        VARPS args;
        if (ple.get()) {
            args.push_back(ple);
        }
        if (mNgramEmbedding) {
            args.push_back(mPleConvState);
        }
        auto mask = gen_attention_mask(length);
        auto outputs = forwardRaw(embed, mask, gen_position_ids(length), args);
        if (mNgramEmbedding && !outputs.empty()) {
            // Advance the n-gram window alongside the convolution state, one successful block at a time.
            pleOffset += valid;
            const int count = std::min(valid, static_cast<int>(mPleHistory.size()));
            std::move(mPleHistory.begin() + count, mPleHistory.end(), mPleHistory.begin());
            std::copy_n(pleIds->begin() + pleOffset - count, count, mPleHistory.end() - count);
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
        // Padding would advance the sparse indexer beyond the valid KV prefix.
        if (padded > tail) {
            if (!inspectCacheLayout()) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                return {};
            }
            if (mHasSparseCache) {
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

void Llm::reset() {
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
    setKVCacheInfo(0, mMeta->previous);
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
        setKVCacheInfo(0, mMeta->previous);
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
    // Rejected drafts can still occupy physical KV slots until the next forward.
    const bool pendingDraft = mInSpec && !hasPendingHistoryErase() && mMeta->remove != 0;
    const size_t previous = pendingDraft ? size_t(mContext->all_seq_len) : mMeta->previous;
    if (0 == end || end == mMeta->previous) {
        end = previous;
    }
    if (previous > mMeta->previous || end > previous || begin >= end) {
        MNN_ERROR("Invalid erase range history larger than current\n");
        return;
    }
    if (hasPendingHistoryErase()) {
        MNN_ERROR("MNN-LLM: erase history hasn't been executed by response, override erase info\n");
    }
    if (begin > 0 || end < previous) {
        if (!mNgramEmbedding && !inspectCacheLayout()) {
            return;
        }
        if (mNgramEmbedding || mHasLinearAttention || pendingDraft) {
            replayKeptHistory(begin, end, previous);
            return;
        }
    } else {
        end = mMeta->previous;
        mPleConvState = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(mContext->mutex);
        auto& history = mContext->history_tokens;
        if (history.size() > previous) {
            history.resize(previous);
        }
        if (end == mMeta->previous && history.size() < end) {
            // A raw embedding or rejected draft need not have a matching history entry.
            history.resize(std::min(begin, history.size()));
            mCachedPromptText.clear();
            mContext->all_seq_len = begin;
            setKVCacheInfo(0, mMeta->previous - begin);
            return;
        }
    }
    // Never move a retained suffix: its KV was computed with the erased context.
    mMeta->eraseHistory(begin);
    mPendingEraseEnd = end;
    mContext->all_seq_len = mMeta->previous - (end - begin);
}

size_t Llm::reusableHistoryPrefix() const {
    // A quantized prefix computed in a different prefill block can change the next logits.
    if (AttentionConfig::parseAttentionOption(mConfig->attention_mode()).quantizedKVCache()) {
        return 0;
    }
    return mMeta->previous - mMeta->remove;
}

bool Llm::replayPendingSuffix(std::vector<int>* prefill) {
    const size_t begin = mMeta->previous - mMeta->remove;
    if (mPendingEraseEnd == mMeta->previous && (begin == 0 || reusableHistoryPrefix() == begin)) {
        return true;
    }
    const size_t add = mMeta->add;
    auto ple = mPleInput;
    const bool ok = replayKeptHistory(begin, mPendingEraseEnd, mMeta->previous, prefill);
    mPleInput = ple;
    mMeta->add = add;
    return ok;
}

// Linear attention and PLE rebuild from zero. Ordinary attention can keep the unchanged prefix.
bool Llm::replayKeptHistory(size_t begin, size_t end, size_t previous, std::vector<int>* prefill) {
    if (mContext->status == LlmStatus::NOT_LOADED || mContext->status == LlmStatus::INTERNAL_ERROR) {
        return false;
    }
    const bool deferred = hasPendingHistoryErase() && !mNgramEmbedding && !mHasLinearAttention;
    const size_t prefix = deferred ? reusableHistoryPrefix() : 0;
    std::vector<int> suffix;
    {
        std::lock_guard<std::mutex> _l(mContext->mutex);
        if (mContext->history_tokens.size() < previous) {
            MNN_ERROR("MNN-LLM: replay needs the full token history to erase part of it\n");
            return false;
        }
        const auto& history = mContext->history_tokens;
        suffix.assign(history.begin() + prefix, history.begin() + begin);
        suffix.insert(suffix.end(), history.begin() + end, history.begin() + previous);
    }
    if (!prepareHistoryReplay(suffix)) {
        MNN_ERROR("MNN-LLM: replay cannot erase part of a multimodal history; erase all of it instead\n");
        return false;
    }
    if (prefill) {
        // The token API can prefill the retained suffix and the new input in one pass.
        *prefill = std::move(suffix);
        mMeta->eraseHistory(prefix);
        mPendingEraseEnd = previous;
        mContext->all_seq_len = prefix;
        return true;
    }
    MNN::Express::ExecutorScope s(mExecutor);
    auto embeds = embedding(suffix);
    if (embeds == nullptr) {
        return false;
    }
    const auto status = mContext->status;
    const int genSeqLen = mContext->gen_seq_len;
    // A cancelled or finished generation must not block the rebuild; zero gen_seq_len selects the prefill module.
    mContext->status = LlmStatus::RUNNING;
    mContext->gen_seq_len = 0;
    mContext->all_seq_len = prefix;
    mCachedPromptText.clear();
    setKVCacheInfo(0, mMeta->previous - prefix);
    auto outputs = forwardVec(embeds);
    mContext->gen_seq_len = genSeqLen;
    std::lock_guard<std::mutex> _l(mContext->mutex);
    if (outputs.empty()) {
        // Leave a pending full reset so the next prefill starts from an empty, consistent history.
        setKVCacheInfo(0, mMeta->previous);
        mContext->history_tokens.clear();
        mContext->all_seq_len = 0;
        mPleConvState = nullptr;
        return false;
    }
    mContext->status = status;
    updateContext((int)suffix.size(), 0);
    auto& history = mContext->history_tokens;
    if (!deferred) {
        history.resize(previous);
    }
    history.erase(history.begin() + begin, history.begin() + end);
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

std::vector<int> Llm::generate(const std::vector<int>& tokens, int max_tokens) {
    CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
    MNN::Express::ExecutorScope s(mExecutor);
    std::vector<int> combined;
    if (mPendingEraseEnd && !replayPendingSuffix(&combined)) {
        return {};
    }
    if (!combined.empty()) {
        combined.insert(combined.end(), tokens.begin(), tokens.end());
    }
    const auto& input_ids = combined.empty() ? tokens : combined;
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
            mContext->prompt_len = static_cast<int>(tokens.size());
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
            generate(input_embeds, 0);
            CHECK_LLM_RUNNING_RET(mContext, std::vector<int>());
        }
        completePrefixWrite();
    } else {
        // update states
        updateContext((int)input_ids.size(), 0);
    }

    generate(max_tokens);
    mContext->prompt_len = static_cast<int>(tokens.size());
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
    if (outputs.empty()) {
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

    // A text prefix alone cannot restore the PLE convolution and n-gram history.
    const bool cachePrompt = mConfig->prompt_cache() && !mNgramEmbedding;
    if (cachePrompt && !mCachedPromptText.empty()) {
        // An edited KV prefix may no longer match the previously rendered chat.
        const bool edited = hasPendingHistoryErase();
        bool reuse = !edited || reusableHistoryPrefix() > 0;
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
            token_split = matchEditedPromptPrefix(history, full_tokens, *mMeta, mPendingEraseEnd);
            reuse = token_split != 0;
            if (reuse) {
                // The rendered prompt supplies the entire suffix, including any retained tokens.
                mPendingEraseEnd = mMeta->previous;
                mContext->all_seq_len = token_split;
            }
        }
        if (!reuse) {
            mCachedPromptText.clear();
            mContext->all_seq_len = 0;
            {
                std::lock_guard<std::mutex> lock(mContext->mutex);
                mContext->history_tokens.clear();
            }
            setKVCacheInfo(0, mMeta->previous);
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
        // Also preserve mMeta->remove so that a pending eraseHistory() (from
        // a prior cancelled decode) is not silently cleared before sync().
        int saved_all_seq_len = mContext->all_seq_len;
        std::vector<int> saved_history;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            saved_history = std::move(mContext->history_tokens);
        }
        const auto savedRemove = mMeta->remove;
        const auto savedAdd = mMeta->add;
        auto savedReserve = mMeta->reserve;
        const int savedCount = mMeta->n_reserve;
        const auto savedEraseEnd = mPendingEraseEnd;
        generate_init(os, end_with);
        mContext->all_seq_len = saved_all_seq_len;
        {
            std::lock_guard<std::mutex> _l(mContext->mutex);
            mContext->history_tokens = std::move(saved_history);
        }
        setKVCacheInfo(savedAdd, savedRemove, savedReserve, savedCount);
        mPendingEraseEnd = savedEraseEnd;
        CHECK_LLM_RUNNING(mContext);
        // After the erase commits, only the matched prefix and delta precede the reply.
        const size_t history_before = edited ? full_tokens.size() : mContext->history_tokens.size() + delta.size();
        generate(delta, max_new_tokens);
        if (mPendingEraseEnd) {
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
            setKVCacheInfo(0, mMeta->previous);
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
    for (size_t i = history_before; i < mContext->history_tokens.size(); i++) {
        int tok = mContext->history_tokens[i];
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
    mGenerateParam.reset();
    mSampler.reset();
    mModulePool.clear();
    mModule.reset();
    mRuntimeManager.reset();
    mProcessorRuntimeManager.reset();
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

bool Llm::inspectCacheLayout() {
    if (!mCacheInspected) {
        const auto graph = mConfig->resource(mConfig->llm_model());
        std::vector<uint8_t> buffer;
        const auto net = loadVerifiedNet(graph.filePath(), buffer, graph.data, graph.size);
        mCacheInspected = inspectAttentionLayout(net, mHasLinearAttention, mHasSparseCache, mPrefixNeedsValue);
        if (!mCacheInspected) {
            MNN_ERROR("Cannot inspect model cache layout.\n");
        }
    }
    return mCacheInspected;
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

    if (mConfig->config_.contains("ple_ngram") || !inspectCacheLayout() || mPrefixCacheNums <= 0 ||
        mPrefixNeedsValue.size() != static_cast<size_t>(mPrefixCacheNums)) {
        MNN_PRINT("Prefix cache unavailable for this model or layer layout. Running normal prefill.\n");
        mPrefixCacheMode = false;
        return false;
    }

    mIsPrefixFileExist = validatePrefixCacheFiles(
        MNNFilePathConcat(mConfig->prefix_cache_path(), filename), mPrefixNeedsValue);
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
    mDiskEmbedding->embedding(input_ids, res->writeMap<float>());
    // scale_emb is in ONNX model, not here. C++ passes raw embedding.
    return res;
}

VARP Llm::embedding(const std::vector<int>& input_ids) {
    MNN::Express::ExecutorScope s(mExecutor);
    AUTOTIME;
    auto res = tokenEmbedding(input_ids);
    int seq_len = static_cast<int>(input_ids.size());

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
    const auto& info = mConfig->config_["ple_ngram"];
    const int context = mNgramEmbedding->ngramSize() - 1;
    if (!mPleConvState.get() || (mMeta->previous == mMeta->remove && !mMeta->n_reserve)) {
        mPleHistory.assign(context, mNgramEmbedding->eosTokenId());
        mPleConvState = _Input({1, info.value("conv_state_len", 0), info.value("conv_channels", 0)}, NCHW);
        ::memset(mPleConvState->writeMap<float>(), 0, mPleConvState->getInfo()->size * sizeof(float));
    }
    mPleInput = _Input({1, static_cast<int>(input_ids.size()), mNgramEmbedding->embedDim()}, NCHW);
    mNgramEmbedding->embedding(mPleHistory, input_ids, mPleInput->writeMap<float>());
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
