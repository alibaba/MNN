//
//  llmconfig.hpp
//
//  Created by MNN on 2024/07/19.
//  ZhaodeWang
//

#ifndef LLMCONFIG_Hpp
#define LLMCONFIG_Hpp

#include <vector>
#include <unordered_map>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <iostream>
#include <sstream>
#include <fstream>
#include <MNN/MNNDefine.h>
#include "ujson.hpp"
#include "llm/llm.hpp"
#include "core/FileLoader.hpp"

namespace MNN {
namespace Transformer {

static inline bool has_suffix(const std::string& str, const std::string& suffix) {
    return str.size() >= suffix.size() &&
    str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static inline std::string base_dir(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return "./";
    } else {
        return path.substr(0, pos + 1);
    }
}

static inline std::string file_name(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return path;
    } else {
        return path.substr(pos + 1);
    }
}

MNN_PUBLIC bool tryOpenLlmFile(const std::string& path, std::shared_ptr<LlmResources>& result);
bool tryReadLlmPackage(const std::string& path, std::shared_ptr<LlmResources>& result);

class LlmConfig {
public:
    std::string base_dir_;
    ujson::json config_, mllm_config_, cur_config_;
    LlmConfig() {}
    std::shared_ptr<LlmResources> resources_;
    LlmResources::Policy resource_policy_;
    std::shared_ptr<LlmResources> lora_;

    explicit LlmConfig(std::shared_ptr<LlmResources> provider) : resources_(std::move(provider)) {
        resource_policy_ = resources_->policy();
        const auto runtime = resources_->resource("config.json");
        config_ = runtime.valid() ? readConfig(runtime) : ujson::json::object();
        if (!config_.is_object()) {
            return;
        }
        base_dir_ = config_.value("base_dir", "");
        if (!base_dir_.empty() && base_dir_.back() != '/') {
            base_dir_ += '/';
        }
        const auto model = readConfig(resource(llm_config()));
        if (!model.is_object()) {
            config_ = ujson::json();
            return;
        }
        config_.merge(model);
        const auto context = readConfig(resource(context_file()));
        if (!context.is_null()) {
            ujson::json patch = ujson::json::object();
            patch["jinja"]["context"] = context;
            config_.merge(patch);
        }
        mllm_config_ = config_.contains("mllm") ? config_["mllm"] : ujson::json();
    }

    LlmResources::Resource resource(const std::string& path) const {
        if (lora_ && path == llm_model()) {
            return lora_->resource("lora.mnn");
        }
        if (resources_) {
            const auto name = relativeResourcePath("", path);
            return name.empty() ? LlmResources::Resource() : resources_->resource(name);
        }
        LlmResources::Resource result;
        result.path = path;
        return result;
    }
    // Path of a model file named in the config, like embedding_file() but for names only known at runtime.
    std::string modelFile(const std::string& name) const { return base_dir_ + name; }

    Express::Module* loadModule(const std::vector<std::string>& inputs, const std::vector<std::string>& outputs,
                                const std::string& path,
                                const std::shared_ptr<Express::Executor::RuntimeManager>& runtime,
                                const Express::Module::Config* config, const std::string& weight = "") const;
    std::map<std::string, Express::VARP> loadVariables(const std::string& path) const;

    // Resolve virtual paths independently of the host filesystem.
    static std::string relativeResourcePath(const std::string& root, const std::string& name) {
        auto relative = [](const std::string& s) {
            return !s.empty() && s.find_first_of("/\\") != 0 && s.find(':') == std::string::npos &&
                   s.find('\0') == std::string::npos;
        };
        if (!relative(name) || (!root.empty() && !relative(root))) {
            return {};
        }
        const auto path = root.empty() ? name : root + "/" + name;
        std::string result;
        for (size_t start = 0; start < path.size();) {
            const auto end = path.find_first_of("/\\", start);
            const auto part = path.substr(start, end - start);
            if (part == "..") {
                if (result.empty()) {
                    return {};
                }
                const auto slash = result.rfind('/');
                result.resize(slash == std::string::npos ? 0 : slash);
            } else if (!part.empty() && part != ".") {
                if (!result.empty()) {
                    result += '/';
                }
                result += part;
            }
            if (end == std::string::npos) {
                break;
            }
            start = end + 1;
        }
        return result;
    }

    bool needsEmbeddingFile() const {
        const auto tie = tie_embeddings_info();
        return !tie.valid || tie.weight_offset == 0;
    }
    static ujson::json readConfig(const LlmResources::Resource& source) {
        if (!source.valid() || ((source.data || source.bounded) && source.size > std::numeric_limits<int>::max())) {
            return ujson::json();
        }
        AutoStorage<uint8_t> buffer;
        const uint8_t* data = source.data;
        size_t size = static_cast<size_t>(source.size);
        if (!data) {
            FileLoader loader(source.filePath().c_str());
            if (!loader.read() || !loader.merge(buffer)) {
                return ujson::json();
            }
            data = buffer.get();
            size = buffer.size();
        }
        if (memchr(data, '\0', size)) {
            return ujson::json();
        }
        return ujson::json::parse(std::string(reinterpret_cast<const char*>(data), size));
    }
    bool diskCacheEnabled() const { return resource_policy_.diskCache; }
    bool debugCallbacksEnabled() const { return resource_policy_.debugCallbacks; }
    LlmConfig(const LlmConfig& other)
        : base_dir_(other.base_dir_), resources_(other.resources_), resource_policy_(other.resource_policy_),
          lora_(other.lora_) {
        // ujson copies are views; assign into fresh values to isolate adapter configuration.
        config_ = other.config_;
        mllm_config_ = other.mllm_config_;
        cur_config_ = other.cur_config_;
    }
    LlmConfig(const std::string& path) {
        // load config
        if (has_suffix(path, ".json")) {
            LlmResources::Resource source;
            source.path = path;
            config_ = readConfig(source);
            base_dir_ = base_dir(path);
        } else {
            // compatibility with the original usage
            if (has_suffix(path, ".mnn")) {
                auto model_name = file_name(path);
                std::string json_str = R"({
                    "llm_model": ")" + model_name + R"(",
                    "llm_weight": ")" + model_name + R"(.weight"
                })";
                config_ = ujson::json::parse(json_str);
                base_dir_ = base_dir(path);
            } else {
                config_ = ujson::json::parse("{}");
                base_dir_ = path;
            }
        }
        // using config's base_dir
        base_dir_ = config_.value("base_dir", base_dir_);
        // load llm_config for model info
        LlmResources::Resource modelConfig;
        modelConfig.path = llm_config();
        const auto model = readConfig(modelConfig);
        if (model.is_object()) {
            config_.merge(model);
        } else {
            std::cerr << "Unable to open llm_config file: " << llm_config() << std::endl;
        }
        mllm_config_ = config_.contains("mllm") ? config_["mllm"] : ujson::json();
    }

    // < model file config start
    static bool isQualifiedPath(const std::string& path) {
        if (path.empty()) {
            return false;
        }
        if (path[0] == '/') {
            return true;
        }
#ifdef _WIN32
        if (path[0] == '\\') {
            return true;
        }
        if (path.size() >= 2 && ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) &&
            path[1] == ':') {
            return true;
        }
#endif
        return false;
    }

    std::string joinBaseDir(const std::string& path) const {
        return isQualifiedPath(path) ? path : base_dir_ + path;
    }

    std::string llm_config() const {
        return base_dir_ + config_.value("llm_config", "llm_config.json");
    }

    std::string llm_model() const {
        return joinBaseDir(config_.value("llm_model", "llm.mnn"));
    }

    std::string llm_weight() const {
        return base_dir_ + config_.value("llm_weight", "llm.mnn.weight");
    }

    std::string block_model(int index) const {
        return base_dir_ + config_.value("block_model", "block_") + std::to_string(index) + ".mnn";
    }

    std::string lm_model() const {
        return base_dir_ + config_.value("lm_model", "lm.mnn");
    }

    std::string embedding_model() const {
        return base_dir_ + config_.value("embedding_model", "embedding.mnn");
    }

    std::string embedding_file() const {
        return base_dir_ + config_.value("embedding_file", "embeddings_bf16.bin");
    }

    std::string tokenizer_file() const {
        return base_dir_ + config_.value("tokenizer_file", "tokenizer.txt");
    }

    std::string visual_model() const {
        return base_dir_ + config_.value("visual_model", "visual.mnn");
    }

    std::string npu_model_dir() const {
        return base_dir_ + config_.value("npu_model_dir", "");
    }

    std::string audio_model() const {
        return base_dir_ + config_.value("audio_model", "audio.mnn");
    }

    std::string context_file() const {
        return base_dir_ + config_.value("context_file", "context.json");
    }
    // model file config end >

    // < generate config start
    int max_all_tokens() const {
        return config_.value("max_all_tokens", 2048);
    }

    int max_new_tokens() const {
        return config_.value("max_new_tokens", 512);
    }

    // Fixed-length generation for benchmarks; normal responses still stop at EOS.
    bool ignore_eos() const {
        return config_.value("ignore_eos", false);
    }

    int attention_mode() const {
        const int mode = config_.value("attention_mode", config_.value("quant_qkv", 8));
        // Reused KV supports quantizing keys only in the legacy int8 flash mode.
        return reuse_kv() && mode == 10 ? 9 : mode;
    }

    bool reuse_kv() const {
        return config_.value("reuse_kv", false);
    }

    bool prompt_cache() const { return config_.value("prompt_cache", false); }

    bool prompt_cache_preserve_template() const {
        // LFM3 retains think delimiters in historical assistant messages.
        return config_.value("model_type", std::string()).compare(0, 4, "lfm3") == 0;
    }

    int token_compress() const {
        if (!config_.contains("token_compress")) {
            return 0;
        }
        const auto value = config_["token_compress"];
        if (!value.is_number_integer()) {
            return -1;
        }
        const auto limit = value.get<int64_t>();
        return limit >= 0 && limit <= std::numeric_limits<int>::max() ? static_cast<int>(limit) : -1;
    }

    bool all_logits() const {
        return config_.value("all_logits", false);
    }

    int timeout_ms() const {
        return config_.value("timeout_ms", -1);
    }
    // generate config end >

    // < backend config start
    std::string delegate() const {
        return config_.value("delegate", "");
    }
    std::string backend_type(bool mllm = false) const {
        if (mllm) return mllm_config_.value("backend_type", "cpu");
        return config_.value("backend_type", "cpu");
    }

    int thread_num(bool mllm = false) const {
        if (mllm) return mllm_config_.value("thread_num", 4);
        return config_.value("thread_num", 4);
    }

    std::string precision(bool mllm = false) const {
        if (mllm) return mllm_config_.value("precision", "low");
        return config_.value("precision", "low");
    }
    std::string power(bool mllm = false) const {
        if (mllm) return mllm_config_.value("power", "normal");
        return config_.value("power", "normal");
    }

    std::string memory(bool mllm = false) const {
        if (mllm) return mllm_config_.value("memory", "low");
        return config_.value("memory", "low");
    }
    // backend config end >

    // talker config start
    std::string talker_model() const {
        return base_dir_ + config_.value("talker_model", "talker.mnn");
    }

    std::string talker_weight() const {
        return base_dir_ + config_.value("talker_weight", "talker.mnn.weight");
    }

    std::string talker_embedding_file() const {
        return base_dir_ + config_.value("talker_embedding_file", "talker_embeddings_bf16.bin");
    }

    std::string talker_text_embedding_file() const {
        return base_dir_ + config_.value("talker_text_embedding_file", "talker_text_embeddings_bf16.bin");
    }

    int talker_text_hidden_size() const { return config_.value("talker_text_hidden_size", 2048); }

    int tts_bos_token_id() const { return config_.value("tts_bos_token_id", 151672); }

    int tts_eos_token_id() const { return config_.value("tts_eos_token_id", 151673); }

    int tts_pad_token_id() const { return config_.value("tts_pad_token_id", 151671); }

    // Qwen3-TTS codec-prefix ids (from the HF talker_config). Exports made
    // before this fix lack them -> -1 and the runtime falls back to the ids
    // baked into the chat template.
    int codec_think_id() const { return config_.value("codec_think_id", -1); }

    int codec_nothink_id() const { return config_.value("codec_nothink_id", -1); }

    int codec_bos_id() const { return config_.value("codec_bos_id", -1); }

    int codec_pad_id() const { return config_.value("codec_pad_id", -1); }

    int codec_think_bos_id() const { return config_.value("codec_think_bos_id", -1); }

    int codec_think_eos_id() const { return config_.value("codec_think_eos_id", -1); }

    int im_start_token_id() const { return config_.value("im_start_token_id", 151644); }

    int codec_language_id(const std::string& language) const {
        if (!config_.contains("codec_language_ids")) {
            return -1;
        }
        const auto& ids = config_.at("codec_language_ids");
        if (!ids.is_object() || !ids.contains(language)) {
            return -1;
        }
        return ids.at(language).get<int>();
    }

    std::string talker_type() const { return config_.value("talker_type", ""); }

    std::string audio_code_predictor_model() const {
        return base_dir_ + config_.value("code_predictor_model", "code_predictor.mnn");
    }

    std::string audio_code_predictor_weight() const {
        return base_dir_ + config_.value("code_predictor_weight", "code_predictor.mnn.weight");
    }

    std::string audio_code_predictor_embedding_file() const {
        return base_dir_ + config_.value("code_predictor_embedding_file", "code_predictor_embeddings_bf16.bin");
    }

    int audio_code_predictor_vocab_size() const { return config_.value("code_predictor_vocab_size", 2048); }

    int audio_code_predictor_groups() const { return config_.value("code_predictor_groups", 16); }

    bool audio_code_predictor_incremental() const { return config_.value("code_predictor_incremental", false); }

    std::string speech_decoder_model() const {
        return base_dir_ + config_.value("speech_decoder_model", "speech_decoder.mnn");
    }

    std::string speech_decoder_weight() const {
        return base_dir_ + config_.value("speech_decoder_weight", "speech_decoder.mnn.weight");
    }

    int speech_decoder_upsample_rate() const { return config_.value("speech_decoder_upsample_rate", 1920); }

    std::string speaker_encoder_model() const {
        return base_dir_ + config_.value("speaker_encoder_model", "speaker_encoder.mnn");
    }

    std::string speaker_encoder_weight() const {
        return base_dir_ + config_.value("speaker_encoder_weight", "speaker_encoder.mnn.weight");
    }

    int speaker_encoder_sample_rate() const { return config_.value("speaker_encoder_sample_rate", 24000); }

    std::string prompt_embedder_model() const {
        return base_dir_ + config_.value("prompt_embedder_model", "prompt_embedder.mnn");
    }

    std::string prompt_embedder_weight() const {
        return base_dir_ + config_.value("prompt_embedder_weight", "prompt_embedder.mnn.weight");
    }

    std::string codec_embedder_model() const {
        return base_dir_ + config_.value("codec_embedder_model", "codec_embedder.mnn");
    }

    std::string codec_embedder_weight() const {
        return base_dir_ + config_.value("codec_embedder_weight", "codec_embedder.mnn.weight");
    }

    std::string predit_model() const {
        return base_dir_ + config_.value("predit_model", "predit.mnn");
    }

    std::string dit_model() const {
        return base_dir_ + config_.value("dit_model", "dit.mnn");
    }

    std::string bigvgan_model() const {
        return base_dir_ + config_.value("bigvgan_model", "bigvgan.mnn");
    }

    std::string spk_dict() const {
        return base_dir_ + config_.value("spk_dict", "spk_dict.mnn");
    }

    int talker_max_new_tokens() const {
        return config_.value("talker_max_new_tokens", 2048);
    }

    std::string talker_speaker() const {
        // Chelsie or Ethan
        return config_.value("talker_speaker", "Chelsie");
    }

    bool interleaved() const { return config_.value("interleaved", false); }

    int dit_steps() const {
        return config_.value("dit_steps", 5);
    }

    int dit_solver() const {
        // 1: OED, 4: RungeKutta4ODE
        return config_.value("dit_solver", 1);
    }
    // talker config end

    // < llm model config start
    bool is_single() const {
        return config_.value("is_single", true);
    }

    bool is_visual() const {
        return config_.value("is_visual", false);
    }

    bool is_audio() const {
        return config_.value("is_audio", false);
    }

    std::string audio_type() const {
        return config_.value("audio_type", "whisper");
    }

    bool is_mrope() const {
        return config_.value("is_mrope", false);
    }

    int mrope_axes() const { return config_.value("mrope_axes", 3); }

    int max_position_embeddings() const {
        return config_.value("max_position_embeddings", 0);
    }

    bool has_talker() const {
        return config_.value("has_talker", false);
    }

    bool has_deepstack() const {
        return config_.value("has_deepstack", false);
    }

    bool has_ple() const {
        return config_.find("ple_embed_file") != config_.end();
    }

    std::string ple_embed_file() const {
        return base_dir_ + config_.value("ple_embed_file", "");
    }

    float ple_embed_scale() const {
        return config_.value("ple_embed_scale", 1.0f);
    }

    int ple_embed_dim() const {
        return config_.value("ple_embed_dim", 0);
    }

    std::vector<int64_t> ple_quant() const {
        return config_.value("ple_quant", std::vector<int64_t>{});
    }

    float attn_scale() const {
        return config_.value("attn_scale", 0.0f);
    }

    int num_kv_shared_layers() const {
        return config_.value("num_kv_shared_layers", 0);
    }

    bool use_template() const {
        return config_.value("use_template", true);
    }

    bool asr_use_audio_template() const { return config_.value("asr_use_audio_template", false); }

    std::string asr_language() const { return config_.value("asr_language", "Chinese"); }

    bool use_mmap() const { return diskCacheEnabled() && config_.value("use_mmap", false); }
    bool use_cached_mmap() const { return diskCacheEnabled() && config_.value("use_cached_mmap", true); }
    int mmap_size() const {
        return config_.value("mmap_size", 1024);
    }
    int dynamic_option() const {
        return config_.value("dynamic_option", 0);
    }
    bool kvcache_mmap() const { return diskCacheEnabled() && config_.value("kvcache_mmap", false); }
    std::string tmp_path() const {
        return config_.value("tmp_path", "");
    }

    std::string prefix_cache_path() const {
        return config_.value("prefix_cache_path", "prefixcache");
    }

    std::string system_prompt() const {
        return config_.value("system_prompt", "");
    }

    int hidden_size() const {
        return config_.value("hidden_size", 4096);
    }

    int layer_nums() const {
        return config_.value("layer_nums", 32);
    }

    std::vector<int> key_value_shape() const {
        return config_.value("key_value_shape", std::vector<int>{});
    }

    std::string attention_mask() const {
        return config_.value("attention_mask", "int");
    }

    bool attention_fused() const {
        return config_.value("attention_fused", true);
    }

    std::string bos() const {
        return config_.value("bos", "");
    }
    std::string system_prompt_template() const {
        return config_.value("system_prompt_template", "<|im_start|>system\n%s<|im_end|>\n");
    }
    std::string user_prompt_template() const {
        return config_.value("user_prompt_template", "<|im_start|>user\n%s<|im_end|>\n");
    }
    std::string assistant_prompt_template() const {
        return config_.value("assistant_prompt_template", "<|im_start|>assistant\n%s<|im_end|>\n");
    }

    // for compatibility with the original usage
    std::string chat_template() const {
        return config_.value("chat_template", "");
    }

    std::string prompt_template() const {
        return config_.value("prompt_template", "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n");
    }

    std::vector<int64_t> tie_embeddings() const {
        // Legacy positional getter; only valid if the field is a list.
        auto v = config_.at("tie_embeddings");
        if (v.is_array()) {
            return config_.value("tie_embeddings", std::vector<int64_t>{});
        }
        return {};
    }

    // Structured view for both legacy positional list and new dict format.
    struct TieEmbeddingsInfo {
        int64_t weight_offset = 0;
        int64_t alpha_offset = 0;
        int64_t alpha_size = 0;
        int64_t quant_bit = 0;
        int64_t quant_block = 0;
        bool alpha_fp16 = false;
        bool valid = false;
    };

    static TieEmbeddingsInfo parseTieEmbeddings(const std::vector<int64_t>& v) {
        TieEmbeddingsInfo info;
        if (v.size() >= 5) {
            info.weight_offset = v[0];
            info.alpha_offset = v[1];
            info.alpha_size = v[2];
            info.quant_bit = v[3];
            info.quant_block = v[4];
            if (v.size() >= 6)
                info.alpha_fp16 = (v[5] != 0);
            info.valid = true;
        }
        return info;
    }

    TieEmbeddingsInfo tie_embeddings_info() const {
        if (!config_.contains("tie_embeddings"))
            return {};
        auto v = config_.at("tie_embeddings");
        if (v.is_array()) {
            return parseTieEmbeddings(tie_embeddings());
        }
        TieEmbeddingsInfo info;
        info.weight_offset = v.value("weight_offset", int64_t(0));
        info.alpha_offset = v.value("alpha_offset", int64_t(0));
        info.alpha_size = v.value("alpha_size", int64_t(0));
        info.quant_bit = v.value("quant_bit", int64_t(0));
        info.quant_block = v.value("quant_block", int64_t(0));
        info.alpha_fp16 = (v.value("alpha_dtype", std::string("fp32")) == "fp16");
        info.valid = true;
        return info;
    }
    // llm model config end >

    // < sampler config start
    std::string sampler_type() const {
        return config_.value("sampler_type", "mixed");
    }

    std::vector<std::string> mixed_samplers() const {
        return config_.value("mixed_samplers", std::vector<std::string>({"topK", "tfs", "typical", "topP", "min_p", "temperature"}));
    }

    float temperature() const {
        return config_.value("temperature", 1.0f);
    }

    // backward compatible: top_k > topK
    int topK() const {
        int val = config_.value("top_k", -1);
        if (val >= 0) return val;
        return config_.value("topK", 40);
    }

    // backward compatible: top_p > topP
    float topP() const {
        float val = config_.value("top_p", -1.0f);
        if (val >= 0.0f) return val;
        return config_.value("topP", 0.9f);
    }

    // backward compatible: min_p > minP
    float minP() const {
        float val = config_.value("min_p", -1.0f);
        if (val >= 0.0f) return val;
        return config_.value("minP", 0.1f);
    }

    // backward compatible: tfs_z > tfsZ
    float tfsZ() const {
        float val = config_.value("tfs_z", -1.0f);
        if (val >= 0.0f) return val;
        return config_.value("tfsZ", 1.0f);
    }

    float typical() const {
        return config_.value("typical", 1.0f);
    }

    // backward compatible: repetition_penalty > penalty
    float repetition_penalty() const {
        float val = config_.value("repetition_penalty", -1.0f);
        if (val >= 0.0f) return val;
        return config_.value("penalty", 1.0f);
    }

    float presence_penalty() const {
        return config_.value("presence_penalty", 0.0f);
    }

    int ngram() const {
        return config_.value("n_gram", 8);
    }

    float ngram_factor() const {
        return config_.value("ngram_factor", 1.0f);
    }

    std::string penalty_sampler() const {
        return config_.value("penalty_sampler", "greedy");
    }

    float frequency_penalty() const {
        return config_.value("frequency_penalty", 0.0f);
    }

    int penalty_window() const {
        return config_.value("penalty_window", 0);
    }

    std::unordered_map<int, float> logit_bias() const {
        std::unordered_map<int, float> result;
        if (config_.contains("logit_bias")) {
            auto bias = config_["logit_bias"];
            for (auto it = bias.begin(); it != bias.end(); ++it) {
                int key = std::atoi(it.key().c_str());
                result[key] = it.value().get<float>();
            }
        }
        return result;
    }

    std::vector<int> banned_tokens() const {
        return config_.value("banned_tokens", std::vector<int>{});
    }
    // sampler config end >

    // < speculative decoding config start

    /**
     speculative decoding algrithm.
     optional: "lookahead"、 ”mtp“、 "draftmodel", "eagle"
     */
    std::string speculative_type() const {
        return config_.value("speculative_type", "");
    }

    // speculative draft length
    int draft_predict_length() const {
        return config_.value("draft_predict_length", 3);
    }
    /**
     if speculative_type is set "lookahead",
     purpose: :draft filter and adopt strictness,
     optional: "low" "medium" "high"
     */
    // ========= lookahead config start ===============
    std::string draft_match_strictness() const {
        return config_.value("draft_match_strictness", "low");
    }
    /**
     if speculative_type is set "lookahead",
     purpose: deal if have several draft matchs, how to select one?
     optional 0: "freqxlen" -> draft frequency multiply draft length as metrics, the higher the better
     optional 1: "fcfs" -> first come fiirst serve,  just select the first match draft
     */
    std::string draft_selection_rule() const {
        return config_.value("draft_selection_rule", "freqxlen");
    }
    /**
     if speculative_type is set "lookahead",
     purpose:  lookup prompt, how long history token should match
     */
    int ngram_match_maxlen() const {
        return config_.value("ngram_match_maxlen", 4);
    }
    /**
     if speculative_type is set "lookahead",
     if user have prior knowledge base file, please set path
     */
    std::string lookup_file() const {
        return base_dir_ + config_.value("lookup_file", "lookup_file.txt");
    }
    /**
     if speculative_type is set "lookahead",
     whether should  add decode token to ngram
     */
    bool ngram_update() const {
        return config_.value("ngram_update", false);
    }
    // ========= lookahead config start ===============

    /**
     if speculative_type is set "draftmodel", please set draft model path
     */
    std::string draft_model() const {
        return base_dir_ + config_.value("draft_model", "");
    }
    std::string mtp_model() const {
        return base_dir_ + config_.value("mtp_model", "mtp.mnn");
    }
    std::string eagle_model() const {
        return base_dir_ + config_.value("eagle_model", "eagle.mnn");
    }
    std::string eagle_fc() const {
        return base_dir_ + config_.value("eagle_fc", "eagle_fc.mnn");
    }
    std::string eagle_d2t() const {
        return base_dir_ + config_.value("eagle_d2t", "eagle_d2t.mnn");
    }
    int eagle_depth() const {
        return config_.value("eagle_depth", 3);
    }
    int eagle_topk() const {
        return config_.value("eagle_topk", 1);
    }
    // ========= dflash config start ===============
    std::string dflash_model() const {
        return base_dir_ + config_.value("dflash_model", "dflash.mnn");
    }
    std::string dflash_fc() const {
        return base_dir_ + config_.value("dflash_fc", "dflash_fc.mnn");
    }
    // Mandatory: the draft attention consumes per-layer kv_k_i/kv_v_i, not raw context rows.
    std::string dflash_kvmat() const {
        return base_dir_ + config_.value("dflash_kvmat", "dflash_kvmat.mnn");
    }
    // Must equal the block size baked into dflash.mnn.
    int dflash_block_size() const {
        return config_.value("dflash_block_size", 8);
    }
    int dflash_mask_token_id() const {
        return config_.value("dflash_mask_token_id", 0);
    }
    // true: the draft-hidden row at index k predicts block slot k+1.
    bool dflash_shift_label() const {
        return config_.value("dflash_shift_label", false);
    }
    std::vector<int> dflash_target_layer_ids() const {
        return config_.value("dflash_target_layer_ids", std::vector<int>{});
    }
    // Target's post-final-norm tensor name in llm.mnn; the engine loads the subgraph
    // {this tensor -> logits} so the draft reuses the target's lm_head. Empty = disabled.
    // Target's post-final-norm tensor name in llm.mnn; mandatory for DFlash (the draft has
    // no lm_head of its own). Empty = refused at load with a re-export hint.
    std::string dflash_shared_lmhead_input() const {
        return config_.value("dflash_shared_lmhead_input", std::string{});
    }
    // ========= dflash config end ===============

    // speculative decoding config end >
};
} // Transformer
} // MNN

#endif
