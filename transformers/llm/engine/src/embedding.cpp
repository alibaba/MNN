//
//  embedding.cpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "llm/llm.hpp"
#include "RuntimeAttr.hpp"
#if MNN_BUILD_LLM_OMNI
#include "omni.hpp"
#endif
#include "llmconfig.hpp"
#include "tokenizer/tokenizer.hpp"
#include "diskembedding.hpp"
#include "core/StatePolicies.hpp"

namespace MNN {
using namespace Express;
namespace Transformer {

float Embedding::dist(VARP var0, VARP var1) {
    auto distVar = _Sqrt(_ReduceSum(_Square(var0 - var1)));
    auto dist    = distVar->readMap<float>()[0];
    return dist;
}

float Embedding::cos_sim(VARP var0, VARP var1) {
    auto innerProd = _ReduceSum(_Multiply(var0, var1))->readMap<float>()[0];
    auto len0 = _Sqrt(_ReduceSum(_Square(var0)))->readMap<float>()[0];
    auto len1 = _Sqrt(_ReduceSum(_Square(var1)))->readMap<float>()[0];
    auto sim  = innerProd / (len0 * len1);
    return sim;
}

Embedding* Embedding::createEmbedding(const std::string& config_path, bool load) {
    std::shared_ptr<LlmResources> resources;
    std::shared_ptr<LlmConfig> config;
    if (tryOpenLlmFile(config_path, resources)) {
        if (!resources) {
            return nullptr;
        }
        config.reset(new LlmConfig(std::move(resources)));
        if (!config->config_.is_object()) {
            return nullptr;
        }
    } else {
        config.reset(new LlmConfig(config_path));
    }
    Embedding* embedding = nullptr;
    if (config->is_visual()) {
#if MNN_BUILD_LLM_OMNI
        embedding = static_cast<Embedding*>(new Omni(config));
#else
        MNN_ERROR("Multimodal embedding requires MNN_BUILD_LLM_OMNI=ON.\n");
        return nullptr;
#endif
    } else {
        embedding = new Embedding(config);
    }
    if (load && !embedding->load()) {
        delete embedding;
        return nullptr;
    }
    return embedding;
}

Embedding::Embedding(std::shared_ptr<LlmConfig> config) : Llm(config) {
}

int Embedding::dim() const {
    return mConfig->hidden_size();
}

bool Embedding::load() {
    MNN::Express::ExecutorScope s(mExecutor);
    if (!prepareModuleLoad()) {
        return false;
    }
    if (mConfig->config_.value("load_disk_embedding_only", false)) {
        mDiskEmbedding.reset(new DiskEmbedding(mConfig));
        if (!mDiskEmbedding->valid()) {
            return false;
        }
        return true;
    }

    initRuntime();
    // 1. load vocab
    mTokenizer.reset(Tokenizer::createTokenizer(mConfig->resource(mConfig->tokenizer_file())));
    if (mTokenizer == nullptr) {
        MNN_ERROR("[Error]: Failed to load tokenizer from: %s\n", mConfig->tokenizer_file().c_str());
        return false;
    }
    mDiskEmbedding.reset(new DiskEmbedding(mConfig));
    if (!mDiskEmbedding->valid()) {
        return false;
    }
    setChatTemplate();
    // 2. load model
    Module::Config module_config;
    if(mConfig->backend_type() == "npu" || mConfig->backend_type() == "qnn") {
        module_config.shapeMutable = false;
    } else {
        module_config.shapeMutable = true;
    }
    module_config.rearrange    = true;
    auto model_path            = mConfig->llm_model();
    auto weight_path = mConfig->llm_weight();
    MNN_PRINT("load %s ... ", model_path.c_str());
    mModule.reset(mConfig->loadModule({"input_ids", "attention_mask", "position_ids"}, {"sentence_embeddings"},
                                      model_path, mRuntimeManager, &module_config, weight_path,
                                      mModuleContext));
    if (nullptr == mModule.get()) {
        return false;
    }
    MNN_PRINT("Done!\n");
    mContext->status = LlmStatus::RUNNING;  // Set status to RUNNING after successful load
    return true;
}

std::vector<Express::VARP> Embedding::forwardRaw(Express::VARP hiddenState, Express::VARP mask, Express::VARP inputPos, Express::VARPS extraArgs) {
    MNN::Express::ExecutorScope s(mExecutor);
    if (!mModule) {
        return {};
    }
    return mModule->onForward({hiddenState, mask, inputPos});
}

VARP Embedding::ids_embedding(const std::vector<int>& idsIn) {
    // Disk-only embeddings have no sentence encoder.
    if (!mModule || mContext->status == LlmStatus::INTERNAL_ERROR) {
        return nullptr;
    }
    // Optional max_length truncation (config "max_length", 0 = disabled): when the
    // tokenized sequence is longer than max_length, keep the head max_length-1 tokens
    // and the tail special token (e.g. [SEP]) so the result matches HuggingFace
    // truncation=True, max_length=N.
    std::vector<int> truncatedIds;
    const int maxLength = mConfig->embedding_max_length();
    if (maxLength > 1 && static_cast<int>(idsIn.size()) > maxLength) {
        truncatedIds.assign(idsIn.begin(), idsIn.begin() + (maxLength - 1));
        truncatedIds.push_back(idsIn.back());
    }
    const std::vector<int>& ids = truncatedIds.empty() ? idsIn : truncatedIds;
    // Reset KV cache and set add length for independent forward passes
    setKVCacheInfo(0, mModuleContext->get<SequenceStatePolicy>()->currentLength);
    reset();
    mContext->prompt_len = ids.size();
    mContext->all_seq_len = ids.size();

    int prompt_len           = ids.size();
    mModuleContext->get<SequenceStatePolicy>()->setAppend(prompt_len);
    auto inputs_ids          = embedding(ids);
    auto attention_mask      = gen_attention_mask(prompt_len);
    auto position_ids        = gen_position_ids(prompt_len);
    auto outputs = forwardRaw(inputs_ids, attention_mask, position_ids);
    if(outputs.empty()) {
        return nullptr;
    }
    return outputs[0];
}

VARP Embedding::txt_embedding(const std::string& txt) {
    CHECK_LLM_RUNNING_RET(mContext, nullptr);
    auto prompt = apply_chat_template(txt);
    return ids_embedding(tokenizer_encode(prompt));
}

VARP Embedding::gen_attention_mask(int seq_len) {
    MaskRequest req;
    req.seqLen = seq_len;
    req.rank   = 4;
    // Embedding attention ops are exported with kv_cache=true, so the causal plane can be omitted.
    req.type = mConfig->attention_mask() == "float" ? AttentionMaskType::Causal : AttentionMaskType::AllOnes;
    return buildAttentionMask(req, mConfig->backend_type());
}

VARP Embedding::gen_position_ids(int seq_len) {
    auto position_ids = _Input({1, seq_len}, NCHW, halide_type_of<int>());
    auto ptr          = position_ids->writeMap<int>();
    for (int i = 0; i < seq_len; i++) {
        ptr[i] = i;
    }
    return position_ids;
}

}
}
