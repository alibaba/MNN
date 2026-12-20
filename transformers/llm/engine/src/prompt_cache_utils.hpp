#ifndef PROMPT_CACHE_UTILS_HPP
#define PROMPT_CACHE_UTILS_HPP

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>
#include "MNN_generated.h"
#include "core/AttentionCommon.hpp"
#include "core/FileLoader.hpp"
#include "core/MNNFileUtils.h"

namespace MNN {
namespace Transformer {

// Only the unchanged prefix has valid positions and causal context. Re-prefill everything after it.
inline size_t matchEditedPromptPrefix(const std::vector<int>& history, const std::vector<int>& prompt,
                                      const KVMeta& meta, size_t end) {
    if (meta.remove > meta.previous || end > meta.previous || meta.previous > history.size()) {
        return 0;
    }
    const size_t begin = meta.previous - meta.remove;
    if (begin >= end) {
        return 0;
    }
    if (begin >= prompt.size() || !std::equal(history.begin(), history.begin() + begin, prompt.begin())) {
        return 0;
    }
    return begin;
}

inline const Net* loadVerifiedNet(const std::string& modelPath, std::vector<uint8_t>& modelBuffer,
                                  const uint8_t* data = nullptr, uint64_t size = 0) {
    using flatbuffers::soffset_t;
    if (!data && FileLoader::isFileRegion(modelPath)) {
        if (size == 0 || size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
            return nullptr;
        }
        FileLoader loader(modelPath.c_str(), true);
        if (!loader.valid()) {
            return nullptr;
        }
        modelBuffer.resize(static_cast<size_t>(size));
        if (!loader.read(reinterpret_cast<char*>(modelBuffer.data()), size)) {
            return nullptr;
        }
        data = modelBuffer.data();
    } else if (!data) {
        std::ifstream modelFile(modelPath, std::ios::binary | std::ios::ate);
        const auto modelSize = modelFile.tellg();
        if (modelSize <= 0 || modelSize >= FLATBUFFERS_MAX_BUFFER_SIZE) {
            return nullptr;
        }
        size = static_cast<size_t>(modelSize);
        modelBuffer.resize(static_cast<size_t>(size));
        modelFile.seekg(0);
        if (!modelFile.read(reinterpret_cast<char*>(modelBuffer.data()), modelBuffer.size())) {
            return nullptr;
        }
        data = modelBuffer.data();
    }
    if (size == 0 || size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
        return nullptr;
    }
    flatbuffers::Verifier verifier(data, static_cast<size_t>(size));
    if (!VerifyNetBuffer(verifier)) {
        return nullptr;
    }
    return GetNet(data);
}

// Only the layout is model-specific. Cache payloads and markers can change between requests.
inline bool inspectAttentionLayout(const Net* net, bool& linear, bool& sparse, std::vector<bool>& needsValue) {
    needsValue.clear();
    linear = sparse = false;
    if (!net || !net->oplists()) {
        return false;
    }
    bool supported = !net->subgraphs() || net->subgraphs()->size() == 0;
    for (const auto op : *net->oplists()) {
        if (op->type() == OpType_Attention) {
            const auto param = op->main_as_AttentionParam();
            if (!param) {
                return false;
            }
            if (param->kv_cache()) {
                sparse |= param->has_token_indices();
                if (param->kv_shared_layer_index() < 0) {
                    needsValue.push_back(true);
                }
            }
        } else if (op->type() == OpType_SparseAttentionIndexer) {
            const auto param = op->main_as_SparseAttentionIndexerParam();
            if (!param) {
                return false;
            }
            sparse |= usesSparseCache(op);
        } else if (op->type() == OpType_LinearAttention) {
            const auto param = op->main_as_LinearAttentionParam();
            if (!param || !param->attn_type()) {
                return false;
            }
            linear = true;
            const auto type = param->attn_type()->str();
            supported &= type == "short_conv" || type == "gated_delta_rule";
            needsValue.push_back(type != "short_conv");
        }
    }
    // K/V files cannot restore the sparse indexer's history.
    if (!supported || sparse) {
        needsValue.clear();
    }
    return true;
}

inline bool validatePrefixCacheFiles(const std::string& prefixPath, const std::vector<bool>& needsValue) {
    if (needsValue.empty()) {
        return false;
    }
    for (size_t layer = 0; layer < needsValue.size(); ++layer) {
        const auto base = prefixPath + "_" + std::to_string(layer);
        const bool hasValue = MNNFileExist((base + ".v").c_str());
        const bool hasValueSync = MNNFileExist((base + "_sync.v").c_str());
        if (!MNNFileExist((base + "_sync.k").c_str()) ||
            hasValue != needsValue[layer] || hasValueSync != needsValue[layer]) {
            MNN_PRINT("Prefix cache required files missing or mismatched at layer %zu\n", layer);
            return false;
        }
        for (const char* suffix : {".k", ".v"}) {
            if (suffix[1] == 'v' && !needsValue[layer]) {
                continue;
            }
            const auto path = base + suffix;
            auto file = MNNOpenFile(path.c_str(), MNN_FILE_READ);
            const size_t size = file == INVALID_FILE ? INVALID_SIZE : MNNGetFileSize(file);
            if (file != INVALID_FILE) {
                MNNCloseFile(file);
            }
            if (size == INVALID_SIZE || size == 0) {
                MNN_PRINT("Prefix cache data file missing or empty: %s\n", path.c_str());
                return false;
            }
        }
    }
    return true;
}

// Strip <think>...</think> blocks from cached prompt text.
// When enable_thinking is active, the template appends <think>...</think>
// to the last assistant message only. Since it won't be last on the next
// turn, stripping ensures the cached text matches the next turn's rendering.
inline void stripThinkBlocks(std::string& text) {
    while (true) {
        auto start = text.find("<think>");
        if (start == std::string::npos)
            break;
        auto end = text.find("</think>", start);
        if (end == std::string::npos)
            break;
        end += 8;
        while (end < text.size() && (text[end] == '\n' || text[end] == '\r'))
            end++;
        text.erase(start, end - start);
    }
}

template <typename Decode>
inline std::string evaluatedPromptText(const std::string& rendered, const std::vector<int>& history,
                                       size_t evaluatedTokens, size_t prefixTokens, Decode decode) {
    if (evaluatedTokens == 0 || evaluatedTokens > history.size() || prefixTokens > evaluatedTokens) {
        return {};
    }
    std::string text;
    for (size_t i = prefixTokens; i < evaluatedTokens; ++i) {
        text += decode(history[i]);
    }
    return rendered.compare(0, text.size(), text) == 0 ? text : std::string();
}

}  // namespace Transformer
}  // namespace MNN

#endif  // PROMPT_CACHE_UTILS_HPP
