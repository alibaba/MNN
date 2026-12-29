#ifndef PROMPT_CACHE_UTILS_HPP
#define PROMPT_CACHE_UTILS_HPP

#include "core/StatePolicies.hpp"
#include <algorithm>
#include <fstream>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#include "MNN_generated.h"
#include "core/AttentionCommon.hpp"
#include "core/SessionState.hpp"
#include "core/Backend.hpp"
#include "core/FileLoader.hpp"
#include "core/MNNFileUtils.h"

namespace MNN {
namespace Express {
class VARP;
}
namespace Transformer {
class Llm;

// Rejected drafts occupy physical KV rows but have no corresponding history tokens.
inline int evaluatedHistoryLength(const SequenceStatePolicy& sequence) {
    for (const auto& action : sequence.actions()) {
        if (action.eraseReason == SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail) {
            return action.begin;
        }
    }
    return sequence.currentLength;
}

// A verified speculative tail has no corresponding target tokens to invalidate.
inline bool hasRawErase(const SequenceStatePolicy& sequence) {
    for (const auto& action : sequence.actions()) {
        if (action.kind == SequenceStatePolicy::Operation::Erase &&
            action.eraseReason == SequenceStatePolicy::EraseReason::Ordinary) {
            return true;
        }
    }
    return false;
}

inline void queueHistoryEdit(SequenceStatePolicy& sequence, int begin, int end = 0) {
    const int current = evaluatedHistoryLength(sequence);
    sequence.setEraseTail(sequence.currentLength - current, SequenceStatePolicy::EraseReason::VerifiedSpeculativeTail);
    sequence.erase(begin, (end == 0 ? current : end) - begin, SequenceStatePolicy::EraseReason::HistoryEdit);
}

inline size_t historyReplayPrefix(const SequenceStatePolicy::Step& step, bool needLogits) {
    // Without new input, a tail erase must replay the last retained token to refresh logits.
    if (needLogits && step.keptLen > 0 && step.unchangedPrefixLen == step.keptLen) {
        return step.keptLen - 1;
    }
    return step.unchangedPrefixLen;
}

// Only the unchanged prefix has valid positions and causal context. Re-prefill everything after it.
inline size_t matchPromptPrefix(const std::vector<int>& history, const std::vector<int>& prompt,
                                const SequenceStatePolicy& meta) {
    SequenceStatePolicy::Step plan;
    const int evaluated = evaluatedHistoryLength(meta);
    if (size_t(evaluated) > history.size() || meta.analyze(plan) != SequenceStateError::None ||
        (!meta.actions().empty() && !meta.hasHistoryEdit() && !meta.hasVerifiedSpeculativeTail(evaluated))) {
        return 0;
    }
    const size_t begin = plan.unchangedPrefixLen;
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

// Cache the graph inspection once. Padding can use operator kinds even when
// subgraphs or unknown recurrent formats rule out edits and prefix export.
struct ModelAttentionInfo {
    size_t recurrentWriters = 0;
    bool hasSparseCache = false;
    bool hasSparseWriter = false;
    bool hasShortConv = false;
    bool inspected = false;
    bool supported = false;
    // Every writer needs .k. Only short_conv omits .v.
    std::vector<bool> requiresValueFile;

    bool load(const std::string& modelPath, const uint8_t* data = nullptr, uint64_t size = 0) {
        std::vector<uint8_t> modelBuffer;
        const auto net = loadVerifiedNet(modelPath, modelBuffer, data, size);
        if (!net || !net->oplists()) {
            return false;
        }
        ModelAttentionInfo result;
        result.supported = !net->subgraphs() || net->subgraphs()->size() == 0;
        // Only writers consume a file index, in serialized order.
        for (const auto op : *net->oplists()) {
            if (op->type() == OpType_Attention) {
                const auto param = op->main_as_AttentionParam();
                if (!param) {
                    return false;
                }
                result.hasSparseCache |= usesSparseCache(op);
                if (param->kv_cache() && param->kv_shared_layer_index() < 0) {
                    result.hasSparseWriter |= param->has_token_indices();
                    result.requiresValueFile.push_back(true);
                }
            } else if (op->type() == OpType_SparseAttentionIndexer) {
                const auto param = op->main_as_SparseAttentionIndexerParam();
                if (!param) {
                    return false;
                }
                if (usesSparseCache(op)) {
                    result.hasSparseCache = true;
                    result.hasSparseWriter = true;
                }
            } else if (op->type() == OpType_LinearAttention) {
                const auto param = op->main_as_LinearAttentionParam();
                if (!param || !param->attn_type()) {
                    return false;
                }
                const auto type = param->attn_type()->str();
                const bool shortConv = type == "short_conv";
                result.supported &= shortConv || type == "gated_delta_rule";
                ++result.recurrentWriters;
                result.hasShortConv |= shortConv;
                result.requiresValueFile.push_back(!shortConv);
            }
        }
        result.inspected = true;
        *this = std::move(result);
        return supported;
    }
};

struct HistoryCheckpoint;
struct PleState;
struct LlmAttentionState {
    ModelAttentionInfo model;
    StepScope::Participants participants;
    std::shared_ptr<PleState> ple;
    std::shared_ptr<HistoryCheckpoint> checkpoint;

    bool stagePle(Llm& llm, StepScope& scope, const std::vector<Express::VARP>& outputs, int length);
    size_t restoreCheckpoint(Llm& llm, const ModuleContext& context, const std::vector<int>& kept, size_t begin, size_t previous);
    void saveCheckpoint(Llm& llm);
    void invalidateCheckpoint(size_t unchangedPrefix);
    void decode(Llm& llm, int maxTokens);
    static void endPrefix(Llm& llm);

    static bool rewindSparse(const ModuleContext& context, int length) {
        for (const auto& weak : context.sessions) {
            if (auto graph = weak.lock()) {
                for (const auto& entry : graph->entries) {
                    auto rewind = AttentionStateOps::get(entry).rewind;
                    if (rewind && !rewind(entry.data(), length)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool needsReplayOnErase() const {
        return ple || model.recurrentWriters != 0;
    }

    bool supportsPrefix(size_t writers) const {
        return model.supported && !ple && !model.hasSparseWriter && writers > 0 &&
               writers == model.requiresValueFile.size();
    }

    bool canVerify(const ModuleContext& context, bool taggedVerify) const {
        if (!model.supported || ple) {
            return false;
        }
        if (!model.recurrentWriters) {
            return true;
        }
        // Only gated_delta_rule can defer a verification block.
        if (!taggedVerify || model.hasShortConv) {
            return false;
        }
        size_t count = 0;
        for (const auto& weak : context.sessions) {
            if (auto graph = weak.lock()) {
                for (const auto& entry : graph->entries) {
                    count += AttentionStateOps::get(entry).supportsPendingBlock();
                }
            }
        }
        return count == model.recurrentWriters;
    }

    std::shared_ptr<SessionState> exportGraph(const ModuleContext& context) const {
        std::shared_ptr<SessionState> states;
        for (const auto& weak : context.sessions) {
            if (auto graph = weak.lock()) {
                if (states) {
                    return nullptr;
                }
                states = std::move(graph);
            }
        }
        if (!states || !supportsPrefix(states->entries.size())) {
            return nullptr;
        }
        for (const auto& entry : states->entries) {
            if (!AttentionStateOps::get(entry).view) {
                return nullptr;
            }
        }
        return states;
    }
};

inline std::mutex& prefixFileMutex() {
    static std::mutex mutex;
    return mutex;
}

inline bool publishPrefixMarkers(const std::vector<std::string>& markers) {
    size_t published = 0;
    for (const auto& marker : markers) {
        const auto file = MNNCreateFile(marker.c_str());
        if (file == INVALID_FILE || MNNCloseFile(file) != NO_ERROR) {
            if (file != INVALID_FILE) {
                MNNRemoveFile(marker.c_str());
            }
            for (size_t i = 0; i < published; ++i) {
                MNNRemoveFile(markers[i].c_str());
            }
            return false;
        }
        ++published;
    }
    return true;
}

// The legacy reader requires every sync marker. Publish these only after all payloads are closed.
inline bool exportPrefixFiles(const LlmAttentionState& layout, const ModuleContext& context, const std::string& path) {
    const auto states = layout.exportGraph(context);
    if (!states) {
        return false;
    }
    std::lock_guard<std::mutex> lock(prefixFileMutex());
    std::vector<std::string> payloads, markers;
    size_t published = 0;
    auto cleanup = [&]() {
        for (size_t i = 0; i < published; ++i) {
            MNNRemoveFile(payloads[i].c_str());
        }
        for (const auto& file : payloads) {
            MNNRemoveFile((file + ".part").c_str());
        }
        return false;
    };
    for (size_t i = 0; i < states->entries.size(); ++i) {
        AttentionPrefixView view;
        const auto& entry = states->entries[i];
        auto exportView = AttentionStateOps::get(entry).view;
        if (!exportView || !exportView(entry.data(), entry.backend(), view) || !view.key || !view.keyBytes ||
            layout.model.requiresValueFile[i] != (view.value && view.valueBytes)) {
            return cleanup();
        }
        const std::string base = path + "_" + std::to_string(i);
        for (int v = 0; v <= int(layout.model.requiresValueFile[i]); ++v) {
            const char* suffix = v ? ".v" : ".k";
            payloads.push_back(base + suffix);
            markers.push_back(base + "_sync" + suffix);
            const auto file = MNNCreateFile((payloads.back() + ".part").c_str());
            if (file == INVALID_FILE) {
                return cleanup();
            }
            const size_t size = v ? view.valueBytes : view.keyBytes;
            const auto written = MNNWriteFile(file, v ? view.value : view.key, size);
            if (MNNCloseFile(file) != NO_ERROR || written != size) {
                return cleanup();
            }
        }
    }
    for (const auto& marker : markers) {
        if (MNNFileExist(marker.c_str()) && MNNRemoveFile(marker.c_str()) != NO_ERROR) {
            return cleanup();
        }
    }
    for (const auto& file : payloads) {
        if (std::rename((file + ".part").c_str(), file.c_str()) != 0) {
            return cleanup();
        }
        ++published;
    }
    if (!publishPrefixMarkers(markers)) {
        return cleanup();
    }
    return true;
}

// During publication, validate every payload before creating the first marker.
inline bool validatePrefixCacheFiles(const std::string& prefixPath, const std::vector<bool>& requiresValueFile,
                                     std::vector<std::string>* pendingMarkers = nullptr) {
    if (requiresValueFile.empty()) {
        return false;
    }
    for (size_t layer = 0; layer < requiresValueFile.size(); ++layer) {
        const auto base = prefixPath + "_" + std::to_string(layer);
        // An absent K marker is a normal cache miss. K always needs a nonempty payload.
        if (!pendingMarkers && !MNNFileExist((base + "_sync.k").c_str())) {
            return false;
        }
        const bool hasValue = MNNFileExist((base + ".v").c_str());
        const bool hasValueSync = MNNFileExist((base + "_sync.v").c_str());
        if (hasValue != requiresValueFile[layer] || (!pendingMarkers && hasValueSync != requiresValueFile[layer])) {
            MNN_PRINT("Prefix cache required files missing or mismatched at layer %zu\n", layer);
            return false;
        }
        for (const char* suffix : {".k", ".v"}) {
            if (suffix[1] == 'v' && !requiresValueFile[layer]) {
                continue;
            }
            if (pendingMarkers) {
                pendingMarkers->emplace_back(base + "_sync" + suffix);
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
