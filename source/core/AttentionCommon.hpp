//
//  AttentionCommon.hpp
//  MNN
//
//  Conventions shared by the LLM engine (producer) and every Attention / LinearAttention backend (consumer).
//

#ifndef MNNAttentionCommon_hpp
#define MNNAttentionCommon_hpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <climits>
#include <limits>
#include <utility>
#include <vector>
#include "MNN_generated.h"
#include "core/KVMeta.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {

// The Attention op's mask input is classified by shape only:
//   absent / rank 0       causal when kv_cache=true, otherwise no masking
//   rank 1, one element   bidirectional, nothing masked
//   anything else         dense additive mask, added to QK as-is
// Backends must never read the mask value to classify it: on Metal the host->device upload
// has not run yet at encode time, so the contents are stale.

// Conventional values written into a one-element mask. Debug aid only; never read.
constexpr float kAttentionMaskCausal        = 0.0f;
constexpr float kAttentionMaskBidirectional = 1.0f;
// Rank of the bidirectional one-element mask.
constexpr int kAttentionMaskBidirectionalDims = 1;

// `dims` = Tensor::dimensions(), `elems` = Tensor::elementSize(); `hasMask` is false when
// the op has no mask input.
inline bool IsAttentionMaskCausalSentinel(bool hasMask, int dims) {
    return !hasMask || dims == 0;
}
inline bool IsAttentionMaskBidirectionalSentinel(bool hasMask, int dims, int elems) {
    return hasMask && dims == kAttentionMaskBidirectionalDims && elems == 1;
}
// Whether the causal triangle applies. kv_cache=false ops (encoders, cross attention, fused
// FMHA without mask) must not be made causal.
inline bool IsAttentionMaskCausal(bool hasMask, int dims, bool kvCache) {
    return IsAttentionMaskCausalSentinel(hasMask, dims) && kvCache;
}

// ---- LinearAttention input layout ----
// Index of the short-conv weight among LinearAttention inputs; -1 when the variant has none.
//   inputs.size() >= 4 : index 3
//   inputs.size() == 2 : index 1 for the short-conv variant, otherwise -1
inline int linearAttentionWeightIndex(bool shortConv, std::size_t inputCount) {
    if (inputCount >= 4) {
        return 3;
    }
    return shortConv && inputCount == 2 ? 1 : -1;
}

inline bool needsIndexerCache(const SparseAttentionIndexerParam* param) {
    return param && param->algorithm() == SparseAttentionAlgorithm_QSA;
}

inline bool usesSparseCache(const Op* op) {
    if (op->type() == OpType_SparseAttentionIndexer) {
        auto param = op->main_as_SparseAttentionIndexerParam();
        return needsIndexerCache(param) && param->kv_cache();
    }
    auto param = op->type() == OpType_Attention ? op->main_as_AttentionParam() : nullptr;
    return param && param->has_token_indices() && param->kv_cache();
}

template <typename Cache>
inline void bindSparseAttentionState(RuntimeStateBinding<Cache>& state, Backend* backend, const Op* op,
                                     const void* device = nullptr, std::shared_ptr<void> owner = nullptr) {
    auto meta = static_cast<KVMeta*>(backend->getMetaPtr());
    const auto indexer = op->main_as_SparseAttentionIndexerParam();
    if (indexer && !needsIndexerCache(indexer)) {
        if (indexer->kv_cache()) {
            state.bindPosition(meta, device);
        }
        return;
    }
    // Serialized output IDs survive repacking and reconstruction within a request.
    auto ids = op->outputIndexes();
    const int id = ids && ids->size() == 1 ? ids->Get(0) : -1;
    const int slot = id >= 0 && id <= INT_MAX / 2 ? 2 * id + int(indexer != nullptr) : -1;
    state.bind(meta, device, slot, std::move(owner), usesSparseCache(op));
}

struct QSAConfig {
    explicit QSAConfig(const SparseAttentionIndexerParam* param)
        : ratio(param->compress_ratio()), topK(ratio > 0 ? param->token_budget() / ratio : 0),
          epsilon(param->epsilon()) {}

    int rowStride() const {
        const int64_t width = (int64_t(topK) + 1) * ratio;
        return topK > 0 && width > 0 && width <= INT_MAX ? int(width) : 0;
    }
    int ratio;
    int topK;
    float epsilon;
};

struct SparseAttentionStep {
    int prevLen = 0;
    int unchangedPrefixLen = 0;
    int keptLen = 0;
    int appendLen = 0;
    int committedLen = 0;
    std::vector<std::pair<int, int>> reserves;

    bool resetsHistory() const { return keptLen == 0; }
    bool hasCompaction() const { return !reserves.empty(); }

    int tokenCapacity(int capacity, int stride) const {
        if (capacity >= committedLen) {
            return capacity;
        }
        const int64_t grown = int64_t(capacity) + std::max(capacity / 2, 256);
        return static_cast<int>(std::min<int64_t>(std::max<int64_t>(committedLen, grown), INT_MAX / stride));
    }

    template <typename Copy>
    void copyRetained(Copy copy) const {
        int dst = unchangedPrefixLen;
        if (dst > 0) {
            copy(0, 0, dst);
        }
        for (const auto& span : reserves) {
            copy(span.first, dst, span.second);
            dst += span.second;
        }
    }
};

inline ErrorCode planSparseAttention(const KVMeta* meta, int cachedLength, int length, SparseAttentionStep& step) {
    if (length <= 0 || cachedLength < 0) {
        return INPUT_DATA_ERROR;
    }
    step.reserves.clear();
    step.prevLen = step.unchangedPrefixLen = step.keptLen = cachedLength;
    if (meta) {
        if (meta->file_flag != KVMeta::NoChange) {
            return NOT_SUPPORT;
        }
        const bool discardAll = meta->remove == meta->previous && meta->n_reserve == 0;
        if (meta->previous > INT_MAX || meta->remove > meta->previous ||
            (!discardAll && meta->previous != static_cast<size_t>(cachedLength)) ||
            (meta->add && meta->add != static_cast<size_t>(length)) || meta->n_reserve < 0 ||
            (meta->n_reserve > 0 && !meta->reserve)) {
            return INPUT_DATA_ERROR;
        }
        step.prevLen = static_cast<int>(meta->previous);
        const int base = static_cast<int>(meta->previous - meta->remove);
        step.unchangedPrefixLen = step.keptLen = base;
        int lastEnd = 0;
        for (int region = 0; region < meta->n_reserve; ++region) {
            const int begin = meta->reserve[2 * region];
            const int count = meta->reserve[2 * region + 1];
            if (begin < lastEnd || count <= 0 || begin > static_cast<int>(meta->remove) ||
                count > static_cast<int>(meta->remove) - begin) {
                return INPUT_DATA_ERROR;
            }
            // A retained run at its original position extends the reusable prefix.
            if (base + begin == step.keptLen) {
                step.unchangedPrefixLen += count;
            } else if (!step.reserves.empty() && begin == lastEnd) {
                step.reserves.back().second += count;
            } else {
                step.reserves.emplace_back(base + begin, count);
            }
            lastEnd = begin + count;
            step.keptLen += count;
        }
    }
    if (step.keptLen > INT_MAX - length) {
        return INPUT_DATA_ERROR;
    }
    step.appendLen = length;
    step.committedLen = step.keptLen + length;
    return NO_ERROR;
}

inline int validQSABlocks(const SparseAttentionStep& step, int count, int ratio) {
    return std::min(count, step.unchangedPrefixLen / ratio);
}

inline ErrorCode parseSparseAttentionMaskDims(const Tensor* maskTensor, int length, int total,
                                              int& maskMode, int& maskStride, int& maskGap) {
    const int maskDims = maskTensor->dimensions();
    const int maskElems = maskTensor->elementSize();
    maskMode = 0;
    maskStride = total;
    maskGap = 0;
    if (maskDims == 0) {
        maskMode = 1;
    } else if (maskDims == 1 && maskElems == 1) {
        maskMode = 2;
    } else if (maskElems == int64_t(length) * length) {
        maskStride = length;
        maskGap = total - length;
    } else if (maskElems != int64_t(length) * total) {
        return INPUT_DATA_ERROR;
    }
    return NO_ERROR;
}

inline bool validateSparseAttentionMask(const Tensor* mask, int length) {
    if (!mask || TensorUtils::getDescribe(mask)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        return false;
    }
    if (mask->getType() != halide_type_of<float>() && mask->getType() != halide_type_of<int>()) {
        return false;
    }
    for (int axis = 0; axis < mask->dimensions(); ++axis) {
        if (mask->length(axis) <= 0) {
            return false;
        }
    }
    const int maskDims = mask->dimensions();
    if (maskDims == 0 || (maskDims == 1 && mask->elementSize() == 1)) {
        return true;
    }
    return maskDims == 4 && mask->length(0) == 1 && mask->length(1) == 1 && mask->length(2) == length &&
           mask->length(3) >= length;
}

// SparseAttentionIndexer (QSA) inputs: index query, raw index key, index gamma, cos, sin, mask.
inline bool validateQSAIndexer(const SparseAttentionIndexerParam* param, const std::vector<Tensor*>& inputs) {
    if (inputs.size() != 6 ||
        !std::isfinite(param->epsilon()) || param->epsilon() <= 0.0f) {
        return false;
    }
    for (int index = 0; index < 5; ++index) {
        auto tensor = inputs[index];
        if (!tensor || TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
            tensor->getType() != halide_type_of<float>()) {
            return false;
        }
        for (int axis = 0; axis < tensor->dimensions(); ++axis) {
            if (tensor->length(axis) <= 0) {
                return false;
            }
        }
    }
    auto indexQuery = inputs[0];
    if (indexQuery->dimensions() != 4 || indexQuery->length(0) != 1) {
        return false;
    }
    const int length = indexQuery->length(1);
    const int indexDim = indexQuery->length(3);
    auto indexKey = inputs[1];
    auto indexGamma = inputs[2];
    auto cosine = inputs[3];
    auto sine = inputs[4];
    if (indexKey->dimensions() != 3 || indexKey->length(0) != 1 || indexKey->length(1) != length ||
        indexKey->length(2) != indexDim || indexGamma->dimensions() != 1 || indexGamma->length(0) != indexDim ||
        cosine->dimensions() != 3 || cosine->length(0) != 1 || cosine->length(1) != length ||
        sine->dimensions() != 3 || sine->length(0) != 1 || sine->length(1) != length ||
        sine->length(2) != cosine->length(2) || cosine->length(2) > indexDim || cosine->length(2) % 2 != 0) {
        return false;
    }
    return validateSparseAttentionMask(inputs[5], length);
}

inline int sparseIndexerRowStride(const Op* op, const std::vector<Tensor*>& inputs) {
    auto param = op->main_as_SparseAttentionIndexerParam();
    if (!param) {
        return 0;
    }
    if (param->algorithm() == SparseAttentionAlgorithm_QSA) {
        if (!validateQSAIndexer(param, inputs)) {
            return 0;
        }
        const int stride = QSAConfig(param).rowStride();
        return stride <= INT_MAX / inputs[0]->length(1) ? stride : 0;
    }
    if (param->algorithm() != SparseAttentionAlgorithm_SlidingWindow || inputs.size() != 1 || !inputs[0] ||
        inputs[0]->dimensions() != 4 || inputs[0]->length(0) != 1 || inputs[0]->length(1) <= 0 ||
        inputs[0]->getType() != halide_type_of<float>()) {
        return 0;
    }
    const int window = param->window_size();
    return window > 0 && window < INT_MAX / inputs[0]->length(1) ? window + 1 : 0;
}

// Input 4 is int32 [1, L, stride], shared by all heads. Each row starts with a count:
// -1 uses the mask, 0 yields zero, otherwise the producer supplies the final set of unique KV positions in [0, total).
inline bool validateIndexedSparseAttention(const Op* op, const std::vector<Tensor*>& inputs) {
    auto attention = op && op->type() == OpType_Attention ? op->main_as_AttentionParam() : nullptr;
    if (!attention || !attention->has_token_indices() || attention->output_c4() ||
        attention->layer_index() >= 0 || attention->kv_shared_layer_index() >= 0 ||
        attention->kv_shared_layer() || (attention->mhq_quant() && attention->mhq_quant()->size() != 0)) {
        return false;
    }
    if (inputs.size() != 5 && inputs.size() != 6) {
        return false;
    }
    for (int index = 0; index < 3; ++index) {
        auto tensor = inputs[index];
        if (!tensor || TensorUtils::getDescribe(tensor)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
            tensor->getType() != halide_type_of<float>()) {
            return false;
        }
        for (int axis = 0; axis < tensor->dimensions(); ++axis) {
            if (tensor->length(axis) <= 0) {
                return false;
            }
        }
    }
    auto query = inputs[0];
    auto key = inputs[1];
    auto value = inputs[2];
    if (query->dimensions() != 4 || query->length(0) != 1) {
        return false;
    }
    const int length = query->length(1);
    if (key->dimensions() != 4 || key->length(0) != 1 || key->length(1) != length ||
        query->length(2) % key->length(2) != 0 || key->length(3) != query->length(3) ||
        value->dimensions() != 4 || value->length(0) != 1 || value->length(1) != length ||
        value->length(2) != key->length(2) || value->length(3) != key->length(3)) {
        return false;
    }
    if (inputs.size() == 6 && (!inputs[5] || inputs[5]->dimensions() != 1 ||
        inputs[5]->length(0) != query->length(2) || inputs[5]->getType() != halide_type_of<float>())) {
        return false;
    }
    if (!validateSparseAttentionMask(inputs[3], length)) {
        return false;
    }
    auto sparseIndices = inputs[4];
    if (!sparseIndices || TensorUtils::getDescribe(sparseIndices)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
        sparseIndices->getType() != halide_type_of<int>() || sparseIndices->dimensions() != 3 ||
        sparseIndices->length(0) != 1 || sparseIndices->length(1) != length || sparseIndices->length(2) < 1 ||
        sparseIndices->length(2) > INT_MAX / length) {
        return false;
    }
    return true;
}

// ---- HyperConnection helpers ----

struct HyperConnectionConfig {
    int phase;
    int streams;
    int hiddenSize;
    int rank;
    float epsilon;
    int hasInject;
};

inline bool parseHyperConnection(const Op* op, HyperConnectionConfig& config) {
    const auto extra = op && op->type() == OpType_HyperConnection ? op->main_as_Extra() : nullptr;
    if (!extra || !extra->attr()) {
        return false;
    }
    constexpr const char* keys[] = {"phase", "streams", "hidden_size", "rank", "epsilon", "has_inject"};
    constexpr size_t count = sizeof(keys) / sizeof(keys[0]);
    const Attribute* fields[count] = {};
    for (const auto attr : *extra->attr()) {
        if (!attr || !attr->key()) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            if (std::strcmp(keys[i], attr->key()->c_str()) != 0) {
                continue;
            }
            if (fields[i]) {
                return false;
            }
            fields[i] = attr;
            break;
        }
    }
    for (auto field : fields) {
        if (!field) {
            return false;
        }
    }
    config = {fields[0]->i(), fields[1]->i(), fields[2]->i(), fields[3]->i(), fields[4]->f(), fields[5]->i()};
    return config.phase >= 0 && config.phase <= 3 && config.streams > 0 &&
           config.hiddenSize > 0 && config.rank > 0 && std::isfinite(config.epsilon) && config.epsilon > 0.0f &&
           (config.hasInject == 0 || config.hasInject == 1) &&
           config.hiddenSize <= INT_MAX / config.streams &&
           config.rank <= INT_MAX - config.hasInject * config.streams;
}

inline bool hyperConnectionTensorSupported(const Tensor* tensor) {
    if (!tensor || tensor->getType() != halide_type_of<float>()) {
        return false;
    }
    const auto describe = TensorUtils::getDescribe(tensor);
    if (describe->applyQuant && describe->quantAttr) {
        return false;
    }
    const auto format = describe->dimensionFormat;
    if (format != MNN_DATA_FORMAT_NCHW && format != MNN_DATA_FORMAT_NHWC) {
        return false;
    }
    int64_t elements = 1;
    for (int axis = tensor->dimensions() - 1; axis >= 0; --axis) {
        if (tensor->length(axis) <= 0) {
            return false;
        }
        elements *= tensor->length(axis);
        if (elements > INT_MAX) {
            return false;
        }
    }
    return true;
}

inline bool validateHyperConnection(const Op* op, const std::vector<Tensor*>& inputs,
                                    HyperConnectionConfig* result = nullptr) {
    HyperConnectionConfig config;
    if (!parseHyperConnection(op, config)) {
        return false;
    }
    const int inputCount = config.phase == 1 ? 1 : (config.phase == 3 ? 3 : 2);
    if (inputs.size() != inputCount) {
        return false;
    }
    for (int i = 0; i < inputCount; ++i) {
        const int dimensions = config.phase == 0 && i == 1 ? 1 : 3;
        if (!hyperConnectionTensorSupported(inputs[i]) || inputs[i]->dimensions() != dimensions) {
            return false;
        }
    }
    const int batch = inputs[0]->length(0);
    const int seq = inputs[0]->length(1);
    const int width = config.streams * config.hiddenSize;
    bool valid = false;
    switch (config.phase) {
        case 0:
            valid = inputs[0]->length(2) == width && inputs[1]->length(0) == width;
            break;
        case 1:
            valid = inputs[0]->length(2) == config.rank + config.hasInject * config.streams;
            break;
        case 2:
            valid = inputs[0]->length(2) == width && inputs[1]->shape() == inputs[0]->shape();
            break;
        case 3:
            valid = inputs[0]->length(2) == width &&
                    inputs[1]->shape() == std::vector<int>({batch, seq, config.hiddenSize}) &&
                    inputs[2]->shape() == std::vector<int>({batch, seq, config.streams});
            break;
    }
    if (valid && result) {
        *result = config;
    }
    return valid;
}

inline bool validateHyperConnection(const Op* op, const std::vector<Tensor*>& inputs,
                                    const std::vector<Tensor*>& outputs, HyperConnectionConfig* result = nullptr) {
    HyperConnectionConfig config;
    if (!validateHyperConnection(op, inputs, &config) ||
        outputs.size() != (config.phase == 1 ? 1 + config.hasInject : 1)) {
        return false;
    }
    for (int i = 0; i < outputs.size(); ++i) {
        int width = config.streams * config.hiddenSize;
        if (config.phase == 1) {
            width = i == 0 ? config.rank : config.streams;
        } else if (config.phase == 2) {
            width = config.hiddenSize;
        }
        const auto format = TensorUtils::getDescribe(inputs[0])->dimensionFormat;
        if (!hyperConnectionTensorSupported(outputs[i]) ||
            outputs[i]->shape() != std::vector<int>({inputs[0]->length(0), inputs[0]->length(1), width}) ||
            TensorUtils::getDescribe(outputs[i])->dimensionFormat != format) {
            return false;
        }
    }
    if (result) {
        *result = config;
    }
    return true;
}

} // namespace MNN

#endif /* MNNAttentionCommon_hpp */
