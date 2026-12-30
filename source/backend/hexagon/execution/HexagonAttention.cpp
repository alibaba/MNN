#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/StatePolicies.hpp"
#include "HexagonRuntime.hpp"
#include "core/AttentionState.hpp"
#include "HexagonAttention.hpp"
#include "HexagonAttentionUtils.hpp"
#include <climits>
#include <cmath>
#include "backend/hexagon/backend/HexagonBackend.hpp"
#include "MNN_generated.h"
#include "core/TensorUtils.hpp"
#include "core/OpCommonUtils.hpp"
#include "core/AttentionCommon.hpp"
#include "backend/hexagon/htp-ops-lib/include/htp_command.h"
#include "backend/hexagon/htp-ops-lib/include/htp_attn_params.h"
#include <algorithm>
#include <string.h>
#define HEXAGON_KV_PAGE_SIZE 256
// Largest KV extent the grouped-causal prefill path covers; must equal ATTN_FIXED_WORKSPACE_KV in
// htp-ops-lib/src/dsp/attention_private.hpp. Beyond it the DSP walks the cache page by page, which
// only touches one page at a time, so the workspace stays at the old 2048 columns there.
#define HEXAGON_ATTN_FIXED_WORKSPACE_KV 4096
#define HEXAGON_ATTN_ONLINE_WORKSPACE_KV 2048
#define HEXAGON_ATTN_PREFILL_SEGMENT_Q 64
// Per-oy V-weight DMA descriptor budget in the skel; must equal ATTN_HMX_MAX_WEIGHT_DESCS in
// htp-ops-lib/src/dsp/attention_private.hpp.
#define HEXAGON_ATTN_MAX_WEIGHT_DESCS 128
// SV reduction tiles must fit the skel's pair-pack bound: ceil(tokens/64) <= 64.
#define HEXAGON_ATTN_MAX_VISION_TOKENS 4096
namespace MNN {

static constexpr int kFlashAttnPageTableInputIndex = 4;

// Descriptors the non-paged SV matmul needs: ceil(kp/8) k-tile blocks per output-tile chunk, chunks
// capped at 8 tiles. paddedDim is the 64-aligned head dim the skel actually computes with.
static int svWeightDescs(int columns, int paddedDim) {
    const int kp = (columns + 31) / 32;
    const int np = std::min(paddedDim / 32, 8);
    return ((kp + 7) / 8) * np;
}

// Mirror skel DMA/VTCM bounds (uint16 QK roi_width/row stride, SV pair-packs/descs, and
// DSP_CAP_ATTN_VFIX for causal / kv>=993 / partial q blocks / unaligned headDim).
static bool visionFlashShapeOk(const HexagonRuntime* runtime, int tokens, int heads, int headDim, bool causal) {
    const int paddedDim = (headDim + 63) & ~63;
    if (headDim <= 0 || heads <= 0 || paddedDim > 960 || tokens <= 0 || tokens > HEXAGON_ATTN_MAX_VISION_TOKENS) {
        return false;
    }
    if ((size_t)heads * paddedDim * sizeof(int16_t) > 65535) {
        return false;
    }
    if (svWeightDescs(tokens, paddedDim) > HEXAGON_ATTN_MAX_WEIGHT_DESCS) {
        return false;
    }
    // Bound attn_hmx_matmul VTCM scratch against device VTCM so smaller devices fall back to CPU.
    if (runtime != nullptr && runtime->info().vtcmSize > 0) {
        const int maxK = std::max(tokens, paddedDim);
        const size_t maxKp = (size_t)(maxK + 31) / 32;
        const size_t maxPairPacks = (size_t)(maxK + 63) / 64;
        const size_t kernelVtcmBytes = maxKp * 34816 + maxPairPacks * 4096 + 16640;
        if (kernelVtcmBytes > (size_t)runtime->info().vtcmSize) {
            return false;
        }
    }
    if ((runtime == nullptr || (runtime->info().capabilities & DSP_CAP_ATTN_VFIX) == 0) &&
        (causal || tokens > 992 || (tokens % 64) != 0 || (headDim % 64) != 0)) {
        return false;
    }
    return true;
}

static bool attentionOpKvCache(const Op* op) {
    if (op != nullptr) {
        auto param = op->main_as_AttentionParam();
        if (param != nullptr) {
            return param->kv_cache();
        }
    }
    return true;  // schema default, matches CPUAttention
}

static int groupedCausalWorkspaceRows(int qoLen, int nHeads, int nKvHeads, int headDim, bool hasExplicitMask) {
    if (hasExplicitMask || qoLen <= 8 || headDim % 64 != 0 ||
        nKvHeads <= 0 || nHeads % nKvHeads != 0) {
        return 0;
    }
    const int gqaFactor = nHeads / nKvHeads;
    // Must stay in sync with the DSP's grouped-path gate (attention_sync_setup.cc): when the DSP groups,
    // each worker's workspace holds rows = gqaFactor * qRows, so the host has to reserve that many rows or
    // the worker slots overlap. The old <= 4 bound left gqa 5..8 models with a 64-row reservation while
    // the DSP grouped into up to gqa*32 rows: at pp512 that still fit inside the fixed 2048-column layout
    // by luck, and any longer prompt overran the workspace.
    if (gqaFactor <= 1 || gqaFactor > 8) {
        return 0;
    }
    // Only the upper bound matters here: the DSP picks a group size <= this one for the actual shape
    // (htp_attn_causal_group_q_rows), so sizing for the maximum is always sufficient.
    const int qRows = std::min(qoLen, htp_attn_causal_group_q_cap(qoLen, gqaFactor));
    return gqaFactor * qRows;
}

struct FlashAttnParam {
    int qo_len;
    int seq_current;
    int seq_add;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    float scale;
    int mask_stride;
    int max_kv_len;
    int page_count;
    int page_size;
    int page_table_capacity;
    int value_c4;
    // Columns actually reserved below. The DSP bounds its non-online paths by this because the command
    // is reused after the build while the KV extent keeps growing; see sync_attention_fixed_kv().
    int workspace_kv;
    // Bitmask of HTP_ATTN_KV_QUANT_K (bit 0) / HTP_ATTN_KV_QUANT_V (bit 1). 0 = lossless FP16 KV.
    int kv_quant_mode;
};

struct FlashAttentionBlockParam {
    int batch;
    int heads;
    int tokens;
    int chunk;
    int head_dim;
    float scale;
};

struct VisionAttentionParam {
    int batch;
    int tokens;
    int heads;
    int headDim;
    float scale;
    int maskStride;
    int workspaceBytes;
};

static int flashAttentionBlockAlignUp(int value, int alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

static size_t flashAttentionBlockAlignUpSize(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

static size_t flashAttentionBlockWorkspaceBytes(int batch, int heads, int chunk, int headDim) {
    const int chunkPadded = flashAttentionBlockAlignUp(chunk, 32);
    if (chunkPadded > 32 || headDim != 64) {
        return 0;
    }
    constexpr int kHmxKvBlock = 256;
    constexpr int kHmxKvBlockTiles = kHmxKvBlock / 32;
    const int seqBlocks = (chunkPadded + kHmxKvBlock - 1) / kHmxKvBlock;
    const int kIcP = flashAttentionBlockAlignUp(headDim, 32) / 32;
    const int vOcP = flashAttentionBlockAlignUp(headDim, 32) / 32;
    const size_t packedKBytes = (size_t)seqBlocks * heads * kHmxKvBlockTiles * kIcP * 1024 * sizeof(int16_t);
    const size_t packedVBytes = (size_t)seqBlocks * heads * vOcP * kHmxKvBlockTiles * 1024 * sizeof(int16_t);
    size_t headWorkspaceBytes = 0;
    headWorkspaceBytes = flashAttentionBlockAlignUpSize(headWorkspaceBytes + 256 * 32 * sizeof(float), 128);
    headWorkspaceBytes = flashAttentionBlockAlignUpSize(headWorkspaceBytes + 256 * 32 * sizeof(int16_t), 128);
    headWorkspaceBytes = flashAttentionBlockAlignUpSize(headWorkspaceBytes + 256 * 64 * sizeof(float), 128);
    headWorkspaceBytes = flashAttentionBlockAlignUpSize(headWorkspaceBytes + 256 * sizeof(float), 128);
    headWorkspaceBytes = flashAttentionBlockAlignUpSize(headWorkspaceBytes + 256 * sizeof(float), 128);

    size_t offset = 0;
    offset = flashAttentionBlockAlignUpSize(offset + (size_t)batch * packedKBytes, 128);
    offset = flashAttentionBlockAlignUpSize(offset + (size_t)batch * packedVBytes, 128);
    offset = flashAttentionBlockAlignUpSize(offset + (size_t)batch * heads * headWorkspaceBytes, 128);
    return offset;
}

static size_t visionFlashAttentionWorkspaceBytes(int tokens, int heads, int headDim, int maskStride, int maxThreads) {
    constexpr int kHmxKvBlock = 256;
    constexpr int kHmxKvBlockTiles = kHmxKvBlock / 32;
    // Must mirror htp_ops_vision_flash_attention_fp16: head dims that are not 64-aligned are padded
    // (zero lanes) so the HMX flash path can serve them, and the padded Q/K/V staging lives at the
    // tail of the same workspace.
    const int paddedDim = (headDim + 63) & ~63;
    const int seqBlocks = (tokens + kHmxKvBlock - 1) / kHmxKvBlock;
    const int dimTiles = flashAttentionBlockAlignUp(paddedDim, 32) / 32;
    const int queryBlock = std::min(tokens, 64);
    const int tokensPadded = flashAttentionBlockAlignUp(tokens, 32);
    const int workerSlots = visionAttentionWorkerSlots(maxThreads);
    const size_t packedKBytes =
        (size_t)seqBlocks * heads * kHmxKvBlockTiles * dimTiles * 1024 * sizeof(int16_t);
    const size_t packedVBytes = packedKBytes;
    size_t workerBytes = flashAttentionBlockAlignUpSize((size_t)queryBlock * tokensPadded * sizeof(float), 128);
    workerBytes = flashAttentionBlockAlignUpSize(
        workerBytes + (size_t)queryBlock * tokensPadded * sizeof(int16_t), 128);

    size_t offset = packedKBytes;
    offset = flashAttentionBlockAlignUpSize(offset, 128);
    offset = flashAttentionBlockAlignUpSize(offset + packedVBytes, 128);
    offset = flashAttentionBlockAlignUpSize(
        offset + (size_t)queryBlock * heads * paddedDim * sizeof(int16_t), 128);
    offset = flashAttentionBlockAlignUpSize(offset + (size_t)workerSlots * workerBytes, 128);
    // Always sized: mask-less calls run with a synthesized all-zero mask of `tokens` columns
    // (mirrors effMaskStride in htp_ops_vision_flash_attention_fp16).
    const int effMaskStride = maskStride > 0 ? maskStride : tokens;
    offset = flashAttentionBlockAlignUpSize(offset + (size_t)queryBlock * effMaskStride * sizeof(float), 128);
    if (paddedDim != headDim) {
        const size_t padTensorBytes = flashAttentionBlockAlignUpSize(
            (size_t)tokens * heads * paddedDim * sizeof(int16_t), 128);
        offset += 3 * padTensorBytes;
    }
    return offset + 127;
}

static bool isVisionAttentionShape(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    return (inputs.size() == 3 || inputs.size() == 4) && outputs.size() == 1 && inputs[0] != nullptr &&
           inputs[1] != nullptr && inputs[2] != nullptr && inputs[0]->dimensions() == 4 &&
           inputs[1]->dimensions() == 4 && inputs[2]->dimensions() == 4 &&
           TensorUtils::getDescribe(inputs[2])->dimensionFormat != MNN_DATA_FORMAT_NC4HW4;
}

// Shared validation for create() and onBuildCmd() so unsupported shapes/masks fall back to CPU.
static bool validateVisionAttention(const HexagonRuntime* runtime, bool kvCache, bool hasMeta,
                                    const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    int* outMaskStride = nullptr, Tensor** outValidMask = nullptr,
                                    size_t* outWorkspaceBytes = nullptr) {
    auto Q = inputs[0];
    auto K = inputs[1];
    auto V = inputs[2];
    auto mask = inputs.size() > 3 ? inputs[3] : nullptr;
    auto output = outputs[0];
    if (output == nullptr ||
        TensorUtils::getDescribe(Q)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(K)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(V)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        TensorUtils::getDescribe(output)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
        Q->length(0) <= 0 ||
        Q->length(0) != K->length(0) || Q->length(0) != V->length(0) ||
        Q->length(1) != K->length(1) || Q->length(1) != V->length(1) ||
        Q->length(2) != K->length(2) || Q->length(2) != V->length(2) ||
        Q->length(3) != K->length(3) || Q->length(3) != V->length(3) ||
        HexagonBackend::getBytes(Q) != 2 || HexagonBackend::getBytes(K) != 2 ||
        HexagonBackend::getBytes(V) != 2 || HexagonBackend::getBytes(output) != 2 ||
        (mask != nullptr && mask->dimensions() >= 2 && HexagonBackend::getBytes(mask) != 2)) {
        return false;
    }
    const bool hasMask = mask != nullptr;
    const bool causal = IsAttentionMaskCausal(hasMask, hasMask ? mask->dimensions() : 0, kvCache);
    if (hasMask && mask->dimensions() == 1 && mask->elementSize() != 1) {
        return false;
    }
    if (kvCache && hasMeta) {
        return false;
    }
    const int tokens = Q->length(1);
    int maskStride = causal ? -1 : 0;
    Tensor* validMask = nullptr;
    if (!causal && hasMask && mask->dimensions() >= 2) {
        const int maskRank = mask->dimensions();
        int maskDimensions[3] = {0, 0, 0};
        for (int i = 0; i < maskRank && i < 3; ++i) {
            maskDimensions[i] = mask->length(i);
        }
        if (!validateVisionAttentionMaskShape(Q->length(0), tokens, maskRank, maskDimensions)) {
            return false;
        }
        maskStride = tokens;
        validMask = mask;
    }
    if (!visionFlashShapeOk(runtime, tokens, Q->length(2), Q->length(3), causal)) {
        return false;
    }
    const int maxThreads = runtime != nullptr ? runtime->info().maxThreads : 0;
    const size_t workspaceBytes =
        visionFlashAttentionWorkspaceBytes(tokens, Q->length(2), Q->length(3), maskStride, maxThreads);
    if (workspaceBytes > INT_MAX) {
        return false;
    }
    if (outMaskStride != nullptr) {
        *outMaskStride = maskStride;
    }
    if (outValidMask != nullptr) {
        *outValidMask = validMask;
    }
    if (outWorkspaceBytes != nullptr) {
        *outWorkspaceBytes = workspaceBytes;
    }
    return true;
}

static bool attentionOpOutputC4(const Op* op) {
    if (op != nullptr && op->main_type() == OpParameter_AttentionParam) {
        auto param = op->main_as_AttentionParam();
        if (param != nullptr) {
            return param->output_c4();
        }
    }
    return false;
}

Execution* HexagonAttention::create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                    const std::vector<Tensor*>& outputs) {
    const bool kvCache = attentionOpKvCache(op);
    const bool outputC4 = attentionOpOutputC4(op);
    const bool hasSequence = backend != nullptr && SequenceStatePolicy::fromBackend(backend) != nullptr;
    const bool streamingState = inputs.size() == 7 && outputs.size() == 3;
    if (streamingState) {
        return hasSequence ? nullptr : new HexagonAttention(backend, op);
    }
    if (isVisionAttentionShape(inputs, outputs)) {
        auto runtime = static_cast<const HexagonRuntime*>(static_cast<HexagonBackend*>(backend)->getRuntime());
        if (!validateVisionAttention(runtime, kvCache, hasSequence, inputs, outputs)) {
            return nullptr;
        }
        return new HexagonAttention(backend, op);
    }
    // Non-C4 kv-cache LLM Attention (legacy models) is not implemented on Hexagon; return nullptr so
    // StaticModule/Pipeline falls back to CPU instead of failing onForward() with NOT_SUPPORT.
    if (!outputC4 && kvCache && hasSequence) {
        return nullptr;
    }
    if (!inputs.empty()) {
        if (inputs.size() < 3 || inputs.size() > 4 || outputs.empty()) {
            return nullptr;
        }
        auto Q = inputs[0];
        auto K = inputs[1];
        auto V = inputs[2];
        if (Q == nullptr || K == nullptr || V == nullptr || outputs[0] == nullptr ||
            TensorUtils::getDescribe(Q)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
            TensorUtils::getDescribe(K)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
            TensorUtils::getDescribe(V)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
            return nullptr;
        }
    }
    return new HexagonAttention(backend, op);
}

HexagonAttention::HexagonAttention(Backend *backend, const Op *op) : HexagonExecution(backend) {
    mKvCache = attentionOpKvCache(op);
    mOutputC4 = attentionOpOutputC4(op);
}

HexagonAttention::~HexagonAttention() {
}

float HexagonAttention::attentionScale(int headDim) const {
    return 1.0f / std::sqrt(static_cast<float>(headDim));
}

bool HexagonAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    // Only C4 kv-cache LLM Attention is pre-cached in StaticModule; non-C4 / stateless Attention
    // opts out so Pipeline re-creates with real shapes and can fall back to CPU when unsupported.
    if (!mKvCache || !mOutputC4) {
        return false;
    }
    if (nullptr == dst) {
        return true;
    }
    if (!canCloneTo(bn)) {
        return false;
    }
    auto exe = new HexagonAttention(bn, op);
    *dst = exe;
    return true;
}

ErrorCode HexagonAttention::ensurePageTableCapacity(int pageCount) {
    if (pageCount <= mPageTableCapacity && mPageTable != nullptr) {
        return NO_ERROR;
    }
    int capacity = std::max(1, mPageTableCapacity);
    while (capacity < pageCount) {
        capacity *= 2;
    }
    if (capacity < 8) {
        capacity = 8;
    }
    if (mPageTable) {
        backend()->onReleaseBuffer(mPageTable.get(), Backend::STATIC);
    }
    mPageTable.reset(Tensor::createDevice<int32_t>({capacity * 4}));
    if (!backend()->onAcquireBuffer(mPageTable.get(), Backend::STATIC)) {
        mPageTable.reset();
        mPageTableCapacity = 0;
        mSyncedPageCount = 0;
        mSyncedPageGeneration = (uint64_t)-1;
        return OUT_OF_MEMORY;
    }
    ::memset(HexagonBackend::getPtr(mPageTable.get()), 0, (size_t)capacity * 4 * sizeof(int32_t));
    mPageTableCapacity = capacity;
    mSyncedPageCount = 0;
    mSyncedPageGeneration = (uint64_t)-1;
    return NO_ERROR;
}

void HexagonAttention::updatePageTable() {
    if (mPageTable == nullptr) {
        return;
    }
    auto pageTable = reinterpret_cast<int32_t*>(HexagonBackend::getPtr(mPageTable.get()));
    const int storagePages = mKVStorage->pageCount();
    MNN_ASSERT(storagePages <= mPageTableCapacity);
    const int pageCount = std::min(storagePages, mPageTableCapacity);
    const auto& keyPages = mKVStorage->keyPages();
    const auto& valuePages = mKVStorage->valuePages();
    for (int i = 0; i < pageCount; ++i) {
        auto keyDev = HexagonBackend::getDevicePtr(keyPages[i].get());
        auto valueDev = HexagonBackend::getDevicePtr(valuePages[i].get());
        pageTable[4 * i + 0] = keyDev.first;
        pageTable[4 * i + 1] = keyDev.second;
        pageTable[4 * i + 2] = valueDev.first;
        pageTable[4 * i + 3] = valueDev.second;
    }
    static_cast<HexagonBackend*>(backend())->markHostInput(mPageTable.get());
    mSyncedPageCount = pageCount;
    mSyncedPageGeneration = mKVStorage->pageGeneration();
}

ErrorCode HexagonAttention::onBuildCmd(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                       std::vector<HexagonCommand>& dst) {
    mVisionState = false;
    const bool streamingState = inputs.size() == 7 && outputs.size() == 3;
    const bool visionState = isVisionAttentionShape(inputs, outputs);
    if (visionState) {
        mVisionState = true;
        auto runtime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
        int maskStride = 0;
        Tensor* validMask = nullptr;
        size_t workspaceBytes = 0;
        if (!validateVisionAttention(runtime, mKvCache, SequenceStatePolicy::fromBackend(backend()) != nullptr, inputs, outputs,
                                     &maskStride, &validMask, &workspaceBytes)) {
            return NOT_SUPPORT;
        }
        auto Q = inputs[0];
        auto K = inputs[1];
        auto V = inputs[2];
        auto output = outputs[0];
        const int tokens = Q->length(1);
        const int headDim = Q->length(3);
        const float scale = attentionScale(headDim);
        VisionAttentionParam params = {Q->length(0), tokens, Q->length(2), headDim, scale, maskStride, (int)workspaceBytes};
        const int dspOp = DSP_OP_VISION_FLASH_ATTENTION_FP16;
        std::vector<std::pair<int, int>> inputFds = {
            HexagonBackend::getDevicePtr(Q), HexagonBackend::getDevicePtr(K), HexagonBackend::getDevicePtr(V),
            validMask != nullptr ? HexagonBackend::getDevicePtr(validMask) : std::make_pair(-1, 0)};
        mWorkspace.reset();
        std::vector<std::pair<int, int>> outputFds = {HexagonBackend::getDevicePtr(output)};
        std::vector<Tensor*> commandOutputs = {output};
        mWorkspace.reset(Tensor::createDevice<int8_t>({(int)workspaceBytes}));
        if (!backend()->onAcquireBuffer(mWorkspace.get(), Backend::DYNAMIC)) {
            mWorkspace.reset();
            return OUT_OF_MEMORY;
        }
        outputFds.emplace_back(HexagonBackend::getDevicePtr(mWorkspace.get()));
        commandOutputs.emplace_back(mWorkspace.get());
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), dspOp, &params, sizeof(params), inputFds, outputFds,
                         {Q, K, V, validMask}, commandOutputs);
        if (mWorkspace) {
            backend()->onReleaseBuffer(mWorkspace.get(), Backend::DYNAMIC);
        }
        return NO_ERROR;
    }
    if (SequenceStatePolicy::fromBackend(backend()) != nullptr && streamingState) {
        return NOT_SUPPORT;
    }
    if (streamingState) {
        auto Q = inputs[0];
        auto K = inputs[1];
        auto V = inputs[2];
        if (Q == nullptr || K == nullptr || V == nullptr ||
            inputs[4] == nullptr || inputs[5] == nullptr || inputs[6] == nullptr) {
            return INPUT_DATA_ERROR;
        }
        if (Q->dimensions() != 4 || K->dimensions() != 4 || V->dimensions() != 4) {
            return NOT_SUPPORT;
        }
        for (auto output : outputs) {
            TensorUtils::getDescribe(output)->dimensionFormat = MNN_DATA_FORMAT_NCHW;
            if (HexagonBackend::getBytes(output) != 2) {
                return NOT_SUPPORT;
            }
        }
        for (int i : {0, 1, 2, 4, 5, 6}) {
            if (HexagonBackend::getBytes(inputs[i]) != 2) {
                return NOT_SUPPORT;
            }
        }
        const int batch = Q->length(0);
        const int heads = Q->length(1);
        const int tokens = Q->length(2);
        const int headDim = Q->length(3);
        const int chunk = K->length(1);
        if (batch != K->length(0) || batch != V->length(0) ||
            heads != K->length(2) || heads != V->length(2) ||
            headDim != K->length(3) || headDim != V->length(3) ||
            chunk != V->length(1)) {
            return NOT_SUPPORT;
        }
        const float scale = attentionScale(headDim);
        FlashAttentionBlockParam params = {batch, heads, tokens, chunk, headDim, scale};

        std::vector<Tensor*> commandOutputs;
        commandOutputs.reserve(outputs.size() + 1);
        std::vector<std::pair<int, int>> outputFds;
        outputFds.reserve(outputs.size() + 1);
        for (auto output : outputs) {
            outputFds.emplace_back(HexagonBackend::getDevicePtr(output));
            commandOutputs.emplace_back(output);
        }
        const size_t workspaceBytes = flashAttentionBlockWorkspaceBytes(batch, heads, chunk, headDim);
        if (workspaceBytes > 0) {
            mWorkspace.reset(Tensor::createDevice<int8_t>({(int)workspaceBytes}));
            if (!backend()->onAcquireBuffer(mWorkspace.get(), Backend::DYNAMIC)) {
                mWorkspace.reset();
                return OUT_OF_MEMORY;
            }
            outputFds.emplace_back(HexagonBackend::getDevicePtr(mWorkspace.get()));
            commandOutputs.emplace_back(mWorkspace.get());
        }

        std::vector<std::pair<int, int>> inputFds;
        inputFds.reserve(inputs.size());
        std::vector<Tensor*> commandInputs;
        commandInputs.reserve(inputs.size());
        for (auto input : inputs) {
            inputFds.emplace_back(HexagonBackend::getDevicePtr(input));
            commandInputs.emplace_back(input);
        }
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_FLASH_ATTENTION_BLOCK,
                         &params, sizeof(params), inputFds, outputFds, commandInputs, commandOutputs);
        if (mWorkspace) {
            backend()->onReleaseBuffer(mWorkspace.get(), Backend::DYNAMIC);
        }
        return NO_ERROR;
    }
    if (inputs.size() < 3 || outputs.empty()) {
        return NOT_SUPPORT;
    }
    TensorUtils::getDescribe(outputs[0])->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
    auto Q = inputs[0];
    auto K = inputs[1];
    auto V = inputs[2];
    if (Q == nullptr || K == nullptr || V == nullptr ||
        Q->dimensions() != 4 || K->dimensions() != 4 || V->dimensions() < 2) {
        return NOT_SUPPORT;
    }
    if (TensorUtils::getDescribe(Q)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
        TensorUtils::getDescribe(K)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ||
        TensorUtils::getDescribe(V)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
        return NOT_SUPPORT;
    }
    if (HexagonBackend::getBytes(Q) != 2 || HexagonBackend::getBytes(K) != 2 ||
        HexagonBackend::getBytes(V) != 2 || HexagonBackend::getBytes(outputs[0]) != 2) {
        return NOT_SUPPORT;
    }
    if (inputs.size() > 3 && inputs[3] != nullptr && inputs[3]->dimensions() > 2 &&
        HexagonBackend::getBytes(inputs[3]) != 2) {
        return NOT_SUPPORT;
    }

    int qo_len = Q->length(1);
    int head_dim = Q->length(3);
    int kvInputLen = K->length(1);

    int M = qo_len;
    int K_dim = head_dim;

    int n_heads = Q->length(2);
    int n_kv_heads = K->length(2);
    if (V->length(0) != kvInputLen || V->length(1) != n_kv_heads * head_dim) {
        return NOT_SUPPORT;
    }

    if (!mKVStorage) {
        if (mKvCache) {
            return NOT_SUPPORT;
        }
        mKVStorage = std::make_shared<HexagonKVCache>(backend());
    }
    mKVStorage->onResize(n_kv_heads, head_dim);

    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    int page_size = mKVStorage->pageSize();
    int seq_current = 0;
    int seq_add = kvInputLen;
    if (sequence != nullptr) {
        auto kvCode = mKVStorage->peekLengths(backend()->getModuleContext().get(), seq_current, &seq_add);
        if (NO_ERROR != kvCode) {
            return kvCode;
        }
    }

    const auto* hexRuntime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
    const auto& attnConfig = hexRuntime->hint().attention;
    const bool skelSupportsKvQuant = (hexRuntime->info().capabilities & DSP_CAP_ATTN_KV_QUANT) != 0;
    const bool shapeSupportsQuant = skelSupportsKvQuant && (head_dim % 64 == 0);
    const bool isSessionStart = (sequence == nullptr || seq_current == 0);

    bool quantKey = false;
    bool quantValue = false;
    int quantStartPage = 0;
    const bool preserveLiveHistory = !isSessionStart && mKVStorage->pageCount() > 0;
    if (preserveLiveHistory) {
        // Keep the live session's active KV cache format while history is retained so
        // mid-session config/hint changes never clear or reinterpret existing pages.
        quantKey = mKVStorage->quantKey();
        quantValue = mKVStorage->quantValue();
        quantStartPage = mKVStorage->quantStartPage();
    } else if (shapeSupportsQuant) {
        if (attnConfig.keyCacheQuantMode == AttentionConfig::Quant::Int8) {
            // Explicit opt-in: attention_mode 9/1 (INT8 K) or 10/2 (INT8 K+V) from page 0.
            quantKey = true;
            quantValue = (attnConfig.valueCacheQuantMode == AttentionConfig::Quant::Int8);
            quantStartPage = 0;
        } else if (attnConfig.useFlashAttention && !attnConfig.quantizedKVCache()) {
            // Default FlashAttention (attention_mode=8): seamless adaptive hybrid INT8 K (V stays FP16).
            // - Single-turn long prompt (>1024 tokens): page 0 (256 tokens, attention sinks) stays FP16; pages 1+ INT8
            // K.
            // - Short prompt / growing chat (<=1024 tokens): pages 0..3 (1024 tokens) stay FP16; pages 4+ INT8 K.
            // Inherit the active session's start page during decode / multi-turn continuation so existing pages
            // never change format. attention_mode=0 remains forced pure FP16.
            quantKey = true;
            quantValue = false;
            quantStartPage = (seq_add > HTP_ATTN_AUTO_KV_LONG_PROMPT_TOKENS) ? HTP_ATTN_AUTO_KV_LONG_START_PAGE
                                                                             : HTP_ATTN_AUTO_KV_GROW_START_PAGE;
        }
    }
    mKVStorage->setQuantMode(quantKey, quantValue, quantStartPage);
    const int kvQuantMode = mKVStorage->packedKvQuantMode();

    int kv_len_now = seq_current + seq_add;
    int page_count = 1;
    int max_kv_len = page_size;
    if (sequence != nullptr) {
        page_count = std::max(1, (std::max(1, kv_len_now) + page_size - 1) / page_size);
        max_kv_len = std::max(mKVStorage->maxLength(), page_count * page_size);
    } else {
        // Stateless path bypasses KV updates in onExecute, so allocate here.
        auto kvCode = mKVStorage->update(nullptr, kvInputLen);
        if (NO_ERROR != kvCode) {
            return kvCode;
        }
        if (!mKVStorage->valid()) {
            return OUT_OF_MEMORY;
        }
        seq_current = static_cast<int>(mKVStorage->lastWriteOffset());
        seq_add = static_cast<int>(mKVStorage->appendLength());
        kv_len_now = static_cast<int>(mKVStorage->visibleLength());
        page_count = mKVStorage->pageCount();
        max_kv_len = mKVStorage->maxLength();
    }
    const int requiredTablePages = std::max(page_count, mKVStorage->pageCount());
    auto tableCode = ensurePageTableCapacity(requiredTablePages);
    if (tableCode != NO_ERROR) {
        return tableCode;
    }
    if (mSyncedPageGeneration != mKVStorage->pageGeneration() || mSyncedPageCount < mKVStorage->pageCount()) {
        updatePageTable();
    }

    const bool hasExplicitMask = (inputs.size() > 3 && inputs[3] != nullptr && inputs[3]->dimensions() > 2);
    int workspaceRows = M;
    if (!hasExplicitMask && M > HEXAGON_ATTN_PREFILL_SEGMENT_Q) {
        workspaceRows = HEXAGON_ATTN_PREFILL_SEGMENT_Q;
    }
    if (M <= 8 && head_dim % 64 == 0 && n_kv_heads > 0 && n_heads % n_kv_heads == 0) {
        int gqaFactor = n_heads / n_kv_heads;
        int groupedRows = gqaFactor * M;
        if (groupedRows > workspaceRows) {
            workspaceRows = groupedRows;
        }
    }
    int groupedCausalRows = groupedCausalWorkspaceRows(M, n_heads, n_kv_heads, head_dim, hasExplicitMask);
    if (groupedCausalRows > workspaceRows) {
        workspaceRows = groupedCausalRows;
    }
    const bool useFixedPageWorkspace = (page_size > 0) && (head_dim % 64 == 0);
    // The grouped path stores a full score row of N columns, so the workspace has to follow the *current*
    // KV extent up to its limit. max_kv_len is the cache capacity, which sticky pages keep at a past
    // high-water mark, so it cannot be used here. Past the limit the page-by-page path only ever touches
    // one page, hence the old fixed 2048.
    const int workspaceKvLen =
        useFixedPageWorkspace
            ? ((kv_len_now > HEXAGON_ATTN_ONLINE_WORKSPACE_KV && kv_len_now <= HEXAGON_ATTN_FIXED_WORKSPACE_KV)
                   ? kv_len_now
                   : HEXAGON_ATTN_ONLINE_WORKSPACE_KV)
            : max_kv_len;
    const int workspaceKvLenPadded = (workspaceKvLen + 31) / 32 * 32;
    const int head_dim_padded = (head_dim + 31) / 32 * 32;
    size_t total_bytes = 0;
    total_bytes += workspaceRows * workspaceKvLenPadded * sizeof(float);
    total_bytes = (total_bytes + 127) & ~127;
    total_bytes += workspaceRows * workspaceKvLenPadded * sizeof(int16_t);
    total_bytes = (total_bytes + 127) & ~127;
    total_bytes += workspaceRows * head_dim_padded * sizeof(int16_t);
    total_bytes = (total_bytes + 127) & ~127;
    if (useFixedPageWorkspace) {
        total_bytes += workspaceRows * head_dim_padded * sizeof(int16_t);
        total_bytes = (total_bytes + 127) & ~127;
        total_bytes += 3 * workspaceRows * sizeof(float);
        total_bytes = (total_bytes + 127) & ~127;
    }
    int maxThreads = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().maxThreads;
    size_t maskBytes = 0;
    if (inputs.size() > 3 && inputs[3] != nullptr && inputs[3]->dimensions() > 2) {
        int maskLen = inputs[3]->length(3);
        if (useFixedPageWorkspace && maskLen > HEXAGON_ATTN_FIXED_WORKSPACE_KV) {
            maskLen = HEXAGON_ATTN_FIXED_WORKSPACE_KV;
        }
        maskBytes = (size_t)qo_len * maskLen * sizeof(float);
        maskBytes = (maskBytes + 127) & ~((size_t)127);
    }
    mWorkspace.reset(Tensor::createDevice<int8_t>({(int)(total_bytes * maxThreads + maskBytes)}));
    bool res = backend()->onAcquireBuffer(mWorkspace.get(), Backend::DYNAMIC);
    if (!res) {
        return OUT_OF_MEMORY;
    }

    float scale = attentionScale(head_dim);

    auto kDev = HexagonBackend::getDevicePtr(K);
    auto vDev = HexagonBackend::getDevicePtr(V);
    auto qDev = HexagonBackend::getDevicePtr(Q);
    auto oDev = HexagonBackend::getDevicePtr(outputs[0]);
    auto workspaceDev = HexagonBackend::getDevicePtr(mWorkspace.get());

    Tensor* maskTensor = nullptr;
    int mask_stride = 0;
    if (inputs.size() > 3 && inputs[3] != nullptr && inputs[3]->dimensions() > 2) {
        maskTensor = inputs[3];
        mask_stride = inputs[3]->length(3);
        mUseGeneratedCausalMask = false;
    } else if (qo_len == 1) {
        mUseGeneratedCausalMask = false;
        mask_stride = 0;
    } else {
        mUseGeneratedCausalMask = true;
        maskTensor = nullptr;
        mask_stride = -1;
    }
    auto maskDev = maskTensor != nullptr ? HexagonBackend::getDevicePtr(maskTensor) : std::make_pair(-1, 0);
    int maskFd = maskDev.first;
    int maskOffset = maskDev.second;

    FlashAttnParam params = {qo_len, seq_current,          seq_add,    n_heads,    n_kv_heads, head_dim,
                             scale,  mask_stride,          max_kv_len, page_count, page_size,  mPageTableCapacity,
                             1,      workspaceKvLenPadded, kvQuantMode};

    auto pageTableDev = HexagonBackend::getDevicePtr(mPageTable.get());
    std::vector<std::pair<int, int>> attnInputFds = {qDev, kDev, vDev, {maskFd, maskOffset}, pageTableDev};
    std::vector<Tensor*> attnInputs = {Q, K, V, maskTensor, mPageTable.get()};
    std::vector<std::pair<int, int>> attnOutputFds = {oDev, workspaceDev};

    std::vector<Tensor*> attnOutputs = {outputs[0], mWorkspace.get()};

    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_FLASH_ATTN, &params, sizeof(params),
                     attnInputFds, attnOutputFds, attnInputs, attnOutputs);

    backend()->onReleaseBuffer(mWorkspace.get(), Backend::DYNAMIC);

    return NO_ERROR;
}

ErrorCode HexagonAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mValid) {
        return NOT_SUPPORT;
    }
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    if (mVisionState) {
        // Build-time gate rejects this combination; re-check because a cached command could outlive
        // a meta attachment. Silent current-only attention would violate the kv_cache contract.
        if (mKvCache && sequence != nullptr) {
            SequenceStatePolicy::Step standalone;
            const auto* history = sequence->resolveStep(standalone);
            if (!history) {
                return INPUT_DATA_ERROR;
            }
            if (!history->resetsHistory()) {
                MNN_ERROR("[Hexagon] vision attention cannot serve accumulated KV history\n");
                return NOT_SUPPORT;
            }
        }
        return HexagonExecution::onExecute(inputs, outputs);
    }
    if (sequence == nullptr) {
        return HexagonExecution::onExecute(inputs, outputs);
    }
    const int kvInputLen = inputs[1]->length(1);
    auto kvCode = mKVStorage->update(sequence, kvInputLen);
    if (NO_ERROR != kvCode) {
        return kvCode;
    }
    const int seq_current = static_cast<int>(mKVStorage->lastWriteOffset());
    const int seq_add = static_cast<int>(mKVStorage->appendLength());
    if (!mKVStorage->valid()) {
        return OUT_OF_MEMORY;
    }
    const int oldPageTableCapacity = mPageTableCapacity;
    auto tableCode = ensurePageTableCapacity(mKVStorage->pageCount());
    if (tableCode != NO_ERROR) {
        return tableCode;
    }
    if (mPageTableCapacity != oldPageTableCapacity) {
        for (auto& cmd : mCmd) {
            cmd.setInputTensor(mPageTable.get(), kFlashAttnPageTableInputIndex);
        }
    }
    if (mSyncedPageGeneration != mKVStorage->pageGeneration() || mSyncedPageCount < mKVStorage->pageCount()) {
        updatePageTable();
    }
    for (auto& cmd : mCmd) {
        auto params = static_cast<FlashAttnParam*>(cmd.getParam());
        if (params == nullptr) {
            return OUT_OF_MEMORY;
        }
        params->seq_current = seq_current;
        params->seq_add = seq_add;
        if (mUseGeneratedCausalMask) {
            params->mask_stride = -1;
        }
        params->max_kv_len = mKVStorage->maxLength();
        params->page_count = mKVStorage->pageCount();
        params->page_size = mKVStorage->pageSize();
        params->page_table_capacity = mPageTableCapacity;
        params->kv_quant_mode = mKVStorage->packedKvQuantMode();
        cmd.markDirty();
        if (cmd.execute(false) != 0) {
            return OUT_OF_MEMORY;
        }
    }
    return NO_ERROR;
}
} // namespace MNN
#endif // MNN_SUPPORT_TRANSFORMER_FUSE
