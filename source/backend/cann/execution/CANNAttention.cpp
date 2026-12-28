#include "CANNAttention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "MNN_generated.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#include "core/AttentionCommon.hpp"
#include "core/StatePolicies.hpp"
#endif

namespace MNN {
namespace CANN {

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

void CANNAttention::KvCacheState::releaseIonSlices() {
    if (runtime) {
        runtime->freeKv(kSlice);
        runtime->freeKv(vSlice);
    }
    nKV = 0;
    headDim = 0;
    maxSeq = 0;
    logicalAllocated = false;
}

ErrorCode CANNAttention::KvCacheState::ensureIonSlices(int reqNKV, int reqHeadDim) {
    if (!runtime || reqNKV <= 0 || reqHeadDim <= 0) {
        return COMPUTE_SIZE_ERROR;
    }
    const int reqMaxSeq = runtime->maxKvSeqLen();
    if (kSlice.valid() && vSlice.valid()) {
        if (nKV == reqNKV && headDim == reqHeadDim && maxSeq == reqMaxSeq) {
            return NO_ERROR;
        }
        releaseIonSlices();
    }
    const size_t bytesPerCache = static_cast<size_t>(reqNKV) * static_cast<size_t>(reqMaxSeq) *
                                 static_cast<size_t>(reqHeadDim) * sizeof(uint16_t);
    kSlice = runtime->allocKv(bytesPerCache);
    vSlice = runtime->allocKv(bytesPerCache);
    if (!kSlice.valid() || !vSlice.valid()) {
        runtime->freeKv(kSlice);
        runtime->freeKv(vSlice);
        return OUT_OF_MEMORY;
    }
    nKV = reqNKV;
    headDim = reqHeadDim;
    maxSeq = reqMaxSeq;
    return NO_ERROR;
}

KVBackendTraits CANNAttention::KvCacheState::traits() const {
    KVBackendTraits t;
    const size_t cap = static_cast<size_t>(std::max(1, maxSeq > 0 ? maxSeq : (runtime ? runtime->maxKvSeqLen() : 1)));
    t.growthPolicy = KVGrowthPolicy::Paged;
    t.align = cap;
    t.expandChunk = cap;
    t.supportsCompaction = true;
    return t;
}

bool CANNAttention::KvCacheState::isAllocated() const {
    return logicalAllocated && kSlice.valid() && vSlice.valid() && maxSeq > 0;
}

size_t CANNAttention::KvCacheState::physicalCapacity() const {
    return isAllocated() ? static_cast<size_t>(maxSeq) : 0ULL;
}

void CANNAttention::KvCacheState::clear(void* ctx) {
    (void)ctx;
    // Keep physical ION KV slices sticky across session resets so turn resets / bench reps avoid
    // freeing and reallocating ION regions; invalidate any host paged-decode KV mirror.
    logicalAllocated = false;
    if (runtime) {
        if (kSlice.valid()) {
            runtime->invalidateCpuKvMirror(kSlice.bankId, kSlice.offset);
        }
        if (vSlice.valid()) {
            runtime->invalidateCpuKvMirror(vSlice.bankId, vSlice.offset);
        }
    }
}

ErrorCode CANNAttention::KvCacheState::allocate(size_t targetCapacity, void* ctx) {
    (void)ctx;
    if (!kSlice.valid() || !vSlice.valid()) {
        if (nKV <= 0 || headDim <= 0) {
            return COMPUTE_SIZE_ERROR;
        }
        ErrorCode rc = ensureIonSlices(nKV, headDim);
        if (rc != NO_ERROR) {
            return rc;
        }
    }
    if (targetCapacity > static_cast<size_t>(maxSeq)) {
        MNN_ERROR("[MNN_CANN_VM] Attention KV overflow: required=%zu > maxSeq=%d\n", targetCapacity, maxSeq);
        return OUT_OF_MEMORY;
    }
    logicalAllocated = true;
    return NO_ERROR;
}

ErrorCode CANNAttention::KvCacheState::growAndCompact(size_t targetCapacity, size_t unchangedPrefixLen,
                                                      const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)unchangedPrefixLen;
    (void)spans;
    (void)ctx;
    MNN_ERROR("[MNN_CANN_VM] Attention KV overflow: grow target=%zu > maxSeq=%d\n", targetCapacity, maxSeq);
    return OUT_OF_MEMORY;
}

ErrorCode CANNAttention::KvCacheState::compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    if (!runtime || !kSlice.valid() || !vSlice.valid() || !kSlice.hostPtr || !vSlice.hostPtr) {
        return COMPUTE_SIZE_ERROR;
    }
    ErrorCode frc = runtime->flush();
    if (frc != NO_ERROR) {
        return frc;
    }
    auto* kBasePtr = reinterpret_cast<uint16_t*>(kSlice.hostPtr);
    auto* vBasePtr = reinterpret_cast<uint16_t*>(vSlice.hostPtr);
    const size_t D = static_cast<size_t>(headDim);
    const size_t headStride = static_cast<size_t>(maxSeq) * D;
    for (int h = 0; h < nKV; ++h) {
        uint16_t* kHead = kBasePtr + static_cast<size_t>(h) * headStride;
        uint16_t* vHead = vBasePtr + static_cast<size_t>(h) * headStride;
        for (const auto& span : spans) {
            if (span.length > 0 && span.srcBegin != span.dstBegin) {
                const size_t moveBytes = span.length * D * sizeof(uint16_t);
                std::memmove(kHead + span.dstBegin * D, kHead + span.srcBegin * D, moveBytes);
                std::memmove(vHead + span.dstBegin * D, vHead + span.srcBegin * D, moveBytes);
            }
        }
    }
    runtime->invalidateCpuKvMirror(kSlice.bankId, kSlice.offset);
    runtime->invalidateCpuKvMirror(vSlice.bankId, vSlice.offset);
    return NO_ERROR;
}

ErrorCode CANNAttention::KvCacheState::compactOutOfPlace(size_t unchangedPrefixLen,
                                                         const std::vector<ReserveSpan>& spans, void* ctx) {
    (void)unchangedPrefixLen;
    (void)ctx;
    if (spans.empty()) {
        return NO_ERROR;
    }
    if (!runtime || !kSlice.valid() || !vSlice.valid() || !kSlice.hostPtr || !vSlice.hostPtr) {
        return COMPUTE_SIZE_ERROR;
    }
    ErrorCode frc = runtime->flush();
    if (frc != NO_ERROR) {
        return frc;
    }
    size_t totalSpanRows = 0;
    for (const auto& span : spans) {
        totalSpanRows += span.length;
    }
    const size_t D = static_cast<size_t>(headDim);
    const size_t headStride = static_cast<size_t>(maxSeq) * D;
    std::vector<uint16_t> tmpK(totalSpanRows * D);
    std::vector<uint16_t> tmpV(totalSpanRows * D);
    auto* kBasePtr = reinterpret_cast<uint16_t*>(kSlice.hostPtr);
    auto* vBasePtr = reinterpret_cast<uint16_t*>(vSlice.hostPtr);
    for (int h = 0; h < nKV; ++h) {
        uint16_t* kHead = kBasePtr + static_cast<size_t>(h) * headStride;
        uint16_t* vHead = vBasePtr + static_cast<size_t>(h) * headStride;
        size_t staged = 0;
        for (const auto& span : spans) {
            if (span.length > 0) {
                const size_t bytes = span.length * D * sizeof(uint16_t);
                std::memcpy(tmpK.data() + staged * D, kHead + span.srcBegin * D, bytes);
                std::memcpy(tmpV.data() + staged * D, vHead + span.srcBegin * D, bytes);
                staged += span.length;
            }
        }
        staged = 0;
        for (const auto& span : spans) {
            if (span.length > 0) {
                const size_t bytes = span.length * D * sizeof(uint16_t);
                std::memcpy(kHead + span.dstBegin * D, tmpK.data() + staged * D, bytes);
                std::memcpy(vHead + span.dstBegin * D, tmpV.data() + staged * D, bytes);
                staged += span.length;
            }
        }
    }
    runtime->invalidateCpuKvMirror(kSlice.bankId, kSlice.offset);
    runtime->invalidateCpuKvMirror(vSlice.bankId, vSlice.offset);
    return NO_ERROR;
}

static bool isCausalMaskSupported(const std::vector<Tensor*>& inputs, bool kvCache) {
    const Tensor* mask = (inputs.size() > 3) ? inputs[3] : nullptr;
    const bool hasMask = (mask != nullptr);
    return IsAttentionMaskCausal(hasMask, hasMask ? mask->dimensions() : 0, kvCache);
}

static bool isSupportedMaskTensor(const std::vector<Tensor*>& inputs) {
    if (inputs.size() <= 3 || inputs[3] == nullptr) {
        return true;
    }
    const auto type = inputs[3]->getType();
    if (type.code == halide_type_float) {
        return type.bytes() == 2 || type.bytes() == 4;
    }
    if (type.code == halide_type_int) {
        const int b = type.bytes();
        return b == 1 || b == 2 || b == 4 || b == 8;
    }
    return false;
}

static ErrorCode executeAttentionOnHost(CANNExecutionBackend* bn, CANNAttention::KvCacheState* kvState, const Tensor* Q,
                                        const Tensor* K, const Tensor* V, const Tensor* mask, Tensor* O, int S,
                                        int validS, int pastLen, int nQ, int nKV, int D, float scale, bool isKvShared,
                                        bool applyImplicitCausal) {
    ErrorCode frc = bn->cannRuntime()->flush();
    if (frc != NO_ERROR) {
        return frc;
    }
    const auto* q16 = reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(Q));
    const auto* k16 = isKvShared ? nullptr : reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(K));
    const auto* v16 = isKvShared ? nullptr : reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(V));
    auto* o16 = reinterpret_cast<uint16_t*>(CANNExecutionBackend::getHostPtr(O));
    auto* kCacheBase = reinterpret_cast<uint16_t*>(kvState->kSlice.hostPtr);
    auto* vCacheBase = reinterpret_cast<uint16_t*>(kvState->vSlice.hostPtr);
    if (!q16 || !o16 || !kCacheBase || !vCacheBase || (!isKvShared && (!k16 || !v16))) {
        return COMPUTE_SIZE_ERROR;
    }

    const int kvSeqLen = pastLen + validS;
    const bool hasMask = (mask != nullptr);
    const int maskDims = hasMask ? mask->dimensions() : 0;
    const int maskElems = hasMask ? mask->elementSize() : 0;
    const bool isBidirectional = IsAttentionMaskBidirectionalSentinel(hasMask, maskDims, maskElems);
    int maskCols = 0;
    int gapLen = 0;
    const uint16_t* mask16 = nullptr;
    const float* maskF32 = nullptr;
    const uint8_t* maskIntRaw = nullptr;
    int maskIntBytes = 0;
    if (hasMask && !isBidirectional && !applyImplicitCausal) {
        if (maskDims < 2 || TensorUtils::getDescribe(mask)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
            return INPUT_DATA_ERROR;
        }
        for (int axis = 0; axis < maskDims - 2; ++axis) {
            if (mask->length(axis) != 1) {
                return INPUT_DATA_ERROR;
            }
        }
        const int maskRows = mask->length(maskDims - 2);
        const int actualCols = mask->length(maskDims - 1);
        if (maskRows <= 0 || actualCols <= 0) {
            return INPUT_DATA_ERROR;
        }
        // Accept only self-consistent physical ([S, pastLen + S] / [S, S]) or valid-token
        // ([validS, kvSeqLen] / [validS, validS]) mask layouts; reject hybrid [S, kvSeqLen]
        // when validS < S so [S, S] never collides with a full-width mask when pastLen == S - validS.
        if (maskRows == S) {
            if (actualCols == pastLen + S) {
                maskCols = pastLen + S;
                gapLen = 0;
            } else if (actualCols == S) {
                maskCols = S;
                gapLen = pastLen;
            } else {
                return INPUT_DATA_ERROR;
            }
        } else if (validS < S && maskRows == validS) {
            if (actualCols == kvSeqLen) {
                maskCols = kvSeqLen;
                gapLen = 0;
            } else if (actualCols == validS) {
                maskCols = validS;
                gapLen = pastLen;
            } else {
                return INPUT_DATA_ERROR;
            }
        } else {
            return INPUT_DATA_ERROR;
        }
        auto* maskBn = TensorUtils::getDescribeOrigin(mask)->getBackend();
        const bool maskOnCann = (maskBn != nullptr && maskBn->type() == MNN_FORWARD_CANN);
        if (mask->getType().code == halide_type_float) {
            int cpuBytes = mask->getType().bytes();
            int cpuPack = 4;
            if (!maskOnCann) {
                CANNExecutionBackend::getCpuTensorBytesAndPack(mask, maskBn, cpuBytes, cpuPack);
            }
            if (maskOnCann || cpuBytes == 2) {
                mask16 = maskOnCann ? reinterpret_cast<const uint16_t*>(CANNExecutionBackend::getHostPtr(mask))
                                    : mask->host<uint16_t>();
            } else {
                maskF32 = mask->host<float>();
            }
            if (!mask16 && !maskF32) {
                return COMPUTE_SIZE_ERROR;
            }
        } else if (mask->getType().code == halide_type_int) {
            maskIntBytes = mask->getType().bytes();
            maskIntRaw = maskOnCann ? CANNExecutionBackend::getHostPtr(mask) : mask->host<uint8_t>();
            if (!maskIntRaw || (maskIntBytes != 1 && maskIntBytes != 2 && maskIntBytes != 4 && maskIntBytes != 8)) {
                return COMPUTE_SIZE_ERROR;
            }
        } else {
            return NOT_SUPPORT;
        }
    }

    const size_t headStride = static_cast<size_t>(kvState->maxSeq) * static_cast<size_t>(D);
    if (!isKvShared) {
        for (int s = 0; s < validS; ++s) {
            for (int h = 0; h < nKV; ++h) {
                const uint16_t* kSrc = k16 + static_cast<size_t>(s * nKV + h) * static_cast<size_t>(D);
                const uint16_t* vSrc = v16 + static_cast<size_t>(s * nKV + h) * static_cast<size_t>(D);
                uint16_t* kDst =
                    kCacheBase + static_cast<size_t>(h) * headStride + static_cast<size_t>(pastLen + s) * D;
                uint16_t* vDst =
                    vCacheBase + static_cast<size_t>(h) * headStride + static_cast<size_t>(pastLen + s) * D;
                std::memcpy(kDst, kSrc, static_cast<size_t>(D) * sizeof(uint16_t));
                std::memcpy(vDst, vSrc, static_cast<size_t>(D) * sizeof(uint16_t));
            }
        }
        bn->cannRuntime()->invalidateCpuKvMirror(kvState->kSlice.bankId, kvState->kSlice.offset);
        bn->cannRuntime()->invalidateCpuKvMirror(kvState->vSlice.bankId, kvState->vSlice.offset);
    }

    const int group = nQ / nKV;
    std::vector<float> qRow(static_cast<size_t>(D));
    std::vector<float> acc(static_cast<size_t>(D));
    for (int r = 0; r < validS; ++r) {
        for (int qh = 0; qh < nQ; ++qh) {
            const int kvh = qh / group;
            const uint16_t* qPtr = q16 + static_cast<size_t>(r * nQ + qh) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                qRow[static_cast<size_t>(d)] = CANNExecutionBackend::halfToFloatScalar(qPtr[d]) * scale;
                acc[static_cast<size_t>(d)] = 0.0f;
            }
            const uint16_t* kHead = kCacheBase + static_cast<size_t>(kvh) * headStride;
            const uint16_t* vHead = vCacheBase + static_cast<size_t>(kvh) * headStride;

            float mCur = -std::numeric_limits<float>::infinity();
            float lCur = 0.0f;
            const int colEnd = applyImplicitCausal ? std::min(kvSeqLen, pastLen + r + 1) : kvSeqLen;
            for (int c = 0; c < colEnd; ++c) {
                float maskBias = 0.0f;
                if (!applyImplicitCausal && hasMask && !isBidirectional && c >= gapLen && (c - gapLen) < maskCols) {
                    const size_t mIdx = static_cast<size_t>(r) * static_cast<size_t>(maskCols) + (c - gapLen);
                    if (mask16) {
                        maskBias = CANNExecutionBackend::halfToFloatScalar(mask16[mIdx]);
                    } else if (maskF32) {
                        maskBias = maskF32[mIdx];
                    } else if (maskIntRaw) {
                        int64_t mv = 1;
                        if (maskIntBytes == 1) {
                            mv = reinterpret_cast<const int8_t*>(maskIntRaw)[mIdx];
                        } else if (maskIntBytes == 2) {
                            int16_t v16 = 0;
                            std::memcpy(&v16, maskIntRaw + mIdx * 2, sizeof(v16));
                            mv = v16;
                        } else if (maskIntBytes == 4) {
                            int32_t v32 = 0;
                            std::memcpy(&v32, maskIntRaw + mIdx * 4, sizeof(v32));
                            mv = v32;
                        } else {
                            std::memcpy(&mv, maskIntRaw + mIdx * 8, sizeof(mv));
                        }
                        if (mv == 0) {
                            maskBias = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                if (maskBias == -std::numeric_limits<float>::infinity()) {
                    continue;
                }
                const uint16_t* kCol = kHead + static_cast<size_t>(c) * static_cast<size_t>(D);
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += qRow[static_cast<size_t>(d)] * CANNExecutionBackend::halfToFloatScalar(kCol[d]);
                }
                const float logit = dot + maskBias;
                const float mNew = std::max(mCur, logit);
                const float alpha = std::isinf(mCur) ? 0.0f : std::exp(mCur - mNew);
                const float beta = std::exp(logit - mNew);
                lCur = lCur * alpha + beta;
                const uint16_t* vCol = vHead + static_cast<size_t>(c) * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) {
                    acc[static_cast<size_t>(d)] =
                        acc[static_cast<size_t>(d)] * alpha + beta * CANNExecutionBackend::halfToFloatScalar(vCol[d]);
                }
                mCur = mNew;
            }
            uint16_t* oPtr = o16 + static_cast<size_t>(r * nQ + qh) * static_cast<size_t>(D);
            const float invL = (lCur > 0.0f) ? (1.0f / lCur) : 0.0f;
            for (int d = 0; d < D; ++d) {
                oPtr[d] = CANNExecutionBackend::floatToHalfScalar(acc[static_cast<size_t>(d)] * invL);
            }
        }
    }
    if (validS < S) {
        std::memset(o16 + static_cast<size_t>(validS * nQ) * static_cast<size_t>(D), 0,
                    static_cast<size_t>(S - validS) * static_cast<size_t>(nQ * D) * sizeof(uint16_t));
    }
    bn->cannRuntime()->invalidateCpuDecodeCache();
    return NO_ERROR;
}

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

CANNAttention* CANNAttention::create(CANNExecutionBackend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                     const std::vector<Tensor*>& outputs) {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (!backend || !op) {
        return nullptr;
    }
    bool kvCache = true;
    bool isKvShared = false;
    float attnScale = 0.0f;
    if (const auto* param = op->main_as_AttentionParam()) {
        if (param->has_token_indices() || param->kv_shared_layer() != nullptr ||
            (param->mhq_quant() && param->mhq_quant()->size() > 0)) {
            return nullptr;
        }
        kvCache = param->kv_cache();
        if (param->kv_shared_layer_index() >= 0) {
            isKvShared = true;
        }
    }
    if (!kvCache) {
        return nullptr;
    }
    if (isKvShared && SequenceStatePolicy::fromBackend(backend) == nullptr) {
        return nullptr;
    }
    if (!inputs.empty()) {
        if (inputs.size() < 3 || inputs.size() > 4 || outputs.empty()) {
            return nullptr;
        }
        for (int i = 0; i < 3; ++i) {
            if (!inputs[i] || inputs[i]->getType().code != halide_type_float) {
                return nullptr;
            }
        }
        if (!isSupportedMaskTensor(inputs)) {
            return nullptr;
        }
    }
    return new CANNAttention(backend, attnScale, kvCache, isKvShared);
#else
    (void)backend;
    (void)op;
    (void)inputs;
    (void)outputs;
    return nullptr;
#endif
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

CANNAttention::CANNAttention(CANNExecutionBackend* backend, float attnScale, bool kvCache, bool isKvShared)
    : Execution(backend), mAttnScale(attnScale), mKvCache(kvCache), mIsKvShared(isKvShared) {}

bool CANNAttention::onBindState(StateEntry& entry) {
    if (!mKvCache) {
        return false;
    }
    static const AttentionStateOps ops(nullptr);
    auto createFn = +[](Backend* bn) -> std::shared_ptr<KvCacheState> {
        auto st = std::make_shared<KvCacheState>();
        st->runtime = static_cast<CANNExecutionBackend*>(bn)->cannRuntime();
        return st;
    };
    return entry.acquireStorage(mKvState, createFn, &ops);
}

bool CANNAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!dst) {
        return true;
    }
    auto* cannBn = static_cast<CANNExecutionBackend*>(bn);
    bool isKvShared = mIsKvShared;
    if (op && op->main_as_AttentionParam()) {
        isKvShared = (op->main_as_AttentionParam()->kv_shared_layer_index() >= 0);
    }
    auto* sequence = SequenceStatePolicy::fromBackend(backend());
    if (isKvShared && (sequence == nullptr || SequenceStatePolicy::fromBackend(bn) != sequence)) {
        return false;
    }
    *dst = new CANNAttention(cannBn, mAttnScale, mKvCache, isKvShared);
    return true;
}

ErrorCode CANNAttention::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    (void)outputs;
    if (!mKvState) {
        return NOT_SUPPORT;
    }
    if (inputs.size() < 3 || inputs.size() > 4 || !isSupportedMaskTensor(inputs)) {
        return NOT_SUPPORT;
    }
    auto* Q = inputs[0];
    auto* K = inputs[1];
    auto* V = inputs[2];
    if (!Q || !K || !V || Q->dimensions() != 4 || Q->length(0) != 1) {
        MNN_ERROR("[MNN_CANN_VM] Attention invalid Q dims/batch: Q=%d\n", Q ? Q->dimensions() : -1);
        return NOT_SUPPORT;
    }
    const int nQ = Q->length(2);
    const int headDim = Q->length(3);
    if (headDim <= 0) {
        return NOT_SUPPORT;
    }
    if (mIsKvShared) {
        return (nQ > 0) ? NO_ERROR : NOT_SUPPORT;
    }
    // Note: in c4fuse models V comes directly from 1x1 v_proj as NC4HW4 [S, nKV * headDim, 1, 1]
    // (contiguous [S, nKV * headDim] on CANN), while Q/K come from RoPE as [1, S, nHead, headDim].
    if (K->dimensions() != 4 || K->length(0) != 1 || K->length(1) != Q->length(1) || K->length(3) != headDim ||
        V->elementSize() != K->elementSize()) {
        MNN_ERROR("[MNN_CANN_VM] Attention invalid K/V shape: Kdims=%d Velems=%d Kelems=%d\n", K->dimensions(),
                  V->elementSize(), K->elementSize());
        return NOT_SUPPORT;
    }
    const int nKV = K->length(2);
    if (nKV <= 0 || nQ <= 0 || (nQ % nKV) != 0) {
        MNN_ERROR("[MNN_CANN_VM] Attention unsupported heads: nQ=%d nKV=%d D=%d\n", nQ, nKV, headDim);
        return NOT_SUPPORT;
    }
    return mKvState->ensureIonSlices(nKV, headDim);
}

ErrorCode CANNAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    if (!mKvState || inputs.size() < 3 || inputs.size() > 4 || outputs.empty() || !isSupportedMaskTensor(inputs)) {
        return NOT_SUPPORT;
    }
    auto* Q = inputs[0];
    auto* K = inputs[1];
    auto* V = inputs[2];
    auto* O = outputs[0];
    if (!Q || !K || !V || !O) {
        return COMPUTE_SIZE_ERROR;
    }

    const int S = Q->length(1);
    const int nQ = Q->length(2);
    const int D = Q->length(3);
    const int nKV = mIsKvShared ? mKvState->nKV : K->length(2);
    if (S <= 0 || nKV <= 0 || nQ <= 0 || D <= 0 || (nQ % nKV) != 0) {
        return COMPUTE_SIZE_ERROR;
    }
    if (!mIsKvShared && (K->dimensions() != 4 || K->length(0) != 1 || K->length(1) != S || K->length(3) != D ||
                         V->elementSize() != K->elementSize())) {
        return COMPUTE_SIZE_ERROR;
    }

    auto* sequence = SequenceStatePolicy::fromBackend(bn);
    if (sequence != nullptr && sequence->prefixAction != SequenceStatePolicy::PrefixAction::None) {
        return NOT_SUPPORT;
    }

    int pastLen = 0;
    int validS = S;
    if (mIsKvShared) {
        if (sequence == nullptr) {
            return NOT_SUPPORT;
        }
        if (!mKvState->kSlice.valid() || !mKvState->vSlice.valid() || !mKvState->isAllocated()) {
            MNN_ERROR("[MNN_CANN_VM] Shared KV consumer executed before owning layer allocated KV cache\n");
            return INPUT_DATA_ERROR;
        }
        if (mKvState->nKV != nKV || mKvState->headDim != D) {
            return COMPUTE_SIZE_ERROR;
        }
        const size_t appLen = mKvState->appendLength();
        if (appLen > static_cast<size_t>(S)) {
            return INPUT_DATA_ERROR;
        }
        validS = static_cast<int>(appLen);
        pastLen = static_cast<int>(mKvState->lastWriteOffset());
        if (pastLen < 0 || pastLen + validS > mKvState->maxSeq) {
            return OUT_OF_MEMORY;
        }
    } else {
        ErrorCode sliceRc = mKvState->ensureIonSlices(nKV, D);
        if (sliceRc != NO_ERROR) {
            return sliceRc;
        }
        if (sequence == nullptr) {
            mKvState->resetCache(bn);
        }
        ErrorCode prepRc = mKvState->prepare(KVStepRequest(bn, sequence, static_cast<size_t>(S), 0, bn));
        if (prepRc != NO_ERROR) {
            return prepRc;
        }
        const size_t appLen = mKvState->appendLength();
        if (appLen > static_cast<size_t>(S)) {
            mKvState->abortPending();
            return INPUT_DATA_ERROR;
        }
        validS = static_cast<int>(appLen);
        pastLen = static_cast<int>(mKvState->lastWriteOffset());
        if (pastLen < 0 || pastLen + validS > mKvState->maxSeq) {
            mKvState->abortPending();
            return OUT_OF_MEMORY;
        }
    }

    if (validS == 0) {
        ErrorCode frc = bn->cannRuntime()->flush();
        if (frc != NO_ERROR) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return frc;
        }
        auto* o16 = reinterpret_cast<uint16_t*>(CANNExecutionBackend::getHostPtr(O));
        if (!o16) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return COMPUTE_SIZE_ERROR;
        }
        std::memset(o16, 0, static_cast<size_t>(S) * static_cast<size_t>(nQ * D) * sizeof(uint16_t));
        bn->cannRuntime()->invalidateCpuDecodeCache();
        return mIsKvShared ? NO_ERROR : mKvState->commit();
    }

    const int maxSeq = mKvState->maxSeq;
    const float scale = (mAttnScale != 0.0f) ? mAttnScale : (1.0f / std::sqrt(static_cast<float>(D)));
    const bool isCausal = isCausalMaskSupported(inputs, mKvCache);
    const bool npuHeadDimSupported = (D == 64 || D == 128 || D == 256);

    if (!isCausal || !npuHeadDimSupported) {
        const Tensor* mask = (inputs.size() > 3) ? inputs[3] : nullptr;
        ErrorCode mrc = executeAttentionOnHost(bn, mKvState.get(), Q, K, V, mask, O, S, validS, pastLen, nQ, nKV, D,
                                               scale, mIsKvShared, isCausal);
        if (mrc != NO_ERROR) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return mrc;
        }
        return mIsKvShared ? NO_ERROR : mKvState->commit();
    }

    // Emit ONE GqaFlashAttn command for up to 512 valid tokens so the VM loads K/V into L1 ONCE per KV head
    // and reuses them across all GQA Q-heads and all internal Q-chunks (64 for D<=128, 32 for D=256).
    const int maxChunk = 512;

    const uint32_t qBaseOff = CANNExecutionBackend::getOffset(Q);
    const uint32_t kBaseOff = CANNExecutionBackend::getOffset(K);
    const uint32_t vBaseOff = CANNExecutionBackend::getOffset(V);
    const uint32_t oBaseOff = CANNExecutionBackend::getOffset(O);
    const int banks[6] = {
        CANNExecutionBackend::getBankId(Q),
        CANNExecutionBackend::getBankId(K),
        CANNExecutionBackend::getBankId(V),
        CANNExecutionBackend::getBankId(O),
        mKvState->kSlice.bankId,
        mKvState->vSlice.bankId,
    };

    for (int pos = 0; pos < validS; pos += maxChunk) {
        const int curS = std::min(maxChunk, validS - pos);
        const int curPast = pastLen + pos;

        const uint32_t qOff = qBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(nQ * D) * 2U;
        const uint32_t kOff = kBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(nKV * D) * 2U;
        const uint32_t vOff = vBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(nKV * D) * 2U;
        const uint32_t oOff = oBaseOff + static_cast<uint32_t>(pos) * static_cast<uint32_t>(nQ * D) * 2U;

        int32_t cmd[16] = {};
        cmd[0] = static_cast<int32_t>(kVmOpGqaFlashAttn);
        cmd[1] = curS;
        cmd[2] = curPast;
        cmd[3] = maxSeq;
        cmd[4] = nQ;
        cmd[5] = nKV;
        cmd[6] = D;
        cmd[7] = static_cast<int32_t>(qOff);
        cmd[8] = static_cast<int32_t>(kOff);
        cmd[9] = static_cast<int32_t>(vOff);
        cmd[10] = static_cast<int32_t>(mKvState->kSlice.offset);
        cmd[11] = static_cast<int32_t>(mKvState->vSlice.offset);
        cmd[12] = static_cast<int32_t>(oOff);
        cmd[13] = CANNExecutionBackend::floatToBits(scale);
        cmd[14] = mIsKvShared ? 1 : 0;

        const uint32_t vmKind =
            (D > 128) ? static_cast<uint32_t>(CANNVmKind::CoreLlm) : static_cast<uint32_t>(CANNVmKind::Default);
        ErrorCode rc = bn->pushCmd(inputs, outputs, banks, 6, cmd, vmKind);
        if (rc != NO_ERROR) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return rc;
        }
    }

    if (validS < S) {
        ErrorCode frc = bn->cannRuntime()->flush();
        if (frc != NO_ERROR) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return frc;
        }
        auto* o16 = reinterpret_cast<uint16_t*>(CANNExecutionBackend::getHostPtr(O));
        if (!o16) {
            if (!mIsKvShared) {
                mKvState->abortPending();
            }
            return COMPUTE_SIZE_ERROR;
        }
        std::memset(o16 + static_cast<size_t>(validS * nQ) * static_cast<size_t>(D), 0,
                    static_cast<size_t>(S - validS) * static_cast<size_t>(nQ * D) * sizeof(uint16_t));
        bn->cannRuntime()->invalidateCpuDecodeCache();
    }

    return mIsKvShared ? NO_ERROR : mKvState->commit();
}

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace CANN
} // namespace MNN
