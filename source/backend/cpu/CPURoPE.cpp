//
//  CPURoPE.cpp
//  MNN
//
//  Created by MNN on 2018/08/07.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "CPURoPE.hpp"
#include "CPUBackend.hpp"
#include "MNN_generated.h"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "core/Concurrency.h"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include <algorithm>
#include <cstring>

namespace MNN {
static std::shared_ptr<CPULayerNorm::Resource> makeRopeNormResource(const LayerNorm* layerNorm, Backend* backend) {
    if (nullptr == layerNorm) {
        return nullptr;
    }
    int gammaSize = (nullptr == layerNorm->gamma()) ? 0 : layerNorm->gamma()->size();
    auto res = std::make_shared<CPULayerNorm::Resource>();
    res->mGroup = layerNorm->group();
    res->mEpsilon = layerNorm->epsilon();
    res->mRMSNorm = layerNorm->useRMSNorm();
    res->mAxis = layerNorm->axis() == nullptr ? 1 : layerNorm->axis()->size();
    res->mIniGammaBeta = gammaSize > 0;
    if (gammaSize <= 0) {
        return res;
    }
    res->mGamma.reset(Tensor::createDevice<uint8_t>({gammaSize * (int)sizeof(float)}));
    res->mBeta.reset(Tensor::createDevice<uint8_t>({gammaSize * (int)sizeof(float)}));
    auto status = backend->onAcquireBuffer(res->mGamma.get(), Backend::STATIC) &&
                  backend->onAcquireBuffer(res->mBeta.get(), Backend::STATIC);
    if (!status) {
        MNN_ERROR("CPURoPE: alloc q/k norm gamma buffer error.\n");
        return nullptr;
    }
    ::memcpy(res->mGamma->host<float>(), layerNorm->gamma()->data(), gammaSize * sizeof(float));
    if (layerNorm->beta() != nullptr && layerNorm->beta()->size() == gammaSize) {
        ::memcpy(res->mBeta->host<float>(), layerNorm->beta()->data(), gammaSize * sizeof(float));
    } else {
        ::memset(res->mBeta->host<float>(), 0, gammaSize * sizeof(float));
    }
    return res;
}

static void unpackC4Token(const uint8_t* src, uint8_t* dst, int token, int seqLen, int channel, int bytes, int pack,
                          int channelOffset = 0) {
    if (channelOffset % pack == 0) {
        int channelBlock = UP_DIV(channel, pack);
        int channelBlockOffset = channelOffset / pack;
        for (int c = 0; c < channelBlock; ++c) {
            int count = ALIMIN(pack, channel - c * pack);
            auto srcOffset = ((channelBlockOffset + c) * seqLen + token) * pack * bytes;
            ::memcpy(dst + c * pack * bytes, src + srcOffset, count * bytes);
        }
        return;
    }
    for (int c = 0; c < channel; ++c) {
        int srcChannel = channelOffset + c;
        int c4 = srcChannel / pack;
        int ci = srcChannel % pack;
        ::memcpy(dst + c * bytes, src + (c4 * seqLen * pack + token * pack + ci) * bytes, bytes);
    }
}

// Transpose a [channel/4][seqLen][4] float plane into [seqLen][channel] rows.
// Iterating channel blocks outermost keeps the source reads unit-stride, and the partial
// cache lines written for consecutive channel blocks coalesce in L1/L2.
static void transposeC4ToRows(float* dst, const float* src, int seqLen, int channel, int t0, int t1) {
    constexpr int kGroup = 16; // 16 C4 blocks = 256 bytes per token row
    const int blocks = channel / 4;
    for (int cb = 0; cb < blocks; cb += kGroup) {
        const int cbEnd = std::min(blocks, cb + kGroup);
        const int width = cbEnd - cb;
        for (int t = t0; t < t1; ++t) {
            const float* s = src + (size_t) cb * (size_t) seqLen * 4 + (size_t) t * 4;
            float* o = dst + (size_t) t * channel + (size_t) cb * 4;
            for (int k = 0; k < width; ++k) {
                ::memcpy(o + k * 4, s + (size_t) k * seqLen * 4, 4 * sizeof(float));
            }
        }
    }
}

static void applyRopeNorm(uint8_t* dst, const uint8_t* src, int heads, int headDim,
                          const std::shared_ptr<CPULayerNorm::Resource>& res, const CoreFunctions* core,
                          uint8_t* scratchBase, int scratchOffset) {
    const float* gamma = res->mIniGammaBeta ? res->mGamma->host<float>() : nullptr;
    const float* beta = res->mIniGammaBeta ? res->mBeta->host<float>() : nullptr;
    if (core->bytes == 4) {
        for (int h = 0; h < heads; ++h) {
            MNNNorm(reinterpret_cast<float*>(dst) + h * headDim, reinterpret_cast<const float*>(src) + h * headDim,
                    gamma, beta, res->mEpsilon, headDim, res->mRMSNorm);
        }
    } else {
        int totalSize = heads * headDim;
        auto tmp = reinterpret_cast<float*>(scratchBase + scratchOffset);
        core->MNNLowpToFp32(reinterpret_cast<const int16_t*>(src), tmp, totalSize);
        for (int h = 0; h < heads; ++h) {
            MNNNorm(tmp + h * headDim, tmp + h * headDim, gamma, beta, res->mEpsilon, headDim, res->mRMSNorm);
        }
        core->MNNFp32ToLowp(tmp, reinterpret_cast<int16_t*>(dst), totalSize);
    }
}

static bool validRopeC4Input(const Tensor* q, const Tensor* k, int numHead, int kvNumHead, int headDim) {
    if (q == nullptr || k == nullptr || numHead <= 0 || kvNumHead <= 0 || headDim <= 0) {
        return false;
    }
    if (TensorUtils::getDescribe(q)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
        TensorUtils::getDescribe(k)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
        return false;
    }
    if (q->dimensions() != 4 || k->dimensions() != 4 || q->length(0) != k->length(0) || q->length(2) != 1 ||
        q->length(3) != 1 || k->length(2) != 1 || k->length(3) != 1) {
        return false;
    }
    return q->length(1) == numHead * headDim && k->length(1) == kvNumHead * headDim;
}

CPURoPE::CPURoPE(const Op* op, Backend* bn) : MNN::Execution(bn) {
    auto param = op == nullptr ? nullptr : op->main_as_RoPEParam();
    if (param != nullptr) {
        mRopeCutHeadDim = param->rope_cut_head_dim();
        mNumHead = param->num_head();
        mKvNumHead = param->kv_num_head();
        mHeadDim = param->head_dim();
        mInterleaved = param->interleaved();
        mQNorm = makeRopeNormResource(param->q_norm(), bn);
        mKNorm = makeRopeNormResource(param->k_norm(), bn);
        mNormAfter = param->norm_after();
    }
}

CPURoPE::~CPURoPE() {
    // Do nothing.
}

CPURoPE::CPURoPE(Backend* bn) : Execution(bn) {
    // Do nothing.
}

ErrorCode CPURoPE::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto Q = inputs[0];
    auto K = inputs[1];
    if (!validRopeC4Input(Q, K, mNumHead, mKvNumHead, mHeadDim)) {
        MNN_ERROR("CPURoPE: invalid C4 head config, numHead=%d, kvNumHead=%d, headDim=%d.\n", mNumHead, mKvNumHead,
                  mHeadDim);
        return NOT_SUPPORT;
    }
    auto bn = static_cast<CPUBackend*>(backend());
    auto threadNumber = bn->threadNumber();
    auto buf = bn->getBufferAllocator();
    auto bytes = bn->functions()->bytes;
    mTmpQC4 = buf->alloc(threadNumber * mNumHead * mHeadDim * bytes);
    mTmpKC4 = buf->alloc(threadNumber * mKvNumHead * mHeadDim * bytes);
    if (bytes != 4) {
        if (mQNorm) {
            mTmpQFloat = buf->alloc(threadNumber * mNumHead * mHeadDim * sizeof(float));
        }
        if (mKNorm) {
            mTmpKFloat = buf->alloc(threadNumber * mKvNumHead * mHeadDim * sizeof(float));
        }
    }
    bool valid = !mTmpQC4.invalid() && !mTmpKC4.invalid();
    if (bytes != 4) {
        valid = valid && (!mQNorm || !mTmpQFloat.invalid()) && (!mKNorm || !mTmpKFloat.invalid());
    }
    buf->free(mTmpQC4);
    buf->free(mTmpKC4);
    if (bytes != 4) {
        if (mQNorm) {
            buf->free(mTmpQFloat);
        }
        if (mKNorm) {
            buf->free(mTmpKFloat);
        }
    }
    if (!valid) {
        return OUT_OF_MEMORY;
    }
    return NO_ERROR;
}

// The fp16 (arm82) core table never registers MNNRoPECompute, so a CPURoPE
// bound to that backend would null-deref inside onExecute. Creation must fail
// (and cloning be refused) on such backends: only then do the callers fall
// back to a backend with the kernel or to geometry decomposition. Without the
// clone-side check, split-LoRA base-execution cloning silently binds CPURoPE
// to the fp16 backend and crashes at run time.
static bool backendHasRopeKernel(Backend* bn) {
    if (bn == nullptr) {
        return true;
    }
    return static_cast<CPUBackend*>(bn)->functions()->MNNRoPECompute != nullptr;
}

bool CPURoPE::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
    if (!mInterleaved && !backendHasRopeKernel(bn)) {
        return false;
    }
    auto rope = new CPURoPE(bn);
    rope->mRopeCutHeadDim = mRopeCutHeadDim;
    rope->mNumHead = mNumHead;
    rope->mKvNumHead = mKvNumHead;
    rope->mHeadDim = mHeadDim;
    rope->mInterleaved = mInterleaved;
    rope->mQNorm = mQNorm;
    rope->mKNorm = mKNorm;
    rope->mNormAfter = mNormAfter;
    *dst = rope;
    return true;
}

ErrorCode CPURoPE::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto Q = inputs[0];
    auto K = inputs[1];
    if (!validRopeC4Input(Q, K, mNumHead, mKvNumHead, mHeadDim)) {
        MNN_ERROR("CPURoPE: invalid C4 input, numHead=%d, kvNumHead=%d, headDim=%d.\n", mNumHead, mKvNumHead, mHeadDim);
        return NOT_SUPPORT;
    }
    auto cos = inputs[2];
    auto sin = inputs[3];

    auto QOutput = outputs[0];
    auto KOutput = outputs[1];
    int batch = 1;
    int seqLen = Q->length(0);
    int numHead = mNumHead;
    int headDim = mHeadDim;
    int kvnumHead = mKvNumHead;
    int ropeDim = mRopeCutHeadDim;
    if (ropeDim <= 0 || ropeDim > headDim) {
        ropeDim = headDim;
    }
    ropeDim = (ropeDim / 2) * 2;
    int ropeHalfDim = ropeDim / 2;
    int totalWork = batch * seqLen;
    int threadNum = std::min(static_cast<CPUBackend*>(backend())->computeThreadNumber(totalWork), totalWork);
    auto core = static_cast<CPUBackend*>(backend())->functions();
    MNN_ASSERT(mInterleaved || core->MNNRoPECompute != nullptr);

    // fp32 C4 input: transpose each worker's token range once, straight into the output rows,
    // instead of gathering one token's channel blocks with 4*seqLen float strides per token.
    const bool fastTranspose = core->bytes == 4 && core->pack == 4 && (numHead * headDim) % 4 == 0 &&
                              (kvnumHead * headDim) % 4 == 0;
    MNN_CONCURRENCY_BEGIN(tId, threadNum) {
        int start = tId * totalWork / threadNum;
        int end = (tId + 1) * totalWork / threadNum;
        if (fastTranspose && end > start) {
            transposeC4ToRows(reinterpret_cast<float*>(QOutput->host<void>()),
                              reinterpret_cast<const float*>(Q->host<void>()), seqLen, numHead * headDim, start, end);
            transposeC4ToRows(reinterpret_cast<float*>(KOutput->host<void>()),
                              reinterpret_cast<const float*>(K->host<void>()), seqLen, kvnumHead * headDim, start, end);
        }
        for (int i = start; i < end; ++i) {
            auto cosPtr = static_cast<const uint8_t*>(cos->host<void>()) + i * ropeDim * core->bytes;
            auto sinPtr = static_cast<const uint8_t*>(sin->host<void>()) + i * ropeDim * core->bytes;
            auto cosEvenPtr = cosPtr;
            auto cosOddPtr = cosPtr + ropeHalfDim * core->bytes;
            auto sinEvenPtr = sinPtr;
            auto sinOddPtr = sinPtr + ropeHalfDim * core->bytes;

            auto applyOne = [&](const uint8_t* inPtr, uint8_t* outPtr, int heads,
                                const std::shared_ptr<CPULayerNorm::Resource>& norm, uint8_t* tmpC4,
                                uint8_t* floatScratchBase) {
                auto* floatScratch = floatScratchBase
                    ? floatScratchBase + static_cast<size_t>(tId) * heads * headDim * sizeof(float)
                    : nullptr;
                const uint8_t* srcPtr = outPtr;
                if (!fastTranspose) {
                    unpackC4Token(inPtr, tmpC4, i, seqLen, heads * headDim, core->bytes, core->pack);
                    srcPtr = tmpC4;
                }
                if (norm && !mNormAfter) {
                    applyRopeNorm(outPtr, srcPtr, heads, headDim, norm, core, floatScratch, 0);
                    srcPtr = outPtr;
                }
                if (mInterleaved) {
                    core->MNNRoPEInterleavedCompute(outPtr, srcPtr, cosPtr, sinPtr, heads, headDim, mRopeCutHeadDim);
                } else {
                    core->MNNRoPECompute(outPtr, srcPtr, cosEvenPtr, cosOddPtr, sinEvenPtr, sinOddPtr, heads, headDim,
                                         mRopeCutHeadDim);
                }
                if (norm && mNormAfter) {
                    applyRopeNorm(outPtr, outPtr, heads, headDim, norm, core, floatScratch, 0);
                }
            };

            applyOne(static_cast<const uint8_t*>(Q->host<void>()),
                     static_cast<uint8_t*>(QOutput->host<void>()) + i * numHead * headDim * core->bytes, numHead,
                     mQNorm, static_cast<uint8_t*>(mTmpQC4.ptr()) + tId * numHead * headDim * core->bytes,
                     static_cast<uint8_t*>(mTmpQFloat.ptr()));
            applyOne(static_cast<const uint8_t*>(K->host<void>()),
                     static_cast<uint8_t*>(KOutput->host<void>()) + i * kvnumHead * headDim * core->bytes, kvnumHead,
                     mKNorm, static_cast<uint8_t*>(mTmpKC4.ptr()) + tId * kvnumHead * headDim * core->bytes,
                     static_cast<uint8_t*>(mTmpKFloat.ptr()));
        }
    }
    MNN_CONCURRENCY_END();
    return NO_ERROR;
}

class CPURoPECreator : public CPUBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto param = op->main_as_RoPEParam();
        bool needCoreKernel = param == nullptr || !param->interleaved();
        if (needCoreKernel && !backendHasRopeKernel(backend)) {
            return nullptr;
        }
        return new CPURoPE(op, backend);
    }
};

REGISTER_CPU_OP_CREATOR(CPURoPECreator, OpType_RoPE);
} // namespace MNN
