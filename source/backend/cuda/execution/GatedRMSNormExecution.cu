//
//  GatedRMSNormExecution.cu
//  MNN
//
//  Fused out = (RMSNorm(x) * gamma + beta) * silu(z). Without this the geometry
//  computer splits the op into LayerNorm + Raster + SiLU + Mul, which costs four
//  launches per head group and dominates decode dispatch on small models.
//

#include "GatedRMSNormExecution.hpp"
#include "HalfMath.cuh"
#include "MNNCUDADefine.hpp"
#include "MNNCUDAFunction.cuh"
#include "core/OpCommonUtils.hpp"
#include "core/TensorUtils.hpp"
#include <cuda_runtime.h>

namespace MNN {
namespace CUDA {

__device__ __forceinline__ half gatedSilu(half g) {
    return halfSiluRounded(g);
}
__device__ __forceinline__ float gatedSilu(float g) {
    if (g > 87.0f) return g;
    if (g < -87.0f) return 0.0f;
    return float(double(g) / (1.0 + double(expf(-g))));
}

// x is [outside, inside] with the head folded into the row axis; z/out are
// [batch, heads*inside]. Both are channel-only NC4HW4, so a row is contiguous
// once inside is a multiple of the pack width.
template <typename T, bool HasGamma>
__global__ void gatedRMSNormC8(const T* __restrict__ x, const T* __restrict__ z, T* __restrict__ out,
                               const float* __restrict__ gamma, const float* __restrict__ beta,
                               int inside, int heads, float epsilon, int rowStride, int zStride) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const T* xr = x + row * rowStride;

    float sq = 0.0f;
    for (int c = tid; c < inside; c += blockDim.x) {
        const float v = (float)xr[c];
        sq += v * v;
    }
    __shared__ float sScale;
    const float squareSum = blockReduceSum<float>(sq);
    if (tid == 0) {
        sScale = rsqrtf(squareSum / inside + epsilon);
    }
    __syncthreads();

    const int b = row / heads;
    const int head = row - b * heads;
    const int base = b * zStride + head * inside;
    const T* zr = z + base;
    T* orow = out + base;
    const float scale = sScale;
    for (int c = tid; c < inside; c += blockDim.x) {
        float v = (float)xr[c] * scale;
        if (HasGamma) {
            v = v * __ldg(gamma + c) + __ldg(beta + c);
        }
        // Keep the two materializations the decomposed graph had, so the fused
        // result rounds identically instead of silently gaining precision.
        const T normalized = (T)v;
        const T gated = gatedSilu(zr[c]);
        orow[c] = (T)((float)normalized * (float)gated);
    }
    const int padding = zStride - heads * inside;
    if (tid < padding && head == heads - 1) {
        orow[inside + tid] = (T)0.0f;
    }
}

GatedRMSNormExecution::GatedRMSNormExecution(const LayerNorm* param, Backend* backend, int outside, int inside, int heads)
    : Execution(backend), mOutside(outside), mInside(inside), mHeads(heads) {
    mRuntime = static_cast<CUDABackend*>(backend)->getCUDARuntime();
    mGammaSize = param->gamma() ? param->gamma()->size() : 0;
    mEps = param->epsilon();
    mHasGamma = (param->gamma() != nullptr && param->beta() != nullptr);
    if (!mHasGamma) {
        return;
    }
    const int size = param->gamma()->size();
    mGammaTensor.reset(Tensor::createDevice<int32_t>({size}));
    mBetaTensor.reset(Tensor::createDevice<int32_t>({size}));
    if (!backend->onAcquireBuffer(mGammaTensor.get(), Backend::STATIC) ||
        !backend->onAcquireBuffer(mBetaTensor.get(), Backend::STATIC)) {
        MNN_ERROR("GatedRMSNorm: out of memory for gamma/beta.\n");
        return;
    }
    cudaMemcpy((void*)mGammaTensor->buffer().device, param->gamma()->data(), size * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMemcpy((void*)mBetaTensor->buffer().device, param->beta()->data(), size * sizeof(float),
               cudaMemcpyHostToDevice);
}

GatedRMSNormExecution::~GatedRMSNormExecution() {
    if (mGammaTensor.get() != nullptr) {
        backend()->onReleaseBuffer(mGammaTensor.get(), Backend::STATIC);
    }
    if (mBetaTensor.get() != nullptr) {
        backend()->onReleaseBuffer(mBetaTensor.get(), Backend::STATIC);
    }
}

ErrorCode GatedRMSNormExecution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.size() != 2 || outputs.size() != 1) {
        return NOT_SUPPORT;
    }
    if (mHasGamma && (mGammaTensor.get() == nullptr || mBetaTensor.get() == nullptr)) {
        return OUT_OF_MEMORY;
    }
    // The same execution is resized between prefill and decode, so the row count
    // must be re-read here; a stale grid would write past the decode tensors.
    auto x = inputs[0];
    auto z = inputs[1];
    auto out = outputs[0];
    if (x->dimensions() < 2 || z->dimensions() < 2 || out->dimensions() < 2) {
        return NOT_SUPPORT;
    }
    const int inside = x->length(1);
    const int outside = x->length(0);
    const int batch = z->length(0);
    if (inside <= 0 || outside <= 0 || batch <= 0 || (outside % batch) != 0) {
        return NOT_SUPPORT;
    }
    const int heads = outside / batch;
    if (heads <= 0 || z->length(1) != heads * inside || out->length(0) != batch ||
        out->length(1) != z->length(1)) {
        return NOT_SUPPORT;
    }
    for (auto t : {x, z, out}) {
        if (TensorUtils::getDescribe(t)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
            return NOT_SUPPORT;
        }
        for (int i = 2; i < t->dimensions(); ++i) {
            if (t->length(i) != 1) {
                return NOT_SUPPORT;
            }
        }
    }
    if (mHasGamma && inside != mGammaSize) {
        return NOT_SUPPORT;
    }
    mOutside = outside;
    mInside = inside;
    mHeads = heads;
    return NO_ERROR;
}

ErrorCode GatedRMSNormExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    const int rowStride = UP_DIV(mInside, PACK_NUMBER) * PACK_NUMBER;
    const int zStride = UP_DIV(mHeads * mInside, PACK_NUMBER) * PACK_NUMBER;
    // Match the C4 LayerNorm reduction tree before materializing the normalized value.
    const int threads = mInside > 4096 ? 1024 : (mInside > 2048 ? 512 : 256);
    const float* gamma = mHasGamma ? reinterpret_cast<const float*>(mGammaTensor->buffer().device) : nullptr;
    const float* beta = mHasGamma ? reinterpret_cast<const float*>(mBetaTensor->buffer().device) : nullptr;
    const cudaStream_t stream = 0;
    if (static_cast<CUDABackend*>(backend())->useFp16()) {
        auto x = reinterpret_cast<const half*>(inputs[0]->deviceId());
        auto z = reinterpret_cast<const half*>(inputs[1]->deviceId());
        auto o = reinterpret_cast<half*>(outputs[0]->deviceId());
        if (mHasGamma) {
            gatedRMSNormC8<half, true><<<mOutside, threads, 0, stream>>>(x, z, o, gamma, beta, mInside, mHeads, mEps,
                                                                          rowStride, zStride);
        } else {
            gatedRMSNormC8<half, false><<<mOutside, threads, 0, stream>>>(x, z, o, nullptr, nullptr, mInside, mHeads,
                                                                           mEps, rowStride, zStride);
        }
    } else {
        auto x = reinterpret_cast<const float*>(inputs[0]->deviceId());
        auto z = reinterpret_cast<const float*>(inputs[1]->deviceId());
        auto o = reinterpret_cast<float*>(outputs[0]->deviceId());
        if (mHasGamma) {
            gatedRMSNormC8<float, true><<<mOutside, threads, 0, stream>>>(x, z, o, gamma, beta, mInside, mHeads, mEps,
                                                                           rowStride, zStride);
        } else {
            gatedRMSNormC8<float, false><<<mOutside, threads, 0, stream>>>(x, z, o, nullptr, nullptr, mInside, mHeads,
                                                                            mEps, rowStride, zStride);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess ? NO_ERROR : INVALID_VALUE;
}

#ifdef MNN_GATED_RMS_NORM
class GatedRMSNormCreator : public CUDABackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        int outside = 0, inside = 0, heads = 0;
        if (!OpCommonUtils::gatedRMSNormOpenCLOk(op, inputs, outputs, &outside, &inside, &heads, true)) {
            return nullptr;
        }
        for (auto t : inputs) {
            TensorUtils::getDescribe(t)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        }
        for (auto t : outputs) {
            TensorUtils::getDescribe(t)->dimensionFormat = MNN_DATA_FORMAT_NC4HW4;
        }
        // Geometry runs before the loader inlines external gamma/beta; by creator
        // time they are inline, and a missing pair means this op must decompose.
        auto pm = op->main_as_LayerNorm();
        if (nullptr == pm->gamma() || nullptr == pm->beta()) {
            return nullptr;
        }
        return new GatedRMSNormExecution(pm, backend, outside, inside, heads);
    }
};
static CUDACreatorRegister<GatedRMSNormCreator> __init(OpType_GatedRMSNorm);
#endif

} // namespace CUDA
} // namespace MNN
