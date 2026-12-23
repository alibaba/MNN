//
// V14MultiBatch.cuh
// MNN
//
// Small-batch INT4 GEMV using original FP16 quantization metadata.
// The arithmetic order matches the cached-FP32 V14_MB implementation.
//
#ifndef MNN_CUDA_V14_MULTI_BATCH_CUH
#define MNN_CUDA_V14_MULTI_BATCH_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace MNN {
namespace CUDA {
namespace {

template<typename T, int OC_PER_BLK, int MAX_BATCH>
__global__ void __launch_bounds__(128, 8) int4GemvHalfMultiBatch(
    const T* __restrict__ input,
    const uint8_t* __restrict__ kernel,
    const half* __restrict__ scales,
    const half* __restrict__ offsets,
    const T* __restrict__ bias,
    T* __restrict__ output,
    const float maxV, const float minV,
    const int batch, const int ic, const int ic_p,
    const int oc, const int oc_p, const int num_qg
) {
    const int oc_base = blockIdx.x * OC_PER_BLK;
    if (oc_base >= oc) return;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int nwarps = blockDim.x / 32;

    const int ic_per_group = ic / num_qg;
    const int row_bytes = ic_p / 2;

    float accs[MAX_BATCH * OC_PER_BLK];
    #pragma unroll
    for (int i = 0; i < MAX_BATCH * OC_PER_BLK; i++)
        accs[i] = 0.0f;

    const int stride = blockDim.x * 8;
    for (int k = tid * 8; k < ic; k += stride) {
        const int gidx = k / ic_per_group;

        // Load weights ONCE for all batch elements
        uint32_t w_data[OC_PER_BLK];
        float s_data[OC_PER_BLK], adj_data[OC_PER_BLK];
        #pragma unroll
        for (int oi = 0; oi < OC_PER_BLK; oi++) {
            const int oc_idx = oc_base + oi;
            if (oc_idx < oc) {
                w_data[oi] = __ldg(reinterpret_cast<const uint32_t*>(
                    kernel + oc_idx * row_bytes + k / 2));
                const int paramIndex = oc_idx * num_qg + gidx;
                const float s = __half2float(__ldg(scales + paramIndex));
                const float o = __half2float(__ldg(offsets + paramIndex));
                const float2 p = make_float2(s, o - 8.0f * s);
                s_data[oi] = p.x;
                adj_data[oi] = p.y;
            }
        }

        // Process each batch element with the cached weights
        #pragma unroll
        for (int b = 0; b < MAX_BATCH; b++) {
            if (b >= batch) break;
            const T* in_ptr = input + b * ic_p;
            float in_vals[8];
            #pragma unroll
            for (int j = 0; j < 8; j++)
                in_vals[j] = (float)in_ptr[k + j];

            float input_sum = in_vals[0] + in_vals[1] + in_vals[2] + in_vals[3]
                            + in_vals[4] + in_vals[5] + in_vals[6] + in_vals[7];

            #pragma unroll
            for (int oi = 0; oi < OC_PER_BLK; oi++) {
                if (oc_base + oi >= oc) break;
                float raw_dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t packed = (w_data[oi] >> (j * 8)) & 0xFF;
                    raw_dot += in_vals[j * 2] * (float)(packed >> 4);
                    raw_dot += in_vals[j * 2 + 1] * (float)(packed & 0x0F);
                }
                accs[b * OC_PER_BLK + oi] = fmaf(adj_data[oi], input_sum, fmaf(s_data[oi], raw_dot, accs[b * OC_PER_BLK + oi]));
            }
        }
    }

    // Warp-level reduction for all accumulators
    #pragma unroll
    for (int i = 0; i < MAX_BATCH * OC_PER_BLK; i++) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            accs[i] += __shfl_xor_sync(0xffffffff, accs[i], off);
    }

    // Cross-warp reduction using shared memory
    __shared__ float smem[MAX_BATCH * OC_PER_BLK][4]; // [batch*oc][warp_id], nwarps<=4

    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < MAX_BATCH * OC_PER_BLK; i++)
            smem[i][warp_id] = accs[i];
    }
    __syncthreads();

    // First batch*OC_PER_BLK threads each reduce one accumulator
    const int reduce_count = batch * OC_PER_BLK;
    if (tid < reduce_count) {
        const int b = tid / OC_PER_BLK;
        const int oi = tid % OC_PER_BLK;
        if (oc_base + oi < oc) {
            float result = 0.0f;
            for (int w = 0; w < nwarps; w++) result += smem[tid][w];
            result += (float)__ldg(&bias[oc_base + oi]);
            result = fmaxf(result, minV);
            result = fminf(result, maxV);
            output[b * oc_p + oc_base + oi] = (T)result;
        }
    }
}

inline bool int4GemvHalfMultiBatchSupported(int batch, int ic, int icp, int oc, int ocp, int groups) {
    return batch >= 2 && batch <= 4 && ic > 0 && ic % 8 == 0 && icp >= ic && icp % 8 == 0 &&
           oc > 0 && ocp >= oc && ocp % 8 == 0 && groups > 0 && ic % groups == 0 && (ic / groups) % 8 == 0;
}

inline cudaError_t launchInt4GemvHalfMultiBatch(
    const half* input, const uint8_t* weights, const half* scales, const half* offsets,
    const half* bias, half* output, float maxValue, float minValue,
    int batch, int ic, int icp, int oc, int ocp, int groups, cudaStream_t stream = nullptr) {
    if (!input || !weights || !scales || !offsets || !bias || !output ||
        !int4GemvHalfMultiBatchSupported(batch, ic, icp, oc, ocp, groups)) {
        return cudaErrorInvalidValue;
    }
    int4GemvHalfMultiBatch<half, 4, 4><<<(oc + 3) / 4, 128, 0, stream>>>(
        input, weights, scales, offsets, bias, output, maxValue, minValue,
        batch, ic, icp, oc, ocp, groups);
    return cudaPeekAtLastError();
}

} // namespace
} // namespace CUDA
} // namespace MNN

#endif // MNN_CUDA_V14_MULTI_BATCH_CUH
