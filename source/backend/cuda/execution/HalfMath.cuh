#ifndef MNN_CUDA_HALF_MATH_CUH
#define MNN_CUDA_HALF_MATH_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace MNN {
namespace CUDA {

// Match the materialized half result of g / (1. + exp(-g)). The legacy
// expression uses FP32 exp, but promotes the denominator and division to FP64.
// FP32 arithmetic suffices away from a half rounding midpoint. Retain the
// original division for ambiguous rounding, half subnormals and nonfinite data.
__device__ __forceinline__ half halfSiluRounded(half input) {
    const float g = __half2float(input);
    if (g > 87.0f) return input;
    if (g < -87.0f) return __float2half_rn(0.0f);
    const float exponential = expf(-g);
    const float value = g / (1.0f + exponential);
    const unsigned int bits = __float_as_uint(value) & 0x7fffffffu;
    const unsigned int tail = bits & 0x1fffu;
    if (bits < 0x38800000u || bits >= 0x7f800000u || tail - 0x0ff8u <= 16u) {
        return half(double(g) / (1.0 + double(exponential)));
    }
    return __float2half_rn(value);
}

} // namespace CUDA
} // namespace MNN
#endif
