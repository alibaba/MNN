// Copyright © 2026, Alibaba Group Holding Limited

#include "MNNTorqTileOps.hpp"

#include "src/gemm/gemm_f32_f32/gemm_1xnbias_clamp_f32_f32_f32p/tqt_gemm_1xnbias_clamp_f32_f32_f32p_8x3vl_rvv.h"

void MNNPackForMatMul_B_RVV(float* dst, const float* src, size_t h, size_t kernelsize, size_t ic, bool transpose);

namespace MNN {

void MNNTorqTilePackForMatMulB(float* dst, const float* src, size_t h, size_t kernelsize, size_t ic, bool transpose) {
    const size_t k = kernelsize * ic;
    if (h == 0 || k == 0) {
        return;
    }
    if (h % 4 != 0) {
        MNNPackForMatMul_B_RVV(dst, src, h, kernelsize, ic, transpose);
        return;
    }
    // Pack one C4 group at a time: TORQ normally sizes its groups by VLEN
    // while MNN's FP32 matmul always reads four output channels per K.
    for (size_t channel = 0; channel < h; channel += 4) {
        if (transpose) {
            tqt_run_bt_pack_gemm_1xnbias_clamp_f32_f32_f32p_8x3vl_rvv(4, k, k, k, 0, src + channel * k,
                                                                      dst + channel * k);
        } else {
            tqt_run_b_pack_gemm_1xnbias_clamp_f32_f32_f32p_8x3vl_rvv(4, k, h, k, 0, src + channel, dst + channel * k);
        }
    }
}

} // namespace MNN
