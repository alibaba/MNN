// Copyright © 2026, Alibaba Group Holding Limited

#include "MNNTorqTileOps.hpp"
#include "src/dwconv/dwconv_f32_f32/dwconvcl_1xnbias_clamp_f32_f32_f32t/tqt_dwconvcl_1xnbias_clamp_f32_f32_f32t_1x1vl_rvv.h"

#include "src/elementwise/add_f32_f32/addvv_f32_f32_f32/tqt_addvv_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/mul_f32_f32/mulvs_f32_f32_f32/tqt_mulvs_f32_f32_f32_8vl_rvv.h"

#include "src/reduction/mean_f32_f32/meancol_f32_f32/tqt_meancol_f32_f32_2x8vl_rvv.h"
#include "src/reduction/sum_f32_f32/sumcol_f32_f32/tqt_sumcol_f32_f32_2x8vl_rvv.h"

#include <algorithm>
#include <cstring>
#include <limits>

void MNNConvRunForLineDepthwise_RVV(float* dst, const float* src, const float* weight, size_t width, size_t srcWStep,
                                    size_t fw, size_t fh, size_t dxStep, size_t dyStep, size_t height, size_t srcHStep,
                                    size_t dstHStep, const float* bias, const float* parameters);

namespace MNN {

void MNNTorqTileInitializeFunctions(CoreFunctions* core) {
    core->MNNPackForMatMul_B = MNNTorqTilePackForMatMulB;
    core->MNNSelectBinaryFunctionForFloat = MNNTorqTileSelectBinaryFunctionForFloat;
    core->MNNConvRunForLineDepthwise = MNNTorqTileDepthwise;
    core->MNNReduceColumns = MNNTorqTileReduceColumns;
}

void MNNTorqTileDepthwise(float* dst, const float* src, const float* weight, size_t width, size_t srcWStep, size_t fw,
                          size_t fh, size_t dxStep, size_t dyStep, size_t height, size_t srcHStep, size_t dstHStep,
                          const float* bias, const float* parameters) {
    if (width == 0 || height == 0) {
        return;
    }
    const size_t inputWidth = dyStep / 4;
    const size_t stride = srcWStep / 4;
    const size_t dilation = dxStep / 4;
    const float inf = std::numeric_limits<float>::infinity();
    // A single MNN C4 plane is NHWC with four channels. The row ABI below uses
    // the Y dilation step as its row pitch, so even strided output rows need no copy.
    if (fw == 0 || fh == 0 || dyStep % 4 || srcWStep % 4 || dxStep % 4 || !inputWidth || !stride || !dilation ||
        width - 1 > (inputWidth - 1) / stride || fw - 1 > (inputWidth - 1 - (width - 1) * stride) / dilation ||
        (parameters[0] == -inf && parameters[1] == inf)) {
        // TORQ skips clamping for [-Inf, +Inf], changing the RVV result for NaNs.
        MNNConvRunForLineDepthwise_RVV(dst, src, weight, width, srcWStep, fw, fh, dxStep, dyStep, height, srcHStep,
                                       dstHStep, bias, parameters);
        return;
    }
    const tqt_conv_params p = {
        {1, fh, inputWidth}, {1, 1, width}, {1, fh, fw}, {1, 1, stride}, {1, 1, dilation}, {0, 0, 0}, 4, 4, 4};
    for (size_t y = 0; y < height; ++y) {
        tqt_run_dwconv_dwconvcl_1xnbias_clamp_f32_f32_f32t_1x1vl_rvv(
            src + y * srcHStep, weight, bias, dst + y * dstHStep, &p, parameters[0], parameters[1]);
    }
}

void MNNTorqTileReduceColumns(const float* src, float* dst, size_t inside, size_t axis, bool mean) {
    // The standalone TORQ column reducers reassociate alternating rows. Accumulate
    // rows in the original MNN order, keeping a small block of outputs in cache.
    const bool copyFirst = mean && inside % 4 == 0;
    if (axis == 2 && !copyFirst) {
        // The two-row reduction has the same addition order. Limit AVL to one
        // register group so hardware may not shorten a two-group tail.
        const size_t group = tqt_get_n_step_sumcol_f32_f32_2x8vl_rvv() / 2;
        auto reduce = mean ? tqt_run_meancol_f32_f32_2x8vl_rvv : tqt_run_sumcol_f32_f32_2x8vl_rvv;
        for (size_t i = 0; i < inside;) {
            const size_t count = std::min(inside - i, group);
            reduce(2, count, src + i, inside, dst + i, nullptr);
            i += count;
        }
        return;
    }
    for (size_t i = 0; i < inside;) {
        const size_t count = std::min<size_t>(inside - i, 256);
        float* block = dst + i;
        if (copyFirst) {
            std::memcpy(block, src + i, count * sizeof(float));
        } else {
            std::fill_n(block, count, 0.0f);
        }
        for (size_t a = copyFirst ? 1 : 0; a < axis; ++a) {
            tqt_run_addvv_f32_f32_f32_8vl_rvv(count, block, src + a * inside + i, block);
        }
        if (mean) {
            if (copyFirst) {
                tqt_run_mulvs_f32_f32_f32_8vl_rvv(count, block, 1.0f / static_cast<float>(axis), block);
            } else {
                // TORQ divvs multiplies by the reciprocal. Keep MNN's division rounding.
                for (size_t j = 0; j < count; ++j) {
                    block[j] /= static_cast<float>(axis);
                }
            }
        }
        i += count;
    }
}

} // namespace MNN
