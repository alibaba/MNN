// Copyright © 2026, Alibaba Group Holding Limited

#include <cstdint>
#include <cstring>
#include "MNNTorqTileOps.hpp"
#include "backend/cpu/CPUBinary.hpp"
#include "src/elementwise/add_f32_f32/addvs_f32_f32_f32/tqt_addvs_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/add_f32_f32/addvv_f32_f32_f32/tqt_addvv_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/div_f32_f32/divvs_f32_f32_f32/tqt_divvs_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/div_f32_f32/divvv_f32_f32_f32/tqt_divvv_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/mul_f32_f32/mulvs_f32_f32_f32/tqt_mulvs_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/mul_f32_f32/mulvv_f32_f32_f32/tqt_mulvv_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/sub_f32_f32/subvs_f32_f32_f32/tqt_subvs_f32_f32_f32_8vl_rvv.h"
#include "src/elementwise/sub_f32_f32/subvv_f32_f32_f32/tqt_subvv_f32_f32_f32_8vl_rvv.h"

namespace MNN {

namespace {

using VectorKernel = void (*)(size_t, const void*, const void*, void*);
using ScalarKernel = void (*)(size_t, const void*, float, void*);

bool canDivideByScalar(float divisor) {
    // TORQ divides subnormals directly but otherwise multiplies by the rounded reciprocal.
    // Only a normal power of two has an exact reciprocal for every numerator.
    uint32_t bits;
    std::memcpy(&bits, &divisor, sizeof(bits));
    const uint32_t magnitude = bits & 0x7fffffffU;
    return magnitude != 0 && (magnitude < 0x00800000U || ((magnitude & 0x007fffffU) == 0 && magnitude < 0x7f800000U));
}

template <int Op, VectorKernel VV, ScalarKernel VS>
void binaryFloat(void* output, const void* input0, const void* input1, int size, int broadcastIndex) {
    if (size <= 0) {
        return;
    }
    if (broadcastIndex == -1) {
        VV(size, input0, input1, output);
        return;
    }
    if (broadcastIndex == 1) {
        const float scalar = *static_cast<const float*>(input1);
        if (Op != BinaryOpOperation_REALDIV || canDivideByScalar(scalar)) {
            VS(size, input0, scalar, output);
            return;
        }
    } else if (broadcastIndex == 0 && (Op == BinaryOpOperation_ADD || Op == BinaryOpOperation_MUL)) {
        VS(size, input1, *static_cast<const float*>(input0), output);
        return;
    }
    CPUBinary::selectForFloat(Op)(output, input0, input1, size, broadcastIndex);
}

} // namespace

MNNBinaryExecute MNNTorqTileSelectBinaryFunctionForFloat(int opType) {
    switch (opType) {
        case BinaryOpOperation_ADD:
            return binaryFloat<BinaryOpOperation_ADD, tqt_run_addvv_f32_f32_f32_8vl_rvv,
                               tqt_run_addvs_f32_f32_f32_8vl_rvv>;
        case BinaryOpOperation_SUB:
            return binaryFloat<BinaryOpOperation_SUB, tqt_run_subvv_f32_f32_f32_8vl_rvv,
                               tqt_run_subvs_f32_f32_f32_8vl_rvv>;
        case BinaryOpOperation_MUL:
            return binaryFloat<BinaryOpOperation_MUL, tqt_run_mulvv_f32_f32_f32_8vl_rvv,
                               tqt_run_mulvs_f32_f32_f32_8vl_rvv>;
        case BinaryOpOperation_REALDIV:
            return binaryFloat<BinaryOpOperation_REALDIV, tqt_run_divvv_f32_f32_f32_8vl_rvv,
                               tqt_run_divvs_f32_f32_f32_8vl_rvv>;
        default:
            return CPUBinary::selectForFloat(opType);
    }
}

} // namespace MNN
