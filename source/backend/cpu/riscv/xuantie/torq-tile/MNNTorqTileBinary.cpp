// Copyright © 2026, Alibaba Group Holding Limited

#include "backend/cpu/CPUBinary.hpp"
#include "src/elementwise/add_f32_f32/addvv_f32_f32_f32/tqt_addvv_f32_f32_f32_8vl_rvv.h"

namespace MNN {

static void addFloat(void* output, const void* input0, const void* input1, int size, int broadcastIndex) {
    if (size <= 0) {
        return;
    }
    if (broadcastIndex == -1) {
        tqt_run_addvv_f32_f32_f32_8vl_rvv(size, input0, input1, output);
        return;
    }
    CPUBinary::selectForFloat(BinaryOpOperation_ADD)(output, input0, input1, size, broadcastIndex);
}

MNNBinaryExecute MNNTorqTileSelectBinaryFunctionForFloat(int opType) {
    return opType == BinaryOpOperation_ADD ? addFloat : CPUBinary::selectForFloat(opType);
}

} // namespace MNN
