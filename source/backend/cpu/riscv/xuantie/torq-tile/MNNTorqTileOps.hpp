// Copyright © 2026, Alibaba Group Holding Limited
#ifndef MNN_TORQ_TILE_OPS_HPP
#define MNN_TORQ_TILE_OPS_HPP

#include "backend/cpu/compute/CommonOptFunction.h"

namespace MNN {
void MNNTorqTileInitializeFunctions(CoreFunctions* core);
void MNNTorqTilePackForMatMulB(float* dst, const float* src, size_t h, size_t kernelsize, size_t ic, bool transpose);
MNNBinaryExecute MNNTorqTileSelectBinaryFunctionForFloat(int opType);
void MNNTorqTileDepthwise(float* dst, const float* src, const float* weight, size_t width, size_t srcWStep, size_t fw,
                          size_t fh, size_t dxStep, size_t dyStep, size_t height, size_t srcHStep, size_t dstHStep,
                          const float* bias, const float* parameters);
void MNNTorqTileReduceColumns(const float* src, float* dst, size_t inside, size_t axis, bool mean);
} // namespace MNN

#endif
