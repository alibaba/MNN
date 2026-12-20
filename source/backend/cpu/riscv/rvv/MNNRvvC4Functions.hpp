// Copyright © 2026, Alibaba Group Holding Limited
#ifndef MNN_RVV_C4_FUNCTIONS_HPP
#define MNN_RVV_C4_FUNCTIONS_HPP

#include <stddef.h>
#include <stdint.h>

// Distinct symbols preserve the generic functions for CPUs without vector support.
void MNNBlitC4_RVV(uint8_t* dst, const uint8_t* src, int size, int stride, int ds);
void MNNCopyC4WithStride_RVV(const float* source, float* dest, size_t srcStride, size_t dstStride, size_t count);
void MNNScaleAndAddBias_RVV(float* dst, const float* src, const float* bias, const float* alpha, size_t planeNumber,
                            size_t biasNumber);
void MNNReluWithSlopeChannel_RVV(float* dst, const float* src, const float* slope, size_t sizeQuad, size_t depthQuad);

#endif
