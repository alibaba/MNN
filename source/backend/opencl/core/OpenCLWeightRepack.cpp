//
//  OpenCLWeightRepack.cpp
//  MNN
//
//  Created by MNN on 2026/12/21.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_LOW_MEMORY
#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/core/OpenCLWeightRepack.hpp"
#include "core/Macro.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
#define MNN_OPENCL_USE_ARM64_NEON 1
#include <arm_neon.h>
#else
#define MNN_OPENCL_USE_ARM64_NEON 0
#endif

#if !(MNN_OPENCL_USE_ARM64_NEON && !defined(_MSC_VER))
#include "half.hpp"
#endif

namespace MNN {
namespace OpenCL {

#if MNN_OPENCL_USE_ARM64_NEON
bool isOpenCLQuantCpuRepackEnabled() {
    static const bool sEnabled = [] {
        const char* env = ::getenv("MNN_OPENCL_CPU_REPACK");
        return env == nullptr || env[0] != '0';
    }();
    return sEnabled;
}

static inline void repack8RowsToOpenCL128BNeon(uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3,
                                               uint8x16_t v4, uint8x16_t v5, uint8x16_t v6, uint8x16_t v7,
                                               uint8_t* dst128) {
    const uint8x16_t e0 = vsriq_n_u8(v0, v1, 4);
    const uint8x16_t o0 = vsliq_n_u8(v1, v0, 4);
    const uint8x16_t e1 = vsriq_n_u8(v2, v3, 4);
    const uint8x16_t o1 = vsliq_n_u8(v3, v2, 4);
    const uint8x16_t e2 = vsriq_n_u8(v4, v5, 4);
    const uint8x16_t o2 = vsliq_n_u8(v5, v4, 4);
    const uint8x16_t e3 = vsriq_n_u8(v6, v7, 4);
    const uint8x16_t o3 = vsliq_n_u8(v7, v6, 4);

    uint8x16x4_t lo;
    lo.val[0] = vzip1q_u8(e0, o0);
    lo.val[1] = vzip1q_u8(e1, o1);
    lo.val[2] = vzip1q_u8(e2, o2);
    lo.val[3] = vzip1q_u8(e3, o3);
    vst4q_u8(dst128, lo);

    uint8x16x4_t hi;
    hi.val[0] = vzip2q_u8(e0, o0);
    hi.val[1] = vzip2q_u8(e1, o1);
    hi.val[2] = vzip2q_u8(e2, o2);
    hi.val[3] = vzip2q_u8(e3, o3);
    vst4q_u8(dst128 + 64, hi);
}

static inline void repack8RowsInt8ToOpenCL128BNeon(uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3,
                                                   uint8x16_t r4, uint8x16_t r5, uint8x16_t r6, uint8x16_t r7,
                                                   uint8_t* dst128) {
    // 8x16 byte transpose: dst[c * 8 + row] = r[row][c] for c in [0, 15], row in [0, 7].
    uint16x8x4_t lo;
    lo.val[0] = vreinterpretq_u16_u8(vzip1q_u8(r0, r1));
    lo.val[1] = vreinterpretq_u16_u8(vzip1q_u8(r2, r3));
    lo.val[2] = vreinterpretq_u16_u8(vzip1q_u8(r4, r5));
    lo.val[3] = vreinterpretq_u16_u8(vzip1q_u8(r6, r7));
    vst4q_u16(reinterpret_cast<uint16_t*>(dst128), lo);

    uint16x8x4_t hi;
    hi.val[0] = vreinterpretq_u16_u8(vzip2q_u8(r0, r1));
    hi.val[1] = vreinterpretq_u16_u8(vzip2q_u8(r2, r3));
    hi.val[2] = vreinterpretq_u16_u8(vzip2q_u8(r4, r5));
    hi.val[3] = vreinterpretq_u16_u8(vzip2q_u8(r6, r7));
    vst4q_u16(reinterpret_cast<uint16_t*>(dst128 + 64), hi);
}

void repackRowMajorInt4ToOpenCL(uint8_t* dst, const uint8_t* srcRowMajor, int oc, int ic, size_t dstRowPitchBytes) {
    const int ocTiles = (oc + 7) / 8;
    const int ic4 = (ic + 3) / 4;
    const size_t srcRowBytes = static_cast<size_t>((ic + 1) / 2);
    const size_t rowStride = (dstRowPitchBytes > 0) ? dstRowPitchBytes : static_cast<size_t>(ic4) * 16;
    const int fullIcTiles = ic / 32;
    const int tailIc4 = ic4 - fullIcTiles * 8;
    for (int ot = 0; ot < ocTiles; ++ot) {
        const int rowBase = ot * 8;
        const int validRows = std::min(8, oc - rowBase);
        uint8_t* otDst = dst + static_cast<size_t>(ot) * rowStride;
        if (validRows == 8) {
            const uint8_t* p0 = srcRowMajor + static_cast<size_t>(rowBase + 0) * srcRowBytes;
            const uint8_t* p1 = srcRowMajor + static_cast<size_t>(rowBase + 1) * srcRowBytes;
            const uint8_t* p2 = srcRowMajor + static_cast<size_t>(rowBase + 2) * srcRowBytes;
            const uint8_t* p3 = srcRowMajor + static_cast<size_t>(rowBase + 3) * srcRowBytes;
            const uint8_t* p4 = srcRowMajor + static_cast<size_t>(rowBase + 4) * srcRowBytes;
            const uint8_t* p5 = srcRowMajor + static_cast<size_t>(rowBase + 5) * srcRowBytes;
            const uint8_t* p6 = srcRowMajor + static_cast<size_t>(rowBase + 6) * srcRowBytes;
            const uint8_t* p7 = srcRowMajor + static_cast<size_t>(rowBase + 7) * srcRowBytes;
            for (int it = 0; it < fullIcTiles; ++it) {
                const size_t off = static_cast<size_t>(it) * 16;
                repack8RowsToOpenCL128BNeon(
                    vld1q_u8(p0 + off), vld1q_u8(p1 + off), vld1q_u8(p2 + off), vld1q_u8(p3 + off), vld1q_u8(p4 + off),
                    vld1q_u8(p5 + off), vld1q_u8(p6 + off), vld1q_u8(p7 + off), otDst + static_cast<size_t>(it) * 128);
            }
            if (tailIc4 > 0) {
                alignas(16) uint8_t tile[128] = {0};
                alignas(16) uint8_t tmp[128];
                const size_t off = static_cast<size_t>(fullIcTiles) * 16;
                const size_t copyBytes = srcRowBytes - off;
                const uint8_t* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
                for (int r = 0; r < 8; ++r) {
                    ::memcpy(tile + r * 16, ptrs[r] + off, copyBytes);
                }
                repack8RowsToOpenCL128BNeon(vld1q_u8(tile + 0), vld1q_u8(tile + 16), vld1q_u8(tile + 32),
                                            vld1q_u8(tile + 48), vld1q_u8(tile + 64), vld1q_u8(tile + 80),
                                            vld1q_u8(tile + 96), vld1q_u8(tile + 112), tmp);
                ::memcpy(otDst + static_cast<size_t>(fullIcTiles) * 128, tmp, static_cast<size_t>(tailIc4) * 16);
            }
        } else {
            const int icTiles = (ic + 31) / 32;
            for (int it = 0; it < icTiles; ++it) {
                alignas(16) uint8_t tile[128] = {0};
                alignas(16) uint8_t tmp[128];
                const size_t off = static_cast<size_t>(it) * 16;
                const size_t copyBytes = off < srcRowBytes ? std::min<size_t>(16, srcRowBytes - off) : 0;
                for (int r = 0; r < validRows; ++r) {
                    if (copyBytes > 0) {
                        ::memcpy(tile + r * 16, srcRowMajor + static_cast<size_t>(rowBase + r) * srcRowBytes + off,
                                 copyBytes);
                    }
                }
                repack8RowsToOpenCL128BNeon(vld1q_u8(tile + 0), vld1q_u8(tile + 16), vld1q_u8(tile + 32),
                                            vld1q_u8(tile + 48), vld1q_u8(tile + 64), vld1q_u8(tile + 80),
                                            vld1q_u8(tile + 96), vld1q_u8(tile + 112), tmp);
                const int blocks = (it < fullIcTiles) ? 8 : tailIc4;
                ::memcpy(otDst + static_cast<size_t>(it) * 128, tmp, static_cast<size_t>(blocks) * 16);
            }
        }
    }
}

void repackRowMajorInt8ToOpenCL(uint8_t* dst, const uint8_t* srcRowMajor, int oc, int ic, size_t dstRowPitchBytes) {
    const int ocTiles = (oc + 7) / 8;
    const int ic4 = (ic + 3) / 4;
    const size_t srcRowBytes = static_cast<size_t>(ic);
    const size_t rowStride = (dstRowPitchBytes > 0) ? dstRowPitchBytes : static_cast<size_t>(ic4) * 32;
    const int fullIcTiles = ic / 16;
    const int tailIc4 = ic4 - fullIcTiles * 4;
    for (int ot = 0; ot < ocTiles; ++ot) {
        const int rowBase = ot * 8;
        const int validRows = std::min(8, oc - rowBase);
        uint8_t* otDst = dst + static_cast<size_t>(ot) * rowStride;
        if (validRows == 8) {
            const uint8_t* p0 = srcRowMajor + static_cast<size_t>(rowBase + 0) * srcRowBytes;
            const uint8_t* p1 = srcRowMajor + static_cast<size_t>(rowBase + 1) * srcRowBytes;
            const uint8_t* p2 = srcRowMajor + static_cast<size_t>(rowBase + 2) * srcRowBytes;
            const uint8_t* p3 = srcRowMajor + static_cast<size_t>(rowBase + 3) * srcRowBytes;
            const uint8_t* p4 = srcRowMajor + static_cast<size_t>(rowBase + 4) * srcRowBytes;
            const uint8_t* p5 = srcRowMajor + static_cast<size_t>(rowBase + 5) * srcRowBytes;
            const uint8_t* p6 = srcRowMajor + static_cast<size_t>(rowBase + 6) * srcRowBytes;
            const uint8_t* p7 = srcRowMajor + static_cast<size_t>(rowBase + 7) * srcRowBytes;
            for (int it = 0; it < fullIcTiles; ++it) {
                const size_t off = static_cast<size_t>(it) * 16;
                repack8RowsInt8ToOpenCL128BNeon(
                    vld1q_u8(p0 + off), vld1q_u8(p1 + off), vld1q_u8(p2 + off), vld1q_u8(p3 + off), vld1q_u8(p4 + off),
                    vld1q_u8(p5 + off), vld1q_u8(p6 + off), vld1q_u8(p7 + off), otDst + static_cast<size_t>(it) * 128);
            }
            if (tailIc4 > 0) {
                alignas(16) uint8_t tile[128] = {0};
                alignas(16) uint8_t tmp[128];
                const size_t off = static_cast<size_t>(fullIcTiles) * 16;
                const size_t copyBytes = srcRowBytes - off;
                const uint8_t* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
                for (int r = 0; r < 8; ++r) {
                    ::memcpy(tile + r * 16, ptrs[r] + off, copyBytes);
                }
                repack8RowsInt8ToOpenCL128BNeon(vld1q_u8(tile + 0), vld1q_u8(tile + 16), vld1q_u8(tile + 32),
                                                vld1q_u8(tile + 48), vld1q_u8(tile + 64), vld1q_u8(tile + 80),
                                                vld1q_u8(tile + 96), vld1q_u8(tile + 112), tmp);
                ::memcpy(otDst + static_cast<size_t>(fullIcTiles) * 128, tmp, static_cast<size_t>(tailIc4) * 32);
            }
        } else {
            const int icTiles = (ic + 15) / 16;
            for (int it = 0; it < icTiles; ++it) {
                alignas(16) uint8_t tile[128] = {0};
                alignas(16) uint8_t tmp[128];
                const size_t off = static_cast<size_t>(it) * 16;
                const size_t copyBytes = off < srcRowBytes ? std::min<size_t>(16, srcRowBytes - off) : 0;
                for (int r = 0; r < validRows; ++r) {
                    if (copyBytes > 0) {
                        ::memcpy(tile + r * 16, srcRowMajor + static_cast<size_t>(rowBase + r) * srcRowBytes + off,
                                 copyBytes);
                    }
                }
                repack8RowsInt8ToOpenCL128BNeon(vld1q_u8(tile + 0), vld1q_u8(tile + 16), vld1q_u8(tile + 32),
                                                vld1q_u8(tile + 48), vld1q_u8(tile + 64), vld1q_u8(tile + 80),
                                                vld1q_u8(tile + 96), vld1q_u8(tile + 112), tmp);
                const int blocks = (it < fullIcTiles) ? 4 : tailIc4;
                ::memcpy(otDst + static_cast<size_t>(it) * 128, tmp, static_cast<size_t>(blocks) * 32);
            }
        }
    }
}
#else
bool isOpenCLQuantCpuRepackEnabled() {
    return false;
}

void repackRowMajorInt4ToOpenCL(uint8_t* /*dst*/, const uint8_t* /*srcRowMajor*/, int /*oc*/, int /*ic*/,
                                size_t /*dstRowPitchBytes*/) {}

void repackRowMajorInt8ToOpenCL(uint8_t* /*dst*/, const uint8_t* /*srcRowMajor*/, int /*oc*/, int /*ic*/,
                                size_t /*dstRowPitchBytes*/) {}
#endif

float packDequantScaleOffsetFp16(uint8_t* dst, const float* srcAlpha, int numAlpha, int numAlphaPack, int blockSize,
                                 bool asymmetric, int numQuantBit) {
    float maxData = 0.0f;
    if (asymmetric) {
        for (int i = 0; i < numAlpha; ++i) {
            const float* srcZ = srcAlpha + static_cast<size_t>(i) * blockSize * 2;
            for (int j = 0; j < blockSize; ++j) {
                const float s = std::fabs(srcZ[2 * j + 0]);
                const float b = std::fabs(srcZ[2 * j + 1]);
                maxData = std::max(maxData, std::max(s, b));
            }
        }
    } else {
        for (int i = 0; i < numAlpha; ++i) {
            const float* srcZ = srcAlpha + static_cast<size_t>(i) * blockSize;
            for (int j = 0; j < blockSize; ++j) {
                maxData = std::max(maxData, std::fabs(srcZ[j]));
            }
        }
    }
    float coef = 1.0f;
    if (std::fabs(maxData) >= 0.000001f) {
        coef = 1000.0f / maxData;
    }

#if MNN_OPENCL_USE_ARM64_NEON && !defined(_MSC_VER)
    auto* dst16 = reinterpret_cast<__fp16*>(dst);
    auto toHalf = [](float v)->__fp16 {
        return static_cast<__fp16>(v);
    };
#else
    auto* dst16 = reinterpret_cast<half_float::half*>(dst);
    auto toHalf = [](float v) -> half_float::half { return half_float::half(v); };
#endif

    if (asymmetric) {
        for (int i = 0; i < numAlpha; ++i) {
            const float* srcZ = srcAlpha + static_cast<size_t>(i) * blockSize * 2;
            for (int j = 0; j < blockSize; ++j) {
                float o = srcZ[2 * j + 0];
                const float s = srcZ[2 * j + 1];
                // For int4, absorb -8 bias into offset: offset_new = offset - 8 * scale
                if (numQuantBit == 4) {
                    o = o - 8.0f * s;
                }
                const size_t idx = (static_cast<size_t>(j) * numAlphaPack + i) * 2;
                dst16[idx] = toHalf(s * coef);
                dst16[idx + 1] = toHalf(o * coef);
            }
        }
    } else {
        for (int i = 0; i < numAlpha; ++i) {
            const float* srcZ = srcAlpha + static_cast<size_t>(i) * blockSize;
            for (int j = 0; j < blockSize; ++j) {
                dst16[static_cast<size_t>(j) * numAlphaPack + i] = toHalf(srcZ[j] * coef);
            }
        }
    }
    const size_t soSize = asymmetric ? 2 : 1;
    ::memcpy(dst + static_cast<size_t>(numAlphaPack) * blockSize * soSize * sizeof(uint16_t), &coef, sizeof(float));
    return coef;
}

} // namespace OpenCL
} // namespace MNN

#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_LOW_MEMORY */
