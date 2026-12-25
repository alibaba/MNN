#include "CANNConvolution.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "MNN_generated.h"
#include "core/ConvolutionCommon.hpp"
#include "core/FileLoader.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace MNN {
namespace CANN {

namespace {

inline size_t alignUp512(size_t v) {
    return (v + 511ULL) & ~511ULL;
}

static void packDirectB64Int4Range(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH, int nBase,
                                   int nStart, int nEnd, int K, int alphaPerRow, bool asymmetric, uint8_t* dstPacked,
                                   uint16_t* dstScaleFp16, uint16_t* dstZeroFp16) {
    const int kTiles = K / 64;
    const int groupPerAlpha = kTiles / alphaPerRow;
    const size_t kHalfBytes = static_cast<size_t>(K) / 2ULL;
    const size_t alphaRowStride = static_cast<size_t>(alphaPerRow) * (asymmetric ? 2ULL : 1ULL);

    for (int n = nStart; n < nEnd; ++n) {
        const uint8_t* rowSrc = srcInt4 + static_cast<size_t>(nBase + n) * kHalfBytes;
        const float* rowAlpha = srcAlpha ? (srcAlpha + static_cast<size_t>(nBase + n) * alphaRowStride) : nullptr;
        const uint16_t* rowAlphaH = srcAlphaH ? (srcAlphaH + static_cast<size_t>(nBase + n) * alphaRowStride) : nullptr;

        const int ni = n >> 7;
        const int nLoc = n & 127;
        const int blk8 = nLoc >> 3;
        const int nIn8 = nLoc & 7;

        for (int ki0 = 0; ki0 < kTiles; ki0 += 8) {
            const int kCnt = std::min(8, kTiles - ki0);
            const size_t burstTileBase = static_cast<size_t>(ni * kTiles + ki0);
            uint8_t* wBurstBase = dstPacked + burstTileBase * 4096ULL;
            // Contiguous [sBurst(kCnt*128), zBurst(kCnt*128)] when asymmetric -> 1 single MTE2 DMA per burst!
            uint16_t* sBurstBase =
                asymmetric ? (dstScaleFp16 + burstTileBase * 256ULL) : (dstScaleFp16 + burstTileBase * 128ULL);
            uint16_t* zBurstBase = asymmetric ? (sBurstBase + static_cast<size_t>(kCnt) * 128ULL) : nullptr;
            (void)dstZeroFp16;

            // Burst-major [ni, gi, blk8=0..15, g=0..kCnt-1, 8_n, 32 B] for W & S;
            // [g=0..kCnt-1, 128_n] for Z (enables 128-wide full-vector AccumZeroBurstVF + DIST_E2B_B16 Prefill!).
            for (int g = 0; g < kCnt; ++g) {
                const int ki = ki0 + g;
                const int ai = ki / groupPerAlpha;
                const size_t slotIdx = static_cast<size_t>(blk8 * kCnt + g);
                if (asymmetric) {
                    if (rowAlphaH) {
                        zBurstBase[static_cast<size_t>(g) * 128ULL + static_cast<size_t>(nLoc)] =
                            rowAlphaH[static_cast<size_t>(ai) * 2ULL + 0ULL];
                        sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)] =
                            rowAlphaH[static_cast<size_t>(ai) * 2ULL + 1ULL];
                    } else {
                        const float zVal = rowAlpha[static_cast<size_t>(ai) * 2ULL + 0ULL];
                        const float sVal = rowAlpha[static_cast<size_t>(ai) * 2ULL + 1ULL];
                        sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)] =
                            CANNExecutionBackend::floatToHalfScalar(sVal);
                        zBurstBase[static_cast<size_t>(g) * 128ULL + static_cast<size_t>(nLoc)] =
                            CANNExecutionBackend::floatToHalfScalar(zVal);
                    }
                } else {
                    if (rowAlphaH) {
                        sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)] = rowAlphaH[ai];
                    } else {
                        sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)] =
                            CANNExecutionBackend::floatToHalfScalar(rowAlpha[ai]);
                    }
                }

                // Byte-interleaved across k1=0,1,2,3 per 32-bit word for vcvt_s42f16 PART_P0/P1/P2/P3!
                const uint8_t* src32 = rowSrc + static_cast<size_t>(ki) * 32ULL;
                uint8_t* dst32 = wBurstBase + slotIdx * 256ULL + static_cast<size_t>(nIn8) * 32ULL;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b0 = src32[0 + j];
                    const uint8_t b1 = src32[8 + j];
                    const uint8_t b2 = src32[16 + j];
                    const uint8_t b3 = src32[24 + j];
                    const uint8_t q0e = ((b0 >> 4) ^ 8U) & 0x0FU;
                    const uint8_t q0o = ((b0 & 0x0FU) ^ 8U) & 0x0FU;
                    const uint8_t q1e = ((b1 >> 4) ^ 8U) & 0x0FU;
                    const uint8_t q1o = ((b1 & 0x0FU) ^ 8U) & 0x0FU;
                    const uint8_t q2e = ((b2 >> 4) ^ 8U) & 0x0FU;
                    const uint8_t q2o = ((b2 & 0x0FU) ^ 8U) & 0x0FU;
                    const uint8_t q3e = ((b3 >> 4) ^ 8U) & 0x0FU;
                    const uint8_t q3o = ((b3 & 0x0FU) ^ 8U) & 0x0FU;
                    dst32[4 * j + 0] = static_cast<uint8_t>((q0o << 4) | q0e);
                    dst32[4 * j + 1] = static_cast<uint8_t>((q1o << 4) | q1e);
                    dst32[4 * j + 2] = static_cast<uint8_t>((q2o << 4) | q2e);
                    dst32[4 * j + 3] = static_cast<uint8_t>((q3o << 4) | q3e);
                }
            }
        }
    }
}

static void quantizeFloatToB64Int4Range(const float* wFloat, int nStart, int nEnd, int K, uint8_t* dstPacked,
                                        uint16_t* dstScaleFp16) {
    const int kTiles = K / 64;
    uint8_t qBlk[64];

    for (int n = nStart; n < nEnd; ++n) {
        const float* row = wFloat + static_cast<size_t>(n) * static_cast<size_t>(K);
        const int ni = n >> 7;
        const int nLoc = n & 127;
        const int blk8 = nLoc >> 3;
        const int nIn8 = nLoc & 7;

        for (int ki0 = 0; ki0 < kTiles; ki0 += 8) {
            const int kCnt = std::min(8, kTiles - ki0);
            const size_t burstTileBase = static_cast<size_t>(ni * kTiles + ki0);
            uint8_t* wBurstBase = dstPacked + burstTileBase * 4096ULL;
            uint16_t* sBurstBase = dstScaleFp16 + burstTileBase * 128ULL;

            for (int g = 0; g < kCnt; ++g) {
                const int ki = ki0 + g;
                const float* blk = row + static_cast<size_t>(ki) * 64ULL;
                float maxAbs = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    const float a = std::fabs(blk[k]);
                    if (a > maxAbs)
                        maxAbs = a;
                }
                const float scale = (maxAbs > 1e-8f) ? (maxAbs / 7.0f) : 1e-8f;
                const float invScale = 1.0f / scale;

                const size_t slotIdx = static_cast<size_t>(blk8 * kCnt + g);
                sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)] = CANNExecutionBackend::floatToHalfScalar(scale);

                for (int k = 0; k < 64; ++k) {
                    int q = static_cast<int>(std::roundf(blk[k] * invScale));
                    if (q > 7)
                        q = 7;
                    else if (q < -8)
                        q = -8;
                    qBlk[k] = static_cast<uint8_t>(q) & 0x0FU;
                }

                uint8_t* dst32 = wBurstBase + slotIdx * 256ULL + static_cast<size_t>(nIn8) * 32ULL;
                for (int j = 0; j < 8; ++j) {
                    dst32[4 * j + 0] = static_cast<uint8_t>((qBlk[0 + 2 * j + 1] << 4) | qBlk[0 + 2 * j]);
                    dst32[4 * j + 1] = static_cast<uint8_t>((qBlk[16 + 2 * j + 1] << 4) | qBlk[16 + 2 * j]);
                    dst32[4 * j + 2] = static_cast<uint8_t>((qBlk[32 + 2 * j + 1] << 4) | qBlk[32 + 2 * j]);
                    dst32[4 * j + 3] = static_cast<uint8_t>((qBlk[48 + 2 * j + 1] << 4) | qBlk[48 + 2 * j]);
                }
            }
        }
    }
}

static void packW4A16Direct(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH, int nBase, int N,
                            int K, int alphaPerRow, bool asymmetric, uint8_t* dstPacked, uint16_t* dstScaleFp16,
                            uint16_t* dstZeroFp16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (total < 1024ULL * 1024ULL || N < 512) {
        packDirectB64Int4Range(srcInt4, srcAlpha, srcAlphaH, nBase, 0, N, K, alphaPerRow, asymmetric, dstPacked,
                               dstScaleFp16, dstZeroFp16);
        return;
    }
    constexpr int kWorkers = 6;
    const int chunk = ((N + kWorkers - 1) / kWorkers + 127) & ~127;
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int start = 0; start < N; start += chunk) {
        const int end = std::min(N, start + chunk);
        threads.emplace_back(packDirectB64Int4Range, srcInt4, srcAlpha, srcAlphaH, nBase, start, end, K, alphaPerRow,
                             asymmetric, dstPacked, dstScaleFp16, dstZeroFp16);
    }
    for (auto& t : threads) {
        t.join();
    }
}

static void packW4A16FromFloat(const float* wFloat, int N, int K, uint8_t* dstPacked, uint16_t* dstScaleFp16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (total < 1024ULL * 1024ULL || N < 512) {
        quantizeFloatToB64Int4Range(wFloat, 0, N, K, dstPacked, dstScaleFp16);
        return;
    }
    constexpr int kWorkers = 6;
    const int chunk = ((N + kWorkers - 1) / kWorkers + 127) & ~127;
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int start = 0; start < N; start += chunk) {
        const int end = std::min(N, start + chunk);
        threads.emplace_back(quantizeFloatToB64Int4Range, wFloat, start, end, K, dstPacked, dstScaleFp16);
    }
    for (auto& t : threads) {
        t.join();
    }
}

// Quantize one float row [K] (K % 128 == 0) into Kirin 9030 MMAD.s8 zN fractal [nTiles, kTiles128, 4, 8, 16, 32]
// against exact device-stored FP16 per-channel scale.
static inline void quantizeFloatRowToW8Fractal(const float* row, int n, int K, int8_t* dstPacked,
                                               uint16_t* dstScaleFp16) {
    float maxAbs = 0.0f;
    int k = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (; k + 8 <= K; k += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row + k)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row + k + 4)));
    }
    maxAbs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; k < K; ++k) {
        const float a = std::fabs(row[k]);
        if (a > maxAbs) {
            maxAbs = a;
        }
    }

    const float sF32 = (maxAbs > 1e-8f) ? (maxAbs / 127.0f) : 1e-7f;
    const uint16_t sH = CANNExecutionBackend::floatToHalfScalar(sF32);
    dstScaleFp16[n] = sH;
    float effScale = CANNExecutionBackend::halfToFloatScalar(sH);
    if (effScale <= 0.0f) {
        effScale = 1e-7f;
    }
    const float invScale = 1.0f / effScale;

    const int kTiles128 = K >> 7;
    const int ni = n >> 7;
    const int n16 = (n >> 4) & 7;
    const int nIn16 = n & 15;

    for (int ki = 0; ki < kTiles128; ++ki) {
        for (int k32 = 0; k32 < 4; ++k32) {
            const float* src32 = row + ki * 128 + k32 * 32;
            int8_t* dst32 =
                dstPacked + (((static_cast<size_t>(ni * kTiles128 + ki) * 4ULL + static_cast<size_t>(k32)) * 8ULL +
                              static_cast<size_t>(n16)) *
                                 16ULL +
                             static_cast<size_t>(nIn16)) *
                                32ULL;
            int j = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const float32x4_t vInv = vdupq_n_f32(invScale);
            const int16x8_t vMin = vdupq_n_s16(-127);
            const int16x8_t vMax = vdupq_n_s16(127);
            for (; j + 16 <= 32; j += 16) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src32 + j + 0), vInv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src32 + j + 4), vInv));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src32 + j + 8), vInv));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src32 + j + 12), vInv));
                int16x8_t h0 = vminq_s16(vMax, vmaxq_s16(vMin, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
                int16x8_t h1 = vminq_s16(vMax, vmaxq_s16(vMin, vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
                vst1q_s8(dst32 + j, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
            }
#endif
            for (; j < 32; ++j) {
                int q = static_cast<int>(std::roundf(src32[j] * invScale));
                if (q > 127)
                    q = 127;
                else if (q < -127)
                    q = -127;
                dst32[j] = static_cast<int8_t>(q);
            }
        }
    }
}

static void packW8A8FromB64Int4Range(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH,
                                     int nBase, int nStart, int nEnd, int K, int alphaPerRow, bool asymmetric,
                                     int8_t* dstPacked, uint16_t* dstScaleFp16) {
    const int kBlocks64 = K / 64;
    const int groupPerAlpha = kBlocks64 / alphaPerRow;
    const size_t kHalfBytes = static_cast<size_t>(K) / 2ULL;
    const size_t alphaRowStride = static_cast<size_t>(alphaPerRow) * (asymmetric ? 2ULL : 1ULL);
    std::vector<float> rowBuf(static_cast<size_t>(K));

    for (int n = nStart; n < nEnd; ++n) {
        const uint8_t* rowSrc = srcInt4 + static_cast<size_t>(nBase + n) * kHalfBytes;
        const float* rowAlpha = srcAlpha ? (srcAlpha + static_cast<size_t>(nBase + n) * alphaRowStride) : nullptr;
        const uint16_t* rowAlphaH = srcAlphaH ? (srcAlphaH + static_cast<size_t>(nBase + n) * alphaRowStride) : nullptr;

        for (int bi = 0; bi < kBlocks64; ++bi) {
            const int ai = bi / groupPerAlpha;
            float sVal = 0.0f;
            float zVal = 0.0f;
            if (asymmetric) {
                if (rowAlphaH) {
                    zVal = CANNExecutionBackend::halfToFloatScalar(rowAlphaH[static_cast<size_t>(ai) * 2ULL + 0ULL]);
                    sVal = CANNExecutionBackend::halfToFloatScalar(rowAlphaH[static_cast<size_t>(ai) * 2ULL + 1ULL]);
                } else {
                    zVal = rowAlpha[static_cast<size_t>(ai) * 2ULL + 0ULL];
                    sVal = rowAlpha[static_cast<size_t>(ai) * 2ULL + 1ULL];
                }
            } else {
                sVal = rowAlphaH ? CANNExecutionBackend::halfToFloatScalar(rowAlphaH[ai]) : rowAlpha[ai];
            }
            const uint8_t* src32 = rowSrc + static_cast<size_t>(bi) * 32ULL;
            float* dst64 = rowBuf.data() + bi * 64;
            for (int m = 0; m < 32; ++m) {
                const uint8_t b = src32[m];
                const int q0 = static_cast<int>(b >> 4) - 8;
                const int q1 = static_cast<int>(b & 0x0FU) - 8;
                dst64[2 * m + 0] = static_cast<float>(q0) * sVal + zVal;
                dst64[2 * m + 1] = static_cast<float>(q1) * sVal + zVal;
            }
        }
        quantizeFloatRowToW8Fractal(rowBuf.data(), n, K, dstPacked, dstScaleFp16);
    }
}

static void packW8A8DirectInt4(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH, int nBase,
                               int N, int K, int alphaPerRow, bool asymmetric, int8_t* dstPacked,
                               uint16_t* dstScaleFp16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (total < 1024ULL * 1024ULL || N < 256) {
        packW8A8FromB64Int4Range(srcInt4, srcAlpha, srcAlphaH, nBase, 0, N, K, alphaPerRow, asymmetric, dstPacked,
                                 dstScaleFp16);
        return;
    }
    constexpr int kWorkers = 6;
    const int chunk = ((N + kWorkers - 1) / kWorkers + 127) & ~127;
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int start = 0; start < N; start += chunk) {
        const int end = std::min(N, start + chunk);
        threads.emplace_back(packW8A8FromB64Int4Range, srcInt4, srcAlpha, srcAlphaH, nBase, start, end, K, alphaPerRow,
                             asymmetric, dstPacked, dstScaleFp16);
    }
    for (auto& t : threads) {
        t.join();
    }
}

static void packW8A8DirectSymInt8Range(const int8_t* srcInt8, const float* srcAlpha, const uint16_t* srcAlphaH,
                                       int nBase, int nStart, int nEnd, int K, int8_t* dstPacked,
                                       uint16_t* dstScaleFp16) {
    const int kTiles128 = K >> 7;
    for (int n = nStart; n < nEnd; ++n) {
        const int globalN = nBase + n;
        const int8_t* rowSrc = srcInt8 + static_cast<size_t>(globalN) * static_cast<size_t>(K);
        dstScaleFp16[n] = srcAlphaH ? srcAlphaH[globalN] : CANNExecutionBackend::floatToHalfScalar(srcAlpha[globalN]);

        const int ni = n >> 7;
        const int n16 = (n >> 4) & 7;
        const int nIn16 = n & 15;
        for (int ki = 0; ki < kTiles128; ++ki) {
            for (int k32 = 0; k32 < 4; ++k32) {
                int8_t* dst32 =
                    dstPacked + (((static_cast<size_t>(ni * kTiles128 + ki) * 4ULL + static_cast<size_t>(k32)) * 8ULL +
                                  static_cast<size_t>(n16)) *
                                     16ULL +
                                 static_cast<size_t>(nIn16)) *
                                    32ULL;
                std::memcpy(dst32, rowSrc + ki * 128 + k32 * 32, 32ULL);
            }
        }
    }
}

static void packW8A8FromFloatRange(const float* wFloat, int nStart, int nEnd, int K, int8_t* dstPacked,
                                   uint16_t* dstScaleFp16) {
    for (int n = nStart; n < nEnd; ++n) {
        quantizeFloatRowToW8Fractal(wFloat + static_cast<size_t>(n) * static_cast<size_t>(K), n, K, dstPacked,
                                    dstScaleFp16);
    }
}

static void packW8A8FromFloat(const float* wFloat, int N, int K, int8_t* dstPacked, uint16_t* dstScaleFp16) {
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (total < 1024ULL * 1024ULL || N < 256) {
        packW8A8FromFloatRange(wFloat, 0, N, K, dstPacked, dstScaleFp16);
        return;
    }
    constexpr int kWorkers = 6;
    const int chunk = ((N + kWorkers - 1) / kWorkers + 127) & ~127;
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int start = 0; start < N; start += chunk) {
        const int end = std::min(N, start + chunk);
        threads.emplace_back(packW8A8FromFloatRange, wFloat, start, end, K, dstPacked, dstScaleFp16);
    }
    for (auto& t : threads) {
        t.join();
    }
}

// Compute 4 B/row [sW[0..nPad-1], invS64[0..nPad-1]] FP16 metadata directly from packed Block-64 INT4 burst scales
// so Prefill OP 13 (W4A8 MMAD.s8) unpacks 4-bit weights in L1 with zero layout change and zero FP16 overflow!
static void buildW4A8MetaFromPackedSz(const uint16_t* sDst, int nCount, int nPad, int K, bool hasZero,
                                      uint16_t* metaDst) {
    const int kTiles = K / 64;
    uint16_t* sOut = metaDst;
    uint16_t* inv64Out = metaDst + nPad;
    const uint16_t minScaleH = CANNExecutionBackend::floatToHalfScalar(1e-6f);

    for (int n = 0; n < nCount; ++n) {
        const int ni = n >> 7;
        const int nLoc = n & 127;
        const int blk8 = nLoc >> 3;
        const int nIn8 = nLoc & 7;
        float rowMaxAbs = 0.0f;

        for (int ki0 = 0; ki0 < kTiles; ki0 += 8) {
            const int kCnt = std::min(8, kTiles - ki0);
            const size_t burstTileBase = static_cast<size_t>(ni * kTiles + ki0);
            const uint16_t* sBurstBase = hasZero ? (sDst + burstTileBase * 256ULL) : (sDst + burstTileBase * 128ULL);
            const uint16_t* zBurstBase = hasZero ? (sBurstBase + static_cast<size_t>(kCnt) * 128ULL) : nullptr;
            for (int g = 0; g < kCnt; ++g) {
                const size_t slotIdx = static_cast<size_t>(blk8 * kCnt + g);
                const float sVal =
                    CANNExecutionBackend::halfToFloatScalar(sBurstBase[slotIdx * 8ULL + static_cast<size_t>(nIn8)]);
                const float zVal = hasZero
                                       ? CANNExecutionBackend::halfToFloatScalar(
                                             zBurstBase[static_cast<size_t>(g) * 128ULL + static_cast<size_t>(nLoc)])
                                       : 0.0f;
                const float loAbs = std::fabs(-8.0f * sVal + zVal);
                const float hiAbs = std::fabs(7.0f * sVal + zVal);
                const float blkMax = (loAbs > hiAbs) ? loAbs : hiAbs;
                if (blkMax > rowMaxAbs) {
                    rowMaxAbs = blkMax;
                }
            }
        }

        if (rowMaxAbs <= 1e-7f) {
            sOut[n] = minScaleH;
            inv64Out[n] = 0U;
        } else {
            const float sF32 = std::max(rowMaxAbs / 126.0f, 1e-6f);
            const uint16_t sH = CANNExecutionBackend::floatToHalfScalar(sF32);
            sOut[n] = sH;
            const float effScale = std::max(CANNExecutionBackend::halfToFloatScalar(sH), 1e-6f);
            inv64Out[n] = CANNExecutionBackend::floatToHalfScalar(1.0f / (64.0f * effScale));
        }
    }
    for (int n = nCount; n < nPad; ++n) {
        sOut[n] = minScaleH;
        inv64Out[n] = 0U;
    }
}

static bool isPurePointwise1x1(const Convolution2DCommon* c) {
    if (!c || c->kernelX() != 1 || c->kernelY() != 1 || c->strideX() != 1 || c->strideY() != 1 || c->dilateX() != 1 ||
        c->dilateY() != 1 || c->group() != 1 || c->relu() || c->relu6() || c->padMode() == PadMode_SAME ||
        c->padX() != 0 || c->padY() != 0) {
        return false;
    }
    if (c->pads() != nullptr) {
        for (int i = 0; i < static_cast<int>(c->pads()->size()); ++i) {
            if (c->pads()->Get(i) != 0) {
                return false;
            }
        }
    }
    return true;
}

static bool isSupportedConvTensorLayout(const Tensor* inT, const Tensor* outT, int expectedK, int expectedOutCols,
                                        bool allowUnshaped) {
    if (!inT || !outT) {
        return false;
    }
    const auto* inDes = TensorUtils::getDescribe(inT);
    const auto* outDes = TensorUtils::getDescribe(outT);
    const auto inFmt = inDes ? inDes->dimensionFormat : MNN_DATA_FORMAT_NCHW;
    const auto outFmt = outDes ? outDes->dimensionFormat : MNN_DATA_FORMAT_NCHW;
    if (inFmt != outFmt) {
        return false;
    }
    const int dims = inT->dimensions();
    if (dims == 0) {
        return allowUnshaped;
    }
    if (dims < 2 || outT->dimensions() != dims) {
        return false;
    }
    if (inFmt == MNN_DATA_FORMAT_NC4HW4) {
        if (dims > 4) {
            return false;
        }
        if (expectedK > 0 && inT->length(1) > 0 && inT->length(1) != expectedK) {
            return false;
        }
        if (expectedOutCols > 0 && outT->length(1) > 0 && outT->length(1) != expectedOutCols) {
            return false;
        }
        return true;
    }
    if (inFmt == MNN_DATA_FORMAT_NHWC) {
        if (expectedK > 0 && inT->length(dims - 1) > 0 && inT->length(dims - 1) != expectedK) {
            return false;
        }
        if (expectedOutCols > 0 && outT->length(dims - 1) > 0 && outT->length(dims - 1) != expectedOutCols) {
            return false;
        }
        return true;
    }
    // NCHW / CAFFE: CANN ION keeps [N, C, H*W] channel-major, so row-major [M, K] MatMul is only layout-identical
    // when every spatial dimension d >= 2 has extent <= 1 (H * W == 1).
    if (expectedK > 0 && inT->length(1) > 0 && inT->length(1) != expectedK) {
        return false;
    }
    if (expectedOutCols > 0 && outT->length(1) > 0 && outT->length(1) != expectedOutCols) {
        return false;
    }
    for (int d = 2; d < dims; ++d) {
        if (inT->length(d) > 1 || outT->length(d) > 1) {
            return false;
        }
    }
    return true;
}

static bool loadExternalFloatConvWeight(const Op* opX, const Convolution2D* cx, std::vector<float>& outW) {
    outW.clear();
    if (!opX || !cx || cx->quanParameter() != nullptr || !cx->external() || cx->external()->size() < 2 ||
        !opX->externalPath()) {
        return false;
    }
    const int64_t extOff = cx->external()->Get(0);
    const int64_t wBytes = cx->external()->Get(1);
    if (extOff < 0 || wBytes <= 0 || (wBytes % static_cast<int64_t>(sizeof(float))) != 0) {
        return false;
    }
    outW.resize(static_cast<size_t>(wBytes) / sizeof(float));
    FileLoader loader(opX->externalPath()->c_str());
    if (!loader.valid()) {
        return false;
    }
    loader.offset(extOff);
    return loader.read(reinterpret_cast<char*>(outW.data()), static_cast<size_t>(wBytes));
}

static bool loadConvBiasVec(const Op* opX, const Convolution2D* cx, int count, std::vector<float>& outB,
                            bool& hasNonZero) {
    outB.assign(static_cast<size_t>(count), 0.0f);
    hasNonZero = false;
    if (cx->bias() != nullptr && cx->bias()->size() > 0) {
        if (static_cast<int>(cx->bias()->size()) < count) {
            return false;
        }
        outB.assign(cx->bias()->data(), cx->bias()->data() + count);
    } else if (cx->external() != nullptr) {
        const int biasIndex = (cx->quanParameter() != nullptr) ? 3 : 2;
        if (static_cast<int>(cx->external()->size()) > biasIndex && cx->external()->Get(biasIndex) > 0) {
            const int64_t expectedBytes = static_cast<int64_t>(count) * static_cast<int64_t>(sizeof(float));
            const int64_t biasBytes = cx->external()->Get(biasIndex);
            if (biasBytes < expectedBytes || !opX || opX->externalPath() == nullptr) {
                return false;
            }
            int64_t biasOff = 0;
            for (int i = 0; i < biasIndex; ++i) {
                const int64_t part = cx->external()->Get(i);
                if (part < 0 || biasOff > INT64_MAX - part) {
                    return false;
                }
                biasOff += part;
            }
            FileLoader loader(opX->externalPath()->c_str());
            if (!loader.valid()) {
                return false;
            }
            loader.offset(biasOff);
            if (!loader.read(reinterpret_cast<char*>(outB.data()), static_cast<size_t>(expectedBytes))) {
                return false;
            }
        }
    }
    for (float b : outB) {
        if (b != 0.0f) {
            hasNonZero = true;
            break;
        }
    }
    return true;
}

static std::shared_ptr<CANNConvolution::Resource>
buildPackedConvResource(const CANNRuntime* runtime, int K, int N, bool useW8A8, bool useW4A8, bool fuseSwiGLU,
                        const uint8_t* directInt4, const int8_t* directSymInt8, const float* directAlpha,
                        const uint16_t* directAlphaH, bool directAsymmetric, int directAlphaPerRow,
                        const float* weightFloat, const float* biasPtr, bool hasNonZeroBias) {
    const bool hasZero = (!useW8A8) && (directInt4 && (directAlpha || directAlphaH) && directAsymmetric);
    const size_t bytesPerRow =
        useW8A8 ? (static_cast<size_t>(K) + sizeof(uint16_t) + (hasNonZeroBias ? sizeof(uint16_t) : 0ULL))
                : ((static_cast<size_t>(K) / 2ULL) +
                   static_cast<size_t>(K / 64) * sizeof(uint16_t) * (hasZero ? 2ULL : 1ULL) +
                   (hasNonZeroBias ? sizeof(uint16_t) : 0ULL) + (useW4A8 ? (2ULL * sizeof(uint16_t)) : 0ULL));
    constexpr size_t kMaxChunkBytes = 140ULL * 1024ULL * 1024ULL;
    const int minAlign = fuseSwiGLU ? 512 : 256;
    int maxChunkRows = static_cast<int>(kMaxChunkBytes / std::max<size_t>(bytesPerRow, 1ULL));
    maxChunkRows = std::max(minAlign, maxChunkRows & ~(minAlign - 1));

    auto res = std::make_shared<CANNConvolution::Resource>();
    res->runtime = runtime;
    res->K = K;
    res->N = N;
    res->isW8A8 = useW8A8;
    res->fuseSwiGLU = fuseSwiGLU;

    for (int nStart = 0; nStart < N; nStart += maxChunkRows) {
        const int nCount = std::min(maxChunkRows, N - nStart);
        const int nPad = (nCount + 127) & ~127;
        const size_t wBytes = useW8A8 ? alignUp512(static_cast<size_t>(nPad) * static_cast<size_t>(K))
                                      : alignUp512((static_cast<size_t>(nPad) * static_cast<size_t>(K)) / 2ULL);
        const size_t szBytes = useW8A8 ? alignUp512(static_cast<size_t>(nPad) * sizeof(uint16_t))
                                       : alignUp512(static_cast<size_t>(nPad) * static_cast<size_t>(K / 64) *
                                                    sizeof(uint16_t) * (hasZero ? 2ULL : 1ULL));
        const size_t bBytes = hasNonZeroBias ? alignUp512(static_cast<size_t>(nPad) * sizeof(uint16_t)) : 0ULL;
        const size_t w8MetaBytes = useW4A8 ? alignUp512(static_cast<size_t>(nPad) * 2ULL * sizeof(uint16_t)) : 0ULL;
        const size_t totalBytes = wBytes + szBytes + bBytes + w8MetaBytes;

        CANNConvolution::Chunk ch;
        ch.nStart = nStart;
        ch.nCount = nCount;
        ch.slice = runtime->allocStatic(totalBytes);
        if (!ch.slice.valid()) {
            return nullptr;
        }
        if (nPad != nCount) {
            std::memset(ch.slice.hostPtr, 0, totalBytes);
        } else if (useW8A8) {
            std::memset(ch.slice.hostPtr + wBytes, 0, szBytes + bBytes);
        } else if (useW4A8) {
            std::memset(ch.slice.hostPtr + wBytes + szBytes + bBytes, 0, w8MetaBytes);
        }

        ch.wOff = ch.slice.offset;
        ch.sOff = ch.slice.offset + static_cast<uint32_t>(wBytes);
        ch.zOff = hasZero ? static_cast<int32_t>(ch.sOff) : -1;
        ch.bOff = hasNonZeroBias ? static_cast<int32_t>(ch.slice.offset + wBytes + szBytes) : -1;
        ch.w8MetaOff = useW4A8 ? (ch.slice.offset + static_cast<uint32_t>(wBytes + szBytes + bBytes)) : 0U;

        auto* sDst = reinterpret_cast<uint16_t*>(ch.slice.hostPtr + wBytes);
        if (useW8A8) {
            auto* wDst8 = reinterpret_cast<int8_t*>(ch.slice.hostPtr);
            if (directSymInt8) {
                packW8A8DirectSymInt8Range(directSymInt8, directAlpha, directAlphaH, nStart, 0, nCount, K, wDst8, sDst);
            } else if (directInt4 && (directAlpha || directAlphaH)) {
                packW8A8DirectInt4(directInt4, directAlpha, directAlphaH, nStart, nCount, K, directAlphaPerRow,
                                   directAsymmetric, wDst8, sDst);
            } else {
                packW8A8FromFloat(weightFloat + static_cast<size_t>(nStart) * static_cast<size_t>(K), nCount, K, wDst8,
                                  sDst);
            }
        } else {
            auto* wDst = reinterpret_cast<uint8_t*>(ch.slice.hostPtr);
            uint16_t* zDst = nullptr;
            if (directInt4 && (directAlpha || directAlphaH)) {
                packW4A16Direct(directInt4, directAlpha, directAlphaH, nStart, nCount, K, directAlphaPerRow,
                                directAsymmetric, wDst, sDst, zDst);
            } else {
                packW4A16FromFloat(weightFloat + static_cast<size_t>(nStart) * static_cast<size_t>(K), nCount, K, wDst,
                                   sDst);
            }
            if (useW4A8) {
                auto* metaDst = reinterpret_cast<uint16_t*>(ch.slice.hostPtr + wBytes + szBytes + bBytes);
                buildW4A8MetaFromPackedSz(sDst, nCount, nPad, K, hasZero, metaDst);
            }
        }
        if (hasNonZeroBias && biasPtr) {
            auto* bDst = reinterpret_cast<uint16_t*>(ch.slice.hostPtr + wBytes + szBytes);
            CANNExecutionBackend::fp32ToFp16(biasPtr + nStart, bDst, static_cast<size_t>(nCount));
        }
        res->chunks.push_back(std::move(ch));
    }
    return res;
}

} // namespace

void CANNConvolution::packB64Int4Range(const uint8_t* srcInt4, const float* srcAlpha, const uint16_t* srcAlphaH,
                                       int nBase, int nStart, int nEnd, int K, int alphaPerRow, bool asymmetric,
                                       uint8_t* dstPacked, uint16_t* dstScaleFp16, uint16_t* dstZeroFp16) {
    packDirectB64Int4Range(srcInt4, srcAlpha, srcAlphaH, nBase, nStart, nEnd, K, alphaPerRow, asymmetric, dstPacked,
                           dstScaleFp16, dstZeroFp16);
}

void CANNConvolution::packW8A8Range(const uint8_t* srcInt4, const int8_t* srcSymInt8, const float* srcAlpha,
                                    const uint16_t* srcAlphaH, int nBase, int nStart, int nEnd, int K, int alphaPerRow,
                                    bool asymmetric, int8_t* dstPacked, uint16_t* dstScaleFp16) {
    if (srcSymInt8 != nullptr) {
        packW8A8DirectSymInt8Range(srcSymInt8, srcAlpha, srcAlphaH, nBase, nStart, nEnd, K, dstPacked, dstScaleFp16);
    } else {
        packW8A8FromB64Int4Range(srcInt4, srcAlpha, srcAlphaH, nBase, nStart, nEnd, K, alphaPerRow, asymmetric,
                                 dstPacked, dstScaleFp16);
    }
}

void CANNConvolution::buildW4A8Meta(const uint16_t* sDst, int nCount, int nPad, int K, bool hasZero,
                                    uint16_t* metaDst) {
    buildW4A8MetaFromPackedSz(sDst, nCount, nPad, K, hasZero, metaDst);
}

CANNConvolution* CANNConvolution::create(CANNExecutionBackend* backend, const Op* op,
                                         const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!backend || !op || op->main_type() != OpParameter_Convolution2D) {
        return nullptr;
    }
    if (inputs.size() != 1 || outputs.size() != 1 || !inputs[0] || !outputs[0]) {
        return nullptr;
    }
    if (inputs[0]->getType().code != halide_type_float || outputs[0]->getType().code != halide_type_float) {
        return nullptr;
    }
    const auto* conv2d = op->main_as_Convolution2D();
    if (!conv2d || !conv2d->common()) {
        return nullptr;
    }
    const auto* common = conv2d->common();
    // Only pure 1x1 pointwise linear projections with zero padding (LLM Q/K/V/O/Gate/Up/Down).
    if (!isPurePointwise1x1(common)) {
        return nullptr;
    }

    const int N = common->outputCount();
    // Support standard linear layers (N%16==0), large vocab lm_head (up to 524,288),
    // AND small MoE router projections (e.g. N=60: N<=128 && N%4==0 via MoELlm VM!).
    const bool smallUnalignedN = ((N % 16) != 0) && (N > 0 && N <= 128 && (N % 4) == 0);
    if (N <= 0 || N > 524288 || (((N % 16) != 0) && !smallUnalignedN)) {
        return nullptr;
    }
    if (!isSupportedConvTensorLayout(inputs[0], outputs[0], common->inputCount(), N, /*allowUnshaped=*/true)) {
        return nullptr;
    }
    if (smallUnalignedN && !backend->cannRuntime()->ensureMoeVm()) {
        return nullptr;
    }
    if (N > 32768) {
        if (const char* env = std::getenv("MNN_CANN_LM_HEAD")) {
            if (env[0] == '0') {
                return nullptr;
            }
        }
    }

    // Build stable cross-module cache key from full external weight path & offset (no fixed-buffer truncation).
    const char* extPathStr = op->externalPath() ? op->externalPath()->c_str() : "";
    const char* w8EnvStr = std::getenv("MNN_CANN_W8A8");
    const char* w4a8EnvStr = std::getenv("MNN_CANN_W4A8");
    std::string cacheKey;
    if (extPathStr[0] != '\0' && conv2d->external() != nullptr && conv2d->external()->size() > 1 &&
        conv2d->external()->data()[1] > 0) {
        const uint64_t extOff = static_cast<uint64_t>(conv2d->external()->data()[0]);
        const uint64_t extSize = static_cast<uint64_t>(conv2d->external()->data()[1]);
        char metaBuf[160];
        std::snprintf(metaBuf, sizeof(metaBuf), ":%llu:%llu:%d:%d:%s:%s", static_cast<unsigned long long>(extOff),
                      static_cast<unsigned long long>(extSize), N, common->inputCount(), w8EnvStr ? w8EnvStr : "auto",
                      w4a8EnvStr ? w4a8EnvStr : "auto");
        cacheKey.reserve(5 + std::strlen(extPathStr) + std::strlen(metaBuf));
        cacheKey = "conv:";
        cacheKey += extPathStr;
        cacheKey += metaBuf;
    }

    auto cached = backend->cannRuntime()->getOrCreateResource(cacheKey, [&]() -> std::shared_ptr<void> {
        // Fast path: load MNN native Block-64/128/channel-wise symmetric OR asymmetric INT4 directly
        // (zero FP32 decompression, zero requant loss!).
        // Fallback: load FP32 via ConvolutionCommon::load(..., forceFloat=true) and quantize to Block-64 sym INT4.
        std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
        std::vector<float> externalFloatWeight;
        const uint8_t* directInt4 = nullptr;
        const int8_t* directSymInt8 = nullptr;
        const float* directAlpha = nullptr;
        const uint16_t* directAlphaH = nullptr;
        bool directAsymmetric = false;
        bool isNativeInt8 = false;
        int directAlphaPerRow = 0;
        const float* weightFloat = nullptr;
        int K = common->inputCount();

        if (conv2d->quanParameter() != nullptr) {
            auto qFast = ConvolutionCommon::load(op, backend, false /*forceFloat*/, true /*forceInt8*/);
            if (qFast && qFast->canUseInt4 && qFast->weight.get() != nullptr) {
                const size_t qBytes = static_cast<size_t>(qFast->weight.size());
                if (K <= 0 && N > 0 && ((qBytes * 2ULL) % static_cast<size_t>(N)) == 0) {
                    K = static_cast<int>((qBytes * 2ULL) / static_cast<size_t>(N));
                }
                const int kTiles = K / 64;
                const int alphaDenom = qFast->asymmetric ? (2 * N) : N;
                const int alphaPerRow =
                    (alphaDenom > 0 && (qFast->alphaSize % alphaDenom) == 0) ? (qFast->alphaSize / alphaDenom) : 0;
                if (K > 0 && (K % 64) == 0 && qBytes >= (static_cast<size_t>(N) * static_cast<size_t>(K)) / 2ULL &&
                    alphaPerRow > 0 && (kTiles % alphaPerRow) == 0) {
                    quanCommon = std::move(qFast);
                    directInt4 = reinterpret_cast<const uint8_t*>(quanCommon->weight.get());
                    if (quanCommon->alphaIsFp16 && quanCommon->alphaHalf.get() && !quanCommon->alpha.get()) {
                        directAlphaH = reinterpret_cast<const uint16_t*>(quanCommon->alphaHalf.get());
                    } else {
                        directAlpha = quanCommon->getAlphaFloat();
                    }
                    directAsymmetric = quanCommon->asymmetric;
                    directAlphaPerRow = alphaPerRow;
                }
            } else if (qFast && !qFast->canUseInt4 && qFast->weight.get() != nullptr) {
                const size_t qBytes = static_cast<size_t>(qFast->weight.size());
                if (K <= 0 && N > 0 && (qBytes % static_cast<size_t>(N)) == 0) {
                    K = static_cast<int>(qBytes / static_cast<size_t>(N));
                }
                if (!qFast->asymmetric && K > 0 && (K % 128) == 0 &&
                    qBytes >= static_cast<size_t>(N) * static_cast<size_t>(K) && qFast->alphaSize == N) {
                    const uint16_t* candAlphaH = (qFast->alphaIsFp16 && qFast->alphaHalf.get() && !qFast->alpha.get())
                                                     ? reinterpret_cast<const uint16_t*>(qFast->alphaHalf.get())
                                                     : nullptr;
                    const float* candAlpha = candAlphaH ? nullptr : qFast->getAlphaFloat();
                    if (candAlpha || candAlphaH) {
                        quanCommon = std::move(qFast);
                        directSymInt8 = quanCommon->weight.get();
                        directAlpha = candAlpha;
                        directAlphaH = candAlphaH;
                        isNativeInt8 = true;
                    }
                }
            }
            if (!directInt4 && !directSymInt8) {
                if (N > 32768) {
                    MNN_PRINT("[MNN_CANN_VM] lm_head N=%d K=%d skipped (non-INT4)\n", N, K);
                    return nullptr;
                }
                quanCommon = ConvolutionCommon::load(op, backend, true /*forceFloat*/);
                if (!quanCommon || !quanCommon->weightFloat.get()) {
                    return nullptr;
                }
                weightFloat = quanCommon->weightFloat.get();
                const int weightSize = quanCommon->weightFloat.size();
                if (K <= 0 && N > 0 && (weightSize % N) == 0) {
                    K = weightSize / N;
                }
                if (weightSize < N * K) {
                    return nullptr;
                }
            } else if ((directInt4 || directSymInt8) && !directAlpha && !directAlphaH) {
                return nullptr;
            }
        } else if (conv2d->weight() != nullptr && conv2d->weight()->size() > 0) {
            weightFloat = conv2d->weight()->data();
            const int weightSize = static_cast<int>(conv2d->weight()->size());
            if (K <= 0 && N > 0 && (weightSize % N) == 0) {
                K = weightSize / N;
            }
            if (weightSize < N * K) {
                return nullptr;
            }
        } else if (loadExternalFloatConvWeight(op, conv2d, externalFloatWeight)) {
            weightFloat = externalFloatWeight.data();
            const int weightSize = static_cast<int>(externalFloatWeight.size());
            if (K <= 0 && N > 0 && (weightSize % N) == 0) {
                K = weightSize / N;
            }
            if (weightSize < N * K) {
                return nullptr;
            }
        } else {
            return nullptr;
        }

        if (K <= 0 || K > 16384 || (K % 64) != 0) {
            return nullptr;
        }

        // Load optional bias (inline or external[3]).
        std::vector<float> biasVec;
        bool hasNonZeroBias = false;
        if (!loadConvBiasVec(op, conv2d, N, biasVec, hasNonZeroBias)) {
            return nullptr;
        }

        const bool useW8A8 = (!smallUnalignedN) &&
                             backend->cannRuntime()->shouldUseW8A8(extPathStr, K, N, isNativeInt8, directAsymmetric);
        const bool useW4A8 = (!useW8A8) && (!smallUnalignedN) && backend->cannRuntime()->shouldUseW4A8(K, N);
        if (directSymInt8 && !useW8A8) {
            quanCommon = ConvolutionCommon::load(op, backend, true /*forceFloat*/);
            if (!quanCommon || !quanCommon->weightFloat.get() || quanCommon->weightFloat.size() < N * K) {
                return nullptr;
            }
            weightFloat = quanCommon->weightFloat.get();
            directSymInt8 = nullptr;
        }

        return buildPackedConvResource(backend->cannRuntime(), K, N, useW8A8, useW4A8, /*fuseSwiGLU=*/false, directInt4,
                                       directSymInt8, directAlpha, directAlphaH, directAsymmetric, directAlphaPerRow,
                                       weightFloat, biasVec.data(), hasNonZeroBias);
    });

    if (!cached) {
        return nullptr;
    }
    return new CANNConvolution(backend, std::static_pointer_cast<Resource>(cached));
}

CANNConvolution* CANNConvolution::createFusedGateUp(CANNExecutionBackend* backend, const Op* gateOp, const Op* upOp) {
    if (!backend || !gateOp || !upOp || gateOp->main_type() != OpParameter_Convolution2D ||
        upOp->main_type() != OpParameter_Convolution2D) {
        return nullptr;
    }
    const auto* conv0 = gateOp->main_as_Convolution2D();
    const auto* conv1 = upOp->main_as_Convolution2D();
    if (!conv0 || !conv0->common() || !conv1 || !conv1->common()) {
        return nullptr;
    }
    const auto* c0 = conv0->common();
    const auto* c1 = conv1->common();
    if (!isPurePointwise1x1(c0) || !isPurePointwise1x1(c1)) {
        return nullptr;
    }
    const int nHalf = c0->outputCount();
    // Fused SwiGLU device epilogues transfer outValid = nValid / 2 in 32-byte (16-FP16) DMA blocks.
    if (nHalf <= 0 || c1->outputCount() != nHalf || (nHalf % 16) != 0) {
        return nullptr;
    }
    const int N = nHalf * 2;
    if (N > 32768) {
        return nullptr;
    }

    const char* extPathStr = gateOp->externalPath() ? gateOp->externalPath()->c_str() : "";
    const char* extPath1 = upOp->externalPath() ? upOp->externalPath()->c_str() : "";
    if (std::strcmp(extPathStr, extPath1) != 0) {
        return nullptr;
    }
    const char* w8EnvStr = std::getenv("MNN_CANN_W8A8");
    const char* w4a8EnvStr = std::getenv("MNN_CANN_W4A8");
    std::string cacheKey;
    if (extPathStr[0] != '\0' && conv0->external() != nullptr && conv0->external()->size() > 1 &&
        conv0->external()->data()[1] > 0 && conv1->external() != nullptr && conv1->external()->size() > 1 &&
        conv1->external()->data()[1] > 0) {
        char metaBuf[224];
        std::snprintf(metaBuf, sizeof(metaBuf), ":%llu:%llu:%llu:%llu:%d:%d:%s:%s",
                      static_cast<unsigned long long>(conv0->external()->data()[0]),
                      static_cast<unsigned long long>(conv0->external()->data()[1]),
                      static_cast<unsigned long long>(conv1->external()->data()[0]),
                      static_cast<unsigned long long>(conv1->external()->data()[1]), N, c0->inputCount(),
                      w8EnvStr ? w8EnvStr : "auto", w4a8EnvStr ? w4a8EnvStr : "auto");
        cacheKey.reserve(9 + std::strlen(extPathStr) + std::strlen(metaBuf));
        cacheKey = "fused_gu:";
        cacheKey += extPathStr;
        cacheKey += metaBuf;
    }

    auto cached = backend->cannRuntime()->getOrCreateResource(cacheKey, [&]() -> std::shared_ptr<void> {
        int K = c0->inputCount();
        std::vector<uint8_t> interInt4;
        std::vector<int8_t> interSymInt8;
        std::vector<float> interAlpha;
        std::vector<uint16_t> interAlphaH;
        std::vector<float> interFloat;
        bool directAsymmetric = false;
        bool isNativeInt8 = false;
        int directAlphaPerRow = 0;

        if (conv0->quanParameter() != nullptr && conv1->quanParameter() != nullptr) {
            auto q0 = ConvolutionCommon::load(gateOp, backend, false /*forceFloat*/, true /*forceInt8*/);
            auto q1 = ConvolutionCommon::load(upOp, backend, false /*forceFloat*/, true /*forceInt8*/);
            if (q0 && q1 && q0->canUseInt4 && q1->canUseInt4 && q0->weight.get() && q1->weight.get() &&
                q0->asymmetric == q1->asymmetric && q0->alphaSize == q1->alphaSize) {
                const size_t qBytes0 = static_cast<size_t>(q0->weight.size());
                if (K <= 0 && ((qBytes0 * 2ULL) % static_cast<size_t>(nHalf)) == 0) {
                    K = static_cast<int>((qBytes0 * 2ULL) / static_cast<size_t>(nHalf));
                }
                const int kTiles = K / 64;
                const int alphaDenom = q0->asymmetric ? (2 * nHalf) : nHalf;
                const int alphaPerRow =
                    (alphaDenom > 0 && (q0->alphaSize % alphaDenom) == 0) ? (q0->alphaSize / alphaDenom) : 0;
                const size_t kHalfBytes = static_cast<size_t>(K) / 2ULL;
                if (K > 0 && (K % 64) == 0 && qBytes0 >= static_cast<size_t>(nHalf) * kHalfBytes &&
                    static_cast<size_t>(q1->weight.size()) >= static_cast<size_t>(nHalf) * kHalfBytes &&
                    alphaPerRow > 0 && (kTiles % alphaPerRow) == 0) {
                    directAsymmetric = q0->asymmetric;
                    directAlphaPerRow = alphaPerRow;
                    const size_t aStride = static_cast<size_t>(alphaPerRow) * (directAsymmetric ? 2ULL : 1ULL);
                    interInt4.resize(static_cast<size_t>(N) * kHalfBytes);
                    const auto* w0 = reinterpret_cast<const uint8_t*>(q0->weight.get());
                    const auto* w1 = reinterpret_cast<const uint8_t*>(q1->weight.get());
                    for (int r = 0; r < nHalf; ++r) {
                        std::memcpy(interInt4.data() + static_cast<size_t>(2 * r + 0) * kHalfBytes,
                                    w0 + static_cast<size_t>(r) * kHalfBytes, kHalfBytes);
                        std::memcpy(interInt4.data() + static_cast<size_t>(2 * r + 1) * kHalfBytes,
                                    w1 + static_cast<size_t>(r) * kHalfBytes, kHalfBytes);
                    }
                    const bool bothHalf = q0->alphaIsFp16 && q0->alphaHalf.get() && !q0->alpha.get() &&
                                          q1->alphaIsFp16 && q1->alphaHalf.get() && !q1->alpha.get();
                    if (bothHalf) {
                        interAlphaH.resize(static_cast<size_t>(N) * aStride);
                        const auto* ah0 = reinterpret_cast<const uint16_t*>(q0->alphaHalf.get());
                        const auto* ah1 = reinterpret_cast<const uint16_t*>(q1->alphaHalf.get());
                        for (int r = 0; r < nHalf; ++r) {
                            std::memcpy(interAlphaH.data() + static_cast<size_t>(2 * r + 0) * aStride,
                                        ah0 + static_cast<size_t>(r) * aStride, aStride * sizeof(uint16_t));
                            std::memcpy(interAlphaH.data() + static_cast<size_t>(2 * r + 1) * aStride,
                                        ah1 + static_cast<size_t>(r) * aStride, aStride * sizeof(uint16_t));
                        }
                    } else {
                        const float* af0 = q0->getAlphaFloat();
                        const float* af1 = q1->getAlphaFloat();
                        if (!af0 || !af1) {
                            return nullptr;
                        }
                        interAlpha.resize(static_cast<size_t>(N) * aStride);
                        for (int r = 0; r < nHalf; ++r) {
                            std::memcpy(interAlpha.data() + static_cast<size_t>(2 * r + 0) * aStride,
                                        af0 + static_cast<size_t>(r) * aStride, aStride * sizeof(float));
                            std::memcpy(interAlpha.data() + static_cast<size_t>(2 * r + 1) * aStride,
                                        af1 + static_cast<size_t>(r) * aStride, aStride * sizeof(float));
                        }
                    }
                }
            } else if (q0 && q1 && !q0->canUseInt4 && !q1->canUseInt4 && q0->weight.get() && q1->weight.get() &&
                       !q0->asymmetric && !q1->asymmetric && q0->alphaSize == nHalf && q1->alphaSize == nHalf) {
                const size_t qBytes0 = static_cast<size_t>(q0->weight.size());
                if (K <= 0 && (qBytes0 % static_cast<size_t>(nHalf)) == 0) {
                    K = static_cast<int>(qBytes0 / static_cast<size_t>(nHalf));
                }
                if (K > 0 && (K % 128) == 0 && qBytes0 >= static_cast<size_t>(nHalf) * static_cast<size_t>(K) &&
                    static_cast<size_t>(q1->weight.size()) >= static_cast<size_t>(nHalf) * static_cast<size_t>(K)) {
                    const float* af0 = q0->getAlphaFloat();
                    const float* af1 = q1->getAlphaFloat();
                    if (!af0 || !af1) {
                        return nullptr;
                    }
                    interSymInt8.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
                    const int8_t* w0 = q0->weight.get();
                    const int8_t* w1 = q1->weight.get();
                    for (int r = 0; r < nHalf; ++r) {
                        std::memcpy(interSymInt8.data() + static_cast<size_t>(2 * r + 0) * static_cast<size_t>(K),
                                    w0 + static_cast<size_t>(r) * static_cast<size_t>(K), static_cast<size_t>(K));
                        std::memcpy(interSymInt8.data() + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(K),
                                    w1 + static_cast<size_t>(r) * static_cast<size_t>(K), static_cast<size_t>(K));
                    }
                    interAlpha.resize(static_cast<size_t>(N));
                    for (int r = 0; r < nHalf; ++r) {
                        interAlpha[2 * r + 0] = af0[r];
                        interAlpha[2 * r + 1] = af1[r];
                    }
                    isNativeInt8 = true;
                }
            }
        }

        if (interInt4.empty() && interSymInt8.empty()) {
            auto f0 = ConvolutionCommon::load(gateOp, backend, true /*forceFloat*/);
            auto f1 = ConvolutionCommon::load(upOp, backend, true /*forceFloat*/);
            std::vector<float> extWf0, extWf1;
            const float* wf0 =
                (f0 && f0->weightFloat.get())
                    ? f0->weightFloat.get()
                    : ((conv0->weight() && conv0->weight()->size() > 0)
                           ? conv0->weight()->data()
                           : (loadExternalFloatConvWeight(gateOp, conv0, extWf0) ? extWf0.data() : nullptr));
            const float* wf1 =
                (f1 && f1->weightFloat.get())
                    ? f1->weightFloat.get()
                    : ((conv1->weight() && conv1->weight()->size() > 0)
                           ? conv1->weight()->data()
                           : (loadExternalFloatConvWeight(upOp, conv1, extWf1) ? extWf1.data() : nullptr));
            const int sz0 = (f0 && f0->weightFloat.get()) ? f0->weightFloat.size()
                                                          : ((conv0->weight() && conv0->weight()->size() > 0)
                                                                 ? static_cast<int>(conv0->weight()->size())
                                                                 : static_cast<int>(extWf0.size()));
            const int sz1 = (f1 && f1->weightFloat.get()) ? f1->weightFloat.size()
                                                          : ((conv1->weight() && conv1->weight()->size() > 0)
                                                                 ? static_cast<int>(conv1->weight()->size())
                                                                 : static_cast<int>(extWf1.size()));
            if (!wf0 || !wf1) {
                return nullptr;
            }
            if (K <= 0 && (sz0 % nHalf) == 0) {
                K = sz0 / nHalf;
            }
            if (K <= 0 || sz0 < nHalf * K || sz1 < nHalf * K) {
                return nullptr;
            }
            interFloat.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
            for (int r = 0; r < nHalf; ++r) {
                std::memcpy(interFloat.data() + static_cast<size_t>(2 * r + 0) * static_cast<size_t>(K),
                            wf0 + static_cast<size_t>(r) * static_cast<size_t>(K),
                            static_cast<size_t>(K) * sizeof(float));
                std::memcpy(interFloat.data() + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(K),
                            wf1 + static_cast<size_t>(r) * static_cast<size_t>(K),
                            static_cast<size_t>(K) * sizeof(float));
            }
        }

        if (K <= 0 || K > 16384 || (K % 64) != 0) {
            return nullptr;
        }

        std::vector<float> b0Vec, b1Vec;
        bool nz0 = false, nz1 = false;
        if (!loadConvBiasVec(gateOp, conv0, nHalf, b0Vec, nz0) || !loadConvBiasVec(upOp, conv1, nHalf, b1Vec, nz1)) {
            return nullptr;
        }
        const bool hasNonZeroBias = (nz0 || nz1);
        std::vector<float> biasVec(static_cast<size_t>(N), 0.0f);
        if (hasNonZeroBias) {
            for (int r = 0; r < nHalf; ++r) {
                biasVec[2 * r + 0] = b0Vec[r];
                biasVec[2 * r + 1] = b1Vec[r];
            }
        }

        const bool useW8A8 = backend->cannRuntime()->shouldUseW8A8(extPathStr, K, N, isNativeInt8, directAsymmetric);
        const bool useW4A8 = (!useW8A8) && backend->cannRuntime()->shouldUseW4A8(K, N, /*fuseSwiGLU=*/true);
        if (!interSymInt8.empty() && !useW8A8) {
            return nullptr;
        }

        return buildPackedConvResource(
            backend->cannRuntime(), K, N, useW8A8, useW4A8, /*fuseSwiGLU=*/true,
            interInt4.empty() ? nullptr : interInt4.data(), interSymInt8.empty() ? nullptr : interSymInt8.data(),
            interAlpha.empty() ? nullptr : interAlpha.data(), interAlphaH.empty() ? nullptr : interAlphaH.data(),
            directAsymmetric, directAlphaPerRow, interFloat.empty() ? nullptr : interFloat.data(), biasVec.data(),
            hasNonZeroBias);
    });

    if (!cached) {
        return nullptr;
    }
    return new CANNConvolution(backend, std::static_pointer_cast<Resource>(cached));
}

CANNConvolution::CANNConvolution(CANNExecutionBackend* backend, std::shared_ptr<Resource> res)
    : Execution(backend), mResource(std::move(res)) {}

bool CANNConvolution::onClone(Backend* bn, const Op* op, Execution** dst) {
    (void)op;
    if (!dst) {
        return true;
    }
    *dst = new CANNConvolution(static_cast<CANNExecutionBackend*>(bn), mResource);
    return true;
}

ErrorCode CANNConvolution::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (inputs.empty() || outputs.empty() || !inputs[0] || !outputs[0]) {
        return COMPUTE_SIZE_ERROR;
    }
    const int expectedOutCols = mResource->fuseSwiGLU ? (mResource->N / 2) : mResource->N;
    if (!isSupportedConvTensorLayout(inputs[0], outputs[0], mResource->K, expectedOutCols, /*allowUnshaped=*/false)) {
        return NOT_SUPPORT;
    }
    return NO_ERROR;
}

ErrorCode CANNConvolution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto* bn = static_cast<CANNExecutionBackend*>(backend());
    const int K = mResource->K;
    const int N = mResource->N;
    const size_t inElems = static_cast<size_t>(inputs[0]->elementSize());
    if (K <= 0 || inElems == 0 || (inElems % static_cast<size_t>(K)) != 0) {
        MNN_ERROR("[MNN_CANN_VM] Convolution shape mismatch: inElems=%zu K=%d N=%d\n", inElems, K, N);
        return COMPUTE_SIZE_ERROR;
    }
    const uint32_t M = static_cast<uint32_t>(inElems / static_cast<size_t>(K));
    const uint32_t vmHint =
        (M > 1U) ? static_cast<uint32_t>(CANNVmKind::PrefillCoreLlm) : static_cast<uint32_t>(CANNVmKind::Default);

    const uint32_t xBaseOff = CANNExecutionBackend::getOffset(inputs[0]);
    const uint32_t yBaseOff = CANNExecutionBackend::getOffset(outputs[0]);
    const int inBank = CANNExecutionBackend::getBankId(inputs[0]);
    const int outBank = CANNExecutionBackend::getBankId(outputs[0]);

    const uint32_t baseOpCode = mResource->isW8A8 ? kVmOpW8A8MatMul : kVmOpW4A16MatMul;

    if (mResource->chunks.size() == 1U || M == 1U) {
        const bool useW4A8Prefill = (M > 1U) && (!mResource->isW8A8) && (mResource->chunks.size() == 1U) &&
                                    (mResource->chunks[0].w8MetaOff > 0U);
        CANNMemSlice scratch;
        if (useW4A8Prefill) {
            scratch = bn->cannRuntime()->getMoeScratchSlice();
            if (!scratch.valid()) {
                return OUT_OF_MEMORY;
            }
        }
        const uint32_t outRowStride = static_cast<uint32_t>(mResource->fuseSwiGLU ? (N / 2) : N);
        const uint32_t maxMStep = mResource->isW8A8 ? ((K <= 1024) ? 256U : M) : (useW4A8Prefill ? M : 128U);
        for (uint32_t m0 = 0; m0 < M;) {
            const uint32_t rem = M - m0;
            const uint32_t mCur = (rem > maxMStep) ? ((rem == maxMStep + 1U) ? (maxMStep - 1U) : maxMStep) : rem;
            const uint32_t subXOff = xBaseOff + m0 * static_cast<uint32_t>(K) * sizeof(uint16_t);
            const uint32_t subYOff = yBaseOff + m0 * outRowStride * sizeof(uint16_t);
            m0 += mCur;
            for (const auto& ch : mResource->chunks) {
                const uint32_t outColStart = static_cast<uint32_t>(mResource->fuseSwiGLU ? (ch.nStart / 2) : ch.nStart);
                uint32_t opCode = baseOpCode;
                int32_t cmd[16] = {};
                cmd[1] = static_cast<int32_t>(mCur);
                cmd[2] = static_cast<int32_t>(K);
                cmd[3] = static_cast<int32_t>(ch.nCount);
                cmd[4] = static_cast<int32_t>(subXOff);
                cmd[5] = static_cast<int32_t>(ch.wOff);
                cmd[6] = static_cast<int32_t>(ch.sOff);
                cmd[7] = ch.bOff;
                cmd[8] = static_cast<int32_t>(subYOff + outColStart * sizeof(uint16_t));
                cmd[9] = ch.zOff;
                cmd[10] = mResource->fuseSwiGLU ? 1 : 0;

                if (useW4A8Prefill) {
                    opCode = kVmOpW4A8MatMul;
                    cmd[11] = static_cast<int32_t>(ch.w8MetaOff);
                    cmd[12] = static_cast<int32_t>(scratch.offset);
                    cmd[0] = static_cast<int32_t>(opCode);
                    const int banks[4] = {inBank, outBank, ch.slice.bankId, scratch.bankId};
                    ErrorCode rc = bn->pushCmd(inputs, outputs, banks, 4, cmd, vmHint);
                    if (rc != NO_ERROR) {
                        return rc;
                    }
                } else {
                    cmd[0] = static_cast<int32_t>(opCode);
                    const int banks[3] = {inBank, outBank, ch.slice.bankId};
                    ErrorCode rc = bn->pushCmd(inputs, outputs, banks, 3, cmd, vmHint);
                    if (rc != NO_ERROR) {
                        return rc;
                    }
                }
            }
        }
        return NO_ERROR;
    }

    // Rare fallback: multi-chunk projection with M > 1 (e.g. all_logits=true on lm_head).
    // Dispatch row-by-row on NPU Prefill VM so every chunk lands at exact output stride N.
    const uint32_t outRowStride = static_cast<uint32_t>(mResource->fuseSwiGLU ? (N / 2) : N);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t rowXOff = xBaseOff + m * static_cast<uint32_t>(K) * sizeof(uint16_t);
        const uint32_t rowYOff = yBaseOff + m * outRowStride * sizeof(uint16_t);
        for (const auto& ch : mResource->chunks) {
            const uint32_t outColStart = static_cast<uint32_t>(mResource->fuseSwiGLU ? (ch.nStart / 2) : ch.nStart);
            int32_t cmd[16] = {};
            cmd[0] = static_cast<int32_t>(baseOpCode);
            cmd[1] = 1;
            cmd[2] = static_cast<int32_t>(K);
            cmd[3] = static_cast<int32_t>(ch.nCount);
            cmd[4] = static_cast<int32_t>(rowXOff);
            cmd[5] = static_cast<int32_t>(ch.wOff);
            cmd[6] = static_cast<int32_t>(ch.sOff);
            cmd[7] = ch.bOff;
            cmd[8] = static_cast<int32_t>(rowYOff + outColStart * sizeof(uint16_t));
            cmd[9] = ch.zOff;
            cmd[10] = mResource->fuseSwiGLU ? 1 : 0;

            const int banks[3] = {inBank, outBank, ch.slice.bankId};
            ErrorCode rc = bn->pushCmd(inputs, outputs, banks, 3, cmd, vmHint);
            if (rc != NO_ERROR) {
                return rc;
            }
        }
    }
    return NO_ERROR;
}

} // namespace CANN
} // namespace MNN
