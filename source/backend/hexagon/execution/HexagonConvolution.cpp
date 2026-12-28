//#define MNN_OPEN_TIME_TRACE
#include <MNN/AutoTime.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <functional>
#include <string>
#include "core/MNNFileUtils.h"
#include "HexagonConvolution.hpp"
#include "HexagonSharedGather.hpp"
#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "backend/hexagon/htp-ops-lib/include/dsp/ops.h"
#include "htp_command.h"
#ifdef MNN_USE_NEON
#include <arm_neon.h>
#endif
namespace MNN {
static_assert(sizeof(ConvolutionCommon::Im2ColParameter) == sizeof(Im2ColParameter), "Im2ColParameter layout mismatch");

static bool useW8A16GemvI8() {
    static const bool enabled = []() {
        const char* value = std::getenv("MNN_HEXAGON_W8A16_GEMV_I8");
        return value == nullptr || !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

static void setHexagonIm2ColParameter(ConvolutionCommon::Im2ColParameter& param,
                                      const Convolution2DCommon* convCommon,
                                      Tensor* input, Tensor* output, int padX, int padY, int pack) {
    param.dilateX = convCommon->dilateX();
    param.dilateY = convCommon->dilateY();
    param.strideX = convCommon->strideX();
    param.strideY = convCommon->strideY();
    param.icDiv4 = UP_DIV(input->channel(), pack);
    param.kernelX = convCommon->kernelX();
    param.kernelY = convCommon->kernelY();
    param.padX = padX;
    param.padY = padY;

    param.ih = input->height();
    param.iw = input->width();
    param.oh = output->height();
    param.ow = output->width();
    param.srcZStep = input->stride(1) * pack * input->batch();
    param.srcYStep = input->stride(2) * pack;
    param.packCUnit = pack;
    param.destICStride = input->height() * param.srcYStep;
    param.ic = input->channel();
    param.icup4 = input->channel();

    if (param.iw == 1 && param.ow == 1 && param.oh > 1 && param.kernelX == 1 && param.padX == 0) {
        const int inputHeight = param.ih;
        param.ow = param.oh;
        param.oh = 1;
        param.padX = param.padY;
        param.padY = 0;
        param.strideX = param.strideY;
        param.strideY = 1;
        param.iw = inputHeight;
        param.ih = 1;
        param.dilateX = param.dilateY;
        param.dilateY = 1;
        param.kernelX = param.kernelY;
        param.kernelY = 1;
    }
}

static bool hasNonZeroBias(const float* bias, int size) {
    if (bias == nullptr || size <= 0) {
        return false;
    }
    for (int i = 0; i < size; ++i) {
        if (bias[i] != 0.0f) {
            return true;
        }
    }
    return false;
}

struct HexagonTileShape {
    int mp;
    int np;
    HexagonTileShape(int m = 1, int n = 1) : mp(m), np(n) {}
};

enum class Q4ScaleMode {
    None,
    PerOutput,
    BlockSymmetric,
    BlockAsymmetric,
};

static HexagonTileShape chooseIm2ColTileShape(int totalMp, int totalNp, int KAlign, int availSize,
                                              bool useInt8Staging = false, int scaleBlockNum = 1,
                                              int scaleAsymmetric = 0) {
    if (totalMp <= 0 || totalNp <= 0 || KAlign <= 0 || availSize <= 0) {
        return {0, 0};
    }
    const int64_t bytesPerMp = (int64_t)64 * KAlign;
    // W8A16 stages the per-oy scale region of each oy-chunk into VTCM (fp16 64 +
    // int8 32 per KAligned unit), plus scaleBlockNum * scaleUnit * 2 scale bytes.
    const int scaleUnit = scaleAsymmetric ? 128 : (scaleBlockNum > 1 ? 64 : 0);
    const int64_t scaleBytesPerNp = (useInt8Staging && (scaleBlockNum > 1 || scaleAsymmetric))
                                        ? (int64_t)scaleBlockNum * scaleUnit * 2
                                        : 0;
    const int64_t bytesPerNp = useInt8Staging ? (int64_t)96 * KAlign + scaleBytesPerNp : (int64_t)64 * KAlign;
    if (bytesPerMp + bytesPerNp > availSize) {
        return {0, 0};
    }

    HexagonTileShape best{0, 0};
    int64_t bestCost = INT64_MAX;
    int bestChunkPairs = INT_MAX;
    int bestTileArea = 0;
    const int maxMp = std::min(totalMp, (int)((availSize - bytesPerNp) / bytesPerMp));
    for (int candMp = 1; candMp <= maxMp; ++candMp) {
        const int maxNp = std::min(totalNp, (int)((availSize - (int64_t)candMp * bytesPerMp) / bytesPerNp));
        for (int candNp = 1; candNp <= maxNp; ++candNp) {
            const int oxChunks = UP_DIV(totalMp, candMp);
            const int oyChunks = UP_DIV(totalNp, candNp);
            const int64_t activationOuterCost = (int64_t)totalMp + (int64_t)oxChunks * totalNp;
            const int64_t weightOuterCost = (int64_t)oyChunks * totalMp + (int64_t)totalNp;
            const int64_t cost = std::min(activationOuterCost, weightOuterCost);
            const int chunkPairs = oxChunks * oyChunks;
            const int tileArea = candMp * candNp;
            if (cost < bestCost ||
                (cost == bestCost && chunkPairs < bestChunkPairs) ||
                (cost == bestCost && chunkPairs == bestChunkPairs && tileArea > bestTileArea)) {
                bestCost = cost;
                bestChunkPairs = chunkPairs;
                bestTileArea = tileArea;
                best = {candMp, candNp};
            }
        }
    }
    return best;
}

static HexagonTileShape chooseQ4BlockPrefillTileShape(HexagonTileShape base, int totalMp, int totalNp,
                                                      int KAlign, int vtcmSize);
static int limitQ4BlockDecodeNp(int currentNp, int totalNp, int KAlign, int scaleBlockNum, bool asymmetric,
                                int vtcmSize);
static HexagonTileShape chooseQ4PerOutputPrefillTileShape(HexagonTileShape base, int totalMp, int totalNp,
                                                          int KAlign, int vtcmSize);

static HexagonTileShape chooseDirectTileShape(int totalMp, int totalNp, int KAlign, int availSize,
                                              int vtcmSize, Q4ScaleMode q4ScaleMode, int scaleBlockNum) {
    const bool useInt4 = q4ScaleMode != Q4ScaleMode::None;
    int maxSum = useInt4 ? availSize / (64 * KAlign + 64 + 16 * KAlign) : availSize / (64 * KAlign);
    maxSum = std::max(maxSum, 3); // at least 1 mp (takes 2) and 1 np (takes 1)

    HexagonTileShape tile;
    tile.mp = std::min(totalMp, std::max(1, maxSum / 3));
    const int remainSize = availSize - 64 * KAlign * 2 * tile.mp;
    int maxNp = useInt4 ? remainSize / (64 + 64 * KAlign + 16 * KAlign + 2048)
                        : remainSize / (64 * KAlign);
    tile.np = std::min(totalNp, std::max(1, maxNp));
    if (tile.np + 2 * tile.mp < maxSum && tile.mp < totalMp) {
        tile.mp = std::min(totalMp, (maxSum - tile.np) / 2);
    }
    if (q4ScaleMode == Q4ScaleMode::BlockSymmetric || q4ScaleMode == Q4ScaleMode::BlockAsymmetric) {
        // Both block modes now share the M=1 kernels, so they share the tiling too: asymmetric only
        // widens the packed-scale plane, which limitQ4BlockDecodeNp accounts for.
        if (totalMp > 1) {
            return chooseQ4BlockPrefillTileShape(tile, totalMp, totalNp, KAlign, vtcmSize);
        }
        tile.np = limitQ4BlockDecodeNp(tile.np, totalNp, KAlign, scaleBlockNum,
                                       q4ScaleMode == Q4ScaleMode::BlockAsymmetric, vtcmSize);
    } else if (q4ScaleMode == Q4ScaleMode::PerOutput && tile.np > 1 && (tile.np & 1)) {
        --tile.np;
    }
    if (q4ScaleMode == Q4ScaleMode::PerOutput) {
        if (totalMp > 1) {
            return chooseQ4PerOutputPrefillTileShape(tile, totalMp, totalNp, KAlign, vtcmSize);
        }
        const size_t safeVtcmSize = vtcmSize > 16 * 1024 ? (size_t)vtcmSize - 16 * 1024 : (size_t)vtcmSize;
        auto footprint = [&](int mp, int np, bool asyncOutputStore) {
            const int activationBuffers = mp >= totalMp ? 1 : 2;
            const int outputBuffers = asyncOutputStore ? ((np > 1 && (np & 1) == 0) ? 4 : 2) : 1;
            const int scaleBuffers = asyncOutputStore ? 2 : 1;
            return (size_t)np * 64 * KAlign +                  // fp16 weight
                   (size_t)np * 16 * KAlign +                  // int4 weight
                   (size_t)activationBuffers * mp * 64 * KAlign +
                   (size_t)outputBuffers * np * 1024 * sizeof(int16_t) +
                   (size_t)np * 256 +                          // hmx scales
                   (size_t)scaleBuffers * (np * 64 + 64);
        };
        while (tile.np > 1 && footprint(tile.mp, tile.np, true) > safeVtcmSize) {
            tile.np -= tile.np > 2 ? 2 : 1;
        }
    }
    return tile;
}

static HexagonTileShape chooseQ4PerOutputPrefillTileShape(HexagonTileShape base, int totalMp, int totalNp,
                                                          int KAlign, int vtcmSize) {
    const size_t safeVtcmSize = vtcmSize > 16 * 1024 ? (size_t)vtcmSize - 16 * 1024 : (size_t)vtcmSize;
    auto footprint = [&](int mp, int np) {
        const int activationBuffers = mp >= totalMp ? 1 : 2;
        const int outputBuffers = (np > 1 && (np & 1) == 0) ? 4 : 2;
        return (size_t)np * 64 * KAlign +                 // fp16 weight
               (size_t)np * 16 * KAlign +                 // int4 weight
               (size_t)activationBuffers * mp * 64 * KAlign +
               (size_t)outputBuffers * np * 1024 * sizeof(int16_t) +
               (size_t)np * 256 +                         // hmx scales
               (size_t)2 * (np * 64 + 64);                 // double-buffered output scales
    };

    HexagonTileShape best = base;
    int bestReuseActivation = best.mp >= totalMp ? 1 : 0;
    int64_t bestCost = INT64_MAX;
    int bestChunkPairs = INT_MAX;
    int bestTileArea = 0;
    for (int candMp = 1; candMp <= totalMp; ++candMp) {
        for (int candNp = 1; candNp <= totalNp; ++candNp) {
            if (candNp > 1 && (candNp & 1)) {
                continue;
            }
            if (footprint(candMp, candNp) > safeVtcmSize) {
                continue;
            }
            const int oxChunks = UP_DIV(totalMp, candMp);
            const int oyChunks = UP_DIV(totalNp, candNp);
            const int reuseActivation = candMp >= totalMp ? 1 : 0;
            const int64_t activationCost = reuseActivation ? totalMp : (int64_t)oyChunks * totalMp;
            const int64_t cost = activationCost * 8 + (int64_t)oxChunks * oyChunks;
            const int chunkPairs = oxChunks * oyChunks;
            const int tileArea = candMp * candNp;
            if (reuseActivation > bestReuseActivation ||
                (reuseActivation == bestReuseActivation &&
                 (cost < bestCost ||
                  (cost == bestCost && chunkPairs < bestChunkPairs) ||
                  (cost == bestCost && chunkPairs == bestChunkPairs && tileArea > bestTileArea)))) {
                bestReuseActivation = reuseActivation;
                bestCost = cost;
                bestChunkPairs = chunkPairs;
                bestTileArea = tileArea;
                best = {candMp, candNp};
            }
        }
    }
    return best;
}

static HexagonTileShape chooseQ4BlockPrefillTileShape(HexagonTileShape base, int totalMp, int totalNp,
                                                      int KAlign, int vtcmSize) {
    const size_t fixedBytes = 4 * 1024 + 256;
    const size_t safeVtcmSize = vtcmSize > (int)fixedBytes ? (size_t)vtcmSize - fixedBytes : 0;
    const size_t activationBytesPerMp = (size_t)64 * KAlign;
    const size_t bytesPerNp = (size_t)64 * KAlign + (size_t)16 * KAlign + 2048 + 384;

    HexagonTileShape best = base;
    int bestReuseActivation = best.mp >= totalMp ? 1 : 0;
    int64_t bestCost = INT64_MAX;
    int bestChunkPairs = INT_MAX;
    int bestTileArea = 0;
    for (int candMp = 1; candMp <= totalMp; ++candMp) {
        const int activationBuffers = candMp >= totalMp ? 1 : 2;
        const size_t activationBytes = (size_t)activationBuffers * candMp * activationBytesPerMp;
        if (activationBytes >= safeVtcmSize) {
            continue;
        }
        const int maxCandNp = std::min(totalNp, (int)((safeVtcmSize - activationBytes) / bytesPerNp));
        for (int candNp = 1; candNp <= maxCandNp; ++candNp) {
            const int oxChunks = UP_DIV(totalMp, candMp);
            const int oyChunks = UP_DIV(totalNp, candNp);
            const int reuseActivation = candMp >= totalMp ? 1 : 0;
            const int64_t activationCost = reuseActivation ? totalMp : (int64_t)oyChunks * totalMp;
            const int64_t cost = activationCost * 8 + (int64_t)oxChunks * oyChunks;
            const int chunkPairs = oxChunks * oyChunks;
            const int tileArea = candMp * candNp;
            if (reuseActivation > bestReuseActivation ||
                (reuseActivation == bestReuseActivation &&
                 (cost < bestCost ||
                  (cost == bestCost && chunkPairs < bestChunkPairs) ||
                  (cost == bestCost && chunkPairs == bestChunkPairs && tileArea > bestTileArea)))) {
                bestReuseActivation = reuseActivation;
                bestCost = cost;
                bestChunkPairs = chunkPairs;
                bestTileArea = tileArea;
                best = {candMp, candNp};
            }
        }
    }
    return best;
}

static int limitQ4BlockDecodeNp(int currentNp, int totalNp, int KAlign, int scaleBlockNum, bool asymmetric,
                                int vtcmSize) {
    const int scaleOutputPasses = UP_DIV(scaleBlockNum, 32);
    const int outputPartitions = scaleOutputPasses > 1 ? scaleOutputPasses : 1;
    const int scalePartitions = scaleOutputPasses > 1 ? 2 : 1;
    const size_t topReservedBytes = 16 * 1024;
    const size_t safeVtcmSize = vtcmSize > (int)topReservedBytes ? (size_t)vtcmSize - topReservedBytes : (size_t)vtcmSize;
    const size_t kp = UP_DIV(KAlign, 32);
    // + 2 x 2 KB: the DSP aligns its HMX output tile and scale block to 2 KB (matmul_q4block_fp16_mle32.c).
    const size_t fixedBytes = (size_t)64 * KAlign + kp * 128 + 256 + 2 * 2048;
    const size_t bytesPerNp = (size_t)64 * KAlign + (size_t)16 * KAlign + (size_t)outputPartitions * 2048 +
                              // Asymmetric packed scale entries carry a qbias next to every scale, so
                              // that plane is twice as wide on the DSP too. This must stay in lockstep
                              // with the vtcm_seq_alloc for vtcm_packed_scales in
                              // matmul_q4block_fp16_mle32.c, which does not bounds check.
                              (size_t)scalePartitions * 2048 * (asymmetric ? 2 : 1) + 128;
    if (safeVtcmSize <= fixedBytes || bytesPerNp == 0) {
        return currentNp;
    }
    int safeNp = (int)((safeVtcmSize - fixedBytes) / bytesPerNp);
    if (safeNp > 1 && (safeNp & 1)) {
        --safeNp;
    }
    return std::min(currentNp, std::min(totalNp, std::max(1, safeNp)));
}

#if defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
static inline void packHmxInt4TwoRows(const uint8_t* s0, const uint8_t* s1, uint32x4_t* out0, uint32x4_t* out1) {
    const uint16x8_t r0 = vreinterpretq_u16_u8(vld1q_u8(s0));
    const uint16x8_t r1 = vreinterpretq_u16_u8(vld1q_u8(s1));
    const uint8x16_t v01 = vreinterpretq_u8_u16(vuzp1q_u16(r0, r1));
    const uint8x16_t v23 = vreinterpretq_u8_u16(vuzp2q_u16(r0, r1));
    // Matches scalar: high nibbles of (b0,b1) paired with (b2,b3), then low nibbles of (b0,b1) with (b2,b3).
    const uint16x8_t hiComb = vreinterpretq_u16_u8(vsriq_n_u8(v23, v01, 4));
    const uint16x8_t loComb = vreinterpretq_u16_u8(vsliq_n_u8(v01, v23, 4));
    *out0 = vreinterpretq_u32_u16(vzip1q_u16(hiComb, loComb));
    *out1 = vreinterpretq_u32_u16(vzip2q_u16(hiComb, loComb));
}

static inline void storeHmxInt4Quad(uint8_t* dstChunk, int base, uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                    uint32x4_t r3) {
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    const uint8x16_t q0 = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint8x16_t q1 = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    const uint8x16_t q2 = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    const uint8x16_t q3 = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    vst1q_u8(dstChunk + 0 * 128 + base * 4, q0);
    vst1q_u8(dstChunk + 1 * 128 + base * 4, q1);
    vst1q_u8(dstChunk + 2 * 128 + base * 4, q2);
    vst1q_u8(dstChunk + 3 * 128 + base * 4, q3);
}
#endif

static bool reorderInt4WeightForHmx(uint8_t* dst, size_t dstBytes, const uint8_t* rawInt4Data,
                                    const float* rawAlphaData, int rawAlphaSize, int ic, int oc, int scaleBlockNum,
                                    bool scaleAsymmetric, void (*fp32tofp16)(const float*, int16_t*, size_t),
                                    const int16_t* rawAlphaHalf = nullptr, const HexagonRuntime* runtime = nullptr) {
    const int icP = UP_DIV(ic, 32);
    const int ocP = UP_DIV(oc, 32);
    const int icBytes = UP_DIV(ic, 2);
    const bool aligned = (ic % 32 == 0) && (oc % 32 == 0);
    uint8_t* dstWeight = dst;
    int16_t* dstScale = reinterpret_cast<int16_t*>(dst + (size_t)icP * ocP * 32 * 16);
    const int scaleBlocks = std::max(scaleBlockNum, 1);
    const bool dequantInWeight = scaleBlocks > 1;
    const int alphaUnit = scaleAsymmetric ? 2 : 1;
    const int scaleUnit = dequantInWeight ? (scaleAsymmetric ? 128 : 64) : 32;
    // The packed plane is emitted for asymmetric too, so the M=1 HMX kernel can serve both. Its
    // entries are the same width as the plain plane's (scaleUnit), i.e. 128 fp16 when asymmetric:
    // 64 lanes of paired scale followed by 64 lanes of paired qbias.
    const int packedScaleBlocks = dequantInWeight ? UP_DIV(scaleBlocks, 2) : 0;
    int16_t* dstPackedScale = dequantInWeight ? dstScale + (size_t)ocP * scaleBlocks * scaleUnit : nullptr;
    const size_t weightBytes = (size_t)icP * ocP * 32 * 16;
    const size_t scaleBytes = (size_t)ocP * scaleBlocks * scaleUnit * sizeof(int16_t);
    const size_t packedScaleBytes = (size_t)ocP * packedScaleBlocks * scaleUnit * sizeof(int16_t);
    const size_t neededBytes = weightBytes + scaleBytes + packedScaleBytes;
    const bool hasAlpha = (rawAlphaHalf != nullptr || rawAlphaData != nullptr);

    if (neededBytes > dstBytes || (hasAlpha && rawAlphaSize < oc * scaleBlocks * alphaUnit)) {
        MNN_PRINT("[MNN::Hexagon][int4] invalid q4block reorder bounds: ic=%d oc=%d icP=%d ocP=%d scaleBlocks=%d alpha=%d need=%zu dst=%zu weight=%zu scale=%zu packed=%zu\n",
                  ic, oc, icP, ocP, scaleBlocks, rawAlphaSize, neededBytes, dstBytes, weightBytes, scaleBytes, packedScaleBytes);
        return false;
    }
    if (!aligned) {
        ::memset(dst, 0, neededBytes);
    }

    auto packRowRange = [&](int yBegin, int yEnd) {
        alignas(128) uint8_t local[32 * 32];
#if !(defined(MNN_USE_NEON) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
        alignas(128) uint8_t shuffled[32 * 32];
#endif
        for (int y = yBegin; y < yEnd; ++y) {
            const int yCount = std::min(32, oc - y * 32);
            for (int x = 0; x < icP; ++x) {
                const int xCount = std::min(16, icBytes - x * 16);
                uint8_t* dstChunk = dstWeight + (size_t)(y * icP + x) * 32 * 16;
#if defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
                if (yCount == 32 && xCount == 16) {
                    const uint8_t* srcTile = rawInt4Data + (size_t)(y * 32) * icBytes + (size_t)x * 16;
                    for (int base = 0; base < 32; base += 4) {
                        const uint8_t* s = srcTile + (size_t)base * icBytes;
                        uint32x4_t o0, o1, o2, o3;
                        packHmxInt4TwoRows(s + (size_t)0 * icBytes, s + (size_t)1 * icBytes, &o0, &o1);
                        packHmxInt4TwoRows(s + (size_t)2 * icBytes, s + (size_t)3 * icBytes, &o2, &o3);
                        storeHmxInt4Quad(dstChunk, base, o0, o1, o2, o3);
                    }
                    continue;
                }
#endif
                if (!aligned) {
                    ::memset(local, 8, sizeof(local));
                }
                for (int yi = 0; yi < yCount; ++yi) {
                    const uint8_t* src = rawInt4Data + (size_t)(y * 32 + yi) * icBytes + x * 16;
                    for (int xi = 0; xi < xCount; ++xi) {
                        const uint8_t val = src[xi];
                        local[2 * xi * 32 + 2 * yi] = val >> 4;
                        local[2 * xi * 32 + 2 * yi + 1] = val & 0x0f;
                    }
                }

#if defined(MNN_USE_NEON) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                for (int q = 0; q < 4; ++q) {
                    const uint8_t* lowSrc = local + q * 256;
                    const uint8_t* highSrc = lowSrc + 128;
                    uint8_t* dstQ = dstChunk + q * 128;
                    for (int i = 0; i < 64; i += 16) {
                        const uint8x16_t low0 = vld1q_u8(lowSrc + i);
                        const uint8x16_t low1 = vld1q_u8(lowSrc + 64 + i);
                        const uint8x16_t high0 = vld1q_u8(highSrc + i);
                        const uint8x16_t high1 = vld1q_u8(highSrc + 64 + i);
                        const uint8x16x2_t lowZip = vzipq_u8(low0, low1);
                        const uint8x16x2_t highZip = vzipq_u8(high0, high1);
                        vst1q_u8(dstQ + 2 * i, vorrq_u8(lowZip.val[0], vshlq_n_u8(highZip.val[0], 4)));
                        vst1q_u8(dstQ + 2 * i + 16, vorrq_u8(lowZip.val[1], vshlq_n_u8(highZip.val[1], 4)));
                    }
                }
#else
                for (int q = 0; q < 8; ++q) {
                    const uint8_t* src = local + q * 128;
                    uint8_t* dstShuf = shuffled + q * 128;
                    for (int i = 0; i < 64; ++i) {
                        dstShuf[2 * i] = src[i];
                        dstShuf[2 * i + 1] = src[64 + i];
                    }
                }

                for (int q = 0; q < 4; ++q) {
                    const uint8_t* low = shuffled + q * 256;
                    const uint8_t* high = low + 128;
                    for (int i = 0; i < 128; ++i) {
                        dstChunk[q * 128 + i] = (low[i] & 0x0f) | ((high[i] & 0x0f) << 4);
                    }
                }
#endif
            }
        }
    };

    if (runtime != nullptr && weightBytes >= 4 * 1024 * 1024 && ocP >= 32) {
        const int chunk = std::max(4, ocP / 16);
        runtime->parallelFor(ocP, chunk, packRowRange, 4);
    } else {
        packRowRange(0, ocP);
    }

    if (hasAlpha && oc > 0 && !dequantInWeight) {
        if (rawAlphaHalf != nullptr) {
            ::memcpy(dstScale, rawAlphaHalf, (size_t)oc * sizeof(int16_t));
        } else {
            fp32tofp16(rawAlphaData, dstScale, oc);
        }
        if ((ocP * 32) > oc) {
            ::memset(dstScale + oc, 0, (size_t)(ocP * 32 - oc) * sizeof(int16_t));
        }
    } else if (hasAlpha && oc > 0) {
        const int blockUnit = 64;
        const size_t tileElems = (size_t)scaleBlocks * scaleUnit;
        const size_t packedTileElems = (size_t)packedScaleBlocks * scaleUnit;
        // Build both plain and packed fp16 scale tiles in cached RAM before sequential memcpy to
        // uncached rpcmem (avoids reading back from RPCMEM_FLAG_UNCACHED when packing pairs).
        std::vector<int16_t> fp16Tile(tileElems);
        std::vector<int16_t> packedTile(packedTileElems);
        std::vector<float> scaleTile(rawAlphaHalf != nullptr ? 0 : tileElems);
        for (int y = 0; y < ocP; ++y) {
            if (rawAlphaHalf != nullptr) {
                for (int k = 0; k < scaleBlocks; ++k) {
                    int16_t* dstHalf = fp16Tile.data() + (size_t)k * scaleUnit;
                    for (int yi = 0; yi < 32; ++yi) {
                        const int o = y * 32 + yi;
                        int16_t scale = 0;
                        int16_t offset = 0;
                        if (o < oc) {
                            const size_t scaleIndex = (size_t)o * scaleBlocks + k;
                            if (scaleAsymmetric) {
                                offset = rawAlphaHalf[2 * scaleIndex];
                                scale = rawAlphaHalf[2 * scaleIndex + 1];
                            } else {
                                scale = rawAlphaHalf[scaleIndex];
                            }
                        }
                        dstHalf[2 * yi] = scale;
                        dstHalf[2 * yi + 1] = scale;
                        if (scaleAsymmetric) {
                            dstHalf[blockUnit + 2 * yi] = offset;
                            dstHalf[blockUnit + 2 * yi + 1] = offset;
                        }
                    }
                }
            } else {
                for (int k = 0; k < scaleBlocks; ++k) {
                    float* dstFloat = scaleTile.data() + (size_t)k * scaleUnit;
                    for (int yi = 0; yi < 32; ++yi) {
                        const int o = y * 32 + yi;
                        float scale = 0.0f;
                        float offset = 0.0f;
                        if (o < oc) {
                            const size_t scaleIndex = (size_t)o * scaleBlocks + k;
                            if (scaleAsymmetric) {
                                offset = rawAlphaData[2 * scaleIndex];
                                scale = rawAlphaData[2 * scaleIndex + 1];
                            } else {
                                scale = rawAlphaData[scaleIndex];
                            }
                        }
                        dstFloat[2 * yi] = scale;
                        dstFloat[2 * yi + 1] = scale;
                        if (scaleAsymmetric) {
                            dstFloat[blockUnit + 2 * yi] = offset;
                            dstFloat[blockUnit + 2 * yi + 1] = offset;
                        }
                    }
                }
                fp32tofp16(scaleTile.data(), fp16Tile.data(), tileElems);
            }
            ::memcpy(dstScale + (size_t)y * tileElems, fp16Tile.data(), tileElems * sizeof(int16_t));
            // Packed plane (M=1 HMX kernel): block k lands in even lanes, block k+1 in odd lanes,
            // matching how prepare_q4block_m1_scale_rows_cached splits a block pair across the
            // halves of a 32-bit lane. qbias repeats that pairing in the second half of the entry.
            // An odd tail leaves its partner at 0, which the activation-sum builder mirrors.
            for (int k = 0; k < scaleBlocks; k += 2) {
                int16_t* dstInt = packedTile.data() + (size_t)(k / 2) * scaleUnit;
                const int16_t* entry0 = fp16Tile.data() + (size_t)k * scaleUnit;
                const int16_t* entry1 = k + 1 < scaleBlocks ? fp16Tile.data() + (size_t)(k + 1) * scaleUnit : nullptr;
                for (int yi = 0; yi < 32; ++yi) {
                    dstInt[2 * yi] = entry0[2 * yi];
                    dstInt[2 * yi + 1] = entry1 ? entry1[2 * yi] : 0;
                    if (scaleAsymmetric) {
                        dstInt[blockUnit + 2 * yi] = entry0[blockUnit + 2 * yi];
                        dstInt[blockUnit + 2 * yi + 1] = entry1 ? entry1[blockUnit + 2 * yi] : 0;
                    }
                }
            }
            ::memcpy(dstPackedScale + (size_t)y * packedTileElems, packedTile.data(),
                     packedTileElems * sizeof(int16_t));
        }
    } else if ((ocP * 32) > oc) {
        ::memset(dstScale + oc, 0, (size_t)(ocP * 32 - oc) * sizeof(int16_t));
    }
    return true;
}

static bool reorderInt8SymWeightForHmx(uint8_t* dst, size_t dstBytes, const int8_t* rawInt8Data,
                                       const float* rawAlphaData, int rawAlphaSize, int ic, int oc, int kernelX,
                                       int kernelY, int scaleBlockNum, bool scaleAsymmetric,
                                       void (*fp32tofp16)(const float*, int16_t*, size_t),
                                       const HexagonRuntime* runtime = nullptr) {
    constexpr int icPack = 32;
    constexpr int ocPack = 32;
    const int icP = UP_DIV(ic, icPack);
    const int ocP = UP_DIV(oc, ocPack);
    const int kp = kernelY * kernelX * icP;
    constexpr int packs = icPack * ocPack;
    const size_t weightBytes = (size_t)ocP * kp * packs;
    const int scaleBlocks = std::max(scaleBlockNum, 1);
    const int alphaUnit = scaleAsymmetric ? 2 : 1;
    const int scaleUnit = scaleAsymmetric ? 128 : (scaleBlocks > 1 ? 64 : 32);
    const size_t scaleBytes = (size_t)ocP * scaleBlocks * scaleUnit * sizeof(int16_t);
    const size_t neededBytes = weightBytes + scaleBytes;
    if (dst == nullptr || rawInt8Data == nullptr || rawAlphaData == nullptr ||
        rawAlphaSize < oc * scaleBlocks * alphaUnit || neededBytes > dstBytes) {
        MNN_PRINT("[MNN::Hexagon][int8] invalid w8 reorder bounds: ic=%d oc=%d alpha=%d need=%zu dst=%zu\n",
                  ic, oc, rawAlphaSize, neededBytes, dstBytes);
        return false;
    }
    const bool aligned = (ic % icPack == 0) && (oc % ocPack == 0);
    int8_t* dstWeight = reinterpret_cast<int8_t*>(dst);
    int16_t* dstScale = reinterpret_cast<int16_t*>(dst + weightBytes);
    if (scaleBlocks == 1 && !scaleAsymmetric) {
        fp32tofp16(rawAlphaData, dstScale, oc);
        if (ocP * ocPack > oc) {
            ::memset(dstScale + oc, 0, (size_t)(ocP * ocPack - oc) * sizeof(int16_t));
        }
    } else {
        std::vector<float> scaleTile((size_t)scaleBlocks * scaleUnit);
        for (int oz = 0; oz < ocP; ++oz) {
            for (int block = 0; block < scaleBlocks; ++block) {
                float* dstBlock = scaleTile.data() + (size_t)block * scaleUnit;
                for (int oy = 0; oy < ocPack; ++oy) {
                    const int o = oz * ocPack + oy;
                    float scale = 0.0f;
                    float offset = 0.0f;
                    if (o < oc) {
                        const size_t scaleIndex = (size_t)o * scaleBlocks + block;
                        if (scaleAsymmetric) {
                            offset = rawAlphaData[2 * scaleIndex];
                            scale = rawAlphaData[2 * scaleIndex + 1];
                        } else {
                            scale = rawAlphaData[scaleIndex];
                        }
                    }
                    dstBlock[2 * oy] = scale;
                    dstBlock[2 * oy + 1] = scale;
                    if (scaleAsymmetric) {
                        dstBlock[64 + 2 * oy] = offset;
                        dstBlock[64 + 2 * oy + 1] = offset;
                    }
                }
            }
            fp32tofp16(scaleTile.data(), dstScale + (size_t)oz * scaleBlocks * scaleUnit,
                       (size_t)scaleBlocks * scaleUnit);
        }
    }

    auto packRowRange = [&](int ozBegin, int ozEnd) {
        alignas(64) int8_t tile[packs];
        for (int oz = ozBegin; oz < ozEnd; ++oz) {
            const int oBase = oz * ocPack;
            const int oCount = std::min(ocPack, oc - oBase);
            for (int kk = 0; kk < kp; ++kk) {
                const int kernelIndex = kk / icP;
                const int iz = kk % icP;
                const int ky = kernelIndex / kernelX;
                const int kx = kernelIndex % kernelX;
                const int iBase = iz * icPack;
                const int iCount = std::min(icPack, ic - iBase);
                const size_t blockBase = ((size_t)oz * kp + kk) * packs;
                if (!aligned && (oCount < ocPack || iCount < icPack)) {
                    ::memset(tile, 0, sizeof(tile));
                }
                if (kernelX == 1 && kernelY == 1) {
                    for (int oy = 0; oy < oCount; ++oy) {
                        const int8_t* srcRow = rawInt8Data + (size_t)(oBase + oy) * ic + iBase;
                        int ix = 0;
                        for (; ix + 3 < iCount; ix += 4) {
                            int8_t* dst4 = tile + (size_t)(ix >> 2) * 128 + oy * 4;
                            dst4[0] = srcRow[ix + 0];
                            dst4[1] = srcRow[ix + 2];
                            dst4[2] = srcRow[ix + 1];
                            dst4[3] = srcRow[ix + 3];
                        }
                        for (; ix < iCount; ++ix) {
                            const int ixPair = ix / 2;
                            const int ixRem = ix & 1;
                            const int lane = oy * 2 + ixRem;
                            tile[(size_t)(ixPair / 2) * 128 + lane * 2 + (ixPair & 1)] = srcRow[ix];
                        }
                    }
                } else {
                    for (int oy = 0; oy < oCount; ++oy) {
                        const int o = oBase + oy;
                        for (int ix = 0; ix < iCount; ++ix) {
                            const int i = iBase + ix;
                            const size_t srcIndex = (((size_t)o * ic + i) * kernelY + ky) * kernelX + kx;
                            const int ixPair = ix / 2;
                            const int ixRem = ix & 1;
                            const int lane = oy * 2 + ixRem;
                            tile[(size_t)(ixPair / 2) * 128 + lane * 2 + (ixPair & 1)] = rawInt8Data[srcIndex];
                        }
                    }
                }
                ::memcpy(dstWeight + blockBase, tile, sizeof(tile));
            }
        }
    };

    if (runtime != nullptr && weightBytes >= 4 * 1024 * 1024 && ocP >= 32) {
        const int chunk = std::max(4, ocP / 16);
        runtime->parallelFor(ocP, chunk, packRowRange, 4);
    } else {
        packRowRange(0, ocP);
    }
    return true;
}

#if defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
static inline uint16x8_t loadNibbleSwapped16(const uint8_t* ptr) {
    const uint8x16_t raw = vld1q_u8(ptr);
    const uint8x16_t swapped = vsriq_n_u8(vshlq_n_u8(raw, 4), raw, 4);
    return vreinterpretq_u16_u8(swapped);
}

static inline void transpose8x8U16(uint16x8_t r0, uint16x8_t r1, uint16x8_t r2, uint16x8_t r3, uint16x8_t r4,
                                   uint16x8_t r5, uint16x8_t r6, uint16x8_t r7, uint16x8_t* c0, uint16x8_t* c1,
                                   uint16x8_t* c2, uint16x8_t* c3, uint16x8_t* c4, uint16x8_t* c5, uint16x8_t* c6,
                                   uint16x8_t* c7) {
    const uint16x8x2_t t0 = vtrnq_u16(r0, r1);
    const uint16x8x2_t t1 = vtrnq_u16(r2, r3);
    const uint16x8x2_t t2 = vtrnq_u16(r4, r5);
    const uint16x8x2_t t3 = vtrnq_u16(r6, r7);
    const uint32x4x2_t u0 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[0]), vreinterpretq_u32_u16(t1.val[0]));
    const uint32x4x2_t u1 = vtrnq_u32(vreinterpretq_u32_u16(t0.val[1]), vreinterpretq_u32_u16(t1.val[1]));
    const uint32x4x2_t u2 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[0]), vreinterpretq_u32_u16(t3.val[0]));
    const uint32x4x2_t u3 = vtrnq_u32(vreinterpretq_u32_u16(t2.val[1]), vreinterpretq_u32_u16(t3.val[1]));
    const uint64x2_t a0 = vreinterpretq_u64_u32(u0.val[0]);
    const uint64x2_t a1 = vreinterpretq_u64_u32(u1.val[0]);
    const uint64x2_t a2 = vreinterpretq_u64_u32(u0.val[1]);
    const uint64x2_t a3 = vreinterpretq_u64_u32(u1.val[1]);
    const uint64x2_t b0 = vreinterpretq_u64_u32(u2.val[0]);
    const uint64x2_t b1 = vreinterpretq_u64_u32(u3.val[0]);
    const uint64x2_t b2 = vreinterpretq_u64_u32(u2.val[1]);
    const uint64x2_t b3 = vreinterpretq_u64_u32(u3.val[1]);
    *c0 = vreinterpretq_u16_u64(vcombine_u64(vget_low_u64(a0), vget_low_u64(b0)));
    *c1 = vreinterpretq_u16_u64(vcombine_u64(vget_low_u64(a1), vget_low_u64(b1)));
    *c2 = vreinterpretq_u16_u64(vcombine_u64(vget_low_u64(a2), vget_low_u64(b2)));
    *c3 = vreinterpretq_u16_u64(vcombine_u64(vget_low_u64(a3), vget_low_u64(b3)));
    *c4 = vreinterpretq_u16_u64(vcombine_u64(vget_high_u64(a0), vget_high_u64(b0)));
    *c5 = vreinterpretq_u16_u64(vcombine_u64(vget_high_u64(a1), vget_high_u64(b1)));
    *c6 = vreinterpretq_u16_u64(vcombine_u64(vget_high_u64(a2), vget_high_u64(b2)));
    *c7 = vreinterpretq_u16_u64(vcombine_u64(vget_high_u64(a3), vget_high_u64(b3)));
}
#endif

static bool reorderInt4WeightForVrmpyGemv(uint8_t* dst, size_t dstBytes, const uint8_t* rawInt4Data,
                                          const float* rawAlphaData, int ic, int oc, int nblk, bool asymmetric,
                                          const HexagonRuntime* runtime = nullptr,
                                          const int16_t* rawAlphaHalf = nullptr) {
    if (dst == nullptr || rawInt4Data == nullptr || ic <= 0 || oc <= 0 || (ic % 32) != 0 || nblk <= 0 ||
        (rawAlphaData == nullptr && (!asymmetric || rawAlphaHalf == nullptr))) {
        return false;
    }
    // oc is padded to whole 32-channel tiles: the pad channels get zero-point weights and zero scale / qbias,
    // so they compute 0 (the packed output already has room for them).
    const int icP = ic / 32;
    const int ocP = UP_DIV(oc, 32);
    const int icBytes = UP_DIV(ic, 2);
    const int alphaUnit = asymmetric ? 2 : 1;
    // Scale entry per (oc-tile, block) is 128 B: 32 fp32 scale, or when asymmetric 32 fp16 (scale, qbias)
    // pairs (half the DDR traffic of fp32 scale + qbias; see vrmpy_to_hmx.h).
    const size_t weightBytes = (size_t)icP * ocP * 512;
    const size_t scaleBytes = (size_t)ocP * nblk * 128;
    if (weightBytes + scaleBytes > dstBytes) {
        return false;
    }
    uint8_t* dstWeight = dst;
    float* dstScale = reinterpret_cast<float*>(dst + weightBytes);
#if !(defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__))
    auto rawNibble = [&](int o, int k) -> uint8_t {
        const uint8_t byte = rawInt4Data[(size_t)o * icBytes + (k >> 1)];
        return (k & 1) ? (byte & 0x0f) : (uint8_t)(byte >> 4);
    };
#endif
    auto packRowRange = [&](int yBegin, int yEnd) {
        for (int y = yBegin; y < yEnd; ++y) {
            const int oTileBase = y * 32;
#if defined(MNN_USE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
            const bool fullTile = (oTileBase + 32 <= oc);
            for (int x = 0; x < icP; ++x) {
                uint16_t* tile16 = reinterpret_cast<uint16_t*>(dstWeight + (size_t)(y * icP + x) * 512);
                if (fullTile) {
                    const uint8_t* srcTile = rawInt4Data + (size_t)oTileBase * icBytes + (size_t)x * 16;
                    for (int base = 0; base < 32; base += 8) {
                        const uint8_t* s = srcTile + (size_t)base * icBytes;
                        const uint16x8_t r0 = loadNibbleSwapped16(s + (size_t)0 * icBytes);
                        const uint16x8_t r1 = loadNibbleSwapped16(s + (size_t)1 * icBytes);
                        const uint16x8_t r2 = loadNibbleSwapped16(s + (size_t)2 * icBytes);
                        const uint16x8_t r3 = loadNibbleSwapped16(s + (size_t)3 * icBytes);
                        const uint16x8_t r4 = loadNibbleSwapped16(s + (size_t)4 * icBytes);
                        const uint16x8_t r5 = loadNibbleSwapped16(s + (size_t)5 * icBytes);
                        const uint16x8_t r6 = loadNibbleSwapped16(s + (size_t)6 * icBytes);
                        const uint16x8_t r7 = loadNibbleSwapped16(s + (size_t)7 * icBytes);
                        uint16x8_t c0, c1, c2, c3, c4, c5, c6, c7;
                        transpose8x8U16(r0, r1, r2, r3, r4, r5, r6, r7, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7);
                        vst1q_u16(tile16 + 0 * 32 + base, c0);
                        vst1q_u16(tile16 + 1 * 32 + base, c1);
                        vst1q_u16(tile16 + 2 * 32 + base, c2);
                        vst1q_u16(tile16 + 3 * 32 + base, c3);
                        vst1q_u16(tile16 + 4 * 32 + base, c4);
                        vst1q_u16(tile16 + 5 * 32 + base, c5);
                        vst1q_u16(tile16 + 6 * 32 + base, c6);
                        vst1q_u16(tile16 + 7 * 32 + base, c7);
                    }
                } else {
                    const uint16x8_t pad = vdupq_n_u16(0x8888);
                    for (int base = 0; base < 32; base += 8) {
                        uint16x8_t r[8];
                        for (int i = 0; i < 8; ++i) {
                            const int o = oTileBase + base + i;
                            r[i] =
                                o < oc ? loadNibbleSwapped16(rawInt4Data + (size_t)o * icBytes + (size_t)x * 16) : pad;
                        }
                        uint16x8_t c0, c1, c2, c3, c4, c5, c6, c7;
                        transpose8x8U16(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], &c0, &c1, &c2, &c3, &c4, &c5,
                                        &c6, &c7);
                        vst1q_u16(tile16 + 0 * 32 + base, c0);
                        vst1q_u16(tile16 + 1 * 32 + base, c1);
                        vst1q_u16(tile16 + 2 * 32 + base, c2);
                        vst1q_u16(tile16 + 3 * 32 + base, c3);
                        vst1q_u16(tile16 + 4 * 32 + base, c4);
                        vst1q_u16(tile16 + 5 * 32 + base, c5);
                        vst1q_u16(tile16 + 6 * 32 + base, c6);
                        vst1q_u16(tile16 + 7 * 32 + base, c7);
                    }
                }
            }
#else
            for (int x = 0; x < icP; ++x) {
                uint8_t* tile = dstWeight + (size_t)(y * icP + x) * 512;
                for (int ocIn = 0; ocIn < 32; ++ocIn) {
                    const int o = oTileBase + ocIn;
                    for (int g = 0; g < 8; ++g) {
                        for (int p = 0; p < 2; ++p) {
                            const int kLo = x * 32 + 4 * g + 2 * p;
                            const int kHi = kLo + 1;
                            tile[g * 64 + ocIn * 2 + p] =
                                o < oc ? (uint8_t)(rawNibble(o, kLo) | (rawNibble(o, kHi) << 4)) : (uint8_t)0x88;
                        }
                    }
                }
            }
#endif
            for (int b = 0; b < nblk; ++b) {
                float* entry = dstScale + ((size_t)y * nblk + b) * 32;
                if (asymmetric && rawAlphaHalf != nullptr) {
                    int16_t pairs16[64];
                    for (int ocIn = 0; ocIn < 32; ++ocIn) {
                        const int o = oTileBase + ocIn;
                        const size_t src = ((size_t)o * nblk + b) * alphaUnit;
                        pairs16[2 * ocIn] = o < oc ? rawAlphaHalf[src + 1] : 0;
                        pairs16[2 * ocIn + 1] = o < oc ? rawAlphaHalf[src] : 0;
                    }
                    ::memcpy(entry, pairs16, sizeof(pairs16));
                } else {
                    float pairs[64];
                    for (int ocIn = 0; ocIn < 32; ++ocIn) {
                        const int o = oTileBase + ocIn;
                        const size_t src = ((size_t)o * nblk + b) * alphaUnit;
                        const float scale = o >= oc ? 0.0f : (asymmetric ? rawAlphaData[src + 1] : rawAlphaData[src]);
                        if (asymmetric) {
                            pairs[2 * ocIn] = scale;
                            pairs[2 * ocIn + 1] = o < oc ? rawAlphaData[src] : 0.0f;
                        } else {
                            entry[ocIn] = scale;
                        }
                    }
                    if (asymmetric) {
                        HexagonBackend::fp32ToFp16(pairs, reinterpret_cast<int16_t*>(entry), 64);
                    }
                }
            }
        }
    };
    // NEON single-thread saturates ~15 GB/s, so only very large matrices (>= 16 MB, e.g. lm_head
    // or large 4B+ MLP layers) amortize worker wake-up latency.
    if (runtime != nullptr && weightBytes >= 16 * 1024 * 1024 && ocP >= 64) {
        const int chunk = std::max(4, ocP / 16);
        runtime->parallelFor(ocP, chunk, packRowRange, 4);
    } else {
        packRowRange(0, ocP);
    }
    return true;
}

bool HexagonReorderInt4WeightForVrmpyGemv(uint8_t* dst, size_t dstBytes, const uint8_t* rawInt4Data,
                                          const float* rawAlphaData, int ic, int oc, int nblk, bool asymmetric,
                                          const HexagonRuntime* runtime) {
    return reorderInt4WeightForVrmpyGemv(dst, dstBytes, rawInt4Data, rawAlphaData, ic, oc, nblk, asymmetric, runtime);
}

// fp32 per-oc-tile block scales for the M=1 W8A16 GEMV: layout contract of
// matmul_w8a16_gemv_i8.c — sw[(oy*nblk + blk)*32 + ocIn] = alpha[(oy*32+ocIn)*nblk + blk].
// The int8 weights themselves are consumed from the existing HMX int8Weight blob
// (tile (oy,kx) at (oy*kp+kx)*1024, byte (g*128 + ocIn*4 + p) = w(ocIn,
// k = kx*32+4g+perm[p]), perm={0,2,1,3}), so no second weight copy is needed.
static bool reorderInt8ScaleForGemv(uint8_t* dst, size_t dstBytes, const float* rawAlphaData,
                                    int oc, int nblk) {
    if (nblk <= 0 || (oc % 32) != 0) {
        return false;
    }
    const int ocP = oc / 32;
    const size_t scaleBytes = (size_t)ocP * nblk * 32 * sizeof(float);
    if (scaleBytes > dstBytes) {
        return false;
    }
    ::memset(dst, 0, scaleBytes);  // padded oc (> real oc) get 0 scale
    float* dstScale = reinterpret_cast<float*>(dst);
    for (int y = 0; y < ocP; ++y) {
        for (int b = 0; b < nblk; ++b) {
            for (int ocIn = 0; ocIn < 32; ++ocIn) {
                const int o = y * 32 + ocIn;
                if (o >= oc) {
                    continue;
                }
                dstScale[((size_t)y * nblk + b) * 32 + ocIn] = rawAlphaData[(size_t)o * nblk + b];
            }
        }
    }
    return true;
}

static void reorderFp16WeightForHmx(int16_t* dst, const int16_t* src, int ic, int oc, int kernelX, int kernelY) {
    constexpr int icPack = 32;
    constexpr int ocPack = 32;
    const int icP = UP_DIV(ic, icPack);
    const int ocP = UP_DIV(oc, ocPack);
    const int kp = kernelY * kernelX * icP;
    constexpr int packs = icPack * ocPack;
    const size_t reorderedSize = (size_t)ocP * kp * packs;
    if (icP * icPack != ic || ocP * ocPack != oc) {
        ::memset(dst, 0, reorderedSize * sizeof(int16_t));
    }
    for (int oz = 0; oz < ocP; ++oz) {
        for (int kk = 0; kk < kp; ++kk) {
            const int kernelIndex = kk / icP;
            const int iz = kk % icP;
            const int ky = kernelIndex / kernelX;
            const int kx = kernelIndex % kernelX;
            const size_t blockBase = ((size_t)oz * kp + kk) * packs;
#if defined(MNN_USE_NEON) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
            if (kernelX == 1 && kernelY == 1 && oz * ocPack + ocPack <= oc && iz * icPack + icPack <= ic) {
                auto transpose8x8 = [](int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3,
                                        int16x8_t r4, int16x8_t r5, int16x8_t r6, int16x8_t r7,
                                        int16x8_t* c0, int16x8_t* c1, int16x8_t* c2, int16x8_t* c3,
                                        int16x8_t* c4, int16x8_t* c5, int16x8_t* c6, int16x8_t* c7) {
                    const int16x8x2_t t0 = vtrnq_s16(r0, r1);
                    const int16x8x2_t t1 = vtrnq_s16(r2, r3);
                    const int16x8x2_t t2 = vtrnq_s16(r4, r5);
                    const int16x8x2_t t3 = vtrnq_s16(r6, r7);
                    const int32x4x2_t u0 = vtrnq_s32(vreinterpretq_s32_s16(t0.val[0]), vreinterpretq_s32_s16(t1.val[0]));
                    const int32x4x2_t u1 = vtrnq_s32(vreinterpretq_s32_s16(t0.val[1]), vreinterpretq_s32_s16(t1.val[1]));
                    const int32x4x2_t u2 = vtrnq_s32(vreinterpretq_s32_s16(t2.val[0]), vreinterpretq_s32_s16(t3.val[0]));
                    const int32x4x2_t u3 = vtrnq_s32(vreinterpretq_s32_s16(t2.val[1]), vreinterpretq_s32_s16(t3.val[1]));
                    const int64x2_t a0 = vreinterpretq_s64_s32(u0.val[0]);
                    const int64x2_t a1 = vreinterpretq_s64_s32(u1.val[0]);
                    const int64x2_t a2 = vreinterpretq_s64_s32(u0.val[1]);
                    const int64x2_t a3 = vreinterpretq_s64_s32(u1.val[1]);
                    const int64x2_t b0 = vreinterpretq_s64_s32(u2.val[0]);
                    const int64x2_t b1 = vreinterpretq_s64_s32(u3.val[0]);
                    const int64x2_t b2 = vreinterpretq_s64_s32(u2.val[1]);
                    const int64x2_t b3 = vreinterpretq_s64_s32(u3.val[1]);
                    *c0 = vreinterpretq_s16_s64(vcombine_s64(vget_low_s64(a0), vget_low_s64(b0)));
                    *c1 = vreinterpretq_s16_s64(vcombine_s64(vget_low_s64(a1), vget_low_s64(b1)));
                    *c2 = vreinterpretq_s16_s64(vcombine_s64(vget_low_s64(a2), vget_low_s64(b2)));
                    *c3 = vreinterpretq_s16_s64(vcombine_s64(vget_low_s64(a3), vget_low_s64(b3)));
                    *c4 = vreinterpretq_s16_s64(vcombine_s64(vget_high_s64(a0), vget_high_s64(b0)));
                    *c5 = vreinterpretq_s16_s64(vcombine_s64(vget_high_s64(a1), vget_high_s64(b1)));
                    *c6 = vreinterpretq_s16_s64(vcombine_s64(vget_high_s64(a2), vget_high_s64(b2)));
                    *c7 = vreinterpretq_s16_s64(vcombine_s64(vget_high_s64(a3), vget_high_s64(b3)));
                };
                const int oBase = oz * ocPack;
                const int iBase = iz * icPack;
                int16_t* blockDst = dst + blockBase;
                for (int oyBase = 0; oyBase < ocPack; oyBase += 8) {
                    for (int ixBase = 0; ixBase < icPack; ixBase += 8) {
                        const int16_t* srcBase = src + (size_t)(oBase + oyBase) * ic + iBase + ixBase;
                        const int16x8_t r0 = vld1q_s16(srcBase + (size_t)0 * ic);
                        const int16x8_t r1 = vld1q_s16(srcBase + (size_t)1 * ic);
                        const int16x8_t r2 = vld1q_s16(srcBase + (size_t)2 * ic);
                        const int16x8_t r3 = vld1q_s16(srcBase + (size_t)3 * ic);
                        const int16x8_t r4 = vld1q_s16(srcBase + (size_t)4 * ic);
                        const int16x8_t r5 = vld1q_s16(srcBase + (size_t)5 * ic);
                        const int16x8_t r6 = vld1q_s16(srcBase + (size_t)6 * ic);
                        const int16x8_t r7 = vld1q_s16(srcBase + (size_t)7 * ic);
                        int16x8_t c0, c1, c2, c3, c4, c5, c6, c7;
                        transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7, &c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7);
                        int16x8x2_t p01 = {c0, c1};
                        int16x8x2_t p23 = {c2, c3};
                        int16x8x2_t p45 = {c4, c5};
                        int16x8x2_t p67 = {c6, c7};
                        vst2q_s16(blockDst + (size_t)(ixBase / 2 + 0) * 64 + oyBase * 2, p01);
                        vst2q_s16(blockDst + (size_t)(ixBase / 2 + 1) * 64 + oyBase * 2, p23);
                        vst2q_s16(blockDst + (size_t)(ixBase / 2 + 2) * 64 + oyBase * 2, p45);
                        vst2q_s16(blockDst + (size_t)(ixBase / 2 + 3) * 64 + oyBase * 2, p67);
                    }
                }
                continue;
            }
#endif
            for (int oy = 0; oy < ocPack; ++oy) {
                const int o = oz * ocPack + oy;
                if (o >= oc) {
                    continue;
                }
                for (int ix = 0; ix < icPack; ++ix) {
                    const int i = iz * icPack + ix;
                    if (i >= ic) {
                        continue;
                    }
                    const size_t srcIndex = (((size_t)o * ic + i) * kernelY + ky) * kernelX + kx;
                    const int ixPair = ix / 2;
                    const int ixRem = ix & 1;
                    const size_t dstIndex = blockBase + (size_t)ixPair * 64 + oy * 2 + ixRem;
                    dst[dstIndex] = src[srcIndex];
                }
            }
        }
    }
}


// Dense-K HMX weight for the small-ic path: K lane k = (ky*kernelX + kx)*ic + c (zero-padded to
// kp*32), same row-pair interleaved tile layout as reorderFp16WeightForHmx. src = [oc][ic][ky][kx].
static void reorderDenseKFp16WeightForHmx(int16_t* dst, const float* src, int ic, int oc, int kernelX, int kernelY) {
    const int kReal = kernelX * kernelY * ic;
    const int kp = UP_DIV(kReal, 32);
    const int ocP = UP_DIV(oc, 32);
    ::memset(dst, 0, (size_t)ocP * kp * 1024 * sizeof(int16_t));
    // Size to the padded lane count (kp*32), not kReal: the reorder loop reads kk in [0, kp*32) and
    // the extra zero lanes are exactly the K-padding the DSP expects.
    std::vector<int16_t> denseH((size_t)kp * 32 * ocP * 32, 0);
    std::vector<float> denseF((size_t)ocP * 32, 0.0f);
    for (int k = 0; k < kReal; ++k) {
        const int t = k / ic;
        const int c = k - t * ic;
        const int ky = t / kernelX;
        const int kx = t - ky * kernelX;
        for (int o = 0; o < oc; ++o) {
            denseF[o] = src[(((size_t)o * ic + c) * kernelY + ky) * kernelX + kx];
        }
        if (ocP * 32 > oc) {
            for (int o = oc; o < ocP * 32; ++o) {
                denseF[o] = 0.0f;
            }
        }
        HexagonBackend::fp32ToFp16(denseF.data(), denseH.data() + (size_t)k * ocP * 32, (size_t)ocP * 32);
    }
    for (int oz = 0; oz < ocP; ++oz) {
        for (int kk = 0; kk < kp * 32; ++kk) {
            const int kt = kk / 32;
            const int kr = kk - kt * 32;
            const size_t blockBase = ((size_t)oz * kp + kt) * 1024;
            const int16_t* row = denseH.data() + (size_t)kk * ocP * 32 + oz * 32;
            for (int o = 0; o < 32; ++o) {
                dst[blockBase + (size_t)(kr / 2) * 64 + o * 2 + (kr & 1)] = row[o];
            }
        }
    }
}

HexagonConvolution::Resource::~Resource() {
    if (weight.first != nullptr) {
        allocator->free(weight);
    }
    if (denseWeight.first != nullptr) {
        allocator->free(denseWeight);
    }
    if (bias.first != nullptr) {
        allocator->free(bias);
    }
    if (int4Weight.first != nullptr) {
        allocator->free(int4Weight);
    }
    if (gatherInt4Weight.first != nullptr) {
        allocator->free(gatherInt4Weight);
    }
    if (int8Weight.first != nullptr) {
        allocator->free(int8Weight);
    }
    if (gemvI8Weight.first != nullptr) {
        allocator->free(gemvI8Weight);
    }
    if (gemvW8Scale.first != nullptr) {
        allocator->free(gemvW8Scale);
    }
}
HexagonConvolution::HexagonConvolution(Backend *backend, std::shared_ptr<Resource> res, const Op* op) : HexagonExecution(backend) {
    mResource = res;
    mOp = op;
    if (op != nullptr) {
        auto conv2d = op->main_as_Convolution2D();
        if (conv2d != nullptr && conv2d->common() != nullptr) {
            auto common = conv2d->common();
            mKernelY = common->kernelY();
            mKernelX = common->kernelX();
            mStrideY = common->strideY();
            mStrideX = common->strideX();
            mDilateY = common->dilateY();
            mDilateX = common->dilateX();
            mRelu = common->relu() ? 1 : 0;
            mRelu6 = common->relu6() ? 1 : 0;
            mUseIm2Col = (mResource == nullptr || !mResource->useInt4W4A16);
        }
    }
}

ErrorCode HexagonConvolution::onBuildCmd(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                         std::vector<HexagonCommand>& dst) {
    const auto runtime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
    int vtcmSize = runtime->info().vtcmSize;
    if (vtcmSize <= 0) {
        vtcmSize = 4 * 1024 * 1024; // Default 4MB if not available
    }

    int batch = outputs[0]->length(0);
    int oc = outputs[0]->length(1);
    int oh = outputs[0]->dimensions() > 2 ? outputs[0]->length(2) : 1;
    int ow = outputs[0]->dimensions() > 3 ? outputs[0]->length(3) : 1;
    int area = batch * oh * ow;
    int ih = inputs[0]->dimensions() > 2 ? inputs[0]->length(2) : 1;
    int iw = inputs[0]->dimensions() > 3 ? inputs[0]->length(3) : 1;
    int ic = inputs[0]->length(1);
    if (mResource == nullptr || (mResource->gatherInputChannels > 0 && ic != mResource->gatherInputChannels)) {
        return NOT_SUPPORT;
    }

    int M = area;
    int icP = UP_DIV(ic, 32);
    int K = mUseIm2Col ? (mKernelY * mKernelX * icP * 32) : ic;
    int N = oc;
    int KAlign = UP_DIV(K, 32) * 32;

    HmxIm2ColConvParam im2colParams{};
    bool useConv1x1Direct = false;
    bool useCrouton = false;
    int croutonNp = 1;
    if (mUseIm2Col) {
        auto conv2d = mOp->main_as_Convolution2D();
        auto common = conv2d->common();
        auto pads = ConvolutionCommon::convolutionPad(inputs[0], outputs[0], common);
        ::memset(&mParam, 0, sizeof(mParam));
        setHexagonIm2ColParameter(mParam, common, inputs[0], outputs[0], pads.first, pads.second, 64);
        useConv1x1Direct = common->kernelX() == 1 && common->kernelY() == 1 &&
                           common->strideX() == 1 && common->strideY() == 1 &&
                           common->dilateX() == 1 && common->dilateY() == 1 &&
                           pads.first == 0 && pads.second == 0;
        mParam.kernelCountUnit = common->kernelX() * common->kernelY() * UP_DIV(ic, 32);
        mParam.ic = UP_DIV(ic, 32) * 32;
        mParam.icup4 = UP_DIV(ic, 32) * 32;
        mDenseK = false;
        if (!useConv1x1Direct && mResource != nullptr && mResource->denseWeight.first != nullptr &&
            !mResource->useInt8W8A16 && ic > 0 && ic <= 4 && batch == 1 && inputs[0]->dimensions() == 4 && ow >= 64 &&
            common->dilateX() == 1 && common->dilateY() == 1 &&
            common->strideX() == common->strideY() &&
            (common->strideX() == 1 || common->strideX() == 2) &&
            (runtime->info().capabilities & DSP_CAP_CONV_DENSEK_SMALLIC) != 0) {
            auto describe = TensorUtils::getDescribe(inputs[0]);
            const size_t stageBytes = (size_t)ic * ih * iw * sizeof(int16_t);
            // Dense-K reads the NCHW staging that HexagonBackend::stagedNchwUpload fills at run
            // time; these conditions MUST stay a subset of stagedNchwUpload's gate.
            if (describe != nullptr && describe->usage == Tensor::InsideDescribe::INPUT &&
                ih * iw >= 64 && stageBytes >= 16384) {
                const MemChunk stageData =
                    static_cast<HexagonBackend*>(backend())->ensureUploadStaging(inputs[0], stageBytes);
                if (stageData.first != nullptr) {
                    mDenseK = true;
                    mDenseStaging = HexagonBackend::getDevicePtr(stageData);
                }
            }
        }
        if (mDenseK) {
            // Dense K over the NCHW fp16 staging: lane k = (ky*kx + kx)*ic + c, zero-padded to 32.
            const int kpD = UP_DIV(common->kernelX() * common->kernelY() * ic, 32);
            mParam.kernelCountUnit = kpD;
            mParam.ic = ic;
            mParam.icup4 = ic;
            mParam.denseKSmallIc = 1;
            mParam.destICStride = ih * iw;   // channel plane size in elements
            mParam.srcYStep = iw;
            mParam.srcZStep = ic * ih * iw;  // batch plane stride (unused: batch == 1)
        }
        // Crouton tap-window path: s1 d1 same-pad fp16 conv with activation resident in VTCM.
        if (!useConv1x1Direct && !mDenseK && mResource != nullptr && mResource->weight.first != nullptr &&
            !mResource->useInt8W8A16 && !mResource->useInt4W4A16 && batch == 1 &&
            (runtime->info().capabilities & DSP_CAP_CONV_CROUTON) != 0 &&
            common->strideX() == 1 && common->strideY() == 1 && common->dilateX() == 1 &&
            common->dilateY() == 1 && (mKernelX & 1) == 1 && (mKernelY & 1) == 1 &&
            mKernelX <= 7 && mKernelY <= 7 && mKernelX * mKernelY > 1 &&
            pads.first == mKernelX / 2 && pads.second == mKernelY / 2 && oh == ih &&
            ow == iw && (ic % 16) == 0) {
            const int KX = mKernelX, KY = mKernelY;
            const int nCc = UP_DIV(ic, 32);
            const int nCcPad = (nCc + 1) & ~1;  // skel builds channel planes in pairs
            const int nRt = UP_DIV(oc, 32);     // mirrors skel; weight/bias are padded to nRt*32
            const int sr = (ow + 2 * pads.first + 31) & ~31;
            const int nBc = (((oh + KY - 1) * sr / 32 + 1) / 2 * 2 + (KY + 31) / 32 + 2) & ~1;  // mirrors skel (even crouton count)
            const int kp = KX * KY * nCc;
            const int64_t actBytes = (int64_t)nCcPad * nBc * 2048;
            const int64_t srcBytes = (int64_t)ih * iw * UP_DIV(ic, 64) * 64 * sizeof(int16_t);  // whole-image pack64 staging
            const int64_t nTiles = ((int64_t)oh * sr / 32 + 1) & ~1LL;  // padded to even (dummy tail tile)
            // Pipelined mode keeps two full chunks of out tiles (2 rt x nTiles x 2KB) resident.
            const int64_t outBytes = 4 * nTiles * 2048 + 4096;
            const int64_t avail = (int64_t)vtcmSize - 8 * 1024;
            int npC = (int)((avail - actBytes - srcBytes - outBytes) / ((int64_t)kp * 2048));
            if (npC > nRt) {
                npC = nRt;
            }
            if (npC >= 2) {
                npC &= ~1;  // even chunks let the skel pair-store full pack64 lines
            }
            if (npC >= 1) {
                useCrouton = true;
                croutonNp = npC;
            }
        }
        ::memcpy(&im2colParams.im2col, &mParam, sizeof(mParam));
        im2colParams.oc = oc;
    }
    if (mDenseK) {
        K = UP_DIV(mKernelX * mKernelY * ic, 32) * 32;
        KAlign = K;
    }

    int total_mp = UP_DIV(M, 32);
    int total_np = UP_DIV(N, 32);

    // Im2Col VTCM tiles:
    //   T = 32 * 32 * kp * sizeof(fp16) = 64 * KAlign bytes
    //   (mMp + mNp) * T + fixed output/scale workspace <= vtcmSize
    //
    // Variable fill traffic, in units of T:
    //   oxChunks = ceil(total_mp / mMp), oyChunks = ceil(total_np / mNp)
    //   activation-outer order: total_mp + oxChunks * total_np
    //   weight-outer order:     oyChunks * total_mp + total_np
    // HMX tile reads and output stores are essentially fixed for a convolution, so choose the
    // tile shape that minimizes min(activation-outer, weight-outer).
    // For int4
    // (mNp + 2 * mMp + mNp / 4) * 64 * K + other_vtcm_overhead <= vtcmSize
    // Reserve 8KB for aligned output/scale workspace (hmx_im2col_convolution_fp16 allocates 6144 + 512 = 6656B).
    const int avail_size = vtcmSize - 8 * 1024;
    Q4ScaleMode q4ScaleMode = Q4ScaleMode::None;
    if (!mUseIm2Col && mResource != nullptr && mResource->useInt4W4A16) {
        if (mResource->int4ScaleBlockNum > 1) {
            q4ScaleMode = mResource->int4ScaleAsymmetric ? Q4ScaleMode::BlockAsymmetric
                                                         : Q4ScaleMode::BlockSymmetric;
        } else {
            q4ScaleMode = Q4ScaleMode::PerOutput;
        }
    }
    const bool useInt8Staging = mUseIm2Col && mResource != nullptr && mResource->useInt8W8A16;
    HexagonTileShape tile = mUseIm2Col
        ? chooseIm2ColTileShape(total_mp, total_np, KAlign, avail_size, useInt8Staging,
                                mResource && mResource->useInt8W8A16 ? mResource->int8ScaleBlockNum : 1,
                                mResource && mResource->useInt8W8A16 && mResource->int8ScaleAsymmetric ? 1 : 0)
                                       : chooseDirectTileShape(total_mp, total_np, KAlign, avail_size,
                                                               vtcmSize, q4ScaleMode,
                                                               mResource ? mResource->int4ScaleBlockNum : 1);
    mMp = tile.mp;
    mNp = tile.np;
    mKp = UP_DIV(K, 32);
    if (mUseIm2Col) {
        im2colParams.mp = useCrouton ? 0 : mMp;
        im2colParams.np = useCrouton ? croutonNp : mNp;
        im2colParams.croutonMode = useCrouton ? 1 : 0;
        im2colParams.relu = mRelu;
        im2colParams.relu6 = mRelu6;
        im2colParams.batch = batch;
        im2colParams.outputBytes = (int32_t)static_cast<HexagonBackend*>(backend())->getSize(outputs[0]);
        im2colParams.scaleBlockNum = mResource && mResource->useInt8W8A16 ? mResource->int8ScaleBlockNum : 1;
        im2colParams.scaleAsymmetric =
            mResource && mResource->useInt8W8A16 && mResource->int8ScaleAsymmetric ? 1 : 0;
    }

    auto input = HexagonBackend::getDevicePtr(inputs[0]);
    auto output = HexagonBackend::getDevicePtr(outputs[0]);
    std::pair<int, int> bias = {-1, 0};
    if (mResource->hasBias) {
        bias = HexagonBackend::getDevicePtr(mResource->bias);
    }

    auto hex_backend = static_cast<HexagonBackend*>(backend());
    int ocP = UP_DIV(oc, 32);
    std::vector<std::pair<int, int>> outputFds = {output};

    if (area == 1 && mResource->useGemvW8a16 && mResource->gemvW8Scale.first != nullptr &&
        mResource->useInt8W8A16 && !mResource->int8ScaleAsymmetric && mKernelX == 1 && mKernelY == 1 &&
        mRelu == 0 && mRelu6 == 0 && (ic % 64 == 0) && (oc % 32 == 0) &&
        mResource->int8ScaleBlockNum == (ic / 64)) {
        // Specialized M=1 W8A16 decode GEMV (INT8 symmetric, block size 64).
        // Weights are the existing HMX-layout int8Weight (no second copy).
        auto weight = HexagonBackend::getDevicePtr(mResource->int8Weight);
        auto scale = HexagonBackend::getDevicePtr(mResource->gemvW8Scale);
        const int gemvK = icP * 32;  // == ic when ic%32==0
        int params[] = {1, gemvK, ocP * 32, 0, 0, 1, 1, UP_DIV(gemvK, 32), mResource->int8ScaleBlockNum, 0};
        std::vector<std::pair<int, int>> inputFds = {input, weight, scale, bias};
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_MATMUL_W8A16_GEMV_I8, params,
                         sizeof(params), inputFds, outputFds, inputs, outputs);
    } else if (mUseIm2Col) {
        if (!useCrouton && (mMp <= 0 || mNp <= 0)) {
            return NOT_SUPPORT;
        }
        auto weight = mResource->useInt8W8A16 ? HexagonBackend::getDevicePtr(mResource->int8Weight)
                                              : (mDenseK ? HexagonBackend::getDevicePtr(mResource->denseWeight)
                                                         : HexagonBackend::getDevicePtr(mResource->weight));
        // Dense-K reads the compact NCHW fp16 upload staging instead of the pack64 tensor.
        const auto actInput = mDenseK ? mDenseStaging : input;
        std::vector<std::pair<int, int>> inputFds = {actInput, weight, bias};
        dst.emplace_back();
        const auto opType = mResource->useInt8W8A16 ? DSP_OP_MATMUL_W8A16_BLOCK_FP16
                                                    : (useConv1x1Direct ? DSP_OP_CONV1X1_DIRECT_FP16 : DSP_OP_IM2COL_CONVOLUTION_FP16);
        dst.back().build(static_cast<HexagonBackend*>(backend()), opType, &im2colParams, sizeof(im2colParams),
                         inputFds,  outputFds,  inputs, outputs);
    } else if (area == 1 && mResource->useGemvI8 && mResource->gemvI8Weight.first != nullptr) {
        auto weight = HexagonBackend::getDevicePtr(mResource->gemvI8Weight);
        int params[] = {area, icP * 32, ocP * 32, mResource->int4WeightType,    mResource->int4LayoutType,
                        mMp,  mNp,      mKp,      mResource->int4ScaleBlockNum, mResource->int4ScaleAsymmetric ? 1 : 0};
        std::vector<std::pair<int, int>> inputFds = {input, weight, bias};
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_MATMUL_Q4A16_GEMV_I8, params,
                         sizeof(params), inputFds, outputFds, inputs, outputs);
    } else if (mResource->useInt4W4A16) {
        // Kernel don't need treat not aligned ic / oc
        const bool pathA =
            mResource->int4ScaleBlockNum > 1 && mResource->useGemvI8 && mResource->gemvI8Weight.first != nullptr;
        auto weight = pathA ? HexagonBackend::getDevicePtr(mResource->gemvI8Weight)
                            : HexagonBackend::getDevicePtr(mResource->int4Weight);
        const auto opType = mResource->int4ScaleBlockNum > 1 ? DSP_OP_MATMUL_Q4A16_BLOCK_FP16 : DSP_OP_MATMUL_Q4A16_FP16;
        // When the whole activation does not fit VTCM next to two weight panels, run the GEMM as row windows
        // that do: each window stages its activation once and double-buffers the weights, at the price of
        // dequantizing the weights once per window. The alternative -- one activation chunk re-staged for
        // every weight panel, or a single weight panel whose dequantization cannot overlap HMX -- ran
        // Qwen3.5-4B's ffn_down (K = 9216) at 24% of HMX peak and 2B's (K = 6144) at 53%.
        int windows = 1;
        int windowMp = total_mp;
        HexagonTileShape windowTile(mMp, mNp);
        const bool rowWindowOk = (runtime->info().capabilities & DSP_CAP_Q4_ROW_WINDOW) != 0;
        if (rowWindowOk && opType == DSP_OP_MATMUL_Q4A16_BLOCK_FP16 && area > 32 &&
            (mMp < total_mp || mNp < DSP_Q4_MIN_DOUBLE_BUFFER_NP)) {
            for (int w = 2; w <= total_mp; ++w) {
                const int mpw = UP_DIV(total_mp, w);
                // The DSP routes m <= 32 to a kernel without a row stride, so every window must be larger.
                if (area - (w - 1) * mpw * 32 <= 32) {
                    continue;
                }
                const HexagonTileShape t = chooseDirectTileShape(mpw, total_np, KAlign, avail_size, vtcmSize,
                                                                 q4ScaleMode, mResource->int4ScaleBlockNum);
                if (t.mp >= mpw && t.np >= DSP_Q4_MIN_DOUBLE_BUFFER_NP) {
                    windows = w;
                    windowMp = mpw;
                    windowTile = t;
                    break;
                }
            }
        }
        // The window's first row goes in the params rather than into the tensor offsets: commands are re-patched
        // with the tensors' device pointers when those move, which only works while the offsets are exact.
        for (int w = 0; w < windows; ++w) {
            const int m0 = w * windowMp * 32;
            const int rows = std::min(area - m0, windowMp * 32);
            int params[] = {rows,
                            icP * 32,
                            ocP * 32,
                            mResource->int4WeightType,
                            mResource->int4LayoutType,
                            windowTile.mp,
                            windowTile.np,
                            mKp,
                            mResource->int4ScaleBlockNum,
                            mResource->int4ScaleAsymmetric ? 1 : 0,
                            pathA ? 1 : 0,
                            area,
                            m0};
            std::vector<std::pair<int, int>> inputFds = {input, weight, bias};
            dst.emplace_back();
            dst.back().build(static_cast<HexagonBackend*>(backend()), opType, params,
                             windows > 1 ? sizeof(params) : sizeof(params) - 2 * sizeof(int), inputFds, outputFds,
                             inputs, outputs);
        }
    }

    return NO_ERROR;
}
bool HexagonConvolution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (nullptr == dst) {
        return true;
    }
    if (!canCloneTo(bn, true)) {
        return false;
    }
    if (op != nullptr && op->type() == OpType_GatherV2) {
        if (mResource == nullptr) {
            return false;
        }
        if ((!mResource->useInt4W4A16 && !mResource->useInt8W8A16 && mResource->weight.first == nullptr) ||
            (mResource->useInt8W8A16 && mResource->int8Weight.first == nullptr) ||
            (mResource->useInt4W4A16 && mResource->int4Weight.first == nullptr)) {
            return false;
        }
        *dst = new HexagonSharedGather(bn, mResource);
        return true;
    }
    auto exe = new HexagonConvolution(bn, mResource, op);
    exe->mParam = mParam;
    // onBuildCmd re-evaluates dense-K for the clone; don't carry over a stale flag/pointer pair.
    exe->mDenseK = false;
    exe->mDenseStaging = {-1, 0};
    *dst = exe;
    return true;
}

// ---- Reordered-weight cache ----
// Building the DSP weight layout (vrmpy / HMX tile order) is a CPU pass over every weight byte on each load. When
// the runtime has a weight cache directory (llm `use_mmap`, which sets EXTERNAL_WEIGHT_DIR), the finished buffer
// of each int4 convolution is written there once and later loads read it straight into DSP memory, skipping
// both the read of the raw weights and the reorder. Each file is validated against the op (shape, block count,
// the external offsets of its weights) and silently ignored when it does not match. Like the CPU / OpenCL weight
// caches, the files carry no model identity, so the directory must be per model (llm_demo derives it from the
// config path).
struct HexagonWeightCacheHeader {
    uint32_t magic;
    uint32_t version;
    int32_t ic, oc, blocks, asymmetric, kind; // kind 1: vrmpy GEMV blob, 2: HMX int4 blob
    int32_t hvxArch;                          // the layout choice depends on it
    uint64_t bytes;
};
static constexpr uint32_t kHexagonWeightCacheMagic = 0x32575848; // "HXW2"
static constexpr uint32_t kHexagonWeightCacheVersion = 2;

static std::string hexagonWeightCachePath(const std::string& dir, const Op* op, const Convolution2D* conv2d) {
    std::string key = op->name() != nullptr ? op->name()->str() : std::string();
    key += "|" + std::to_string(conv2d->common()->inputCount()) + "x" + std::to_string(conv2d->common()->outputCount());
    if (conv2d->external() != nullptr) {
        for (auto v : *conv2d->external()) {
            key += "|" + std::to_string(v);
        }
    }
    char name[64];
    snprintf(name, sizeof(name), "hexagon_w_%016zx.bin", std::hash<std::string>()(key));
    return MNNFilePathConcat(dir, name);
}

static bool hexagonWeightCacheRead(const std::string& path, HexagonWeightCacheHeader& header, int expectIc,
                                   int expectOc, int hvxArch, BufferAllocator* alloc, MemChunk& chunk) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    bool ok = ::pread(fd, &header, sizeof(header), 0) == (ssize_t)sizeof(header) &&
              header.magic == kHexagonWeightCacheMagic && header.version == kHexagonWeightCacheVersion &&
              header.hvxArch == hvxArch && header.oc == expectOc && (expectIc == 0 || header.ic == expectIc) &&
              header.ic > 0 && header.oc > 0 && header.blocks > 0 && (header.kind == 1 || header.kind == 2) &&
              header.bytes > 0;
    if (ok) {
        const int icP = UP_DIV(header.ic, 32);
        const int ocP = UP_DIV(header.oc, 32);
        uint64_t expectedBytes = 0;
        if (header.kind == 1) {
            ok = (header.ic % 64) == 0 && (icP % header.blocks) == 0;
            expectedBytes = (uint64_t)icP * ocP * 512 + (uint64_t)ocP * header.blocks * 128;
        } else {
            ok = (icP % header.blocks) == 0;
            const bool dequantInWeight = header.blocks > 1;
            const int scaleUnit = dequantInWeight ? (header.asymmetric != 0 ? 128 : 64) : 32;
            const uint64_t packedScaleSize =
                dequantInWeight ? (uint64_t)ocP * UP_DIV(header.blocks, 2) * scaleUnit * sizeof(int16_t) : 0;
            expectedBytes = (uint64_t)icP * ocP * 32 * 16 +
                            (uint64_t)ocP * header.blocks * scaleUnit * sizeof(int16_t) + packedScaleSize;
        }
        ok = ok && header.bytes == expectedBytes;
    }
    if (ok) {
        struct stat st;
        ok = ::fstat(fd, &st) == 0 && (uint64_t)st.st_size == sizeof(header) + header.bytes;
    }
    if (ok) {
        chunk = alloc->alloc((size_t)header.bytes);
        ok = chunk.first != nullptr;
        if (ok) {
            uint8_t* dst = (uint8_t*)HexagonBackend::getPtr(chunk);
            size_t done = 0;
            while (ok && done < header.bytes) {
                const ssize_t n = ::pread(fd, dst + done, (size_t)header.bytes - done, (off_t)(sizeof(header) + done));
                ok = n > 0;
                done += ok ? (size_t)n : 0;
            }
            if (!ok) {
                alloc->free(chunk);
                chunk = MemChunk();
            }
        }
    }
    ::close(fd);
    return ok;
}

static void hexagonWeightCacheWrite(const std::string& path, const HexagonWeightCacheHeader& header, const void* data) {
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), ".tmp.%ld.%llu", (long)::getpid(),
                  (unsigned long long)std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::string tmp = path + suffix;
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return;
    }
    bool ok = ::write(fd, &header, sizeof(header)) == (ssize_t)sizeof(header);
    size_t done = 0;
    while (ok && done < header.bytes) {
        const ssize_t n = ::write(fd, (const uint8_t*)data + done, (size_t)header.bytes - done);
        ok = n > 0;
        done += ok ? (size_t)n : 0;
    }
    // Flush before the rename, not after: the rename's metadata can reach storage ahead of the data
    // blocks, leaving a file whose name and st_size both check out while part of its contents is a zero
    // page. The reader only validates the header and the size, so it would take that file as a hit.
    ok = ok && ::fsync(fd) == 0;
    ok = (::close(fd) == 0) && ok;
    if (ok) {
        ::rename(tmp.c_str(), path.c_str());
    } else {
        ::unlink(tmp.c_str());
    }
}

std::shared_ptr<HexagonConvolution::Resource> HexagonConvolution::makeResource(Backend* backend, const Op* op) {
    auto conv2d = op->main_as_Convolution2D();
    if (conv2d == nullptr || conv2d->common() == nullptr) {
        return nullptr;
    }
    auto common = conv2d->common();
    if (common->group() != 1) {
        return nullptr;
    }
    int ic = common->inputCount();
    int oc = common->outputCount();
    const bool fastWay = common->kernelY() == 1 && common->kernelX() == 1 && common->strideX() == 1 &&
                         common->strideY() == 1 && common->dilateX() == 1 && common->dilateY() == 1;
    const int ocPack = 32;
    const int icPack = 32;

    const float* originWeight = nullptr;
    int originWeightSize = 0;
    const float* originBias = nullptr;
    int originBiasSize = 0;
    if (conv2d->bias() != nullptr) {
        originBias = conv2d->bias()->data();
        originBiasSize = conv2d->bias()->size();
    }
    std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;

    bool useInt4W4A16 = false;
    bool useInt8W8A16 = false;
    int int4WeightType = 0;
    int int4LayoutType = 1;
    if (fastWay && nullptr != conv2d->quanParameter()) {
        auto quan = conv2d->quanParameter();
        auto ext = conv2d->external();
        if (quan->type() == 1 && quan->aMaxOrBits() == 4 && ext != nullptr && ext->size() > 0) {
            useInt4W4A16 = true;
        }
    }
    const auto convRuntime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    const int convHvxArch = convRuntime != nullptr ? convRuntime->info().hvxArch : 0;
    std::string weightCachePath;
    if (useInt4W4A16 && !backend->getRuntime()->hint().weightMemoryPath.empty()) {
        weightCachePath = hexagonWeightCachePath(backend->getRuntime()->hint().weightMemoryPath, op, conv2d);
        HexagonWeightCacheHeader header;
        MemChunk chunk;
        auto cacheAlloc = static_cast<HexagonBackend*>(backend)->getAllocator(2);
        if (hexagonWeightCacheRead(weightCachePath, header, ic, oc, convHvxArch, cacheAlloc, chunk)) {
            std::shared_ptr<Resource> res(new Resource);
            res->allocator = cacheAlloc;
            res->hasBias = hasNonZeroBias(originBias, std::min(oc, originBiasSize));
            if (res->hasBias) {
                const int biasSize = UP_DIV(oc, ocPack) * ocPack * (int)sizeof(int16_t) + 64;
                res->bias = cacheAlloc->alloc((size_t)biasSize);
                if (res->bias.first == nullptr) {
                    cacheAlloc->free(chunk);
                    return nullptr;
                }
                auto biasPtr = HexagonBackend::getPtr(res->bias);
                ::memset(biasPtr, 0, (size_t)biasSize);
                HexagonBackend::fp32ToFp16(originBias, (int16_t*)biasPtr, std::min(oc, originBiasSize));
                static_cast<HexagonBackend*>(backend)->markHostInput(res->bias, biasSize);
            }
            res->gatherInputChannels = header.ic;
            res->gatherOutputChannels = oc;
            res->int4WeightType = int4WeightType;
            res->int4LayoutType = int4LayoutType;
            res->int4ScaleBlockNum = header.blocks;
            res->int4ScaleAsymmetric = header.asymmetric != 0;
            res->useInt4W4A16 = true;
            if (header.kind == 1) {
                res->gemvI8Weight = chunk;
                res->useGemvI8 = true;
            } else {
                res->int4Weight = chunk;
            }
            static_cast<HexagonBackend*>(backend)->markHostInput(chunk, (int)header.bytes);
            return res;
        }
    }
    bool useIm2Col = !useInt4W4A16;
    if (nullptr != conv2d->quanParameter()) {
        if (useInt4W4A16) {
            quanCommon = ConvolutionCommon::load(op, backend, false, true, nullptr, true);
            if (quanCommon == nullptr) {
                return nullptr;
            }
            originWeight = nullptr;
            originWeightSize = quanCommon->weight.size();
        } else {
            quanCommon = ConvolutionCommon::load(op, backend, false, true, nullptr);
            // The HMX W8A16 block kernel only supports symmetric scales; asymmetric weights take
            // the fp16 dequant path.
            if (fastWay && quanCommon != nullptr && quanCommon->weight.get() != nullptr &&
                quanCommon->alpha.get() != nullptr && quanCommon->alpha.size() >= oc &&
                conv2d->quanParameter()->index() == nullptr && !quanCommon->asymmetric) {
                useInt8W8A16 = true;
                originWeight = nullptr;
                originWeightSize = quanCommon->weight.size();
            } else {
                quanCommon = ConvolutionCommon::load(op, backend, true, false, nullptr);
                originWeight = quanCommon->weightFloat.get();
                originWeightSize = quanCommon->weightFloat.size();
            }
        }
    } else {
        if (conv2d->weight() == nullptr || conv2d->weight()->size() == 0) {
            return nullptr;
        }
        originWeight = conv2d->weight()->data();
        originWeightSize = conv2d->weight()->size();
    }

    const int kernelSize = common->kernelY() * common->kernelX();
    if (ic == 0) {
        if (useInt4W4A16) {
            ic = (originWeightSize * 2) / oc;
        } else if (useInt8W8A16) {
            ic = originWeightSize / (oc * kernelSize);
        } else {
            ic = originWeightSize / (oc * kernelSize);
        }
    }
    if (ic <= 0 || oc <= 0) {
        return nullptr;
    }
    auto icP = UP_DIV(ic, icPack);
    auto ocP = UP_DIV(oc, ocPack);
    auto packs = icPack * ocPack;
    int int4ScaleBlockNum = 1;
    int int8ScaleBlockNum = 1;
    if (useInt4W4A16 && quanCommon && (quanCommon->alphaHalf.get() != nullptr || quanCommon->alpha.get() != nullptr)) {
        const int alphaSize = quanCommon->alphaSize > 0 ? quanCommon->alphaSize : quanCommon->alpha.size();
        const int alphaUnit = quanCommon->asymmetric ? 2 : 1;
        if (alphaSize >= oc * alphaUnit && alphaSize % (oc * alphaUnit) == 0) {
            int4ScaleBlockNum = alphaSize / (oc * alphaUnit);
        }
        if (int4ScaleBlockNum <= 0 || icP % int4ScaleBlockNum != 0 ||
            (quanCommon->asymmetric && int4ScaleBlockNum <= 1)) {
            useInt4W4A16 = false;
            useIm2Col = true;
            quanCommon = ConvolutionCommon::load(op, backend, true, false, nullptr);
            originWeight = quanCommon->weightFloat.get();
            originWeightSize = quanCommon->weightFloat.size();
            int4ScaleBlockNum = 1;
        }
    }
    if (useInt8W8A16 && quanCommon && quanCommon->alpha.get() != nullptr) {
        const int alphaSize = quanCommon->alpha.size();
        const int alphaUnit = quanCommon->asymmetric ? 2 : 1;
        if (alphaSize >= oc * alphaUnit && alphaSize % (oc * alphaUnit) == 0) {
            int8ScaleBlockNum = alphaSize / (oc * alphaUnit);
        }
        if (int8ScaleBlockNum <= 0 || kernelSize != 1 || icP % int8ScaleBlockNum != 0) {
            useInt8W8A16 = false;
            quanCommon = ConvolutionCommon::load(op, backend, true, false, nullptr);
            originWeight = quanCommon->weightFloat.get();
            originWeightSize = quanCommon->weightFloat.size();
            int8ScaleBlockNum = 1;
        }
    }
    if (useIm2Col) {
        const int vtcmSize = (convRuntime != nullptr && convRuntime->info().vtcmSize > 0)
                                 ? convRuntime->info().vtcmSize
                                 : (4 * 1024 * 1024);
        const int availSize = vtcmSize - 8 * 1024;
        const int64_t fullK = (int64_t)kernelSize * icP * icPack;
        const int scaleUnit = useInt8W8A16 && int8ScaleBlockNum > 1 ? 64 : 0;
        const int64_t minTileBytes = useInt8W8A16
                                         ? ((int64_t)160 * fullK + (int64_t)int8ScaleBlockNum * scaleUnit * 2)
                                         : ((int64_t)128 * fullK);
        if (availSize <= 0 || minTileBytes > availSize) {
            return nullptr;
        }
    }
    auto weightIC = useIm2Col ? (kernelSize * icP * icPack) : ic;
    auto weightICP = UP_DIV(weightIC, icPack);
    const size_t im2colBlockedWeightSize = (size_t)ocP * icP * common->kernelY() * common->kernelX() * ocPack * icPack;
    // Quantized weights are small enough to stay mapped for the runtime lifetime. Full FP16
    // models can exceed the CDSP mapping window, so their reordered weights use the lazy
    // allocator and are mapped only for the command group that consumes them.
    auto bufferAlloc = static_cast<HexagonBackend*>(backend)->getAllocator(
        useInt4W4A16 || useInt8W8A16 ? 2 : 3);
    std::shared_ptr<Resource> res(new Resource);
    res->allocator = bufferAlloc;
    res->hasBias = hasNonZeroBias(originBias, std::min(oc, originBiasSize));
    if (res->hasBias) {
        const int biasSize = ocP * ocPack * (int)sizeof(int16_t) + 64;
        res->bias = bufferAlloc->alloc((size_t)biasSize);
        if (res->bias.first == nullptr) {
            return nullptr;
        }
        auto biasPtr = HexagonBackend::getPtr(res->bias);
        ::memset(biasPtr, 0, (size_t)biasSize);
        HexagonBackend::fp32ToFp16(originBias, (int16_t*)biasPtr, std::min(oc, originBiasSize));
        static_cast<HexagonBackend*>(backend)->markHostInput(res->bias, biasSize);
    }

    res->gatherInputChannels = ic;
    res->gatherOutputChannels = oc;

    bool int4Success = false;
    bool int8Success = false;
    if (useInt4W4A16) {
        const bool dequantInWeight = int4ScaleBlockNum > 1;
        const bool scaleAsymmetric = quanCommon->asymmetric;
        const int scaleUnit = dequantInWeight ? (scaleAsymmetric ? 128 : 64) : 32;
        const size_t packedScaleSize =
            dequantInWeight ? (size_t)ocP * UP_DIV(int4ScaleBlockNum, 2) * scaleUnit * sizeof(int16_t) : 0;
        const size_t int4WeightSize = (size_t)icP * ocP * 32 * 16 +
                                      (size_t)ocP * int4ScaleBlockNum * scaleUnit * sizeof(int16_t) +
                                      packedScaleSize;
        const uint8_t* rawInt4Data = reinterpret_cast<const uint8_t*>(quanCommon->weight.get());
        // ConvolutionCommon::load folds asymmetric clampMin / extraFactor into alpha (fp32) in
        // place while leaving alphaHalf untouched. Use alphaHalf directly only when alpha is null.
        const float* rawAlphaData = quanCommon->alpha.get();
        const int16_t* rawAlphaHalf = rawAlphaData == nullptr ? quanCommon->alphaHalf.get() : nullptr;
        const int rawAlphaSize = quanCommon->alphaSize > 0 ? quanCommon->alphaSize : quanCommon->alpha.size();
        const size_t rawInt4Size = quanCommon->weight.size();
        const size_t gatherInt4Size = ((size_t)(ic + 1) / 2) * oc;
        if (rawInt4Size < gatherInt4Size || (rawAlphaHalf == nullptr && rawAlphaData == nullptr)) {
            return nullptr;
        }
        res->int4WeightType = int4WeightType;
        res->int4LayoutType = int4LayoutType;
        res->int4ScaleBlockNum = int4ScaleBlockNum;
        res->int4ScaleAsymmetric = scaleAsymmetric;
        // The vrmpy layout wins decode and prefill on v75, v79, and v81 (v75: tg16 +40%,
        // pp256 +5%, -36 MB weight RAM on 0.3B; v79: +16..33% decode tok/s), so from v75 up
        // only the shape decides.
        const bool gemvShapeOk = dequantInWeight && convHvxArch >= 75 && (ic % 32 == 0) && (ic % 64 == 0) &&
                                 ((ic / 32) % int4ScaleBlockNum == 0);
        if (gemvShapeOk) {
            const float* gemvAlphaFloat = rawAlphaData;
            if (!scaleAsymmetric && gemvAlphaFloat == nullptr) {
                gemvAlphaFloat = quanCommon->getAlphaFloat();
            }
            if (scaleAsymmetric || gemvAlphaFloat != nullptr) {
                const size_t gemvWeightBytes = (size_t)icP * ocP * 512;
                // 128 B per (oc-tile, block) entry; see reorderInt4WeightForVrmpyGemv.
                const size_t gemvScaleBytes = (size_t)ocP * int4ScaleBlockNum * 128;
                const size_t gemvBytes = gemvWeightBytes + gemvScaleBytes;
                res->gemvI8Weight = bufferAlloc->alloc(gemvBytes);
                if (res->gemvI8Weight.first != nullptr &&
                    reorderInt4WeightForVrmpyGemv(HexagonBackend::getPtr(res->gemvI8Weight), gemvBytes, rawInt4Data,
                                                  gemvAlphaFloat, ic, oc, int4ScaleBlockNum, scaleAsymmetric,
                                                  convRuntime, rawAlphaHalf)) {
                    res->useGemvI8 = true;
                    static_cast<HexagonBackend*>(backend)->markHostInput(res->gemvI8Weight, (int)gemvBytes);
                } else if (res->gemvI8Weight.first != nullptr) {
                    bufferAlloc->free(res->gemvI8Weight);
                    res->gemvI8Weight = MemChunk();
                }
            }
        }
        if (!res->useGemvI8) {
            res->int4Weight = bufferAlloc->alloc(int4WeightSize);
            if (res->int4Weight.first != nullptr &&
                reorderInt4WeightForHmx(HexagonBackend::getPtr(res->int4Weight), int4WeightSize, rawInt4Data,
                                        rawAlphaData, rawAlphaSize, ic, oc, int4ScaleBlockNum, scaleAsymmetric,
                                        HexagonBackend::fp32ToFp16, rawAlphaHalf, convRuntime)) {
                static_cast<HexagonBackend*>(backend)->markHostInput(res->int4Weight, (int)int4WeightSize);
            } else if (res->int4Weight.first != nullptr) {
                bufferAlloc->free(res->int4Weight);
                res->int4Weight = MemChunk();
            }
        }
        if (res->int4Weight.first != nullptr || res->useGemvI8) {
            int4Success = true;
            res->useInt4W4A16 = true;
            if (!weightCachePath.empty()) {
                HexagonWeightCacheHeader header;
                ::memset(&header, 0, sizeof(header));
                header.magic = kHexagonWeightCacheMagic;
                header.version = kHexagonWeightCacheVersion;
                header.ic = ic;
                header.oc = oc;
                header.blocks = int4ScaleBlockNum;
                header.asymmetric = scaleAsymmetric ? 1 : 0;
                header.kind = res->useGemvI8 ? 1 : 2;
                header.hvxArch = convHvxArch;
                const MemChunk& blob = res->useGemvI8 ? res->gemvI8Weight : res->int4Weight;
                header.bytes = res->useGemvI8
                                   ? (uint64_t)((size_t)icP * ocP * 512 + (size_t)ocP * int4ScaleBlockNum * 128)
                                   : (uint64_t)int4WeightSize;
                hexagonWeightCacheWrite(weightCachePath, header, HexagonBackend::getPtr(blob));
            }
        }
    }

    if (useInt8W8A16) {
        const size_t expectedWeightSize = (size_t)oc * ic * kernelSize;
        const size_t int8WeightBytes = im2colBlockedWeightSize;
        const bool int8ScaleAsymmetric = quanCommon->asymmetric;
        const int int8ScaleUnit = int8ScaleAsymmetric ? 128 : (int8ScaleBlockNum > 1 ? 64 : 32);
        const size_t int8ScaleBytes = (size_t)ocP * int8ScaleBlockNum * int8ScaleUnit * sizeof(int16_t);
        const size_t int8BufferSize = int8WeightBytes + int8ScaleBytes;
        if (quanCommon == nullptr || quanCommon->weight.get() == nullptr || quanCommon->alpha.get() == nullptr ||
            (size_t)quanCommon->weight.size() < expectedWeightSize || quanCommon->alpha.size() < oc) {
            return nullptr;
        }
        // This M=1 fast path dynamically quantizes FP16 activation to symmetric
        // INT8. It is enabled by default; set MNN_HEXAGON_W8A16_GEMV_I8=0 to
        // retain the exact W8A16 path for accuracy comparison or fallback.
        const bool gemvW8ShapeOk = useW8A16GemvI8() && !int8ScaleAsymmetric && (ic % 64 == 0) &&
                                   (oc % 32 == 0) && int8ScaleBlockNum > 0 && int8ScaleBlockNum == (ic / 64);
        res->int8Weight = bufferAlloc->alloc(int8BufferSize);
        if (res->int8Weight.first == nullptr) {
            return nullptr;
        }
        if (!reorderInt8SymWeightForHmx(
                reinterpret_cast<uint8_t*>(HexagonBackend::getPtr(res->int8Weight)), int8BufferSize,
                quanCommon->weight.get(), quanCommon->alpha.get(), quanCommon->alpha.size(), ic, oc, common->kernelX(),
                common->kernelY(), int8ScaleBlockNum, int8ScaleAsymmetric, HexagonBackend::fp32ToFp16, convRuntime)) {
            return nullptr;
        }
        res->useInt8W8A16 = true;
        res->int8ScaleBlockNum = int8ScaleBlockNum;
        res->int8ScaleAsymmetric = int8ScaleAsymmetric;
        int8Success = true;
        static_cast<HexagonBackend*>(backend)->markHostInput(res->int8Weight, (int)int8BufferSize);

        if (gemvW8ShapeOk) {
            const size_t gemvW8ScaleBytes = (size_t)ocP * int8ScaleBlockNum * 32 * sizeof(float);
            res->gemvW8Scale = bufferAlloc->alloc(gemvW8ScaleBytes);
            if (res->gemvW8Scale.first != nullptr &&
                reorderInt8ScaleForGemv(reinterpret_cast<uint8_t*>(HexagonBackend::getPtr(res->gemvW8Scale)),
                                        gemvW8ScaleBytes, quanCommon->alpha.get(), oc, int8ScaleBlockNum)) {
                res->useGemvW8a16 = true;
                static_cast<HexagonBackend*>(backend)->markHostInput(res->gemvW8Scale, (int)gemvW8ScaleBytes);
            } else if (res->gemvW8Scale.first != nullptr) {
                bufferAlloc->free(res->gemvW8Scale);
                res->gemvW8Scale = MemChunk();
            }
        }
    }

    if (!int4Success && !int8Success) {
        const size_t expectedWeightSize = (size_t)oc * ic * (useIm2Col ? kernelSize : 1);
        const size_t reorderedWeightSize = im2colBlockedWeightSize;
        if (originWeight == nullptr || (size_t)originWeightSize < expectedWeightSize) {
            return nullptr;
        }
        res->weight = bufferAlloc->alloc(reorderedWeightSize * sizeof(int16_t));
        if (res->weight.first == nullptr) {
            return nullptr;
        }
        std::vector<int16_t> tempWeight(expectedWeightSize);
        HexagonBackend::fp32ToFp16(originWeight, tempWeight.data(), tempWeight.size());
        reorderFp16WeightForHmx((int16_t*)HexagonBackend::getPtr(res->weight), tempWeight.data(), ic, oc,
                                useIm2Col ? common->kernelX() : 1,
                                useIm2Col ? common->kernelY() : 1);
        static_cast<HexagonBackend*>(backend)->markHostInput(res->weight, (int)(reorderedWeightSize * sizeof(int16_t)));

        // Prebuild dense-K small-ic weight when caps allow; tensor-level gates run in onBuildCmd.
        if (useIm2Col && ic <= 4 && kernelSize >= 4 && common->kernelX() <= 8 &&
            common->dilateX() == 1 && common->dilateY() == 1 &&
            common->strideX() == common->strideY() &&
            (common->strideX() == 1 || common->strideX() == 2)) {
            auto hexBackend = static_cast<HexagonBackend*>(backend);
            auto runtime = static_cast<const HexagonRuntime*>(hexBackend->getRuntime());
            if (runtime != nullptr && (runtime->info().capabilities & DSP_CAP_CONV_DENSEK_SMALLIC) != 0) {
                const int kpD = UP_DIV(kernelSize * ic, 32);
                const size_t denseElems = (size_t)ocP * kpD * 1024;
                res->denseWeight = bufferAlloc->alloc(denseElems * sizeof(int16_t));
                if (res->denseWeight.first != nullptr) {
                    reorderDenseKFp16WeightForHmx((int16_t*)HexagonBackend::getPtr(res->denseWeight),
                                                  originWeight, ic, oc, common->kernelX(), common->kernelY());
                    hexBackend->markHostInput(res->denseWeight, (int)(denseElems * sizeof(int16_t)));
                }
            }
        }
    }

    return res;
}

HexagonConvolution* HexagonConvolution::create(Backend* backend, const Op* op) {
    auto res = makeResource(backend, op);
    if (res == nullptr) {
        return nullptr;
    }
    // Only the im2col/conv1x1/w8a16-block path sends HmxIm2ColConvParam; Q4A16 matmul does not.
    if (!res->useInt4W4A16) {
        auto runtime = static_cast<const HexagonRuntime*>(static_cast<HexagonBackend*>(backend)->getRuntime());
        if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_IM2COL_ABI_V2) == 0) {
            return nullptr;
        }
    }
    return new HexagonConvolution(backend, res, op);
}

} // namespace MNN
