#if defined(__ANDROID__) || defined(__aarch64__)
#include <algorithm>
#include <math.h>
#include <cmath>
#include <float.h>
#include "Arm82Functions.hpp"
#include "Arm82OptFunc.hpp"
#include "Arm82WinogradOptFunc.hpp"
#include "Arm82Vec.hpp"
#include "Arm82Binary.hpp"
#include "Arm82Unary.hpp"
#include "Arm82Relu.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "backend/cpu/CPUPool.hpp"
#include "backend/cpu/CPURuntime.hpp"

#define FLOAT FLOAT16
#define PACK 8
using Vec = MNN::Math::Vec<FLOAT16, 8>;

#include "backend/cpu/GridSampler.hpp"

#include <arm_neon.h>

static void MNNPoolingAvgFP16(const void* channelInput, int inputWidth, int inputHeight, void* channelOutput,
                              int outputWidth, int outputHeight, int kernelWidth, int kernelHeight, int strideWidth,
                              int strideHeight, int padWidth, int padHeight, int padType, int countType) {
    auto input = static_cast<const float16_t*>(channelInput);
    auto output = static_cast<float16_t*>(channelOutput);
    if (countType == MNN::AvgPoolCountType_DEFAULT) {
        countType = padType == MNN::PoolPadType_CAFFE ? MNN::AvgPoolCountType_INCLUDE_PADDING
                                                      : MNN::AvgPoolCountType_EXCLUDE_PADDING;
    }
    auto pool = [=](const float16_t* src, float16_t* dst, int width, int height, float scale) {
        // Widen before reduction to avoid fp16 precision loss and overflow.
        float32x4_t sumLow = vdupq_n_f32(0.0f), sumHigh = vdupq_n_f32(0.0f);
        float32x4_t sumLow1 = vdupq_n_f32(0.0f), sumHigh1 = vdupq_n_f32(0.0f);
        for (int y = 0; y < height; ++y) {
            const auto* cursor = src + y * inputWidth * 8;
            int x = 0;
            for (; x + 1 < width; x += 2, cursor += 16) {
                auto value = vld1q_f16(cursor);
                auto value1 = vld1q_f16(cursor + 8);
                sumLow = vaddq_f32(sumLow, vcvt_f32_f16(vget_low_f16(value)));
                sumHigh = vaddq_f32(sumHigh, vcvt_f32_f16(vget_high_f16(value)));
                sumLow1 = vaddq_f32(sumLow1, vcvt_f32_f16(vget_low_f16(value1)));
                sumHigh1 = vaddq_f32(sumHigh1, vcvt_f32_f16(vget_high_f16(value1)));
            }
            for (; x < width; ++x, cursor += 8) {
                auto value = vld1q_f16(cursor);
                sumLow = vaddq_f32(sumLow, vcvt_f32_f16(vget_low_f16(value)));
                sumHigh = vaddq_f32(sumHigh, vcvt_f32_f16(vget_high_f16(value)));
            }
        }
        sumLow = vmulq_n_f32(vaddq_f32(sumLow, sumLow1), scale);
        sumHigh = vmulq_n_f32(vaddq_f32(sumHigh, sumHigh1), scale);
        vst1q_f16(dst, vcombine_f16(vcvt_f16_f32(sumLow), vcvt_f16_f32(sumHigh)));
    };
    auto poolPad = [=](int oh, int ow) {
        const int ih = oh * strideHeight - padHeight;
        const int iw = ow * strideWidth - padWidth;
        const int hStart = ALIMAX(ih, 0), hEnd = ALIMIN(ih + kernelHeight, inputHeight);
        const int wStart = ALIMAX(iw, 0), wEnd = ALIMIN(iw + kernelWidth, inputWidth);
        auto dst = output + (oh * outputWidth + ow) * 8;
        if (hStart >= hEnd || wStart >= wEnd) {
            pool(input, dst, 0, 0, 0.0f);
            return;
        }
        int count = (hEnd - hStart) * (wEnd - wStart);
        if (countType == MNN::AvgPoolCountType_INCLUDE_PADDING) {
            count = (ALIMIN(ih + kernelHeight, inputHeight + padHeight) - ih) *
                    (ALIMIN(iw + kernelWidth, inputWidth + padWidth) - iw);
        }
        pool(input + (hStart * inputWidth + wStart) * 8, dst, wEnd - wStart, hEnd - hStart,
             count > 0 ? 1.0f / count : 0.0f);
    };
    int left = 0, right = outputWidth;
    for (; left < outputWidth && left * strideWidth < padWidth; ++left) {
    }
    for (; right > left && (right - 1) * strideWidth - padWidth + kernelWidth > inputWidth; --right) {
    }
    const float scale = 1.0f / (kernelWidth * kernelHeight);
    for (int oh = 0; oh < outputHeight; ++oh) {
        const int ih = oh * strideHeight - padHeight;
        int middleBegin = left, middleEnd = right;
        if (ih < 0 || ih + kernelHeight > inputHeight) {
            middleBegin = middleEnd = outputWidth;
        }
        int ow = 0;
        for (; ow < middleBegin; ++ow) {
            poolPad(oh, ow);
        }
        if (ow < middleEnd) {
            const auto* src = input + (ih * inputWidth + ow * strideWidth - padWidth) * 8;
            auto dst = output + (oh * outputWidth + ow) * 8;
            for (; ow < middleEnd; ++ow, src += strideWidth * 8, dst += 8) {
                pool(src, dst, kernelWidth, kernelHeight, scale);
            }
        }
        for (; ow < outputWidth; ++ow) {
            poolPad(oh, ow);
        }
    }
}

extern "C" {
// (UP_DIV(l,8), e, 8) -> (UP_DIV(e,eP), l, eP)
void Arm82MNNPackForMatMul_A(float* destOrigin, float const** sourceGroup, const int32_t* info, const int32_t* el);
// void MNNPackTransposeInt16C8(int16_t* dst, const int16_t* src, size_t area, size_t depth, int32_t* areaOffset);

// C(UP_DIV(h,8), e, h8) = B(UP_DIV(h,hP), l, hP) * A(l, eP), hP = 24
// parameter: [aStride, l, h, cStride, bExtraStride]
// aStride in parameter is deprecated (useless), but for code clean, just retain it
void MNNPackedMatMulFP16(float* C, const float* A, const float* B, const size_t* parameter, const float* postParameters, const float* bias, const float* k, const float* b);

// C(UP_DIV(h,8), e, h8) = B(UP_DIV(h,hP), l, hP) * A(l, e), hP = 24, e >= 1
// parameter: [aStride, l, h, cStride, bExtraStride]
void MNNPackedMatMulRemainFP16(float* C, const float* A, const float* B, size_t eSize, const size_t* parameter, const float* postParameters, const float* bias, const float* k, const float* b);


#ifdef __aarch64__
#ifdef MNN_LOW_MEMORY
void MNNAbsMaxFP16_Pack8(const float* source, float* absmax, size_t src_depth_quad, size_t realSize, int pack);
void MNNAbsMaxFP16_Pack4(const float* source, float* absmax, size_t src_depth_quad, size_t realSize, int pack);
void MNNQuantScaleFP16(float* sum, float* absmax, float* quant_scale, float* dequant_scale, size_t thread, size_t batch);
void MNNDynamicQuantFP16_Pack8(const float* src, int8_t* dst, const float* scale, size_t src_depth_quad, size_t realSize, const float* bias, size_t pack);
void MNNDynamicQuantFP16_Pack4(const float* src, int8_t* dst, const float* scale, size_t src_depth_quad, size_t realSize, const float* bias, size_t pack);
void MNNGeneralIm2col_Arm82(float* destOrigin, float const** sourceGroup, const int32_t* info, const int32_t* el, int32_t LP, int32_t pack);
void MNNGeneralIm2col_Arm86(float* destOrigin, float const** sourceGroup, const int32_t* info, const int32_t* el, int32_t LP, int32_t pack);
#ifdef MNN_SME2
void MNNGeneralIm2col_Fp16Sme2(float* destOrigin, float const** sourceGroup, const int32_t* info, const int32_t* el, int32_t LP, int32_t pack);
#endif
void MNNLocalMinMaxFP16_Pack4(float* dstMin, float* dstMax, const float* source, size_t blockNum, size_t blockLU, size_t EP, size_t LP, size_t loadDstBuffer);
void MNNLocalMinMaxFP16_Pack8(float* dstMin, float* dstMax, const float* source, size_t blockNum, size_t blockLU, size_t EP, size_t LP, size_t loadDstBuffer);
#endif // MNN_LOW_MEMORY
void CountMinMaxValue_FP16(float* source, float* minVal, float* maxVal, size_t sizeQuad);
#ifdef MNN_SME2
void MNNPackedMatMulRemainFP16_SME2(float* C, const float* A, const float* B, size_t eSize, const size_t* parameter, const float* postParameters, const float* bias, const float* k, const float* b);
#endif
#endif

#if defined(__aarch64__)

void MNNDepthwiseConvFastKernelFP16(float* dst, const float* src, const float* weight, size_t width, size_t src_w_setup,
                                    size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step, size_t height,
                                    size_t srcHStep, size_t dstHStep, const float* bias, const float* parameters);
void MNNRoPEInterleavedComputeFP16(void* dst, const void* src, const void* cosRow, const void* sinRow, int numHead,
                                   int headDim, int ropeCutHeadDim);
void MNNRoPEComputeFP16(void* dst, const void* src, const void* cosEven, const void* cosOdd, const void* sinEven,
                        const void* sinOdd, int numHead, int headDim, int ropeCutHeadDim);
#endif
void MNNRouteSigmoidFP16(const FLOAT16* src, const FLOAT16* bias, FLOAT16* probs, float* scores, int rowSize,
                         int numRows);
void MNNVectorTop1FP16(const FLOAT16* input, FLOAT16* maxValue, int32_t* maxIndex, size_t count);
void findTopKFP16(int32_t rowSize, int32_t numRows, const FLOAT16* data, int32_t k, int32_t* outputIndexes,
                  FLOAT16* outputValues, bool largest);

void MNNConvRunForLineDepthwiseFP16(float* dst, const float* src, const float* weight, size_t width, size_t src_w_setup,
                                size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step, size_t height, size_t srcHStep, size_t dstHStep);

// LinearAttention fp16 kernels
void MNNRankOneUpdateFp16(float* S, const float* k, const float* delta, size_t dk, size_t dv);
void MNNDualMatVecFp16(const float* S, const float* k, const float* q, float* out_k, float* out_q, size_t dk, size_t dv);
void MNNDecayRankOneUpdateFp16(float* S, const float* k, const float* delta, float decay, size_t dk, size_t dv);
}

#if defined(__aarch64__) && defined(MNN_USE_NEON)
// ──────────────────────────────────────────────────────────────────────────
// MNNFusedGatedDeltaFp16 — FP16 specialization of the fused gated-delta-rule
// kernel. See documentation in CommonOptFunction.h for the math.
//
// Pointers are typed `float*` for ABI uniformity with the FP32 version (the
// dispatch table holds a single function pointer signature), but the
// underlying memory is fp16. d_v is processed in chunks of 32 (= 4 v.8h
// registers per accumulator) to keep all per-chunk state in registers,
// which matters at d_v=128 where holding both out_k and out_q for the
// whole row would otherwise exceed the 32 NEON v register budget.
// ──────────────────────────────────────────────────────────────────────────
// BUG FIX (bugfix/linear-attn-fp16): The previous implementation used fp16
// accumulators throughout (float16x8_t + vfmaq_f16 / vmulq_f16 / vsubq_f16).
// For Qwen3.5's linear_attention the state matrix S is recurrent -- errors
// from each timestep's k·k^T rank-1 update compound over prefill (thousands
// of tokens) and decode.  fp16 (10-bit mantissa) cannot represent the
// accumulated sum accurately; the state drifts toward a degenerate rank
// structure and the model starts emitting repetitive tokens on decode
// ("edge devices and edge devices", "The output is the output of the model").
//
// This rewrite keeps fp16 storage (S / k / q / v / out) but promotes ALL
// arithmetic to fp32 via vcvt_f32_f16 / vcvt_f16_f32 in-loop.  The chunk
// size drops from 32 to 16 to keep a full column strip of fp32 accumulators
// (4 x float32x4_t = 16 elements) in registers.  Compared to the fp16 path
// this costs 2 vcvt insns per 4 fp16 loads and doubles the register
// pressure for accumulators, but eliminates the drift entirely -- and
// scalars decay/beta/kq stay fp32 rather than being narrowed to fp16.
//
// Follows the fp32 MNNFusedGatedDeltaDefault layout in CommonOptFunction.cpp
// but replaces vld1q_f32 with vcvt_f32_f16(vld1_f16(...)) on load and
// vst1_f32 with vst1_f16(vcvt_f16_f32(...)) on store.
static void MNNFusedGatedDeltaFp16(float* S_, const float* k_, const float* q_, const float* v_, float* out_,
                                   float decay, float beta, float kq, size_t dk, size_t dv) {
    auto S = reinterpret_cast<__fp16*>(S_);
    auto k = reinterpret_cast<const __fp16*>(k_);
    auto q = reinterpret_cast<const __fp16*>(q_);
    auto vIn = reinterpret_cast<const __fp16*>(v_);
    auto out = reinterpret_cast<__fp16*>(out_);

    const float32x4_t vDecay = vdupq_n_f32(decay);
    const float32x4_t vBeta = vdupq_n_f32(beta);
    const float32x4_t vKq = vdupq_n_f32(kq);

    const size_t kChunk = 16;
    size_t j = 0;
    for (; j + kChunk <= dv; j += kChunk) {
        // ── Pass 1: out_k = S^T @ k, out_q = S^T @ q for this column chunk (fp32 accum) ──
        float32x4_t ok0 = vdupq_n_f32(0.0f), ok1 = vdupq_n_f32(0.0f);
        float32x4_t ok2 = vdupq_n_f32(0.0f), ok3 = vdupq_n_f32(0.0f);
        float32x4_t oq0 = vdupq_n_f32(0.0f), oq1 = vdupq_n_f32(0.0f);
        float32x4_t oq2 = vdupq_n_f32(0.0f), oq3 = vdupq_n_f32(0.0f);
        for (size_t i = 0; i < dk; ++i) {
            const float ki = static_cast<float>(k[i]);
            const float qi = static_cast<float>(q[i]);
            const __fp16* row = S + i * dv + j;
            float32x4_t s0 = vcvt_f32_f16(vld1_f16(row));
            float32x4_t s1 = vcvt_f32_f16(vld1_f16(row + 4));
            float32x4_t s2 = vcvt_f32_f16(vld1_f16(row + 8));
            float32x4_t s3 = vcvt_f32_f16(vld1_f16(row + 12));
            ok0 = vfmaq_n_f32(ok0, s0, ki);
            ok1 = vfmaq_n_f32(ok1, s1, ki);
            ok2 = vfmaq_n_f32(ok2, s2, ki);
            ok3 = vfmaq_n_f32(ok3, s3, ki);
            oq0 = vfmaq_n_f32(oq0, s0, qi);
            oq1 = vfmaq_n_f32(oq1, s1, qi);
            oq2 = vfmaq_n_f32(oq2, s2, qi);
            oq3 = vfmaq_n_f32(oq3, s3, qi);
        }

        // ── Inline analytic correction (fp32 regs) ──
        float32x4_t v0 = vcvt_f32_f16(vld1_f16(vIn + j));
        float32x4_t v1 = vcvt_f32_f16(vld1_f16(vIn + j + 4));
        float32x4_t v2 = vcvt_f32_f16(vld1_f16(vIn + j + 8));
        float32x4_t v3 = vcvt_f32_f16(vld1_f16(vIn + j + 12));
        // delta = beta * (v - decay * out_k)
        float32x4_t d0 = vmulq_f32(vBeta, vsubq_f32(v0, vmulq_f32(vDecay, ok0)));
        float32x4_t d1 = vmulq_f32(vBeta, vsubq_f32(v1, vmulq_f32(vDecay, ok1)));
        float32x4_t d2 = vmulq_f32(vBeta, vsubq_f32(v2, vmulq_f32(vDecay, ok2)));
        float32x4_t d3 = vmulq_f32(vBeta, vsubq_f32(v3, vmulq_f32(vDecay, ok3)));
        // out = decay * out_q + kq * delta
        float32x4_t o0 = vfmaq_f32(vmulq_f32(vDecay, oq0), vKq, d0);
        float32x4_t o1 = vfmaq_f32(vmulq_f32(vDecay, oq1), vKq, d1);
        float32x4_t o2 = vfmaq_f32(vmulq_f32(vDecay, oq2), vKq, d2);
        float32x4_t o3 = vfmaq_f32(vmulq_f32(vDecay, oq3), vKq, d3);
        vst1_f16(out + j, vcvt_f16_f32(o0));
        vst1_f16(out + j + 4, vcvt_f16_f32(o1));
        vst1_f16(out + j + 8, vcvt_f16_f32(o2));
        vst1_f16(out + j + 12, vcvt_f16_f32(o3));

        // ── Pass 2: S = decay * S + k ⊗ delta (delta d0..d3 still in fp32 regs) ──
        for (size_t i2 = 0; i2 < dk; ++i2) {
            const float ki2 = static_cast<float>(k[i2]);
            __fp16* row = S + i2 * dv + j;
            float32x4_t s0 = vcvt_f32_f16(vld1_f16(row));
            float32x4_t s1 = vcvt_f32_f16(vld1_f16(row + 4));
            float32x4_t s2 = vcvt_f32_f16(vld1_f16(row + 8));
            float32x4_t s3 = vcvt_f32_f16(vld1_f16(row + 12));
            float32x4_t r0 = vfmaq_n_f32(vmulq_f32(vDecay, s0), d0, ki2);
            float32x4_t r1 = vfmaq_n_f32(vmulq_f32(vDecay, s1), d1, ki2);
            float32x4_t r2 = vfmaq_n_f32(vmulq_f32(vDecay, s2), d2, ki2);
            float32x4_t r3 = vfmaq_n_f32(vmulq_f32(vDecay, s3), d3, ki2);
            vst1_f16(row, vcvt_f16_f32(r0));
            vst1_f16(row + 4, vcvt_f16_f32(r1));
            vst1_f16(row + 8, vcvt_f16_f32(r2));
            vst1_f16(row + 12, vcvt_f16_f32(r3));
        }
    }

    // ── Scalar tail (defensive; d_v < 16 remainder) ──
    for (; j < dv; ++j) {
        float ok = 0.0f, oq = 0.0f;
        for (size_t i = 0; i < dk; ++i) {
            float s = (float)S[i * dv + j];
            ok += s * (float)k[i];
            oq += s * (float)q[i];
        }
        float delta_j = beta * ((float)vIn[j] - decay * ok);
        out[j] = (__fp16)(decay * oq + kq * delta_j);
        for (size_t i = 0; i < dk; ++i) {
            float s = (float)S[i * dv + j];
            S[i * dv + j] = (__fp16)(decay * s + (float)k[i] * delta_j);
        }
    }
}

// BUG FIX (bugfix/linear-attn-fp16): same as MNNFusedGatedDeltaFp16 above but
// for the decode-path helpers.  The original asm implementations in
// MNNRankOneUpdateFp16.S accumulate in fp16, which drifts across ~60 decode
// steps and produces repetitive tokens even after the prefill state is
// clean.  These C++ replacements override the asm assignments below.
static void MNNDualMatVecFp16_Fp32Accum(const float* S_, const float* k_, const float* q_, float* out_k_,
                                         float* out_q_, size_t dk, size_t dv) {
    auto S = reinterpret_cast<const __fp16*>(S_);
    auto k = reinterpret_cast<const __fp16*>(k_);
    auto q = reinterpret_cast<const __fp16*>(q_);
    auto out_k = reinterpret_cast<__fp16*>(out_k_);
    auto out_q = reinterpret_cast<__fp16*>(out_q_);
    size_t j = 0;
    for (; j + 4 <= dv; j += 4) {
        float32x4_t ok = vdupq_n_f32(0.0f);
        float32x4_t oq = vdupq_n_f32(0.0f);
        for (size_t i = 0; i < dk; ++i) {
            float32x4_t s = vcvt_f32_f16(vld1_f16(S + i * dv + j));
            ok = vfmaq_n_f32(ok, s, static_cast<float>(k[i]));
            oq = vfmaq_n_f32(oq, s, static_cast<float>(q[i]));
        }
        vst1_f16(out_k + j, vcvt_f16_f32(ok));
        vst1_f16(out_q + j, vcvt_f16_f32(oq));
    }
    for (; j < dv; ++j) {
        float ok = 0.0f, oq = 0.0f;
        for (size_t i = 0; i < dk; ++i) {
            float s = static_cast<float>(S[i * dv + j]);
            ok += s * static_cast<float>(k[i]);
            oq += s * static_cast<float>(q[i]);
        }
        out_k[j] = static_cast<__fp16>(ok);
        out_q[j] = static_cast<__fp16>(oq);
    }
}

static void MNNDecayRankOneUpdateFp16_Fp32Accum(float* S_, const float* k_, const float* delta_, float decay,
                                                 size_t dk, size_t dv) {
    auto S = reinterpret_cast<__fp16*>(S_);
    auto k = reinterpret_cast<const __fp16*>(k_);
    auto delta = reinterpret_cast<const __fp16*>(delta_);
    const float32x4_t vDecay = vdupq_n_f32(decay);
    for (size_t i = 0; i < dk; ++i) {
        float k_val = static_cast<float>(k[i]);
        __fp16* row = S + i * dv;
        size_t j = 0;
        for (; j + 4 <= dv; j += 4) {
            float32x4_t s = vcvt_f32_f16(vld1_f16(row + j));
            float32x4_t d = vcvt_f32_f16(vld1_f16(delta + j));
            float32x4_t r = vfmaq_n_f32(vmulq_f32(vDecay, s), d, k_val);
            vst1_f16(row + j, vcvt_f16_f32(r));
        }
        for (; j < dv; ++j) {
            row[j] = static_cast<__fp16>(decay * static_cast<float>(row[j]) + k_val * static_cast<float>(delta[j]));
        }
    }
}

// Keep the four-way FP32 reduction and division order of flat MNNNorm.
// Traverse each C8 block across the token tile before moving to the next block.
// Residual output is write-only; normalization uses the unrounded FP32 sum.
template <size_t kTokenTile>
static void MNNNormPackedFp16Rms16Impl(float* normOut_, float* sumOut_, const float* source_, const float* residual_,
                                 const float* gamma, const float* beta, float epsilon, size_t batch, size_t channels,
                                 bool RMSNorm, int tId, int threadNumber) {
    MNN_ASSERT(RMSNorm && channels > 0 && channels % 16 == 0);
    MNN_ASSERT((residual_ == nullptr) == (sumOut_ == nullptr));
    constexpr size_t kPack = 8;
    auto normOut = reinterpret_cast<__fp16*>(normOut_);
    auto sumOut = reinterpret_cast<__fp16*>(sumOut_);
    auto source = reinterpret_cast<const __fp16*>(source_);
    auto residual = reinterpret_cast<const __fp16*>(residual_);
    const size_t tileCount = UP_DIV(batch, kTokenTile);
    const size_t blockStride = batch * kPack;
    const bool affine = gamma != nullptr && beta != nullptr;
    const auto channelCount = vdup_n_f32(static_cast<float>(channels));
    const auto epsilonVec = vdup_n_f32(epsilon);
    const auto one = vdup_n_f32(1.0f);
    const auto minFp16 = vdupq_n_f32(-65504.0f);
    const auto maxFp16 = vdupq_n_f32(65504.0f);
    const auto minOutput = vdupq_n_f16(-65504.0f);
    const auto maxOutput = vdupq_n_f16(65504.0f);
    auto loadExact = [&](size_t offset) {
        auto input = vld1q_f16(source + offset);
        float32x4x2_t value = {vcvt_f32_f16(vget_low_f16(input)), vcvt_f32_f16(vget_high_f16(input))};
        if (residual != nullptr) {
            auto addend = vld1q_f16(residual + offset);
            value.val[0] = vaddq_f32(value.val[0], vcvt_f32_f16(vget_low_f16(addend)));
            value.val[1] = vaddq_f32(value.val[1], vcvt_f32_f16(vget_high_f16(addend)));
        }
        return value;
    };
    for (size_t tile = tId; tile < tileCount; tile += threadNumber) {
        const size_t tokenBase = tile * kTokenTile;
        const size_t tokenCount = ALIMIN(kTokenTile, batch - tokenBase);
        // Fixed-size initialization, with no runtime token/lane clearing loops.
        float32x4_t accum0[kTokenTile] = {};
        float32x4_t accum1[kTokenTile] = {};
        float32x4_t accum2[kTokenTile] = {};
        float32x4_t accum3[kTokenTile] = {};
        auto accumulateBlock = [&](size_t offset, float32x4_t* accLo, float32x4_t* accHi) {
            for (size_t token = 0; token < tokenCount; ++token, offset += kPack) {
                auto value = loadExact(offset);
                auto lo = value.val[0];
                auto hi = value.val[1];
                if (residual != nullptr) {
                    // Saturate only the residual output, not the FP32 statistics.
                    vst1_f16(sumOut + offset, vcvt_f16_f32(vminq_f32(vmaxq_f32(lo, minFp16), maxFp16)));
                    vst1_f16(sumOut + offset + 4, vcvt_f16_f32(vminq_f32(vmaxq_f32(hi, minFp16), maxFp16)));
                }
                accLo[token] = vmlaq_f32(accLo[token], lo, lo);
                accHi[token] = vmlaq_f32(accHi[token], hi, hi);
            }
        };
        size_t offset = tokenBase * kPack;
        for (size_t channel = 0; channel < channels; channel += 16, offset += 2 * blockStride) {
            accumulateBlock(offset, accum0, accum1);
            accumulateBlock(offset + blockStride, accum2, accum3);
        }
        float invStds[kTokenTile];
        for (size_t token = 0; token < tokenCount; ++token) {
            auto sum = vaddq_f32(vaddq_f32(accum0[token], accum1[token]), vaddq_f32(accum2[token], accum3[token]));
            float squareSum = vaddvq_f32(sum);
            // Do not replace division with reciprocal multiplication: FP16 rounding depends on it.
            auto variance = vadd_f32(vdiv_f32(vdup_n_f32(squareSum), channelCount), epsilonVec);
            invStds[token] = vget_lane_f32(vdiv_f32(one, vsqrt_f32(variance)), 0);
        }
        offset = tokenBase * kPack;
        for (size_t channel = 0; channel < channels; channel += kPack, offset += blockStride) {
            float32x4_t gLo, gHi, bLo, bHi;
            if (affine) {
                gLo = vld1q_f32(gamma + channel);
                gHi = vld1q_f32(gamma + channel + 4);
                bLo = vld1q_f32(beta + channel);
                bHi = vld1q_f32(beta + channel + 4);
            }
            size_t tokenOffset = offset;
            for (size_t token = 0; token < tokenCount; ++token, tokenOffset += kPack) {
                auto value = loadExact(tokenOffset);
                auto lo = vmulq_n_f32(value.val[0], invStds[token]);
                auto hi = vmulq_n_f32(value.val[1], invStds[token]);
                if (affine) {
                    lo = vmlaq_f32(bLo, lo, gLo);
                    hi = vmlaq_f32(bHi, hi, gHi);
                }
                // Match the flat path's MNNFp32ToLowp saturation after affine as well.
                auto output = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
                vst1q_f16(normOut + tokenOffset, vminq_f16(vmaxq_f16(output, minOutput), maxOutput));
            }
        }
    }
}

static void MNNNormPackedFp16Rms16(float* normOut, float* sumOut, const float* source, const float* residual,
                                 const float* gamma, const float* beta, float epsilon, size_t batch, size_t channels,
                                 bool RMSNorm, int tId, int threadNumber) {
    // Keep small batches distributed across threads; larger tiles improve C8 locality.
    if (batch < 32) {
        MNNNormPackedFp16Rms16Impl<4>(normOut, sumOut, source, residual, gamma, beta, epsilon, batch, channels,
                                    RMSNorm, tId, threadNumber);
    } else {
        MNNNormPackedFp16Rms16Impl<8>(normOut, sumOut, source, residual, gamma, beta, epsilon, batch, channels,
                                    RMSNorm, tId, threadNumber);
    }
}

// fp16 counterpart of MNNNormPackedFloat<Pack>, pack = 8.  Pointers are typed
// `float*` for ABI uniformity with the fp32 slot; the memory is fp16 except for
// gamma/beta, which CPULayerNorm keeps fp32 in every precision mode.
//   source, residual  [UP_DIV(channels,8), batch, 8] fp16  addends, inputs[0..1]
//   sumOut            [UP_DIV(channels,8), batch, 8] fp16  their sum, outputs[0]
//   normOut           [UP_DIV(channels,8), batch, 8] fp16  normalized, outputs[1]
//   gamma, beta       [channels]                    fp32  optional affine pair
// residual/sumOut are an optional pair: both null for the plain 1-in/1-out form,
// where source is normalized straight into normOut.
//
// sumOut is write-only: every statistic and normOut itself come from the fp32
// sum recomputed by loadExact*, never from the fp16-rounded value stored there.
static void MNNNormPackedFp16(float* normOut_, float* sumOut_, const float* source_, const float* residual_,
                              const float* gamma, const float* beta, float epsilon, size_t batch, size_t channels,
                              bool RMSNorm, int tId, int threadNumber) {
    MNN_ASSERT((residual_ == nullptr) == (sumOut_ == nullptr));
    MNN_ASSERT(threadNumber > 0);
    if (RMSNorm && channels > 0 && channels % 16 == 0) {
        MNNNormPackedFp16Rms16(normOut_, sumOut_, source_, residual_, gamma, beta, epsilon, batch, channels, RMSNorm,
                               tId, threadNumber);
        return;
    }
    constexpr size_t kPack = 8;
    constexpr size_t kTokenTile = 4;
    auto normOut = reinterpret_cast<__fp16*>(normOut_);
    auto sumOut = reinterpret_cast<__fp16*>(sumOut_);
    auto source = reinterpret_cast<const __fp16*>(source_);
    auto residual = reinterpret_cast<const __fp16*>(residual_);

    const size_t fullBlocks = channels / kPack;
    const size_t remain = channels - fullBlocks * kPack;
    const size_t tileCount = UP_DIV(batch, kTokenTile);
    const bool affine = gamma != nullptr && beta != nullptr;
    const float invChannels = 1.0f / static_cast<float>(channels);
    // RMSNorm needs no mean, so pass 1 can accumulate the squares itself and pass 2
    // drops out; the fp32 recompute in pass 3 then costs no more loads than a
    // read-back of sumOut would have.
    const bool squaresFromPass1 = RMSNorm && residual != nullptr;
    // Match MNNQuantizeFP16 when storing the residual output. Keep the original
    // FP32 values for all statistics and normalization.
    const auto minFp16 = vdupq_n_f32(-65504.0f);
    const auto maxFp16 = vdupq_n_f32(65504.0f);

    auto loadExactPair = [&](size_t offset) {
        float32x4_t value = vcvt_f32_f16(vld1_f16(source + offset));
        if (residual != nullptr) {
            value = vaddq_f32(value, vcvt_f32_f16(vld1_f16(residual + offset)));
        }
        return value;
    };
    auto loadExactLane = [&](size_t index) {
        float value = static_cast<float>(source[index]);
        if (residual != nullptr) {
            value += static_cast<float>(residual[index]);
        }
        return value;
    };

    for (size_t tile = static_cast<size_t>(tId); tile < tileCount; tile += static_cast<size_t>(threadNumber)) {
        const size_t tokenBase = tile * kTokenTile;
        const size_t tokenCount = ALIMIN(kTokenTile, batch - tokenBase);
        float means[kTokenTile] = {0.0f, 0.0f, 0.0f, 0.0f};
        float32x4_t squareAcc[kTokenTile] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                            vdupq_n_f32(0.0f)};
        float squareSums[kTokenTile] = {0.0f, 0.0f, 0.0f, 0.0f};

        // ── Pass 1: store source + residual into `sumOut`, and accumulate either the
        //    mean (LayerNorm) or the squares (RMSNorm).  Skipped entirely for the hot
        //    RMSNorm-without-residual case.
        if (residual != nullptr || !RMSNorm) {
            float32x4_t meanAcc[kTokenTile] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                              vdupq_n_f32(0.0f)};
            for (size_t block = 0; block < fullBlocks; ++block) {
                for (size_t token = 0; token < tokenCount; ++token) {
                    const size_t offset = (block * batch + tokenBase + token) * kPack;
                    float32x4_t lo = loadExactPair(offset);
                    float32x4_t hi = loadExactPair(offset + 4);
                    if (residual != nullptr) {
                        vst1_f16(sumOut + offset, vcvt_f16_f32(vminq_f32(vmaxq_f32(lo, minFp16), maxFp16)));
                        vst1_f16(sumOut + offset + 4, vcvt_f16_f32(vminq_f32(vmaxq_f32(hi, minFp16), maxFp16)));
                    }
                    if (squaresFromPass1) {
                        squareAcc[token] = vfmaq_f32(squareAcc[token], lo, lo);
                        squareAcc[token] = vfmaq_f32(squareAcc[token], hi, hi);
                    } else if (!RMSNorm) {
                        meanAcc[token] = vaddq_f32(meanAcc[token], vaddq_f32(lo, hi));
                    }
                }
            }
            for (size_t token = 0; token < tokenCount; ++token) {
                means[token] = vaddvq_f32(meanAcc[token]);
            }
            if (remain > 0) {
                for (size_t token = 0; token < tokenCount; ++token) {
                    const size_t offset = (fullBlocks * batch + tokenBase + token) * kPack;
                    for (size_t lane = 0; lane < remain; ++lane) {
                        const float value = loadExactLane(offset + lane);
                        if (residual != nullptr) {
                            const float saturated =
                                value > 65504.0f ? 65504.0f : (value < -65504.0f ? -65504.0f : value);
                            sumOut[offset + lane] = static_cast<__fp16>(saturated);
                        }
                        if (squaresFromPass1) {
                            squareSums[token] += value * value;
                        } else if (!RMSNorm) {
                            means[token] += value;
                        }
                    }
                    if (sumOut != nullptr) {
                        for (size_t lane = remain; lane < kPack; ++lane) {
                            sumOut[offset + lane] = static_cast<__fp16>(0.0f);
                        }
                    }
                }
            }
            if (!RMSNorm) {
                for (size_t token = 0; token < tokenCount; ++token) {
                    means[token] *= invChannels;
                }
            }
        }

        float32x4_t meanVec[kTokenTile];
        for (size_t token = 0; token < tokenCount; ++token) {
            meanVec[token] = vdupq_n_f32(means[token]);
        }

        // ── Pass 2: sum of squared deviations, unless pass 1 already has them.
        if (!squaresFromPass1) {
            for (size_t block = 0; block < fullBlocks; ++block) {
                for (size_t token = 0; token < tokenCount; ++token) {
                    const size_t offset = (block * batch + tokenBase + token) * kPack;
                    float32x4_t lo = vsubq_f32(loadExactPair(offset), meanVec[token]);
                    float32x4_t hi = vsubq_f32(loadExactPair(offset + 4), meanVec[token]);
                    squareAcc[token] = vfmaq_f32(squareAcc[token], lo, lo);
                    squareAcc[token] = vfmaq_f32(squareAcc[token], hi, hi);
                }
            }
            if (remain > 0) {
                for (size_t token = 0; token < tokenCount; ++token) {
                    const size_t offset = (fullBlocks * batch + tokenBase + token) * kPack;
                    for (size_t lane = 0; lane < remain; ++lane) {
                        const float diff = loadExactLane(offset + lane) - means[token];
                        squareSums[token] += diff * diff;
                    }
                }
            }
        }
        float invStds[kTokenTile] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t token = 0; token < tokenCount; ++token) {
            const float squareSum = squareSums[token] + vaddvq_f32(squareAcc[token]);
            invStds[token] = 1.0f / std::sqrt(squareSum * invChannels + epsilon);
        }

        // ── Pass 3: scale, affine, store.
        for (size_t block = 0; block < fullBlocks; ++block) {
            float32x4_t gammaLo, gammaHi, betaLo, betaHi;
            if (affine) {
                gammaLo = vld1q_f32(gamma + block * kPack);
                gammaHi = vld1q_f32(gamma + block * kPack + 4);
                betaLo = vld1q_f32(beta + block * kPack);
                betaHi = vld1q_f32(beta + block * kPack + 4);
            }
            for (size_t token = 0; token < tokenCount; ++token) {
                const size_t offset = (block * batch + tokenBase + token) * kPack;
                float32x4_t lo = vsubq_f32(loadExactPair(offset), meanVec[token]);
                float32x4_t hi = vsubq_f32(loadExactPair(offset + 4), meanVec[token]);
                lo = vmulq_n_f32(lo, invStds[token]);
                hi = vmulq_n_f32(hi, invStds[token]);
                if (affine) {
                    lo = vfmaq_f32(betaLo, lo, gammaLo);
                    hi = vfmaq_f32(betaHi, hi, gammaHi);
                }
                vst1_f16(normOut + offset, vcvt_f16_f32(lo));
                vst1_f16(normOut + offset + 4, vcvt_f16_f32(hi));
            }
        }
        if (remain > 0) {
            const size_t channelBase = fullBlocks * kPack;
            for (size_t token = 0; token < tokenCount; ++token) {
                const size_t offset = (fullBlocks * batch + tokenBase + token) * kPack;
                for (size_t lane = 0; lane < remain; ++lane) {
                    float value = (loadExactLane(offset + lane) - means[token]) * invStds[token];
                    if (affine) {
                        value = value * gamma[channelBase + lane] + beta[channelBase + lane];
                    }
                    normOut[offset + lane] = static_cast<__fp16>(value);
                }
                for (size_t lane = remain; lane < kPack; ++lane) {
                    normOut[offset + lane] = static_cast<__fp16>(0.0f);
                }
            }
        }
    }
}

// Decode-path (L=1) fused depthwise Conv1D(K=4) + SiLU over a contiguous
// channel range, following the same fp16-storage / fp32-accumulate rule as the
// kernels above. Layouts: state [channels][3] (vld3q deinterleave), weights
// [channels][4] (vld4q), x [channels] contiguous, out [channels]. SiLU runs in
// fp32 (MNNSiLuLowp) on a stack tile; dst must not alias src there, so two
// tiles are used.
static void MNNDecodeConv1DSiluK4Fp16(float* stateF, const float* xF, const float* wF, float* outF, int channels) {
    auto state = reinterpret_cast<__fp16*>(stateF);
    auto x = reinterpret_cast<const __fp16*>(xF);
    auto w = reinterpret_cast<const __fp16*>(wF);
    auto out = reinterpret_cast<__fp16*>(outF);
    constexpr int kTile = 256;
    float accBuf[kTile];
    float actBuf[kTile];
    for (int ch = 0; ch < channels; ch += kTile) {
        const int nblk = (channels - ch < kTile) ? (channels - ch) : kTile;
        int i = 0;
        for (; i + 8 <= nblk; i += 8) {
            float16x8x3_t s = vld3q_f16(state + 3 * (ch + i));
            float16x8x4_t ww = vld4q_f16(w + 4 * (ch + i));
            float16x8_t xv = vld1q_f16(x + ch + i);
            float32x4_t a0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(s.val[0])), vcvt_f32_f16(vget_low_f16(ww.val[0])));
            float32x4_t a1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(s.val[0])), vcvt_f32_f16(vget_high_f16(ww.val[0])));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(s.val[1])), vcvt_f32_f16(vget_low_f16(ww.val[1])));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(s.val[1])), vcvt_f32_f16(vget_high_f16(ww.val[1])));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(s.val[2])), vcvt_f32_f16(vget_low_f16(ww.val[2])));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(s.val[2])), vcvt_f32_f16(vget_high_f16(ww.val[2])));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(xv)), vcvt_f32_f16(vget_low_f16(ww.val[3])));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(xv)), vcvt_f32_f16(vget_high_f16(ww.val[3])));
            vst1q_f32(accBuf + i, a0);
            vst1q_f32(accBuf + i + 4, a1);
            float16x8x3_t ns;
            ns.val[0] = s.val[1];
            ns.val[1] = s.val[2];
            ns.val[2] = xv;
            vst3q_f16(state + 3 * (ch + i), ns);
        }
        for (; i < nblk; ++i) {
            __fp16* st = state + 3 * (ch + i);
            const __fp16* wc = w + 4 * (ch + i);
            const float xv = static_cast<float>(x[ch + i]);
            accBuf[i] = static_cast<float>(st[0]) * static_cast<float>(wc[0]) +
                        static_cast<float>(st[1]) * static_cast<float>(wc[1]) +
                        static_cast<float>(st[2]) * static_cast<float>(wc[2]) + xv * static_cast<float>(wc[3]);
            st[0] = st[1];
            st[1] = st[2];
            st[2] = x[ch + i];
        }
        MNNSiLuLowp(actBuf, accBuf, nblk);
        int j = 0;
        for (; j + 8 <= nblk; j += 8) {
            float32x4_t v0 = vld1q_f32(actBuf + j);
            float32x4_t v1 = vld1q_f32(actBuf + j + 4);
            vst1q_f16(out + ch + j, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
        }
        for (; j < nblk; ++j) {
            out[ch + j] = static_cast<__fp16>(actBuf[j]);
        }
    }
}
#endif // __aarch64__ && MNN_USE_NEON

namespace MNN {

#define FP16_SME2_MATMUL_EP 16
#define FP16_SME2_MATMUL_LP 2
#define FP16_SME2_MATMUL_HP 64

static void Sme2MNNGetMatMulPackMode(int* eP, int *lP, int* hP) {
    *hP = FP16_SME2_MATMUL_HP;
    *eP = FP16_SME2_MATMUL_EP;
    *lP = FP16_SME2_MATMUL_LP;
}

static void MNNMatrixAddFP16(FLOAT16* C, const FLOAT16* A, const FLOAT16* B, size_t widthC8, size_t cStride, size_t aStride, size_t bStride, size_t height) {
    for (int y = 0; y < height; ++y) {
        auto a = A + aStride * y, b = B + bStride * y;
        auto c = C + cStride * y;
        for (int x = 0; x < widthC8; ++x) {
            vst1q_f16(c + x * 8, vaddq_f16(vld1q_f16(a + x * 8), vld1q_f16(b + x * 8)));
        }
    }
}
static void MNNMatrixSubFP16(FLOAT16* C, const FLOAT16* A, const FLOAT16* B, size_t widthC8, size_t cStride, size_t aStride, size_t bStride, size_t height) {
    for (int y = 0; y < height; ++y) {
        auto a = A + aStride * y, b = B + bStride * y;
        auto c = C + cStride * y;
        for (int x = 0; x < widthC8; ++x) {
            vst1q_f16(c + x * 8, vsubq_f16(vld1q_f16(a + x * 8), vld1q_f16(b + x * 8)));
        }
    }
}
#if defined(__aarch64__)
static void ARM82CountMinMaxValue(float* source, float* minVal, float* maxVal, size_t size) {
    if (size % 8 == 0) {
        CountMinMaxValue_FP16(source, minVal, maxVal, size / 8);
    } else {
        auto remain = size - 8 * (size / 8);
        auto max_ = ((__fp16*)source)[0];
        auto min_ = max_;
        if (size >= 8) {
            CountMinMaxValue_FP16(source, minVal, maxVal, size / 8);
            max_ = ((__fp16*)maxVal)[0];
            min_ = ((__fp16*)minVal)[0];
        }
        auto srcPtr = reinterpret_cast<__fp16*>(source);
        while (remain) {
            max_ = ALIMAX(srcPtr[0], max_);
            min_ = ALIMIN(srcPtr[0], min_);
            srcPtr += 1;
            remain--;
        }
        reinterpret_cast<__fp16*>(minVal)[0] = min_;
        reinterpret_cast<__fp16*>(maxVal)[0] = max_;
    }
}
#ifdef MNN_SME2
//(float* C, const float* A, const float* B, const size_t* parameter, const float* postParameters, const float* bias)
static void MNNPackedMatMulFP16_SME2(float* C, const float* A, const float* B, const size_t* parameter, const float* postParameters, const float* bias, const float* k, const float* b) {
    MNNPackedMatMulRemainFP16_SME2(C, A, B, 16, parameter, postParameters, bias, k, b);
}
#endif

#if defined(MNN_SME2) && defined(MNN_SUPPORT_TRANSFORMER_FUSE) && defined(MNN_USE_NEON)
// NEON path for SME/NEON mixed Attention. It reads the [H/64, L/2, 64, 2] KV cache
// packed by the SME2 path and keeps the Arm82 FP16 output packing.
// e-rows are tiled by ET so the KV block is loaded and deinterleaved once per tile
// instead of once per e-row; per-row accumulation order is unchanged.
template <int ET>
static void MNNPackedMatMulRemainFP16WithSme2PackedB_E(float* C, const float* A, const float* B, size_t eSize,
                                                       const size_t* parameter) {
    const size_t aStride = parameter[0] / sizeof(FLOAT16);
    const size_t l = parameter[1];
    const size_t h = parameter[2];
    const size_t cStride = parameter[3] / sizeof(FLOAT16);
    const size_t bStride = UP_DIV(l, 2) * 128 + parameter[5] / sizeof(FLOAT16);
    const auto aPtr = reinterpret_cast<const FLOAT16*>(A);
    const auto bPtr = reinterpret_cast<const FLOAT16*>(B);
    auto cPtr = reinterpret_cast<FLOAT16*>(C);
    for (size_t e0 = 0; e0 < eSize; e0 += ET) {
        const int eN = static_cast<int>(ALIMIN(eSize - e0, static_cast<size_t>(ET)));
        size_t y = 0;
        for (; y + 8 <= h; y += 8) {
            float32x4_t sumLo[ET];
            float32x4_t sumHi[ET];
            for (int i = 0; i < ET; ++i) {
                sumLo[i] = vdupq_n_f32(0.0f);
                sumHi[i] = vdupq_n_f32(0.0f);
            }
            const auto bBase = bPtr + (y / 64) * bStride + (y % 64) * 2;
            for (size_t z = 0; z < l; z += 2) {
                const auto raw = reinterpret_cast<const uint16_t*>(bBase + z * 64);
                const auto raw0 = vld1q_u16(raw);
                const auto raw1 = vld1q_u16(raw + 8);
                const auto values0 = vreinterpretq_f16_u16(vuzp1q_u16(raw0, raw1));
                const auto values1 = vreinterpretq_f16_u16(vuzp2q_u16(raw0, raw1));
                const auto v0lo = vcvt_f32_f16(vget_low_f16(values0));
                const auto v0hi = vcvt_f32_f16(vget_high_f16(values0));
                const auto v1lo = vcvt_f32_f16(vget_low_f16(values1));
                const auto v1hi = vcvt_f32_f16(vget_high_f16(values1));
                for (int i = 0; i < ET; ++i) {
                    if (i < eN) {
                        const auto a = aPtr + (e0 + i) * 2 + (z / 2) * aStride;
                        const float a0 = static_cast<float>(a[0]);
                        const float a1 = static_cast<float>(a[1]);
                        // FMOPA rounds the pair's dot product before adding it to the tile.
                        const auto pairLo = vfmaq_n_f32(vmulq_n_f32(v0lo, a0), v1lo, a1);
                        const auto pairHi = vfmaq_n_f32(vmulq_n_f32(v0hi, a0), v1hi, a1);
                        sumLo[i] = vaddq_f32(sumLo[i], pairLo);
                        sumHi[i] = vaddq_f32(sumHi[i], pairHi);
                    }
                }
            }
            for (int i = 0; i < ET; ++i) {
                if (i < eN) {
                    vst1q_f16(cPtr + (y / 8) * cStride + (e0 + i) * 8,
                              vcombine_f16(vcvt_f16_f32(sumLo[i]), vcvt_f16_f32(sumHi[i])));
                }
            }
        }
        for (int i = 0; i < ET; ++i) {
            if (i >= eN) {
                break;
            }
            const size_t e = e0 + i;
            for (size_t yy = y; yy < h; ++yy) {
                float sum = 0.0f;
                const auto aBase = aPtr + e * 2;
                const auto bBase = bPtr + (yy / 64) * bStride + (yy % 64) * 2;
                for (size_t z = 0; z < l; z += 2) {
                    const auto weight = bBase + z * 64;
                    const auto a = aBase + (z / 2) * aStride;
                    const float pair = static_cast<float>(weight[0]) * static_cast<float>(a[0]) +
                                       static_cast<float>(weight[1]) * static_cast<float>(a[1]);
                    sum += pair;
                }
                cPtr[(yy / 8) * cStride + e * 8 + yy % 8] = static_cast<FLOAT16>(sum);
            }
        }
    }
}

static void MNNPackedMatMulRemainFP16WithSme2PackedB(float* C, const float* A, const float* B, size_t eSize,
                                                      const size_t* parameter, const float* postParameters,
                                                      const float* bias, const float* k, const float* b) {
    MNN_ASSERT(postParameters == nullptr && bias == nullptr && k == nullptr && b == nullptr);
    MNN_ASSERT(parameter[1] % 2 == 0);
    if (eSize <= 4) {
        MNNPackedMatMulRemainFP16WithSme2PackedB_E<4>(C, A, B, eSize, parameter);
        return;
    }
    MNNPackedMatMulRemainFP16WithSme2PackedB_E<8>(C, A, B, eSize, parameter);
}

static void MNNPackedMatMulFP16WithSme2PackedB(float* C, const float* A, const float* B, const size_t* parameter,
                                                const float* postParameters, const float* bias, const float* k,
                                                const float* b) {
    MNNPackedMatMulRemainFP16WithSme2PackedB(C, A, B, 16, parameter, postParameters, bias, k, b);
}

// Older Clang headers expose FML intrinsics only when enabled for the whole translation unit.
#if defined(__ARM_FEATURE_FP16_FML) || defined(vfmlalq_lane_low_f16)
#define MNN_ARM82_HAS_FP16_FML
template <int ET, int HT = 8>
#ifdef __clang__
__attribute__((target("fp16fml")))
#else
__attribute__((target("arch=armv8.2-a+fp16fml")))
#endif
static void
MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E(float* C, const float* A, const float* B, size_t eSize,
                                                 const size_t* parameter, const float* postParameters,
                                                 const float* bias, const float* k, const float* b) {
    MNN_ASSERT(postParameters == nullptr && bias == nullptr && k == nullptr && b == nullptr);
    const size_t aStride = parameter[0] / sizeof(FLOAT16);
    const size_t l = parameter[1];
    const size_t h = parameter[2];
    const size_t cStride = parameter[3] / sizeof(FLOAT16);
    const size_t bStride = UP_DIV(l, 2) * 128 + parameter[5] / sizeof(FLOAT16);
    const auto aPtr = reinterpret_cast<const FLOAT16*>(A);
    const auto bPtr = reinterpret_cast<const FLOAT16*>(B);
    auto cPtr = reinterpret_cast<FLOAT16*>(C);
    MNN_ASSERT(l % 2 == 0);
    for (size_t e0 = 0; e0 < eSize; e0 += ET) {
        const int eN = static_cast<int>(ALIMIN(eSize - e0, static_cast<size_t>(ET)));
        size_t y = 0;
        for (; y + HT <= h; y += HT) {
            float32x4_t sumLo[HT / 8][ET];
            float32x4_t sumHi[HT / 8][ET];
            for (int j = 0; j < HT / 8; ++j) {
                for (int i = 0; i < ET; ++i) {
                    sumLo[j][i] = vdupq_n_f32(0.0f);
                    sumHi[j][i] = vdupq_n_f32(0.0f);
                }
            }
            const auto bBase = bPtr + (y / 64) * bStride + (y % 64) * 2;
            for (size_t z = 0; z < l; z += 2) {
                for (int j = 0; j < HT / 8; ++j) {
                    const auto raw = reinterpret_cast<const uint16_t*>(bBase + z * 64 + j * 16);
                    const auto raw0 = vld1q_u16(raw);
                    const auto raw1 = vld1q_u16(raw + 8);
                    const auto values0 = vreinterpretq_f16_u16(vuzp1q_u16(raw0, raw1));
                    const auto values1 = vreinterpretq_f16_u16(vuzp2q_u16(raw0, raw1));
                    for (int i = 0; i < eN; ++i) {
                        const auto a = aPtr + (e0 + i) * 2 + (z / 2) * aStride;
                        const auto a0 = vdupq_n_f16(a[0]);
                        const auto a1 = vdupq_n_f16(a[1]);
                        const auto zero = vdupq_n_f32(0.0f);
                        const auto pairLo = vfmlalq_low_f16(vfmlalq_low_f16(zero, values0, a0), values1, a1);
                        const auto pairHi = vfmlalq_high_f16(vfmlalq_high_f16(zero, values0, a0), values1, a1);
                        sumLo[j][i] = vaddq_f32(sumLo[j][i], pairLo);
                        sumHi[j][i] = vaddq_f32(sumHi[j][i], pairHi);
                    }
                }
            }
            for (int j = 0; j < HT / 8; ++j) {
                for (int i = 0; i < ET; ++i) {
                    if (i < eN) {
                        vst1q_f16(cPtr + (y / 8 + j) * cStride + (e0 + i) * 8,
                                  vcombine_f16(vcvt_f16_f32(sumLo[j][i]), vcvt_f16_f32(sumHi[j][i])));
                    }
                }
            }
        }
        for (int i = 0; i < ET; ++i) {
            if (i >= eN) {
                break;
            }
            const size_t e = e0 + i;
            for (size_t yy = y; yy < h; ++yy) {
                float sum = 0.0f;
                const auto aBase = aPtr + e * 2;
                const auto bBase = bPtr + (yy / 64) * bStride + (yy % 64) * 2;
                for (size_t z = 0; z < l; z += 2) {
                    const auto weight = bBase + z * 64;
                    const auto a = aBase + (z / 2) * aStride;
                    const float pair = static_cast<float>(weight[0]) * static_cast<float>(a[0]) +
                                       static_cast<float>(weight[1]) * static_cast<float>(a[1]);
                    sum += pair;
                }
                cPtr[(yy / 8) * cStride + e * 8 + yy % 8] = static_cast<FLOAT16>(sum);
            }
        }
    }
}

static void MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal(float* C, const float* A, const float* B, size_t eSize,
                                                       const size_t* parameter, const float* postParameters,
                                                       const float* bias, const float* k, const float* b) {
    // Avoid turning an eight-column vector tail into scalar work with the wider tile.
    if (eSize == 2 && parameter[2] % 16 == 0) {
        MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<2, 16>(C, A, B, eSize, parameter, postParameters, bias, k, b);
        return;
    }
    if (eSize == 1) {
        MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<1>(C, A, B, eSize, parameter, postParameters, bias, k, b);
        return;
    }
    if (eSize == 2) {
        MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<2>(C, A, B, eSize, parameter, postParameters, bias, k, b);
        return;
    }
    MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<8>(C, A, B, eSize, parameter, postParameters, bias, k, b);
}

static void MNNPackedMatMulRemainFP16WithSme2PackedB_FmlalWide(float* C, const float* A, const float* B, size_t eSize,
                                                           const size_t* parameter, const float* postParameters,
                                                           const float* bias, const float* k, const float* b) {
    if (eSize == 2 && parameter[2] % 32 == 0) {
        MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<2, 32>(C, A, B, eSize, parameter, postParameters, bias, k, b);
        return;
    }
    MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal(C, A, B, eSize, parameter, postParameters, bias, k, b);
}

static void MNNPackedMatMulFP16WithSme2PackedB_Fmlal(float* C, const float* A, const float* B,
                                                      const size_t* parameter, const float* postParameters,
                                                      const float* bias, const float* k, const float* b) {
    MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal_E<8>(C, A, B, 16, parameter, postParameters, bias, k, b);
}
#endif
#endif
#else
static void ARM82CountMinMaxValue(float* source, float* minVal, float* maxVal, size_t size) {
    auto srcPtr = (FLOAT16*)source;
    auto minPtr = (FLOAT16*)minVal;
    auto maxPtr = (FLOAT16*)maxVal;
    auto max_ = srcPtr[0], min_ = srcPtr[0];
    for (int i = 1; i < size; ++i) {
        if (max_ < srcPtr[i]) {
            max_ = srcPtr[i];
        }
        if (min_ > srcPtr[i]) {
            min_ = srcPtr[i];
        }
    }
    minPtr[0] = min_;
    maxPtr[0] = max_;
}
#endif

static void Arm82MNNPackForMatMul_B(float* destC, const float* sourceC, size_t h, size_t kernelsize, size_t ic, bool transpose) {
    auto l = kernelsize * ic;
    auto dest = (int16_t*)destC;
    auto source = (int16_t*)sourceC;
    int ePack, lPack, hPack;
    Arm82MNNGetMatMulPackMode(&ePack, &lPack, &hPack);
    auto hP = (int)h / hPack;
    auto hR = (int)hP * hPack;
    if (hR != h) {
        ::memset(dest, 0, UP_DIV(h, hPack) * hPack * l * sizeof(FLOAT16));
    }
    if (!transpose) {
        for (int y = 0; y < hP; ++y) {
            auto destY = dest + y * hPack * l;
            auto sourceY = source + y * hPack;
            for (int x = 0; x < l; ++x) {
                ::memcpy(destY + hPack * x, sourceY + x * h, hPack * sizeof(FLOAT16));
            }
        }
        auto hRemain = h - hR;
        if (hRemain > 0) {
            auto destY = dest + hP * hPack * l;
            auto sourceY = source + hP * hPack;
            for (int x = 0; x < l; ++x) {
                ::memcpy(destY + hPack * x, sourceY + x * h, hRemain * sizeof(FLOAT16));
            }
        }
        return;
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < l; ++x) {
            dest[(y / hPack * l + x) * hPack + y % hPack] = source[y * l + x];
        }
    }
}

static void Sme2MNNPackForMatMul_B(float* destC, const float* sourceC, size_t h, size_t kernelsize, size_t ic ,bool transpose) {
    auto dest = (int16_t*)destC;
    auto source = (int16_t*)sourceC;
    int LP = FP16_SME2_MATMUL_LP;
    int HP = FP16_SME2_MATMUL_HP;
    auto l = kernelsize * ic;
    memset(dest, 0, ROUND_UP(h, HP) * ROUND_UP(ic, LP) * kernelsize * sizeof(FLOAT16));
    auto stride0 = ROUND_UP(ic, LP) * kernelsize * HP;
    auto stride1 = HP *  ROUND_UP(ic, LP);
    auto stride2 = HP * LP;

    size_t srcStride0 = l; // [h,k2,ic]->[hu,k2,ic/lp,hp,lp]
    size_t srcStride1 = 1;
    if (!transpose) { // [k2,ic,h]->[hu,k2,ic/lp,hp,lp]
        srcStride0 = 1;
        srcStride1 = h;
    }
    for (int y = 0; y < h; ++y) {
        auto yHu = y / HP;
        auto yHp = y % HP;
        for (int k = 0; k < kernelsize; ++k) {
            for (int x = 0; x < ic; ++x) {
                auto xLu = x / LP;
                auto xLp = x % LP;
                dest[yHu * stride0 + k * stride1 + xLu * stride2 + yHp * LP + xLp] = source[y * srcStride0 + (x + k * ic) * srcStride1];
            }
        }
    }
}

static void MNNScaleAndAddBiasFP16(FLOAT16* dst, const FLOAT16* src, const FLOAT16* bias, const FLOAT16* alpha, size_t planeNumber,
                                   size_t biasNumber) {
    for (int z = 0; z < biasNumber; ++z) {
        FLOAT16* dstZ         = dst + planeNumber * 8 * z;
        const FLOAT16* srcZ   = src + planeNumber * 8 * z;
        auto biasZ = vld1q_f16(bias + 8 * z), alphaZ = vld1q_f16(alpha + 8 * z);
        for (int p = 0; p < planeNumber; ++p) {
            FLOAT16* dstX       = dstZ + 8 * p;
            const FLOAT16* srcX = srcZ + 8 * p;
            auto res = vaddq_f16(vmulq_f16(vld1q_f16(srcX), alphaZ), biasZ);
            vst1q_f16(dstX, res);
        }
    }
}

extern "C" void findTopKFP16(int32_t rowSize, int32_t numRows, const FLOAT16* data, int32_t k, int32_t* outputIndexes,
                             FLOAT16* outputValues, bool largest) {
    struct DataType {
        float value;
        int index;
    };
    std::vector<DataType> cacheData(rowSize);
    auto compareL = [](const DataType& A, const DataType& B) { return A.value > B.value; };
    auto compareM = [](const DataType& A, const DataType& B) { return A.value < B.value; };
    for (int row = 0; row < numRows; row++) {
        const FLOAT16* valuesRow = data + row * rowSize;
        int32_t* indexesRow = outputIndexes + row * k;
        FLOAT16* outputRow = outputValues + row * k;
        for (int i = 0; i < rowSize; ++i) {
            cacheData[i].value = valuesRow[i];
            cacheData[i].index = i;
        }
        if (largest) {
            std::partial_sort(cacheData.begin(), cacheData.begin() + k, cacheData.end(), compareL);
        } else {
            std::partial_sort(cacheData.begin(), cacheData.begin() + k, cacheData.end(), compareM);
        }
        for (int i = 0; i < k; ++i) {
            outputRow[i] = (FLOAT16)cacheData[i].value;
            indexesRow[i] = cacheData[i].index;
        }
    }
}

#ifndef __aarch64__
// fp16 port of MNNRoPEComputeBasic (CommonOptFunction.cpp); one call handles a
// token's [numHead, headDim] elements, cos/sin tables are already fp16.
static void MNNRoPEComputeFP16(void* dst, const void* src, const void* cosEven, const void* cosOdd,
                               const void* sinEven, const void* sinOdd, int numHead, int headDim,
                               int ropeCutHeadDim) {
    int ropeDim = ropeCutHeadDim;
    if (ropeDim <= 0 || ropeDim > headDim) {
        ropeDim = headDim;
    }
    ropeDim = (ropeDim / 2) * 2;
    const int ropeHalfHeadDim = ropeDim / 2;

    auto srcHalf = static_cast<const FLOAT16*>(src);
    auto dstHalf = static_cast<FLOAT16*>(dst);
    auto cosEvenHalf = static_cast<const FLOAT16*>(cosEven);
    auto cosOddHalf = static_cast<const FLOAT16*>(cosOdd);
    auto sinEvenHalf = static_cast<const FLOAT16*>(sinEven);
    auto sinOddHalf = static_cast<const FLOAT16*>(sinOdd);
    for (int j = 0; j < numHead; ++j) {
        auto src0 = srcHalf + j * headDim;
        auto src1 = src0 + ropeHalfHeadDim;
        auto dst0 = dstHalf + j * headDim;
        auto dst1 = dst0 + ropeHalfHeadDim;
        int k = 0;
        for (; k <= ropeHalfHeadDim - 8; k += 8) {
            auto q0 = Vec::load(src0 + k);
            auto q1 = Vec::load(src1 + k);
            auto c0 = Vec::load(cosEvenHalf + k);
            auto c1 = Vec::load(cosOddHalf + k);
            auto s0 = Vec::load(sinEvenHalf + k);
            auto s1 = Vec::load(sinOddHalf + k);
            Vec::save(dst0 + k, Vec::fms(q0 * c0, q1, s0));
            Vec::save(dst1 + k, Vec::fma(q1 * c1, q0, s1));
        }
        for (; k < ropeHalfHeadDim; ++k) {
            float q0 = src0[k];
            float q1 = src1[k];
            dst0[k] = static_cast<FLOAT16>(q0 * cosEvenHalf[k] - q1 * sinEvenHalf[k]);
            dst1[k] = static_cast<FLOAT16>(q1 * cosOddHalf[k] + q0 * sinOddHalf[k]);
        }
        if (ropeDim < headDim) {
            ::memcpy(dstHalf + j * headDim + ropeDim, srcHalf + j * headDim + ropeDim,
                     (headDim - ropeDim) * sizeof(FLOAT16));
        }
    }
}

static void MNNRoPEInterleavedComputeFP16(void* dst, const void* src, const void* cosRow, const void* sinRow,
                                          int numHead, int headDim, int ropeCutHeadDim) {
    int ropeDim = ropeCutHeadDim;
    if (ropeDim <= 0 || ropeDim > headDim) {
        ropeDim = headDim;
    }
    ropeDim = (ropeDim / 2) * 2;
    const int ropeHalfDim = ropeDim / 2;

    auto srcHalf = static_cast<const FLOAT16*>(src);
    auto dstHalf = static_cast<FLOAT16*>(dst);
    auto cosHalf = static_cast<const FLOAT16*>(cosRow);
    auto sinHalf = static_cast<const FLOAT16*>(sinRow);
    for (int h = 0; h < numHead; ++h) {
        auto srcH = srcHalf + h * headDim;
        auto dstH = dstHalf + h * headDim;
        for (int i = 0; i < ropeHalfDim; ++i) {
            float evenVal = srcH[2 * i];
            float oddVal = srcH[2 * i + 1];
            float c = cosHalf[2 * i];
            float s = sinHalf[2 * i];
            dstH[2 * i] = static_cast<FLOAT16>(evenVal * c - oddVal * s);
            dstH[2 * i + 1] = static_cast<FLOAT16>(evenVal * s + oddVal * c);
        }
        if (ropeDim < headDim) {
            ::memcpy(dstH + ropeDim, srcH + ropeDim, (headDim - ropeDim) * sizeof(FLOAT16));
        }
    }
}
#endif

static void MNNGridSampleComputeCordFP16(FLOAT16* dst, const FLOAT16* src, size_t inH, size_t inW, size_t outH, size_t outW, size_t stride, bool alignCorners) {
    float16x8_t zero = vdupq_n_f16(0);
    float16x8_t one = vdupq_n_f16(1);
    float16x8_t half = vdupq_n_f16(0.5f);
    float16x8_t a = alignCorners ? one : zero;
    float16x8_t b = alignCorners ? zero : one;
    float16x8_t inW_sub_a = vsubq_f16(vdupq_n_f16(inW), a);
    float16x8_t inH_sub_a = vsubq_f16(vdupq_n_f16(inH), a);

    int area = outH * outW;
    int areaC8 = area / 8;
    int areaRemain = area - areaC8 * 8;
    for (int i = 0; i < areaC8; ++i) {
        auto cordH = vld2q_f16(src);
        // float16x8_t x = cordH.val[0];
        // float16x8_t y = cordH.val[1];
        cordH.val[0] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[0]), inW_sub_a), b));
        cordH.val[1] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[1]), inH_sub_a), b));
        vst2q_f16(dst, cordH);

        src += 16;
        dst += 16;
    }
    if (areaRemain == 0) {
        return;
    }

    // areaRemain
    FLOAT16 tempDst[16];
    ::memcpy(tempDst, src, areaRemain * 2 * sizeof(int16_t));
    auto cordH = vld2q_f16(tempDst);
    cordH.val[0] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[0]), inW_sub_a), b));
    cordH.val[1] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[1]), inH_sub_a), b));
    vst2q_f16(tempDst, cordH);
    ::memcpy(dst, tempDst, areaRemain * 2 * sizeof(int16_t));
}

static void MNNGridSampleComputeCord3DFp16(FLOAT* dst, const FLOAT* src, size_t inD, size_t inH, size_t inW, size_t outD, size_t outH, size_t outW, bool alignCorners) {
    float16x8_t zero = vdupq_n_f16(0);
    float16x8_t one = vdupq_n_f16(1);
    float16x8_t half = vdupq_n_f16(0.5f);
    float16x8_t a = alignCorners ? one : zero;
    float16x8_t b = alignCorners ? zero : one;
    float16x8_t inW_sub_a = vsubq_f16(vdupq_n_f16(inW), a);
    float16x8_t inH_sub_a = vsubq_f16(vdupq_n_f16(inH), a);
    float16x8_t inD_sub_a = vsubq_f16(vdupq_n_f16(inD), a);
    size_t area = outH * outW * outD;
    size_t areaC8 = area / 8;
    size_t areaRemain = area - areaC8 * 8;

    for (int i = 0; i < areaC8; ++i) {
        auto cordH = vld3q_f16(src);
        // float16x8_t x = cordH.val[0];
        // float16x8_t y = cordH.val[1];
        cordH.val[0] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[0]), inW_sub_a), b));
        cordH.val[1] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[1]), inH_sub_a), b));
        cordH.val[2] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[2]), inD_sub_a), b));
        vst3q_f16(dst, cordH);
        src += 24;
        dst += 24;
    }
    if (areaRemain == 0) {
        return;
    }

    // areaRemain
    FLOAT16 tempDst[24];
    ::memcpy(tempDst, src, areaRemain * 3 * sizeof(int16_t));
    auto cordH = vld3q_f16(tempDst);
    cordH.val[0] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[0]), inW_sub_a), b));
    cordH.val[1] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[1]), inH_sub_a), b));
    cordH.val[2] = vmulq_f16(half, vsubq_f16(vmulq_f16(vaddq_f16(one, cordH.val[2]), inD_sub_a), b));
    vst3q_f16(tempDst, cordH);
    ::memcpy(dst, tempDst, areaRemain * 3 * sizeof(int16_t));
}
static void MNNRoiPoolingMaxFP16(FLOAT16* dst, const FLOAT16* src, int hLen, int wLen, int iw) {
    Vec max = Vec(-65504.0f);
    for (int h = 0; h < hLen; h++, src += iw * 8) {
        for (int w = 0; w < wLen; w++) {
            Vec in = Vec::load(src + w * 8);
            max = Vec::max(max, in);
        }
    }
    Vec::save(dst, max);
}

static void MNNRoiAlignMaxFP16(FLOAT16* dst, const FLOAT16* src, const std::vector<std::vector<int>> &vecPos, const std::vector<std::vector<float>> &vecArea, int samplingRatioArea, int pooledHeight, int pooledWidth) {
    for (int h = 0; h < pooledHeight; ++h, dst += pooledWidth * 8) {
        int preCalcIdx = h * pooledWidth * samplingRatioArea;
        for (int w = 0; w < pooledWidth; ++w) {
            Vec res = Vec(-65504.0f);
            for (int i = 0; i < samplingRatioArea; ++i) {
                const std::vector<int>& pos    = vecPos[preCalcIdx];
                const std::vector<float>& area = vecArea[preCalcIdx];

                Vec val0 = Vec::load(src + pos[0] * 8);
                Vec val1 = Vec::load(src + pos[1] * 8);
                Vec val2 = Vec::load(src + pos[2] * 8);
                Vec val3 = Vec::load(src + pos[3] * 8);
                Vec mla  = val0 * area[0];
                mla       = Vec::fma(mla, val1, area[1]);
                mla       = Vec::fma(mla, val2, area[2]);
                mla       = Vec::fma(mla, val3, area[3]);
                res       = Vec::max(res, mla);
                preCalcIdx++;
            }
            Vec::save(dst + w * 8, res);
        }
    }
}

static void MNNRoiAlignAvgFP16(FLOAT16* dst, const FLOAT16* src, const std::vector<std::vector<int>> &vecPos, const std::vector<std::vector<float>> &vecArea, int samplingRatioArea, int pooledHeight, int pooledWidth) {
    float invSamplingCnt = 1.f / samplingRatioArea;
    for (int h = 0; h < pooledHeight; ++h, dst += pooledWidth * 8) {
        int preCalcIdx = h * pooledWidth * samplingRatioArea;
        for (int w = 0; w < pooledWidth; ++w) {
            Vec res = Vec(0.f);
            for (int i = 0; i < samplingRatioArea; ++i) {
                const std::vector<int>& pos    = vecPos[preCalcIdx];
                const std::vector<float>& area = vecArea[preCalcIdx];

                Vec val0 = Vec::load(src + pos[0] * 8);
                Vec val1 = Vec::load(src + pos[1] * 8);
                Vec val2 = Vec::load(src + pos[2] * 8);
                Vec val3 = Vec::load(src + pos[3] * 8);
                Vec mla  = val0 * area[0];
                mla       = Vec::fma(mla, val1, area[1]);
                mla       = Vec::fma(mla, val2, area[2]);
                mla       = Vec::fma(mla, val3, area[3]);
                res       += mla;
                preCalcIdx++;
            }
            res = res * invSamplingCnt;
            Vec::save(dst + w * 8, res);
        }
    }
}

static void MNNCopyC8WithStrideFP16(const FLOAT16* source, FLOAT16* dest, size_t srcStride, size_t dstStride, size_t count) {
    using Vec = MNN::Math::Vec<FLOAT16, 8>;
    for (int i = 0; i < count; ++i) {
        auto srcPtr = source + i * srcStride;
        auto dstPtr = dest + i * dstStride;
        Vec::save(dstPtr, Vec::load(srcPtr));
    }
}

static void MNNAddC8WithStrideFP16(const FLOAT16* source, FLOAT16* dest, size_t srcStride, size_t dstStride, size_t count) {
    for (int i = 0; i < count; ++i) {
        auto srcPtr = source + i * srcStride;
        auto dstPtr = dest + i * dstStride;
        auto value = Vec::load(dstPtr) + Vec::load(srcPtr);
        Vec::save(dstPtr, value);
    }
}

static void MNNAxByClampBroadcastC8FP16(float* CF, const float* AF, const float* BF, size_t width, size_t cStride, size_t aStride, size_t height, const float* parameters) {
    auto C = (FLOAT16*)CF;
    auto A = (FLOAT16*)AF;
    auto B = (FLOAT16*)BF;
    using Vec = MNN::Math::Vec<FLOAT16, 8>;
    auto minF = Vec(parameters[2]);
    auto maxF = Vec(parameters[3]);
    auto beta = Vec(parameters[1]);
    for (int y = 0; y < height; ++y) {
        auto a = A + aStride * y;
        auto b = B + 8 * y;
        auto bv = Vec::load(b);
        auto c = C + cStride * y;
        for (int x = 0; x < width; ++x) {
            auto av = Vec::load(a + 8 * x);
            auto cv = av + bv * beta;
            cv = Vec::min(cv, maxF);
            cv = Vec::max(cv, minF);
            Vec::save(c + 8 * x, cv);
        }
    }
}

void ARM82StrassenMerge(FLOAT16* c11, FLOAT16* c12, FLOAT16* c21, FLOAT16* c22, FLOAT16* xAddr,
                        size_t cStride, size_t eSub, size_t hSub) {
    const int pack = 8;
    for (int y = 0; y < hSub; ++y) {
        auto c11Y = c11 + y * cStride;
        auto c12Y = c12 + y * cStride;
        auto c22Y = c22 + y * cStride;
        auto c21Y = c21 + y * cStride;
        auto xY = xAddr + y * eSub * pack;
        for (int x = 0; x < eSub; ++x) {
            auto xv = vld1q_f16(xY + x * pack);
            auto c21v = vld1q_f16(c21Y + x * pack);
            auto c11v = vld1q_f16(c11Y + x * pack);
            auto c22v = vld1q_f16(c22Y + x * pack);
            auto c12v = vld1q_f16(c12Y + x * pack);
            c12v = c12v + xv;
            c21v = c12v + c21v;
            c12v = c22v + c12v;
            c22v = c22v + c21v;
            c12v = c11v + c12v;
            vst1q_f16(c12Y + x * pack, c12v);
            vst1q_f16(c22Y + x * pack, c22v);
            vst1q_f16(c21Y + x * pack, c21v);
        }
    }
}

void MNNUnpackTransposeInt16C8(int16_t* dst, const int16_t* src, size_t area, size_t depth, int32_t* areaOffset) {
    // [depth/8, srcAreaOffset, 8] -> [area, dstAreaOffset]
    int srcAreaOffset = areaOffset[0];
    int dstAreaOffset = areaOffset[1];
    int c      = (int)depth;
    int cDiv8  = c / 8;
    int cAlign = cDiv8 * 8;
    int areaDiv4 = area / 4;
    int areaAlign = areaDiv4 * 4;

    if (areaAlign > 0) {
        for (int ci = 0; ci < cDiv8; ++ci) {
            auto srcH = src + ci * 8 * srcAreaOffset;
            auto dstH = dst + ci * 8;
            for (int hi = 0; hi < areaAlign; hi+=4) {
                auto src0 = srcH + hi * 8;
                auto src1 = srcH + hi * 8 + 8;
                auto src2 = srcH + hi * 8 + 16;
                auto src3 = srcH + hi * 8 + 24;

                auto dst0 = dstH + hi * dstAreaOffset;
                auto dst1 = dstH + hi * dstAreaOffset + dstAreaOffset;
                auto dst2 = dstH + hi * dstAreaOffset + 2 * dstAreaOffset;
                auto dst3 = dstH + hi * dstAreaOffset + 3 * dstAreaOffset;
                vst1q_s16(dst0, vld1q_s16(src0));
                vst1q_s16(dst1, vld1q_s16(src1));
                vst1q_s16(dst2, vld1q_s16(src2));
                vst1q_s16(dst3, vld1q_s16(src3));
            }
        }
    }
    if (areaAlign < area) {
        for (int ci = 0; ci < cDiv8; ++ci) {
            auto srcH = src + 8 * ci * srcAreaOffset;
            auto dstH = dst + ci * 8;
            for (int hi = areaAlign; hi < area; ++hi) {
                auto src0 = srcH + hi * 8;
                auto dst0 = dstH + hi * dstAreaOffset;
                vst1q_s16(dst0, vld1q_s16(src0));
            }
        }
    }
    if (c == cAlign) {
        return;
    }

    int cReamin   = c - cAlign;
    auto srcAlign = src + srcAreaOffset * cAlign;
    auto dstAlign = dst + cAlign;

    for (int hi = 0; hi < area; ++hi) {
        auto srcHeight = srcAlign + hi * 8;
        auto dstHeight = dstAlign + hi * dstAreaOffset;

        for (int ci = 0; ci < cReamin; ++ci) {
            dstHeight[ci] = srcHeight[ci];
        }
    }
}

void MNNPackTransposeInt16C8(int16_t* dst, const int16_t* src, size_t area, size_t depth, int32_t* areaOffset) {
    if (depth == 8) {
        ::memcpy(dst, src, area * depth * sizeof(int16_t));
        return;
    }
    int dstAreaOffset = areaOffset[1];
    int c      = (int)depth;
    int cDiv4  = c / 8;
    int cAlign = cDiv4 * 8;
    int areaDiv4 = area / 4;
    int areaAlign = areaDiv4 * 4;
    if (areaAlign > 0) {
        for (int ci = 0; ci < cDiv4; ++ci) {
            auto srcH = src + ci * 8;
            auto dstH = dst + ci * dstAreaOffset * 8;
            for (int hi = 0; hi < areaAlign; hi+=4) {
                auto src0 = srcH + hi * c;
                auto src1 = srcH + hi * c + c;
                auto src2 = srcH + hi * c + 2 * c;
                auto src3 = srcH + hi * c + 3 * c;
                auto dst0 = dstH + hi * 8;
                auto dst1 = dstH + hi * 8 + 8;
                auto dst2 = dstH + hi * 8 + 16;
                auto dst3 = dstH + hi * 8 + 24;
                vst1q_s16(dst0, vld1q_s16(src0));
                vst1q_s16(dst1, vld1q_s16(src1));
                vst1q_s16(dst2, vld1q_s16(src2));
                vst1q_s16(dst3, vld1q_s16(src3));
            }
        }
    }
    if (areaAlign < area) {
        for (int ci = 0; ci < cDiv4; ++ci) {
            auto srcH = src + ci * 8;
            auto dstH = dst + ci * dstAreaOffset * 8;
            for (int hi = areaAlign; hi < area; ++hi) {
                auto src0 = srcH + hi * c;
                auto dst0 = dstH + hi * 8;
                vst1q_s16(dst0, vld1q_s16(src0));
            }
        }
    }

    if (cAlign == c) {
        return;
    }

    int cReamin   = c - cAlign;
    auto srcAlign = src + cAlign;
    auto dstAlign = dst + dstAreaOffset * cAlign;

    for (int hi = 0; hi < area; ++hi) {
        auto srcHeight = srcAlign + hi * c;
        auto dstHeight = dstAlign + hi * 8;
        for (int i = 0; i < 8; ++i) {
            dstHeight[i] = 0;
        }
        for (int ci = 0; ci < cReamin; ++ci) {
            dstHeight[ci] = srcHeight[ci];
        }
    }
}

static void _MNNDeconvRunForUnitDepthWise(const FLOAT16* dst, FLOAT16* src, const FLOAT16* weight, size_t fw, size_t fh,
                                          size_t weight_y_step, size_t dilateX_step, size_t dilateY_step) {
    int fx, fy;
    auto src_z          = src;
    auto weight_z = weight;
    Vec dstV           = Vec::load(dst);
    for (fy = 0; fy < fh; ++fy) {
        auto src_y          = src_z + fy * dilateY_step;
        auto weight_y = weight_z + fy * weight_y_step;
        for (fx = 0; fx < fw; ++fx) {
            Vec weight_x = Vec::load(weight_y + 8 * fx);
            Vec src_x    = Vec::load(src_y + fx * dilateX_step);
            Vec::save(src_y + fx * dilateX_step, src_x + weight_x * dstV);
        }
    }
}
static void _MNNDeconvRunForLineDepthwise(const FLOAT16* dst, FLOAT16* src, const FLOAT16* weight, size_t width, size_t src_w_setup,
                                          size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step) {
    int dx;
    for (dx = 0; dx < width; ++dx) {
        auto dst_x = dst + dx * 8;
        auto src_dx      = src + src_w_setup * dx;
        _MNNDeconvRunForUnitDepthWise(dst_x, src_dx, weight, fw, fh, fw * 8, dilateX_step, dilateY_step);
    }
}

static void _MNNComputeMatMulForH_1_FP16(const float* AF, const float* BF, float* CF, const float* biasPtrF, const MatMulParam* param, size_t tId) {
    auto A = (const FLOAT16*)AF;
    auto B = (const FLOAT16*)BF;
    auto C = (FLOAT16*)CF;
    auto biasPtr = (const FLOAT16*)biasPtrF;
    int e = param->e;
    int l = param->l;
    int numberThread = param->numberThread;
    float biasValue = 0.0f;
    if (nullptr != biasPtr) {
        biasValue = biasPtr[0];
    }
    if (param->ATranspose) {
        auto eC4 = e / 8;
        auto eR = e % 8;
        for (int y=tId; y<eC4; y+=numberThread) {
            Vec sumValue = Vec(biasValue);
            auto srcY = A + y * 8;
            for (int x=0; x<l; ++x) {
                sumValue = sumValue + Vec::load(srcY + x * e) * Vec(B[x]);
            }
            Vec::save(C + 8 * y, sumValue);
        }
        if (0 == tId && eR > 0) {
            Vec sumValue = Vec(biasValue);
            auto srcY = A + eC4 * 8;
            FLOAT16 AR[8];
            for (int x=0; x<l; ++x) {
                ::memcpy(AR, srcY + x * e, eR * sizeof(int16_t));
                sumValue = sumValue + Vec::load(AR) * Vec(B[x]);
            }
            FLOAT16 CR[8];
            Vec::save(CR, sumValue);
            ::memcpy(C + 8 * eC4, CR, eR * sizeof(int16_t));
        }
        return;
    }
    auto lC4 = l / 8;
    auto lR = l % 8;
    for (int y=tId; y<e; y+=numberThread) {
        Vec sumValue = Vec(biasValue);
        auto srcY = A + y * l;
        for (int x=0; x<lC4; ++x) {
            sumValue = sumValue + Vec::load(srcY + 8 * x) * Vec::load(B + 8 * x);
        }
        if (lR > 0) {
            FLOAT16 AR[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            FLOAT16 BR[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            ::memcpy(AR, srcY + lC4 * 8, lR * sizeof(int16_t));
            ::memcpy(BR, B + 8 * lC4, lR * sizeof(int16_t));
            sumValue = sumValue + Vec::load(AR) * Vec::load(BR);
        }
        float sumSingle = sumValue[0] + sumValue[1] + sumValue[2] + sumValue[3] + sumValue[4] + sumValue[5] + sumValue[6] + sumValue[7];
        C[y] = sumSingle;
    }
}

static void _MNNComputeMatMulForE_1_FP16(const float* AF, const float* BF, float* CF, const float* biasPtrF, const MatMulParam* param, size_t tId) {
    auto l = param->l;
    auto h = param->h;
    auto numberThread = param->numberThread;
    auto lC4 = l / 8;
    auto lR = l % 8;
    auto A = (const FLOAT16*)AF;
    auto B = (const FLOAT16*)BF;
    auto C = (FLOAT16*)CF;
    auto biasPtr = (const FLOAT16*)biasPtrF;
    if (param->BTranspose) {
        for (int y=tId; y<h; y+=numberThread) {
            Vec sumValue = Vec(0.0f);
            auto by = B + y * l;
            for (int x=0; x<lC4; ++x) {
                sumValue = Vec::fma(sumValue, Vec::load(A + x * 8), Vec::load(by + x * 8));
            }
            if (lR > 0) {
                FLOAT16 AR[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                FLOAT16 BR[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                ::memcpy(AR, A + lC4 * 8, lR * sizeof(int16_t));
                ::memcpy(BR, by + 8 * lC4, lR * sizeof(int16_t));
                sumValue = sumValue + Vec::load(AR) * Vec::load(BR);
            }
            float sumRemain = sumValue[0] + sumValue[1] + sumValue[2] + sumValue[3] + sumValue[4] + sumValue[5] + sumValue[6] + sumValue[7];
            if (nullptr != biasPtr) {
                sumRemain += biasPtr[y];
            }
            C[y] = sumRemain;
        }
    } else {
        auto hC4 = h / 8;
        auto hR = h % 8;
        auto hC16 = hC4 / 4;
        auto hC4R = hC4 % 4;
        for (int y=tId; y<hC16; y+=numberThread) {
            auto biasP = biasPtr + 8 * 4 * y;
            auto bs = B + 8 * 4 * y;
            Vec s0 = Vec(0.0f);
            Vec s1 = Vec(0.0f);
            Vec s2 = Vec(0.0f);
            Vec s3 = Vec(0.0f);
            if (biasPtr != nullptr) {
                s0 = Vec::load(biasP + 8 * 0);
                s1 = Vec::load(biasP + 8 * 1);
                s2 = Vec::load(biasP + 8 * 2);
                s3 = Vec::load(biasP + 8 * 3);
            }
            auto srcY = A + y * l * 8 * 4;
            for (int x=0; x<l; ++x) {
                auto a = Vec(A[x]);
                s0 = Vec::fma(s0, a, Vec::load(bs + h * x + 0 * 8));
                s1 = Vec::fma(s1, a, Vec::load(bs + h * x + 1 * 8));
                s2 = Vec::fma(s2, a, Vec::load(bs + h * x + 2 * 8));
                s3 = Vec::fma(s3, a, Vec::load(bs + h * x + 3 * 8));
            }
            Vec::save(C + 4 * 8 * y + 8 * 0, s0);
            Vec::save(C + 4 * 8 * y + 8 * 1, s1);
            Vec::save(C + 4 * 8 * y + 8 * 2, s2);
            Vec::save(C + 4 * 8 * y + 8 * 3, s3);
        }

        for (int y=hC16*4+tId; y<hC4; y+=numberThread) {
            auto bs = B + 8 * y;
            Vec sumValue = Vec(0.0f);
            if (biasPtr != nullptr) {
                sumValue = Vec::load(biasPtr + 8 * y);
            }
            auto srcY = A + y * l * 8;
            for (int x=0; x<l; ++x) {
                sumValue = Vec::fma(sumValue, Vec(A[x]), Vec::load(bs + h * x));
            }
            Vec::save(C + 8 * y, sumValue);
        }
        if (tId == 0 && hR > 0) {
            auto bs = B + 8 * hC4;
            Vec sumValue = Vec(0.0f);
            if (biasPtr != nullptr) {
                FLOAT16 biasTemp[8];
                ::memcpy(biasTemp, biasPtr + 8 * hC4, hR * sizeof(int16_t));
                sumValue = Vec::load(biasTemp);
            }
            auto srcY = A + 8 * hC4 * l;
            FLOAT16 bTemp[8];
            for (int x=0; x<l; ++x) {
                ::memcpy(bTemp, bs + h * x, hR * sizeof(int16_t));
                sumValue = sumValue + Vec(A[x]) * Vec::load(bTemp);
            }
            FLOAT16 cTemp[8];
            Vec::save(cTemp, sumValue);
            ::memcpy(C + 8 * hC4, cTemp, hR * sizeof(int16_t));
        }
    }
}

template<int EP, int LP>
static void _Arm82MNNPackC4ForMatMul_A(int8_t* destOrigin, int8_t const** sourceGroup, const int32_t* info, const int32_t* el) {
    const int pack = 8;
    int number = info[0];
    int eReal = info[1];
    int xStride = info[3];
    int xS4 = xStride * pack / sizeof(int32_t);
    int PUNIT = pack / LP;
    int FLOATPACK = pack / sizeof(int32_t);
    int eOutsideStride = info[2] / sizeof(int32_t);
    int eDest = EP;
    int realDstCount = info[4];
    for (int n=0; n<number; ++n) {
        int e = el[4 * n + 0];
        int l = el[4 * n + 1];
        int eOffset = el[4 * n + 2];
        int lOffset = el[4 * n + 3];
        int eC = eOffset / EP;
        int eR = eOffset % EP;
        int eS = eDest - eR;
        bool lastBag = false;
        int eOutsideStride4LastBag = eOutsideStride;
        if (realDstCount % EP > 0) {
            int jobsE = realDstCount - eOffset - e;
            if (jobsE == 0 || (jobsE < (realDstCount % EP))) {
                lastBag = true;
            }
        }
        auto source = (int32_t*)sourceGroup[n];
        auto dest = (int32_t*)(destOrigin + eC * info[2] + eR * LP + lOffset * EP);
        //printf("e=%d, l=%d, eOffset=%d, lOffset=%d, eDest=%d\n", e, l, eOffset, lOffset, eDest);
        l = l / 4; // Use float instead of int8 * 4
        if (lastBag && e + eR < EP) {
            int elast = ALIMAX(eR + e, realDstCount % EP);
            dest = (int32_t*)(destOrigin + lOffset * elast + eC * info[2] + eR * LP);
        }
        int offsetLC = lOffset / 4;
        for (int x = 0; x < l; ++x) {
            int eRemain = e;
            auto xR                  = x % PUNIT;
            auto xC                  = x / PUNIT;
            auto d = dest;
            auto s = source + xC * eReal * FLOATPACK + xR;
            if (eR > 0) {
                int eStep = ALIMIN(eRemain, eS);
                for (int yi=0; yi<eStep; ++yi) {
                    d[yi] = s[yi * xS4];
                }
                eRemain-=eStep;
                if (!lastBag ||eRemain >= EP) {
                    d += (eOutsideStride - eR);
                } else {
                    int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                    eOutsideStride4LastBag = eOutsideStride - (EP * 4 * offsetLC / sizeof(float));
                    d += (eOutsideStride4LastBag - eR + offsetLC * eFill);
                }
                s += eS * xS4;
            }
            while (eRemain > 0) {
                int eStep = ALIMIN(eDest, eRemain);
                for (int yi=0; yi<eStep; ++yi) {
                    d[yi] = s[yi * xS4];
                }
                eRemain-=eStep;
                if (!lastBag || eRemain >= EP) {
                    d+= eOutsideStride;
                } else {
                    int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                    eOutsideStride4LastBag = eOutsideStride - (EP * 4 * offsetLC / sizeof(float));
                    d+= (eOutsideStride4LastBag + offsetLC * eFill);
                }
                s+= eStep * xS4;
            }
            if (lastBag && e + eR < EP) {
                int efill = ALIMAX(e + eR, realDstCount % EP);
                dest += efill;
            } else {
                dest += eDest;
            }
            offsetLC++;
        }
    }
}

template<int EP, int HP>
static void _ArmBasicMNNPackC4ForMatMul_A_L8(int8_t* destOrigin, int8_t const** sourceGroup, const int32_t* info, const int32_t* el) {
    int number = info[0];
    int eReal = info[1];
    int eDest = EP;
    int offset = info[3];
    const int LP = 8;
    int eOutsideStride = info[2] / sizeof(int64_t);
    int realDstCount = info[4];
    for (int n=0; n<number; ++n) {
        int e = el[4 * n + 0];
        int l = el[4 * n + 1];
        int eOffset = el[4 * n + 2];
        int lOffset = el[4 * n + 3];
        int eC = eOffset / EP;
        int eR = eOffset % EP;
        int eS = eDest - eR;
        bool lastBag = false;
        int eOutsideStride4LastBag = eOutsideStride;
        int eres = realDstCount - eOffset;
        if (realDstCount % EP > 0) {
            int jobsE = realDstCount - eOffset - e;
            if (jobsE == 0 || (jobsE < (realDstCount % EP))) {
                lastBag = true;
            }
        }
        auto dest = (int64_t*)(destOrigin + lOffset * eDest + eC * info[2] + eR * LP);
        auto source = (int64_t*)sourceGroup[n];
        int lRemain = l / LP;
        if (lastBag && e + eR < EP) {
            int elast = ALIMIN(ALIMAX(eR + e, realDstCount % EP), EP);
            dest = (int64_t*)(destOrigin + lOffset * elast + eC * info[2] + eR * LP);
        }
        int offsetLC = lOffset / LP;
        for (int x = 0; x < lRemain; ++x) {
            int eRemain = e;
            auto d = dest;
            auto s = source;
            if (1 == offset) {
                if (eR > 0) {
                    int eStep = ALIMIN(eRemain, eS);
                    ::memcpy(d, s, eStep * sizeof(int64_t));
                    eRemain-=eStep;
                    if (!lastBag ||eRemain >= EP) {
                        d += (eOutsideStride - eR);
                    } else {
                        int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                        eOutsideStride4LastBag = eOutsideStride - (EP * offsetLC);
                        d += (eOutsideStride4LastBag - eR + offsetLC * eFill);
                    }
                    s += (eS * offset);
                }
                while (eRemain > 0) {
                    int eStep = ALIMIN(eDest, eRemain);
                    ::memcpy(d, s, eStep * sizeof(int64_t));
                    eRemain-=eStep;
                    if (!lastBag || eRemain >= EP) {
                        d+= eOutsideStride;
                    } else {
                        int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                        eOutsideStride4LastBag = eOutsideStride - (EP * offsetLC);
                        d+= (eOutsideStride4LastBag + offsetLC * eFill);
                    }
                    s+= (eStep * offset);
                }
            } else {
                if (eR > 0) {
                    int eStep = ALIMIN(eRemain, eS);
                    for (int yi=0; yi<eStep; ++yi) {
                        d[yi] = s[yi * offset];
                    }
                    eRemain-=eStep;
                    if (!lastBag ||eRemain >= EP) {
                        d += (eOutsideStride - eR);
                    } else {
                        int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                        eOutsideStride4LastBag = eOutsideStride - (EP * offsetLC);
                        d += (eOutsideStride4LastBag - eR + offsetLC * eFill);
                    }
                    s += eS * offset;
                }
                while (eRemain > 0) {
                    int eStep = ALIMIN(eDest, eRemain);
                    for (int yi=0; yi<eStep; ++yi) {
                        d[yi] = s[yi * offset];
                    }
                    eRemain-=eStep;
                    if (!lastBag || eRemain >= EP) {
                        d+= eOutsideStride;
                    } else {
                        int eFill = ALIMAX(eRemain, realDstCount % EP); // maybe padding>0
                        eOutsideStride4LastBag = eOutsideStride - (EP * offsetLC);
                        d+= (eOutsideStride4LastBag + offsetLC * eFill);
                    }
                    s+= eStep * offset;
                }
            }
            source += eReal;
            if (lastBag && e + eR < EP ) { // eR=0;eR>0
                int efill = ALIMAX(e + eR, realDstCount % EP);
                dest += efill;
            } else {
                dest += eDest;
            }
            offsetLC++;
        }
    }
}

inline void transpose_4x4_f32(float32x4_t& r0, float32x4_t& r1, float32x4_t& r2, float32x4_t& r3) {
    // Stage 1: Transpose 2x2 blocks of float32 elements between pairs of adjacent rows.
    float32x4x2_t temp0 = vtrnq_f32(r0, r1);
    float32x4x2_t temp1 = vtrnq_f32(r2, r3);

    // Intermediate state:
    // temp0.val[0] = [A0, B0, A2, B2]
    // temp0.val[1] = [A1, B1, A3, B3]
    // temp1.val[0] = [C0, D0, C2, D2]
    // temp1.val[1] = [C1, D1, C3, D3]

    // Stage 2: Manually swap the 64-bit blocks to finalize the transpose.
    // This correctly simulates the non-existent 64-bit transpose/zip.
    float64x2_t i0_f64 = vreinterpretq_f64_f32(temp0.val[0]);
    float64x2_t i1_f64 = vreinterpretq_f64_f32(temp0.val[1]);
    float64x2_t i2_f64 = vreinterpretq_f64_f32(temp1.val[0]);
    float64x2_t i3_f64 = vreinterpretq_f64_f32(temp1.val[1]);

    // Combine the low 64 bits of i0 and i2 to form the first part of the result.
    float32x4_t t0 = vreinterpretq_f32_f64(vcombine_f64(vget_low_f64(i0_f64), vget_low_f64(i2_f64)));
    // Combine the low 64 bits of i1 and i3 for the second part.
    float32x4_t t1 = vreinterpretq_f32_f64(vcombine_f64(vget_low_f64(i1_f64), vget_low_f64(i3_f64)));
    // Combine the high 64 bits of i0 and i2 for the third part.
    float32x4_t t2 = vreinterpretq_f32_f64(vcombine_f64(vget_high_f64(i0_f64), vget_high_f64(i2_f64)));
    // Combine the high 64 bits of i1 and i3 for the final part.
    float32x4_t t3 = vreinterpretq_f32_f64(vcombine_f64(vget_high_f64(i1_f64), vget_high_f64(i3_f64)));

    r0 = t0;
    r1 = t1;
    r2 = t2;
    r3 = t3;
}

static void Sme2MNNPackC4ForMatMul_A_FP16(float* destOrigin, float const** sourceGroup, const int32_t* info, const int32_t* el) {
    const int lP = FP16_SME2_MATMUL_LP;
    const int pack = 8;
    int number = info[0];
    int eReal = info[1];
    int eDest = info[2];
    int offset = info[3];

    float32x4_t v0, v1, v2, v3, v4, v5, v6, v7;

    for (int n = 0; n < number; ++n) {
        int e = el[4 * n + 0];
        int l = el[4 * n + 1];
        int eOffset = el[4 * n + 2];
        int lOffset = el[4 * n + 3];

        auto destBase = (FLOAT16*)destOrigin + lOffset * eDest + eOffset * lP;
        auto sourceBase = (const FLOAT16*)(sourceGroup[n]);

        const int eTile = 8;
        const int lTile = 8;

        const int eMain = e / eTile;
        const int lMain = l / lTile;

        const size_t srcRowStride = (size_t)pack * offset;
        const size_t srcColBlockStride = (size_t)eReal * pack;
        const size_t dstColBlockStride = (size_t)eDest * lP;

        for (int y0 = 0; y0 < eMain; ++y0) {
            const int yBase = y0 * eTile;
            for (int x0 = 0; x0 < lMain; ++x0) {
                const int xBase = x0 * lTile;

                const auto srcBlockBase = sourceBase + yBase * srcRowStride + x0 * srcColBlockStride;

                v0 = vld1q_f32((const float*)(srcBlockBase + 0 * srcRowStride));
                v1 = vld1q_f32((const float*)(srcBlockBase + 1 * srcRowStride));
                v2 = vld1q_f32((const float*)(srcBlockBase + 2 * srcRowStride));
                v3 = vld1q_f32((const float*)(srcBlockBase + 3 * srcRowStride));
                v4 = vld1q_f32((const float*)(srcBlockBase + 4 * srcRowStride));
                v5 = vld1q_f32((const float*)(srcBlockBase + 5 * srcRowStride));
                v6 = vld1q_f32((const float *)(srcBlockBase + 6 * srcRowStride));
                v7 = vld1q_f32((const float *)(srcBlockBase + 7 * srcRowStride));

                transpose_4x4_f32(v0, v1, v2, v3);
                transpose_4x4_f32(v4, v5, v6, v7);

                float* addr0 = (float*)(destBase + yBase * lP + (xBase / lP) * dstColBlockStride);
                float* addr1= (float*)(destBase + yBase * lP + (xBase / lP + 1) * dstColBlockStride);
                float* addr2= (float*)(destBase + yBase * lP + (xBase / lP + 2) * dstColBlockStride);
                float* addr3= (float*)(destBase + yBase * lP + (xBase / lP + 3) * dstColBlockStride);

                vst1q_f32(addr0, v0);
                vst1q_f32(addr0 + 4, v4);
                vst1q_f32(addr1, v1);
                vst1q_f32(addr1 + 4, v5);
                vst1q_f32(addr2, v2);
                vst1q_f32(addr2 + 4, v6);
                vst1q_f32(addr3, v3);
                vst1q_f32(addr3 + 4, v7);
            }
        }

        const int eHandled = eMain * eTile;
        const int lHandled = lMain * lTile;

        // Process remaining rows
        for (int y = eHandled; y < e; ++y) {
            int yR = y % eDest;
            for (int x = 0; x < l; ++x) {
                int xR = x % pack;
                int xC = x / pack;
                destBase[(x / lP) * dstColBlockStride + yR * lP + (x % lP)] = sourceBase[xC * srcColBlockStride + y * srcRowStride + xR];
            }
        }

        // Process remaining columns for the already handled rows
        for (int y = 0; y < eHandled; ++y) {
            int yR = y % eDest;
            for (int x = lHandled; x < l; ++x) {
                int xR = x % pack;
                int xC = x / pack;
                destBase[(x / lP) * dstColBlockStride + yR * lP + (x % lP)] = sourceBase[xC * srcColBlockStride + y * srcRowStride + xR];
            }
        }
    }
}

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
static float MNNSparseAttnDotFp16(const float* q, const void* kPtr, int n) {
    const FLOAT16* k = static_cast<const FLOAT16*>(kPtr);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        float16x8_t kh = vld1q_f16(k + c);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + c), vcvt_f32_f16(vget_low_f16(kh)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + c + 4), vcvt_f32_f16(vget_high_f16(kh)));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; c + 4 <= n; c += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + c), vcvt_f32_f16(vld1_f16(k + c)));
    }
    float sum = vaddvq_f32(acc0);
    for (; c < n; ++c) {
        sum += q[c] * static_cast<float>(k[c]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int c = 0; c < n; ++c) {
        sum += q[c] * static_cast<float>(k[c]);
    }
    return sum;
#endif
}

static void MNNSparseAttnDot4Fp16(const float* q0, const void* kPtr, int n, float out[4]) {
    const float* q1 = q0 + n;
    const float* q2 = q1 + n;
    const float* q3 = q2 + n;
    const FLOAT16* k = static_cast<const FLOAT16*>(kPtr);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t b2 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        float16x8_t kh = vld1q_f16(k + c);
        float32x4_t kv0 = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t kv1 = vcvt_f32_f16(vget_high_f16(kh));
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + c), kv0);
        b0 = vfmaq_f32(b0, vld1q_f32(q0 + c + 4), kv1);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + c), kv0);
        b1 = vfmaq_f32(b1, vld1q_f32(q1 + c + 4), kv1);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + c), kv0);
        b2 = vfmaq_f32(b2, vld1q_f32(q2 + c + 4), kv1);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + c), kv0);
        b3 = vfmaq_f32(b3, vld1q_f32(q3 + c + 4), kv1);
    }
    a0 = vaddq_f32(a0, b0);
    a1 = vaddq_f32(a1, b1);
    a2 = vaddq_f32(a2, b2);
    a3 = vaddq_f32(a3, b3);
    for (; c + 4 <= n; c += 4) {
        float32x4_t kv = vcvt_f32_f16(vld1_f16(k + c));
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + c), kv);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + c), kv);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + c), kv);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + c), kv);
    }
    out[0] = vaddvq_f32(a0);
    out[1] = vaddvq_f32(a1);
    out[2] = vaddvq_f32(a2);
    out[3] = vaddvq_f32(a3);
    for (; c < n; ++c) {
        const float kv = static_cast<float>(k[c]);
        out[0] += q0[c] * kv;
        out[1] += q1[c] * kv;
        out[2] += q2[c] * kv;
        out[3] += q3[c] * kv;
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < n; ++c) {
        const float kv = static_cast<float>(k[c]);
        s0 += q0[c] * kv;
        s1 += q1[c] * kv;
        s2 += q2[c] * kv;
        s3 += q3[c] * kv;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
#endif
}

static void MNNSparseAttnAxpyFp16(float* dst, const void* vPtr, float alpha, int n) {
    const FLOAT16* src = static_cast<const FLOAT16*>(vPtr);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    const float32x4_t a = vdupq_n_f32(alpha);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        float16x8_t vh = vld1q_f16(src + c);
        vst1q_f32(dst + c, vfmaq_f32(vld1q_f32(dst + c), vcvt_f32_f16(vget_low_f16(vh)), a));
        vst1q_f32(dst + c + 4, vfmaq_f32(vld1q_f32(dst + c + 4), vcvt_f32_f16(vget_high_f16(vh)), a));
    }
    for (; c + 4 <= n; c += 4) {
        vst1q_f32(dst + c, vfmaq_f32(vld1q_f32(dst + c), vcvt_f32_f16(vld1_f16(src + c)), a));
    }
    for (; c < n; ++c) {
        dst[c] += alpha * static_cast<float>(src[c]);
    }
#else
    for (int c = 0; c < n; ++c) {
        dst[c] += alpha * static_cast<float>(src[c]);
    }
#endif
}

static void MNNSparseAttnAxpy4Fp16(float* d0, const void* vPtr, float w0, float w1, float w2, float w3, int n) {
    float* d1 = d0 + n;
    float* d2 = d1 + n;
    float* d3 = d2 + n;
    const FLOAT16* v = static_cast<const FLOAT16*>(vPtr);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        float16x8_t vh = vld1q_f16(v + c);
        float32x4_t vv0 = vcvt_f32_f16(vget_low_f16(vh));
        float32x4_t vv1 = vcvt_f32_f16(vget_high_f16(vh));
        vst1q_f32(d0 + c, vfmaq_f32(vld1q_f32(d0 + c), vv0, vw0));
        vst1q_f32(d0 + c + 4, vfmaq_f32(vld1q_f32(d0 + c + 4), vv1, vw0));
        vst1q_f32(d1 + c, vfmaq_f32(vld1q_f32(d1 + c), vv0, vw1));
        vst1q_f32(d1 + c + 4, vfmaq_f32(vld1q_f32(d1 + c + 4), vv1, vw1));
        vst1q_f32(d2 + c, vfmaq_f32(vld1q_f32(d2 + c), vv0, vw2));
        vst1q_f32(d2 + c + 4, vfmaq_f32(vld1q_f32(d2 + c + 4), vv1, vw2));
        vst1q_f32(d3 + c, vfmaq_f32(vld1q_f32(d3 + c), vv0, vw3));
        vst1q_f32(d3 + c + 4, vfmaq_f32(vld1q_f32(d3 + c + 4), vv1, vw3));
    }
    for (; c + 4 <= n; c += 4) {
        float32x4_t vv = vcvt_f32_f16(vld1_f16(v + c));
        vst1q_f32(d0 + c, vfmaq_f32(vld1q_f32(d0 + c), vv, vw0));
        vst1q_f32(d1 + c, vfmaq_f32(vld1q_f32(d1 + c), vv, vw1));
        vst1q_f32(d2 + c, vfmaq_f32(vld1q_f32(d2 + c), vv, vw2));
        vst1q_f32(d3 + c, vfmaq_f32(vld1q_f32(d3 + c), vv, vw3));
    }
    for (; c < n; ++c) {
        const float vv = static_cast<float>(v[c]);
        d0[c] += w0 * vv;
        d1[c] += w1 * vv;
        d2[c] += w2 * vv;
        d3[c] += w3 * vv;
    }
#else
    for (int c = 0; c < n; ++c) {
        const float vv = static_cast<float>(v[c]);
        d0[c] += w0 * vv;
        d1[c] += w1 * vv;
        d2[c] += w2 * vv;
        d3[c] += w3 * vv;
    }
#endif
}

static void MNNQSAIndexerScoreTileFp16(const float* packedQuery, const void* blockPtr,
                                              int heads, int dim, float* scores) {
    constexpr int kTile = 8;
    const FLOAT16* block = static_cast<const FLOAT16*>(blockPtr);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    float32x4_t score0 = vdupq_n_f32(0.0f);
    float32x4_t score1 = vdupq_n_f32(0.0f);
    for (int head = 0; head < heads; ++head) {
        const float* q = packedQuery + static_cast<size_t>(head) * dim * kTile;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, b0 = a0, b1 = a0;
        int c = 0;
        for (; c + 4 <= dim; c += 4, q += 4 * kTile) {
            const float32x4_t k = vcvt_f32_f16(vld1_f16(block + c));
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(q), k, 0);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(q + 4), k, 0);
            b0 = vfmaq_laneq_f32(b0, vld1q_f32(q + 8), k, 1);
            b1 = vfmaq_laneq_f32(b1, vld1q_f32(q + 12), k, 1);
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(q + 16), k, 2);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(q + 20), k, 2);
            b0 = vfmaq_laneq_f32(b0, vld1q_f32(q + 24), k, 3);
            b1 = vfmaq_laneq_f32(b1, vld1q_f32(q + 28), k, 3);
        }
        a0 = vaddq_f32(a0, b0);
        a1 = vaddq_f32(a1, b1);
        for (; c < dim; ++c, q += kTile) {
            const float kv = static_cast<float>(block[c]);
            a0 = vfmaq_n_f32(a0, vld1q_f32(q), kv);
            a1 = vfmaq_n_f32(a1, vld1q_f32(q + 4), kv);
        }
        score0 = vaddq_f32(score0, vmaxq_f32(a0, vdupq_n_f32(0.0f)));
        score1 = vaddq_f32(score1, vmaxq_f32(a1, vdupq_n_f32(0.0f)));
    }
    vst1q_f32(scores, score0);
    vst1q_f32(scores + 4, score1);
#else
    float acc[kTile];
    std::fill_n(scores, kTile, 0.0f);
    for (int head = 0; head < heads; ++head) {
        const float* q = packedQuery + static_cast<size_t>(head) * dim * kTile;
        std::fill_n(acc, kTile, 0.0f);
        for (int c = 0; c < dim; ++c, q += kTile) {
            const float kv = static_cast<float>(block[c]);
            for (int t = 0; t < kTile; ++t) {
                acc[t] += q[t] * kv;
            }
        }
        for (int t = 0; t < kTile; ++t) {
            scores[t] += acc[t] > 0.0f ? acc[t] : 0.0f;
        }
    }
#endif
}

static void MNNAttenPackAndScaleSingleHead(float* dst, const float* srcHeadBase, size_t srcRowStride, const float* scale, const int32_t* units, size_t seqLen, size_t headDim) {
    const int32_t eP = units[0];
    const int32_t lP = units[1];

    if (lP != 1 && lP != 2) {
        MNN_ERROR("This function only supports lP=1 or 2\n");
        return;
    }

    const float scaleVal = scale[0];
    const float16x8_t vScale = vdupq_n_f16(scaleVal);

    const size_t packedHeadDim = UP_DIV(headDim, lP);
    const size_t dstStrideDOuter = (size_t)eP * lP;
    const size_t dstStrideSOuter = packedHeadDim * dstStrideDOuter;

    for (int s = 0; s < seqLen; ++s) {
        const int sOuter = s / eP;
        const int sInner = s % eP;
        const FLOAT16* srcRowPtr = (FLOAT16*)srcHeadBase + s * srcRowStride;
        FLOAT16* dstBasePtr = (FLOAT16*)dst + sOuter * dstStrideSOuter + sInner * lP;

        if (lP == 1) {
            size_t d = 0;
            for (; d + 7 < headDim; d += 8) {
                float16x8_t sVec = vld1q_f16(srcRowPtr + d);
                sVec = vmulq_f16(sVec, vScale);

                dstBasePtr[(d + 0) * dstStrideDOuter] = sVec[0];
                dstBasePtr[(d + 1) * dstStrideDOuter] = sVec[1];
                dstBasePtr[(d + 2) * dstStrideDOuter] = sVec[2];
                dstBasePtr[(d + 3) * dstStrideDOuter] = sVec[3];
                dstBasePtr[(d + 4) * dstStrideDOuter] = sVec[4];
                dstBasePtr[(d + 5) * dstStrideDOuter] = sVec[5];
                dstBasePtr[(d + 6) * dstStrideDOuter] = sVec[6];
                dstBasePtr[(d + 7) * dstStrideDOuter] = sVec[7];
            }
            for (; d < headDim; ++d) {
                dstBasePtr[d * dstStrideDOuter] = srcRowPtr[d] * scaleVal;
            }
        } else { // lP == 2
            const FLOAT16* srcDPtr = srcRowPtr;
            FLOAT16* dstDPtr = dstBasePtr;
            size_t dRealSize = headDim;

            while (dRealSize >= 16) {
                float16x8_t s0 = vld1q_f16(srcDPtr);
                float16x8_t s1 = vld1q_f16(srcDPtr + 8);
                s0 = vmulq_f16(s0, vScale);
                s1 = vmulq_f16(s1, vScale);

                float16x4_t lowS0_f16 = vget_low_f16(s0);   // {s0, s1, s2, s3}
                float16x4_t highS0_f16 = vget_high_f16(s0); // {s4, s5, s6, s7}
                uint32x2_t lowS0_u32 = vreinterpret_u32_f16(lowS0_f16);
                uint32x2_t highS0_u32 = vreinterpret_u32_f16(highS0_f16);

                *((uint32_t*)(dstDPtr + 0 * dstStrideDOuter)) = vget_lane_u32(lowS0_u32, 0); // Store pair {s0, s1}
                *((uint32_t*)(dstDPtr + 1 * dstStrideDOuter)) = vget_lane_u32(lowS0_u32, 1); // Store pair {s2, s3}
                *((uint32_t*)(dstDPtr + 2 * dstStrideDOuter)) = vget_lane_u32(highS0_u32, 0); // Store pair {s4, s5}
                *((uint32_t*)(dstDPtr + 3 * dstStrideDOuter)) = vget_lane_u32(highS0_u32, 1); // Store pair {s6, s7}

                float16x4_t lowS1_f16 = vget_low_f16(s1);   // {s8, s9, s10, s11}
                float16x4_t highS1_f16 = vget_high_f16(s1); // {s12, s13, s14, s15}
                uint32x2_t lowS1_u32 = vreinterpret_u32_f16(lowS1_f16);
                uint32x2_t highS1_u32 = vreinterpret_u32_f16(highS1_f16);

                *((uint32_t*)(dstDPtr + 4 * dstStrideDOuter)) = vget_lane_u32(lowS1_u32, 0);
                *((uint32_t*)(dstDPtr + 5 * dstStrideDOuter)) = vget_lane_u32(lowS1_u32, 1);
                *((uint32_t*)(dstDPtr + 6 * dstStrideDOuter)) = vget_lane_u32(highS1_u32, 0);
                *((uint32_t*)(dstDPtr + 7 * dstStrideDOuter)) = vget_lane_u32(highS1_u32, 1);

                dRealSize -= 16;
                srcDPtr += 16;
                dstDPtr += 8 * dstStrideDOuter;
            }
            // Remainder loop with padding
            while (dRealSize > 0) {
                if (dRealSize >= 2) {
                    dstDPtr[0] = srcDPtr[0] * scaleVal;
                    dstDPtr[1] = srcDPtr[1] * scaleVal;

                    dRealSize -= 2;
                    srcDPtr += 2;
                    dstDPtr += dstStrideDOuter;
                } else { // dRealSize == 1
                    dstDPtr[0] = srcDPtr[0] * scaleVal;
                    dstDPtr[1] = (FLOAT16)0.0f; // Pad with zero
                    dRealSize = 0;
                }
            }
        }
    }
}

static void MNNFlashAttentionUpdateBlockOutput(float* dst, float* src, float* scale, float* normalizeScale, int depthQuad, int plane, int pack, int idx, int kvBlocks, int size, int bytes, int seqStart) {
    auto dstPtr = (float16_t*)dst;
    auto srcPtr = (float16_t*)src;
    const auto stride0 = plane * pack;

    if (idx == kvBlocks - 1) {
        // Last block: fuse the softmax normalization into this pass (single fp16 store, one less rounding step).
        // A visible maximum contributes exp(0) = 1. An all-masked row can
        // instead have zero sum or tiny residuals from the vector exp approximation.
        // Per-row reciprocals are hoisted via a chunked buffer to keep inner sweeps contiguous.
        constexpr int kChunk = 256;
        float nsBuf[kChunk];
        if (idx > 0) {
            for (int ic = 0; ic < seqStart; ic += kChunk) {
                int iEnd = ALIMIN(ic + kChunk, seqStart);
                for (int i = ic; i < iEnd; ++i) {
                    nsBuf[i - ic] = normalizeScale[i] < 1e-20f ? 0.0f : 1.0f / normalizeScale[i];
                }
                for (int j = 0; j < depthQuad; ++j) {
                    for (int i = ic; i < iEnd; ++i) {
                        auto pdst = dstPtr + j * stride0 + i * pack;
                        float16x8_t dstF16 = vld1q_f16(pdst);
                        float32x4_t nsvec = vdupq_n_f32(nsBuf[i - ic]);
                        float32x4_t d0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(dstF16)), nsvec);
                        float32x4_t d1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(dstF16)), nsvec);
                        vst1q_f16(pdst, vcombine_f16(vcvt_f16_f32(d0), vcvt_f16_f32(d1)));
                    }
                }
            }
        }
        int rowLo = (idx > 0) ? seqStart : 0;
        for (int ic = rowLo; ic < plane; ic += kChunk) {
            int iEnd = ALIMIN(ic + kChunk, plane);
            for (int i = ic; i < iEnd; ++i) {
                nsBuf[i - ic] = normalizeScale[i] < 1e-20f ? 0.0f : 1.0f / normalizeScale[i];
            }
            if (idx > 0) {
                for (int j = 0; j < depthQuad; ++j) {
                    for (int i = ic; i < iEnd; ++i) {
                        auto pdst = dstPtr + j * stride0 + i * pack;
                        auto psrc = srcPtr + j * stride0 + i * pack;
                        float16x8_t srcF16 = vld1q_f16(psrc);
                        float16x8_t dstF16 = vld1q_f16(pdst);
                        float32x4_t svec = vdupq_n_f32(scale[i]);
                        float32x4_t nsvec = vdupq_n_f32(nsBuf[i - ic]);
                        float32x4_t res0 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(srcF16)), vcvt_f32_f16(vget_low_f16(dstF16)), svec);
                        float32x4_t res1 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(srcF16)), vcvt_f32_f16(vget_high_f16(dstF16)), svec);
                        res0 = vmulq_f32(res0, nsvec);
                        res1 = vmulq_f32(res1, nsvec);
                        vst1q_f16(pdst, vcombine_f16(vcvt_f16_f32(res0), vcvt_f16_f32(res1)));
                    }
                }
            } else {
                for (int j = 0; j < depthQuad; ++j) {
                    for (int i = ic; i < iEnd; ++i) {
                        auto pdst = dstPtr + j * stride0 + i * pack;
                        auto psrc = srcPtr + j * stride0 + i * pack;
                        float16x8_t srcF16 = vld1q_f16(psrc);
                        float32x4_t nsvec = vdupq_n_f32(nsBuf[i - ic]);
                        float32x4_t res0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(srcF16)), nsvec);
                        float32x4_t res1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(srcF16)), nsvec);
                        vst1q_f16(pdst, vcombine_f16(vcvt_f16_f32(res0), vcvt_f16_f32(res1)));
                    }
                }
            }
        }
        return;
    }

    if (idx == 0) {
        memcpy(dst, src, size * bytes);
    } else {
        for (int j = 0; j < depthQuad; ++j) {
            const auto baseOffset = j * stride0;
            int i = seqStart;

            for (; i + 4 < plane; i += 4) {

                auto pdst0 = dstPtr + baseOffset + (i + 0) * pack;
                auto psrc0 = srcPtr + baseOffset + (i + 0) * pack;
                auto pdst1 = dstPtr + baseOffset + (i + 1) * pack;
                auto psrc1 = srcPtr + baseOffset + (i + 1) * pack;
                auto pdst2 = dstPtr + baseOffset + (i + 2) * pack;
                auto psrc2 = srcPtr + baseOffset + (i + 2) * pack;
                auto pdst3 = dstPtr + baseOffset + (i + 3) * pack;
                auto psrc3 = srcPtr + baseOffset + (i + 3) * pack;

                float16x8_t src0 = vld1q_f16(psrc0);
                float16x8_t dst0 = vld1q_f16(pdst0);
                float16x8_t src1 = vld1q_f16(psrc1);
                float16x8_t dst1 = vld1q_f16(pdst1);
                float16x8_t src2 = vld1q_f16(psrc2);
                float16x8_t dst2 = vld1q_f16(pdst2);
                float16x8_t src3 = vld1q_f16(psrc3);
                float16x8_t dst3 = vld1q_f16(pdst3);

                float32x4_t svec0 = vdupq_n_f32(scale[i + 0]);
                float32x4_t svec1 = vdupq_n_f32(scale[i + 1]);
                float32x4_t svec2 = vdupq_n_f32(scale[i + 2]);
                float32x4_t svec3 = vdupq_n_f32(scale[i + 3]);


                float32x4_t res00 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(src0)),  vcvt_f32_f16(vget_low_f16(dst0)),  svec0);
                float32x4_t res10 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(src0)), vcvt_f32_f16(vget_high_f16(dst0)), svec0);

                float32x4_t res01 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(src1)),  vcvt_f32_f16(vget_low_f16(dst1)),  svec1);
                float32x4_t res11 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(src1)), vcvt_f32_f16(vget_high_f16(dst1)), svec1);

                float32x4_t res02 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(src2)),  vcvt_f32_f16(vget_low_f16(dst2)),  svec2);
                float32x4_t res12 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(src2)), vcvt_f32_f16(vget_high_f16(dst2)), svec2);

                float32x4_t res03 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(src3)),  vcvt_f32_f16(vget_low_f16(dst3)),  svec3);
                float32x4_t res13 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(src3)), vcvt_f32_f16(vget_high_f16(dst3)), svec3);

                vst1q_f16(pdst0, vcombine_f16(vcvt_f16_f32(res00), vcvt_f16_f32(res10)));
                vst1q_f16(pdst1, vcombine_f16(vcvt_f16_f32(res01), vcvt_f16_f32(res11)));
                vst1q_f16(pdst2, vcombine_f16(vcvt_f16_f32(res02), vcvt_f16_f32(res12)));
                vst1q_f16(pdst3, vcombine_f16(vcvt_f16_f32(res03), vcvt_f16_f32(res13)));
            }

            for (; i < plane; ++i) {
                auto pdst = dstPtr + baseOffset + i * pack;
                auto psrc = srcPtr + baseOffset + i * pack;

                float16x8_t srcF16 = vld1q_f16(psrc);
                float16x8_t dstF16 = vld1q_f16(pdst);
                float32x4_t svec = vdupq_n_f32(scale[i]);

                float32x4_t s0 = vcvt_f32_f16(vget_low_f16(srcF16));
                float32x4_t s1 = vcvt_f32_f16(vget_high_f16(srcF16));
                float32x4_t d0 = vcvt_f32_f16(vget_low_f16(dstF16));
                float32x4_t d1 = vcvt_f32_f16(vget_high_f16(dstF16));

                float32x4_t res0 = vfmaq_f32(s0, d0, svec);
                float32x4_t res1 = vfmaq_f32(s1, d1, svec);

                vst1q_f16(pdst, vcombine_f16(vcvt_f16_f32(res0), vcvt_f16_f32(res1)));
            }
        }
    }
}

static void MNNAttenUnpackAndConvertFp16(float* dst, float* src, size_t depth, size_t planesize, int pack) {
    // src: (UP_DIV(depth, pack), planesize, pack), float16
    // dst: (planesize, depth), float32
    // pack=8

    if (planesize == 1) {
        MNNDequantizeFP16((int16_t*)src, dst, depth);
        return; // no need to convert
    }
    const auto depthDiv8 = UP_DIV(depth, pack);
    const auto srcStep = pack * planesize;
    const auto dstStep = depth;

    auto remainDepth = depth % pack;
    auto depthQuad = depthDiv8;
    if (remainDepth > 0) {
        depthQuad -= 1; // last quad is not full
    }

    for (int i = 0; i < depthQuad; ++i) {
        auto realsize = planesize;
        auto srcPtr = (FLOAT16*)src + i * srcStep;
        auto dstPtr = (float*)dst + i * pack;
        while (realsize >= 8) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);
            float16x8_t s4_f16 = vld1q_f16(srcPtr + 4 * pack);
            float16x8_t s5_f16 = vld1q_f16(srcPtr + 5 * pack);
            float16x8_t s6_f16 = vld1q_f16(srcPtr + 6 * pack);
            float16x8_t s7_f16 = vld1q_f16(srcPtr + 7 * pack);

            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d01_f32 = vcvt_f32_f16(vget_high_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d11_f32 = vcvt_f32_f16(vget_high_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d21_f32 = vcvt_f32_f16(vget_high_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));
            float32x4_t d31_f32 = vcvt_f32_f16(vget_high_f16(s3_f16));
            float32x4_t d40_f32 = vcvt_f32_f16(vget_low_f16(s4_f16));
            float32x4_t d41_f32 = vcvt_f32_f16(vget_high_f16(s4_f16));
            float32x4_t d50_f32 = vcvt_f32_f16(vget_low_f16(s5_f16));
            float32x4_t d51_f32 = vcvt_f32_f16(vget_high_f16(s5_f16));
            float32x4_t d60_f32 = vcvt_f32_f16(vget_low_f16(s6_f16));
            float32x4_t d61_f32 = vcvt_f32_f16(vget_high_f16(s6_f16));
            float32x4_t d70_f32 = vcvt_f32_f16(vget_low_f16(s7_f16));
            float32x4_t d71_f32 = vcvt_f32_f16(vget_high_f16(s7_f16));

            vst1q_f32(dstPtr + 0 * dstStep, d00_f32); vst1q_f32(dstPtr + 0 * dstStep + 4, d01_f32);
            vst1q_f32(dstPtr + 1 * dstStep, d10_f32); vst1q_f32(dstPtr + 1 * dstStep + 4, d11_f32);
            vst1q_f32(dstPtr + 2 * dstStep, d20_f32); vst1q_f32(dstPtr + 2 * dstStep + 4, d21_f32);
            vst1q_f32(dstPtr + 3 * dstStep, d30_f32); vst1q_f32(dstPtr + 3 * dstStep + 4, d31_f32);
            vst1q_f32(dstPtr + 4 * dstStep, d40_f32); vst1q_f32(dstPtr + 4 * dstStep + 4, d41_f32);
            vst1q_f32(dstPtr + 5 * dstStep, d50_f32); vst1q_f32(dstPtr + 5 * dstStep + 4, d51_f32);
            vst1q_f32(dstPtr + 6 * dstStep, d60_f32); vst1q_f32(dstPtr + 6 * dstStep + 4, d61_f32);
            vst1q_f32(dstPtr + 7 * dstStep, d70_f32); vst1q_f32(dstPtr + 7 * dstStep + 4, d71_f32);

            srcPtr += 8 * pack;
            dstPtr += 8 * dstStep;
            realsize -= 8;
        }
        if (realsize >= 4) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);

            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d01_f32 = vcvt_f32_f16(vget_high_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d11_f32 = vcvt_f32_f16(vget_high_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d21_f32 = vcvt_f32_f16(vget_high_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));
            float32x4_t d31_f32 = vcvt_f32_f16(vget_high_f16(s3_f16));

            vst1q_f32(dstPtr + 0 * dstStep, d00_f32); vst1q_f32(dstPtr + 0 * dstStep + 4, d01_f32);
            vst1q_f32(dstPtr + 1 * dstStep, d10_f32); vst1q_f32(dstPtr + 1 * dstStep + 4, d11_f32);
            vst1q_f32(dstPtr + 2 * dstStep, d20_f32); vst1q_f32(dstPtr + 2 * dstStep + 4, d21_f32);
            vst1q_f32(dstPtr + 3 * dstStep, d30_f32); vst1q_f32(dstPtr + 3 * dstStep + 4, d31_f32);

            srcPtr += 4 * pack;
            dstPtr += 4 * dstStep;
            realsize -= 4;
        }
        while (realsize > 0) {
            auto s0_fp16 = vld1q_f16(srcPtr);
            auto s00_fp32 = vcvt_f32_f16(vget_low_f16(s0_fp16));
            auto s01_fp32 = vcvt_f32_f16(vget_high_f16(s0_fp16));
            vst1q_f32(dstPtr, s00_fp32);
            vst1q_f32(dstPtr + 4, s01_fp32);
            srcPtr += pack;
            dstPtr += dstStep;
            realsize--;
        }
    }

    // process remain depth < 8
    if (remainDepth >= 4) {
        auto realsize = planesize;
        auto srcPtr = (FLOAT16*)src + (depthDiv8 - 1) * srcStep;
        auto dstPtr = (float*)dst + (depthDiv8 - 1) * pack;
        auto extraDepth = remainDepth - 4;

        float tmp0[4];
        float tmp1[4];
        float tmp2[4];
        float tmp3[4];
        float tmp4[4];
        float tmp5[4];
        float tmp6[4];
        float tmp7[4];

        while (realsize >= 8) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);
            float16x8_t s4_f16 = vld1q_f16(srcPtr + 4 * pack);
            float16x8_t s5_f16 = vld1q_f16(srcPtr + 5 * pack);
            float16x8_t s6_f16 = vld1q_f16(srcPtr + 6 * pack);
            float16x8_t s7_f16 = vld1q_f16(srcPtr + 7 * pack);


            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d01_f32 = vcvt_f32_f16(vget_high_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d11_f32 = vcvt_f32_f16(vget_high_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d21_f32 = vcvt_f32_f16(vget_high_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));
            float32x4_t d31_f32 = vcvt_f32_f16(vget_high_f16(s3_f16));
            float32x4_t d40_f32 = vcvt_f32_f16(vget_low_f16(s4_f16));
            float32x4_t d41_f32 = vcvt_f32_f16(vget_high_f16(s4_f16));
            float32x4_t d50_f32 = vcvt_f32_f16(vget_low_f16(s5_f16));
            float32x4_t d51_f32 = vcvt_f32_f16(vget_high_f16(s5_f16));
            float32x4_t d60_f32 = vcvt_f32_f16(vget_low_f16(s6_f16));
            float32x4_t d61_f32 = vcvt_f32_f16(vget_high_f16(s6_f16));
            float32x4_t d70_f32 = vcvt_f32_f16(vget_low_f16(s7_f16));
            float32x4_t d71_f32 = vcvt_f32_f16(vget_high_f16(s7_f16));

            vst1q_f32(dstPtr + 0 * dstStep, d00_f32); vst1q_f32(tmp0, d01_f32);
            vst1q_f32(dstPtr + 1 * dstStep, d10_f32); vst1q_f32(tmp1, d11_f32);
            vst1q_f32(dstPtr + 2 * dstStep, d20_f32); vst1q_f32(tmp2, d21_f32);
            vst1q_f32(dstPtr + 3 * dstStep, d30_f32); vst1q_f32(tmp3, d31_f32);
            vst1q_f32(dstPtr + 4 * dstStep, d40_f32); vst1q_f32(tmp4, d41_f32);
            vst1q_f32(dstPtr + 5 * dstStep, d50_f32); vst1q_f32(tmp5, d51_f32);
            vst1q_f32(dstPtr + 6 * dstStep, d60_f32); vst1q_f32(tmp6, d61_f32);
            vst1q_f32(dstPtr + 7 * dstStep, d70_f32); vst1q_f32(tmp7, d71_f32);

            memcpy(dstPtr + 0 * dstStep + 4, tmp0, sizeof(float) * extraDepth);
            memcpy(dstPtr + 1 * dstStep + 4, tmp1, sizeof(float) * extraDepth);
            memcpy(dstPtr + 2 * dstStep + 4, tmp2, sizeof(float) * extraDepth);
            memcpy(dstPtr + 3 * dstStep + 4, tmp3, sizeof(float) * extraDepth);
            memcpy(dstPtr + 4 * dstStep + 4, tmp4, sizeof(float) * extraDepth);
            memcpy(dstPtr + 5 * dstStep + 4, tmp5, sizeof(float) * extraDepth);
            memcpy(dstPtr + 6 * dstStep + 4, tmp6, sizeof(float) * extraDepth);
            memcpy(dstPtr + 7 * dstStep + 4, tmp7, sizeof(float) * extraDepth);

            srcPtr += 8 * pack;
            dstPtr += 8 * dstStep;
            realsize -= 8;
        }
        if (realsize >= 4) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);

            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d01_f32 = vcvt_f32_f16(vget_high_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d11_f32 = vcvt_f32_f16(vget_high_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d21_f32 = vcvt_f32_f16(vget_high_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));
            float32x4_t d31_f32 = vcvt_f32_f16(vget_high_f16(s3_f16));

            vst1q_f32(dstPtr + 0 * dstStep, d00_f32); vst1q_f32(tmp0, d01_f32);
            vst1q_f32(dstPtr + 1 * dstStep, d10_f32); vst1q_f32(tmp1, d11_f32);
            vst1q_f32(dstPtr + 2 * dstStep, d20_f32); vst1q_f32(tmp2, d21_f32);
            vst1q_f32(dstPtr + 3 * dstStep, d30_f32); vst1q_f32(tmp3, d31_f32);

            memcpy(dstPtr + 0 * dstStep + 4, tmp0, sizeof(float) * extraDepth);
            memcpy(dstPtr + 1 * dstStep + 4, tmp1, sizeof(float) * extraDepth);
            memcpy(dstPtr + 2 * dstStep + 4, tmp2, sizeof(float) * extraDepth);
            memcpy(dstPtr + 3 * dstStep + 4, tmp3, sizeof(float) * extraDepth);

            srcPtr += 4 * pack;
            dstPtr += 4 * dstStep;
            realsize -= 4;
        }
        while (realsize > 0) {
            auto s0_fp16 = vld1q_f16(srcPtr);
            auto d00_fp32 = vcvt_f32_f16(vget_low_f16(s0_fp16));
            auto d01_fp32 = vcvt_f32_f16(vget_high_f16(s0_fp16));
            vst1q_f32(dstPtr, d00_fp32);
            vst1q_f32(tmp0, d01_fp32);
            memcpy(dstPtr + 4, tmp0, sizeof(float) * extraDepth);
            srcPtr += pack;
            dstPtr += dstStep;
            realsize--;
        }
    }

    if (remainDepth > 0 && remainDepth < 4) {
        auto realsize = planesize;
        auto srcPtr = (FLOAT16*)src + (depthDiv8 - 1) * srcStep;
        auto dstPtr = (float*)dst + (depthDiv8 - 1) * pack;

        float tmp0[4];
        float tmp1[4];
        float tmp2[4];
        float tmp3[4];
        float tmp4[4];
        float tmp5[4];
        float tmp6[4];
        float tmp7[4];

        while (realsize >= 8) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);
            float16x8_t s4_f16 = vld1q_f16(srcPtr + 4 * pack);
            float16x8_t s5_f16 = vld1q_f16(srcPtr + 5 * pack);
            float16x8_t s6_f16 = vld1q_f16(srcPtr + 6 * pack);
            float16x8_t s7_f16 = vld1q_f16(srcPtr + 7 * pack);

            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));
            float32x4_t d40_f32 = vcvt_f32_f16(vget_low_f16(s4_f16));
            float32x4_t d50_f32 = vcvt_f32_f16(vget_low_f16(s5_f16));
            float32x4_t d60_f32 = vcvt_f32_f16(vget_low_f16(s6_f16));
            float32x4_t d70_f32 = vcvt_f32_f16(vget_low_f16(s7_f16));

            vst1q_f32(tmp0, d00_f32);
            vst1q_f32(tmp1, d10_f32);
            vst1q_f32(tmp2, d20_f32);
            vst1q_f32(tmp3, d30_f32);
            vst1q_f32(tmp4, d40_f32);
            vst1q_f32(tmp5, d50_f32);
            vst1q_f32(tmp6, d60_f32);
            vst1q_f32(tmp7, d70_f32);

            memcpy(dstPtr + 0 * dstStep, tmp0, sizeof(float) * remainDepth);
            memcpy(dstPtr + 1 * dstStep, tmp1, sizeof(float) * remainDepth);
            memcpy(dstPtr + 2 * dstStep, tmp2, sizeof(float) * remainDepth);
            memcpy(dstPtr + 3 * dstStep, tmp3, sizeof(float) * remainDepth);
            memcpy(dstPtr + 4 * dstStep, tmp4, sizeof(float) * remainDepth);
            memcpy(dstPtr + 5 * dstStep, tmp5, sizeof(float) * remainDepth);
            memcpy(dstPtr + 6 * dstStep, tmp6, sizeof(float) * remainDepth);
            memcpy(dstPtr + 7 * dstStep, tmp7, sizeof(float) * remainDepth);

            srcPtr += 8 * pack;
            dstPtr += 8 * dstStep;
            realsize -= 8;
        }
        if (realsize >= 4) {
            float16x8_t s0_f16 = vld1q_f16(srcPtr + 0 * pack);
            float16x8_t s1_f16 = vld1q_f16(srcPtr + 1 * pack);
            float16x8_t s2_f16 = vld1q_f16(srcPtr + 2 * pack);
            float16x8_t s3_f16 = vld1q_f16(srcPtr + 3 * pack);

            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            float32x4_t d10_f32 = vcvt_f32_f16(vget_low_f16(s1_f16));
            float32x4_t d20_f32 = vcvt_f32_f16(vget_low_f16(s2_f16));
            float32x4_t d30_f32 = vcvt_f32_f16(vget_low_f16(s3_f16));

            vst1q_f32(tmp0, d00_f32);
            vst1q_f32(tmp1, d10_f32);
            vst1q_f32(tmp2, d20_f32);
            vst1q_f32(tmp3, d30_f32);

            memcpy(dstPtr + 0 * dstStep, tmp0, sizeof(float) * remainDepth);
            memcpy(dstPtr + 1 * dstStep, tmp1, sizeof(float) * remainDepth);
            memcpy(dstPtr + 2 * dstStep, tmp2, sizeof(float) * remainDepth);
            memcpy(dstPtr + 3 * dstStep, tmp3, sizeof(float) * remainDepth);

            srcPtr += 4 * pack;
            dstPtr += 4 * dstStep;
            realsize -= 4;
        }
        while (realsize > 0) {
            auto s0_f16 = vld1q_f16(srcPtr);
            float32x4_t d00_f32 = vcvt_f32_f16(vget_low_f16(s0_f16));
            vst1q_f32(tmp0, d00_f32);
            memcpy(dstPtr + 0 * dstStep, tmp0, sizeof(float) * remainDepth);
            srcPtr += pack;
            dstPtr += dstStep;
            realsize--;
        }
    }
}

static void MNNQuantAttentionKeyFP16(int8_t* dst, const float* source, float* sumKeyPtr, float* maxKeyPtr, int32_t* params) {
    int32_t kvNumHead = params[0];
    int32_t seqLen = params[1];
    int32_t headDim = params[2];
    int32_t blockNum = params[3];

    int32_t lP = params[5];
    int32_t hP = params[6];
    int32_t pastLength = params[7];
    int32_t kvHeadIdx = params[8];

    auto blockHeadDim = UP_DIV(headDim, blockNum);
    auto weightStride1 = ROUND_UP(blockHeadDim, lP) * hP;
    auto weightStride2 = lP * hP;
    auto packedWeightStride1 = weightStride1 + 2 * sizeof(float) * hP;

    auto sourceFp16 = (FLOAT16*)source;
    auto maxKeyFp16 = (FLOAT16*)maxKeyPtr;
    int8_t tempBuffer[8];
    float32x4_t neg128Vec = vdupq_n_f32(-128.0f);

    // Get max: [1, headDim]
    if (seqLen > 1) {
        for (int s = 0; s < seqLen; ++s) {
            const FLOAT16* keySrc = sourceFp16 + s * kvNumHead * headDim + kvHeadIdx * headDim;
            int d = 0;
            for (; d <= headDim - 16; d += 16) {
                float16x8_t maxVec0 = vld1q_f16(maxKeyFp16 + d);
                float16x8_t maxVec1 = vld1q_f16(maxKeyFp16 + d + 8);
                float16x8_t srcVec0 = vld1q_f16(keySrc + d);
                float16x8_t srcVec1 = vld1q_f16(keySrc + d + 8);
                maxVec0 = vmaxq_f16(maxVec0, srcVec0);
                maxVec1 = vmaxq_f16(maxVec1, srcVec1);
                vst1q_f16(maxKeyFp16 + d, maxVec0);
                vst1q_f16(maxKeyFp16 + d + 8, maxVec1);
            }
            for (; d <= headDim - 8; d += 8) {
                float16x8_t maxVec = vld1q_f16(maxKeyFp16 + d);
                float16x8_t srcVec = vld1q_f16(keySrc + d);
                maxVec = vmaxq_f16(maxVec, srcVec);
                vst1q_f16(maxKeyFp16 + d, maxVec);
            }
            for (; d < headDim; ++d) {
                maxKeyFp16[d] = ALIMAX(maxKeyFp16[d], keySrc[d]);
            }
        }
    }

    // Quant fp16
    for (int s = 0; s < seqLen; s++) {
        const FLOAT16* keySrc = sourceFp16 + s * kvNumHead * headDim + kvHeadIdx * headDim;

        float16x8_t minVec = vdupq_n_f16(keySrc[0]);
        float16x8_t maxVec = vdupq_n_f16(keySrc[0]);

        int d = 0;
        for (; d <= headDim - 8; d += 8) {
            float16x8_t srcVec = vld1q_f16(keySrc + d);
            float16x8_t maxKeyVec = vld1q_f16(maxKeyFp16 + d);
            float16x8_t keyDataF16 = vsubq_f16(srcVec, maxKeyVec);

            minVec = vminq_f16(minVec, keyDataF16);
            maxVec = vmaxq_f16(maxVec, keyDataF16);

            float32x4_t keyDataF32Low = vcvt_f32_f16(vget_low_f16(keyDataF16));
            float32x4_t keyDataF32High = vcvt_f32_f16(vget_high_f16(keyDataF16));
        }

        FLOAT16 minKey = vminvq_f16(minVec);
        FLOAT16 maxKey = vmaxvq_f16(maxVec);

        for (; d < headDim; ++d) {
            auto keydata = keySrc[d] - maxKeyFp16[d];
            minKey = ALIMIN(minKey, keydata);
            maxKey = ALIMAX(maxKey, keydata);
        }

        int outIndex = (pastLength + s) / hP;
        int inIndex  = (pastLength + s) % hP;

        float range = (float)maxKey - (float)minKey;
        float quantScaleVal = 0;
        float biasVal = minKey + 128.0f * range / 255.0;
        if (range <= 1e-6f) {
            quantScaleVal = 0.f;
        } else {
            quantScaleVal = 255.0f / range;
        }

        for (int k = 0; k < blockNum; ++k) {
            int8_t* weightDstBase = dst + outIndex * blockNum * packedWeightStride1 + k * packedWeightStride1;
            float* scaleDst = (float*)(weightDstBase + weightStride1);
            float* biasDst = scaleDst + hP;

            scaleDst[inIndex] = range / 255.f;
            biasDst[inIndex] = biasVal;

            float32x4_t scaleVecFp32 = vdupq_n_f32(quantScaleVal);
            float32x4_t negMinKeyVecF32 = vdupq_n_f32(-(float)minKey);

            const FLOAT16* currentKeyBlock = keySrc + k * blockHeadDim;
            const FLOAT16* currentMaxBlock = maxKeyFp16 + k * blockHeadDim;

            int32x4_t sumInt32_0 = vdupq_n_s32(0);
            int32x4_t sumInt32_1 = vdupq_n_s32(0);
            int headDimIdx = 0;
            for (; headDimIdx <= blockHeadDim - 8; headDimIdx += 8) {
                float16x8_t srcVecFp16 = vld1q_f16(currentKeyBlock + headDimIdx);
                float16x8_t maxVecFp16 = vld1q_f16(currentMaxBlock + headDimIdx);

                float16x8_t keyDataF16 = vsubq_f16(srcVecFp16, maxVecFp16);

                float32x4_t keyDataLowFp32 = vcvt_f32_f16(vget_low_f16(keyDataF16));
                float32x4_t keyDataHighFp32 = vcvt_f32_f16(vget_high_f16(keyDataF16));

                keyDataLowFp32 = vaddq_f32(keyDataLowFp32, negMinKeyVecF32);
                keyDataHighFp32 = vaddq_f32(keyDataHighFp32, negMinKeyVecF32);

                keyDataLowFp32 = vmulq_f32(keyDataLowFp32, scaleVecFp32);
                keyDataHighFp32 = vmulq_f32(keyDataHighFp32, scaleVecFp32);

                keyDataLowFp32 = vaddq_f32(keyDataLowFp32, neg128Vec);
                keyDataHighFp32 = vaddq_f32(keyDataHighFp32, neg128Vec);

                int32x4_t keyDataLowInt32 = vcvtaq_s32_f32(keyDataLowFp32);
                int32x4_t keyDataHighInt32 = vcvtaq_s32_f32(keyDataHighFp32);

                int16x4_t s16Low = vmovn_s32(keyDataLowInt32);
                int16x4_t s16High = vmovn_s32(keyDataHighInt32);

                int16x8_t s16Combined = vcombine_s16(s16Low, s16High);

                // sum
                sumInt32_0 = vaddq_s32(sumInt32_0, keyDataLowInt32);
                sumInt32_1 = vaddq_s32(sumInt32_1, keyDataHighInt32);

                int8x8_t s8Vec = vqmovn_s16(s16Combined);

                if (lP == 8) {
                    int i = headDimIdx / lP;
                    int8_t* dstPtr = weightDstBase + i * weightStride2 + inIndex * lP;
                    vst1_s8(dstPtr, s8Vec);
                } else if (lP == 4) {
                    vst1_s8(tempBuffer, s8Vec);
                    int iLow = headDimIdx / lP;
                    int iHigh = (headDimIdx + 4) / lP;

                    int8_t* dstPtrLow = weightDstBase + iLow * weightStride2 + inIndex * lP;
                    int8_t* dstPtrHigh = weightDstBase + iHigh * weightStride2 + inIndex * lP;

                    std::memcpy(dstPtrLow, tempBuffer, 4);
                    std::memcpy(dstPtrHigh, tempBuffer + 4, 4);
                } else {
                    vst1_s8(tempBuffer, s8Vec);
                    for (int nk = 0; nk < 8; ++nk) {
                        int headDimCurr = headDimIdx + nk;
                        int i = headDimCurr / lP;
                        int j = headDimCurr % lP;
                        weightDstBase[i * weightStride2 + inIndex * lP + j] = tempBuffer[nk];
                    }
                }

            }

            int32_t sumInt32 = vaddvq_s32(sumInt32_0) + vaddvq_s32(sumInt32_1);

            for (; headDimIdx < blockHeadDim; ++headDimIdx) {
                int i = headDimIdx / lP;
                int j = headDimIdx % lP;
                float keyVal = (float)currentKeyBlock[headDimIdx] - (float)currentMaxBlock[headDimIdx];
                float quantVal = (keyVal - minKey) * quantScaleVal - 128.0f;
                int32_t roundedVal = static_cast<int32_t>(roundf(quantVal));
                int8_t finalVal = static_cast<int8_t>(std::max(-128, std::min(127, roundedVal)));
                weightDstBase[i * weightStride2 + inIndex * lP + j] = finalVal;
                sumInt32 += finalVal;
            }

            // store sum
            sumKeyPtr[outIndex * hP + inIndex] = sumInt32 * range / 255.f + (minKey * (float)(blockHeadDim) + 128.0f * range * (float)(blockHeadDim) / 255.0);
        }
    }
}

static void MNNQuantAttentionValueFP16(int8_t* dst, const float* source, float* valueSum, int32_t* params) {
    // float   value src : [kvSeq,kvNumHead,headDim]
    // int8_t  value dest: [updiv(maxLength,flashAttentionBlockKv), updiv(headDim,hp),updiv(flashAttentionBlockKv,lp),hp,lp]
    // float   value sum: [updiv(maxLength,flashAttentionBlockKv), roundup(headDim,hp)]
    int32_t kvNumHead = params[0];
    int32_t seqLen = params[1];
    int32_t headDim = params[2];
    int32_t blockNum = params[3];
    int32_t maxLength = params[4];

    int32_t lP = params[5];
    int32_t hP = params[6];
    int32_t pastLength = params[7];
    int32_t kvHeadIdx = params[8];

    int32_t flashAttentionBlockKv = params[9];

    auto blockKvseq = UP_DIV(seqLen + pastLength, blockNum);
    auto weightStride2 = lP * hP;
    auto weightStride1 = UP_DIV(flashAttentionBlockKv, lP) * weightStride2;

    auto packedStride1 = (int)(weightStride1 + 2 * hP * sizeof(float));
    auto packedStride0 = UP_DIV(headDim, hP) * packedStride1;

    auto srcStride0 = kvNumHead * headDim;

    auto sourceFp16 = (FLOAT16*)source;

    // quant scale & bias
    if (pastLength == 0) {
        for (int d = 0; d < headDim; ++d) {
            float* scalePtr = (float*)(dst + (d / hP) * packedStride1 + weightStride1) + (d % hP);
            float* biasPtr = scalePtr + hP;

            // find min,max
            float dMax = sourceFp16[d + kvHeadIdx * headDim];
            float dMin = dMax;
            for (int s = 0; s < seqLen; ++s) {
                float data = sourceFp16[s * srcStride0 + d + kvHeadIdx * headDim];
                dMax = ALIMAX(dMax, data);
                dMin = ALIMIN(dMin, data);
            }

            // scale & bias
            float range = dMax - dMin;
            if (range < 1e-6) {
                scalePtr[0] = 0.f;
                biasPtr[0] = dMax;
            } else {
                float scale = range / 255.f;
                float bias  = range / 255.f * 128.f + dMin;
                scalePtr[0] = scale;
                biasPtr[0] = bias;
            }
        }
    }

    // copy the scale&bias to each blockKv
    //                                    pastLength == 0: First time prefill
    // (seqLen + pastLength) % flashAttentionBlockKv == 0: Open a new blockKv
    if (pastLength == 0 || (pastLength % flashAttentionBlockKv) == 0) {
        int32_t d0 = UP_DIV(maxLength, flashAttentionBlockKv);
        int32_t d1 = UP_DIV(headDim, hP);
        for (int k = 0; k < d0; ++k) {
            for (int r = 0; r < d1; ++r) {
                float* scalePtr = (float*)(dst + k * packedStride0 + r * packedStride1 + weightStride1);
                float* biasPtr  = scalePtr + hP;
                memcpy(scalePtr, dst + r * packedStride1 + weightStride1, hP * sizeof(float));
                memcpy(biasPtr, dst + r * packedStride1 + weightStride1 + hP * sizeof(float), hP * sizeof(float));
            }
        }
    }

    std::vector<float> qScales(headDim);
    std::vector<float> qBiases(headDim);
    std::vector<float> deqScales(headDim);
    std::vector<float> deqBiases(headDim);
    int8_t tmpQ[8];

    for (int d = 0; d < headDim; ++d) {
        float* scaleBase = (float*)(dst + (d / hP) * packedStride1 + weightStride1) + (d % hP);
        float* biasBase = scaleBase + hP;

        float s_val = scaleBase[0];
        float b_val = biasBase[0];

        deqScales[d] = s_val;
        deqBiases[d] = b_val;

        bool is_small = s_val < 1e-6f;
        qScales[d] = is_small ? 0.0f : (1.0f / s_val);
        qBiases[d] = is_small ? 0.0f : (-b_val / s_val);
    }

    const __fp16* srcBasePtr = sourceFp16 + kvHeadIdx * headDim;

    const int32_t sumStride = ROUND_UP(headDim, hP);

    for (int s = 0; s < seqLen; ++s) {
        int kvSeqIndx = s + pastLength;

        int blkIdx = kvSeqIndx / flashAttentionBlockKv;
        int blkRem = kvSeqIndx % flashAttentionBlockKv;

        int idxInnerCommon = blkIdx * packedStride0 + (blkRem / lP) * weightStride2 + (blkRem % lP);

        float* curSumRow = valueSum + blkIdx * sumStride;

        const __fp16* srcRow = srcBasePtr + s * srcStride0;

        int d = 0;
        for (; d <= headDim - 8; d += 8) {
            // --- Load Source ---
            float16x8_t vSrc16 = vld1q_f16(srcRow + d);
            float32x4_t vSrc0 = vcvt_f32_f16(vget_low_f16(vSrc16));
            float32x4_t vSrc1 = vcvt_high_f32_f16(vSrc16);

            // --- Load Quant Params ---
            float32x4_t vQs0 = vld1q_f32(&qScales[d]);
            float32x4_t vQb0 = vld1q_f32(&qBiases[d]);
            float32x4_t vQs1 = vld1q_f32(&qScales[d + 4]);
            float32x4_t vQb1 = vld1q_f32(&qBiases[d + 4]);

            // --- Quantize: x * qs + qb ---
            float32x4_t vRes0 = vaddq_f32(vmulq_f32(vSrc0, vQs0), vQb0);
            float32x4_t vRes1 = vaddq_f32(vmulq_f32(vSrc1, vQs1), vQb1);

            // --- Round & Saturate ---
            int32x4_t vInt32_0 = vcvtaq_s32_f32(vRes0);
            int32x4_t vInt32_1 = vcvtaq_s32_f32(vRes1);

            int16x8_t vInt16 = vcombine_s16(vqmovn_s32(vInt32_0), vqmovn_s32(vInt32_1));
            int8x8_t vInt8 = vqmovn_s16(vInt16); // Clamp to [-128, 127]

            vst1_s8(tmpQ, vInt8);
            for (int k = 0; k < 8; ++k) {
                int cur_d = d + k;
                int dstOffset = (cur_d / hP) * packedStride1 + idxInnerCommon + (cur_d % hP) * lP;
                dst[dstOffset] = tmpQ[k];
            }

            int16x8_t vXq16 = vmovl_s8(vInt8);
            float32x4_t vXqF0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vXq16)));
            float32x4_t vXqF1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vXq16)));

            float32x4_t vDs0 = vld1q_f32(&deqScales[d]);
            float32x4_t vDb0 = vld1q_f32(&deqBiases[d]);
            float32x4_t vDs1 = vld1q_f32(&deqScales[d + 4]);
            float32x4_t vDb1 = vld1q_f32(&deqBiases[d + 4]);

            // Dequant
            float32x4_t vDeq0 = vaddq_f32(vmulq_f32(vXqF0, vDs0), vDb0);
            float32x4_t vDeq1 = vaddq_f32(vmulq_f32(vXqF1, vDs1), vDb1);

            float* sumPtr = curSumRow + d;
            vst1q_f32(sumPtr, vaddq_f32(vld1q_f32(sumPtr), vDeq0));
            vst1q_f32(sumPtr + 4, vaddq_f32(vld1q_f32(sumPtr + 4), vDeq1));
        }

        for (; d < headDim; ++d) {
            float xf = (float)srcRow[d];

            float val_f = xf * qScales[d] + qBiases[d];
            int32_t val_i = (int32_t)roundf(val_f);
            if (val_i > 127) val_i = 127;
            if (val_i < -128) val_i = -128;
            int8_t xq = (int8_t)val_i;

            int dstOffset = (d / hP) * packedStride1 + idxInnerCommon + (d % hP) * lP;
            dst[dstOffset] = xq;

            curSumRow[d] += ((float)xq * deqScales[d] + deqBiases[d]);
        }
    }

/*
    // Quant fp16
    for (int d = 0; d < headDim; ++d) {
        // dst address
        int idxBase = (d / hP) * packedStride1 + (d % hP) * lP;
        int8_t*   dstBase = dst + idxBase;
        float*  scaleBase = (float*)(dst + (d / hP) * packedStride1 + weightStride1) + (d % hP);
        float*   biasBase = scaleBase + hP;
        float*   sumBase = valueSum + (d / hP) * hP + (d % hP);

        float qscale = scaleBase[0] < 1e-6 ? 0 : 1.0f / scaleBase[0];
        float qbias = scaleBase[0] < 1e-6 ? 0 : (-biasBase[0] / scaleBase[0]);
        // quant
        for (int s = 0; s < seqLen; ++s) {
            int kvSeqIndx = s + pastLength;
            int idxInner = (kvSeqIndx / flashAttentionBlockKv) * packedStride0 + (kvSeqIndx % flashAttentionBlockKv) / lP * weightStride2 + (kvSeqIndx % flashAttentionBlockKv) % lP;
            float xf = sourceFp16[s * srcStride0 + d + kvHeadIdx * headDim];
            int8_t xq = ALIMAX(ALIMIN(127, static_cast<int32_t>(roundf(xf * qscale + qbias))), -128);
            dstBase[idxInner] = xq;

            // sum
            int idxSum = (kvSeqIndx / flashAttentionBlockKv) * ROUND_UP(headDim, hP);
            sumBase[idxSum] += ((float)xq * scaleBase[0] + biasBase[0]);
        }
    }
        */
}

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

#ifdef MNN_LOW_MEMORY
void MNNAbsMaxFP16(const float* source, float* absmax, size_t src_depth_quad, size_t realSize, int pack) {
    if (pack == 4) {
        MNNAbsMaxFP16_Pack4(source, absmax, src_depth_quad, realSize, pack);
        return;
    }
    if (pack == 8) {
        MNNAbsMaxFP16_Pack8(source, absmax, src_depth_quad, realSize, pack);
        return;
    }
    // source: (src_depth_quad, realSize, pack)
    auto srcStep = pack * realSize;
    auto srcPtr = (FLOAT16*)source;
    auto dstPtr = (FLOAT16*)absmax;
    for (int i = 0; i < realSize; ++i) {
        FLOAT16 absmaxVal = 0; // absmaxVal>=0
        for (int c = 0; c < src_depth_quad; ++c) {
            auto src = srcPtr + c * srcStep + i * pack;
            for (int k = 0; k < pack; ++k) {
                if (std::abs(src[k]) > absmaxVal) {
                    absmaxVal = std::abs(src[k]);
                }
            }
        }
        dstPtr[i] = absmaxVal;
    }
    return;
}

static void MNNDynamicQuantFP16(const float* src, int8_t* dst, const float* scale, size_t src_depth_quad, size_t realSize, int pack, const float* bias = nullptr) {
    if (pack == 8) {
        MNNDynamicQuantFP16_Pack8(src, dst, scale, src_depth_quad,realSize, nullptr, pack);
        return;
    }
    if (pack == 4) {
        MNNDynamicQuantFP16_Pack4(src, dst, scale, src_depth_quad,realSize, nullptr, pack);
        return;
    }
    int8_t* dstPtr = dst;
    auto srcPtr = (FLOAT16*)src;

    for (int i = 0; i < realSize; ++i) {
        auto scaleVal = static_cast<FLOAT16>(scale[i]);
        for (int c = 0; c < src_depth_quad; ++c) {
            auto srcZ = srcPtr + c * pack * realSize + i * pack;
            auto dstZ = dstPtr + c * pack * realSize + i * pack;
            for (int k = 0; k < pack; ++k) {
                int val = (int)roundf(srcZ[k] * scaleVal);
                dstZ[k] = val;
            }
        }
    }
    return;
}

static void MNNAsyQuantFunc_Arm82(int8_t* dst, const float* src, float* qscale, float* qbias, const size_t* info) {
    // input shape: [kernelsize, blockNum, blockLU, EP, LP]
    // qscale&qbias [blockNum, EP]
    auto blockNum = info[0];
    auto EP = info[1];        // real area for data
    auto LP = info[2];        // Innermost data layout, may come from backend's pack or gemmint8 units' SRC_UNIT
    auto DST_XUNIT = info[3]; // backend gemmint8 units
    auto SRC_UNIT = info[4];
    auto kernelsize = info[5];
    auto blockLU = info[6];
    auto stride0 = blockNum * blockLU * EP * LP;
    auto stride1 = blockLU * EP * LP;
    auto srcPtr = (FLOAT16*)src;
#ifdef __aarch64__
    if (LP == 4 || LP == 8) {
        for (int k = 0; k < kernelsize; ++k) {
            for (int i = 0; i < blockNum; ++i) {
                if (LP == 4) {
                    MNNDynamicQuantFP16_Pack4((float*)(srcPtr + k * stride0 + i * stride1), dst + k * stride0 + i * stride1, qscale + i * EP, blockLU, EP, qbias + i * EP, LP);
                }
                if (LP == 8) {
                    MNNDynamicQuantFP16_Pack8((float*)(srcPtr + k * stride0 + i * stride1), dst + k * stride0 + i * stride1, qscale + i * EP, blockLU, EP, qbias + i * EP, LP);
                }
            }
        }
        return;
    }
#endif
    for (int i = 0; i < EP; ++i) {
        for (int bk = 0; bk < blockNum; ++bk) {
            float quant_scale = qscale[i + bk * EP];
            float quant_bias  = qbias[i + bk * EP];
            for (int n = 0; n < kernelsize; ++n) {
                for (int k = 0; k < blockLU; ++k) {
                    for (int j = 0; j < LP; ++j) {
                        int dataIndx = n * stride0 + bk * stride1 + k * EP * LP + i * LP + j;
                        auto data_ = static_cast<float>(srcPtr[dataIndx]);
                        int qval = static_cast<int32_t>(roundf(data_ * quant_scale + quant_bias));
                        dst[dataIndx] = qval;
                    }
                }
            }
        }
    }
}

static void MNNAsyQuantInfo_FP16(float* scale, float* bias, float* qscale, float* qbias, float* dstMin, float* dstMax, float* src, const size_t* info) {
    auto blockNum = info[0];
    auto plane = info[1];        // real area for data
    auto innerSide = info[2];    // Innermost data layout, may come from backend's pack or gemmint8 units' SRC_UNIT
    auto DST_XUNIT = info[3];
    auto kernelsize = info[5];
    auto blockLU = info[6];
    auto stride0 = blockNum * blockLU * plane * innerSide;
    auto stride1 = blockLU * plane * innerSide;
    auto srcPtr = (FLOAT16*)src;

    // input shape: [kernelsize,blocknum,blocklu,DST_XUNIT,SRC_UNIT] or [ic/core->pack, plane, core->pack]
    // dequant scale/bias : [EU, blockNum, step]
    // quant scale/bias: [blockNum, plane]
    if (info[7] == 1) { // scale&bias:[1]
        FLOAT16 maxval, minval;
        ARM82CountMinMaxValue(src, (float*)(&minval), (float*)(&maxval) , kernelsize * stride0);
        if (info[8] == 1 && (maxval - minval) > 1e-7) {
            if (minval > 0.f) {
                minval = 0.f;
            } else if (maxval < 0.f){
                maxval = 0.f;
            }
        }
        auto range = maxval - minval;
        if (range <= 1e-7) {
            scale[0] = 1.f;
            qscale[0] = 1.f;
            qbias[0] = -maxval;
            bias[0] = maxval;
        } else {
            qscale[0] = 255.f / range;
            scale[0] = range / 255.f;
            qbias[0] = roundf(-minval * 255.f / range)- 128.f;
            bias[0] = -qbias[0] * scale[0];
        }
        return;
    }

#ifdef __aarch64__
    if (DST_XUNIT == 12 || DST_XUNIT == 16) { // Arm82/SME2, fp16: core->pack=8, SRC_UNIT=4
        // max,min shape: [blockNum, EP]
        if (innerSide == 4) {
            for (int i = 0; i < kernelsize; ++i) {
                MNNLocalMinMaxFP16_Pack4(dstMin, dstMax, (float*)(srcPtr + i * stride0), blockNum, blockLU, plane, innerSide, i);
            }
        }
        if (innerSide == 8) {
            for (int i = 0; i < kernelsize; ++i) {
                MNNLocalMinMaxFP16_Pack8(dstMin, dstMax, (float*)(srcPtr + i * stride0), blockNum, blockLU, plane, innerSide, i);
            }
        }
        // scale, bias
        if (DST_XUNIT == 12) {
            auto success = MNNAsyLocalQuantInfo_EP12_FP16(scale, bias, qscale, qbias, dstMin, dstMax, info);
            if (!success) {
                MNN_ERROR("Call error: MNNAsyLocalQuantInfo_EP12_FP16\n");
                return;
            }
            return;
        }
        if (DST_XUNIT == 16) {
            auto success = MNNAsyLocalQuantInfo_EP16_FP16(scale, bias, qscale, qbias, dstMin, dstMax, info);
            if (!success) {
                MNN_ERROR("Call error: MNNAsyLocalQuantInfo_EP16_FP16\n");
                return;
            }
            return;
        }
    }
    if (DST_XUNIT == 10 && innerSide == 8) { // Arm86, fp16: core->pack=8, SRC_UNIT=8
        // max,min shape: [blockNum, plane]
        for (int i = 0; i < kernelsize; ++i) {
            MNNLocalMinMaxFP16_Pack8(dstMin, dstMax, (float*)(srcPtr + i * stride0), blockNum, blockLU, plane, innerSide, i);
        }
        // scale, bias
        auto success = MNNAsyLocalQuantInfo_EP10_FP16(scale, bias, qscale, qbias, dstMin, dstMax, info);
        if (!success) {
            MNN_ERROR("Call error: MNNAsyLocalQuantInfo_EP10_FP16\n");
            return;
        }
        return;
    }
#else
    // aarch32
    // max,min shape: [blockNum, plane]
    auto minPtr = (FLOAT16*)dstMin;
    auto maxPtr = (FLOAT16*)dstMax;
    for (int i = 0; i < plane; ++i) {
        for (int bk = 0; bk < blockNum; ++bk) {
            auto idx0 = i * innerSide + bk * stride1;
            auto max_ = srcPtr[idx0];
            auto min_ = max_;
            for (int n = 0; n < kernelsize; ++n) {
                for (int k = 0; k < blockLU; ++k) {
                    for (int j = 0; j < innerSide; ++j) {
                        auto dataIndx = idx0 + n * stride0 + k * (plane * innerSide) + j;
                        auto data_ = srcPtr[dataIndx];
                        max_ = ALIMAX(max_, data_);
                        min_ = ALIMIN(min_, data_);
                    }
                }
            }
            auto sindx = i + bk * plane;
            minPtr[sindx] = min_;
            maxPtr[sindx] = max_;
        }
    }
    // scale, bias
    for (int i = 0; i < plane; ++i) {
        auto step = ALIMIN(DST_XUNIT, plane - (i / DST_XUNIT) * DST_XUNIT);
        auto sind0 = (i / DST_XUNIT) * DST_XUNIT * blockNum + (i % DST_XUNIT);
        for (int k = 0; k < blockNum; ++k) {
            auto sind = sind0 + k * step;
            auto qind = i + k * plane;
            auto max_ = (float)maxPtr[qind];
            auto min_ = (float)minPtr[qind];
            auto range = max_ - min_;
            if (fabs(range) < 1e-7) {
                qscale[qind] = 0.f;
                qbias[qind] = 0.f;
                scale[sind] = 0.f;
                bias[sind] = max_;
            } else {
                qscale[qind] = 255.f / range;
                qbias[qind] = -min_ * 255.f / range - 128.0f;
                scale[sind] = range / 255.f;
                bias[sind] = min_ + (128.f / 255.f) * range;

            }
        }
    }
#endif
}

#endif // MNN_LOW_MEMORY

#define EXP_APPROX_MIN_INPUT vdupq_n_f32(-88.0f)
#define EXP_APPROX_MAX_INPUT vdupq_n_f32(88.0f)
#define EXP_APPROX_LN2         vdupq_n_f32(0.69314718056f)  // ln(2)
#define EXP_APPROX_LN2_INV     vdupq_n_f32(1.44269504089f)   // 1/ln(2)
// Fourth-order polynomial approximation coefficients of exp(r):
// P(x) = c4*x^4 + c3*x^3 + c2*x^2 + c1*x + c0
#define EXP_APPROX_C4          vdupq_n_f32(0.0416624f)
#define EXP_APPROX_C3          vdupq_n_f32(0.166665f)
#define EXP_APPROX_C2          vdupq_n_f32(0.500000f)
#define EXP_APPROX_C1          vdupq_n_f32(1.0f)
#define EXP_APPROX_C0          vdupq_n_f32(1.0f)

#ifndef __aarch64__
static inline float32x4_t vrndaq_f32_compat(float32x4_t x) {
    float32x4_t sign = vbslq_f32(vdupq_n_u32(0x80000000), x, vdupq_n_f32(0.0f));
    return vcvtq_f32_s32(vcvtq_s32_f32(vaddq_f32(x, vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(-0.5f), vdupq_n_f32(0.5f)))));
}
#endif

static inline float32x4_t expApprox(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, EXP_APPROX_MIN_INPUT), EXP_APPROX_MAX_INPUT);

    float32x4_t k_float;
    float32x4_t r;
    float32x4_t exp_r;
#if defined(__aarch64__)
    k_float = vrndaq_f32(vmulq_f32(x, EXP_APPROX_LN2_INV));

    // r = x - k * ln(2)
    r = vfmsq_f32(x, k_float, EXP_APPROX_LN2);

    // P(r) = (c0 + c2*r^2 + c4*r^4) + r*(c1 + c3*r^2)
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p_odd = vfmaq_f32(EXP_APPROX_C1, EXP_APPROX_C3, r2);

    float32x4_t p_even = vfmaq_f32(EXP_APPROX_C0, EXP_APPROX_C2, r2);
    p_even = vfmaq_f32(p_even, EXP_APPROX_C4, vmulq_f32(r2, r2));
    exp_r = vfmaq_f32(p_even, p_odd, r);
#else

    k_float = vrndaq_f32_compat(vmulq_f32(x, EXP_APPROX_LN2_INV));


    r = vsubq_f32(x, vmulq_f32(k_float, EXP_APPROX_LN2));

    // 2. c0 + r*(c1 + r*(c2 + r*(c3 + r*c4)))
    exp_r = vmlaq_f32(EXP_APPROX_C3, EXP_APPROX_C4, r); // c3 + c4*r
    exp_r = vmlaq_f32(EXP_APPROX_C2, exp_r, r);         // c2 + r*(...)
    exp_r = vmlaq_f32(EXP_APPROX_C1, exp_r, r);         // c1 + r*(...)
    exp_r = vmlaq_f32(EXP_APPROX_C0, exp_r, r);         // c0 + r*(...)

#endif

    int32x4_t k_int = vcvtq_s32_f32(k_float);
    int32x4_t k_shifted = vshlq_n_s32(k_int, 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(exp_r), k_shifted));
}
static void MNNSoftmaxFp16_Pack8(float* dest, const float* source, float* runningMax, float* runningSum, float* updateScale, int outside, int reduceSize, int kvSeqOffset, int validOffset, int pack, bool mask) {
    auto softmaxDst = (FLOAT16*)dest;
    auto softmaxSrc = (FLOAT16*)source;

    if (pack != 8) {
        MNN_ERROR("MNNSoftmaxFp16_Pack8 only support pack=8\n");
        return;
    }

    const int packUnit = 8;
    int reduceSizeOuter = UP_DIV(reduceSize, packUnit);
    int stride0 = outside * packUnit;

    static const uint16_t idx16Data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    static const uint32_t idx32Data[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint16x8_t vIdx16 = vld1q_u16(idx16Data);
    const uint32x4_t vIdx32Lo = vld1q_u32(idx32Data);
    const uint32x4_t vIdx32Hi = vld1q_u32(idx32Data + 4);

    // Loop Tiling: Unroll K by 16
    // 16 * 8 * 2 = 256 Bytes
    for (int k = 0; k < outside; k += 16) {
        int count = ALIMIN(16, outside - k);

        // Fast path: causal mask covers the whole tile, rows within a chunk are contiguous
        if (mask && kvSeqOffset > (k + count - 1) + validOffset) {
            if (updateScale) {
                for (int i = 0; i < count; ++i) {
                    updateScale[k + i] = 1.0f;
                }
            }
            for (int j = 0; j < reduceSizeOuter; ++j) {
                memset(softmaxDst + j * stride0 + k * packUnit, 0, count * packUnit * sizeof(__fp16));
            }
            continue;
        }

        int validLens[16];
        bool isRowValid[16];
        float currentMax[16];
        float currentSum[16];

        for (int i = 0; i < count; ++i) {
            int currentK = k + i;
            if (mask && kvSeqOffset > currentK + validOffset) {
                isRowValid[i] = false;
                validLens[i] = 0;
                if (updateScale) updateScale[currentK] = 1.0f;
            } else {
                isRowValid[i] = true;
                validLens[i] = mask ? ALIMIN(reduceSize, currentK + (validOffset + 1) - kvSeqOffset) : reduceSize;
            }
            currentMax[i] = runningMax ? runningMax[currentK] : -65504.0f;
            currentSum[i] = 0.0f;
        }

        for (int i = 0; i < count; ++i) {
            auto rowSrc = softmaxSrc + (k + i) * packUnit;
            auto rowDst = softmaxDst + (k + i) * packUnit;
            if (!isRowValid[i]) {
                for (int j = 0; j < reduceSizeOuter; ++j) {
                    memset(rowDst + j * stride0, 0, packUnit * sizeof(__fp16));
                }
                continue;
            }
            const int len = validLens[i];
            const int fullC = len / packUnit;
            const int remain = len - fullC * packUnit;

            // 1. row max: vertical accumulate, single horizontal reduce
            float16x8_t vMax8 = vdupq_n_f16(-65504.0f);
            for (int j = 0; j < fullC; ++j) {
                vMax8 = vmaxq_f16(vMax8, vld1q_f16(rowSrc + j * stride0));
            }
            if (remain > 0) {
                // select lanes < remain; garbage lanes (possibly NaN) must be dropped before fmax
                uint16x8_t m16 = vcltq_u16(vIdx16, vdupq_n_u16((uint16_t)remain));
                uint16x8_t raw = vreinterpretq_u16_f16(vld1q_f16(rowSrc + fullC * stride0));
                uint16x8_t fill = vreinterpretq_u16_f16(vdupq_n_f16(-65504.0f));
                vMax8 = vmaxq_f16(vMax8, vreinterpretq_f16_u16(vbslq_u16(m16, raw, fill)));
            }
            const float finalMax = ALIMAX(currentMax[i], (float)vmaxvq_f16(vMax8));
            currentMax[i] = finalMax;

            // 2. exp(x - max) and row sum
            const float32x4_t vMax = vdupq_n_f32(finalMax);
            float32x4_t vSum0 = vdupq_n_f32(0.0f);
            float32x4_t vSum1 = vdupq_n_f32(0.0f);
            for (int j = 0; j < fullC; ++j) {
                float16x8_t srcVal = vld1q_f16(rowSrc + j * stride0);
                float32x4_t low = expApprox(vsubq_f32(vcvt_f32_f16(vget_low_f16(srcVal)), vMax));
                float32x4_t high = expApprox(vsubq_f32(vcvt_f32_f16(vget_high_f16(srcVal)), vMax));
                vSum0 = vaddq_f32(vSum0, low);
                vSum1 = vaddq_f32(vSum1, high);
                vst1q_f16(rowDst + j * stride0, vcombine_f16(vcvt_f16_f32(low), vcvt_f16_f32(high)));
            }
            if (remain > 0) {
                float16x8_t srcVal = vld1q_f16(rowSrc + fullC * stride0);
                float32x4_t low = expApprox(vsubq_f32(vcvt_f32_f16(vget_low_f16(srcVal)), vMax));
                float32x4_t high = expApprox(vsubq_f32(vcvt_f32_f16(vget_high_f16(srcVal)), vMax));
                const uint32x4_t vRemain = vdupq_n_u32((uint32_t)remain);
                const float32x4_t vZero = vdupq_n_f32(0.0f);
                low = vbslq_f32(vcltq_u32(vIdx32Lo, vRemain), low, vZero);
                high = vbslq_f32(vcltq_u32(vIdx32Hi, vRemain), high, vZero);
                vSum0 = vaddq_f32(vSum0, low);
                vSum1 = vaddq_f32(vSum1, high);
                vst1q_f16(rowDst + fullC * stride0, vcombine_f16(vcvt_f16_f32(low), vcvt_f16_f32(high)));
            }
            for (int j = fullC + (remain > 0 ? 1 : 0); j < reduceSizeOuter; ++j) {
                memset(rowDst + j * stride0, 0, packUnit * sizeof(__fp16));
            }
            currentSum[i] = vaddvq_f32(vaddq_f32(vSum0, vSum1));
        }

        if (runningMax != nullptr && runningSum != nullptr && updateScale != nullptr) {
            // Incremental (flash) stats, 4 rows per step; masked rows fold to scale=1, sum=0
            int i = 0;
            for (; i + 3 < count; i += 4) {
                float32x4_t vOld = vld1q_f32(runningMax + k + i);
                float32x4_t vNew = vld1q_f32(currentMax + i);
                float32x4_t vScale = expApprox(vsubq_f32(vOld, vNew));
                float32x4_t vNewSum = vfmaq_f32(vld1q_f32(currentSum + i), vld1q_f32(runningSum + k + i), vScale);
                vst1q_f32(runningSum + k + i, vNewSum);
                vst1q_f32(runningMax + k + i, vNew);
                vst1q_f32(updateScale + k + i, vScale);
            }
            for (; i < count; ++i) {
                int currentK = k + i;
                float scaleForSum = expf(runningMax[currentK] - currentMax[i]);
                runningSum[currentK] = runningSum[currentK] * scaleForSum + currentSum[i];
                runningMax[currentK] = currentMax[i];
                updateScale[currentK] = scaleForSum;
            }
        } else {
            for (int i = 0; i < count; ++i) {
                int currentK = k + i;
                if (!isRowValid[i]) continue;

                float sum = currentSum[i];
                if (runningMax && runningSum) {
                    sum += runningSum[currentK] * expf(runningMax[currentK] - currentMax[i]);
                }
                float scale = 1.0f / (sum + 1e-20f);
                float16x8_t scaleVec = vdupq_n_f16((__fp16)scale);

                // Normalize Pass: tail lanes already hold zeros, full-vector multiply is safe
                const int len = validLens[i];
                for (int j = 0; j < reduceSizeOuter; ++j) {
                    if (j * packUnit >= len) break;
                    auto dstPtr = softmaxDst + j * stride0 + currentK * packUnit;
                    vst1q_f16(dstPtr, vmulq_f16(vld1q_f16(dstPtr), scaleVec));
                }
            }
        }
    }
}

static void MNNSoftmaxFp16_Pack1(float* dest, const float* source, float* runningMax, float* runningSum, float* updateScale, int outside, int reduceSize, int kvSeqOffset, int validOffset, bool mask) {
    auto softmaxDst = (FLOAT16*)dest;
    auto softmaxSrc = (FLOAT16*)source;

    for (int k = 0; k < outside; ++k) {
        int currentValidSize = reduceSize;
        bool isRowValid = true;

        if (mask) {
            if (kvSeqOffset > k + validOffset) {
                isRowValid = false;
                currentValidSize = 0;
                if (updateScale) updateScale[k] = 1.0f;
            } else {
                currentValidSize = ALIMIN(reduceSize, k + (validOffset + 1) - kvSeqOffset);
            }
        }

        if (!isRowValid || currentValidSize == 0) {
            memset(softmaxDst + k * reduceSize, 0, reduceSize * sizeof(__fp16));
            continue;
        }

        auto srcRow = softmaxSrc + k * reduceSize;
        auto dstRow = softmaxDst + k * reduceSize;

        float oldMax = runningMax ? runningMax[k] : -65504.0f;
        float16x8_t maxVec = vdupq_n_f16(-65504.0f);

        // Unroll 4 (32 elements per loop)
        int i = 0;
        for (; i <= currentValidSize - 32; i += 32) {
            float16x8_t v0 = vld1q_f16(srcRow + i + 0);
            float16x8_t v1 = vld1q_f16(srcRow + i + 8);
            float16x8_t v2 = vld1q_f16(srcRow + i + 16);
            float16x8_t v3 = vld1q_f16(srcRow + i + 24);

            maxVec = vmaxq_f16(maxVec, v0);
            maxVec = vmaxq_f16(maxVec, v1);
            maxVec = vmaxq_f16(maxVec, v2);
            maxVec = vmaxq_f16(maxVec, v3);
        }
        // Handle remaining blocks of 8
        for (; i <= currentValidSize - 8; i += 8) {
            maxVec = vmaxq_f16(maxVec, vld1q_f16(srcRow + i));
        }

        // Horizontal Max reduction
        float newMax = vmaxvq_f16(maxVec);

        // Handle remaining scalars (Tail)
        for (; i < currentValidSize; ++i) {
            newMax = ALIMAX(newMax, (float)srcRow[i]);
        }

        float finalMax = ALIMAX(oldMax, newMax);
        float32x4_t finalMaxVec = vdupq_n_f32(finalMax);

        float sum = 0.0f;
        float32x4_t sumVec = vdupq_n_f32(0.0f);

        i = 0;
        // Unroll 2 (16 elements). Exp is heavy, unroll 4 might cause register spilling.
        for (; i <= currentValidSize - 16; i += 16) {
            float16x8_t v0 = vld1q_f16(srcRow + i);
            float16x8_t v1 = vld1q_f16(srcRow + i + 8);

            // Process v0
            float32x4_t v0_lo = vcvt_f32_f16(vget_low_f16(v0));
            float32x4_t v0_hi = vcvt_f32_f16(vget_high_f16(v0));
            v0_lo = expApprox(vsubq_f32(v0_lo, finalMaxVec));
            v0_hi = expApprox(vsubq_f32(v0_hi, finalMaxVec));
            sumVec = vaddq_f32(sumVec, v0_lo);
            sumVec = vaddq_f32(sumVec, v0_hi);
            vst1q_f16(dstRow + i, vcombine_f16(vcvt_f16_f32(v0_lo), vcvt_f16_f32(v0_hi)));

            // Process v1
            float32x4_t v1_lo = vcvt_f32_f16(vget_low_f16(v1));
            float32x4_t v1_hi = vcvt_f32_f16(vget_high_f16(v1));
            v1_lo = expApprox(vsubq_f32(v1_lo, finalMaxVec));
            v1_hi = expApprox(vsubq_f32(v1_hi, finalMaxVec));
            sumVec = vaddq_f32(sumVec, v1_lo);
            sumVec = vaddq_f32(sumVec, v1_hi);
            vst1q_f16(dstRow + i + 8, vcombine_f16(vcvt_f16_f32(v1_lo), vcvt_f16_f32(v1_hi)));
        }

        // Handle remaining blocks of 8
        for (; i <= currentValidSize - 8; i += 8) {
            float16x8_t v = vld1q_f16(srcRow + i);
            float32x4_t v_lo = vcvt_f32_f16(vget_low_f16(v));
            float32x4_t v_hi = vcvt_f32_f16(vget_high_f16(v));

            v_lo = expApprox(vsubq_f32(v_lo, finalMaxVec));
            v_hi = expApprox(vsubq_f32(v_hi, finalMaxVec));

            sumVec = vaddq_f32(sumVec, v_lo);
            sumVec = vaddq_f32(sumVec, v_hi);

            vst1q_f16(dstRow + i, vcombine_f16(vcvt_f16_f32(v_lo), vcvt_f16_f32(v_hi)));
        }

        // Handle Tail scalars
        if (i < currentValidSize) {
             __fp16 tempDst[8];
            int remain = currentValidSize - i;
            auto sPtr = srcRow + i;
            for (int p = 0; p < remain; ++p) {
                float val = expf((float)sPtr[p] - finalMax);
                sum += val;
                tempDst[p] = (__fp16)val;
            }
            memcpy(dstRow + i, tempDst, remain * sizeof(__fp16));
            i += remain; // align i to currentValidSize
        }

        sum += vaddvq_f32(sumVec);

        // Fill remaining invalid part with 0
        if (currentValidSize < reduceSize) {
            memset(dstRow + currentValidSize, 0, (reduceSize - currentValidSize) * sizeof(__fp16));
        }

        if (runningMax && runningSum && updateScale) {
            float scaleForSum = expf(oldMax - finalMax);
            runningSum[k] = runningSum[k] * scaleForSum + sum;
            runningMax[k] = finalMax;
            updateScale[k] = scaleForSum;
        } else {
            if (runningMax && runningSum) {
                sum += runningSum[k] * expf(oldMax - finalMax);
            }
            float scale = 1.0f / (sum + 1e-20f);
            float16x8_t scaleVec = vdupq_n_f16((__fp16)scale);

            // Unroll 4 (32 elements) for throughput
            i = 0;
            for (; i <= currentValidSize - 32; i += 32) {
                float16x8_t v0 = vld1q_f16(dstRow + i);
                float16x8_t v1 = vld1q_f16(dstRow + i + 8);
                float16x8_t v2 = vld1q_f16(dstRow + i + 16);
                float16x8_t v3 = vld1q_f16(dstRow + i + 24);

                vst1q_f16(dstRow + i, vmulq_f16(v0, scaleVec));
                vst1q_f16(dstRow + i + 8, vmulq_f16(v1, scaleVec));
                vst1q_f16(dstRow + i + 16, vmulq_f16(v2, scaleVec));
                vst1q_f16(dstRow + i + 24, vmulq_f16(v3, scaleVec));
            }
            for (; i <= currentValidSize - 8; i += 8) {
                float16x8_t v = vld1q_f16(dstRow + i);
                vst1q_f16(dstRow + i, vmulq_f16(v, scaleVec));
            }
            for (; i < currentValidSize; ++i) {
                dstRow[i] = (__fp16)((float)dstRow[i] * scale);
            }
        }
    }
}


static void MNNSoftmaxFp16(float* dest, const float* source, float* runningMax, float* runningSum, float* updateScale, int outside, int reduceSize, int kvSeqOffset, int validOffset, int pack, bool mask) {
    // source shape: [reduceSizeOuter, outside, reduceSizeInner]
    // for C4, [up_div(reduceSize,8), outside,8] => reduceSizeOuter=up_div(reduceSize,8), reduceSizeInner=8
    // for C,  [outside, reduceSize]             => reduceSizeOuter=1, reduceSizeInner=reduceSize
    if (pack == 8) {
        MNNSoftmaxFp16_Pack8(dest, source, runningMax, runningSum, updateScale, outside, reduceSize, kvSeqOffset, validOffset, pack, mask);
        return;
    }
    if (pack == 1) {
        MNNSoftmaxFp16_Pack1(dest, source, runningMax, runningSum, updateScale, outside, reduceSize, kvSeqOffset, validOffset, mask);
        return;
    }
    MNN_ERROR("MNNSoftMaxFp16 not support pack!=8 and pack!=1\n");
    return;
}

static CoreFunctions* gInstance = nullptr;
static CoreInt8Functions* gArm82CoreInt8Functions = nullptr;

bool Arm82Functions::init() {
    using Vec = MNN::Math::Vec<FLOAT16, 8>;
    auto origin = MNNGetCoreFunctions();
#define FUNC_PTR_ASSIGN(dst, src) dst = (decltype(dst))(src)
    gInstance = new CoreFunctions;
    gArm82CoreInt8Functions = new CoreInt8Functions;
    *gArm82CoreInt8Functions = *MNNGetInt8CoreFunctions();
    gInstance->int8MatmulRelatedFunctions = origin->int8MatmulRelatedFunctions;
    {
        if (origin->supportSDot) {
            gArm82CoreInt8Functions->MNNPackC4Int8ForMatMul_A = _Arm82MNNPackC4ForMatMul_A<12, 4>;
            gInstance->arm82MatmulRelatedFunctions = origin->arm82MatmulRelatedFunctions;
            gInstance->arm82MatmulRelatedFunctions.MNNPackC4Int8ForMatMul_A = _Arm82MNNPackC4ForMatMul_A<12, 4>;
        }
        if (origin->supportI8mm) {
            gArm82CoreInt8Functions->MNNPackC4Int8ForMatMul_A = _ArmBasicMNNPackC4ForMatMul_A_L8<10, 8>;
            gInstance->supportI8mm = true;
        }
    }

    FUNC_PTR_ASSIGN(gInstance->MNNFp32ToLowp, MNNQuantizeFP16);
#if defined(MNN_USE_NEON) && defined(__aarch64__)
    FUNC_PTR_ASSIGN(gInstance->MNNLowpToFp32, MNNFp16ToFp32);
#else
    FUNC_PTR_ASSIGN(gInstance->MNNLowpToFp32, MNNDequantizeFP16);
#endif
    gInstance->bytes = 2;

    // Packed
    gInstance->pack = 8;
    FUNC_PTR_ASSIGN(gInstance->MNNPackCUnit, MNNPackC8FP16);
    FUNC_PTR_ASSIGN(gInstance->MNNUnpackCUnit, MNNUnPackC8FP16);
    FUNC_PTR_ASSIGN(gInstance->MNNPackCUnitTranspose, MNNPackTransposeInt16C8);
    FUNC_PTR_ASSIGN(gInstance->MNNUnpackCUnitTranspose, MNNUnpackTransposeInt16C8);
    FUNC_PTR_ASSIGN(gInstance->MNNConvRunForLineDepthwise, MNNConvRunForLineDepthwiseFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNAxByClampBroadcastUnit, MNNAxByClampBroadcastC8FP16);
    FUNC_PTR_ASSIGN(gInstance->MNNMatrixSub, MNNMatrixSubFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNMatrixAdd, MNNMatrixAddFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNStrassenMergeCFunction, ARM82StrassenMerge);
    gInstance->MNNReorderWeightInt4 = origin->MNNReorderWeightInt4;
    gInstance->MNNSumWeightInt8 = origin->MNNSumWeightInt8;
    gInstance->MNNSumWeightInt8SmeHp128 = origin->MNNSumWeightInt8SmeHp128;
    gInstance->penalty = 2.0f;
    FUNC_PTR_ASSIGN(gInstance->MNNScaleAndAddBias, MNNScaleAndAddBiasFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleComputeCord, MNNGridSampleComputeCordFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleComputeCordReflect, MNNGridSampleComputeCordReflect);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleInterp, MNNGridSampleInterp);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleInterpGrad, MNNGridSampleInterpGrad);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleComputeCord3D, MNNGridSampleComputeCord3DFp16);
    FUNC_PTR_ASSIGN(gInstance->MNNGridSampleInterp3D, MNNGridSampleInterp3D);
    FUNC_PTR_ASSIGN(gInstance->MNNRoiPoolingMax, MNNRoiPoolingMaxFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNRoiAlignMax, MNNRoiAlignMaxFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNRoiAlignAvg, MNNRoiAlignAvgFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNCopyC4WithStride, MNNCopyC8WithStrideFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNAddC4WithStride, MNNAddC8WithStrideFP16);

    // MatMul
    FUNC_PTR_ASSIGN(gInstance->MNNGetMatMulPackMode, Arm82MNNGetMatMulPackMode);
    FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMul, MNNPackedMatMulFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulRemain, MNNPackedMatMulRemainFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNPackC4ForMatMul_A, Arm82MNNPackForMatMul_A);
    FUNC_PTR_ASSIGN(gInstance->MNNPackForMatMul_B, Arm82MNNPackForMatMul_B);

    FUNC_PTR_ASSIGN(gInstance->MNNSoftmax, MNNSoftmaxFp16);
#if defined(__aarch64__)
    gInstance->supportFp16arith = origin->supportFp16arith;
    gInstance->supportSDot = origin->supportSDot;
    gInstance->supportI8mm = origin->supportI8mm;
    gInstance->supportSME2 = origin->supportSME2;
#if defined(MNN_SME2) && defined(MNN_SUPPORT_TRANSFORMER_FUSE) && defined(__aarch64__) && defined(MNN_USE_NEON)
    gInstance->supportFp16FML = origin->supportFp16FML;
#endif
    gInstance->smeCoreNumber = origin->smeCoreNumber;
    gInstance->perfCoreNumber = origin->perfCoreNumber;
#ifdef MNN_LOW_MEMORY
    // Dynamic Qaunt Helper Functions
    FUNC_PTR_ASSIGN(gInstance->MNNAbsMax, MNNAbsMaxFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNQuantScale, MNNQuantScaleFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNDynamicQuant, MNNDynamicQuantFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNAsyQuantFunc, MNNAsyQuantFunc_Arm82);
    FUNC_PTR_ASSIGN(gInstance->MNNAsyQuantInfo, MNNAsyQuantInfo_FP16); // return 'plane' min&max
    FUNC_PTR_ASSIGN(gInstance->MNNDynamicUpdateConvBiasScale, origin->MNNDynamicUpdateConvBiasScale);

    if (origin->supportSDot) {
        FUNC_PTR_ASSIGN(gInstance->MNNGeneralIm2Col, MNNGeneralIm2col_Arm82);
        gInstance->arm82MatmulRelatedFunctions.MNNGeneralIm2Col = MNNGeneralIm2col_Arm82;
    }
    if (origin->supportI8mm) {
        FUNC_PTR_ASSIGN(gInstance->MNNGeneralIm2Col, MNNGeneralIm2col_Arm86);
    }
#endif // MNN_LOW_MEMORY
    FUNC_PTR_ASSIGN(gInstance->MNNCountMaxMinValue, ARM82CountMinMaxValue); // return one min&max
    FUNC_PTR_ASSIGN(gInstance->MNNSumByAxisLForMatmul_A, origin->MNNSumByAxisLForMatmul_A);
    FUNC_PTR_ASSIGN(gInstance->MNNDepthwiseConvFastKernel, MNNDepthwiseConvFastKernelFP16);
#endif // __aarch64__

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    // Attention
    FUNC_PTR_ASSIGN(gInstance->MNNAttenPackAndScaleSingleHead, MNNAttenPackAndScaleSingleHead);
    FUNC_PTR_ASSIGN(gInstance->MNNFlashAttentionUpdateBlockOutput, MNNFlashAttentionUpdateBlockOutput);
    gInstance->MNNQuantAttentionKey = MNNQuantAttentionKeyFP16;
    gInstance->MNNQuantAttentionValue = MNNQuantAttentionValueFP16;
    gInstance->MNNSparseAttnDot = MNNSparseAttnDotFp16;
    gInstance->MNNSparseAttnDot4 = MNNSparseAttnDot4Fp16;
    gInstance->MNNSparseAttnAxpy = MNNSparseAttnAxpyFp16;
    gInstance->MNNSparseAttnAxpy4 = MNNSparseAttnAxpy4Fp16;
    gInstance->MNNQSAIndexerScoreTile = MNNQSAIndexerScoreTileFp16;
#if defined(MNN_SME2) && defined(__aarch64__) && defined(MNN_USE_NEON)
    FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulWithSme2PackedB, MNNPackedMatMulFP16WithSme2PackedB);
    FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulRemainWithSme2PackedB, MNNPackedMatMulRemainFP16WithSme2PackedB);
#ifdef MNN_ARM82_HAS_FP16_FML
    if (origin->supportFp16FML) {
        FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulWithSme2PackedB, MNNPackedMatMulFP16WithSme2PackedB_Fmlal);
        FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulRemainWithSme2PackedB, MNNPackedMatMulRemainFP16WithSme2PackedB_Fmlal);
        FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulRemainWithSme2PackedBWide,
                        MNNPackedMatMulRemainFP16WithSme2PackedB_FmlalWide);
    }
#endif
#endif

    // LinearAttention fp16 kernels
    FUNC_PTR_ASSIGN(gInstance->MNNRankOneUpdate, MNNRankOneUpdateFp16);
    // fp16 decode normalizes q/k on fp32 scratch — reuse the fp32 NEON kernel.
    gInstance->MNNNormalizeQKAndDot = origin->MNNNormalizeQKAndDot;
    // Override the fp16-accumulator asm helpers with fp32-accumulator C++ versions;
    // see the bugfix comment above MNNFusedGatedDeltaFp16.
    FUNC_PTR_ASSIGN(gInstance->MNNDualMatVec, MNNDualMatVecFp16_Fp32Accum);
    FUNC_PTR_ASSIGN(gInstance->MNNDecayRankOneUpdate, MNNDecayRankOneUpdateFp16_Fp32Accum);
#if defined(__aarch64__) && defined(MNN_USE_NEON)
    // Fused kernel uses NEON intrinsics directly (not extern asm), so the
    // assignment must follow the same guard as the function body above.
    FUNC_PTR_ASSIGN(gInstance->MNNFusedGatedDelta, MNNFusedGatedDeltaFp16);
    FUNC_PTR_ASSIGN(gInstance->MNNDecodeConv1DSiluK4Fp16, MNNDecodeConv1DSiluK4Fp16);
#endif
#ifdef __aarch64__
    gInstance->MNNRMSNormWithGamma = MNNRMSNormWithGammaFP16;
#else
    gInstance->MNNRMSNormWithGamma = nullptr;
#endif
#endif // MNN_SUPPORT_TRANSFORMER_FUSE

#if defined(__aarch64__) && defined(MNN_USE_NEON)
    // Packed-layout norm. Cannot inherit the base table's entry: that one assumes pack=4
    // fp32 storage. Guarded like the kernel body; where it stays null CPULayerNorm's C4
    // path reports NOT_SUPPORT rather than reading a stale fp32 entry.
    FUNC_PTR_ASSIGN(gInstance->MNNNormPacked, MNNNormPackedFp16);
#endif
    FUNC_PTR_ASSIGN(gInstance->MNNRoPECompute, MNNRoPEComputeFP16);
    FUNC_PTR_ASSIGN(gInstance->MNNRoPEInterleavedCompute, MNNRoPEInterleavedComputeFP16);

    gInstance->MNNComputeMatMulForH_1 = _MNNComputeMatMulForH_1_FP16;
    gInstance->MNNComputeMatMulForE_1 = _MNNComputeMatMulForE_1_FP16;

    FUNC_PTR_ASSIGN(gInstance->chooseWinoSourceTransformPack, Arm82WinogradFunction::chooseWinoSourceTransformPack);
    FUNC_PTR_ASSIGN(gInstance->chooseWinoSourceUnrollTransform, Arm82WinogradFunction::chooseSourceUnrollTransform);
    FUNC_PTR_ASSIGN(gInstance->chooseWinoDestUnrollTransform, Arm82WinogradFunction::chooseWinoDestUnrollTransform);

    gInstance->MNNDeconvRunForLineDepthwise = (decltype(gInstance->MNNDeconvRunForLineDepthwise))_MNNDeconvRunForLineDepthwise;
    gInstance->MNNDeconvRunForUnitDepthWise = (decltype(gInstance->MNNDeconvRunForUnitDepthWise))_MNNDeconvRunForUnitDepthWise;

    // Binary and Unary
    gInstance->MNNSelectBinaryFunctionForFloat = Arm82BinaryFloat::select;
    gInstance->MNNSelectUnaryFunctionForFloat = Arm82Unary::select;

    // Relu with slope
    gInstance->MNNReluWithSlopeChannel = Arm82Relu::reluWithSlopeChannel;

    gInstance->MNNPoolingMax = (decltype(gInstance->MNNPoolingMax))(poolingMax<float16_t, Vec, 8, -65535>);
    gInstance->MNNPoolingAvg = MNNPoolingAvgFP16;

    {
        gInstance->int8MatmulRelatedFunctions.MNNPackC4Int8ForMatMul_A = gArm82CoreInt8Functions->MNNPackC4Int8ForMatMul_A;
        gInstance->int8MatmulRelatedFunctions.MNNGeneralIm2Col = gInstance->MNNGeneralIm2Col;
    }

#ifdef __aarch64__
#ifdef MNN_SME2
        if (origin->supportSME2) {
            gArm82CoreInt8Functions->MNNPackC4Int8ForMatMul_A = _Arm82MNNPackC4ForMatMul_A<16, 4>;

            FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMul, MNNPackedMatMulFP16_SME2);
            FUNC_PTR_ASSIGN(gInstance->MNNPackedMatMulRemain, MNNPackedMatMulRemainFP16_SME2);
            FUNC_PTR_ASSIGN(gInstance->MNNGetMatMulPackMode, Sme2MNNGetMatMulPackMode);
            FUNC_PTR_ASSIGN(gInstance->MNNPackC4ForMatMul_A, Sme2MNNPackC4ForMatMul_A_FP16);
            FUNC_PTR_ASSIGN(gInstance->MNNPackForMatMul_B, Sme2MNNPackForMatMul_B);

#ifdef MNN_LOW_MEMORY
            FUNC_PTR_ASSIGN(gInstance->MNNGeneralIm2Col, MNNGeneralIm2col_Fp16Sme2);
#endif
        }
#endif // MNN_SME2
#endif // __aarch64__

    // Update the function pointers in the int8MatmulRelatedFunctions struct.
    gInstance->int8MatmulRelatedFunctions.MNNPackC4Int8ForMatMul_A = gArm82CoreInt8Functions->MNNPackC4Int8ForMatMul_A;
    gInstance->int8MatmulRelatedFunctions.MNNGeneralIm2Col = gInstance->MNNGeneralIm2Col;


    return true;
}

CoreFunctions* Arm82Functions::get() {
    return gInstance;
}
CoreInt8Functions* Arm82Functions::getInt8() {
    return gArm82CoreInt8Functions;
}
};
#endif
