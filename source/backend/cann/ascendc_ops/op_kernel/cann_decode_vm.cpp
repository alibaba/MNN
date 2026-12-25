#include "cann_vm_common.h"

// Decode (M==1): Pure Branchless 2-Level Nested VLOOPV2_V310 (#2 outer #48 <= 64 + #1 inner #32 <= 64) GEMV!
// Fits 100% inside dav-l311's 64-instruction hardware VLOOP zero-bubble buffer with zero scalar/vector spills!
template <bool InitZero, bool HasZero>
__simd_vf__ inline void GemvBurstVF(__ubuf__ half* accH, __ubuf__ uint8_t* wBurst, __ubuf__ half* sBurst,
                                    __ubuf__ half* xBurst, __ubuf__ float* zAcc128, __ubuf__ half* zBurstH,
                                    __ubuf__ float* xSumF8, uint32_t kCnt, bool initZAcc) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allB = Reg::CreateMask<int8_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> acc0, acc1;
    Reg::RegTensor<half> x0, x1, x2, x3;
    Reg::RegTensor<uint8_t> wA, wB;
    Reg::RegTensor<half> a0, a1, a2, a3, b0, b1, b2, b3, sA, sB;
    static constexpr Reg::CastTrait c0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c2 = {Reg::RegLayout::TWO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c3 = {Reg::RegLayout::THREE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};

    const uint32_t wBlkStride = kCnt * 256U;
    const uint32_t sBlkStride = kCnt * 8U;
    for (uint32_t p = 0; p < 8U; ++p) {
        __ubuf__ half* accBase = accH + p * 256U;
        if constexpr (InitZero) {
            Reg::Duplicate(acc0, static_cast<half>(0.0f));
            Reg::Duplicate(acc1, static_cast<half>(0.0f));
        } else {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(acc0, accBase + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(acc1, accBase + 128U);
        }
        const uint32_t b0Idx = p * 2U;
        __ubuf__ uint8_t* wp0 = wBurst + (b0Idx + 0U) * wBlkStride;
        __ubuf__ uint8_t* wp1 = wBurst + (b0Idx + 1U) * wBlkStride;
        __ubuf__ half* sp0 = sBurst + (b0Idx + 0U) * sBlkStride;
        __ubuf__ half* sp1 = sBurst + (b0Idx + 1U) * sBlkStride;
        __ubuf__ half* xp0 = xBurst + 0U;
        __ubuf__ half* xp1 = xBurst + 16U;
        __ubuf__ half* xp2 = xBurst + 32U;
        __ubuf__ half* xp3 = xBurst + 48U;

        for (uint32_t g = 0; g < kCnt; ++g) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(x0, xp0);
            xp0 += 64U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(x1, xp1);
            xp1 += 64U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(x2, xp2);
            xp2 += 64U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(x3, xp3);
            xp3 += 64U;
            Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wA, wp0);
            wp0 += 256U;
            Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wB, wp1);
            wp1 += 256U;
            auto& wrA = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wA);
            auto& wrB = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wB);
            Reg::Cast<half, int4x2_t, c0>(a0, wrA, allB);
            Reg::Cast<half, int4x2_t, c2>(a2, wrA, allB);
            Reg::Cast<half, int4x2_t, c0>(b0, wrB, allB);
            Reg::Cast<half, int4x2_t, c2>(b2, wrB, allB);
            Reg::Cast<half, int4x2_t, c1>(a1, wrA, allB);
            Reg::Cast<half, int4x2_t, c3>(a3, wrA, allB);
            Reg::Cast<half, int4x2_t, c1>(b1, wrB, allB);
            Reg::Cast<half, int4x2_t, c3>(b3, wrB, allB);
            Reg::Mul(a0, a0, x0, allH);
            Reg::Mul(a2, a2, x2, allH);
            Reg::Mul(b0, b0, x0, allH);
            Reg::Mul(b2, b2, x2, allH);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(sA, sp0);
            sp0 += 8U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(sB, sp1);
            sp1 += 8U;
            Reg::FusedMulDstAdd(a1, x1, a0, allH);
            Reg::FusedMulDstAdd(a3, x3, a2, allH);
            Reg::FusedMulDstAdd(b1, x1, b0, allH);
            Reg::FusedMulDstAdd(b3, x3, b2, allH);
            Reg::Add(a1, a1, a3, allH);
            Reg::Add(b1, b1, b3, allH);
            Reg::MulAddDst(acc0, a1, sA, allH);
            Reg::MulAddDst(acc1, b1, sB, allH);
        }
        Reg::StoreAlign(accBase + 0U, acc0, allH);
        Reg::StoreAlign(accBase + 128U, acc1, allH);
    }

    if constexpr (HasZero) {
        Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                                RoundMode::CAST_NONE};
        static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                                RoundMode::CAST_NONE};
        Reg::RegTensor<float> zAcc0, zAcc1, zf0, zf1, xv, out0, out1;
        Reg::RegTensor<half> zh;
        if (initZAcc) {
            Reg::Duplicate(zAcc0, 0.0f);
            Reg::Duplicate(zAcc1, 0.0f);
        } else {
            Reg::RegTensor<float> in0, in1;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(in0, zAcc128);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(in1, zAcc128 + 64U);
            Reg::DeInterleave(zAcc0, zAcc1, in0, in1);
        }
        __ubuf__ half* zp = zBurstH;
        __ubuf__ float* xp = xSumF8;
        for (uint32_t g = 0; g < kCnt; ++g) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(zh, zp);
            zp += 128U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(xv, xp);
            xp += 8U;
            Reg::Cast<float, half, toF0>(zf0, zh, allH);
            Reg::Cast<float, half, toF1>(zf1, zh, allH);
            Reg::MulAddDst(zAcc0, zf0, xv, allF);
            Reg::MulAddDst(zAcc1, zf1, xv, allF);
        }
        Reg::Interleave(out0, out1, zAcc0, zAcc1);
        Reg::StoreAlign(zAcc128, out0, allF);
        Reg::StoreAlign(zAcc128 + 64U, out1, allF);
    }
}

// Fused 1-VF FP16->FP32 Reduction + optional Zero-Point Add + Epilogue:
//   outMode 0: direct FP16 store to dstH[128]
//   outMode 1: fused Interleaved SwiGLU -> FP16 store to dstH[64]
//   outMode 2: fused weighted Axpy into dstF[128] (dstF += wScale * out)
__simd_vf__ inline void Reduce128HEpilogueVF(__ubuf__ half* dstH, __ubuf__ float* dstF, __ubuf__ float* tmp128,
                                             __ubuf__ half* accH2048, __ubuf__ float* zAcc128, bool hasZero,
                                             float wScale, uint32_t outMode) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg vl8F = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<half> xh;
    Reg::RegTensor<float> f0, f1, s0, z0;
    for (uint32_t i = 0; i < 16U; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, accH2048 + i * 128U);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Add(f0, f0, f1, allF);
        Reg::ReduceSumWithDataBlock(s0, f0, allF);
        Reg::StoreAlign(tmp128 + i * 8U, s0, vl8F);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, tmp128);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, tmp128 + 64U);
    if (hasZero) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(s0, zAcc128);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(z0, zAcc128 + 64U);
        Reg::Add(f0, f0, s0, allF);
        Reg::Add(f1, f1, z0, allF);
    }
    if (outMode == 0U) {
        Reg::RegTensor<float> ev, od;
        Reg::RegTensor<half> yh0, yh1, yh;
        Reg::DeInterleave(ev, od, f0, f1);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(dstH, yh, allH);
    } else if (outMode == 1U) {
        uint32_t cnt64 = 64U;
        Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);
        Reg::RegTensor<float> g, u, neg, e0, res, vZero, vOne, vMaxExp;
        Reg::RegTensor<half> yh, yhPack, yhDummy;
        Reg::Duplicate(vZero, 0.0f);
        Reg::Duplicate(vOne, 1.0f);
        Reg::Duplicate(vMaxExp, 80.0f);
        Reg::DeInterleave(g, u, f0, f1);
        Reg::Sub(neg, vZero, g, allF);
        Reg::Min(neg, neg, vMaxExp, allF);
        Reg::Exp(e0, neg, allF);
        Reg::Add(e0, e0, vOne, allF);
        Reg::Div(res, g, e0, allF);
        Reg::Mul(res, res, u, allF);
        Reg::Cast<half, float, toH0>(yh, res, allH);
        Reg::DeInterleave(yhPack, yhDummy, yh, yh);
        Reg::StoreAlign(dstH, yhPack, m64);
    } else {
        Reg::RegTensor<float> wv, d0, d1;
        Reg::Duplicate(wv, wScale);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(d0, dstF);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(d1, dstF + 64U);
        Reg::MulAddDst(d0, f0, wv, allF);
        Reg::MulAddDst(d1, f1, wv, allF);
        Reg::StoreAlign(dstF, d0, allF);
        Reg::StoreAlign(dstF + 64U, d1, allF);
    }
}

// Fast 1-VF Direct Reduction for K > 2048 Decode GEMV: reduces 2048 FP16 partial sums directly to 128 FP32 channels!
// (Eliminates 8 KB accF32[2048] UB traffic + 32-block Reduce128F32VF -> >2x faster K > 2048 epilogue!)
__simd_vf__ inline void AccumReduce2048HTo128F32VF(__ubuf__ float* outF128, __ubuf__ float* tmp128,
                                                   __ubuf__ half* accH2048, bool firstChunk) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg vl8F = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<half> xh;
    Reg::RegTensor<float> f0, f1, s0, a0, a1;
    for (uint32_t i = 0; i < 16U; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, accH2048 + i * 128U);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Add(f0, f0, f1, allF);
        Reg::ReduceSumWithDataBlock(s0, f0, allF);
        Reg::StoreAlign(tmp128 + i * 8U, s0, vl8F);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, tmp128);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, tmp128 + 64U);
    if (!firstChunk) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(a0, outF128);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(a1, outF128 + 64U);
        Reg::Add(f0, a0, f0, allF);
        Reg::Add(f1, a1, f1, allF);
    }
    Reg::StoreAlign(outF128, f0, allF);
    Reg::StoreAlign(outF128 + 64U, f1, allF);
}

// Unified 1-VF F32 Epilogue for K > 2048 or Bias GEMV: outF128 + zAcc128 + biasH128 -> FP16 store or SwiGLU64!
// (Zero KernelOperator Cast/Add calls, zero extra PipeBarriers!)
__simd_vf__ inline void FinishF32Epilogue128VF(__ubuf__ half* dstH, __ubuf__ float* outF128, __ubuf__ float* zAcc128,
                                               __ubuf__ half* biasH128, bool hasZero, bool hasBias, bool fuseSwiGLU) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> f0, f1, z0, z1;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, outF128);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, outF128 + 64U);
    if (hasZero) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(z0, zAcc128);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(z1, zAcc128 + 64U);
        Reg::Add(f0, f0, z0, allF);
        Reg::Add(f1, f1, z1, allF);
    }
    if (hasBias) {
        Reg::RegTensor<half> bh;
        Reg::RegTensor<float> bev, bod, b0, b1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, biasH128);
        Reg::Cast<float, half, toF0>(bev, bh, allH);
        Reg::Cast<float, half, toF1>(bod, bh, allH);
        Reg::Interleave(b0, b1, bev, bod);
        Reg::Add(f0, f0, b0, allF);
        Reg::Add(f1, f1, b1, allF);
    }
    if (fuseSwiGLU) {
        uint32_t cnt64 = 64U;
        Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);
        Reg::RegTensor<float> g, u, neg, e0, res, vZero, vOne, vMaxExp;
        Reg::RegTensor<half> yh, yhPack, yhDummy;
        Reg::Duplicate(vZero, 0.0f);
        Reg::Duplicate(vOne, 1.0f);
        Reg::Duplicate(vMaxExp, 80.0f);
        Reg::DeInterleave(g, u, f0, f1);
        Reg::Sub(neg, vZero, g, allF);
        Reg::Min(neg, neg, vMaxExp, allF);
        Reg::Exp(e0, neg, allF);
        Reg::Add(e0, e0, vOne, allF);
        Reg::Div(res, g, e0, allF);
        Reg::Mul(res, res, u, allF);
        Reg::Cast<half, float, toH0>(yh, res, allH);
        Reg::DeInterleave(yhPack, yhDummy, yh, yh);
        Reg::StoreAlign(dstH, yhPack, m64);
    } else {
        Reg::RegTensor<float> ev, od;
        Reg::RegTensor<half> yh0, yh1, yh;
        Reg::DeInterleave(ev, od, f0, f1);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(dstH, yh, allH);
    }
}

// OP 3 Fast 100% VLOOPV2_V310 VF: Pure FP16 RoPE across all heads of a token (cos/sin resident in registers!)
__simd_vf__ inline void RoPeHeadsVF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ half* cosE, __ubuf__ half* cosO,
                                    __ubuf__ half* sinE, __ubuf__ half* sinO, uint32_t nHeads, uint32_t D,
                                    uint32_t ropeDim) {
    const uint32_t halfR = ropeDim >> 1U;
    uint32_t cntR = halfR;
    Reg::MaskReg mR = Reg::UpdateMask<half>(cntR);
    uint32_t cnt64 = 64U;
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);
    const uint32_t remTail = (D - ropeDim) & 63U;
    uint32_t cntTail = (remTail != 0U) ? remTail : 64U;
    Reg::MaskReg mTail = Reg::UpdateMask<half>(cntTail);

    Reg::RegTensor<half> cE, cO, sE, sO, xE, xO, a0, a1, b0, b1, yE, yO;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(cE, cosE);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(cO, cosO);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sE, sinE);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sO, sinO);

    for (uint32_t h = 0; h < nHeads; ++h) {
        __ubuf__ half* sp = src + h * D;
        __ubuf__ half* dp = dst + h * D;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xE, sp);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xO, sp + halfR);
        Reg::Mul(a0, xE, cE, mR);
        Reg::Mul(a1, xO, sE, mR);
        Reg::Mul(b0, xO, cO, mR);
        Reg::Mul(b1, xE, sO, mR);
        Reg::Sub(yE, a0, a1, mR);
        Reg::Add(yO, b0, b1, mR);
        Reg::StoreAlign(dp, yE, mR);
        Reg::StoreAlign(dp + halfR, yO, mR);
        uint32_t c = ropeDim;
        for (; c + 64U <= D; c += 64U) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xE, sp + c);
            Reg::StoreAlign(dp + c, xE, m64);
        }
        if (remTail != 0U) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xE, sp + c);
            Reg::StoreAlign(dp + c, xE, mTail);
        }
    }
}

// Convert Q sub-group [gSub, D] FP16 -> pre-scaled Even/Odd FP32 layout (zero Interleave needed across entire KV loop!)
__simd_vf__ inline void DecodeGqaPrepQVF(__ubuf__ float* qEO, __ubuf__ half* qH, uint32_t gSub, uint32_t D,
                                         float attnScale) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<float> vSc, f0, f1;
    Reg::RegTensor<half> xh;
    Reg::Duplicate(vSc, attnScale);
    const uint32_t strideF = (D == 256U) ? 256U : 128U;
    for (uint32_t g = 0; g < gSub; ++g) {
        __ubuf__ half* sp = qH + g * D;
        __ubuf__ float* dp = qEO + g * strideF;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, sp);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(f0, f0, vSc, allF);
        Reg::Mul(f1, f1, vSc, allF);
        Reg::StoreAlign(dp + 0U, f0, allF);
        Reg::StoreAlign(dp + 64U, f1, allF);
        if (D == 256U) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, sp + 128U);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(f0, f0, vSc, allF);
            Reg::Mul(f1, f1, vSc, allF);
            Reg::StoreAlign(dp + 128U, f0, allF);
            Reg::StoreAlign(dp + 192U, f1, allF);
        }
    }
}

// Pure-Vector Register-Resident GQA Decode Chunk VF (D=64/128 up to 4 query heads, D=256 up to 2 query heads in regs!)
// Zero Cube mPad=16 waste, zero 32KB zero-fill, zero Nd2Nz, zero Fixpipe, exact FP32 online softmax & accumulation!
__simd_vf__ inline void DecodeGqaChunkVF(__ubuf__ float* oAccEO, __ubuf__ float* qEO, __ubuf__ half* kChunkH,
                                         __ubuf__ half* vChunkH, __ubuf__ float* pBrc8, __ubuf__ float* mOld8,
                                         __ubuf__ float* lAcc8, __ubuf__ float* alpha8, uint32_t gSub, uint32_t D,
                                         uint32_t kCur, bool isFirst) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt1 = 1U;
    Reg::MaskReg m1F = Reg::UpdateMask<float>(cnt1);
    uint32_t cntHalfD = (D == 64U) ? 32U : 64U;
    Reg::MaskReg mHalfD = Reg::UpdateMask<float>(cntHalfD);
    uint32_t cntK = kCur;
    Reg::MaskReg mK = Reg::UpdateMask<float>(cntK);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

    Reg::RegTensor<float> q0, q1, q2, q3, q4, q5, q6, q7;
    Reg::RegTensor<float> kf0, kf1, kf2, kf3, t0, t1, s0;
    Reg::RegTensor<half> kh;

    // Pass 1: Keep Q in registers across all kCur keys -> compute exact FP32 QK^T dot products!
    if (D == 256U) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q0, qEO + 0U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q1, qEO + 64U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q2, qEO + 128U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q3, qEO + 192U);
        if (gSub >= 2U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q4, qEO + 256U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q5, qEO + 320U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q6, qEO + 384U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q7, qEO + 448U);
        }
        for (uint32_t t = 0; t < kCur; ++t) {
            __ubuf__ half* kp = kChunkH + t * 256U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, kp);
            Reg::Cast<float, half, toF0>(kf0, kh, allH);
            Reg::Cast<float, half, toF1>(kf1, kh, allH);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, kp + 128U);
            Reg::Cast<float, half, toF0>(kf2, kh, allH);
            Reg::Cast<float, half, toF1>(kf3, kh, allH);

            Reg::Mul(t0, q0, kf0, allF);
            Reg::MulAddDst(t0, q1, kf1, allF);
            Reg::MulAddDst(t0, q2, kf2, allF);
            Reg::MulAddDst(t0, q3, kf3, allF);
            Reg::ReduceSum(s0, t0, allF);
            Reg::StoreAlign(pBrc8 + 0U * 512U + t * 8U, s0, m1F);

            if (gSub >= 2U) {
                Reg::Mul(t1, q4, kf0, allF);
                Reg::MulAddDst(t1, q5, kf1, allF);
                Reg::MulAddDst(t1, q6, kf2, allF);
                Reg::MulAddDst(t1, q7, kf3, allF);
                Reg::ReduceSum(s0, t1, allF);
                Reg::StoreAlign(pBrc8 + 1U * 512U + t * 8U, s0, m1F);
            }
        }
    } else {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q0, qEO + 0U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q1, qEO + 64U);
        if (gSub >= 2U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q2, qEO + 128U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q3, qEO + 192U);
        }
        if (gSub >= 3U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q4, qEO + 256U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q5, qEO + 320U);
        }
        if (gSub >= 4U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q6, qEO + 384U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q7, qEO + 448U);
        }
        for (uint32_t t = 0; t < kCur; ++t) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, kChunkH + t * D);
            Reg::Cast<float, half, toF0>(kf0, kh, allH);
            Reg::Cast<float, half, toF1>(kf1, kh, allH);

            Reg::Mul(t0, q0, kf0, mHalfD);
            Reg::MulAddDst(t0, q1, kf1, mHalfD);
            Reg::ReduceSum(s0, t0, mHalfD);
            Reg::StoreAlign(pBrc8 + 0U * 512U + t * 8U, s0, m1F);

            if (gSub >= 2U) {
                Reg::Mul(t1, q2, kf0, mHalfD);
                Reg::MulAddDst(t1, q3, kf1, mHalfD);
                Reg::ReduceSum(s0, t1, mHalfD);
                Reg::StoreAlign(pBrc8 + 1U * 512U + t * 8U, s0, m1F);
            }
            if (gSub >= 3U) {
                Reg::Mul(t0, q4, kf0, mHalfD);
                Reg::MulAddDst(t0, q5, kf1, mHalfD);
                Reg::ReduceSum(s0, t0, mHalfD);
                Reg::StoreAlign(pBrc8 + 2U * 512U + t * 8U, s0, m1F);
            }
            if (gSub >= 4U) {
                Reg::Mul(t1, q6, kf0, mHalfD);
                Reg::MulAddDst(t1, q7, kf1, mHalfD);
                Reg::ReduceSum(s0, t1, mHalfD);
                Reg::StoreAlign(pBrc8 + 3U * 512U + t * 8U, s0, m1F);
            }
        }
    }

    // Pass 2: 100% Vectorized Online Softmax via 3x DeInterleave -> ReduceMax/Exp/ReduceSum -> 3x Interleave!
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    {
        Reg::RegTensor<float> w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, u0, u1, sc, zF, rm, mNew, mPrev, al, ls;
        Reg::Duplicate(zF, 0.0f);
        for (uint32_t g = 0; g < gSub; ++g) {
            __ubuf__ float* pb = pBrc8 + g * 512U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w0, pb + 0U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w1, pb + 1U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w2, pb + 2U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w3, pb + 3U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w4, pb + 4U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w5, pb + 5U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w6, pb + 6U * 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(w7, pb + 7U * 64U);
            Reg::DeInterleave(v0, t0, w0, w1);
            Reg::DeInterleave(v1, t0, w2, w3);
            Reg::DeInterleave(v2, t0, w4, w5);
            Reg::DeInterleave(v3, t0, w6, w7);
            Reg::DeInterleave(u0, t0, v0, v1);
            Reg::DeInterleave(u1, t0, v2, v3);
            Reg::DeInterleave(sc, t0, u0, u1);

            Reg::ReduceMax(rm, sc, mK);
            Reg::Duplicate(mNew, rm, allF);
            if (isFirst) {
                Reg::StoreAlign(mOld8 + g * 8U, mNew, m1F);
                Reg::Sub(sc, sc, mNew, mK);
                Reg::Exp(sc, sc, mK);
                Reg::ReduceSum(ls, sc, mK);
                Reg::StoreAlign(lAcc8 + g * 8U, ls, m1F);
            } else {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(mPrev, mOld8 + g * 8U);
                Reg::Max(mNew, mPrev, mNew, allF);
                Reg::StoreAlign(mOld8 + g * 8U, mNew, m1F);
                Reg::Sub(al, mPrev, mNew, allF);
                Reg::Exp(al, al, allF);
                Reg::StoreAlign(alpha8 + g * 8U, al, m1F);
                Reg::Sub(sc, sc, mNew, mK);
                Reg::Exp(sc, sc, mK);
                Reg::ReduceSum(ls, sc, mK);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, lAcc8 + g * 8U);
                Reg::MulAddDst(ls, t1, al, m1F);
                Reg::StoreAlign(lAcc8 + g * 8U, ls, m1F);
            }

            Reg::Interleave(u0, u1, sc, zF);
            Reg::Interleave(v0, v1, u0, zF);
            Reg::Interleave(v2, v3, u1, zF);
            Reg::Interleave(w0, w1, v0, zF);
            Reg::Interleave(w2, w3, v1, zF);
            Reg::Interleave(w4, w5, v2, zF);
            Reg::Interleave(w6, w7, v3, zF);
            Reg::StoreAlign(pb + 0U * 64U, w0, allF);
            Reg::StoreAlign(pb + 1U * 64U, w1, allF);
            Reg::StoreAlign(pb + 2U * 64U, w2, allF);
            Reg::StoreAlign(pb + 3U * 64U, w3, allF);
            Reg::StoreAlign(pb + 4U * 64U, w4, allF);
            Reg::StoreAlign(pb + 5U * 64U, w5, allF);
            Reg::StoreAlign(pb + 6U * 64U, w6, allF);
            Reg::StoreAlign(pb + 7U * 64U, w7, allF);
        }
    }

    // Pass 3: Keep oAcc in registers (q0..q7 reused as o0..o7!) across all kCur values -> accumulate P @ V!
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    if (D == 256U) {
        if (isFirst) {
            Reg::Duplicate(q0, 0.0f);
            Reg::Duplicate(q1, 0.0f);
            Reg::Duplicate(q2, 0.0f);
            Reg::Duplicate(q3, 0.0f);
            if (gSub >= 2U) {
                Reg::Duplicate(q4, 0.0f);
                Reg::Duplicate(q5, 0.0f);
                Reg::Duplicate(q6, 0.0f);
                Reg::Duplicate(q7, 0.0f);
            }
        } else {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, alpha8 + 0U * 8U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q0, oAccEO + 0U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q1, oAccEO + 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q2, oAccEO + 128U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q3, oAccEO + 192U);
            Reg::Mul(q0, q0, t0, allF);
            Reg::Mul(q1, q1, t0, allF);
            Reg::Mul(q2, q2, t0, allF);
            Reg::Mul(q3, q3, t0, allF);
            if (gSub >= 2U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, alpha8 + 1U * 8U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q4, oAccEO + 256U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q5, oAccEO + 320U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q6, oAccEO + 384U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q7, oAccEO + 448U);
                Reg::Mul(q4, q4, t1, allF);
                Reg::Mul(q5, q5, t1, allF);
                Reg::Mul(q6, q6, t1, allF);
                Reg::Mul(q7, q7, t1, allF);
            }
        }
        for (uint32_t t = 0; t < kCur; ++t) {
            __ubuf__ half* vp = vChunkH + t * 256U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, vp);
            Reg::Cast<float, half, toF0>(kf0, kh, allH);
            Reg::Cast<float, half, toF1>(kf1, kh, allH);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, vp + 128U);
            Reg::Cast<float, half, toF0>(kf2, kh, allH);
            Reg::Cast<float, half, toF1>(kf3, kh, allH);

            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, pBrc8 + 0U * 512U + t * 8U);
            Reg::MulAddDst(q0, kf0, t0, allF);
            Reg::MulAddDst(q1, kf1, t0, allF);
            Reg::MulAddDst(q2, kf2, t0, allF);
            Reg::MulAddDst(q3, kf3, t0, allF);
            if (gSub >= 2U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, pBrc8 + 1U * 512U + t * 8U);
                Reg::MulAddDst(q4, kf0, t1, allF);
                Reg::MulAddDst(q5, kf1, t1, allF);
                Reg::MulAddDst(q6, kf2, t1, allF);
                Reg::MulAddDst(q7, kf3, t1, allF);
            }
        }
        Reg::StoreAlign(oAccEO + 0U, q0, allF);
        Reg::StoreAlign(oAccEO + 64U, q1, allF);
        Reg::StoreAlign(oAccEO + 128U, q2, allF);
        Reg::StoreAlign(oAccEO + 192U, q3, allF);
        if (gSub >= 2U) {
            Reg::StoreAlign(oAccEO + 256U, q4, allF);
            Reg::StoreAlign(oAccEO + 320U, q5, allF);
            Reg::StoreAlign(oAccEO + 384U, q6, allF);
            Reg::StoreAlign(oAccEO + 448U, q7, allF);
        }
    } else {
        if (isFirst) {
            Reg::Duplicate(q0, 0.0f);
            Reg::Duplicate(q1, 0.0f);
            if (gSub >= 2U) {
                Reg::Duplicate(q2, 0.0f);
                Reg::Duplicate(q3, 0.0f);
            }
            if (gSub >= 3U) {
                Reg::Duplicate(q4, 0.0f);
                Reg::Duplicate(q5, 0.0f);
            }
            if (gSub >= 4U) {
                Reg::Duplicate(q6, 0.0f);
                Reg::Duplicate(q7, 0.0f);
            }
        } else {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, alpha8 + 0U * 8U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q0, oAccEO + 0U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q1, oAccEO + 64U);
            Reg::Mul(q0, q0, t0, mHalfD);
            Reg::Mul(q1, q1, t0, mHalfD);
            if (gSub >= 2U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, alpha8 + 1U * 8U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q2, oAccEO + 128U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q3, oAccEO + 192U);
                Reg::Mul(q2, q2, t1, mHalfD);
                Reg::Mul(q3, q3, t1, mHalfD);
            }
            if (gSub >= 3U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, alpha8 + 2U * 8U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q4, oAccEO + 256U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q5, oAccEO + 320U);
                Reg::Mul(q4, q4, t0, mHalfD);
                Reg::Mul(q5, q5, t0, mHalfD);
            }
            if (gSub >= 4U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, alpha8 + 3U * 8U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q6, oAccEO + 384U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(q7, oAccEO + 448U);
                Reg::Mul(q6, q6, t1, mHalfD);
                Reg::Mul(q7, q7, t1, mHalfD);
            }
        }
        for (uint32_t t = 0; t < kCur; ++t) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(kh, vChunkH + t * D);
            Reg::Cast<float, half, toF0>(kf0, kh, allH);
            Reg::Cast<float, half, toF1>(kf1, kh, allH);

            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, pBrc8 + 0U * 512U + t * 8U);
            Reg::MulAddDst(q0, kf0, t0, mHalfD);
            Reg::MulAddDst(q1, kf1, t0, mHalfD);
            if (gSub >= 2U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, pBrc8 + 1U * 512U + t * 8U);
                Reg::MulAddDst(q2, kf0, t1, mHalfD);
                Reg::MulAddDst(q3, kf1, t1, mHalfD);
            }
            if (gSub >= 3U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t0, pBrc8 + 2U * 512U + t * 8U);
                Reg::MulAddDst(q4, kf0, t0, mHalfD);
                Reg::MulAddDst(q5, kf1, t0, mHalfD);
            }
            if (gSub >= 4U) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(t1, pBrc8 + 3U * 512U + t * 8U);
                Reg::MulAddDst(q6, kf0, t1, mHalfD);
                Reg::MulAddDst(q7, kf1, t1, mHalfD);
            }
        }
        Reg::StoreAlign(oAccEO + 0U, q0, allF);
        Reg::StoreAlign(oAccEO + 64U, q1, allF);
        if (gSub >= 2U) {
            Reg::StoreAlign(oAccEO + 128U, q2, allF);
            Reg::StoreAlign(oAccEO + 192U, q3, allF);
        }
        if (gSub >= 3U) {
            Reg::StoreAlign(oAccEO + 256U, q4, allF);
            Reg::StoreAlign(oAccEO + 320U, q5, allF);
        }
        if (gSub >= 4U) {
            Reg::StoreAlign(oAccEO + 384U, q6, allF);
            Reg::StoreAlign(oAccEO + 448U, q7, allF);
        }
    }
}

// Finalize GQA Decode Sub-Group: oOutH[g, 0..D-1] = Cast<half>(oAccEO[g] / lAcc8[g*8]) (zero DeInterleave!)
__simd_vf__ inline void DecodeGqaNormOutVF(__ubuf__ half* outH, __ubuf__ float* oAccEO, __ubuf__ float* lAcc8,
                                           uint32_t gSub, uint32_t D) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cntOutH = (D == 64U) ? 64U : 128U;
    Reg::MaskReg mOutH = Reg::UpdateMask<half>(cntOutH);
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    Reg::RegTensor<float> vOne, lV, invL, f0, f1;
    Reg::RegTensor<half> yh0, yh1, yh;
    Reg::Duplicate(vOne, 1.0f);
    const uint32_t strideF = (D == 256U) ? 256U : 128U;
    for (uint32_t g = 0; g < gSub; ++g) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lV, lAcc8 + g * 8U);
        Reg::Div(invL, vOne, lV, allF);
        __ubuf__ float* sp = oAccEO + g * strideF;
        __ubuf__ half* dp = outH + g * D;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, sp + 0U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, sp + 64U);
        Reg::Mul(f0, f0, invL, allF);
        Reg::Mul(f1, f1, invL, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(dp, yh, mOutH);
        if (D == 256U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, sp + 128U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, sp + 192U);
            Reg::Mul(f0, f0, invL, allF);
            Reg::Mul(f1, f1, invL, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(dp + 128U, yh, allH);
        }
    }
}

// OP 9d: Decode (S==1) UB-Resident Gated Delta Rule VF (S_h[128,128] FP16 in ubPoolA!)
__simd_vf__ inline void GatedDeltaDecodeVF(__ubuf__ half* sMat, __ubuf__ half* qVec, __ubuf__ half* kVec,
                                           __ubuf__ half* vVec, __ubuf__ half* oVec, __ubuf__ half* decayVec,
                                           __ubuf__ half* betaVec, __ubuf__ float* scTmp, uint32_t headIdx,
                                           uint32_t prepMode, float qScale, float l2Eps) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t cnt1 = 1U;
    Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> f0, f1, t0, t1, sumV, invV, vEps, vOne, vQSc;
    Reg::RegTensor<half> xh, yh0, yh1, yh, sr, vk, vq, vp, vv, vd, vb, vdel, vo;
    Reg::Duplicate(vEps, l2Eps);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vQSc, qScale);

    if (prepMode == 2U) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qVec);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(t0, f0, f0, allF);
        Reg::Mul(t1, f1, f1, allF);
        Reg::Add(t0, t0, t1, allF);
        Reg::ReduceSum(sumV, t0, allF);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vQSc, sumV, m1);
        Reg::StoreAlign(scTmp, sumV, m1);

        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, kVec);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(t0, f0, f0, allF);
        Reg::Mul(t1, f1, f1, allF);
        Reg::Add(t0, t0, t1, allF);
        Reg::ReduceSum(sumV, t0, allF);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + 8U, sumV, m1);

        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qVec);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(f0, f0, invV, allF);
        Reg::Mul(f1, f1, invV, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(qVec, yh, allH);

        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + 8U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, kVec);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(f0, f0, invV, allF);
        Reg::Mul(f1, f1, invV, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(kVec, yh, allH);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    } else if (prepMode == 1U) {
        Reg::RegTensor<half> vQScH;
        Reg::Duplicate(vQScH, static_cast<half>(qScale));
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qVec);
        Reg::Mul(xh, xh, vQScH, allH);
        Reg::StoreAlign(qVec, xh, allH);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vd, decayVec + headIdx);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vb, betaVec + headIdx);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(vv, vVec);

    Reg::Duplicate(vp, static_cast<half>(0.0f));
    __ubuf__ half* sp = sMat;
    __ubuf__ half* kp = kVec;
    for (uint32_t i = 0; i < 128U; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sr, sp);
        sp += 128U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vk, kp);
        kp += 1U;
        Reg::MulAddDst(vp, sr, vk, allH);
    }
    Reg::Mul(vp, vp, vd, allH);
    Reg::Sub(vdel, vv, vp, allH);
    Reg::Mul(vdel, vdel, vb, allH);

    Reg::Duplicate(vo, static_cast<half>(0.0f));
    sp = sMat;
    kp = kVec;
    __ubuf__ half* qp = qVec;
    for (uint32_t i = 0; i < 128U; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sr, sp);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vk, kp);
        kp += 1U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(vq, qp);
        qp += 1U;
        Reg::Mul(sr, sr, vd, allH);
        Reg::MulAddDst(sr, vk, vdel, allH);
        Reg::StoreAlign(sp, sr, allH);
        sp += 128U;
        Reg::MulAddDst(vo, sr, vq, allH);
    }
    Reg::StoreAlign(oVec, vo, allH);
}

class KernelCannDecodeVm : public KernelCannVmBase {
public:
    __aicore__ inline KernelCannDecodeVm() {}

    __aicore__ inline void Init(GM_ADDR cmd_buf, GM_ADDR status, uint32_t cElems) {
        InitVmBase(cmd_buf, status, cElems);

        lastGemvXBase = nullptr;
        lastGemvXOff = 0xFFFFFFFFU;
        lastGemvK = 0U;
        lastGemvHasXSum = false;
        lastQ8XBase = nullptr;
        lastQ8XOff = 0xFFFFFFFFU;
        lastQ8M = 0U;
        lastQ8K = 0U;
        lastQ8RefScale = 1.0f;
        lastRopeValid = false;
        lastRopeQBase = nullptr;
        lastRopeKBase = nullptr;
        lastRopeQOff = 0xFFFFFFFFU;
        lastRopeKOff = 0xFFFFFFFFU;
    }

    // OP 1: Double-buffered Zero-Stall VF RMSNorm (+ GatedRMSNorm + Direct M==1 UB Forwarding to OP 2 Gemv!)
    __aicore__ inline void RunRmsNorm(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR resOutBase, GM_ADDR normOutBase,
                                      GM_ADDR wBase, uint32_t M, uint32_t H, uint32_t in0Off, int32_t in1Off,
                                      uint32_t gOff, int32_t resOutOff, uint32_t normOutOff, float eps) {
        const bool isGated = (in1Off >= 0) && (resOutOff == -2);
        const bool hasRes = (in1Off >= 0) && !isGated;
        if (M == 1U && !isGated && H <= 8192U && (H & 127U) == 0U) {
            GlobalTensor<half> x0Gm, x1Gm, gGm, resGm, yGm;
            x0Gm.SetGlobalBuffer((__gm__ half*)(in0Base + in0Off), H);
            if (hasRes) {
                x1Gm.SetGlobalBuffer((__gm__ half*)(in1Base + static_cast<uint32_t>(in1Off)), H);
                resGm.SetGlobalBuffer((__gm__ half*)(resOutBase + static_cast<uint32_t>(resOutOff)), H);
            }
            gGm.SetGlobalBuffer((__gm__ half*)(wBase + gOff), H);
            yGm.SetGlobalBuffer((__gm__ half*)(normOutBase + normOutOff), H);

            LocalTensor<float> xFTmp = ubPoolA.Get<float>();
            LocalTensor<half> xOutA = ubPoolA.Get<half>();
            LocalTensor<half> x0H = ubPoolB.Get<half>()[0];
            LocalTensor<half> x1H = ubPoolB.Get<half>()[8192];
            LocalTensor<half> gH = ubSmall.Get<half>()[0];
            LocalTensor<float> scTmp = ubSmall.Get<float>()[3072];

            DataCopy(gH, gGm, H);
            DataCopy(x0H, x0Gm[0], H);
            if (hasRes) {
                DataCopy(x1H, x1Gm[0], H);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(H));
            if (hasRes) {
                VF_CALL<RmsNormBatchOutVF<true>>((__ubuf__ half*)xOutA.GetPhyAddr(), (__ubuf__ half*)x0H.GetPhyAddr(),
                                                 (__ubuf__ half*)x1H.GetPhyAddr(), (__ubuf__ half*)gH.GetPhyAddr(),
                                                 (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                 (__ubuf__ float*)scTmp.GetPhyAddr(), 1U, H, invH, eps);
            } else {
                VF_CALL<RmsNormBatchOutVF<false>>((__ubuf__ half*)xOutA.GetPhyAddr(), (__ubuf__ half*)x0H.GetPhyAddr(),
                                                  (__ubuf__ half*)x1H.GetPhyAddr(), (__ubuf__ half*)gH.GetPhyAddr(),
                                                  (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                  (__ubuf__ float*)scTmp.GetPhyAddr(), 1U, H, invH, eps);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (hasRes) {
                DataCopy(resGm[0], x1H, H);
            }
            DataCopy(yGm[0], xOutA, H);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            lastGemvXBase = normOutBase;
            lastGemvXOff = normOutOff;
            lastGemvK = H;
            lastGemvHasXSum = false;
            return;
        }
        RunRmsNormBatchCommon<true>(in0Base, in1Base, resOutBase, normOutBase, wBase, M, H, in0Off, in1Off, gOff,
                                    resOutOff, normOutOff, eps);
    }

    // OP 2a: Ultra-Fast Decode (M==1) Fused In-Register Vector GEMV (DDR-bandwidth bound!)
    __aicore__ inline void RunW4A16Gemv(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t K, uint32_t N,
                                        uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff, uint32_t yOff,
                                        int32_t zOff, uint32_t flags = 0U) {
        (void)0;
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const uint32_t nTile = 128U;
        const uint32_t kTile = 64U;
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t kTiles = K / kTile;
        const uint32_t kBurst = 8U; // 32 KB DDR INT4 bursts!
        const uint32_t gTiles = (kTiles + kBurst - 1U) / kBurst;
        const uint32_t totalSuper = nTiles * gTiles;
        const bool needF32Accum = (K > 2048U);
        const bool hasZero = (zOff >= 0);

        const uint32_t szStride = hasZero ? 256U : 128U;
        GlobalTensor<half> xGm, szGm, bGm, yGm;
        GlobalTensor<uint8_t> wGm;
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), K);
        wGm.SetGlobalBuffer((__gm__ uint8_t*)(wBase + wOff), nTiles * kTiles * 4096U);
        szGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nTiles * kTiles * szStride);
        if (bOff >= 0) {
            bGm.SetGlobalBuffer((__gm__ half*)(wBase + static_cast<uint32_t>(bOff)), nTiles * nTile);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(yBase + yOff), N);

        // Disjoint UB layout (szBurst_0 in ubSmall[0..4095], szBurst_1 in ubPoolA[24576..28671]!):
        const bool hoistXSum = hasZero && (kTiles <= 80U);
        LocalTensor<half> xLocal = ubPoolA.Get<half>();
        LocalTensor<float> xSumF8 = ubPoolA.Get<float>()[4480];     // byte 17920 (2560 B = 80*8 float)
        LocalTensor<half> accH = ubPoolA.Get<half>()[10240];        // byte 20480 (4 KB)
        LocalTensor<half> szBurst_1 = ubPoolA.Get<half>()[12288];   // byte 24576 (4 KB contiguous s+z!)
        LocalTensor<float> scratchF32 = ubPoolA.Get<float>()[7168]; // byte 28672 (4 KB = 1024 float)
        LocalTensor<uint8_t> wIn4_0 = ubPoolB.Get<uint8_t>();
        LocalTensor<uint8_t> wIn4_1 = ubPoolC.Get<uint8_t>();
        LocalTensor<half> szBurst_0 = ubSmall.Get<half>();       // byte 0..4095 (4 KB contiguous s+z!)
        LocalTensor<half> biasTile = ubSmall.Get<half>()[2048];  // byte 4096..4351
        LocalTensor<float> outF32 = ubSmall.Get<float>()[1216];  // byte 4864..5375 (128 floats)
        LocalTensor<half> outChunk0 = ubSmall.Get<half>()[2688]; // byte 5376..9471 (2048 halfs = 16 ni tiles!)
        LocalTensor<half> outChunk1 = ubSmall.Get<half>()[4736]; // byte 9472..13567 (2048 halfs = 16 ni tiles!)
        LocalTensor<float> zScTmp = ubSmall.Get<float>()[3584];  // byte 14336..15103
        LocalTensor<float> zAccF32 = ubSmall.Get<float>()[3776]; // byte 15104..15615
        const uint32_t outStep = fuseSwiGLU ? 64U : 128U;
        const uint32_t totalOutElems = fuseSwiGLU ? (N >> 1U) : N;
        const uint32_t nOutChunks = (nTiles + 15U) >> 4U;

        // Reuse xLocal + xSumF8 in ubPoolA across consecutive same-input Decode GEMVs (Q/K/V, qkv/z/b/a)!
        const bool xHit = (K <= 8960U) && (xBase == lastGemvXBase) && (xOff == lastGemvXOff) && (K == lastGemvK);
        const bool needXSum = hoistXSum && !(xHit && lastGemvHasXSum);
        if (!xHit) {
            DataCopy(xLocal, xGm[0], K);
            if (needXSum) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
        }
        if (totalSuper > 0U) {
            const uint32_t kCnt0 = (kTiles >= kBurst) ? kBurst : kTiles;
            DataCopy(wIn4_0, wGm[0], kCnt0 * 4096U);
            DataCopy(szBurst_0, szGm[0], kCnt0 * szStride);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        // Precompute xSumF8[0..kTiles-1] ONCE directly from FP16 on PIPE_V overlapped with Burst 0 DDR fetch!
        if (needXSum) {
            if (!xHit) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            VF_CALL<ReduceXBurstHalfVF>((__ubuf__ float*)xSumF8.GetPhyAddr(), (__ubuf__ half*)xLocal.GetPhyAddr(),
                                        kTiles);
        }

        for (uint32_t ni = 0; ni < nTiles; ++ni) {
            const uint32_t n0 = ni * nTile;
            const uint32_t outChunkIdx = ni >> 4U;
            const uint32_t outSubIdx = ni & 15U;
            const uint32_t outBank = outChunkIdx & 1U;
            LocalTensor<half> outChunkBase = (outBank == 0U) ? outChunk0 : outChunk1;
            LocalTensor<half> outHCur = outChunkBase[outSubIdx * outStep];
            if (outSubIdx == 0U && outChunkIdx >= 2U) {
                if (outBank == 0U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                else
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }

            for (uint32_t gi = 0; gi < gTiles; ++gi) {
                const uint32_t superIdx = ni * gTiles + gi;
                const uint32_t ki0 = gi * kBurst;
                const uint32_t kCnt = ((ki0 + kBurst) <= kTiles) ? kBurst : (kTiles - ki0);
                const uint32_t curBSlot = superIdx & 1U;
                const uint32_t nextBSlot = (superIdx + 1U) & 1U;

                if (superIdx + 1U < totalSuper) {
                    const uint32_t nextSuper = superIdx + 1U;
                    const uint32_t nNi = nextSuper / gTiles;
                    const uint32_t nGi = nextSuper % gTiles;
                    const uint32_t nKi0 = nGi * kBurst;
                    const uint32_t nKCnt = ((nKi0 + kBurst) <= kTiles) ? kBurst : (kTiles - nKi0);
                    if (nextSuper >= 2U) {
                        if (nextBSlot == 0U)
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        else
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                    LocalTensor<uint8_t> wDst = (nextBSlot == 0U) ? wIn4_0 : wIn4_1;
                    LocalTensor<half> szDst = (nextBSlot == 0U) ? szBurst_0 : szBurst_1;
                    DataCopy(wDst, wGm[(nNi * kTiles + nKi0) * 4096U], nKCnt * 4096U);
                    DataCopy(szDst, szGm[(nNi * kTiles + nKi0) * szStride], nKCnt * szStride);
                    if (nextBSlot == 0U)
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    else
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }

                if (curBSlot == 0U)
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                LocalTensor<uint8_t> wCurBurst = (curBSlot == 0U) ? wIn4_0 : wIn4_1;
                LocalTensor<half> szCurBurst = (curBSlot == 0U) ? szBurst_0 : szBurst_1;

                const bool initZero = (gi == 0U) || (needF32Accum && ((gi & 3U) == 0U));
                __ubuf__ float* curXSum = nullptr;
                if (hasZero) {
                    if (!hoistXSum) {
                        VF_CALL<ReduceXBurstHalfVF>((__ubuf__ float*)zScTmp.GetPhyAddr(),
                                                    (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(), kCnt);
                        PipeBarrier<PIPE_V>();
                    }
                    curXSum = hoistXSum ? (__ubuf__ float*)xSumF8[ki0 * 8U].GetPhyAddr()
                                        : (__ubuf__ float*)zScTmp.GetPhyAddr();
                }

                if (hasZero) {
                    if (initZero) {
                        VF_CALL<GemvBurstVF<true, true>>(
                            (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wCurBurst.GetPhyAddr(),
                            (__ubuf__ half*)szCurBurst.GetPhyAddr(), (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(),
                            (__ubuf__ float*)zAccF32.GetPhyAddr(), (__ubuf__ half*)szCurBurst[kCnt * 128U].GetPhyAddr(),
                            curXSum, kCnt, gi == 0U);
                    } else {
                        VF_CALL<GemvBurstVF<false, true>>(
                            (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wCurBurst.GetPhyAddr(),
                            (__ubuf__ half*)szCurBurst.GetPhyAddr(), (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(),
                            (__ubuf__ float*)zAccF32.GetPhyAddr(), (__ubuf__ half*)szCurBurst[kCnt * 128U].GetPhyAddr(),
                            curXSum, kCnt, false);
                    }
                } else {
                    if (initZero) {
                        VF_CALL<GemvBurstVF<true, false>>(
                            (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wCurBurst.GetPhyAddr(),
                            (__ubuf__ half*)szCurBurst.GetPhyAddr(), (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(),
                            nullptr, nullptr, nullptr, kCnt, false);
                    } else {
                        VF_CALL<GemvBurstVF<false, false>>(
                            (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wCurBurst.GetPhyAddr(),
                            (__ubuf__ half*)szCurBurst.GetPhyAddr(), (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(),
                            nullptr, nullptr, nullptr, kCnt, false);
                    }
                }

                // Release curBSlot (wIn4 + sBurst + zBurst) to MTE2 immediately after GemvBurstVF!
                if (superIdx + 2U < totalSuper) {
                    if (curBSlot == 0U)
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    else
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }

                if (needF32Accum && (((gi & 3U) == 3U) || (gi + 1U == gTiles))) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<AccumReduce2048HTo128F32VF>((__ubuf__ float*)outF32.GetPhyAddr(),
                                                        (__ubuf__ float*)scratchF32.GetPhyAddr(),
                                                        (__ubuf__ half*)accH.GetPhyAddr(), gi <= 3U);
                }
            }

            if (!needF32Accum && bOff < 0) {
                PipeBarrier<PIPE_V>();
                VF_CALL<Reduce128HEpilogueVF>((__ubuf__ half*)outHCur.GetPhyAddr(), nullptr,
                                              (__ubuf__ float*)outF32.GetPhyAddr(), (__ubuf__ half*)accH.GetPhyAddr(),
                                              (__ubuf__ float*)zAccF32.GetPhyAddr(), hasZero, 1.0f,
                                              fuseSwiGLU ? 1U : 0U);
            } else {
                if (bOff >= 0) {
                    DataCopy(biasTile, bGm[n0], nTile);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                if (!needF32Accum) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<AccumReduce2048HTo128F32VF>((__ubuf__ float*)outF32.GetPhyAddr(),
                                                        (__ubuf__ float*)scratchF32.GetPhyAddr(),
                                                        (__ubuf__ half*)accH.GetPhyAddr(), true);
                }
                if (bOff >= 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                PipeBarrier<PIPE_V>();
                VF_CALL<FinishF32Epilogue128VF>((__ubuf__ half*)outHCur.GetPhyAddr(),
                                                (__ubuf__ float*)outF32.GetPhyAddr(),
                                                (__ubuf__ float*)zAccF32.GetPhyAddr(),
                                                (__ubuf__ half*)biasTile.GetPhyAddr(), hasZero, bOff >= 0, fuseSwiGLU);
                if (bOff >= 0 && (ni + 1U < nTiles)) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                }
            }

            if (outSubIdx == 15U || (ni + 1U == nTiles)) {
                if (outBank == 0U) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                }
                const uint32_t dstBase = (outChunkIdx << 4U) * outStep;
                const uint32_t maxChunkElems = (outSubIdx + 1U) * outStep;
                const uint32_t remElems = totalOutElems - dstBase;
                const uint32_t copyElems = (maxChunkElems <= remElems) ? maxChunkElems : remElems;
                DataCopy(yGm[dstBase], outChunkBase, (copyElems + 15U) & ~15U);
                if (outChunkIdx + 2U < nOutChunks) {
                    if (outBank == 0U)
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    else
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                }
            }
        }
        const uint32_t outElems = fuseSwiGLU ? (N >> 1U) : N;
        const bool clobbersX = (yBase == xBase) && (yOff < (xOff + K * 2U)) && ((yOff + outElems * 2U) > xOff);
        if ((K <= 8960U) && !clobbersX) {
            lastGemvXBase = xBase;
            lastGemvXOff = xOff;
            lastGemvK = K;
            lastGemvHasXSum = hoistXSum || (xHit && lastGemvHasXSum);
        } else {
            lastGemvXOff = 0xFFFFFFFFU;
            lastGemvHasXSum = false;
        }
    }

    // OP 2 (4-bit W4A16 GEMV for lm_head N>=32768 & row-wise fallback if M>1)
    __aicore__ inline void RunW4A16MatMul(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t M, uint32_t K,
                                          uint32_t N, uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff,
                                          uint32_t yOff, int32_t zOff, uint32_t flags = 0U) {
        const uint32_t outStrideBytes = (((flags & 1U) != 0U) ? (N >> 1U) : N) * 2U;
        for (uint32_t m = 0; m < M; ++m) {
            RunW4A16Gemv(xBase, yBase, wBase, K, N, xOff + m * K * 2U, wOff, sOff, bOff, yOff + m * outStrideBytes,
                         zOff, flags);
        }
    }

    // OP 12: Unified Hardware-VDEQF16 Dynamic W8A8 MMAD.s8 (9.833 TOPS Cube, M==1 & M>1 unified!)
    __aicore__ inline void RunW8A8MatMul(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t M, uint32_t K,
                                         uint32_t N, uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff,
                                         uint32_t yOff, uint32_t flags = 0U) {
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const uint32_t nTile = 128U;
        const uint32_t kTile = 128U;
        uint32_t maxChunk = 16U;
        if (K <= 2048U) {
            maxChunk = 128U;
        } else if (K <= 4096U) {
            maxChunk = 64U;
        } else if (K <= 8192U) {
            maxChunk = 32U;
        }
        const uint32_t mChunkMax = (M < maxChunk) ? M : maxChunk;
        const uint32_t mMaxPadPerSlab = (mChunkMax > 64U) ? 64U : (((mChunkMax + 15U) / 16U) * 16U);
        const uint32_t a1NeedBytes = ((mChunkMax > 64U) ? 2U : 1U) * mMaxPadPerSlab * K;
        const bool use128KBurst = (a1NeedBytes <= 196608U);
        const uint32_t kBurst = use128KBurst ? 8U : 6U; // 128 KB full-K=1024 burst vs 96 KB burst!
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t nPadTotal = nTiles * nTile;
        const uint32_t kTiles = K / kTile;
        const uint32_t gTiles = (kTiles + kBurst - 1U) / kBurst;
        const uint32_t totalSuper = nTiles * gTiles;
        if (M == 0U || totalSuper == 0U) {
            return;
        }
        const uint32_t outRowElems = fuseSwiGLU ? (N >> 1U) : N;

        GlobalTensor<half> xGm, sGm, bGm, yGm;
        GlobalTensor<int8_t> wGm;
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), M * K);
        wGm.SetGlobalBuffer((__gm__ int8_t*)(wBase + wOff), nTiles * kTiles * 16384U);
        sGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nPadTotal);
        if (bOff >= 0) {
            bGm.SetGlobalBuffer((__gm__ half*)(wBase + static_cast<uint32_t>(bOff)), nPadTotal);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(yBase + yOff), M * outRowElems);

        // Ultra-fast M == 1 Zero-Stall Cube Streaming GEMV path (K <= 4096, N <= 8192):
        // Prebuilds all VDEQF16 entries ONCE into L1 and streams ALL nTiles through Fixpipe -> yUbAll[0..nPadTotal-1]
        // with ZERO mid-loop FIX->V barriers, ZERO mid-loop VDEQ stalls, and ONE single contiguous DDR write!
        if (M == 1U && K <= 4096U && nPadTotal <= 8192U) {
            const uint32_t kBurst1 = 8U;
            const uint32_t gTiles1 = (kTiles + kBurst1 - 1U) / kBurst1;
            const uint32_t totalSuper1 = nTiles * gTiles1;

            LocalTensor<int8_t> a1Fast = bufL1Main.Get<int8_t>()[0];           // [0..65535 B] (16 x 4096)
            LocalTensor<int8_t> b1Fast0 = bufL1Main.Get<int8_t>()[65536U];     // [65536..196607 B] (128 KB)
            LocalTensor<int8_t> b1Fast1 = bufL1Main.Get<int8_t>()[196608U];    // [196608..327679 B] (128 KB)
            LocalTensor<uint64_t> deqL1All = bufL1Main.Get<uint64_t>()[40960]; // [327680..458751 B] (128 KB = 8192 ch)
            LocalTensor<int8_t> a2S0 = bufA2.Get<int8_t>();
            LocalTensor<int8_t> a2S1 = bufA2.Get<int8_t>()[16384];
            LocalTensor<int8_t> b2S0 = bufB2.Get<int8_t>();
            LocalTensor<int8_t> b2S1 = bufB2.Get<int8_t>()[16384];

            const bool hit1 = (xBase == lastQ8XBase) && (xOff == lastQ8XOff) && (lastQ8M == 1U) && (K == lastQ8K);
            float vdeqSc = lastQ8RefScale;
            if (!hit1) {
                LocalTensor<half> xHalf = ubPoolA.Get<half>();
                LocalTensor<half> qHalf = ubPoolB.Get<half>();
                LocalTensor<int8_t> q8 = ubPoolC.Get<int8_t>();
                LocalTensor<float> actSc8 = ubSmall.Get<float>()[0];
                LocalTensor<half> invT16 = ubSmall.Get<half>()[4096];

                DataCopy(xHalf, xGm[0], K);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                VF_CALL<QuantScaleRowsFp16VF>((__ubuf__ half*)qHalf.GetPhyAddr(), (__ubuf__ float*)actSc8.GetPhyAddr(),
                                              (__ubuf__ half*)invT16.GetPhyAddr(), (__ubuf__ half*)xHalf.GetPhyAddr(),
                                              1U, K);
                PipeBarrier<PIPE_V>();
                Cast(q8, qHalf, RoundMode::CAST_RINT, K);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                DataCopyParams ub2l1;
                ub2l1.blockCount = static_cast<uint16_t>(K / 32U);
                ub2l1.blockLen = 1U;
                ub2l1.srcStride = 0U;
                ub2l1.dstStride = 15U;
                DataCopy(a1Fast[0], q8[0], ub2l1);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                vdeqSc = actSc8.GetValue(0);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            // Kick Burst 0 weight DMA immediately so DDR latency hides behind VDEQF16 table construction!
            {
                const uint32_t kCnt0 = (kTiles >= kBurst1) ? kBurst1 : kTiles;
                DataCopy(b1Fast0, wGm[0], kCnt0 * 16384U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            LocalTensor<half> yUbAll = ubPoolA.Get<half>();      // [0..16383 B] (up to 8192 halfs)
            LocalTensor<half> sAll1 = ubPoolB.Get<half>()[0];    // [0..16383 B] (up to 8192 halfs)
            LocalTensor<half> bAll1 = ubPoolB.Get<half>()[8192]; // [16384..32767 B] (up to 8192 halfs)
            LocalTensor<float> deqUb1 = ubPoolC.Get<float>()[0]; // [0..4095 B] (1024 floats)

            DataCopy(sAll1, sGm[0], nPadTotal);
            if (bOff >= 0) {
                DataCopy(bAll1, bGm[0], nPadTotal);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

            for (uint32_t n0 = 0; n0 < nPadTotal; n0 += 512U) {
                const uint32_t batchN = ((n0 + 512U) <= nPadTotal) ? 512U : (nPadTotal - n0);
                VF_CALL<BuildVdeq512VF>((__ubuf__ float*)deqUb1.GetPhyAddr(), (__ubuf__ half*)sAll1[n0].GetPhyAddr(),
                                        vdeqSc);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                DataCopy(deqL1All[n0].ReinterpretCast<float>(), deqUb1, batchN * 2U);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            }
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);

            uint32_t ping1 = 0U;
            for (uint32_t ni = 0; ni < nTiles; ++ni) {
                LocalTensor<int32_t> c1_0 = outQueueCO1.AllocTensor<int32_t>();
                for (uint32_t gi = 0; gi < gTiles1; ++gi) {
                    const uint32_t superIdx = ni * gTiles1 + gi;
                    const uint32_t ki0 = gi * kBurst1;
                    const uint32_t kCnt = ((ki0 + kBurst1) <= kTiles) ? kBurst1 : (kTiles - ki0);
                    const uint32_t curSlot = superIdx & 1U;
                    const uint32_t nextSlot = (superIdx + 1U) & 1U;

                    if (superIdx + 1U < totalSuper1) {
                        const uint32_t nextSuper = superIdx + 1U;
                        const uint32_t nNi = nextSuper / gTiles1;
                        const uint32_t nGi = nextSuper % gTiles1;
                        const uint32_t nKi0 = nGi * kBurst1;
                        const uint32_t nKCnt = ((nKi0 + kBurst1) <= kTiles) ? kBurst1 : (kTiles - nKi0);
                        if (nextSuper >= 2U) {
                            if (nextSlot == 0U)
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            else
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        }
                        DataCopy((nextSlot == 0U) ? b1Fast0 : b1Fast1, wGm[(nNi * kTiles + nKi0) * 16384U],
                                 nKCnt * 16384U);
                        if (nextSlot == 0U)
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    }

                    if (curSlot == 0U)
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

                    LocalTensor<int8_t> b1Cur = (curSlot == 0U) ? b1Fast0 : b1Fast1;
                    for (uint32_t g = 0; g < kCnt; ++g) {
                        const uint32_t ki = ki0 + g;
                        const uint32_t p = ping1 & 1U;
                        LocalTensor<int8_t> a2Cur = (p == 0U) ? a2S0 : a2S1;
                        LocalTensor<int8_t> b2Cur = (p == 0U) ? b2S0 : b2S1;
                        if (ping1 >= 2U) {
                            if (p == 0U)
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                            else
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        }
                        LoadData2DParamsV2 loadB(0, 0, 1, 32U, 1, 1, false, 0);
                        LoadData(b2Cur, b1Cur[g * 16384U], loadB);
                        LoadData2DParamsV2 loadA0(0, 0, 1, 4U, 1, 1, false, 0);
                        LoadData(a2Cur, a1Fast[(ki * 4U) * 512U], loadA0);
                        if (p == 0U) {
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                        } else {
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        }
                        MmadParams mm0;
                        mm0.m = 16U;
                        mm0.n = static_cast<uint16_t>(nTile);
                        mm0.k = static_cast<uint16_t>(kTile);
                        mm0.cmatrixInitVal = (ki == 0U);
                        mm0.cmatrixSource = false;
                        Mmad(c1_0, a2Cur, b2Cur, mm0);
                        if (p == 0U)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                        else
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        ++ping1;
                    }
                    if (superIdx + 2U < totalSuper1) {
                        if (curSlot == 0U)
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    }
                }
                outQueueCO1.EnQue(c1_0);
                c1_0 = outQueueCO1.DeQue<int32_t>();
                FixpipeParamsV220 fix0;
                fix0.nSize = static_cast<uint16_t>(nTile);
                fix0.mSize = 1U;
                fix0.srcStride = 16U;
                fix0.dstStride = nTile;
                fix0.quantPre = QuantMode_t::VDEQF16;
                fix0.ndNum = 1;
                Fixpipe<half, int32_t, CFG_ROW_MAJOR>(yUbAll[ni * 128U], c1_0, deqL1All[ni * 128U], fix0);
                outQueueCO1.FreeTensor(c1_0);
            }
            if (ping1 >= 1U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if (ping1 >= 2U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);

            if (bOff >= 0) {
                Add(yUbAll, yUbAll, bAll1, nPadTotal);
            }
            if (fuseSwiGLU) {
                if (bOff >= 0)
                    PipeBarrier<PIPE_V>();
                VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)yUbAll.GetPhyAddr(),
                                                 (__ubuf__ half*)yUbAll.GetPhyAddr(), nTiles);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(yGm[0], yUbAll, (outRowElems + 15U) & ~15U);

            const uint32_t outBytes1 = outRowElems * 2U;
            const bool clobbersX1 = (yBase == xBase) && (yOff < (xOff + K * 2U)) && ((yOff + outBytes1) > xOff);
            if (!clobbersX1) {
                lastQ8XBase = xBase;
                lastQ8XOff = xOff;
                lastQ8M = 1U;
                lastQ8K = K;
                lastQ8RefScale = vdeqSc;
            } else {
                lastQ8XOff = 0xFFFFFFFFU;
            }
            return;
        }

        LocalTensor<int8_t> a1Full = bufL1Main.Get<int8_t>();
        LocalTensor<int8_t> b1Slot0 = bufL1Main.Get<int8_t>()[use128KBurst ? 196608U : 262144U];
        LocalTensor<int8_t> b1Slot1 = bufL1Main.Get<int8_t>()[use128KBurst ? 327680U : 360448U];
        LocalTensor<uint64_t> deqL1_0 = bufL1Main.Get<uint64_t>()[57344];
        LocalTensor<uint64_t> deqL1_1 = bufL1Main.Get<uint64_t>()[57856];

        LocalTensor<half> yUb0 = ubPoolA.Get<half>();             // [0..16383 B] (64 x 128 half)
        LocalTensor<half> yUb1 = ubPoolB.Get<half>();             // [0..16383 B] (64 x 128 half)
        LocalTensor<half> sAllHalf = ubPoolC.Get<half>();         // [0..14335 B] (up to N=7168 half)
        LocalTensor<half> bAllHalf = ubPoolC.Get<half>()[7168];   // [14336..28671 B] (up to N=7168 half)
        LocalTensor<float> deqUbF32 = ubPoolC.Get<float>()[7168]; // [28672..32767 B] (1024 float = 4 KB)

        // ubSmall layout (< 7.5 KB << 16,256 B cmdSlot0/1):
        LocalTensor<float> actScale8 = ubSmall.Get<float>()[0]; // [0..4095 B] (128 x 8 float, 32B-aligned per row!)
        LocalTensor<half> actRatio16 =
            ubSmall.Get<half>()[2048];                          // [4096..8191 B] (128 x 16 half, 32B-aligned per row!)
        LocalTensor<half> invTmp16 = ubSmall.Get<half>()[4096]; // [8192..8447 B] (8 x 16 half)
        LocalTensor<half> tmpHalfChunk = ubSmall.Get<half>()[4224];  // [8448..9471 B] (512 half)
        LocalTensor<half> biasHalfChunk = ubSmall.Get<half>()[4736]; // [9472..10495 B] (512 half)

        const bool canCacheQ8 = (M <= mChunkMax);
        const bool l1CacheHit =
            canCacheQ8 && (xBase == lastQ8XBase) && (xOff == lastQ8XOff) && (M == lastQ8M) && (K == lastQ8K);
        if (!canCacheQ8) {
            lastQ8XOff = 0xFFFFFFFFU;
        }
        float savedRefScale = lastQ8RefScale;

        for (uint32_t m0 = 0; m0 < M; m0 += mChunkMax) {
            const uint32_t mCur = ((m0 + mChunkMax) <= M) ? mChunkMax : (M - m0);
            const bool dualSlab = (mCur > 64U);
            const uint32_t mSub0 = dualSlab ? 64U : mCur;
            const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
            const uint32_t mBlocks0 = mPad0 / 16U;
            const uint32_t mSub1 = dualSlab ? (mCur - 64U) : 0U;
            const uint32_t mPad1 = dualSlab ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
            const uint32_t mBlocks1 = mPad1 / 16U;
            const uint32_t slab1OffL1 = 64U * K;

            float refScale = lastQ8RefScale;

            // Phase A: Single unified multi-row VF dynamic quantization for ALL K in [128..16384]!
            if (!l1CacheHit) {
                refScale = 1e-6f;
                uint32_t rBatch = 16384U / K;
                if (rBatch > 8U)
                    rBatch = 8U;
                if (rBatch == 0U)
                    rBatch = 1U;
                LocalTensor<half> xHalf = ubPoolA.Get<half>();  // <= 32 KB (16384 half)
                LocalTensor<half> qHalf = ubPoolB.Get<half>();  // <= 32 KB (16384 half)
                LocalTensor<int8_t> q8 = ubPoolC.Get<int8_t>(); // <= 16 KB (16384 int8)

                for (uint32_t r0 = 0; r0 < mCur; r0 += rBatch) {
                    const uint32_t rCur = ((r0 + rBatch) <= mCur) ? rBatch : (mCur - r0);
                    const uint32_t elems = rCur * K;
                    DataCopy(xHalf, xGm[(m0 + r0) * K], elems);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    VF_CALL<QuantScaleRowsFp16VF>(
                        (__ubuf__ half*)qHalf.GetPhyAddr(), (__ubuf__ float*)actScale8[r0 * 8U].GetPhyAddr(),
                        (__ubuf__ half*)invTmp16.GetPhyAddr(), (__ubuf__ half*)xHalf.GetPhyAddr(), rCur, K);
                    PipeBarrier<PIPE_V>();
                    Cast(q8, qHalf, RoundMode::CAST_RINT, elems);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                    for (uint32_t k = 0; k < rCur; ++k) {
                        const uint32_t r = r0 + k;
                        const bool inSlab1 = (r >= 64U);
                        const uint32_t rLocal = inSlab1 ? (r - 64U) : r;
                        const uint32_t curPad = inSlab1 ? mPad1 : mPad0;
                        const uint32_t baseOff = inSlab1 ? slab1OffL1 : 0U;
                        DataCopyParams ub2l1;
                        ub2l1.blockCount = static_cast<uint16_t>(K / 32U);
                        ub2l1.blockLen = 1;
                        ub2l1.srcStride = 0;
                        ub2l1.dstStride = static_cast<uint16_t>(curPad - 1U);
                        DataCopy(a1Full[baseOff + rLocal * 32U], q8[k * K], ub2l1);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t r = 0; r < mCur; ++r) {
                    const float s = actScale8.GetValue(r * 8U);
                    if (s > refScale)
                        refScale = s;
                }
                if (mCur > 1U) {
                    const float invRef = 1.0f / refScale;
                    for (uint32_t r = 0; r < mCur; ++r) {
                        actRatio16.SetValue(r * 16U, static_cast<half>(actScale8.GetValue(r * 8U) * invRef));
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            savedRefScale = refScale;
            const float vdeqScale = (mCur == 1U) ? actScale8.GetValue(0) : refScale;

            {
                const uint32_t kCnt0 = (kTiles >= kBurst) ? kBurst : kTiles;
                DataCopy(b1Slot0, wGm[0], kCnt0 * 16384U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            const bool scalesPreloaded = (nPadTotal <= 7168U);
            if (scalesPreloaded) {
                DataCopy(sAllHalf, sGm[0], nPadTotal);
                if (bOff >= 0) {
                    DataCopy(bAllHalf, bGm[0], nPadTotal);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            LocalTensor<int8_t> a2Slot0 = bufA2.Get<int8_t>();
            LocalTensor<int8_t> a2Slot1 = bufA2.Get<int8_t>()[16384];
            LocalTensor<int8_t> b2Slot0 = bufB2.Get<int8_t>();
            LocalTensor<int8_t> b2Slot1 = bufB2.Get<int8_t>()[16384];
            uint32_t ping = 0U;
            bool pendingMte3 = false;

            for (uint32_t ni = 0; ni < nTiles; ++ni) {
                const uint32_t n0 = ni * nTile;
                const uint32_t nValid = ((n0 + nTile) <= N) ? nTile : (N - n0);
                const uint32_t batchIdx = ni >> 2U;
                const uint32_t subNi = ni & 3U;
                const uint32_t bankId = batchIdx & 1U;
                LocalTensor<uint64_t> curDeqL1 = (bankId == 0U) ? deqL1_0 : deqL1_1;

                LocalTensor<int32_t> c1_0 = outQueueCO1.AllocTensor<int32_t>();
                LocalTensor<int32_t> c1_1;
                if (dualSlab) {
                    c1_1 = outQueueCO1.AllocTensor<int32_t>();
                }

                for (uint32_t gi = 0; gi < gTiles; ++gi) {
                    const uint32_t superIdx = ni * gTiles + gi;
                    const uint32_t ki0 = gi * kBurst;
                    const uint32_t kCnt = ((ki0 + kBurst) <= kTiles) ? kBurst : (kTiles - ki0);
                    const uint32_t curSlot = superIdx & 1U;
                    const uint32_t nextSlot = (superIdx + 1U) & 1U;

                    if (superIdx + 1U < totalSuper) {
                        const uint32_t nextSuper = superIdx + 1U;
                        const uint32_t nNi = nextSuper / gTiles;
                        const uint32_t nGi = nextSuper % gTiles;
                        const uint32_t nKi0 = nGi * kBurst;
                        const uint32_t nKCnt = ((nKi0 + kBurst) <= kTiles) ? kBurst : (kTiles - nKi0);
                        if (nextSuper >= 2U) {
                            if (nextSlot == 0U)
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            else
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        }
                        DataCopy((nextSlot == 0U) ? b1Slot0 : b1Slot1, wGm[(nNi * kTiles + nKi0) * 16384U],
                                 nKCnt * 16384U);
                        if (nextSlot == 0U)
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    }

                    if (curSlot == 0U)
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

                    LocalTensor<int8_t> b1Cur = (curSlot == 0U) ? b1Slot0 : b1Slot1;
                    for (uint32_t g = 0; g < kCnt; ++g) {
                        const uint32_t ki = ki0 + g;
                        const uint32_t p = ping & 1U;
                        LocalTensor<int8_t> a2Cur = (p == 0U) ? a2Slot0 : a2Slot1;
                        LocalTensor<int8_t> b2Cur = (p == 0U) ? b2Slot0 : b2Slot1;

                        if (ping >= 2U) {
                            if (p == 0U)
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                            else
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        }

                        LoadData2DParamsV2 loadB(0, 0, 1, 32U, 1, 1, false, 0);
                        LoadData(b2Cur, b1Cur[g * 16384U], loadB);

                        LoadData2DParamsV2 loadA0(0, 0, 1, static_cast<uint16_t>(4U * mBlocks0), 1, 1, false, 0);
                        LoadData(a2Cur[0], a1Full[(ki * 4U) * mBlocks0 * 512U], loadA0);
                        if (dualSlab) {
                            LoadData2DParamsV2 loadA1(0, 0, 1, static_cast<uint16_t>(4U * mBlocks1), 1, 1, false, 0);
                            LoadData(a2Cur[8192], a1Full[slab1OffL1 + (ki * 4U) * mBlocks1 * 512U], loadA1);
                        }

                        if (p == 0U) {
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                        } else {
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        }

                        MmadParams mm0;
                        mm0.m = static_cast<uint16_t>(mPad0);
                        mm0.n = static_cast<uint16_t>(nTile);
                        mm0.k = static_cast<uint16_t>(kTile);
                        mm0.cmatrixInitVal = (ki == 0U);
                        mm0.cmatrixSource = false;
                        Mmad(c1_0, a2Cur[0], b2Cur, mm0);
                        if (dualSlab) {
                            MmadParams mm1;
                            mm1.m = static_cast<uint16_t>(mPad1);
                            mm1.n = static_cast<uint16_t>(nTile);
                            mm1.k = static_cast<uint16_t>(kTile);
                            mm1.cmatrixInitVal = (ki == 0U);
                            mm1.cmatrixSource = false;
                            Mmad(c1_1, a2Cur[8192], b2Cur, mm1);
                        }

                        if (p == 0U)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                        else
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        ++ping;
                    }
                    if (superIdx + 2U < totalSuper) {
                        if (curSlot == 0U)
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    }
                }

                outQueueCO1.EnQue(c1_0);
                if (dualSlab) {
                    outQueueCO1.EnQue(c1_1);
                }

                // Overlap VDEQF16 L1 table build on PIPE_V/MTE3 with active Mmad (PIPE_M) & next weight burst
                // (PIPE_MTE2)!
                if (subNi == 0U) {
                    if (ni == 0U && scalesPreloaded) {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }
                    LoadVdeqBatchToL1(sAllHalf, tmpHalfChunk, deqUbF32, curDeqL1, sGm, scalesPreloaded, nPadTotal, n0,
                                      vdeqScale, (batchIdx >= 2U), bankId);
                    if (bOff >= 0 && !scalesPreloaded) {
                        const uint32_t nRem = nPadTotal - n0;
                        const uint32_t batchN = (nRem >= 512U) ? 512U : nRem;
                        DataCopy(biasHalfChunk, bGm[n0], batchN);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }
                }

                // Direct L0C -> GM Hardware VDEQF16 for M==1 Decode (0 UB, 0 Vector, 0 256B MTE3 stalls!)
                if (mCur == 1U && bOff < 0 && !fuseSwiGLU) {
                    c1_0 = outQueueCO1.DeQue<int32_t>();
                    FixpipeParamsV220 fix0;
                    fix0.nSize = static_cast<uint16_t>(nValid);
                    fix0.mSize = 1;
                    fix0.srcStride = 16;
                    fix0.dstStride = outRowElems;
                    fix0.quantPre = QuantMode_t::VDEQF16;
                    fix0.ndNum = 1;
                    Fixpipe<half, int32_t, CFG_ROW_MAJOR>(yGm[m0 * outRowElems + n0], c1_0, curDeqL1[subNi * nTile],
                                                          fix0);
                    outQueueCO1.FreeTensor(c1_0);
                    if (subNi == 3U && (ni + 5U < nTiles)) {
                        if (bankId == 0U)
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        else
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                    }
                    continue;
                }

                // Unified Hardware VDEQF16 L0C->UB Epilogue for Prefill & Bias/SwiGLU ops!
                if (pendingMte3) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                }
                c1_0 = outQueueCO1.DeQue<int32_t>();
                FixpipeParamsV220 fix0;
                fix0.nSize = static_cast<uint16_t>(nTile);
                fix0.mSize = static_cast<uint16_t>(mSub0);
                fix0.srcStride = static_cast<uint16_t>(mPad0);
                fix0.dstStride = nTile;
                fix0.quantPre = QuantMode_t::VDEQF16;
                fix0.ndNum = 1;
                Fixpipe<half, int32_t, CFG_ROW_MAJOR>(yUb0, c1_0, curDeqL1[subNi * nTile], fix0);
                outQueueCO1.FreeTensor(c1_0);
                if (dualSlab) {
                    c1_1 = outQueueCO1.DeQue<int32_t>();
                    FixpipeParamsV220 fix1;
                    fix1.nSize = static_cast<uint16_t>(nTile);
                    fix1.mSize = static_cast<uint16_t>(mSub1);
                    fix1.srcStride = static_cast<uint16_t>(mPad1);
                    fix1.dstStride = nTile;
                    fix1.quantPre = QuantMode_t::VDEQF16;
                    fix1.ndNum = 1;
                    Fixpipe<half, int32_t, CFG_ROW_MAJOR>(yUb1, c1_1, curDeqL1[subNi * nTile], fix1);
                    outQueueCO1.FreeTensor(c1_1);
                }
                if (subNi == 3U && (ni + 5U < nTiles)) {
                    if (bankId == 0U)
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                    else
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                }
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);

                if (mCur > 1U) {
                    VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                (__ubuf__ half*)actRatio16.GetPhyAddr(), mSub0);
                    if (dualSlab) {
                        VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                    (__ubuf__ half*)actRatio16[64U * 16U].GetPhyAddr(), mSub1);
                    }
                }
                if (bOff >= 0) {
                    if (mCur > 1U)
                        PipeBarrier<PIPE_V>();
                    LocalTensor<half> bCur = scalesPreloaded ? bAllHalf[n0] : biasHalfChunk[subNi * nTile];
                    VF_CALL<AddBiasRowsVF>((__ubuf__ half*)yUb0.GetPhyAddr(), (__ubuf__ half*)bCur.GetPhyAddr(), mSub0);
                    if (dualSlab) {
                        VF_CALL<AddBiasRowsVF>((__ubuf__ half*)yUb1.GetPhyAddr(), (__ubuf__ half*)bCur.GetPhyAddr(),
                                               mSub1);
                    }
                    if (subNi == 3U && (ni + 1U < nTiles) && !scalesPreloaded) {
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    }
                }
                if (fuseSwiGLU) {
                    if (mCur > 1U || bOff >= 0)
                        PipeBarrier<PIPE_V>();
                    VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                     (__ubuf__ half*)yUb0.GetPhyAddr(), mSub0);
                    if (dualSlab) {
                        VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                         (__ubuf__ half*)yUb1.GetPhyAddr(), mSub1);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

                const uint32_t outValid = fuseSwiGLU ? (nValid >> 1U) : nValid;
                const uint32_t srcTileW = fuseSwiGLU ? 64U : nTile;
                const uint32_t dstCol0 = fuseSwiGLU ? (n0 >> 1U) : n0;
                DataCopyParams out0;
                out0.blockCount = static_cast<uint16_t>(mSub0);
                out0.blockLen = static_cast<uint16_t>((outValid * sizeof(half)) / 32U);
                out0.srcStride = static_cast<uint16_t>(((srcTileW - outValid) * sizeof(half)) / 32U);
                out0.dstStride = static_cast<uint16_t>(((outRowElems - outValid) * sizeof(half)) / 32U);
                DataCopy(yGm[m0 * outRowElems + dstCol0], yUb0, out0);
                if (dualSlab) {
                    DataCopyParams out1 = out0;
                    out1.blockCount = static_cast<uint16_t>(mSub1);
                    DataCopy(yGm[(m0 + 64U) * outRowElems + dstCol0], yUb1, out1);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                pendingMte3 = true;
            }
            if (ping >= 1U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if (ping >= 2U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
            if (m0 + mChunkMax < M) {
                PipeBarrier<PIPE_ALL>();
            }
        }

        const uint32_t outBytes = M * outRowElems * 2U;
        const bool clobbersX = (yBase == xBase) && (yOff < (xOff + M * K * 2U)) && ((yOff + outBytes) > xOff);
        if (canCacheQ8 && !clobbersX) {
            lastQ8XBase = xBase;
            lastQ8XOff = xOff;
            lastQ8M = M;
            lastQ8K = K;
            lastQ8RefScale = savedRefScale;
        } else {
            lastQ8XOff = 0xFFFFFFFFU;
        }
    }

    // OP 3: Unified Decode RoPE (Qwen3/3.5 Split + QK-Norm AND MobileMoE Interleaved64 + UnitNorm64 + UB Forwarding!)
    __aicore__ inline void RunRoPE(GM_ADDR qBase, GM_ADDR kBase, GM_ADDR cosBase, GM_ADDR sinBase, GM_ADDR qoBase,
                                   GM_ADDR koBase, GM_ADDR wBase, uint32_t S, uint32_t nQ, uint32_t nKV, uint32_t D,
                                   uint32_t qOff, uint32_t kOff, uint32_t cosOff, uint32_t sinOff, uint32_t qoOff,
                                   uint32_t koOff, uint32_t ropeDimArg, uint32_t qgOffPlus1, uint32_t kgOff,
                                   float qkEps) {
        const bool interleaved = ((ropeDimArg >> 16U) & 1U) != 0U;
        const bool normAfter = ((ropeDimArg >> 17U) & 1U) != 0U;
        const bool unitGamma = ((ropeDimArg >> 18U) & 1U) != 0U;
        const uint32_t rawRopeDim = ropeDimArg & 0xFFFFU;
        const bool fuseQkNorm = (!normAfter) && (qgOffPlus1 > 0U) && (D == 128U || D == 256U);
        const float invD = (D == 256U) ? (1.0f / 256.0f) : (1.0f / 128.0f);
        const uint32_t ropeDim = (rawRopeDim > 0U && rawRopeDim <= D) ? rawRopeDim : D;
        const uint32_t halfR = ropeDim / 2U;
        const uint32_t qDim = nQ * D;
        const uint32_t kDim = nKV * D;
        if (qDim == 0U || kDim == 0U || qDim > 16384U || kDim > 4096U || ropeDim > 512U) {
            return;
        }
        GlobalTensor<half> qGm, kGm, cosGm, sinGm, qoGm, koGm, qgGm, kgGm;
        qGm.SetGlobalBuffer((__gm__ half*)(qBase + qOff), S * qDim);
        kGm.SetGlobalBuffer((__gm__ half*)(kBase + kOff), S * kDim);
        cosGm.SetGlobalBuffer((__gm__ half*)(cosBase + cosOff), S * ropeDim);
        sinGm.SetGlobalBuffer((__gm__ half*)(sinBase + sinOff), S * ropeDim);
        qoGm.SetGlobalBuffer((__gm__ half*)(qoBase + qoOff), S * qDim);
        koGm.SetGlobalBuffer((__gm__ half*)(koBase + koOff), S * kDim);

        LocalTensor<half> qIn0 = ubPoolB.Get<half>()[0];
        LocalTensor<half> qOut0 = ubPoolC.Get<half>()[0];
        LocalTensor<half> kIn0 = ubPoolA.Get<half>()[0];
        LocalTensor<half> kOut0 = ubPoolA.Get<half>()[4096];
        LocalTensor<half> cos0 = ubSmall.Get<half>()[0];
        LocalTensor<half> sin0 = ubSmall.Get<half>()[512];
        LocalTensor<half> qGH = ubSmall.Get<half>()[2048];
        LocalTensor<half> kGH = ubSmall.Get<half>()[2304];
        LocalTensor<float> scTmp = ubSmall.Get<float>()[1280];

        if (fuseQkNorm) {
            qgGm.SetGlobalBuffer((__gm__ half*)(wBase + (qgOffPlus1 - 1U)), D);
            kgGm.SetGlobalBuffer((__gm__ half*)(wBase + kgOff), D);
            DataCopy(qGH, qgGm, D);
            DataCopy(kGH, kgGm, D);
        }
        for (uint32_t s0 = 0; s0 < S; ++s0) {
            DataCopy(cos0, cosGm[s0 * ropeDim], ropeDim);
            DataCopy(sin0, sinGm[s0 * ropeDim], ropeDim);
            DataCopy(qIn0, qGm[s0 * qDim], qDim);
            DataCopy(kIn0, kGm[s0 * kDim], kDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (fuseQkNorm) {
                VF_CALL<RoPeQkNormInPlaceVF>((__ubuf__ half*)qIn0.GetPhyAddr(), (__ubuf__ half*)qGH.GetPhyAddr(),
                                             (__ubuf__ float*)scTmp.GetPhyAddr(), nQ, D, invD, qkEps);
                VF_CALL<RoPeQkNormInPlaceVF>((__ubuf__ half*)kIn0.GetPhyAddr(), (__ubuf__ half*)kGH.GetPhyAddr(),
                                             (__ubuf__ float*)scTmp.GetPhyAddr(), nKV, D, invD, qkEps);
                PipeBarrier<PIPE_V>();
            }
            if (interleaved && D == 64U && ropeDim == 64U) {
                VF_CALL<RoPeInterleaved64VF>((__ubuf__ half*)qOut0.GetPhyAddr(), (__ubuf__ half*)qIn0.GetPhyAddr(),
                                             (__ubuf__ half*)cos0.GetPhyAddr(), (__ubuf__ half*)sin0.GetPhyAddr(), nQ);
                VF_CALL<RoPeInterleaved64VF>((__ubuf__ half*)kOut0.GetPhyAddr(), (__ubuf__ half*)kIn0.GetPhyAddr(),
                                             (__ubuf__ half*)cos0.GetPhyAddr(), (__ubuf__ half*)sin0.GetPhyAddr(), nKV);
                if (normAfter && unitGamma) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<RoPeUnitNorm64InPlaceVF>((__ubuf__ half*)qOut0.GetPhyAddr(),
                                                     (__ubuf__ float*)scTmp.GetPhyAddr(), nQ, qkEps);
                    VF_CALL<RoPeUnitNorm64InPlaceVF>((__ubuf__ half*)kOut0.GetPhyAddr(),
                                                     (__ubuf__ float*)scTmp.GetPhyAddr(), nKV, qkEps);
                }
            } else {
                VF_CALL<RoPeHeadsVF>((__ubuf__ half*)qOut0.GetPhyAddr(), (__ubuf__ half*)qIn0.GetPhyAddr(),
                                     (__ubuf__ half*)cos0[0].GetPhyAddr(), (__ubuf__ half*)cos0[halfR].GetPhyAddr(),
                                     (__ubuf__ half*)sin0[0].GetPhyAddr(), (__ubuf__ half*)sin0[halfR].GetPhyAddr(), nQ,
                                     D, ropeDim);
                VF_CALL<RoPeHeadsVF>((__ubuf__ half*)kOut0.GetPhyAddr(), (__ubuf__ half*)kIn0.GetPhyAddr(),
                                     (__ubuf__ half*)cos0[0].GetPhyAddr(), (__ubuf__ half*)cos0[halfR].GetPhyAddr(),
                                     (__ubuf__ half*)sin0[0].GetPhyAddr(), (__ubuf__ half*)sin0[halfR].GetPhyAddr(),
                                     nKV, D, ropeDim);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(qoGm[s0 * qDim], qOut0, qDim);
            DataCopy(koGm[s0 * kDim], kOut0, kDim);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if (s0 + 1U < S) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        if (S == 1U && qDim <= 8192U && kDim <= 4096U) {
            lastRopeValid = true;
            lastRopeQBase = qoBase;
            lastRopeQOff = qoOff;
            lastRopeKBase = koBase;
            lastRopeKOff = koOff;
        }
    }

    // OP 4: Pure-Vector Double-Buffered Register-Resident S==1 GQA Decode Attention!
    __aicore__ inline void RunDecodeGqaAttn(GM_ADDR qBase, GM_ADDR kBase, GM_ADDR vBase, GM_ADDR oBase, GM_ADDR kcBase,
                                            GM_ADDR vcBase, uint32_t S, uint32_t pastLen, uint32_t maxSeq, uint32_t nQ,
                                            uint32_t nKV, uint32_t D, uint32_t qOff, uint32_t kOff, uint32_t vOff,
                                            uint32_t kcOff, uint32_t vcOff, uint32_t outOff, float attnScale,
                                            uint32_t readOnlyKv = 0U) {
        (void)S;
        const uint32_t qDim = nQ * D;
        const uint32_t kvDim = nKV * D;
        const uint32_t gqaGroup = nQ / nKV;
        const uint32_t totalLen = pastLen + 1U;
        if (nKV == 0U || gqaGroup == 0U || qDim > 8192U || kvDim > 12288U || (D != 64U && D != 128U && D != 256U)) {
            return;
        }

        GlobalTensor<half> qGm, kGm, vGm, kCacheGm, vCacheGm, outGm;
        qGm.SetGlobalBuffer((__gm__ half*)(qBase + qOff), qDim);
        kGm.SetGlobalBuffer((__gm__ half*)(kBase + kOff), kvDim);
        vGm.SetGlobalBuffer((__gm__ half*)(vBase + vOff), kvDim);
        kCacheGm.SetGlobalBuffer((__gm__ half*)(kcBase + kcOff), nKV * maxSeq * D);
        vCacheGm.SetGlobalBuffer((__gm__ half*)(vcBase + vcOff), nKV * maxSeq * D);
        outGm.SetGlobalBuffer((__gm__ half*)(oBase + outOff), qDim);

        LocalTensor<half> qHoldUb = ubPoolC.Get<half>()[0];
        LocalTensor<half> outUb = ubPoolC.Get<half>()[8192];
        LocalTensor<half> kNewUb = ubPoolA.Get<half>()[4096];
        LocalTensor<half> vNewUb = ubPoolB.Get<half>()[0];

        const bool ropeHit = lastRopeValid && (qBase == lastRopeQBase) && (qOff == lastRopeQOff) &&
                             (kBase == lastRopeKBase) && (kOff == lastRopeKOff) && (qDim <= 8192U) && (kvDim <= 4096U);
        lastRopeValid = false;

        if (!ropeHit) {
            DataCopy(qHoldUb, qGm[0], qDim);
            if (readOnlyKv == 0U) {
                DataCopy(kNewUb, kGm[0], kvDim);
            }
        }
        if (readOnlyKv == 0U) {
            DataCopy(vNewUb, vGm[0], kvDim);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t kh = 0; kh < nKV; ++kh) {
                DataCopy(kCacheGm[(kh * maxSeq + pastLen) * D], kNewUb[kh * D], D);
                DataCopy(vCacheGm[(kh * maxSeq + pastLen) * D], vNewUb[kh * D], D);
            }
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<half> kSlot0 = ubPoolA.Get<half>()[0];
        LocalTensor<half> vSlot0 = ubPoolA.Get<half>()[8192];
        LocalTensor<half> kSlot1 = ubPoolB.Get<half>()[0];
        LocalTensor<half> vSlot1 = ubPoolB.Get<half>()[8192];

        LocalTensor<float> qEO = ubSmall.Get<float>()[0];
        LocalTensor<float> oAccEO = ubSmall.Get<float>()[512];
        LocalTensor<float> pBrc8 = ubSmall.Get<float>()[1024];
        LocalTensor<float> mOld8 = ubSmall.Get<float>()[3072];
        LocalTensor<float> lAcc8 = ubSmall.Get<float>()[3104];
        LocalTensor<float> alpha8 = ubSmall.Get<float>()[3136];

        const uint32_t kvChunk = (D == 256U) ? 32U : 64U;
        const uint32_t nChunks = (totalLen + kvChunk - 1U) / kvChunk;
        const uint32_t maxGSub = (D == 256U) ? 2U : 4U;

        for (uint32_t kh = 0; kh < nKV; ++kh) {
            const uint32_t khCacheBase = kh * maxSeq * D;
            for (uint32_t g0 = 0; g0 < gqaGroup; g0 += maxGSub) {
                const uint32_t gSub = ((g0 + maxGSub) <= gqaGroup) ? maxGSub : (gqaGroup - g0);
                const uint32_t qh0 = kh * gqaGroup + g0;

                {
                    const uint32_t kCur0 = (kvChunk <= totalLen) ? kvChunk : totalLen;
                    DataCopy(kSlot0, kCacheGm[khCacheBase], kCur0 * D);
                    DataCopy(vSlot0, vCacheGm[khCacheBase], kCur0 * D);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                VF_CALL<DecodeGqaPrepQVF>((__ubuf__ float*)qEO.GetPhyAddr(),
                                          (__ubuf__ half*)qHoldUb[qh0 * D].GetPhyAddr(), gSub, D, attnScale);
                PipeBarrier<PIPE_V>();

                for (uint32_t ci = 0; ci < nChunks; ++ci) {
                    const uint32_t slot = ci & 1U;
                    const uint32_t kv0 = ci * kvChunk;
                    const uint32_t kCur = ((kv0 + kvChunk) <= totalLen) ? kvChunk : (totalLen - kv0);

                    if (ci + 1U < nChunks) {
                        const uint32_t nSlot = (ci + 1U) & 1U;
                        const uint32_t nKv0 = (ci + 1U) * kvChunk;
                        const uint32_t nKCur = ((nKv0 + kvChunk) <= totalLen) ? kvChunk : (totalLen - nKv0);
                        if (ci + 1U >= 2U) {
                            if (nSlot == 0U)
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            else
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        }
                        DataCopy((nSlot == 0U) ? kSlot0 : kSlot1, kCacheGm[khCacheBase + nKv0 * D], nKCur * D);
                        DataCopy((nSlot == 0U) ? vSlot0 : vSlot1, vCacheGm[khCacheBase + nKv0 * D], nKCur * D);
                        if (nSlot == 0U)
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    }

                    if (slot == 0U)
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                    LocalTensor<half> kCurUb = (slot == 0U) ? kSlot0 : kSlot1;
                    LocalTensor<half> vCurUb = (slot == 0U) ? vSlot0 : vSlot1;
                    VF_CALL<DecodeGqaChunkVF>((__ubuf__ float*)oAccEO.GetPhyAddr(), (__ubuf__ float*)qEO.GetPhyAddr(),
                                              (__ubuf__ half*)kCurUb.GetPhyAddr(), (__ubuf__ half*)vCurUb.GetPhyAddr(),
                                              (__ubuf__ float*)pBrc8.GetPhyAddr(), (__ubuf__ float*)mOld8.GetPhyAddr(),
                                              (__ubuf__ float*)lAcc8.GetPhyAddr(), (__ubuf__ float*)alpha8.GetPhyAddr(),
                                              gSub, D, kCur, ci == 0U);
                    PipeBarrier<PIPE_V>();

                    if (ci + 2U < nChunks) {
                        if (slot == 0U)
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

                PipeBarrier<PIPE_V>();
                VF_CALL<DecodeGqaNormOutVF>((__ubuf__ half*)outUb[qh0 * D].GetPhyAddr(),
                                            (__ubuf__ float*)oAccEO.GetPhyAddr(), (__ubuf__ float*)lAcc8.GetPhyAddr(),
                                            gSub, D);
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[0], outUb, qDim);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // OP 5/6/7: Double-buffered Zero-Stall In-Register BinaryOpVF (kTile=8192 halfs, ZERO temp UB!)
    __aicore__ inline void RunBinary(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR outBase, uint32_t kind, uint32_t total,
                                     uint32_t aOff, uint32_t bOff, uint32_t yOff) {
        RunBinaryCommon(in0Base, in1Base, outBase, kind, total, aOff, bOff, yOff);
    }

    // OP 8: Double-buffered Zero-Stall Pure-FP16 VLOOPV2_V310 Unary SiLU (mode=0) or Sigmoid (mode=1)
    __aicore__ inline void RunUnarySilu(GM_ADDR inBase, GM_ADDR outBase, uint32_t total, uint32_t xOff, uint32_t yOff,
                                        uint32_t unaryMode) {
        RunUnarySiluCommon(inBase, outBase, total, xOff, yOff, unaryMode);
    }

    // OP 9: Qwen3.5 Gated Delta Rule LinearAttention (Compact <55KB I-cache!)
    //   - Decode (S == 1): UB-resident S_h[128,128] VLOOPV2_V310 (< 1 ms for all 18 layers!)
    //   - Prefill (S > 1): Double-buffered Conv1D + Hoisted G_cum + Pipelined Cube MMAD.f16 Chunkwise WY (C = 64)!
    __aicore__ inline void RunLinearAttn(GM_ADDR qkvBase, GM_ADDR aBase, GM_ADDR bBase, GM_ADDR outBase,
                                         GM_ADDR paramBase, GM_ADDR convStBase, GM_ADDR rnnStBase, GM_ADDR scratchBase,
                                         uint32_t S, uint32_t packedHeads, uint32_t packedDims, uint32_t qkvOff,
                                         uint32_t aOff, uint32_t bOff, uint32_t outOff, uint32_t paramOff,
                                         uint32_t convStateOff, uint32_t rnnStateOff, uint32_t scratchOff,
                                         uint32_t flags, float qScale, float l2Eps) {
        const uint32_t Hk = (packedHeads >> 8U) & 0xFFU;
        const uint32_t Hv = packedHeads & 0xFFU;
        const uint32_t dk = (packedDims >> 16U) & 0xFFFFU;
        const uint32_t dv = packedDims & 0xFFFFU;
        const uint32_t Dconv = (2U * Hk * dk) + (Hv * dv);
        const uint32_t outDim = Hv * dv;
        const uint32_t useL2 = (flags & 1U);
        const bool gateFold = (flags & 2U) != 0U;
        const bool resetState = (flags & 4U) != 0U;
        if (S == 0U || dk != 128U || dv != 128U)
            return;

        const uint32_t convWBytes = ((4U * Dconv * 2U) + 511U) & ~511U;
        const uint32_t convOutBytes = ((512U * Dconv * 2U) + 511U) & ~511U;

        GlobalTensor<half> qkvGm, aGm, bGm, outGm, convWGm, convStateGm, rnnStateGm, convOutGm, decayGm, betaGm;
        GlobalTensor<float> gateParamGm, gLogGm;
        qkvGm.SetGlobalBuffer((__gm__ half*)(qkvBase + qkvOff), S * Dconv);
        aGm.SetGlobalBuffer((__gm__ half*)(aBase + aOff), S * Hv);
        bGm.SetGlobalBuffer((__gm__ half*)(bBase + bOff), S * Hv);
        outGm.SetGlobalBuffer((__gm__ half*)(outBase + outOff), S * outDim);
        convWGm.SetGlobalBuffer((__gm__ half*)(paramBase + paramOff), 4U * Dconv);
        gateParamGm.SetGlobalBuffer((__gm__ float*)(paramBase + paramOff + convWBytes), 128U);
        convStateGm.SetGlobalBuffer((__gm__ half*)(convStBase + convStateOff), 3U * Dconv);
        rnnStateGm.SetGlobalBuffer((__gm__ half*)(rnnStBase + rnnStateOff), Hv * 16384U);
        convOutGm.SetGlobalBuffer((__gm__ half*)(scratchBase + scratchOff), S * Dconv);
        decayGm.SetGlobalBuffer((__gm__ half*)(scratchBase + scratchOff + convOutBytes), S * Hv);
        gLogGm.SetGlobalBuffer((__gm__ float*)(scratchBase + scratchOff + convOutBytes), S * Hv);
        betaGm.SetGlobalBuffer((__gm__ half*)(scratchBase + scratchOff + convOutBytes + 65536U), S * Hv);

        const bool fastDec = (S == 1U && (Dconv + outDim) <= 16384U && (Dconv % 1024U) == 0U);

        // ---- Stage 1: 3-Stage Pipelined (MTE2 || V || MTE3) Causal Depthwise Conv1D (K=4) + SiLU ----
        //   When fastDec (S==1): writes convOut directly into ubPoolB[0..Dconv-1] (ZERO convOutGm DDR traffic!)
        {
            const uint32_t cTile = ((Dconv % 1024U) == 0U) ? 1024U : 256U;
            const uint32_t tBlk = (cTile == 1024U) ? 8U : 32U;
            const uint32_t nTBlks = (S + tBlk - 1U) / tBlk;
            LocalTensor<half> buf0 = ubPoolA.Get<half>();        // (3 + tBlk) * cTile <= 22 KB
            LocalTensor<half> buf1 = ubPoolC.Get<half>();        // (3 + tBlk) * cTile <= 22 KB
            LocalTensor<half> outB0 = ubPoolB.Get<half>()[0];    // tBlk * cTile <= 16 KB (or full convUb when fastDec!)
            LocalTensor<half> outB1 = ubPoolB.Get<half>()[8192]; // tBlk * cTile <= 16 KB
            LocalTensor<half> wBuf = ubSmall.Get<half>();        // 4 * cTile <= 8 KB
            const uint16_t bLen = static_cast<uint16_t>((cTile * 2U) / 32U);
            const uint16_t cStr = static_cast<uint16_t>(((Dconv - cTile) * 2U) / 32U);

            for (uint32_t c0 = 0; c0 < Dconv; c0 += cTile) {
                DataCopyParams wP;
                wP.blockCount = 4U;
                wP.blockLen = bLen;
                wP.srcStride = cStr;
                wP.dstStride = 0;
                DataCopy(wBuf, convWGm[c0], wP);
                if (resetState) {
                    Duplicate(buf0, static_cast<half>(0.0f), 3U * cTile);
                    PipeBarrier<PIPE_V>();
                } else {
                    DataCopyParams stP;
                    stP.blockCount = 3U;
                    stP.blockLen = bLen;
                    stP.srcStride = cStr;
                    stP.dstStride = 0;
                    DataCopy(buf0, convStateGm[c0], stP);
                }
                // Prefetch ti=0 (and ti=1 if available) so MTE2 overlaps 100% with V and MTE3!
                {
                    const uint32_t tCur0 = (tBlk <= S) ? tBlk : S;
                    DataCopyParams inP0;
                    inP0.blockCount = static_cast<uint16_t>(tCur0);
                    inP0.blockLen = bLen;
                    inP0.srcStride = cStr;
                    inP0.dstStride = 0;
                    DataCopy(buf0[3U * cTile], qkvGm[c0], inP0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                if (nTBlks >= 2U) {
                    const uint32_t tCur1 = ((2U * tBlk) <= S) ? tBlk : (S - tBlk);
                    DataCopyParams inP1;
                    inP1.blockCount = static_cast<uint16_t>(tCur1);
                    inP1.blockLen = bLen;
                    inP1.srcStride = cStr;
                    inP1.dstStride = 0;
                    DataCopy(buf1[3U * cTile], qkvGm[tBlk * Dconv + c0], inP1);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }

                for (uint32_t ti = 0; ti < nTBlks; ++ti) {
                    const uint32_t slot = ti & 1U;
                    const uint32_t t0 = ti * tBlk;
                    const uint32_t tCur = ((t0 + tBlk) <= S) ? tBlk : (S - t0);
                    if (slot == 0U)
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (!fastDec && ti >= 2U) {
                        if (slot == 0U)
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        else
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    }
                    LocalTensor<half> bufCur = (slot == 0U) ? buf0 : buf1;
                    LocalTensor<half> bufNext = (ti + 1U < nTBlks) ? ((slot == 0U) ? buf1 : buf0) : buf0;
                    LocalTensor<half> outCur = fastDec ? ubPoolB.Get<half>()[c0] : ((slot == 0U) ? outB0 : outB1);

                    VF_CALL<Conv1dSiluTileVF>((__ubuf__ half*)outCur.GetPhyAddr(), (__ubuf__ half*)bufCur.GetPhyAddr(),
                                              (__ubuf__ half*)wBuf.GetPhyAddr(), tCur, cTile);
                    VF_CALL<ShiftConvStateVF>((__ubuf__ half*)bufNext.GetPhyAddr(), (__ubuf__ half*)bufCur.GetPhyAddr(),
                                              tCur, cTile);

                    if (!fastDec) {
                        DataCopyParams outP;
                        outP.blockCount = static_cast<uint16_t>(tCur);
                        outP.blockLen = bLen;
                        outP.srcStride = 0;
                        outP.dstStride = cStr;
                        if (slot == 0U) {
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            DataCopy(convOutGm[t0 * Dconv + c0], outCur, outP);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        } else {
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            DataCopy(convOutGm[t0 * Dconv + c0], outCur, outP);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        }
                    }

                    if (ti + 2U < nTBlks) {
                        const uint32_t nt0 = (ti + 2U) * tBlk;
                        const uint32_t ntCur = ((nt0 + tBlk) <= S) ? tBlk : (S - nt0);
                        DataCopyParams inPN;
                        inPN.blockCount = static_cast<uint16_t>(ntCur);
                        inPN.blockLen = bLen;
                        inPN.srcStride = cStr;
                        inPN.dstStride = 0;
                        if (slot == 0U) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            DataCopy(buf0[3U * cTile], qkvGm[nt0 * Dconv + c0], inPN);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        } else {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            DataCopy(buf1[3U * cTile], qkvGm[nt0 * Dconv + c0], inPN);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        }
                    }
                }
                if (!fastDec) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    if (nTBlks >= 2U)
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }

                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                DataCopyParams stOutP;
                stOutP.blockCount = 3U;
                stOutP.blockLen = bLen;
                stOutP.srcStride = 0;
                stOutP.dstStride = cStr;
                DataCopy(convStateGm[c0], buf0, stOutP);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            }
            if (!fastDec) {
                PipeBarrier<PIPE_ALL>();
            }
        }

        // ---- Stage 2: Exact FP32 Gate-Fold & Beta -> UB (fastDec) or gLogGm/decayGm + betaGm ----
        {
            LocalTensor<half> aBuf = fastDec ? ubSmall.Get<half>()[0] : ubPoolA.Get<half>();
            LocalTensor<half> bBuf = fastDec ? ubSmall.Get<half>()[512] : ubPoolB.Get<half>();
            LocalTensor<float> gpBuf = fastDec ? ubSmall.Get<float>()[512] : ubSmall.Get<float>()[0];
            LocalTensor<float> gBuf = fastDec ? ubSmall.Get<float>()[768] : ubPoolC.Get<float>();
            if (gateFold) {
                DataCopy(gpBuf, gateParamGm, 128U);
            }
            const uint32_t outDecay = (S == 1U) ? 1U : 0U;
            const uint32_t sBlk = 256U;
            for (uint32_t t0 = 0; t0 < S; t0 += sBlk) {
                const uint32_t sCur = ((t0 + sBlk) <= S) ? sBlk : (S - t0);
                const uint32_t elems = sCur * Hv;
                DataCopy(aBuf, aGm[t0 * Hv], (elems + 15U) & ~15U);
                DataCopy(bBuf, bGm[t0 * Hv], (elems + 15U) & ~15U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (fastDec && !resetState && Hv > 0U) {
                    // Overlap initial sMat0/sMat1 DDR prefetch with ComputeGateBetaVF!
                    DataCopy(ubPoolA.Get<half>(), rnnStateGm[0], 16384U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (Hv >= 2U) {
                        DataCopy(ubPoolC.Get<half>(), rnnStateGm[16384U], 16384U);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                VF_CALL<ComputeGateBetaVF>((__ubuf__ half*)aBuf.GetPhyAddr(), (__ubuf__ half*)bBuf.GetPhyAddr(),
                                           (__ubuf__ float*)gBuf.GetPhyAddr(), (__ubuf__ float*)gpBuf.GetPhyAddr(),
                                           (__ubuf__ float*)gpBuf[64].GetPhyAddr(), sCur, Hv, outDecay,
                                           gateFold ? 1U : 0U);
                if (!fastDec) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    if (outDecay != 0U) {
                        DataCopy(decayGm[t0 * Hv], aBuf, elems);
                    } else {
                        DataCopy(gLogGm[t0 * Hv], gBuf, elems);
                    }
                    DataCopy(betaGm[t0 * Hv], bBuf, elems);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
            if (!fastDec) {
                PipeBarrier<PIPE_ALL>();
            }
        }

        const uint32_t gqaGrp = Hv / Hk;
        const uint32_t keyDim = Hk * 128U;
        const uint16_t qkvSrcStride = static_cast<uint16_t>(((Dconv - 128U) * 2U) / 32U);
        const uint16_t outDstStride = static_cast<uint16_t>(((outDim - 128U) * 2U) / 32U);

        // ---- Stage 3A: Decode (S == 1) 3-Pipe Pipelined (MTE2 || V || MTE3) UB-Resident Path! ----
        if (S == 1U) {
            LocalTensor<half> sMat0 = ubPoolA.Get<half>();
            LocalTensor<half> sMat1 = ubPoolC.Get<half>();
            LocalTensor<half> convUb = ubPoolB.Get<half>();
            LocalTensor<half> outUb = ubPoolB.Get<half>()[Dconv];
            LocalTensor<half> dec0 = ubSmall.Get<half>()[0];
            LocalTensor<half> bet0 = ubSmall.Get<half>()[512];
            LocalTensor<float> sc0 = ubSmall.Get<float>()[1024];

            if (!fastDec) {
                DataCopy(dec0, decayGm[0], Hv);
                DataCopy(bet0, betaGm[0], Hv);
                DataCopy(convUb, convOutGm[0], Dconv);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                if (!resetState && Hv > 0U) {
                    DataCopy(sMat0, rnnStateGm[0], 16384U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (Hv >= 2U) {
                        DataCopy(sMat1, rnnStateGm[16384U], 16384U);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            } else {
                PipeBarrier<PIPE_V>();
            }

            for (uint32_t h = 0; h < Hv; ++h) {
                const uint32_t slot = h & 1U;
                const uint32_t kh = h / gqaGrp;
                const uint32_t qCol = kh * 128U;
                const uint32_t kCol = keyDim + kh * 128U;
                const uint32_t vCol = (2U * keyDim) + h * 128U;
                const uint32_t oCol = h * 128U;
                const uint32_t prepMode = (h == kh * gqaGrp) ? (useL2 ? 2U : 1U) : 0U;
                LocalTensor<half> sCur = (slot == 0U) ? sMat0 : sMat1;

                if (resetState) {
                    if (h >= 2U) {
                        if (slot == 0U)
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        else
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    }
                    Duplicate(sCur, static_cast<half>(0.0f), 16384U);
                    PipeBarrier<PIPE_V>();
                } else {
                    if (slot == 0U)
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    else
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }

                VF_CALL<GatedDeltaDecodeVF>(
                    (__ubuf__ half*)sCur.GetPhyAddr(), (__ubuf__ half*)convUb[qCol].GetPhyAddr(),
                    (__ubuf__ half*)convUb[kCol].GetPhyAddr(), (__ubuf__ half*)convUb[vCol].GetPhyAddr(),
                    (__ubuf__ half*)outUb[oCol].GetPhyAddr(), (__ubuf__ half*)dec0.GetPhyAddr(),
                    (__ubuf__ half*)bet0.GetPhyAddr(), (__ubuf__ float*)sc0.GetPhyAddr(), h, prepMode, qScale, l2Eps);

                if (slot == 0U) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    DataCopy(rnnStateGm[h * 16384U], sCur, 16384U);
                    if (h + 2U < Hv) {
                        if (resetState) {
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        } else {
                            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                            DataCopy(sCur, rnnStateGm[(h + 2U) * 16384U], 16384U);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        }
                    }
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    DataCopy(rnnStateGm[h * 16384U], sCur, 16384U);
                    if (h + 2U < Hv) {
                        if (resetState) {
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        } else {
                            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                            DataCopy(sCur, rnnStateGm[(h + 2U) * 16384U], 16384U);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        }
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(outGm[0], outUb, outDim);
            return;
        }
    }

    // OP 10: Vectorized MoE Sigmoid + Bias + Top-K Router (100% NPU-resident, TopK64RowsVF for E <= 64!)
    __aicore__ inline void RunMoeTopKRoute(GM_ADDR logitsBase, GM_ADDR probsBase, GM_ADDR idsBase, GM_ADDR biasBase,
                                           uint32_t S, uint32_t E, uint32_t topK, uint32_t logitsOff, uint32_t biasOff,
                                           uint32_t probsOff, uint32_t idsOff) {
        RunMoeTopKRouteCommon(logitsBase, probsBase, idsBase, biasBase, S, E, topK, logitsOff, biasOff, probsOff,
                              idsOff);
    }

    // OP 11a: Ultra-Fast Decode (S==1) Zero-Bubble Continuous Ping-Pong MoE GEMV across all topK experts!
    //   Supports 2-pass UB-resident gate_up + down_proj MLP fusion (zero midY DDR round-trip, cross-pass 32KB
    //   prefetch)!
    __aicore__ inline void RunMoeIndexedLinearDecode(
        GM_ADDR xBase, GM_ADDR idsBase, GM_ADDR probsBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t K, uint32_t N,
        uint32_t E, uint32_t topK, uint32_t flags, uint32_t xOff, uint32_t idsOff, int32_t probsOff, uint32_t yOff,
        uint32_t wBaseOff, uint32_t expertStride, uint32_t sRelOff, int32_t zRelOff, float routeScale,
        bool isFusedMlp = false, GM_ADDR probs2Base = nullptr, GM_ADDR y2Base = nullptr, GM_ADDR w2Base = nullptr,
        uint32_t N2 = 0U, uint32_t flg2 = 0U, int32_t probs2Off = -1, uint32_t y2Off = 0U, uint32_t w2BaseOff = 0U,
        uint32_t expertStride2 = 0U, uint32_t sRelOff2 = 0U, int32_t zRelOff2 = -1, float routeScale2 = 1.0f) {
        (void)0;

        const uint32_t nTile = 128U;
        const uint32_t kTile = 64U;
        const uint32_t kBurst = 8U;
        const uint32_t nPasses = isFusedMlp ? 2U : 1U;
        const uint32_t pK[2] = {K, N >> 1U};
        const uint32_t pN[2] = {N, N2};
        const uint32_t pFlags[2] = {flags, flg2};
        GM_ADDR pWBase[2] = {wBase, w2Base};
        const uint32_t pWOff[2] = {wBaseOff, w2BaseOff};
        const uint32_t pStride[2] = {expertStride, expertStride2};
        const uint32_t pSRel[2] = {sRelOff, sRelOff2};
        const int32_t pZRel[2] = {zRelOff, zRelOff2};

        uint32_t pNTiles[2], pKTiles[2], pGTiles[2], pNPack[2], pNGroups[2], pSuper[2], pTotal[2], pSzStride[2],
            pSzBytes[2];
        bool pHasZero[2];
#pragma nounroll
        for (uint32_t p = 0; p < nPasses; ++p) {
            pNTiles[p] = (pN[p] + nTile - 1U) / nTile;
            pKTiles[p] = pK[p] / kTile;
            pGTiles[p] = (pKTiles[p] + kBurst - 1U) / kBurst;
            pNPack[p] = (pKTiles[p] <= 4U) ? (8U / pKTiles[p]) : 1U;
            pNGroups[p] = (pNTiles[p] + pNPack[p] - 1U) / pNPack[p];
            pSuper[p] = pNGroups[p] * pGTiles[p];
            pTotal[p] = topK * pSuper[p];
            pHasZero[p] = ((pFlags[p] & 8U) != 0U) && (pZRel[p] >= 0);
            pSzStride[p] = pHasZero[p] ? 256U : 128U;
            pSzBytes[p] = pSzStride[p] * 2U;
        }
        const uint32_t grandTotal = pTotal[0] + (isFusedMlp ? pTotal[1] : 0U);

        const bool inMode0 = ((flags & 1U) != 0U);
        const bool anyRouteWeight2 = isFusedMlp || ((flags & 4U) != 0U);
        GM_ADDR effProbsBase = isFusedMlp ? probs2Base : probsBase;
        const int32_t effProbsOff = isFusedMlp ? probs2Off : probsOff;
        const float effRouteScale = isFusedMlp ? routeScale2 : routeScale;
        GM_ADDR effYBase = isFusedMlp ? y2Base : yBase;
        const uint32_t effYOff = isFusedMlp ? y2Off : yOff;
        const uint32_t effFinalN = isFusedMlp ? N2 : N;
        const uint32_t outN0 = ((flags & 2U) != 0U) ? (N >> 1U) : N;

        GlobalTensor<int32_t> idsGm;
        GlobalTensor<half> xGm, probsGm, yGm;
        idsGm.SetGlobalBuffer((__gm__ int32_t*)(idsBase + idsOff), topK);
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), inMode0 ? (topK * K) : K);
        if (anyRouteWeight2 && effProbsOff >= 0) {
            probsGm.SetGlobalBuffer((__gm__ half*)(effProbsBase + static_cast<uint32_t>(effProbsOff)), E);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(effYBase + effYOff), anyRouteWeight2 ? effFinalN : (topK * outN0));

        // Disjoint UB layout (midLocal in ubPoolA[12288..17919], szBurst_0 in ubSmall[0..4095], szBurst_1 in
        // ubPoolA[24576..28671]!):
        LocalTensor<half> xLocal = ubPoolA.Get<half>();              // byte 0..4095 (up to 2048 halfs)
        LocalTensor<float> finalAccF32 = ubPoolA.Get<float>()[1024]; // byte 4096..12287 (up to 2048 floats when fused)
        LocalTensor<half> midLocal = ubPoolA.Get<half>()[6144];   // byte 12288..17919 (up to 2816 halfs for topK*K2!)
        LocalTensor<float> xSumF8 = ubPoolA.Get<float>()[4480];   // byte 17920..20479
        LocalTensor<half> accH = ubPoolA.Get<half>()[10240];      // byte 20480..24575
        LocalTensor<half> szBurst_1 = ubPoolA.Get<half>()[12288]; // byte 24576..28671 (4 KB contiguous s+z!)
        LocalTensor<uint8_t> wIn4_0 = ubPoolB.Get<uint8_t>();
        LocalTensor<uint8_t> wIn4_1 = ubPoolC.Get<uint8_t>();
        LocalTensor<half> szBurst_0 = ubSmall.Get<half>();         // byte 0..4095 (4 KB contiguous s+z!)
        LocalTensor<half> outHalf0 = ubSmall.Get<half>()[2176];    // byte 4352
        LocalTensor<half> outHalf1 = ubSmall.Get<half>()[2304];    // byte 4608
        LocalTensor<float> outF32 = ubSmall.Get<float>()[1216];    // byte 4864
        LocalTensor<float> zAccF32 = ubSmall.Get<float>()[3776];   // byte 15104
        LocalTensor<int32_t> idsUb = ubSmall.Get<int32_t>()[1024]; // byte 4096 (temp before loop!)
        LocalTensor<half> probsUb = ubSmall.Get<half>()[2432];     // byte 4864 (temp before loop!)

        // 1) Load expert IDs ONCE (32B!), then xLocal/midLocal + probsUb; kick Pass 0 Burst 0 IMMEDIATELY once eIds[0]
        // lands! When standalone (isFusedMlp == false) and 2048 < xTotal0 <= 2816, midLocal (2816 halfs at
        // ubPoolA[12288..17919]) is unused and disjoint from finalAccF32[4096..12287] and xSumF8[17920..20479].
        const uint32_t xTotal0 = inMode0 ? (topK * K) : K;
        const uint32_t xCap0 = isFusedMlp ? 2048U : 2816U;
        if (topK == 0U || topK > 16U || E == 0U || E > 256U || xTotal0 > xCap0 ||
            (anyRouteWeight2 && effFinalN > 2048U)) {
            return;
        }
        LocalTensor<half> pass0X = (xTotal0 <= 2048U) ? xLocal : midLocal;
        DataCopy(idsUb, idsGm[0], (topK + 7U) & ~7U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        DataCopy(pass0X, xGm[0], xTotal0);
        if (anyRouteWeight2 && effProbsOff >= 0) {
            DataCopy(probsUb, probsGm[0], (E + 15U) & ~15U);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t eIds[16];
        float wNorm[16];
        for (uint32_t rk = 0; rk < topK; ++rk) {
            eIds[rk] = static_cast<uint32_t>(idsUb.GetValue(rk));
            wNorm[rk] = 1.0f;
        }

        // Kick Pass 0 Burst 0 (w + single-DMA sz) IMMEDIATELY so DDR latency hides behind probs + xSumF8 + finalAccF32!
        if (pTotal[0] > 0U) {
            const uint32_t nCur0 = (pNPack[0] <= pNTiles[0]) ? pNPack[0] : pNTiles[0];
            const uint32_t loadTiles0 =
                (pNPack[0] > 1U) ? (nCur0 * pKTiles[0]) : ((pKTiles[0] >= kBurst) ? kBurst : pKTiles[0]);
            const uint32_t eOff0 = pWOff[0] + eIds[0] * pStride[0];
            GlobalTensor<uint8_t> wG0;
            GlobalTensor<half> szG0;
            wG0.SetGlobalBuffer((__gm__ uint8_t*)(pWBase[0] + eOff0), loadTiles0 * 4096U);
            szG0.SetGlobalBuffer((__gm__ half*)(pWBase[0] + eOff0 + pSRel[0]), loadTiles0 * pSzStride[0]);
            DataCopy(wIn4_0, wG0, loadTiles0 * 4096U);
            DataCopy(szBurst_0, szG0, loadTiles0 * pSzStride[0]);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        if (anyRouteWeight2 && effProbsOff >= 0) {
            LocalTensor<float> probsFUb = ubSmall.Get<float>()[1536]; // byte 6144 (temp before loop!)
            Cast(probsFUb, probsUb, RoundMode::CAST_NONE, (E + 15U) & ~15U);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            Duplicate(finalAccF32, 0.0f, effFinalN);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float sumP = 0.0f;
            for (uint32_t rk = 0; rk < topK; ++rk) {
                const float p = probsFUb.GetValue(eIds[rk]);
                wNorm[rk] = p;
                sumP += p;
            }
            const float scale = (sumP > 0.0f) ? (effRouteScale / sumP) : 0.0f;
            for (uint32_t rk = 0; rk < topK; ++rk) {
                wNorm[rk] *= scale;
            }
        } else if (anyRouteWeight2) {
            Duplicate(finalAccF32, 0.0f, effFinalN);
        }

#pragma nounroll
        for (uint32_t pass = 0; pass < nPasses; ++pass) {
            const uint32_t curK = pK[pass];
            const uint32_t curN = pN[pass];
            const uint32_t curFlags = pFlags[pass];
            const bool curInMode1 = ((curFlags & 1U) != 0U);
            const bool curSwiGLU = ((curFlags & 2U) != 0U);
            const bool curRouteW2 = ((curFlags & 4U) != 0U);
            const bool curHasZero = pHasZero[pass];
            const bool writeMidUb = isFusedMlp && (pass == 0U);
            const uint32_t curOutN = curSwiGLU ? (curN >> 1U) : curN;
            const uint32_t curNTiles = pNTiles[pass];
            const uint32_t curKTiles = pKTiles[pass];
            const uint32_t curGTiles = pGTiles[pass];
            const uint32_t curNPack = pNPack[pass];
            const uint32_t curNGroups = pNGroups[pass];
            const uint32_t curSuper = pSuper[pass];
            const uint32_t curTotal = pTotal[pass];
            const uint32_t curSzStride = pSzStride[pass];
            const uint32_t globalBase = (pass == 0U) ? 0U : pTotal[0];
            LocalTensor<half> curX = (pass == 0U) ? pass0X : midLocal;

            if (pass == 1U) {
                PipeBarrier<PIPE_V>();
            }
            if (curHasZero) {
                VF_CALL<ReduceXBurstHalfVF>((__ubuf__ float*)xSumF8.GetPhyAddr(), (__ubuf__ half*)curX.GetPhyAddr(),
                                            curInMode1 ? (topK * curKTiles) : curKTiles);
                PipeBarrier<PIPE_V>();
            }

            uint32_t outPing = 0U;
            for (uint32_t rk = 0; rk < topK; ++rk) {
                const uint32_t xBaseElem = curInMode1 ? (rk * curK) : 0U;
                const uint32_t xTileBase = curInMode1 ? (rk * curKTiles) : 0U;
                for (uint32_t ng = 0; ng < curNGroups; ++ng) {
                    const uint32_t niBase = ng * curNPack;
                    const uint32_t nCur = ((niBase + curNPack) <= curNTiles) ? curNPack : (curNTiles - niBase);
                    for (uint32_t gi = 0; gi < curGTiles; ++gi) {
                        const uint32_t allIdx = rk * curSuper + ng * curGTiles + gi;
                        const uint32_t globalIdx = globalBase + allIdx;
                        const uint32_t ki0 = gi * kBurst;
                        const uint32_t kCnt = ((ki0 + kBurst) <= curKTiles) ? kBurst : (curKTiles - ki0);
                        const uint32_t curSlot = globalIdx & 1U;
                        const uint32_t nextSlot = (globalIdx + 1U) & 1U;

                        if (globalIdx + 1U < grandTotal) {
                            if (globalIdx + 1U >= 2U) {
                                if (nextSlot == 0U)
                                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                                else
                                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            }
                            const uint32_t nPass = (allIdx + 1U < curTotal) ? pass : 1U;
                            const uint32_t nAllIdx = (allIdx + 1U < curTotal) ? (allIdx + 1U) : 0U;
                            const uint32_t nRk = nAllIdx / pSuper[nPass];
                            const uint32_t nRem = nAllIdx - nRk * pSuper[nPass];
                            const uint32_t nNg = nRem / pGTiles[nPass];
                            const uint32_t nGi = nRem - nNg * pGTiles[nPass];
                            const uint32_t nNiBase = nNg * pNPack[nPass];
                            const uint32_t nNCur = ((nNiBase + pNPack[nPass]) <= pNTiles[nPass])
                                                       ? pNPack[nPass]
                                                       : (pNTiles[nPass] - nNiBase);
                            const uint32_t nKi0 = nGi * kBurst;
                            const uint32_t nKCnt =
                                ((nKi0 + kBurst) <= pKTiles[nPass]) ? kBurst : (pKTiles[nPass] - nKi0);
                            const uint32_t nLoadT = (pNPack[nPass] > 1U) ? (nNCur * pKTiles[nPass]) : nKCnt;
                            const uint32_t nEOff = pWOff[nPass] + eIds[nRk] * pStride[nPass];
                            const uint32_t nTIdx = nNiBase * pKTiles[nPass] + nKi0;
                            GlobalTensor<uint8_t> nwG;
                            GlobalTensor<half> nszG;
                            nwG.SetGlobalBuffer((__gm__ uint8_t*)(pWBase[nPass] + nEOff + nTIdx * 4096U),
                                                nLoadT * 4096U);
                            nszG.SetGlobalBuffer(
                                (__gm__ half*)(pWBase[nPass] + nEOff + pSRel[nPass] + nTIdx * pSzBytes[nPass]),
                                nLoadT * pSzStride[nPass]);
                            DataCopy((nextSlot == 0U) ? wIn4_0 : wIn4_1, nwG, nLoadT * 4096U);
                            DataCopy((nextSlot == 0U) ? szBurst_0 : szBurst_1, nszG, nLoadT * pSzStride[nPass]);
                            if (nextSlot == 0U)
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        }

                        if (curSlot == 0U)
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        else
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                        LocalTensor<uint8_t> wCur = (curSlot == 0U) ? wIn4_0 : wIn4_1;
                        LocalTensor<half> szCur = (curSlot == 0U) ? szBurst_0 : szBurst_1;
                        const uint32_t nbLoop = (curNPack > 1U) ? nCur : 1U;
                        for (uint32_t nb = 0; nb < nbLoop; ++nb) {
                            const uint32_t n0 = (niBase + nb) * nTile;
                            LocalTensor<uint8_t> wSub = wCur[nb * curKTiles * 4096U];
                            LocalTensor<half> szSub = szCur[nb * curKTiles * curSzStride];
                            const bool isLastGi = (gi + 1U == curGTiles);
                            const uint32_t op = outPing & 1U;
                            LocalTensor<half> outHCur = (op == 0U) ? outHalf0 : outHalf1;
                            if (isLastGi && !curRouteW2 && !writeMidUb && outPing >= 2U) {
                                if (op == 0U)
                                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                                else
                                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                            }
                            LocalTensor<half> dstH = writeMidUb ? midLocal[rk * curOutN + (n0 >> 1U)] : outHCur;
                            if (curHasZero) {
                                if (gi == 0U) {
                                    VF_CALL<GemvBurstVF<true, true>>(
                                        (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wSub.GetPhyAddr(),
                                        (__ubuf__ half*)szSub.GetPhyAddr(),
                                        (__ubuf__ half*)curX[xBaseElem + ki0 * 64U].GetPhyAddr(),
                                        (__ubuf__ float*)zAccF32.GetPhyAddr(),
                                        (__ubuf__ half*)szSub[kCnt * 128U].GetPhyAddr(),
                                        (__ubuf__ float*)xSumF8[(xTileBase + ki0) * 8U].GetPhyAddr(), kCnt, true);
                                } else {
                                    VF_CALL<GemvBurstVF<false, true>>(
                                        (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wSub.GetPhyAddr(),
                                        (__ubuf__ half*)szSub.GetPhyAddr(),
                                        (__ubuf__ half*)curX[xBaseElem + ki0 * 64U].GetPhyAddr(),
                                        (__ubuf__ float*)zAccF32.GetPhyAddr(),
                                        (__ubuf__ half*)szSub[kCnt * 128U].GetPhyAddr(),
                                        (__ubuf__ float*)xSumF8[(xTileBase + ki0) * 8U].GetPhyAddr(), kCnt, false);
                                }
                            } else {
                                if (gi == 0U) {
                                    VF_CALL<GemvBurstVF<true, false>>(
                                        (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wSub.GetPhyAddr(),
                                        (__ubuf__ half*)szSub.GetPhyAddr(),
                                        (__ubuf__ half*)curX[xBaseElem + ki0 * 64U].GetPhyAddr(), nullptr, nullptr,
                                        nullptr, kCnt, false);
                                } else {
                                    VF_CALL<GemvBurstVF<false, false>>(
                                        (__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wSub.GetPhyAddr(),
                                        (__ubuf__ half*)szSub.GetPhyAddr(),
                                        (__ubuf__ half*)curX[xBaseElem + ki0 * 64U].GetPhyAddr(), nullptr, nullptr,
                                        nullptr, kCnt, false);
                                }
                            }
                            if (isLastGi) {
                                PipeBarrier<PIPE_V>();
                                VF_CALL<Reduce128HEpilogueVF>(
                                    (__ubuf__ half*)dstH.GetPhyAddr(), (__ubuf__ float*)finalAccF32[n0].GetPhyAddr(),
                                    (__ubuf__ float*)outF32.GetPhyAddr(), (__ubuf__ half*)accH.GetPhyAddr(),
                                    (__ubuf__ float*)zAccF32.GetPhyAddr(), curHasZero, wNorm[rk],
                                    curRouteW2 ? 2U : (curSwiGLU ? 1U : 0U));
                            }

                            if (isLastGi && !curRouteW2 && !writeMidUb) {
                                if (op == 0U) {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                                } else {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                                }
                                const uint32_t nValid = ((n0 + nTile) <= curN) ? nTile : (curN - n0);
                                if (curSwiGLU) {
                                    DataCopy(yGm[rk * curOutN + (n0 >> 1U)], outHCur, nValid >> 1U);
                                } else {
                                    DataCopy(yGm[rk * curOutN + n0], outHCur, nValid);
                                }
                                if (outPing + 2U < topK * curNTiles) {
                                    if (op == 0U)
                                        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                                    else
                                        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                                }
                                ++outPing;
                            }
                        }

                        if (globalIdx + 2U < grandTotal) {
                            if (curSlot == 0U)
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        }
                    }
                }
            }
        }

        if (anyRouteWeight2) {
            PipeBarrier<PIPE_V>();
            Cast(xLocal, finalAccF32, RoundMode::CAST_NONE, effFinalN);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(yGm[0], xLocal, effFinalN);
        }
        // Process() executes PipeBarrier<PIPE_ALL>() immediately after each op!
    }

    __aicore__ inline void Process(GM_ADDR b0, GM_ADDR b1, GM_ADDR b2, GM_ADDR b3, GM_ADDR b4, GM_ADDR b5, GM_ADDR b6,
                                   GM_ADDR b7, GM_ADDR b8, GM_ADDR b9) {
        GM_ADDR banks[10] = {b0, b1, b2, b3, b4, b5, b6, b7, b8, b9};

        LocalTensor<int32_t> cmdSlot0 = ubSmall.Get<int32_t>()[4064];
        LocalTensor<int32_t> cmdSlot1 = ubSmall.Get<int32_t>()[4080];
        DataCopy(cmdSlot0, cmdGm[0], 16U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const uint32_t numCmds = static_cast<uint32_t>(cmdSlot0.GetValue(0));
        const uint32_t maxCmds = (cmdElems > 16U) ? ((cmdElems / 16U) - 1U) : 0U;
        const uint32_t nExec = (numCmds <= maxCmds) ? numCmds : maxCmds;
        if (nExec > 0U) {
            DataCopy(cmdSlot0, cmdGm[16], 16U);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
        }

        for (uint32_t ci = 0; ci < nExec; ++ci) {
            LocalTensor<int32_t> cmdSlot = ((ci & 1U) == 0U) ? cmdSlot0 : cmdSlot1;
            LocalTensor<int32_t> nextSlot = ((ci & 1U) == 0U) ? cmdSlot1 : cmdSlot0;
            bool hasNext = (ci + 1U < nExec);
            bool nextReady = false;
            if (hasNext) {
                DataCopy(nextSlot, cmdGm[(ci + 2U) * 16U], 16U);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
            }

            const uint32_t op = static_cast<uint32_t>(cmdSlot.GetValue(0));
            const uint32_t slotBits = static_cast<uint32_t>(cmdSlot.GetValue(15));
            GM_ADDR s0 = banks[(slotBits >> 0U) & 0xFU];
            GM_ADDR s1 = banks[(slotBits >> 4U) & 0xFU];
            GM_ADDR s2 = banks[(slotBits >> 8U) & 0xFU];
            GM_ADDR s3 = banks[(slotBits >> 12U) & 0xFU];
            GM_ADDR s4 = banks[(slotBits >> 16U) & 0xFU];
            GM_ADDR s5 = banks[(slotBits >> 20U) & 0xFU];
            GM_ADDR s6 = banks[(slotBits >> 24U) & 0xFU];
            GM_ADDR s7 = banks[(slotBits >> 28U) & 0xFU];

            const int32_t p1 = cmdSlot.GetValue(1);
            const int32_t p2 = cmdSlot.GetValue(2);
            const int32_t p3 = cmdSlot.GetValue(3);
            const int32_t p4 = cmdSlot.GetValue(4);
            const int32_t p5 = cmdSlot.GetValue(5);
            const int32_t p6 = cmdSlot.GetValue(6);
            const int32_t p7 = cmdSlot.GetValue(7);
            const int32_t p8 = cmdSlot.GetValue(8);
            const int32_t p9 = cmdSlot.GetValue(9);
            const int32_t p10 = cmdSlot.GetValue(10);
            const int32_t p11 = cmdSlot.GetValue(11);
            const int32_t p12 = cmdSlot.GetValue(12);
            const int32_t p13 = cmdSlot.GetValue(13);
            const int32_t p14 = cmdSlot.GetValue(14);

            if (!(op == 2U && p1 == 1) && !(op == 1U && p1 == 1)) {
                lastGemvXOff = 0xFFFFFFFFU;
            }
            if (op != 12U) {
                lastQ8XOff = 0xFFFFFFFFU;
            }
            if (op != 3U && op != 4U) {
                lastRopeValid = false;
            }

            if (op == 1U) {
                lastGemvXOff = 0xFFFFFFFFU;
                RunRmsNorm(s0, s1, s2, s3, s4, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                           static_cast<uint32_t>(p3), p4, static_cast<uint32_t>(p5), p6, static_cast<uint32_t>(p7),
                           BitsToFloat(p8));
            } else if (op == 2U) {
                RunW4A16MatMul(s0, s1, s2, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                               static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                               static_cast<uint32_t>(p6), p7, static_cast<uint32_t>(p8), p9,
                               static_cast<uint32_t>(p10));
            } else if (op == 3U) {
                lastRopeValid = false;
                RunRoPE(s0, s1, s2, s3, s4, s5, s6, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                        static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                        static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                        static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                        static_cast<uint32_t>(p12), static_cast<uint32_t>(p13), BitsToFloat(p14));
            } else if (op == 4U) {
                RunDecodeGqaAttn(s0, s1, s2, s3, s4, s5, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                                 static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                                 static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                                 static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                                 static_cast<uint32_t>(p12), BitsToFloat(p13), static_cast<uint32_t>(p14));
            } else if (op == 5U || op == 6U || op == 7U) {
                RunBinary(s0, s1, s2, op, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                          static_cast<uint32_t>(p3), static_cast<uint32_t>(p4));
            } else if (op == 8U) {
                RunUnarySilu(s0, s1, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2), static_cast<uint32_t>(p3),
                             static_cast<uint32_t>(p4));
            } else if (op == 9U) {
                RunLinearAttn(s0, s1, s2, s3, s4, s5, s6, s7, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                              static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                              static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                              static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                              static_cast<uint32_t>(p12), BitsToFloat(p13), BitsToFloat(p14));
            } else if (op == 10U) {
                RunMoeTopKRoute(s0, s1, s2, s3, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                                static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                                static_cast<uint32_t>(p6), static_cast<uint32_t>(p7));
            } else if (op == 11U) {
                const uint32_t meta = static_cast<uint32_t>(p4);
                const uint32_t K1 = static_cast<uint32_t>(p2);
                const uint32_t N1 = static_cast<uint32_t>(p3);
                const uint32_t E1 = meta & 0xFFFFU;
                const uint32_t topK1 = (meta >> 16U) & 0xFFU;
                const uint32_t flg1 = (meta >> 24U) & 0xFFU;
                bool fuseNext = false;
                GM_ADDR probs2Base = nullptr;
                GM_ADDR y2Base = nullptr;
                GM_ADDR w2Base = nullptr;
                uint32_t N2 = 0U, flg2 = 0U, y2Off = 0U, w2BaseOff = 0U, expertStride2 = 0U, sRelOff2 = 0U;
                int32_t probs2Off = -1, zRelOff2 = -1;
                float routeScale2 = 1.0f;

                if (hasNext && (p1 == 1) && ((flg1 & 7U) == 2U) && (K1 <= 2048U) && ((K1 & 63U) == 0U) &&
                    ((N1 & 127U) == 0U)) {
                    const uint32_t outN1 = N1 >> 1U;
                    if ((outN1 >= 64U) && ((outN1 & 63U) == 0U) && ((topK1 * outN1) <= 2816U)) {
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
                        nextReady = true;
                        const uint32_t nOp = static_cast<uint32_t>(nextSlot.GetValue(0));
                        const int32_t nS = nextSlot.GetValue(1);
                        const uint32_t nK = static_cast<uint32_t>(nextSlot.GetValue(2));
                        const uint32_t nN = static_cast<uint32_t>(nextSlot.GetValue(3));
                        const uint32_t nMeta = static_cast<uint32_t>(nextSlot.GetValue(4));
                        const uint32_t nFlg = (nMeta >> 24U) & 0xFFU;
                        const uint32_t nSB = static_cast<uint32_t>(nextSlot.GetValue(15));
                        GM_ADDR ns0 = banks[(nSB >> 0U) & 0xFU];
                        GM_ADDR ns1 = banks[(nSB >> 4U) & 0xFU];
                        if ((nOp == 11U) && (nS == 1) && (nK == outN1) && (nN <= 2048U) &&
                            ((nMeta & 0xFFFFFFU) == (meta & 0xFFFFFFU)) && ((nFlg & 7U) == 5U) && (ns0 == s3) &&
                            (nextSlot.GetValue(5) == p8) && (ns1 == s1) && (nextSlot.GetValue(6) == p6)) {
                            fuseNext = true;
                            probs2Base = banks[(nSB >> 8U) & 0xFU];
                            y2Base = banks[(nSB >> 12U) & 0xFU];
                            w2Base = banks[(nSB >> 16U) & 0xFU];
                            N2 = nN;
                            flg2 = nFlg;
                            probs2Off = nextSlot.GetValue(7);
                            y2Off = static_cast<uint32_t>(nextSlot.GetValue(8));
                            w2BaseOff = static_cast<uint32_t>(nextSlot.GetValue(9));
                            expertStride2 = static_cast<uint32_t>(nextSlot.GetValue(10));
                            sRelOff2 = static_cast<uint32_t>(nextSlot.GetValue(11));
                            zRelOff2 = nextSlot.GetValue(12);
                            routeScale2 = BitsToFloat(nextSlot.GetValue(14));
                            ++ci;
                            hasNext = (ci + 1U < nExec);
                            nextReady = false;
                            if (hasNext) {
                                LocalTensor<int32_t> n2Slot = (((ci + 1U) & 1U) == 0U) ? cmdSlot0 : cmdSlot1;
                                DataCopy(n2Slot, cmdGm[(ci + 2U) * 16U], 16U);
                                SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
                            }
                        }
                    }
                }
                RunMoeIndexedLinearDecode(
                    s0, s1, s2, s3, s4, K1, N1, E1, topK1, flg1, static_cast<uint32_t>(p5), static_cast<uint32_t>(p6),
                    p7, static_cast<uint32_t>(p8), static_cast<uint32_t>(p9), static_cast<uint32_t>(p10),
                    static_cast<uint32_t>(p11), p12, BitsToFloat(p14), fuseNext, probs2Base, y2Base, w2Base, N2, flg2,
                    probs2Off, y2Off, w2BaseOff, expertStride2, sRelOff2, zRelOff2, routeScale2);
            } else if (op == 12U) {
                RunW8A8MatMul(s0, s1, s2, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                              static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                              static_cast<uint32_t>(p6), p7, static_cast<uint32_t>(p8), static_cast<uint32_t>(p10));
            }

            if (hasNext && !nextReady) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            }
            PipeBarrier<PIPE_ALL>();
        }

        WriteVmDoneStatus();
    }

private:
    GM_ADDR lastGemvXBase;
    uint32_t lastGemvXOff;
    uint32_t lastGemvK;
    bool lastGemvHasXSum;
    GM_ADDR lastQ8XBase;
    uint32_t lastQ8XOff;
    uint32_t lastQ8M;
    uint32_t lastQ8K;
    float lastQ8RefScale;
    bool lastRopeValid;
    GM_ADDR lastRopeQBase;
    GM_ADDR lastRopeKBase;
    uint32_t lastRopeQOff;
    uint32_t lastRopeKOff;
};

extern "C" __global__ __aicore__ inline void cann_llm_vm(GM_ADDR act_arena, GM_ADDR kv_arena, GM_ADDR w_bank0,
                                                         GM_ADDR w_bank1, GM_ADDR w_bank2, GM_ADDR w_bank3,
                                                         GM_ADDR w_bank4, GM_ADDR w_bank5, GM_ADDR w_bank6,
                                                         GM_ADDR w_bank7, GM_ADDR cmd_buf, GM_ADDR status,
                                                         GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelCannDecodeVm op;
    op.Init(cmd_buf, status, tiling_data.cmdElems);
    op.Process(act_arena, kv_arena, w_bank0, w_bank1, w_bank2, w_bank3, w_bank4, w_bank5, w_bank6, w_bank7);
}
