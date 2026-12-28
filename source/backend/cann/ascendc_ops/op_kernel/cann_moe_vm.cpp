#include "cann_vm_common.h"

// Decode Asymmetric Zero-Point Burst Accumulator (128-wide full-vector VLOOPV2_V310, [g, 128_n] zBurstH!)
__simd_vf__ inline void AccumZeroBurstVF(__ubuf__ float* zAcc128, __ubuf__ half* zBurstH, __ubuf__ float* xSumF8,
                                         uint32_t kCnt, bool initZero) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<float> acc0, acc1, zf0, zf1, xv;
    Reg::RegTensor<half> zh;
    if (initZero) {
        Reg::Duplicate(acc0, 0.0f);
        Reg::Duplicate(acc1, 0.0f);
    } else {
        Reg::RegTensor<float> in0, in1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(in0, zAcc128);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(in1, zAcc128 + 64U);
        Reg::DeInterleave(acc0, acc1, in0, in1);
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
        Reg::MulAddDst(acc0, zf0, xv, allF);
        Reg::MulAddDst(acc1, zf1, xv, allF);
    }
    Reg::RegTensor<float> out0, out1;
    Reg::Interleave(out0, out1, acc0, acc1);
    Reg::StoreAlign(zAcc128, out0, allF);
    Reg::StoreAlign(zAcc128 + 64U, out1, allF);
}

// Decode (M==1): Burst-Major 2-Group Register-Resident GEMV (2-level nested hardware VLOOPV2_V310: #2 outer + 32-inst
// #1 inner!)
__simd_vf__ inline void GemvBurstVF(__ubuf__ half* accH, __ubuf__ uint8_t* wBurst, __ubuf__ half* sBurst,
                                    __ubuf__ half* xBurst, uint32_t kCnt, bool initZero) {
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
        if (initZero) {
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
}

// Fast 1-VF FP16->FP32 Chunk Accumulator for K > 2048 Decode GEMV (<= 10 insts in 32-inst VLOOP Buffer, 0
// PipeBarriers!)
__simd_vf__ inline void Accum2048HToF32VF(__ubuf__ float* accF, __ubuf__ half* accH, bool firstChunk) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<half> xh;
    Reg::RegTensor<float> ev, od, f0, f1, a0, a1;
    if (firstChunk) {
        for (uint32_t i = 0; i < 16U; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, accH + i * 128U);
            Reg::Cast<float, half, toF0>(ev, xh, allH);
            Reg::Cast<float, half, toF1>(od, xh, allH);
            Reg::Interleave(f0, f1, ev, od);
            Reg::StoreAlign(accF + i * 128U, f0, allF);
            Reg::StoreAlign(accF + i * 128U + 64U, f1, allF);
        }
    } else {
        for (uint32_t i = 0; i < 16U; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, accH + i * 128U);
            Reg::Cast<float, half, toF0>(ev, xh, allH);
            Reg::Cast<float, half, toF1>(od, xh, allH);
            Reg::Interleave(f0, f1, ev, od);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(a0, accF + i * 128U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(a1, accF + i * 128U + 64U);
            Reg::Add(f0, a0, f0, allF);
            Reg::Add(f1, a1, f1, allF);
            Reg::StoreAlign(accF + i * 128U, f0, allF);
            Reg::StoreAlign(accF + i * 128U + 64U, f1, allF);
        }
    }
}

// Fused 1-VF FP16->FP32 Reduction + optional Zero-Point Add + Epilogue:
//   outMode 0: direct FP16 store to dstH[128]
//   outMode 1: fused Interleaved SwiGLU -> FP16 store to dstH[64]
//   outMode 2: fused weighted Axpy into dstF[128] (dstF += wScale * out)
//   outMode 3: store FP32 to tmp128[128] (bias path)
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
    if (outMode == 3U) {
        if (hasZero) {
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, tmp128);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, tmp128 + 64U);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(s0, zAcc128);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(z0, zAcc128 + 64U);
            Reg::Add(f0, f0, s0, allF);
            Reg::Add(f1, f1, z0, allF);
            Reg::StoreAlign(tmp128, f0, allF);
            Reg::StoreAlign(tmp128 + 64U, f1, allF);
        }
        return;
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

// Fast 1-VF FP32 Reduction (used only when K > 2048 chunked FP32 accumulation)
__simd_vf__ inline void Reduce128F32VF(__ubuf__ float* out128, __ubuf__ float* acc2048, __ubuf__ float* tmp256) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg vl8F = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    Reg::RegTensor<float> r0, r1, s0, s1;
    for (uint32_t i = 0; i < 32U; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(r0, acc2048 + i * 64U);
        Reg::ReduceSumWithDataBlock(s0, r0, allF);
        Reg::StoreAlign(tmp256 + i * 8U, s0, vl8F);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t j = 0; j < 2U; ++j) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(r0, tmp256 + j * 128U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(r1, tmp256 + j * 128U + 64U);
        Reg::DeInterleave(s0, s1, r0, r1);
        Reg::Add(s0, s0, s1, allF);
        Reg::StoreAlign(out128 + j * 64U, s0, allF);
    }
}

// OP 3 Fast 100% VLOOPV2_V310 VF: Pure FP16 RoPE across all heads of a token (cos/sin resident in registers!)
template <bool FullRope>
__simd_vf__ inline void RoPeHeadsVF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ half* cosE, __ubuf__ half* cosO,
                                    __ubuf__ half* sinE, __ubuf__ half* sinO, uint32_t nHeads, uint32_t D,
                                    uint32_t ropeDim) {
    const uint32_t halfR = ropeDim >> 1U;
    uint32_t cntR = halfR;
    Reg::MaskReg mR = Reg::UpdateMask<half>(cntR);
    uint32_t cnt64 = 64U;
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);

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
        if constexpr (!FullRope) {
            const uint32_t remTail = (D - ropeDim) & 63U;
            uint32_t cntTail = (remTail != 0U) ? remTail : 64U;
            Reg::MaskReg mTail = Reg::UpdateMask<half>(cntTail);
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
}

// OP 8: Pure-FP16 unit-step VLOOPV2_V310 Unary VF (Mode 0 = SiLU, Mode 1 = Sigmoid)

// ============================================================================
// MoE VM VFs: Interleaved SwiGLU, Interleaved D=64 RoPE + Post-UnitNorm, Sigmoid, ScatterAxpy
// ============================================================================

// Interleaved SwiGLU on 128 FP32 channels -> 64 FP16 outputs: out[c] = SiLU(in[2c]) * in[2c+1]
__simd_vf__ inline void SwiGluInterleaved128VF(__ubuf__ half* outH64, __ubuf__ float* inF128) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt64 = 64U;
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> f0, f1, g, u, neg, e0, res, vZero, vOne, vMaxExp;
    Reg::RegTensor<half> yh;
    Reg::Duplicate(vZero, 0.0f);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vMaxExp, 80.0f);

    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, inF128);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, inF128 + 64U);
    Reg::DeInterleave(g, u, f0, f1);
    Reg::Sub(neg, vZero, g, allF);
    Reg::Min(neg, neg, vMaxExp, allF);
    Reg::Exp(e0, neg, allF);
    Reg::Add(e0, e0, vOne, allF);
    Reg::Div(res, g, e0, allF);
    Reg::Mul(res, res, u, allF);
    Reg::RegTensor<half> yhPack, yhDummy;
    Reg::Cast<half, float, toH0>(yh, res, allH);
    Reg::DeInterleave(yhPack, yhDummy, yh, yh);
    Reg::StoreAlign(outH64, yhPack, m64);
}

// OP 11 Prefill Scatter Weighted-Add: dstH[r, 0..N-1] += wArr8[r*8] * srcH[r, 0..N-1] (exact FP32, N multiple of 128)
__simd_vf__ inline void ScatterAxpyRowsVF(__ubuf__ half* dstH, __ubuf__ half* srcH, __ubuf__ float* wArr8,
                                          uint32_t rows, uint32_t N) {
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

    Reg::RegTensor<float> wv, d0, d1, s0, s1;
    Reg::RegTensor<half> dh, sh, yh0, yh1, yh;
    const uint32_t nVec = N >> 7U;
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(wv, wArr8 + r * 8U);
        __ubuf__ half* dp = dstH + r * N;
        __ubuf__ half* sp = srcH + r * N;
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(dh, dp);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sh, sp);
            sp += 128U;
            Reg::Cast<float, half, toF0>(d0, dh, allH);
            Reg::Cast<float, half, toF1>(d1, dh, allH);
            Reg::Cast<float, half, toF0>(s0, sh, allH);
            Reg::Cast<float, half, toF1>(s1, sh, allH);
            Reg::MulAddDst(d0, s0, wv, allF);
            Reg::MulAddDst(d1, s1, wv, allF);
            Reg::Cast<half, float, toH0>(yh0, d0, allH);
            Reg::Cast<half, float, toH1>(yh1, d1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(dp, yh, allH);
            dp += 128U;
        }
    }
}

class KernelCannMoeVm : public KernelCannVmBase {
public:
    __aicore__ inline KernelCannMoeVm() {}

    __aicore__ inline void Init(GM_ADDR cmd_buf, GM_ADDR status, uint32_t cElems) {
        InitVmBase(cmd_buf, status, cElems);

        lastA1XBase = nullptr;
        lastA1XOff = 0xFFFFFFFFU;
        lastA1M = 0U;
        lastA1K = 0U;
        lastGemvXBase = nullptr;
        lastGemvXOff = 0xFFFFFFFFU;
        lastGemvK = 0U;
        lastGemvHasXSum = false;
        lastGmQ8Mode = 0U;
        lastGmQ8XBase = nullptr;
        lastGmQ8XOff = 0xFFFFFFFFU;
        lastGmQ8M = 0U;
        lastGmQ8K = 0U;
        lastGmQ8GlobalScale = 1.0f;
    }

    // OP 1: Double-buffered Zero-Stall VF RMSNorm (+ Fused Residual Add + Fused GatedRMSNorm H=128!)
    __aicore__ inline void RunRmsNorm(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR resOutBase, GM_ADDR normOutBase,
                                      GM_ADDR wBase, uint32_t M, uint32_t H, uint32_t in0Off, int32_t in1Off,
                                      uint32_t gOff, int32_t resOutOff, uint32_t normOutOff, float eps) {
        const bool isGated = (in1Off >= 0) && (resOutOff == -2);
        const bool hasRes = (in1Off >= 0) && !isGated;
        if ((normOutBase == lastA1XBase && normOutOff == lastA1XOff) ||
            (hasRes && resOutBase == lastA1XBase && static_cast<uint32_t>(resOutOff) == lastA1XOff)) {
            lastA1XOff = 0xFFFFFFFFU;
        }
        RunRmsNormBatchCommon<false>(in0Base, in1Base, resOutBase, normOutBase, wBase, M, H, in0Off, in1Off, gOff,
                                     resOutOff, normOutOff, eps);
    }

    // OP 2a: Ultra-Fast Decode (M==1) Fused In-Register Vector GEMV (DDR-bandwidth bound!)
    __aicore__ inline void RunW4A16Gemv(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t K, uint32_t N,
                                        uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff, uint32_t yOff,
                                        int32_t zOff, uint32_t flags = 0U) {
        lastA1XOff = 0xFFFFFFFFU;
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

        // Disjoint UB layout (100% safe for K <= 10240!):
        //  ubPoolA (32 KB):
        //    [0..20479 B]     xLocal (up to 10240 half; for K<=5120, [17920..20479] holds hoisted xSumF8[80*8]!)
        //    [20480..24575 B] accH (2048 half)
        //    [24576..28671 B] szBurst_1 (2048 half = 4 KB contiguous s+z slot 1!)
        //    [28672..32767 B] scratchF32 (1024 float = 4 KB)
        //  ubPoolB (32 KB): wIn4_0 (32 KB)
        //  ubPoolC (32 KB): wIn4_1 (32 KB)
        //  ubSmall (16 KB):
        //    [0..4095 B]      szBurst_0 (2048 half = 4 KB contiguous s+z slot 0!)
        //    [4096..4351 B]   biasTile (128 half)
        //    [4352..4863 B]   outHalf0/outHalf1 (128+128 half)
        //    [4864..5887 B]   outF32 / biasF32 (128+128 float)
        //    [6144..14335 B]  accF32   (2048 float = 8 KB, only used when K > 2048!)
        //    [14336..14591 B] zScTmp   (64 float = 256 B, fallback when K > 5120)
        //    [15104..15615 B] zAccF32  (128 float = 512 B)
        //    [16320..16383 B] cmdSlot  (16 int32, untouched!)
        const bool hoistXSum = hasZero && (kTiles <= 80U);
        LocalTensor<half> xLocal = ubPoolA.Get<half>();
        LocalTensor<float> xSumF8 = ubPoolA.Get<float>()[4480];     // byte 17920 (2560 B = 80*8 float)
        LocalTensor<half> accH = ubPoolA.Get<half>()[10240];        // byte 20480 (4 KB)
        LocalTensor<half> szBurst_1 = ubPoolA.Get<half>()[12288];   // byte 24576 (4 KB contiguous s+z!)
        LocalTensor<float> scratchF32 = ubPoolA.Get<float>()[7168]; // byte 28672 (4 KB = 1024 float)
        LocalTensor<uint8_t> wIn4_0 = ubPoolB.Get<uint8_t>();
        LocalTensor<uint8_t> wIn4_1 = ubPoolC.Get<uint8_t>();
        LocalTensor<half> szBurst_0 = ubSmall.Get<half>();       // byte 0 (4 KB contiguous s+z!)
        LocalTensor<half> biasTile = ubSmall.Get<half>()[2048];  // byte 4096
        LocalTensor<half> outHalf0 = ubSmall.Get<half>()[2176];  // byte 4352
        LocalTensor<half> outHalf1 = ubSmall.Get<half>()[2304];  // byte 4608
        LocalTensor<float> outF32 = ubSmall.Get<float>()[1216];  // byte 4864
        LocalTensor<float> biasF32 = ubSmall.Get<float>()[1344]; // byte 5376
        LocalTensor<float> accF32 = ubSmall.Get<float>()[1536];  // byte 6144
        LocalTensor<float> zScTmp = ubSmall.Get<float>()[3584];  // byte 14336
        LocalTensor<float> zAccF32 = ubSmall.Get<float>()[3776]; // byte 15104

        // Reuse xLocal + xSumF8 in ubPoolA across consecutive same-input Decode GEMVs (Q/K/V, router+shared)!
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
                VF_CALL<GemvBurstVF>((__ubuf__ half*)accH.GetPhyAddr(), (__ubuf__ uint8_t*)wCurBurst.GetPhyAddr(),
                                     (__ubuf__ half*)szCurBurst.GetPhyAddr(),
                                     (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(), kCnt, initZero);

                if (hasZero) {
                    if (!hoistXSum) {
                        VF_CALL<ReduceXBurstHalfVF>((__ubuf__ float*)zScTmp.GetPhyAddr(),
                                                    (__ubuf__ half*)xLocal[ki0 * 64U].GetPhyAddr(), kCnt);
                        PipeBarrier<PIPE_V>();
                    }
                    __ubuf__ float* curXSum = hoistXSum ? (__ubuf__ float*)xSumF8[ki0 * 8U].GetPhyAddr()
                                                        : (__ubuf__ float*)zScTmp.GetPhyAddr();
                    VF_CALL<AccumZeroBurstVF>((__ubuf__ float*)zAccF32.GetPhyAddr(),
                                              (__ubuf__ half*)szCurBurst[kCnt * 128U].GetPhyAddr(), curXSum, kCnt,
                                              gi == 0U);
                }

                // Release curBSlot (wIn4 + sBurst + zBurst) to MTE2 immediately after AccumZeroBurstVF!
                if (superIdx + 2U < totalSuper) {
                    if (curBSlot == 0U)
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    else
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }

                if (needF32Accum && (((gi & 3U) == 3U) || (gi + 1U == gTiles))) {
                    VF_CALL<Accum2048HToF32VF>((__ubuf__ float*)accF32.GetPhyAddr(), (__ubuf__ half*)accH.GetPhyAddr(),
                                               gi <= 3U);
                }
            }

            if (bOff >= 0) {
                DataCopy(biasTile, bGm[n0], nTile);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            const uint32_t op = ni & 1U;
            LocalTensor<half> outHCur = (op == 0U) ? outHalf0 : outHalf1;
            if (ni >= 2U) {
                if (op == 0U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                else
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
            const bool fuseSwiGLU = ((flags & 1U) != 0U);
            const uint32_t nValid = ((n0 + nTile) <= N) ? nTile : (N - n0);
            if (!needF32Accum && bOff < 0) {
                PipeBarrier<PIPE_V>();
                VF_CALL<Reduce128HEpilogueVF>((__ubuf__ half*)outHCur.GetPhyAddr(), nullptr,
                                              (__ubuf__ float*)outF32.GetPhyAddr(), (__ubuf__ half*)accH.GetPhyAddr(),
                                              (__ubuf__ float*)zAccF32.GetPhyAddr(), hasZero, 1.0f,
                                              fuseSwiGLU ? 1U : 0U);
            } else {
                if (!needF32Accum) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<Reduce128HEpilogueVF>(nullptr, nullptr, (__ubuf__ float*)outF32.GetPhyAddr(),
                                                  (__ubuf__ half*)accH.GetPhyAddr(),
                                                  (__ubuf__ float*)zAccF32.GetPhyAddr(), hasZero, 1.0f, 3U);
                } else {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<Reduce128F32VF>((__ubuf__ float*)outF32.GetPhyAddr(), (__ubuf__ float*)accF32.GetPhyAddr(),
                                            (__ubuf__ float*)scratchF32.GetPhyAddr());
                    if (hasZero) {
                        PipeBarrier<PIPE_V>();
                        Add(outF32, outF32, zAccF32, nTile);
                    }
                }
                if (bOff >= 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    Cast(biasF32, biasTile, RoundMode::CAST_NONE, nTile);
                    PipeBarrier<PIPE_V>();
                    Add(outF32, outF32, biasF32, nTile);
                }
                PipeBarrier<PIPE_V>();
                if (fuseSwiGLU) {
                    VF_CALL<SwiGluInterleaved128VF>((__ubuf__ half*)outHCur.GetPhyAddr(),
                                                    (__ubuf__ float*)outF32.GetPhyAddr());
                } else {
                    Cast(outHCur, outF32, RoundMode::CAST_NONE, nTile);
                }
            }
            if (op == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            }
            if (fuseSwiGLU) {
                DataCopy(yGm[n0 >> 1U], outHCur, ((nValid >> 1U) + 15U) & ~15U);
            } else {
                DataCopy(yGm[n0], outHCur, (nValid + 15U) & ~15U);
            }
            if (ni + 2U < nTiles) {
                if (op == 0U)
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                else
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
        }
        const bool fuseSwiGLUAll = ((flags & 1U) != 0U);
        const uint32_t outElems = fuseSwiGLUAll ? (N >> 1U) : N;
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

    __aicore__ inline void EmitMatMulSlabOut(LocalTensor<half>& c1, const LocalTensor<half>& wFp16_0,
                                             const LocalTensor<half>& wFp16_1, const LocalTensor<half>& biasTile,
                                             const GlobalTensor<half>& yGm, int32_t bOff, uint32_t flags,
                                             uint32_t rowStart, uint32_t mSub, uint32_t mPad, uint32_t n0,
                                             uint32_t nValid, uint32_t N) {
        const uint32_t nTile = 128U;
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const bool unalignedN = (!fuseSwiGLU) && ((N & 15U) != 0U);
        outQueueCO1.EnQue(c1);
        c1 = outQueueCO1.DeQue<half>();
        FixpipeParamsV220 fixP;
        fixP.mSize = static_cast<uint16_t>(mSub);
        fixP.srcStride = static_cast<uint16_t>(mPad);
        fixP.quantPre = QuantMode_t::NoQuant;
        fixP.ndNum = 1;
        if (bOff < 0 && !fuseSwiGLU && !unalignedN) {
            fixP.nSize = static_cast<uint16_t>(nValid);
            fixP.dstStride = N;
            Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[rowStart * N + n0], c1, fixP);
            outQueueCO1.FreeTensor(c1);
        } else {
            fixP.nSize = static_cast<uint16_t>(nTile);
            fixP.dstStride = nTile;
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            Fixpipe<half, half, CFG_ROW_MAJOR>(wFp16_0, c1, fixP);
            outQueueCO1.FreeTensor(c1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            if (bOff >= 0) {
                VF_CALL<AddBiasRowsVF>((__ubuf__ half*)wFp16_0.GetPhyAddr(), (__ubuf__ half*)biasTile.GetPhyAddr(),
                                       mSub);
                PipeBarrier<PIPE_V>();
            }
            if (fuseSwiGLU) {
                // In-place (r*64 <= r*128): safe for full mSub=128 without touching wFp16_1!
                VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)wFp16_0.GetPhyAddr(),
                                                 (__ubuf__ half*)wFp16_0.GetPhyAddr(), mSub);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                const uint32_t outN = N >> 1U;
                const uint32_t outValid = nValid >> 1U;
                DataCopyParams outP;
                outP.blockCount = static_cast<uint16_t>(mSub);
                outP.blockLen = static_cast<uint16_t>((outValid * sizeof(half)) / 32U);
                outP.srcStride = static_cast<uint16_t>(((64U - outValid) * sizeof(half)) / 32U);
                outP.dstStride = static_cast<uint16_t>(((outN - outValid) * sizeof(half)) / 32U);
                DataCopy(yGm[rowStart * outN + (n0 >> 1U)], wFp16_0, outP);
            } else if (unalignedN) {
                // In-place compact (r*(N/2) < r*64): safe for full mSub=128!
                PipeBarrier<PIPE_ALL>();
                __ubuf__ uint32_t* p32 = (__ubuf__ uint32_t*)wFp16_0.GetPhyAddr();
                const uint32_t nPairs = N >> 1U;
                for (uint32_t r = 1U; r < mSub; ++r) {
                    const uint32_t sr = r * 64U;
                    const uint32_t dr = r * nPairs;
                    for (uint32_t c = 0; c < nPairs; ++c) {
                        p32[dr + c] = p32[sr + c];
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[rowStart * N], wFp16_0, ((mSub * N) + 15U) & ~15U);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyParams outP;
                outP.blockCount = static_cast<uint16_t>(mSub);
                outP.blockLen = static_cast<uint16_t>((nValid * sizeof(half)) / 32U);
                outP.srcStride = static_cast<uint16_t>(((nTile - nValid) * sizeof(half)) / 32U);
                outP.dstStride = static_cast<uint16_t>(((N - nValid) * sizeof(half)) / 32U);
                DataCopy(yGm[rowStart * N + n0], wFp16_0, outP);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    // OP 2b: Prefill (M>1) W4A16 Block-64 MatMul (Dual-128x128 FP16 L0C + fixed kBurst=8 + 2x128KB streamA ping-pong!)
    __aicore__ inline void RunW4A16MatMul(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t M, uint32_t K,
                                          uint32_t N, uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff,
                                          uint32_t yOff, int32_t zOff, uint32_t flags = 0U, bool a1Preloaded = false) {
        if (M == 1U && K <= 10240U) {
            RunW4A16Gemv(xBase, yBase, wBase, K, N, xOff, wOff, sOff, bOff, yOff, zOff, flags);
            return;
        }
        const uint32_t nTile = 128U;
        const uint32_t kTile = 64U;
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t kTiles = K / kTile;
        const bool hasZero = (zOff >= 0);

        const uint32_t szStride = hasZero ? 256U : 128U;
        GlobalTensor<half> xGm, szGm, bGm, yGm;
        GlobalTensor<uint8_t> wGm;
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), M * K);
        wGm.SetGlobalBuffer((__gm__ uint8_t*)(wBase + wOff), nTiles * kTiles * 4096U);
        szGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nTiles * kTiles * szStride);
        if (bOff >= 0) {
            bGm.SetGlobalBuffer((__gm__ half*)(wBase + static_cast<uint32_t>(bOff)), nTiles * nTile);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(yBase + yOff), M * N);

        LocalTensor<half> a1Full = bufL1Main.Get<half>();
        LocalTensor<half> b1Slot0 = bufB1.Get<half>();
        LocalTensor<half> b1Slot1 = bufB1.Get<half>()[8192];
        LocalTensor<half> a2Slot0 = bufA2.Get<half>();
        LocalTensor<half> a2Slot1 = bufA2.Get<half>()[8192];
        LocalTensor<half> b2Slot0 = bufB2.Get<half>();
        LocalTensor<half> b2Slot1 = bufB2.Get<half>()[8192];

        LocalTensor<half> wFp16_0 = ubPoolA.Get<half>();
        LocalTensor<half> wFp16_1 = ubPoolA.Get<half>()[8192];
        LocalTensor<uint8_t> wIn4_0 = ubPoolB.Get<uint8_t>();
        LocalTensor<uint8_t> wIn4_1 = ubPoolC.Get<uint8_t>();
        LocalTensor<half> szBurst_0 = ubSmall.Get<half>();       // byte 0..4095 (4 KB contiguous s+z!)
        LocalTensor<half> szBurst_1 = ubSmall.Get<half>()[2048]; // byte 4096..8191 (4 KB contiguous s+z!)
        LocalTensor<half> biasTile = ubSmall.Get<half>()[4096];  // byte 8192..8447

        // Single-128x128 FP16 L0C (128x128x4B = 64KB = full L0C; mChunkMax=128 prevents dual-slab L0C aliasing!)
        const uint32_t mChunkMax = 128U;
        const uint32_t mBlocksCnt = (M + mChunkMax - 1U) / mChunkMax;
        constexpr bool reuseB1 = false;
        const uint32_t mFirst = (M < mChunkMax) ? M : mChunkMax;
        const uint32_t mFirstPad = ((mFirst + 15U) / 16U) * 16U;
        const bool streamA = reuseB1 || ((mFirstPad * K * 2U) > 466944U);
        const uint32_t aSubTiles = reuseB1 ? 2U : 4U;
        const uint32_t aSubShift = reuseB1 ? 1U : 2U;
        const uint32_t aSubMask = aSubTiles - 1U;
        const uint32_t kBurst = 8U; // MUST match CANNConvolution fixed kBurst=8 packing!
        const uint32_t gTiles = (kTiles + kBurst - 1U) / kBurst;
        const uint32_t totalSuper = nTiles * gTiles;
        const uint32_t aChunksPerN = (kTiles + aSubMask) >> aSubShift;
        const uint32_t totalAChunks = reuseB1 ? aChunksPerN : (nTiles * aChunksPerN);
        LocalTensor<half> b1Cache = a1Full[102400];

        const bool canCacheA1 = (!streamA) && (M <= mChunkMax);
        const bool a1CacheHit = a1Preloaded || (canCacheA1 && (xBase == lastA1XBase) && (xOff == lastA1XOff) &&
                                                (M == lastA1M) && (K == lastA1K));
        if (!canCacheA1) {
            lastA1XOff = 0xFFFFFFFFU;
        }

        const uint32_t outerLim = reuseB1 ? nTiles : mBlocksCnt;
        const uint32_t innerLim = reuseB1 ? mBlocksCnt : nTiles;
        uint32_t wPing = 0U;
        if (reuseB1 && totalSuper > 0U) {
            const uint32_t kCnt0 = (kTiles >= kBurst) ? kBurst : kTiles;
            DataCopy(wIn4_0, wGm[0], kCnt0 * 4096U);
            DataCopy(szBurst_0, szGm[0], kCnt0 * szStride);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t outerIdx = 0; outerIdx < outerLim; ++outerIdx) {
            if (!reuseB1) {
                const uint32_t m0 = outerIdx * mChunkMax;
                const uint32_t mCur = ((m0 + mChunkMax) <= M) ? mChunkMax : (M - m0);
                const bool dualSlab = (mCur > 128U);
                const uint32_t mSub0 = dualSlab ? 128U : mCur;
                const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
                const uint32_t mSub1 = dualSlab ? (mCur - 128U) : 0U;
                const uint32_t mPad1 = dualSlab ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
                const uint32_t slab1OffHalf = streamA ? 32768U : (128U * K);
                if (!streamA && !a1CacheHit) {
                    Nd2NzParams a0P;
                    a0P.ndNum = 1;
                    a0P.nValue = static_cast<uint16_t>(mSub0);
                    a0P.dValue = static_cast<uint16_t>(K);
                    a0P.srcNdMatrixStride = 0;
                    a0P.srcDValue = static_cast<uint16_t>(K);
                    a0P.dstNzC0Stride = static_cast<uint16_t>(mPad0);
                    a0P.dstNzNStride = 1;
                    a0P.dstNzMatrixStride = 0;
                    DataCopy(a1Full[0], xGm[m0 * K], a0P);
                    if (dualSlab) {
                        Nd2NzParams a1P;
                        a1P.ndNum = 1;
                        a1P.nValue = static_cast<uint16_t>(mSub1);
                        a1P.dValue = static_cast<uint16_t>(K);
                        a1P.srcNdMatrixStride = 0;
                        a1P.srcDValue = static_cast<uint16_t>(K);
                        a1P.dstNzC0Stride = static_cast<uint16_t>(mPad1);
                        a1P.dstNzNStride = 1;
                        a1P.dstNzMatrixStride = 0;
                        DataCopy(a1Full[slab1OffHalf], xGm[(m0 + 128U) * K], a1P);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
                if (totalSuper > 0U) {
                    const uint32_t kCnt0 = (kTiles >= kBurst) ? kBurst : kTiles;
                    DataCopy(wIn4_0, wGm[0], kCnt0 * 4096U);
                    DataCopy(szBurst_0, szGm[0], kCnt0 * szStride);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (streamA) {
                        const uint32_t aKCnt0 = (kTiles >= 4U) ? 4U : kTiles;
                        PrefetchAChunk(a1Full, xGm, m0, mSub0, mPad0, dualSlab, mSub1, mPad1, K, slab1OffHalf, 0U, 0U,
                                       aKCnt0);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                    }
                }
                wPing = 0U;
            }

            uint32_t cPing = 0U;
            for (uint32_t innerIdx = 0; innerIdx < innerLim; ++innerIdx) {
                const uint32_t ni = reuseB1 ? outerIdx : innerIdx;
                const uint32_t mIdx = reuseB1 ? innerIdx : outerIdx;
                const uint32_t m0 = mIdx * mChunkMax;
                const uint32_t mCur = ((m0 + mChunkMax) <= M) ? mChunkMax : (M - m0);
                const bool dualSlab = (mCur > 128U);
                const uint32_t mSub0 = dualSlab ? 128U : mCur;
                const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
                const uint32_t mBlocks0 = mPad0 / 16U;
                const uint32_t mSub1 = dualSlab ? (mCur - 128U) : 0U;
                const uint32_t mPad1 = dualSlab ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
                const uint32_t mBlocks1 = mPad1 / 16U;
                const uint32_t slab1OffHalf = reuseB1 ? 16384U : (streamA ? 32768U : (128U * K));
                const uint32_t a1SlotHalfs = reuseB1 ? (dualSlab ? 32768U : 16384U) : (dualSlab ? 65536U : 32768U);
                const bool unpackB = (!reuseB1) || (mIdx == 0U);
                const uint32_t n0 = ni * nTile;
                LocalTensor<half> c1_0;
                LocalTensor<half> c1_1;

                if (reuseB1) {
                    cPing = 0U;
                    const uint32_t aKCnt0 = (kTiles >= aSubTiles) ? aSubTiles : kTiles;
                    PrefetchAChunk(a1Full, xGm, m0, mSub0, mPad0, dualSlab, mSub1, mPad1, K, slab1OffHalf, 0U, 0U,
                                   aKCnt0);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
                if (bOff >= 0 && unpackB) {
                    if (ni > 0U) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    }
                    DataCopy(biasTile, bGm[n0], nTile);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }

                for (uint32_t gi = 0; gi < gTiles; ++gi) {
                    const uint32_t superIdx = ni * gTiles + gi;
                    const uint32_t ki0 = gi * kBurst;
                    const uint32_t kCnt = ((ki0 + kBurst) <= kTiles) ? kBurst : (kTiles - ki0);
                    const uint32_t curBSlot = superIdx & 1U;
                    const uint32_t nextBSlot = (superIdx + 1U) & 1U;

                    if (unpackB) {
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
                            DataCopy((nextBSlot == 0U) ? wIn4_0 : wIn4_1, wGm[(nNi * kTiles + nKi0) * 4096U],
                                     nKCnt * 4096U);
                            DataCopy((nextBSlot == 0U) ? szBurst_0 : szBurst_1, szGm[(nNi * kTiles + nKi0) * szStride],
                                     nKCnt * szStride);
                            if (nextBSlot == 0U)
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        }
                        if (curBSlot == 0U)
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        else
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    }

                    LocalTensor<uint8_t> wCurBurst = (curBSlot == 0U) ? wIn4_0 : wIn4_1;
                    LocalTensor<half> sCurBurst = (curBSlot == 0U) ? szBurst_0 : szBurst_1;
                    LocalTensor<half> zCurBurst = sCurBurst[kCnt * 128U];

                    for (uint32_t g = 0; g < kCnt; ++g) {
                        const uint32_t ki = ki0 + g;
                        const uint32_t aIdx = (reuseB1 ? 0U : (ni * aChunksPerN)) + (ki >> aSubShift);
                        const uint32_t curASlot = aIdx & 1U;
                        if (streamA && ((g & aSubMask) == 0U)) {
                            const uint32_t nextAIdx = aIdx + 1U;
                            if (nextAIdx < totalAChunks) {
                                const uint32_t nextASlot = nextAIdx & 1U;
                                if (nextAIdx >= 2U) {
                                    if (nextASlot == 0U)
                                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                    else
                                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                                }
                                const uint32_t nASub = reuseB1 ? nextAIdx : (nextAIdx % aChunksPerN);
                                const uint32_t nAKi0 = nASub << aSubShift;
                                const uint32_t nAKCnt = ((nAKi0 + aSubTiles) <= kTiles) ? aSubTiles : (kTiles - nAKi0);
                                PrefetchAChunk(a1Full, xGm, m0, mSub0, mPad0, dualSlab, mSub1, mPad1, K, slab1OffHalf,
                                               nextASlot * a1SlotHalfs, nAKi0, nAKCnt);
                                if (nextASlot == 0U)
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                                else
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                            }
                            if (curASlot == 0U)
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            else
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }

                        const uint32_t aSlotBase = streamA ? (curASlot * a1SlotHalfs) : 0U;
                        const uint32_t aTileIdx = streamA ? (g & aSubMask) : ki;
                        const uint32_t wp = wPing & 1U;
                        const uint32_t cp = cPing & 1U;
                        LocalTensor<half> wFp16Cur = (wp == 0U) ? wFp16_0 : wFp16_1;
                        LocalTensor<half> b1Cur = reuseB1 ? b1Cache[ki * 8192U] : ((wp == 0U) ? b1Slot0 : b1Slot1);
                        LocalTensor<half> b2Cur = (cp == 0U) ? b2Slot0 : b2Slot1;

                        if (unpackB) {
                            if (wPing >= 2U) {
                                if (wp == 0U)
                                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                else
                                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                            }
                            if (hasZero) {
                                VF_CALL<UnpackW4TileAsymVF>((__ubuf__ half*)wFp16Cur.GetPhyAddr(),
                                                            (__ubuf__ uint8_t*)wCurBurst[g * 256U].GetPhyAddr(),
                                                            (__ubuf__ half*)sCurBurst[g * 8U].GetPhyAddr(),
                                                            (__ubuf__ half*)zCurBurst[g * 128U].GetPhyAddr(), kCnt);
                            } else {
                                VF_CALL<UnpackW4Tile2xVF>((__ubuf__ half*)wFp16Cur.GetPhyAddr(),
                                                          (__ubuf__ uint8_t*)wCurBurst[g * 256U].GetPhyAddr(),
                                                          (__ubuf__ half*)sCurBurst[g * 8U].GetPhyAddr(), kCnt);
                            }
                            if (wp == 0U) {
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            } else {
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            }
                            if (!reuseB1 && wPing >= 2U) {
                                if (wp == 0U)
                                    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
                                else
                                    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);
                            }
                            DataCopy(b1Cur, wFp16Cur, 8192U);
                            if (wp == 0U) {
                                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            } else {
                                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                            }
                        }

                        if (cPing >= 1U)
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                        LoadData2DParamsV2 loadA0(0, 0, 1, static_cast<uint16_t>(4U * mBlocks0), 1, 1, false, 0);
                        LoadData(a2Slot0, a1Full[aSlotBase + aTileIdx * (4U * mBlocks0 * 256U)], loadA0);

                        if (unpackB) {
                            if (wp == 0U)
                                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            else
                                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                        }
                        if (cPing >= 2U) {
                            if (cp == 0U)
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                            else
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
                        }
                        LoadData2DParamsV2 loadB(0, 0, 1, 32U, 1, 1, false, 0);
                        LoadData(b2Cur, b1Cur, loadB);
                        if (unpackB && !reuseB1) {
                            if (wp == 0U)
                                SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);
                        }
                        if (unpackB) {
                            ++wPing;
                        }

                        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);

                        if (ki == 0U) {
                            c1_0 = outQueueCO1.AllocTensor<half>();
                        }
                        MmadParams mm0;
                        mm0.m = static_cast<uint16_t>(mPad0);
                        mm0.n = static_cast<uint16_t>(nTile);
                        mm0.k = static_cast<uint16_t>(kTile);
                        mm0.cmatrixInitVal = (ki == 0U);
                        mm0.cmatrixSource = false;
                        Mmad(c1_0, a2Slot0, b2Cur, mm0);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);

                        if (dualSlab) {
                            if (cPing >= 1U)
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                            LoadData2DParamsV2 loadA1(0, 0, 1, static_cast<uint16_t>(4U * mBlocks1), 1, 1, false, 0);
                            LoadData(a2Slot1, a1Full[aSlotBase + slab1OffHalf + aTileIdx * (4U * mBlocks1 * 256U)],
                                     loadA1);
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                            if (ki == 0U) {
                                c1_1 = outQueueCO1.AllocTensor<half>();
                            }
                            MmadParams mm1;
                            mm1.m = static_cast<uint16_t>(mPad1);
                            mm1.n = static_cast<uint16_t>(nTile);
                            mm1.k = static_cast<uint16_t>(kTile);
                            mm1.cmatrixInitVal = (ki == 0U);
                            mm1.cmatrixSource = false;
                            Mmad(c1_1, a2Slot1, b2Cur, mm1);
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        }

                        if (streamA && (((g & aSubMask) == aSubMask) || (g + 1U == kCnt))) {
                            if (aIdx + 2U < totalAChunks) {
                                if (curASlot == 0U)
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                else
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                            }
                        }

                        if (cp == 0U)
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        else
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
                        ++cPing;
                    }

                    if (unpackB && (superIdx + 2U < totalSuper)) {
                        if (curBSlot == 0U)
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        else
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                }

                const bool needUbEpilogue = (bOff >= 0) || ((flags & 1U) != 0U) || ((N & 15U) != 0U);
                const bool needSlot1Wait = (mSub0 > 64U) || dualSlab;
                if (needUbEpilogue) {
                    if (wPing >= 1U)
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    if (needSlot1Wait && wPing >= 2U)
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    if (bOff >= 0 && unpackB)
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }

                const uint32_t nValid = ((n0 + nTile) <= N) ? nTile : (N - n0);
#pragma nounroll
                for (uint32_t sl = 0; sl < (dualSlab ? 2U : 1U); ++sl) {
                    LocalTensor<half>& cRef = (sl == 0U) ? c1_0 : c1_1;
                    EmitMatMulSlabOut(cRef, wFp16_0, wFp16_1, biasTile, yGm, bOff, flags, (sl == 0U) ? m0 : (m0 + 128U),
                                      (sl == 0U) ? mSub0 : mSub1, (sl == 0U) ? mPad0 : mPad1, n0, nValid, N);
                }
                if (needUbEpilogue) {
                    if (wPing >= 1U)
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    if (needSlot1Wait && wPing >= 2U)
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }
                if (bOff >= 0 && (!reuseB1 || (mIdx + 1U == mBlocksCnt)) && (ni + 1U < nTiles)) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                }
                if (reuseB1) {
                    if (cPing >= 1U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    if (dualSlab && cPing >= 1U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    if (cPing >= 1U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    if (cPing >= 2U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    if ((mIdx + 1U == mBlocksCnt) && (ni + 1U < nTiles)) {
                        SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID2);
                    }
                }
            }

            if (!reuseB1) {
                if (wPing >= 1U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                if (wPing >= 2U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                if (wPing >= 1U)
                    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
                if (wPing >= 2U)
                    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);
                if (cPing >= 1U)
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                const uint32_t m0Last = outerIdx * mChunkMax;
                const bool dualLast = (((m0Last + mChunkMax) <= M) ? mChunkMax : (M - m0Last)) > 128U;
                if (dualLast && cPing >= 1U)
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                if (cPing >= 1U)
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                if (cPing >= 2U)
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (reuseB1) {
            if (wPing >= 1U)
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if (wPing >= 2U)
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            PipeBarrier<PIPE_ALL>();
        }

        if (!a1Preloaded && canCacheA1 && !(yBase == xBase && yOff == xOff)) {
            lastA1XBase = xBase;
            lastA1XOff = xOff;
            lastA1M = M;
            lastA1K = K;
        } else {
            lastA1XOff = 0xFFFFFFFFU;
        }
    }

    // OP 3: Double-buffered Zero-Stall VF Q+K Fused RoPE (+ optional fused D=128 QK-Norm!)
    __aicore__ inline void RunRoPE(GM_ADDR qBase, GM_ADDR kBase, GM_ADDR cosBase, GM_ADDR sinBase, GM_ADDR qoBase,
                                   GM_ADDR koBase, GM_ADDR wBase, uint32_t S, uint32_t nQ, uint32_t nKV, uint32_t D,
                                   uint32_t qOff, uint32_t kOff, uint32_t cosOff, uint32_t sinOff, uint32_t qoOff,
                                   uint32_t koOff, uint32_t ropeDimArg, uint32_t qgOffPlus1, uint32_t kgOff,
                                   float qkEps) {
        if ((qoBase == lastA1XBase && qoOff == lastA1XOff) || (koBase == lastA1XBase && koOff == lastA1XOff)) {
            lastA1XOff = 0xFFFFFFFFU;
        }
        const bool interleaved = ((ropeDimArg >> 16U) & 1U) != 0U;
        const bool normAfter = ((ropeDimArg >> 17U) & 1U) != 0U;
        const bool unitGamma = ((ropeDimArg >> 18U) & 1U) != 0U;
        const uint32_t rawRopeDim = ropeDimArg & 0xFFFFU;
        const uint32_t ropeDim = (rawRopeDim > 0U && rawRopeDim <= D) ? rawRopeDim : D;
        const uint32_t halfR = ropeDim / 2U;
        const uint32_t qDim = nQ * D;
        const uint32_t kDim = nKV * D;
        if (ropeDim != D || qDim == 0U || kDim == 0U || qDim > 8192U || kDim > 4096U) {
            return;
        }
        GlobalTensor<half> qGm, kGm, cosGm, sinGm, qoGm, koGm;
        qGm.SetGlobalBuffer((__gm__ half*)(qBase + qOff), S * qDim);
        kGm.SetGlobalBuffer((__gm__ half*)(kBase + kOff), S * kDim);
        cosGm.SetGlobalBuffer((__gm__ half*)(cosBase + cosOff), S * ropeDim);
        sinGm.SetGlobalBuffer((__gm__ half*)(sinBase + sinOff), S * ropeDim);
        qoGm.SetGlobalBuffer((__gm__ half*)(qoBase + qoOff), S * qDim);
        koGm.SetGlobalBuffer((__gm__ half*)(koBase + koOff), S * kDim);

        const uint32_t tokBatch = (qDim <= 2048U && kDim <= 1024U && ropeDim <= 128U) ? 4U : 1U;
        LocalTensor<half> qIn0 = ubPoolB.Get<half>()[0];
        LocalTensor<half> qIn1 = ubPoolB.Get<half>()[8192];
        LocalTensor<half> qOut0 = ubPoolC.Get<half>()[0];
        LocalTensor<half> qOut1 = ubPoolC.Get<half>()[8192];
        LocalTensor<half> kIn0 = ubPoolA.Get<half>()[0];
        LocalTensor<half> kOut0 = ubPoolA.Get<half>()[4096];
        LocalTensor<half> kIn1 = ubPoolA.Get<half>()[8192];
        LocalTensor<half> kOut1 = ubPoolA.Get<half>()[12288];
        LocalTensor<half> cos0 = ubSmall.Get<half>()[0];
        LocalTensor<half> sin0 = ubSmall.Get<half>()[512];
        LocalTensor<half> cos1 = ubSmall.Get<half>()[1024];
        LocalTensor<half> sin1 = ubSmall.Get<half>()[1536];
        LocalTensor<float> scTmp = ubSmall.Get<float>()[1024];

        const uint32_t nBatches = (S + tokBatch - 1U) / tokBatch;
        if (nBatches == 0U)
            return;

        {
            const uint32_t sCur0 = (tokBatch <= S) ? tokBatch : S;
            DataCopy(cos0, cosGm[0], sCur0 * ropeDim);
            DataCopy(sin0, sinGm[0], sCur0 * ropeDim);
            DataCopy(qIn0, qGm[0], sCur0 * qDim);
            DataCopy(kIn0, kGm[0], sCur0 * kDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t bi = 0; bi < nBatches; ++bi) {
            const uint32_t slot = bi & 1U;
            const uint32_t s0 = bi * tokBatch;
            const uint32_t sCur = ((s0 + tokBatch) <= S) ? tokBatch : (S - s0);

            if (bi + 1U < nBatches) {
                const uint32_t nSlot = (bi + 1U) & 1U;
                const uint32_t ns0 = (bi + 1U) * tokBatch;
                const uint32_t nsCur = ((ns0 + tokBatch) <= S) ? tokBatch : (S - ns0);
                if (bi + 1U >= 2U) {
                    if (nSlot == 0U)
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                LocalTensor<half> nCos = (nSlot == 0U) ? cos0 : cos1;
                LocalTensor<half> nSin = (nSlot == 0U) ? sin0 : sin1;
                LocalTensor<half> nQIn = (nSlot == 0U) ? qIn0 : qIn1;
                LocalTensor<half> nKIn = (nSlot == 0U) ? kIn0 : kIn1;
                DataCopy(nCos, cosGm[ns0 * ropeDim], nsCur * ropeDim);
                DataCopy(nSin, sinGm[ns0 * ropeDim], nsCur * ropeDim);
                DataCopy(nQIn, qGm[ns0 * qDim], nsCur * qDim);
                DataCopy(nKIn, kGm[ns0 * kDim], nsCur * kDim);
                if (nSlot == 0U)
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (slot == 0U)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (bi >= 2U) {
                if (slot == 0U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }

            LocalTensor<half> cB = (slot == 0U) ? cos0 : cos1;
            LocalTensor<half> sB = (slot == 0U) ? sin0 : sin1;
            LocalTensor<half> qI = (slot == 0U) ? qIn0 : qIn1;
            LocalTensor<half> kI = (slot == 0U) ? kIn0 : kIn1;
            LocalTensor<half> qO = (slot == 0U) ? qOut0 : qOut1;
            LocalTensor<half> kO = (slot == 0U) ? kOut0 : kOut1;

            if (interleaved && D == 64U && ropeDim == 64U) {
                for (uint32_t i = 0; i < sCur; ++i) {
                    __ubuf__ half* c64 = (__ubuf__ half*)cB[i * 64U].GetPhyAddr();
                    __ubuf__ half* s64 = (__ubuf__ half*)sB[i * 64U].GetPhyAddr();
                    VF_CALL<RoPeInterleaved64VF>((__ubuf__ half*)qO[i * qDim].GetPhyAddr(),
                                                 (__ubuf__ half*)qI[i * qDim].GetPhyAddr(), c64, s64, nQ);
                    VF_CALL<RoPeInterleaved64VF>((__ubuf__ half*)kO[i * kDim].GetPhyAddr(),
                                                 (__ubuf__ half*)kI[i * kDim].GetPhyAddr(), c64, s64, nKV);
                }
                if (normAfter && unitGamma) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<RoPeUnitNorm64InPlaceVF>((__ubuf__ half*)qO.GetPhyAddr(),
                                                     (__ubuf__ float*)scTmp.GetPhyAddr(), sCur * nQ, qkEps);
                    VF_CALL<RoPeUnitNorm64InPlaceVF>((__ubuf__ half*)kO.GetPhyAddr(),
                                                     (__ubuf__ float*)scTmp.GetPhyAddr(), sCur * nKV, qkEps);
                }
            } else {
                for (uint32_t i = 0; i < sCur; ++i) {
                    __ubuf__ half* cE = (__ubuf__ half*)cB[i * ropeDim].GetPhyAddr();
                    __ubuf__ half* cO = (__ubuf__ half*)cB[i * ropeDim + halfR].GetPhyAddr();
                    __ubuf__ half* sE = (__ubuf__ half*)sB[i * ropeDim].GetPhyAddr();
                    __ubuf__ half* sO = (__ubuf__ half*)sB[i * ropeDim + halfR].GetPhyAddr();
                    VF_CALL<RoPeHeadsVF<true>>((__ubuf__ half*)qO[i * qDim].GetPhyAddr(),
                                               (__ubuf__ half*)qI[i * qDim].GetPhyAddr(), cE, cO, sE, sO, nQ, D,
                                               ropeDim);
                    VF_CALL<RoPeHeadsVF<true>>((__ubuf__ half*)kO[i * kDim].GetPhyAddr(),
                                               (__ubuf__ half*)kI[i * kDim].GetPhyAddr(), cE, cO, sE, sO, nKV, D,
                                               ropeDim);
                }
            }

            if (bi + 2U < nBatches) {
                if (slot == 0U)
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                else
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }

            if (slot == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(qoGm[s0 * qDim], qO, sCur * qDim);
                DataCopy(koGm[s0 * kDim], kO, sCur * kDim);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(qoGm[s0 * qDim], qO, sCur * qDim);
                DataCopy(koGm[s0 * kDim], kO, sCur * kDim);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (nBatches >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

    // OP 4: Ultra-Fast 128x128 Pure-FP16 Softmax + FP32 Accum GQA Causal FlashAttention!
    __aicore__ inline void RunFlashGroup(const LocalTensor<half>& a1Buf, const LocalTensor<half>& pBuf,
                                         const LocalTensor<half>& b1Buf, const LocalTensor<half>& kL1Base,
                                         const LocalTensor<half>& vL1Base, bool kvCachedInL1, uint32_t kvTile,
                                         const GlobalTensor<half>& kCacheGm, const GlobalTensor<half>& vCacheGm,
                                         const GlobalTensor<half>& outGm, uint32_t kh, uint32_t mRows, uint32_t mPad,
                                         uint32_t D, uint32_t qDim, uint32_t maxSeq, uint32_t pastLen, uint32_t validS,
                                         bool isCausal, uint32_t outBaseQh, bool isSingleToken) {
        RunFlashGroupCommon<false>(a1Buf, pBuf, b1Buf, kL1Base, vL1Base, kvCachedInL1, kvTile, kCacheGm, vCacheGm,
                                   outGm, kh, mRows, mPad, D, qDim, maxSeq, pastLen, validS, isCausal, outBaseQh,
                                   isSingleToken);
    }

    __aicore__ inline void RunGqaFlashAttn(GM_ADDR qBase, GM_ADDR kBase, GM_ADDR vBase, GM_ADDR oBase, GM_ADDR kcBase,
                                           GM_ADDR vcBase, uint32_t S, uint32_t pastLen, uint32_t maxSeq, uint32_t nQ,
                                           uint32_t nKV, uint32_t D, uint32_t qOff, uint32_t kOff, uint32_t vOff,
                                           uint32_t kcOff, uint32_t vcOff, uint32_t outOff, float attnScale,
                                           uint32_t readOnlyKv = 0U) {
        lastA1XOff = 0xFFFFFFFFU;
        const uint32_t qDim = nQ * D;
        const uint32_t kvDim = nKV * D;
        const uint32_t gqaGroup = nQ / nKV;
        const uint32_t totalLen = pastLen + S;

        GlobalTensor<half> qGm, kGm, vGm, kCacheGm, vCacheGm, outGm;
        qGm.SetGlobalBuffer((__gm__ half*)(qBase + qOff), S * qDim);
        kGm.SetGlobalBuffer((__gm__ half*)(kBase + kOff), S * kvDim);
        vGm.SetGlobalBuffer((__gm__ half*)(vBase + vOff), S * kvDim);
        kCacheGm.SetGlobalBuffer((__gm__ half*)(kcBase + kcOff), nKV * maxSeq * D);
        vCacheGm.SetGlobalBuffer((__gm__ half*)(vcBase + vcOff), nKV * maxSeq * D);
        outGm.SetGlobalBuffer((__gm__ half*)(oBase + outOff), S * qDim);

        // Full 456 KB bufL1Main (233,472 halfs):
        //   kL1   [0      .. 65535]  (128 KB: up to 512x128 or 256x256!)
        //   vL1   [65536  .. 131071] (128 KB: up to 512x128 or 256x256!)
        //   a1Buf [131072 .. 147455] (32 KB: up to 128x128 or 32x256!)
        //   pBuf  [147456 .. 163839] (32 KB: up to 128x128!)
        //   b1Buf [163840 .. 196607] (64 KB: 128x128 or 64x256 fallback)
        LocalTensor<half> l1All = bufL1Main.Get<half>();
        LocalTensor<half> kL1 = l1All[0];
        LocalTensor<half> vL1 = l1All[65536];
        LocalTensor<half> a1Buf = l1All[131072];
        LocalTensor<half> pBuf = l1All[147456];
        LocalTensor<half> b1Buf = l1All[163840];

        LocalTensor<half> vecIn = ubPoolC.Get<half>();

        constexpr bool isSingleTok = false;
        const uint32_t kvTile = (!isSingleTok && D <= 128U) ? 128U : 64U;
        const uint32_t kvTileElems = kvTile * D;
        const uint32_t qChunk = (D >= 256U) ? 32U : ((!isSingleTok && D <= 128U) ? 128U : 64U);
        const bool canCacheKvL1 = (!isSingleTok) && ((((totalLen + kvTile - 1U) / kvTile) * kvTileElems) <= 65536U);
        const bool directKvToL1 =
            (readOnlyKv == 0U) && canCacheKvL1 && (pastLen == 0U) && (S > 1U) && (kvTileElems <= 16384U);

        const half attnScaleH = static_cast<half>(attnScale);
        LocalTensor<half> qKeepUb = ubPoolB.Get<half>(); // 32 KB unused by RunFlashGroup when isSingleTok!

        // Chunked K/V cache write (works for any S >= 1; skipped on directKvToL1 or readOnlyKv!)
        const uint32_t kvCopyChunk = 16384U / D; // 256 for D=64, 128 for D=128, 64 for D=256
        if (!directKvToL1 && (readOnlyKv == 0U)) {
            for (uint32_t s0 = 0; s0 < S; s0 += kvCopyChunk) {
                const uint32_t sCur = ((s0 + kvCopyChunk) <= S) ? kvCopyChunk : (S - s0);
                DataCopyParams gatherP;
                gatherP.blockCount = static_cast<uint16_t>(sCur);
                gatherP.blockLen = static_cast<uint16_t>((D * sizeof(half)) / 32U);
                gatherP.srcStride = static_cast<uint16_t>(((kvDim - D) * sizeof(half)) / 32U);
                gatherP.dstStride = 0;
                for (uint32_t kh = 0; kh < nKV; ++kh) {
                    DataCopy(vecIn, kGm[s0 * kvDim + kh * D], gatherP);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopy(kCacheGm[(kh * maxSeq + pastLen + s0) * D], vecIn, sCur * D);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                    DataCopy(vecIn, vGm[s0 * kvDim + kh * D], gatherP);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopy(vCacheGm[(kh * maxSeq + pastLen + s0) * D], vecIn, sCur * D);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        // Unified single RunFlashGroup call site (saves ~10 KB AI Core I-cache!)
        for (uint32_t kh = 0; kh < nKV; ++kh) {
            if (directKvToL1) {
                for (uint32_t kv0 = 0; kv0 < S; kv0 += kvTile) {
                    const uint32_t kCur = ((kv0 + kvTile) <= S) ? kvTile : (S - kv0);
                    const uint32_t tileIdx = (kvTile == 128U) ? (kv0 >> 7U) : (kv0 >> 6U);
                    DataCopyParams gatherP;
                    gatherP.blockCount = static_cast<uint16_t>(kCur);
                    gatherP.blockLen = static_cast<uint16_t>((D * sizeof(half)) / 32U);
                    gatherP.srcStride = static_cast<uint16_t>(((kvDim - D) * sizeof(half)) / 32U);
                    gatherP.dstStride = 0;
                    Nd2NzParams kvNd2Nz;
                    kvNd2Nz.ndNum = 1;
                    kvNd2Nz.nValue = static_cast<uint16_t>(kvTile);
                    kvNd2Nz.dValue = static_cast<uint16_t>(D);
                    kvNd2Nz.srcNdMatrixStride = 0;
                    kvNd2Nz.srcDValue = static_cast<uint16_t>(D);
                    kvNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kvTile);
                    kvNd2Nz.dstNzNStride = 1;
                    kvNd2Nz.dstNzMatrixStride = 0;

                    DataCopy(vecIn, kGm[kv0 * kvDim + kh * D], gatherP);
                    if (kCur < kvTile) {
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        Duplicate(vecIn[kCur * D], static_cast<half>(0.0f), (kvTile - kCur) * D);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    } else {
                        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    }
                    DataCopy(kCacheGm[(kh * maxSeq + kv0) * D], vecIn, kCur * D);
                    DataCopy(kL1[tileIdx * kvTileElems], vecIn, kvNd2Nz);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                    DataCopy(vecIn, vGm[kv0 * kvDim + kh * D], gatherP);
                    if (kCur < kvTile) {
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        Duplicate(vecIn[kCur * D], static_cast<half>(0.0f), (kvTile - kCur) * D);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    } else {
                        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    }
                    DataCopy(vCacheGm[(kh * maxSeq + kv0) * D], vecIn, kCur * D);
                    DataCopy(vL1[tileIdx * kvTileElems], vecIn, kvNd2Nz);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                PipeBarrier<PIPE_ALL>();
            } else if (canCacheKvL1) {
                for (uint32_t kv0 = 0; kv0 < totalLen; kv0 += kvTile) {
                    const uint32_t kCur = ((kv0 + kvTile) <= totalLen) ? kvTile : (totalLen - kv0);
                    const uint32_t tileIdx = (kvTile == 128U) ? (kv0 >> 7U) : (kv0 >> 6U);
                    Nd2NzParams kvNd2Nz;
                    kvNd2Nz.ndNum = 1;
                    kvNd2Nz.nValue = static_cast<uint16_t>(kCur);
                    kvNd2Nz.dValue = static_cast<uint16_t>(D);
                    kvNd2Nz.srcNdMatrixStride = 0;
                    kvNd2Nz.srcDValue = static_cast<uint16_t>(D);
                    kvNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kvTile);
                    kvNd2Nz.dstNzNStride = 1;
                    kvNd2Nz.dstNzMatrixStride = 0;
                    if (kCur < kvTile) {
                        Duplicate(vecIn, static_cast<half>(0.0f), kvTile * D);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        DataCopyParams zParams;
                        zParams.blockCount = 1;
                        zParams.blockLen = static_cast<uint16_t>((kvTile * D * sizeof(half)) / 32U);
                        zParams.srcStride = 0;
                        zParams.dstStride = 0;
                        DataCopy(kL1[tileIdx * kvTileElems], vecIn, zParams);
                        DataCopy(vL1[tileIdx * kvTileElems], vecIn, zParams);
                        PipeBarrier<PIPE_ALL>();
                    }
                    DataCopy(kL1[tileIdx * kvTileElems], kCacheGm[(kh * maxSeq + kv0) * D], kvNd2Nz);
                    DataCopy(vL1[tileIdx * kvTileElems], vCacheGm[(kh * maxSeq + kv0) * D], kvNd2Nz);
                }
                PipeBarrier<PIPE_ALL>();
            }

            const uint32_t gCount = isSingleTok ? 1U : gqaGroup;
            for (uint32_t g = 0; g < gCount; ++g) {
                const uint32_t qh = kh * gqaGroup + g;
                for (uint32_t q0 = 0; q0 < S; q0 += qChunk) {
                    uint32_t mRows, mPad, curPast, validS, outBaseQh;
                    bool isCausal;
                    if (isSingleTok) {
                        const uint32_t baseQh = kh * gqaGroup;
                        Nd2NzParams qNd2Nz;
                        qNd2Nz.ndNum = 1;
                        qNd2Nz.nValue = static_cast<uint16_t>(gqaGroup);
                        qNd2Nz.dValue = static_cast<uint16_t>(D);
                        qNd2Nz.srcNdMatrixStride = 0;
                        qNd2Nz.srcDValue = static_cast<uint16_t>(D);
                        qNd2Nz.dstNzC0Stride = 16;
                        qNd2Nz.dstNzNStride = 1;
                        qNd2Nz.dstNzMatrixStride = 0;
                        DataCopy(a1Buf, qKeepUb[baseQh * D], qNd2Nz);
                        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                        mRows = gqaGroup;
                        mPad = 16U;
                        curPast = pastLen;
                        validS = 1U;
                        isCausal = false;
                        outBaseQh = baseQh;
                    } else {
                        const uint32_t curS = ((q0 + qChunk) <= S) ? qChunk : (S - q0);
                        mRows = curS;
                        mPad = ((curS + 15U) / 16U) * 16U;
                        curPast = pastLen + q0;
                        validS = curS;
                        isCausal = true;
                        outBaseQh = qh;

                        DataCopyParams gatherQ;
                        gatherQ.blockCount = static_cast<uint16_t>(curS);
                        gatherQ.blockLen = static_cast<uint16_t>((D * sizeof(half)) / 32U);
                        gatherQ.srcStride = static_cast<uint16_t>(((qDim - D) * sizeof(half)) / 32U);
                        gatherQ.dstStride = 0;
                        DataCopy(vecIn, qGm[q0 * qDim + qh * D], gatherQ);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        Muls(vecIn, vecIn, attnScaleH, curS * D);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                        Nd2NzParams qNd2Nz;
                        qNd2Nz.ndNum = 1;
                        qNd2Nz.nValue = static_cast<uint16_t>(curS);
                        qNd2Nz.dValue = static_cast<uint16_t>(D);
                        qNd2Nz.srcNdMatrixStride = 0;
                        qNd2Nz.srcDValue = static_cast<uint16_t>(D);
                        qNd2Nz.dstNzC0Stride = static_cast<uint16_t>(mPad);
                        qNd2Nz.dstNzNStride = 1;
                        qNd2Nz.dstNzMatrixStride = 0;
                        DataCopy(a1Buf, vecIn, qNd2Nz);
                        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID1);
                    }

                    RunFlashGroup(a1Buf, pBuf, b1Buf, kL1, vL1, canCacheKvL1, kvTile, kCacheGm, vCacheGm,
                                  outGm[q0 * qDim], kh, mRows, mPad, D, qDim, maxSeq, curPast, validS, isCausal,
                                  outBaseQh, isSingleTok);
                }
            }
        }
    }

    // OP 5/6/7: Double-buffered Zero-Stall In-Register BinaryOpVF (kTile=8192 halfs, ZERO temp UB!)
    __aicore__ inline void RunBinary(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR outBase, uint32_t kind, uint32_t total,
                                     uint32_t aOff, uint32_t bOff, uint32_t yOff) {
        if (outBase == lastA1XBase && yOff == lastA1XOff) {
            lastA1XOff = 0xFFFFFFFFU;
        }
        RunBinaryCommon(in0Base, in1Base, outBase, kind, total, aOff, bOff, yOff);
    }

    // OP 10: Vectorized MoE Sigmoid + Bias + Top-K Router (100% NPU-resident, TopK64RowsVF for E <= 64!)
    __aicore__ inline void RunMoeTopKRoute(GM_ADDR logitsBase, GM_ADDR probsBase, GM_ADDR idsBase, GM_ADDR biasBase,
                                           uint32_t S, uint32_t E, uint32_t topK, uint32_t logitsOff, uint32_t biasOff,
                                           uint32_t probsOff, uint32_t idsOff) {
        lastA1XOff = 0xFFFFFFFFU;
        RunMoeTopKRouteCommon(logitsBase, probsBase, idsBase, biasBase, S, E, topK, logitsOff, biasOff, probsOff,
                              idsOff);
    }

    // OP 11a: Ultra-Fast Decode (S==1) Zero-Bubble Continuous Ping-Pong MoE GEMV across all topK experts!
    //   Supports 2-pass UB-resident gate_up + down_proj MLP fusion (zero midY DDR round-trip, cross-pass 32KB
    //   prefetch)!

    // OP 13: 6-Slot Ring-Buffered L1-Overlapped (PIPE_V Unpack || PIPE_M MMAD.s8) W4A8 Prefill!
    __aicore__ inline void RunL1CachedInt8Prefill(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, GM_ADDR scBase,
                                                  uint32_t M, uint32_t K, uint32_t N, uint32_t xOff, uint32_t wOff,
                                                  uint32_t sOff, int32_t bOff, uint32_t yOff, int32_t zOff,
                                                  uint32_t flags, uint32_t w8MetaOff, uint32_t scOff) {
        lastA1XOff = 0xFFFFFFFFU;

        if (M == 0U || K == 0U || K > 3072U || (K & 127U) != 0U || N == 0U) {
            return;
        }
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const bool hasZero = (zOff >= 0);
        const uint32_t nTile = 128U;
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t nPadTotal = nTiles * nTile;
        const uint32_t kTiles128 = K >> 7U;
        const uint32_t kTiles64 = K >> 6U;
        const uint32_t outRowElems = fuseSwiGLU ? (N >> 1U) : N;
        const uint32_t szStride = hasZero ? 256U : 128U;

        GlobalTensor<half> xGm, sGm, invS64Gm, szGm, bGm, yGm, q8RatioGm;
        GlobalTensor<uint8_t> w4Gm;
        GlobalTensor<int8_t> w8Gm, q8ScratchGm;
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), M * K);
        if constexpr (true) {
            w4Gm.SetGlobalBuffer((__gm__ uint8_t*)(wBase + wOff), nTiles * kTiles64 * 4096U);
            szGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nTiles * kTiles64 * szStride);
            sGm.SetGlobalBuffer((__gm__ half*)(wBase + w8MetaOff), nPadTotal);
            invS64Gm.SetGlobalBuffer((__gm__ half*)(wBase + w8MetaOff + nPadTotal * 2U), nPadTotal);
        } else {
            w8Gm.SetGlobalBuffer((__gm__ int8_t*)(wBase + wOff), nTiles * kTiles128 * 16384U);
            sGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nPadTotal);
        }
        if (bOff >= 0) {
            bGm.SetGlobalBuffer((__gm__ half*)(wBase + static_cast<uint32_t>(bOff)), nPadTotal);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(yBase + yOff), M * outRowElems);
        q8ScratchGm.SetGlobalBuffer((__gm__ int8_t*)(scBase + scOff), 1572864U);      // [0 .. 1.50 MiB)
        q8RatioGm.SetGlobalBuffer((__gm__ half*)(scBase + scOff + 1572864U), 65536U); // [1.50 MiB .. 1.625 MiB)

        // L1 partitioning (466,944 B bufL1Main):
        //   [0       .. 393215] b1Cache (384 KB: full [128, K<=3072] INT8 zN weights!)
        //   [393216  .. 425983] a1Slot0 (32 KB: 2x kTile=128 Nz A stream!)
        //   [425984  .. 458751] a1Slot1 (32 KB: 2x kTile=128 Nz A stream!)
        //   [458752  .. 462847] deqL1_0 (4 KB: 512 uint64_t VDEQF16 table)
        //   [462848  .. 466943] deqL1_1 (4 KB: 512 uint64_t VDEQF16 table)
        LocalTensor<int8_t> b1Cache = bufL1Main.Get<int8_t>()[0];
        LocalTensor<int8_t> a1Slot0 = bufL1Main.Get<int8_t>()[393216];
        LocalTensor<int8_t> a1Slot1 = bufL1Main.Get<int8_t>()[425984];
        LocalTensor<uint64_t> deqL1_0 = bufL1Main.Get<uint64_t>()[57344];
        LocalTensor<uint64_t> deqL1_1 = bufL1Main.Get<uint64_t>()[57856];
        LocalTensor<int8_t> a2Slot0 = bufA2.Get<int8_t>();
        LocalTensor<int8_t> a2Slot1 = bufA2.Get<int8_t>()[16384];
        LocalTensor<int8_t> b2Slot0 = bufB2.Get<int8_t>();
        LocalTensor<int8_t> b2Slot1 = bufB2.Get<int8_t>()[16384];

        for (uint32_t mPass0 = 0; mPass0 < M; mPass0 += 512U) {
            const uint32_t mPass = ((mPass0 + 512U) <= M) ? 512U : (M - mPass0);
            const uint32_t mChunks = (mPass + 127U) >> 7U;
            const uint32_t q8Mode = 2U;
            const bool canHitGmQ8 = (M <= 512U);
            const bool gmQ8Hit = canHitGmQ8 && (lastGmQ8Mode == q8Mode) && (xBase == lastGmQ8XBase) &&
                                 (xOff == lastGmQ8XOff) && (M == lastGmQ8M) && (K == lastGmQ8K);

            float globalRefScale = gmQ8Hit ? lastGmQ8GlobalScale : 1e-7f;
            if (!gmQ8Hit) {
                LocalTensor<half> xHalf = ubPoolA.Get<half>();
                LocalTensor<half> qHalf = ubPoolB.Get<half>();
                LocalTensor<int8_t> q8Ub = ubPoolC.Get<int8_t>();
                LocalTensor<float> actScale8 = ubSmall.Get<float>()[0]; // up to 512*8? No, chunked 128*8 = 4 KB!
                LocalTensor<half> invTmp16 = ubSmall.Get<half>()[4096];
                const uint32_t batchR = ((16384U / K) < 8U) ? (16384U / K) : 8U;
                globalRefScale = 1e-7f;

                LocalTensor<float> allScales = ubPoolB.Get<float>()[4096]; // upper 16 KB of ubPoolB!
                for (uint32_t mIdx = 0; mIdx < mChunks; ++mIdx) {
                    const uint32_t cRow0 = mIdx * 128U;
                    const uint32_t mCur = ((cRow0 + 128U) <= mPass) ? 128U : (mPass - cRow0);
                    const bool dualS = (mCur > 64U);
                    const uint32_t mSub0 = dualS ? 64U : mCur;
                    const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
                    const uint32_t mSub1 = dualS ? (mCur - 64U) : 0U;
                    const uint32_t mPad1 = dualS ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
                    const uint32_t chunkK128Bytes = (mPad0 + mPad1) * 128U;
                    const uint32_t chunkGmBase = mIdx * 393216U;

                    for (uint32_t r0 = 0; r0 < mCur; r0 += batchR) {
                        const uint32_t rCur = ((r0 + batchR) <= mCur) ? batchR : (mCur - r0);
                        const uint32_t elems = rCur * K;
                        DataCopy(xHalf, xGm[(mPass0 + cRow0 + r0) * K], elems);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        VF_CALL<QuantPermRowsFp16ToS8VF>(
                            (__ubuf__ int8_t*)q8Ub.GetPhyAddr(), (__ubuf__ float*)actScale8[r0 * 8U].GetPhyAddr(),
                            (__ubuf__ half*)invTmp16.GetPhyAddr(), (__ubuf__ half*)xHalf.GetPhyAddr(), rCur, K);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                        DataCopyParams ub2gm;
                        ub2gm.blockCount = static_cast<uint16_t>(kTiles128);
                        ub2gm.blockLen = 1U;
                        ub2gm.srcStride = 3U;
                        ub2gm.dstStride = static_cast<uint16_t>((chunkK128Bytes >> 5U) - 1U);
                        for (uint32_t k = 0; k < rCur; ++k) {
                            const uint32_t r = r0 + k;
                            const bool inS1 = (r >= 64U);
                            const uint32_t rLoc = inS1 ? (r - 64U) : r;
                            const uint32_t cPad = inS1 ? mPad1 : mPad0;
                            const uint32_t sOffBytes = inS1 ? (mPad0 * 128U) : 0U;
                            for (uint32_t f = 0; f < 4U; ++f) {
                                DataCopy(q8ScratchGm[chunkGmBase + sOffBytes + f * cPad * 32U + rLoc * 32U],
                                         q8Ub[k * K + f * 32U], ub2gm);
                            }
                        }
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    for (uint32_t r = 0; r < mCur; ++r) {
                        const float sc = actScale8.GetValue(r * 8U);
                        allScales.SetValue(cRow0 + r, sc);
                        if (sc > globalRefScale)
                            globalRefScale = sc;
                    }
                }
                const float invGlobal = 1.0f / globalRefScale;
                LocalTensor<half> actRatio16 = ubSmall.Get<half>()[2048]; // 128 * 16 halfs = 4 KB
                for (uint32_t mIdx = 0; mIdx < mChunks; ++mIdx) {
                    const uint32_t cRow0 = mIdx * 128U;
                    const uint32_t mCur = ((cRow0 + 128U) <= mPass) ? 128U : (mPass - cRow0);
                    for (uint32_t r = 0; r < mCur; ++r) {
                        actRatio16.SetValue(r * 16U, static_cast<half>(allScales.GetValue(cRow0 + r) * invGlobal));
                    }
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    DataCopy(q8RatioGm[mIdx * 2048U], actRatio16, 2048U);
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
                PipeBarrier<PIPE_ALL>();
            }

            LocalTensor<half> yUb0 = ubPoolA.Get<half>();       // [0..16383 B] (64x128 half)
            LocalTensor<half> yUb1 = ubPoolA.Get<half>()[8192]; // [16384..32767 B] (64x128 half)
            LocalTensor<uint8_t> wIn4 = ubPoolB.Get<uint8_t>()[0];
            LocalTensor<int8_t> wS8_0 = ubPoolC.Get<int8_t>()[0];
            LocalTensor<int8_t> wS8_1 = ubPoolC.Get<int8_t>()[8192];
            LocalTensor<half> sAllHalf = ubPoolC.Get<half>()[0];
            LocalTensor<float> deqUbF32 = ubPoolC.Get<float>()[7168]; // [28672..32767 B]
            LocalTensor<half> szB0 = ubSmall.Get<half>()[0];
            LocalTensor<half> actRatio16 = ubSmall.Get<half>()[2048]; // [4096..8191 B] (128x16 half)
            LocalTensor<half> tmpHalfChunk = ubSmall.Get<half>()[4224];
            LocalTensor<half> biasHalfChunk = ubSmall.Get<half>()[4736];
            LocalTensor<half> invS64Slot0 = ubSmall.Get<half>()[5248];
            LocalTensor<half> invS64Slot1 = ubSmall.Get<half>()[5376];

            const uint32_t kBurst4 = 8U;
            const uint32_t gTiles4 = (kTiles64 + kBurst4 - 1U) / kBurst4;
            const uint32_t earlyLim = ((6U - gTiles4) < gTiles4) ? (6U - gTiles4) : gTiles4;
            bool a1Dirty0 = false, a1Dirty1 = false;
            bool ratioDirty = false;
            bool pendingMte3 = false;

            if (nTiles > 0U) {
                DataCopy(invS64Slot0, invS64Gm[0], nTile);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            for (uint32_t ni = 0; ni < nTiles; ++ni) {
                const uint32_t n0 = ni * nTile;
                const uint32_t nValid = ((n0 + nTile) <= N) ? nTile : (N - n0);
                const uint32_t batchIdx = ni >> 2U;
                const uint32_t subNi = ni & 3U;
                const uint32_t bankId = batchIdx & 1U;
                LocalTensor<uint64_t> curDeqL1 = (bankId == 0U) ? deqL1_0 : deqL1_1;

                if (subNi == 0U) {
                    LoadVdeqBatchToL1(sAllHalf, tmpHalfChunk, deqUbF32, curDeqL1, sGm, false, nPadTotal, n0,
                                      globalRefScale, (batchIdx >= 2U), bankId);
                    if (bOff >= 0) {
                        const uint32_t nRem = nPadTotal - n0;
                        const uint32_t batchN = (nRem >= 512U) ? 512U : nRem;
                        DataCopy(biasHalfChunk, bGm[n0], batchN);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }
                }

                const bool hasNextNi = (ni + 1U) < nTiles;
                LocalTensor<half> invS64Cur = ((ni & 1U) == 0U) ? invS64Slot0 : invS64Slot1;
                LocalTensor<half> invS64Next = (((ni + 1U) & 1U) == 0U) ? invS64Slot0 : invS64Slot1;
                uint32_t nextUnpackedGi = 0U;
                if (hasNextNi) {
                    DataCopy(invS64Next, invS64Gm[(ni + 1U) * nTile], nTile);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }

                // Step 2B: Blast through all mChunks (0..3 for M=512) reusing b1Cache in L1 on 9.833 TOPS MMAD.s8!
                for (uint32_t mIdx = 0; mIdx < mChunks; ++mIdx) {
                    const uint32_t cRow0 = mIdx * 128U;
                    const uint32_t mCur = ((cRow0 + 128U) <= mPass) ? 128U : (mPass - cRow0);
                    const bool dualS = (mCur > 64U);
                    const uint32_t mSub0 = dualS ? 64U : mCur;
                    const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
                    const uint32_t mBlocks0 = mPad0 >> 4U;
                    const uint32_t mSub1 = dualS ? (mCur - 64U) : 0U;
                    const uint32_t mPad1 = dualS ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
                    const uint32_t mBlocks1 = mPad1 >> 4U;
                    const uint32_t chunkK128Bytes = (mPad0 + mPad1) * 128U;
                    const uint32_t slab1OffBytes = mPad0 * 128U;
                    const uint32_t chunkGmBase = mIdx * 393216U;
                    const bool isLastM = (mIdx + 1U == mChunks);

                    // Stream A in pairs of kTile=128 (up to 32 KB per slot) overlapped with MMAD.s8 & prev MTE3!
                    const uint32_t aStep = 2U;
                    const uint32_t aGroups = (kTiles128 + aStep - 1U) / aStep;
                    {
                        if (a1Dirty0) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            a1Dirty0 = false;
                        }
                        const uint32_t aCnt0 = (kTiles128 >= aStep) ? aStep : kTiles128;
                        DataCopy(a1Slot0, q8ScratchGm[chunkGmBase], aCnt0 * chunkK128Bytes);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    }

                    LocalTensor<int32_t> c1_0 = outQueueCO1.AllocTensor<int32_t>();
                    LocalTensor<int32_t> c1_1;
                    if (dualS) {
                        c1_1 = outQueueCO1.AllocTensor<int32_t>();
                    }

                    uint32_t ping = 0U;
                    for (uint32_t ag = 0; ag <= aGroups; ++ag) {
                        bool didStepUnpack = false;
                        while (!didStepUnpack || (isLastM && ag == aGroups)) {
                            const bool unpackCurNi =
                                (!didStepUnpack) && (ni == 0U) && (mIdx == 0U) && (ag < aGroups) && ((ag & 1U) == 0U);
                            const bool unpackNextNi = (!unpackCurNi) && hasNextNi && (ag == aGroups) &&
                                                      (nextUnpackedGi < gTiles4) &&
                                                      (isLastM || (!didStepUnpack && (nextUnpackedGi < earlyLim)));
                            const bool waitMte1ForRing = unpackNextNi && (nextUnpackedGi == earlyLim);
                            if (!unpackCurNi && !unpackNextNi) {
                                break;
                            }
                            const uint32_t uNi = unpackCurNi ? 0U : (ni + 1U);
                            const uint32_t uGi = unpackCurNi ? (ag >> 1U) : nextUnpackedGi;
                            const uint32_t uSlot = (uNi * gTiles4 + uGi) % 6U;
                            const uint32_t uKi0 = uGi * 8U;
                            const uint32_t uKCnt = ((uKi0 + 8U) <= kTiles64) ? 8U : (kTiles64 - uKi0);
                            const uint32_t uTileBase = uNi * kTiles64 + uKi0;
                            LocalTensor<half> uInv = unpackCurNi ? invS64Cur : invS64Next;

                            DataCopy(wIn4, w4Gm[uTileBase * 4096U], uKCnt * 4096U);
                            DataCopy(szB0, szGm[uTileBase * szStride], uKCnt * szStride);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            if (waitMte1ForRing) {
                                SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
                                WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
                            }
                            for (uint32_t ug = 0; ug < uKCnt; ++ug) {
                                const uint32_t up = ug & 1U;
                                LocalTensor<int8_t> wS8Cur = (up == 0U) ? wS8_0 : wS8_1;
                                if (ug >= 2U) {
                                    if (up == 0U)
                                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                    else
                                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                                }
                                if (hasZero) {
                                    VF_CALL<UnpackW4TileToS8VF<true>>(
                                        (__ubuf__ int8_t*)wS8Cur.GetPhyAddr(),
                                        (__ubuf__ uint8_t*)wIn4[ug * 256U].GetPhyAddr(),
                                        (__ubuf__ half*)szB0[ug * 8U].GetPhyAddr(),
                                        (__ubuf__ half*)szB0[uKCnt * 128U + ug * 128U].GetPhyAddr(),
                                        (__ubuf__ half*)uInv.GetPhyAddr(), uKCnt);
                                } else {
                                    VF_CALL<UnpackW4TileToS8VF<false>>((__ubuf__ int8_t*)wS8Cur.GetPhyAddr(),
                                                                       (__ubuf__ uint8_t*)wIn4[ug * 256U].GetPhyAddr(),
                                                                       (__ubuf__ half*)szB0[ug * 8U].GetPhyAddr(),
                                                                       nullptr, (__ubuf__ half*)uInv.GetPhyAddr(),
                                                                       uKCnt);
                                }
                                if (up == 0U) {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                    DataCopy(b1Cache[uSlot * 65536U + ug * 8192U], wS8Cur, 8192U);
                                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                } else {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                                    DataCopy(b1Cache[uSlot * 65536U + ug * 8192U], wS8Cur, 8192U);
                                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                                }
                            }
                            if (uKCnt >= 1U)
                                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                            if (uKCnt >= 2U)
                                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            if (unpackCurNi) {
                                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            } else {
                                ++nextUnpackedGi;
                            }
                            didStepUnpack = true;
                        }
                        if (ag == aGroups) {
                            break;
                        }

                        const uint32_t ki0 = ag * aStep;
                        const uint32_t aCnt = ((ki0 + aStep) <= kTiles128) ? aStep : (kTiles128 - ki0);
                        const uint32_t curASlot = ag & 1U;
                        const uint32_t nextASlot = (ag + 1U) & 1U;

                        if (ag + 1U < aGroups) {
                            const uint32_t nKi0 = (ag + 1U) * aStep;
                            const uint32_t nACnt = ((nKi0 + aStep) <= kTiles128) ? aStep : (kTiles128 - nKi0);
                            if (nextASlot == 0U) {
                                if (a1Dirty0) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                    a1Dirty0 = false;
                                }
                            } else {
                                if (a1Dirty1) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                                    a1Dirty1 = false;
                                }
                            }
                            DataCopy((nextASlot == 0U) ? a1Slot0 : a1Slot1,
                                     q8ScratchGm[chunkGmBase + nKi0 * chunkK128Bytes], nACnt * chunkK128Bytes);
                            if (nextASlot == 0U)
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        }

                        if (curASlot == 0U)
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        else
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        LocalTensor<int8_t> a1Cur = (curASlot == 0U) ? a1Slot0 : a1Slot1;

                        for (uint32_t g = 0; g < aCnt; ++g) {
                            const uint32_t ki = ki0 + g;
                            const uint32_t rSlot = (ni * gTiles4 + (ki >> 2U)) % 6U;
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
                            LoadData(b2Cur, b1Cache[rSlot * 65536U + (ki & 3U) * 16384U], loadB);
                            LoadData2DParamsV2 loadA0(0, 0, 1, static_cast<uint16_t>(4U * mBlocks0), 1, 1, false, 0);
                            LoadData(a2Cur[0], a1Cur[g * chunkK128Bytes], loadA0);
                            if (dualS) {
                                LoadData2DParamsV2 loadA1(0, 0, 1, static_cast<uint16_t>(4U * mBlocks1), 1, 1, false,
                                                          0);
                                LoadData(a2Cur[8192], a1Cur[g * chunkK128Bytes + slab1OffBytes], loadA1);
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
                            mm0.k = 128U;
                            mm0.cmatrixInitVal = (ki == 0U);
                            mm0.cmatrixSource = false;
                            Mmad(c1_0, a2Cur[0], b2Cur, mm0);
                            if (dualS) {
                                MmadParams mm1;
                                mm1.m = static_cast<uint16_t>(mPad1);
                                mm1.n = static_cast<uint16_t>(nTile);
                                mm1.k = 128U;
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
                        if (curASlot == 0U) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            a1Dirty0 = true;
                        } else {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                            a1Dirty1 = true;
                        }
                    }
                    if (ping >= 1U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    if (ping >= 2U)
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);

                    outQueueCO1.EnQue(c1_0);
                    if (dualS) {
                        outQueueCO1.EnQue(c1_1);
                    }

                    if (ratioDirty) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        ratioDirty = false;
                    }
                    DataCopy(actRatio16, q8RatioGm[mIdx * 2048U], 2048U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                    if (pendingMte3) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        pendingMte3 = false;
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
                    if (dualS) {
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
                    if (mIdx + 1U == mChunks && subNi == 3U && (ni + 5U < nTiles)) {
                        if (bankId == 0U)
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        else
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                    VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                (__ubuf__ half*)actRatio16.GetPhyAddr(), mSub0);
                    if (dualS) {
                        VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                    (__ubuf__ half*)actRatio16[64U * 16U].GetPhyAddr(), mSub1);
                    }
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    ratioDirty = true;

                    if (bOff >= 0) {
                        PipeBarrier<PIPE_V>();
                        LocalTensor<half> bCur = biasHalfChunk[subNi * nTile];
                        VF_CALL<AddBiasRowsVF>((__ubuf__ half*)yUb0.GetPhyAddr(), (__ubuf__ half*)bCur.GetPhyAddr(),
                                               mSub0);
                        if (dualS) {
                            VF_CALL<AddBiasRowsVF>((__ubuf__ half*)yUb1.GetPhyAddr(), (__ubuf__ half*)bCur.GetPhyAddr(),
                                                   mSub1);
                        }
                        if (mIdx + 1U == mChunks && subNi == 3U && (ni + 1U < nTiles)) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        }
                    }
                    if (fuseSwiGLU) {
                        PipeBarrier<PIPE_V>();
                        VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                         (__ubuf__ half*)yUb0.GetPhyAddr(), mSub0);
                        if (dualS) {
                            VF_CALL<SwiGluInterleavedRowsVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                             (__ubuf__ half*)yUb1.GetPhyAddr(), mSub1);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

                    const uint32_t outValid = fuseSwiGLU ? (nValid >> 1U) : nValid;
                    const uint32_t srcTileW = fuseSwiGLU ? 64U : nTile;
                    const uint32_t dstCol0 = fuseSwiGLU ? (n0 >> 1U) : n0;
                    const uint32_t rowBase = mPass0 + cRow0;
                    DataCopyParams out0;
                    out0.blockCount = static_cast<uint16_t>(mSub0);
                    out0.blockLen = static_cast<uint16_t>((outValid * sizeof(half)) / 32U);
                    out0.srcStride = static_cast<uint16_t>(((srcTileW - outValid) * sizeof(half)) / 32U);
                    out0.dstStride = static_cast<uint16_t>(((outRowElems - outValid) * sizeof(half)) / 32U);
                    DataCopy(yGm[rowBase * outRowElems + dstCol0], yUb0, out0);
                    if (dualS) {
                        DataCopyParams out1 = out0;
                        out1.blockCount = static_cast<uint16_t>(mSub1);
                        DataCopy(yGm[(rowBase + 64U) * outRowElems + dstCol0], yUb1, out1);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    pendingMte3 = true;
                }
                if (hasNextNi) {
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                }
            }
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                pendingMte3 = false;
            }
            if (ratioDirty) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                ratioDirty = false;
            }
            if (a1Dirty0) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            }
            if (a1Dirty1) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            }
            if (mPass0 + 512U < M) {
                PipeBarrier<PIPE_ALL>();
            }
            if (canHitGmQ8) {
                const uint32_t outBytes = M * outRowElems * 2U;
                const bool clobbersX = (yBase == xBase) && (yOff < (xOff + M * K * 2U)) && ((yOff + outBytes) > xOff);
                if (!clobbersX) {
                    lastGmQ8Mode = q8Mode;
                    lastGmQ8XBase = xBase;
                    lastGmQ8XOff = xOff;
                    lastGmQ8M = M;
                    lastGmQ8K = K;
                    lastGmQ8GlobalScale = globalRefScale;
                } else {
                    lastGmQ8Mode = 0U;
                }
            } else {
                lastGmQ8Mode = 0U;
            }
        }
    }

    // Unified OP 2 + OP 11 Prefill Driver: EXACTLY ONE RunW4A16MatMul call site (saves ~14 KB I-cache!)
    __aicore__ inline void RunMatMulOrMoePrefill(bool isMoePrefill, GM_ADDR s0, GM_ADDR s1, GM_ADDR s2, GM_ADDR s3,
                                                 GM_ADDR s4, GM_ADDR s5, uint32_t p1, uint32_t p2, uint32_t p3,
                                                 uint32_t p4, uint32_t p5, uint32_t p6, int32_t p7, uint32_t p8,
                                                 int32_t p9, uint32_t p10, uint32_t p11, int32_t p12, uint32_t p13,
                                                 float routeScale) {
        const uint32_t S = p1, K = p2, N = p3;
        const uint32_t E = isMoePrefill ? (p4 & 0xFFFFU) : 1U;
        const uint32_t topK = (p4 >> 16U) & 0xFFU;
        const uint32_t flags = (p4 >> 24U) & 0xFFU;
        const bool inputMode1 = ((flags & 1U) != 0U);
        const bool fuseSwiGLU = ((flags & 2U) != 0U);
        const bool routeWeight2 = ((flags & 4U) != 0U);
        const uint32_t outN = fuseSwiGLU ? (N >> 1U) : N;
        const uint32_t wBaseOff = static_cast<uint32_t>(p9);
        const uint32_t expertStride = p10;
        const uint32_t sRelOff = p11;
        const int32_t zRelOff = p12;
        const uint32_t scratchOff = p13;
        const uint32_t scXOff = scratchOff;
        const uint32_t scYOff = scratchOff + 524288U;
        const uint32_t scROff = scratchOff + 1048576U;
        const uint32_t scWOff = scratchOff + 1056768U;
        const uint32_t scOOff = scratchOff + 1073152U;

        GlobalTensor<half> xGm, probsGm, yGm, scXGm, scYGm;
        GlobalTensor<int32_t> idsGm, offGm;
        GlobalTensor<uint16_t> routeGm;
        GlobalTensor<float> wNormGm;
        if (isMoePrefill) {
            lastA1XOff = 0xFFFFFFFFU;
            xGm.SetGlobalBuffer((__gm__ half*)(s0 + p5), inputMode1 ? (S * topK * K) : (S * K));
            idsGm.SetGlobalBuffer((__gm__ int32_t*)(s1 + p6), S * topK);
            if (routeWeight2 && p7 >= 0) {
                probsGm.SetGlobalBuffer((__gm__ half*)(s2 + static_cast<uint32_t>(p7)), S * E);
            }
            yGm.SetGlobalBuffer((__gm__ half*)(s3 + p8), routeWeight2 ? (S * N) : (S * topK * outN));
            scXGm.SetGlobalBuffer((__gm__ half*)(s5 + scXOff), 262144U);
            scYGm.SetGlobalBuffer((__gm__ half*)(s5 + scYOff), 262144U);
            routeGm.SetGlobalBuffer((__gm__ uint16_t*)(s5 + scROff), 4096U);
            wNormGm.SetGlobalBuffer((__gm__ float*)(s5 + scWOff), 4096U);
            offGm.SetGlobalBuffer((__gm__ int32_t*)(s5 + scOOff), 512U);
        }

        // Bound sBlk so nRoutes = sCur * topK <= 4096 (fitting routeGm[4096], wNormGm[4096], and wNormUb[4096])!
        const uint32_t sBlk = (topK > 8U) ? 256U : 512U;
        const uint32_t sLoopEnd = isMoePrefill ? S : 1U;
        for (uint32_t sBase = 0; sBase < sLoopEnd; sBase += sBlk) {
            const uint32_t sCur = isMoePrefill ? (((sBase + sBlk) <= S) ? sBlk : (S - sBase)) : 1U;
            const uint32_t nRoutes = sCur * topK;
            uint32_t expOff[257];
            if (!isMoePrefill) {
                expOff[0] = 0U;
                expOff[1] = 1U;
            } else {
                LocalTensor<int32_t> idsUb = ubPoolB.Get<int32_t>();
                LocalTensor<uint16_t> routeUb = ubPoolC.Get<uint16_t>();
                LocalTensor<int32_t> offUb = ubSmall.Get<int32_t>()[0];
                LocalTensor<int32_t> curUb = ubSmall.Get<int32_t>()[512];
                DataCopy(idsUb, idsGm[sBase * topK], (nRoutes + 7U) & ~7U);
                PipeBarrier<PIPE_ALL>();

                __ubuf__ int32_t* idPtr = (__ubuf__ int32_t*)idsUb.GetPhyAddr();
                __ubuf__ int32_t* ofPtr = (__ubuf__ int32_t*)offUb.GetPhyAddr();
                __ubuf__ int32_t* cuPtr = (__ubuf__ int32_t*)curUb.GetPhyAddr();
                __ubuf__ uint16_t* rtPtr = (__ubuf__ uint16_t*)routeUb.GetPhyAddr();
                for (uint32_t e = 0; e <= E; ++e)
                    ofPtr[e] = 0;
                for (uint32_t r = 0; r < nRoutes; ++r) {
                    const uint32_t e = static_cast<uint32_t>(idPtr[r]);
                    if (e < E)
                        ofPtr[e + 1U] += 1;
                }
                for (uint32_t e = 0; e < E; ++e) {
                    ofPtr[e + 1U] += ofPtr[e];
                    cuPtr[e] = ofPtr[e];
                }
                for (uint32_t t = 0; t < sCur; ++t) {
                    for (uint32_t rk = 0; rk < topK; ++rk) {
                        const uint32_t e = static_cast<uint32_t>(idPtr[t * topK + rk]);
                        if (e < E) {
                            const int32_t pos = cuPtr[e];
                            cuPtr[e] = pos + 1;
                            rtPtr[pos] = static_cast<uint16_t>((t << 4U) | rk);
                        }
                    }
                }
                for (uint32_t e = 0; e <= E; ++e)
                    expOff[e] = static_cast<uint32_t>(ofPtr[e]);
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopy(routeGm[0], routeUb, (nRoutes + 15U) & ~15U);

                if (routeWeight2) {
                    LocalTensor<float> wNormUb = ubPoolA.Get<float>();
                    LocalTensor<float> wNormSortedUb = ubPoolA.Get<float>()[4096]; // byte 16384..24575
                    LocalTensor<half> probUb = ubPoolC.Get<half>();
                    LocalTensor<float> probFUb = ubPoolC.Get<float>()[2048]; // byte 8192 (6144 float!)
                    __ubuf__ float* wnPtr = (__ubuf__ float*)wNormUb.GetPhyAddr();
                    __ubuf__ float* wnSortedPtr = (__ubuf__ float*)wNormSortedUb.GetPhyAddr();
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    const uint32_t pBatch = (E <= 64U) ? 64U : 16U;
                    for (uint32_t t0 = 0; t0 < sCur; t0 += pBatch) {
                        const uint32_t tb = ((t0 + pBatch) <= sCur) ? pBatch : (sCur - t0);
                        const uint32_t nPb = ((tb * E) + 15U) & ~15U;
                        DataCopy(probUb, probsGm[(sBase + t0) * E], nPb);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        Cast(probFUb, probUb, RoundMode::CAST_NONE, nPb);
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        for (uint32_t dt = 0; dt < tb; ++dt) {
                            const uint32_t t = t0 + dt;
                            float sumP = 0.0f;
                            float pTmp[16];
                            for (uint32_t rk = 0; rk < topK; ++rk) {
                                const uint32_t e = static_cast<uint32_t>(idPtr[t * topK + rk]);
                                const float p = probFUb.GetValue(dt * E + e);
                                pTmp[rk] = p;
                                sumP += p;
                            }
                            const float sc = (sumP > 0.0f) ? (routeScale / sumP) : 0.0f;
                            for (uint32_t rk = 0; rk < topK; ++rk)
                                wnPtr[t * topK + rk] = pTmp[rk] * sc;
                        }
                    }
                    // Pre-sort wNorm in exact expert route order ONCE per sBase!
                    DataCopy(routeUb, routeGm[0], (nRoutes + 15U) & ~15U);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    for (uint32_t r = 0; r < nRoutes; ++r) {
                        const uint16_t rv = rtPtr[r];
                        wnSortedPtr[r] = wnPtr[(rv >> 4U) * topK + (rv & 0xFU)];
                    }
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                    DataCopy(wNormGm[0], wNormSortedUb, (nRoutes + 7U) & ~7U);
                    LocalTensor<half> zBuf = ubPoolB.Get<half>();
                    Duplicate(zBuf, static_cast<half>(0.0f), 16384U);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    const uint32_t totalY = sCur * N;
                    for (uint32_t off = 0; off < totalY; off += 16384U) {
                        const uint32_t cur = ((off + 16384U) <= totalY) ? 16384U : (totalY - off);
                        DataCopy(yGm[sBase * N + off], zBuf, cur);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            const uint32_t gBatch = (K <= 128U) ? 128U : ((K <= 1024U) ? 16U : ((K <= 2048U) ? 8U : 4U));
            const uint32_t sBatch =
                (outN <= 128U) ? 128U : ((outN <= 512U) ? 32U : ((outN <= 1024U) ? 16U : ((outN <= 4096U) ? 4U : 1U)));
            const uint32_t aBatch = (N <= 1024U) ? 8U : ((N <= 2048U) ? 4U : ((N <= 4096U) ? 2U : 1U));
            const uint32_t maxKN = (K > N) ? K : N;
            const uint32_t cStep = (maxKN <= 2048U) ? 128U : ((maxKN <= 4096U) ? 64U : ((maxKN <= 8192U) ? 32U : 16U));

            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t rStart = expOff[e];
                const uint32_t cnt = expOff[e + 1U] - rStart;
                if (cnt == 0U)
                    continue;
                const uint32_t eWOff = wBaseOff + e * expertStride;
                const int32_t eZOff =
                    (zRelOff >= 0) ? static_cast<int32_t>(eWOff + static_cast<uint32_t>(zRelOff)) : -1;

                for (uint32_t c0 = 0; c0 < cnt; c0 += cStep) {
                    const uint32_t mSub = isMoePrefill ? (((c0 + cStep) <= cnt) ? cStep : (cnt - c0)) : p1;
                    const uint32_t mPadSub = (mSub + 15U) & ~15U;
                    // Gather directly xGm -> UB -> a1Full (L1 NZ) when mSub in [2..128] & K<=1024,
                    // OR bypass scXGm/scYGm completely via direct Vector GEMV when mSub == 1!
                    const bool singleXDirect = isMoePrefill && (mSub == 1U) && ((K & 15U) == 0U);
                    const bool singleYDirect = singleXDirect && (!routeWeight2) && ((outN & 15U) == 0U);
                    const bool directA1 = isMoePrefill && (mSub > 1U) && (mSub <= 128U) && (K <= 1024U) &&
                                          ((mPadSub * K * 2U) <= 466944U);
                    uint32_t moeXOff = scXOff;
                    uint32_t moeYOff = scYOff;
                    uint16_t rList[128];
                    float wList[128];
                    if (isMoePrefill) {
                        LocalTensor<uint16_t> rChunkUb = ubSmall.Get<uint16_t>()[0];
                        LocalTensor<float> wChunkUb = ubSmall.Get<float>()[256]; // byte 1024 (up to 144 float)
                        const uint32_t rBaseAligned = (rStart + c0) & ~15U;
                        const uint32_t rSkip = (rStart + c0) - rBaseAligned;
                        const uint32_t rLoad = ((rSkip + mSub) + 15U) & ~15U;
                        DataCopy(rChunkUb, routeGm[rBaseAligned], rLoad);
                        const uint32_t wBaseAligned = (rStart + c0) & ~7U;
                        const uint32_t wSkip = (rStart + c0) - wBaseAligned;
                        const uint32_t wLoad = ((wSkip + mSub) + 7U) & ~7U;
                        if (routeWeight2) {
                            DataCopy(wChunkUb, wNormGm[wBaseAligned], wLoad);
                        }
                        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        for (uint32_t j = 0; j < mSub; ++j)
                            rList[j] = rChunkUb.GetValue(rSkip + j);
                        if (routeWeight2) {
                            for (uint32_t j = 0; j < mSub; ++j)
                                wList[j] = wChunkUb.GetValue(wSkip + j);
                        }

                        if (singleXDirect) {
                            const uint16_t rv0 = rList[0];
                            const uint32_t tok0 = rv0 >> 4U;
                            const uint32_t rk0 = rv0 & 0xFU;
                            const uint32_t srcRow0 = inputMode1 ? ((sBase + tok0) * topK + rk0) : (sBase + tok0);
                            moeXOff = p5 + srcRow0 * K * 2U;
                            if (singleYDirect) {
                                moeYOff = p8 + ((sBase + tok0) * topK + rk0) * outN * 2U;
                            }
                        } else {
                            // Double-buffered Gather (ubPoolB / ubPoolC ping-pong -> direct L1 a1Full NZ or scXGm
                            // fallback!)
                            LocalTensor<half> gBuf0 = ubPoolB.Get<half>();
                            LocalTensor<half> gBuf1 = ubPoolC.Get<half>();
                            LocalTensor<half> a1Full = bufL1Main.Get<half>();
                            uint32_t gPing = 0U;
                            for (uint32_t j0 = 0; j0 < mSub; j0 += gBatch) {
                                const uint32_t jCur = ((j0 + gBatch) <= mSub) ? gBatch : (mSub - j0);
                                const uint32_t gp = gPing & 1U;
                                LocalTensor<half> gCur = (gp == 0U) ? gBuf0 : gBuf1;
                                if (gPing >= 2U) {
                                    if (gp == 0U)
                                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    else
                                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                }
                                for (uint32_t dj = 0; dj < jCur; ++dj) {
                                    const uint16_t rv = rList[j0 + dj];
                                    const uint32_t tok = rv >> 4U;
                                    const uint32_t rk = rv & 0xFU;
                                    const uint32_t srcRow = inputMode1 ? ((sBase + tok) * topK + rk) : (sBase + tok);
                                    DataCopy(gCur[dj * K], xGm[srcRow * K], K);
                                }
                                if (gp == 0U) {
                                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                                } else {
                                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                                }
                                if (directA1) {
                                    Nd2NzParams gNd2Nz;
                                    gNd2Nz.ndNum = 1;
                                    gNd2Nz.nValue = static_cast<uint16_t>(jCur);
                                    gNd2Nz.dValue = static_cast<uint16_t>(K);
                                    gNd2Nz.srcNdMatrixStride = 0;
                                    gNd2Nz.srcDValue = static_cast<uint16_t>(K);
                                    gNd2Nz.dstNzC0Stride = static_cast<uint16_t>(mPadSub);
                                    gNd2Nz.dstNzNStride = 1;
                                    gNd2Nz.dstNzMatrixStride = 0;
                                    DataCopy(a1Full[j0 * 16U], gCur, gNd2Nz);
                                } else {
                                    DataCopy(scXGm[j0 * K], gCur, jCur * K);
                                }
                                if (gp == 0U)
                                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                else
                                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                ++gPing;
                            }
                            if (gPing >= 1U)
                                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                            if (gPing >= 2U)
                                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                            if (directA1) {
                                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
                            }
                        }
                    }

                    if (isMoePrefill) {
                        lastA1XOff = 0xFFFFFFFFU;
                    }
                    // SINGLE RunW4A16MatMul call site for BOTH OP 2 AND OP 11 Prefill!
                    RunW4A16MatMul(
                        isMoePrefill ? (singleXDirect ? s0 : s5) : s0, isMoePrefill ? (singleYDirect ? s3 : s5) : s1,
                        isMoePrefill ? s4 : s2, mSub, K, N, isMoePrefill ? moeXOff : p4, isMoePrefill ? eWOff : p5,
                        isMoePrefill ? (eWOff + sRelOff) : p6, isMoePrefill ? -1 : p7, isMoePrefill ? moeYOff : p8,
                        isMoePrefill ? eZOff : p9, isMoePrefill ? (fuseSwiGLU ? 1U : 0U) : p10, directA1);

                    if (isMoePrefill && mSub == 1U) {
                        PipeBarrier<PIPE_ALL>();
                    }
                    if (isMoePrefill && !singleYDirect) {
                        lastGemvXOff = 0xFFFFFFFFU;
                    }

                    if (isMoePrefill && !singleYDirect) {
                        if (!routeWeight2) {
                            // Double-buffered Scatter (ubPoolB / ubPoolC ping-pong!)
                            LocalTensor<half> sBuf0 = ubPoolB.Get<half>();
                            LocalTensor<half> sBuf1 = ubPoolC.Get<half>();
                            uint32_t sPing = 0U;
                            for (uint32_t j0 = 0; j0 < mSub; j0 += sBatch) {
                                const uint32_t jCur = ((j0 + sBatch) <= mSub) ? sBatch : (mSub - j0);
                                const uint32_t sp = sPing & 1U;
                                LocalTensor<half> sCur = (sp == 0U) ? sBuf0 : sBuf1;
                                if (sPing >= 2U) {
                                    if (sp == 0U)
                                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    else
                                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                }
                                DataCopy(sCur, scYGm[j0 * outN], jCur * outN);
                                if (sp == 0U) {
                                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                                } else {
                                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                                }
                                for (uint32_t dj = 0; dj < jCur; ++dj) {
                                    const uint16_t rv = rList[j0 + dj];
                                    const uint32_t tok = rv >> 4U;
                                    const uint32_t rk = rv & 0xFU;
                                    DataCopy(yGm[((sBase + tok) * topK + rk) * outN], sCur[dj * outN], outN);
                                }
                                if (sp == 0U)
                                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                else
                                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                ++sPing;
                            }
                            if (sPing >= 1U)
                                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                            if (sPing >= 2U)
                                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                        } else {
                            // 2-slot ping-pong Scatter-AXPY (MTE2 || V || MTE3 overlap; all tokens in rList are
                            // distinct!)
                            LocalTensor<half> src0 = ubPoolA.Get<half>()[0];
                            LocalTensor<half> dst0 = ubPoolA.Get<half>()[8192];
                            LocalTensor<half> src1 = ubPoolB.Get<half>()[0];
                            LocalTensor<half> dst1 = ubPoolB.Get<half>()[8192];
                            LocalTensor<float> wb0 = ubSmall.Get<float>()[0];
                            LocalTensor<float> wb1 = ubSmall.Get<float>()[256];
                            __ubuf__ float* wb0Ptr = (__ubuf__ float*)wb0.GetPhyAddr();
                            __ubuf__ float* wb1Ptr = (__ubuf__ float*)wb1.GetPhyAddr();
                            const uint32_t nBatches = (mSub + aBatch - 1U) / aBatch;
                            if (nBatches > 0U) {
                                const uint32_t jCur0 = (aBatch <= mSub) ? aBatch : mSub;
                                DataCopy(src0, scYGm[0], jCur0 * N);
                                for (uint32_t dj = 0; dj < jCur0; ++dj) {
                                    const uint32_t tok = rList[dj] >> 4U;
                                    DataCopy(dst0[dj * N], yGm[(sBase + tok) * N], N);
                                    wb0Ptr[dj * 8U] = wList[dj];
                                }
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                                SetFlag<HardEvent::S_V>(EVENT_ID0);
                            }
                            for (uint32_t bi = 0; bi < nBatches; ++bi) {
                                const uint32_t slot = bi & 1U;
                                const uint32_t j0 = bi * aBatch;
                                const uint32_t jCur = ((j0 + aBatch) <= mSub) ? aBatch : (mSub - j0);

                                if (bi + 1U < nBatches) {
                                    const uint32_t nSlot = (bi + 1U) & 1U;
                                    const uint32_t nj0 = (bi + 1U) * aBatch;
                                    const uint32_t njCur = ((nj0 + aBatch) <= mSub) ? aBatch : (mSub - nj0);
                                    if (bi + 1U >= 2U) {
                                        if (nSlot == 0U) {
                                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                                            WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                        } else {
                                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                                            WaitFlag<HardEvent::V_S>(EVENT_ID1);
                                        }
                                    }
                                    LocalTensor<half> nSrc = (nSlot == 0U) ? src0 : src1;
                                    LocalTensor<half> nDst = (nSlot == 0U) ? dst0 : dst1;
                                    __ubuf__ float* nWbPtr = (nSlot == 0U) ? wb0Ptr : wb1Ptr;
                                    DataCopy(nSrc, scYGm[nj0 * N], njCur * N);
                                    for (uint32_t dj = 0; dj < njCur; ++dj) {
                                        const uint32_t tok = rList[nj0 + dj] >> 4U;
                                        DataCopy(nDst[dj * N], yGm[(sBase + tok) * N], N);
                                        nWbPtr[dj * 8U] = wList[nj0 + dj];
                                    }
                                    if (nSlot == 0U) {
                                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                                    } else {
                                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                                        SetFlag<HardEvent::S_V>(EVENT_ID1);
                                    }
                                }

                                if (slot == 0U) {
                                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                                } else {
                                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                                    WaitFlag<HardEvent::S_V>(EVENT_ID1);
                                }
                                LocalTensor<half> curSrc = (slot == 0U) ? src0 : src1;
                                LocalTensor<half> curDst = (slot == 0U) ? dst0 : dst1;
                                LocalTensor<float> curWb = (slot == 0U) ? wb0 : wb1;
                                VF_CALL<ScatterAxpyRowsVF>((__ubuf__ half*)curDst.GetPhyAddr(),
                                                           (__ubuf__ half*)curSrc.GetPhyAddr(),
                                                           (__ubuf__ float*)curWb.GetPhyAddr(), jCur, N);
                                if (bi + 2U < nBatches) {
                                    if (slot == 0U) {
                                        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                                    } else {
                                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                                    }
                                }
                                if (slot == 0U) {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                } else {
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                                }
                                for (uint32_t dj = 0; dj < jCur; ++dj) {
                                    const uint32_t tok = rList[j0 + dj] >> 4U;
                                    DataCopy(yGm[(sBase + tok) * N], curDst[dj * N], N);
                                }
                                if (bi + 2U < nBatches) {
                                    if (slot == 0U)
                                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    else
                                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                                }
                            }
                            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                        }
                    }
                }
            }
        }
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

            lastGemvXOff = 0xFFFFFFFFU;
            if (op != 13U) {
                lastGmQ8Mode = 0U;
            }

            if (op == 1U) {
                RunRmsNorm(s0, s1, s2, s3, s4, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                           static_cast<uint32_t>(p3), p4, static_cast<uint32_t>(p5), p6, static_cast<uint32_t>(p7),
                           BitsToFloat(p8));
            } else if (op == 2U || op == 11U) {
                RunMatMulOrMoePrefill(op == 11U, s0, s1, s2, s3, s4, s5, static_cast<uint32_t>(p1),
                                      static_cast<uint32_t>(p2), static_cast<uint32_t>(p3), static_cast<uint32_t>(p4),
                                      static_cast<uint32_t>(p5), static_cast<uint32_t>(p6), p7,
                                      static_cast<uint32_t>(p8), p9, static_cast<uint32_t>(p10),
                                      static_cast<uint32_t>(p11), p12, static_cast<uint32_t>(p13), BitsToFloat(p14));
            } else if (op == 3U) {
                RunRoPE(s0, s1, s2, s3, s4, s5, s6, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                        static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                        static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                        static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                        static_cast<uint32_t>(p12), static_cast<uint32_t>(p13), BitsToFloat(p14));
            } else if (op == 4U) {
                RunGqaFlashAttn(s0, s1, s2, s3, s4, s5, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                                static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                                static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                                static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                                static_cast<uint32_t>(p12), BitsToFloat(p13), static_cast<uint32_t>(p14));
            } else if (op == 5U || op == 6U || op == 7U) {
                RunBinary(s0, s1, s2, op, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                          static_cast<uint32_t>(p3), static_cast<uint32_t>(p4));
            } else if (op == 10U) {
                RunMoeTopKRoute(s0, s1, s2, s3, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                                static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                                static_cast<uint32_t>(p6), static_cast<uint32_t>(p7));
            } else if (op == 13U) {
                RunL1CachedInt8Prefill(s0, s1, s2, s3, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                                       static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                                       static_cast<uint32_t>(p6), p7, static_cast<uint32_t>(p8), p9,
                                       static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                                       static_cast<uint32_t>(p12));
            }

            if (hasNext) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
            }
            PipeBarrier<PIPE_ALL>();
        }

        WriteVmDoneStatus();
    }

private:
    GM_ADDR lastA1XBase;
    uint32_t lastA1XOff;
    uint32_t lastA1M;
    uint32_t lastA1K;
    GM_ADDR lastGemvXBase;
    uint32_t lastGemvXOff;
    uint32_t lastGemvK;
    bool lastGemvHasXSum;
    uint32_t lastGmQ8Mode;
    GM_ADDR lastGmQ8XBase;
    uint32_t lastGmQ8XOff;
    uint32_t lastGmQ8M;
    uint32_t lastGmQ8K;
    float lastGmQ8GlobalScale;
};

extern "C" __global__ __aicore__ inline void cann_llm_vm(GM_ADDR act_arena, GM_ADDR kv_arena, GM_ADDR w_bank0,
                                                         GM_ADDR w_bank1, GM_ADDR w_bank2, GM_ADDR w_bank3,
                                                         GM_ADDR w_bank4, GM_ADDR w_bank5, GM_ADDR w_bank6,
                                                         GM_ADDR w_bank7, GM_ADDR cmd_buf, GM_ADDR status,
                                                         GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelCannMoeVm op;
    op.Init(cmd_buf, status, tiling_data.cmdElems);
    op.Process(act_arena, kv_arena, w_bank0, w_bank1, w_bank2, w_bank3, w_bank4, w_bank5, w_bank6, w_bank7);
}
