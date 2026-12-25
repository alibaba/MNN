//
//  cann_vm_common.h
//  MNN
//
//  Created by MNN on 2026/12/24.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_CANN_VM_COMMON_H
#define MNN_CANN_VM_COMMON_H

#include "kernel_operator.h"
using namespace AscendC;

// Shared __simd_vf__ Vector Functions & Base VM Pipeline across CannPrefillVm / CannDecodeVm / CannMoeVm.
// All helpers are __simd_vf__ / __aicore__ inline so unreferenced helpers emit zero bytes in each VM's I-cache.

// CannPrefillVm: Dedicated <64KB Prefill (M>1, S>1) AscendC VM for Kirin 9030 Pro (dav-l311)
// Includes W4A16 Cube GEMM (K>3072), L1-Cached Direct W8A8 MMAD.s8, AND Zero-Shuffle C0-Permuted W4A8 MMAD.s8!

// OP 2 Epilogue Bias / 2D Partial-Sum Add VF (100% VLOOPV2_V310: bStep=0 broadcasts 1D bias128; bStep=128 adds 2D
// tile!)
__simd_vf__ inline void AddBiasRowsStepVF(__ubuf__ half* dst, __ubuf__ half* bias128, uint32_t mSub, uint32_t bStep) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> bh, xh;
    for (uint32_t r = 0; r < mSub; ++r) {
        __ubuf__ half* dp = dst + r * 128U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bias128 + r * bStep);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, dp);
        Reg::Add(xh, xh, bh, allH);
        Reg::StoreAlign(dp, xh, allH);
    }
}

// CannDecodeVm: Unified <64KB Single-Token Decode (M==1, S==1) AscendC VM for Kirin 9030 Pro (dav-l311)
// Supports Dense W4A16, Dense W8A8, Qwen3.5 GatedDeltaNet, AND Sparse MoE Decode in ONE single .omc,
// plus Pure-Vector Double-Buffered GQA Decode Attention & In-VM UB Forwarding (OP 1->2 & OP 3->4)!

__simd_vf__ inline void AddBiasRowsVF(__ubuf__ half* dst, __ubuf__ half* bias128, uint32_t mSub) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> bh, xh;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bias128);
    for (uint32_t r = 0; r < mSub; ++r) {
        __ubuf__ half* dp = dst + r * 128U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, dp);
        Reg::Add(xh, xh, bh, allH);
        Reg::StoreAlign(dp, xh, allH);
    }
}

// Prefill FP16 Unpack Helper: 2x-Unrolled Unpack (fits 32-inst VLOOP Buffer, single unified instance saves ~1.5 KB
// I-cache!)
__simd_vf__ inline void UnpackW4Tile2xVF(__ubuf__ half* dst, __ubuf__ uint8_t* srcG, __ubuf__ half* sTileG,
                                         uint32_t kCnt) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allB = Reg::CreateMask<int8_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint8_t> wA, wB;
    Reg::RegTensor<half> scA, scB, a0, a1, a2, a3, b0, b1, b2, b3;
    static constexpr Reg::CastTrait c0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c2 = {Reg::RegLayout::TWO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c3 = {Reg::RegLayout::THREE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};

    const uint32_t wS = kCnt * 256U;
    const uint32_t sS = kCnt * 8U;
    __ubuf__ uint8_t* wp0 = srcG;
    __ubuf__ uint8_t* wp1 = srcG + wS;
    __ubuf__ half* sp0 = sTileG;
    __ubuf__ half* sp1 = sTileG + sS;
    for (uint32_t p = 0; p < 8U; ++p) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(scA, sp0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(scB, sp1);
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wA, wp0);
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wB, wp1);
        wp0 += 2U * wS;
        wp1 += 2U * wS;
        sp0 += 2U * sS;
        sp1 += 2U * sS;
        auto& wrA = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wA);
        auto& wrB = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wB);
        Reg::Cast<half, int4x2_t, c0>(a0, wrA, allB);
        Reg::Cast<half, int4x2_t, c1>(a1, wrA, allB);
        Reg::Cast<half, int4x2_t, c2>(a2, wrA, allB);
        Reg::Cast<half, int4x2_t, c3>(a3, wrA, allB);
        Reg::Cast<half, int4x2_t, c0>(b0, wrB, allB);
        Reg::Cast<half, int4x2_t, c1>(b1, wrB, allB);
        Reg::Cast<half, int4x2_t, c2>(b2, wrB, allB);
        Reg::Cast<half, int4x2_t, c3>(b3, wrB, allB);
        Reg::Mul(a0, a0, scA, allH);
        Reg::Mul(a1, a1, scA, allH);
        Reg::Mul(a2, a2, scA, allH);
        Reg::Mul(a3, a3, scA, allH);
        Reg::Mul(b0, b0, scB, allH);
        Reg::Mul(b1, b1, scB, allH);
        Reg::Mul(b2, b2, scB, allH);
        Reg::Mul(b3, b3, scB, allH);
        const uint32_t off = p * 256U;
        Reg::StoreAlign(dst + 0U + off, a0, allH);
        Reg::StoreAlign(dst + 2048U + off, a1, allH);
        Reg::StoreAlign(dst + 4096U + off, a2, allH);
        Reg::StoreAlign(dst + 6144U + off, a3, allH);
        Reg::StoreAlign(dst + 0U + off + 128U, b0, allH);
        Reg::StoreAlign(dst + 2048U + off + 128U, b1, allH);
        Reg::StoreAlign(dst + 4096U + off + 128U, b2, allH);
        Reg::StoreAlign(dst + 6144U + off + 128U, b3, allH);
    }
}

// Prefill Asymmetric W4A16 Unpack (1x-unrolled: 19 insts <= 32 VLOOP Buffer, hidden behind Cube MMA!)
__simd_vf__ inline void UnpackW4TileAsymVF(__ubuf__ half* dst, __ubuf__ uint8_t* srcG, __ubuf__ half* sTileG,
                                           __ubuf__ half* zTileG, uint32_t kCnt) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allB = Reg::CreateMask<int8_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint8_t> wA;
    Reg::RegTensor<half> scA, zcA, a0, a1, a2, a3;
    static constexpr Reg::CastTrait c0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c2 = {Reg::RegLayout::TWO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c3 = {Reg::RegLayout::THREE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};

    const uint32_t wS = kCnt * 256U;
    const uint32_t sS = kCnt * 8U;
    __ubuf__ uint8_t* wp = srcG;
    __ubuf__ half* sp = sTileG;
    __ubuf__ half* zp = zTileG;
    for (uint32_t b = 0; b < 16U; ++b) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(scA, sp);
        sp += sS;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(zcA, zp);
        zp += 8U;
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wA, wp);
        wp += wS;
        auto& wrA = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wA);
        Reg::Cast<half, int4x2_t, c0>(a0, wrA, allB);
        Reg::Cast<half, int4x2_t, c1>(a1, wrA, allB);
        Reg::Cast<half, int4x2_t, c2>(a2, wrA, allB);
        Reg::Cast<half, int4x2_t, c3>(a3, wrA, allB);
        Reg::Mul(a0, a0, scA, allH);
        Reg::Mul(a1, a1, scA, allH);
        Reg::Mul(a2, a2, scA, allH);
        Reg::Mul(a3, a3, scA, allH);
        Reg::Add(a0, a0, zcA, allH);
        Reg::Add(a1, a1, zcA, allH);
        Reg::Add(a2, a2, zcA, allH);
        Reg::Add(a3, a3, zcA, allH);
        const uint32_t off = b * 128U;
        Reg::StoreAlign(dst + 0U + off, a0, allH);
        Reg::StoreAlign(dst + 2048U + off, a1, allH);
        Reg::StoreAlign(dst + 4096U + off, a2, allH);
        Reg::StoreAlign(dst + 6144U + off, a3, allH);
    }
}

// OP 13b: Zero-Shuffle C0-Permuted 4-bit Block-64 -> Per-Channel INT8 zN Fractal Unpack VF (fits 32-inst VLOOP Buffer!)
template <bool HasZero>
__simd_vf__ inline void UnpackW4TileToS8VF(__ubuf__ int8_t* dstS8, __ubuf__ uint8_t* srcG, __ubuf__ half* sTileG,
                                           __ubuf__ half* zTileG, __ubuf__ half* invS64Tile, uint32_t kCnt) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allB = Reg::CreateMask<int8_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint8_t> wA;
    Reg::RegTensor<half> inv64, v64, scA, zcA, a0, a1, a2, a3;
    Reg::RegTensor<int8_t> s8e, s8o, s8p;
    static constexpr Reg::CastTrait c0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c2 = {Reg::RegLayout::TWO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait c3 = {Reg::RegLayout::THREE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toS8_0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toS8_1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};

    Reg::Duplicate(v64, static_cast<half>(64.0f));
    const uint32_t wS = kCnt * 256U;
    const uint32_t sS = kCnt * 8U;
    __ubuf__ uint8_t* wp = srcG;
    __ubuf__ half* sp = sTileG;
    __ubuf__ half* zp = zTileG;
    __ubuf__ half* ip = invS64Tile;
    for (uint32_t b = 0; b < 16U; ++b) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(inv64, ip);
        ip += 8U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(scA, sp);
        sp += sS;
        Reg::Mul(scA, scA, inv64, allH);
        Reg::Mul(scA, scA, v64, allH);
        if constexpr (HasZero) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(zcA, zp);
            zp += 8U;
            Reg::Mul(zcA, zcA, inv64, allH);
            Reg::Mul(zcA, zcA, v64, allH);
        }
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_NORM>(wA, wp);
        wp += wS;
        auto& wrA = reinterpret_cast<Reg::RegTensor<int4x2_t>&>(wA);
        Reg::Cast<half, int4x2_t, c0>(a0, wrA, allB);
        Reg::Cast<half, int4x2_t, c1>(a1, wrA, allB);
        Reg::Cast<half, int4x2_t, c2>(a2, wrA, allB);
        Reg::Cast<half, int4x2_t, c3>(a3, wrA, allB);
        Reg::Mul(a0, a0, scA, allH);
        Reg::Mul(a1, a1, scA, allH);
        Reg::Mul(a2, a2, scA, allH);
        Reg::Mul(a3, a3, scA, allH);
        if constexpr (HasZero) {
            Reg::Add(a0, a0, zcA, allH);
            Reg::Add(a1, a1, zcA, allH);
            Reg::Add(a2, a2, zcA, allH);
            Reg::Add(a3, a3, zcA, allH);
        }
        Reg::Cast<int8_t, half, toS8_0>(s8e, a0, allH);
        Reg::Cast<int8_t, half, toS8_1>(s8o, a1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8p), reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8e),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8o), allH);
        Reg::StoreAlign(dstS8 + b * 256U, s8p, allB);

        Reg::Cast<int8_t, half, toS8_0>(s8e, a2, allH);
        Reg::Cast<int8_t, half, toS8_1>(s8o, a3, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8p), reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8e),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8o), allH);
        Reg::StoreAlign(dstS8 + 4096U + b * 256U, s8p, allB);
    }
}

// Prefill MatMul Epilogue: 2-Row 128-Lane Pure-FP16 Interleaved SwiGLU (mSub x 128 -> mSub x 64, 4x faster, in-place
// safe!)
__simd_vf__ inline void SwiGluInterleavedRowsVF(__ubuf__ half* outH, __ubuf__ half* inH, uint32_t mSub) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt64 = 64U;
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);

    Reg::RegTensor<half> xh0, xh1, gh, uh, neg, e0, res, vZero, vOne, vMaxExp;
    Reg::Duplicate(vZero, static_cast<half>(0.0f));
    Reg::Duplicate(vOne, static_cast<half>(1.0f));
    Reg::Duplicate(vMaxExp, static_cast<half>(11.0f));

    __ubuf__ half* sp = inH;
    __ubuf__ half* dp = outH;
    const uint32_t nPairs = mSub >> 1U;
    for (uint32_t p = 0; p < nPairs; ++p) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh0, sp);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh1, sp + 128U);
        sp += 256U;
        Reg::DeInterleave(gh, uh, xh0, xh1);
        Reg::Sub(neg, vZero, gh, allH);
        Reg::Min(neg, neg, vMaxExp, allH);
        Reg::Exp(e0, neg, allH);
        Reg::Add(e0, e0, vOne, allH);
        Reg::Div(res, gh, e0, allH);
        Reg::Mul(res, res, uh, allH);
        Reg::StoreAlign(dp, res, allH);
        dp += 128U;
    }
    if ((mSub & 1U) != 0U) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh0, sp);
        Reg::DeInterleave(gh, uh, xh0, xh0);
        Reg::Sub(neg, vZero, gh, allH);
        Reg::Min(neg, neg, vMaxExp, allH);
        Reg::Exp(e0, neg, allH);
        Reg::Add(e0, e0, vOne, allH);
        Reg::Div(res, gh, e0, allH);
        Reg::Mul(res, res, uh, allH);
        Reg::StoreAlign(dp, res, m64);
    }
}

// OP 12 Helpers: Pure __simd_vf__ VLOOPV2_V310 W8A8 Quantization, Ratio Scaling & VDEQF16 Table Builder
// (Zero AscendC KernelOperator Vector template bloat -> saves >7 KB AI Core I-cache!)
__simd_vf__ inline void BuildVdeq512VF(__ubuf__ float* dstDeq1024, __ubuf__ half* srcS512, float scaleMul) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<half> sh;
    Reg::RegTensor<float> ev, od, s0, s1, d0, d1, d2, d3, vMul, vZero;
    Reg::Duplicate(vMul, scaleMul);
    Reg::Duplicate(vZero, 0.0f);
    for (uint32_t i = 0; i < 4U; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sh, srcS512 + i * 128U);
        Reg::Cast<float, half, toF0>(ev, sh, allH);
        Reg::Cast<float, half, toF1>(od, sh, allH);
        Reg::Mul(ev, ev, vMul, allF);
        Reg::Mul(od, od, vMul, allF);
        Reg::Interleave(s0, s1, ev, od);
        Reg::Interleave(d0, d1, s0, vZero);
        Reg::Interleave(d2, d3, s1, vZero);
        __ubuf__ float* dp = dstDeq1024 + i * 256U;
        Reg::StoreAlign(dp + 0U, d0, allF);
        Reg::StoreAlign(dp + 64U, d1, allF);
        Reg::StoreAlign(dp + 128U, d2, allF);
        Reg::StoreAlign(dp + 192U, d3, allF);
    }
}

// Phase A VF: Computes per-row aScale[r] = max(|x[r,:]|, 0.004) / 127.0f and scales qHalf[r,:] = x[r,:] / aScale[r]
// for up to 8 rows in ONE single VF_CALL (zero V_S / S_V pipeline flushes across rows!)
__simd_vf__ inline void QuantScaleRowsFp16VF(__ubuf__ half* dstQHalf, __ubuf__ float* dstScale8,
                                             __ubuf__ half* dstInvH16, __ubuf__ half* srcX, uint32_t rows, uint32_t K) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t cnt1F = 1U;
    Reg::MaskReg m1F = Reg::UpdateMask<float>(cnt1F);
    uint32_t cnt1H = 1U;
    Reg::MaskReg m1H = Reg::UpdateMask<half>(cnt1H);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<half> xh, nx, ax, maxV, rmH, invH, invV;
    Reg::RegTensor<float> rmF, scF, invF, vMinMax, vInv127, vOneF;
    Reg::Duplicate(vMinMax, 0.004f);
    Reg::Duplicate(vInv127, 1.0f / 127.0f);
    Reg::Duplicate(vOneF, 1.0f);
    const uint32_t nVec = K >> 7U;

    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* xp = srcX + r * K;
        Reg::Duplicate(maxV, static_cast<half>(0.0f));
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
            xp += 128U;
            Reg::Duplicate(nx, static_cast<half>(0.0f));
            Reg::Sub(nx, nx, xh, allH);
            Reg::Max(ax, xh, nx, allH);
            Reg::Max(maxV, maxV, ax, allH);
        }
        Reg::ReduceMax(rmH, maxV, allH);
        Reg::Cast<float, half, toF0>(rmF, rmH, allH);
        Reg::Max(rmF, rmF, vMinMax, allF);
        Reg::Mul(scF, rmF, vInv127, allF);
        Reg::StoreAlign(dstScale8 + r * 8U, scF, m1F);
        Reg::Div(invF, vOneF, scF, m1F);
        Reg::Cast<half, float, toH0>(invH, invF, allH);
        Reg::StoreAlign(dstInvH16 + r * 16U, invH, m1H);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(invV, dstInvH16 + r * 16U);
        __ubuf__ half* xp = srcX + r * K;
        __ubuf__ half* qp = dstQHalf + r * K;
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
            xp += 128U;
            Reg::Mul(xh, xh, invV, allH);
            Reg::StoreAlign(qp, xh, allH);
            qp += 128U;
        }
    }
}

// Epilogue Per-Token Ratio Scaling VF: dst[r, 0..127] *= ratio16[r*16] (ZERO ratioMat 16KB UB buffer needed -> frees
// ubPoolA/B!)
__simd_vf__ inline void ScaleRowsByRatioVF(__ubuf__ half* dst, __ubuf__ half* ratio16, uint32_t mSub) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> rv, xh;
    for (uint32_t r = 0; r < mSub; ++r) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rv, ratio16 + r * 16U);
        __ubuf__ half* dp = dst + r * 128U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, dp);
        Reg::Mul(xh, xh, rv, allH);
        Reg::StoreAlign(dp, xh, allH);
    }
}

// OP 13a: Fused Per-Row AbsMax + Scale + DIST_BDINTLV C0-Block-Permuted FP16->INT8 Quantization VF!
// Applies permutation pi(2t)=t, pi(2t+1)=t+16 within every 32-element C0 block in ZERO extra shuffle instructions!
__simd_vf__ inline void QuantPermRowsFp16ToS8VF(__ubuf__ int8_t* dstQ8, __ubuf__ float* dstScale8,
                                                __ubuf__ half* invTmp16, __ubuf__ half* srcHalf, uint32_t rows,
                                                uint32_t K) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allB = Reg::CreateMask<int8_t, Reg::MaskPattern::ALL>();
    uint32_t cnt1F = 1U;
    Reg::MaskReg m1F = Reg::UpdateMask<float>(cnt1F);
    uint32_t cnt1H = 1U;
    Reg::MaskReg m1H = Reg::UpdateMask<half>(cnt1H);
    uint32_t cnt128B = 128U;
    Reg::MaskReg m128B = Reg::UpdateMask<int8_t>(cnt128B);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toS8_0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toS8_1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};

    Reg::RegTensor<half> xh, negH, absH, maxAccH, rmH, zH, invH, vLo, vHi;
    Reg::RegTensor<float> rmF, scF, invF, vInv127, vMinSc, vOneF;
    Reg::RegTensor<int8_t> s8e, s8o, s8p;
    Reg::Duplicate(zH, static_cast<half>(0.0f));
    Reg::Duplicate(vInv127, 1.0f / 127.0f);
    Reg::Duplicate(vMinSc, 1e-7f);
    Reg::Duplicate(vOneF, 1.0f);

    const uint32_t nVec128 = K >> 7U;
    const uint32_t nPairs256 = K >> 8U;
    const bool hasTail128 = ((K & 128U) != 0U);
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* xp = srcHalf + r * K;
        Reg::Duplicate(maxAccH, static_cast<half>(0.0f));
        for (uint32_t i = 0; i < nVec128; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp + i * 128U);
            Reg::Sub(negH, zH, xh, allH);
            Reg::Max(absH, xh, negH, allH);
            Reg::Max(maxAccH, maxAccH, absH, allH);
        }
        Reg::ReduceMax(rmH, maxAccH, allH);
        Reg::Cast<float, half, toF0>(rmF, rmH, allH);
        Reg::Mul(scF, rmF, vInv127, m1F);
        Reg::Max(scF, scF, vMinSc, m1F);
        Reg::StoreAlign(dstScale8 + r * 8U, scF, m1F);
        Reg::Div(invF, vOneF, scF, m1F);
        Reg::Cast<half, float, toH0>(invH, invF, allH);
        Reg::StoreAlign(invTmp16 + r * 16U, invH, m1H);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(invH, invTmp16 + r * 16U);
        __ubuf__ half* xp = srcHalf + r * K;
        __ubuf__ int8_t* qp = dstQ8 + r * K;
        for (uint32_t p = 0; p < nPairs256; ++p) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BDINTLV>(vLo, vHi, xp + p * 256U);
            Reg::Mul(vLo, vLo, invH, allH);
            Reg::Mul(vHi, vHi, invH, allH);
            Reg::Cast<int8_t, half, toS8_0>(s8e, vLo, allH);
            Reg::Cast<int8_t, half, toS8_1>(s8o, vHi, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8p), reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8e),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8o), allH);
            Reg::StoreAlign(qp + p * 256U, s8p, allB);
        }
        if (hasTail128) {
            const uint32_t off = nPairs256 * 256U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BDINTLV>(vLo, vHi, xp + off);
            Reg::Mul(vLo, vLo, invH, allH);
            Reg::Mul(vHi, vHi, invH, allH);
            Reg::Cast<int8_t, half, toS8_0>(s8e, vLo, allH);
            Reg::Cast<int8_t, half, toS8_1>(s8o, vHi, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8p), reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8e),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(s8o), allH);
            Reg::StoreAlign(qp + off, s8p, m128B);
        }
    }
}

// Decode Asymmetric Pre-Reduction: dstSumF8[g*8] = sum_{j=0..63} xH[g*64 + j] directly from FP16 (zero
// Cast/PipeBarrier!)
__simd_vf__ inline void ReduceXBurstHalfVF(__ubuf__ float* dstSumF8, __ubuf__ half* xH, uint32_t kCnt) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt32 = 32U;
    uint32_t cnt1 = 1U;
    Reg::MaskReg m32F = Reg::UpdateMask<float>(cnt32);
    Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    Reg::RegTensor<half> xh;
    Reg::RegTensor<float> f0, f1, s0;
    for (uint32_t g = 0; g < kCnt; ++g) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xH + g * 64U);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Add(f0, f0, f1, m32F);
        Reg::ReduceSum(s0, f0, m32F);
        Reg::StoreAlign(dstSumF8 + g * 8U, s0, m1);
    }
}

// OP 1b: Fused GatedRMSNorm (H=128) VF: out = RMSNorm(x0, gamma) * SiLU(x1) in ONE pass!
__simd_vf__ inline void RmsNormGated128VF(__ubuf__ half* x0H, __ubuf__ half* x1H, __ubuf__ half* gH,
                                          __ubuf__ float* xFTmp, __ubuf__ float* scTmp, uint32_t rows, float invH,
                                          float eps) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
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

    Reg::RegTensor<float> vInvH, vEps, vOne, sumV, invV, f0, f1, t0, t1, g0, g1;
    Reg::RegTensor<half> xh, zh, gh, yh0, yh1, yh, e0, vZeroH, vOneH, vMaxExpH;
    Reg::Duplicate(vInvH, invH);
    Reg::Duplicate(vEps, eps);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vZeroH, static_cast<half>(0.0f));
    Reg::Duplicate(vOneH, static_cast<half>(1.0f));
    Reg::Duplicate(vMaxExpH, static_cast<half>(11.0f));

    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gH);
    Reg::Cast<float, half, toF0>(g0, gh, allH);
    Reg::Cast<float, half, toF1>(g1, gh, allH);
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, x0H + r * 128U);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::StoreAlign(xFTmp + r * 128U, f0, allF);
        Reg::StoreAlign(xFTmp + r * 128U + 64U, f1, allF);
        Reg::Mul(t0, f0, f0, allF);
        Reg::Mul(t1, f1, f1, allF);
        Reg::Add(t0, t0, t1, allF);
        Reg::ReduceSum(sumV, t0, allF);
        Reg::Mul(sumV, sumV, vInvH, m1);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + r * 8U, sumV, m1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + r * 8U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, xFTmp + r * 128U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, xFTmp + r * 128U + 64U);
        Reg::Mul(f0, f0, invV, allF);
        Reg::Mul(f1, f1, invV, allF);
        Reg::Mul(f0, f0, g0, allF);
        Reg::Mul(f1, f1, g1, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(zh, x1H + r * 128U);
        Reg::Sub(e0, vZeroH, zh, allH);
        Reg::Min(e0, e0, vMaxExpH, allH);
        Reg::Exp(e0, e0, allH);
        Reg::Add(e0, e0, vOneH, allH);
        Reg::Div(zh, zh, e0, allH);
        Reg::Mul(yh, yh, zh, allH);
        Reg::StoreAlign(x0H + r * 128U, yh, allH);
    }
}

// OP 1 Fast Zero-Stall VLOOPV2_V310 VF: Exact FP32 RMSNorm (HasRes templated so inner c-loop is 100% VLOOPV2_V310!)
template <bool HasRes>
__simd_vf__ inline void RmsNormBatchVF(__ubuf__ half* x0H, __ubuf__ half* x1H, __ubuf__ half* gH, __ubuf__ float* xFTmp,
                                       __ubuf__ float* scTmp, uint32_t rows, uint32_t H, float invH, float eps) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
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

    Reg::RegTensor<float> vInvH, vEps, vOne, sumV, invV, f0, f1, t0, t1, g0, g1, sumAcc;
    Reg::RegTensor<half> xh, x1h, gh, yh0, yh1, yh;
    Reg::Duplicate(vInvH, invH);
    Reg::Duplicate(vEps, eps);
    Reg::Duplicate(vOne, 1.0f);

    // 2-Pass Zero-Stall for ALL H (rows * H <= 8192 floats fits xFTmp = 32 KB!):
    // Unit-stride ++i inner loops so BiSheng emits hardware VLOOPV2_V310 for EVERY H=128/896/1024/1536!
    const uint32_t nVec = H >> 7U;
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* xp0 = x0H + r * H;
        __ubuf__ half* xp1 = x1H + r * H;
        __ubuf__ float* xfp = xFTmp + r * H;
        Reg::Duplicate(sumAcc, 0.0f);
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp0);
            xp0 += 128U;
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            if constexpr (HasRes) {
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1h, xp1);
                Reg::Cast<float, half, toF0>(t0, x1h, allH);
                Reg::Cast<float, half, toF1>(t1, x1h, allH);
                Reg::Add(f0, f0, t0, allF);
                Reg::Add(f1, f1, t1, allF);
                Reg::Cast<half, float, toH0>(yh0, f0, allH);
                Reg::Cast<half, float, toH1>(yh1, f1, allH);
                Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
                Reg::StoreAlign(xp1, yh, allH);
                xp1 += 128U;
            }
            Reg::StoreAlign(xfp, f0, allF);
            Reg::StoreAlign(xfp + 64U, f1, allF);
            xfp += 128U;
            Reg::Mul(t0, f0, f0, allF);
            Reg::Mul(t1, f1, f1, allF);
            Reg::Add(sumAcc, sumAcc, t0, allF);
            Reg::Add(sumAcc, sumAcc, t1, allF);
        }
        Reg::ReduceSum(sumV, sumAcc, allF);
        Reg::Mul(sumV, sumV, vInvH, m1);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + r * 8U, sumV, m1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* xp0 = x0H + r * H;
        __ubuf__ float* xfp = xFTmp + r * H;
        __ubuf__ half* gp = gH;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + r * 8U);
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, xfp);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, xfp + 64U);
            xfp += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gp);
            gp += 128U;
            Reg::Cast<float, half, toF0>(g0, gh, allH);
            Reg::Cast<float, half, toF1>(g1, gh, allH);
            Reg::Mul(f0, f0, invV, allF);
            Reg::Mul(f1, f1, invV, allF);
            Reg::Mul(f0, f0, g0, allF);
            Reg::Mul(f1, f1, g1, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(xp0, yh, allH);
            xp0 += 128U;
        }
    }
}

// OP 1 Fast Zero-Stall VLOOPV2_V310 VF: Exact FP32 RMSNorm (writes directly to dstH -> zero extra Adds copy for M==1!)
template <bool HasRes>
__simd_vf__ inline void RmsNormBatchOutVF(__ubuf__ half* dstH, __ubuf__ half* x0H, __ubuf__ half* x1H,
                                          __ubuf__ half* gH, __ubuf__ float* xFTmp, __ubuf__ float* scTmp,
                                          uint32_t rows, uint32_t H, float invH, float eps) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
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

    Reg::RegTensor<float> vInvH, vEps, vOne, sumV, invV, f0, f1, t0, t1, g0, g1, sumAcc;
    Reg::RegTensor<half> xh, x1h, gh, yh0, yh1, yh;
    Reg::Duplicate(vInvH, invH);
    Reg::Duplicate(vEps, eps);
    Reg::Duplicate(vOne, 1.0f);

    if constexpr (!HasRes) {
        if (H == 128U) {
            // 2-Pass Zero-Stall fast path for Qwen3 QK-Norm (H=128): ONLY ONE LocalMemBar for all 64 rows!
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gH);
            Reg::Cast<float, half, toF0>(g0, gh, allH);
            Reg::Cast<float, half, toF1>(g1, gh, allH);
            for (uint32_t r = 0; r < rows; ++r) {
                __ubuf__ half* xp = x0H + r * 128U;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
                Reg::Cast<float, half, toF0>(f0, xh, allH);
                Reg::Cast<float, half, toF1>(f1, xh, allH);
                Reg::StoreAlign(xFTmp + r * 128U, f0, allF);
                Reg::StoreAlign(xFTmp + r * 128U + 64U, f1, allF);
                Reg::Mul(t0, f0, f0, allF);
                Reg::Mul(t1, f1, f1, allF);
                Reg::Add(t0, t0, t1, allF);
                Reg::ReduceSum(sumV, t0, allF);
                Reg::Mul(sumV, sumV, vInvH, m1);
                Reg::Add(sumV, sumV, vEps, m1);
                Reg::Sqrt(sumV, sumV, m1);
                Reg::Div(sumV, vOne, sumV, m1);
                Reg::StoreAlign(scTmp + r * 8U, sumV, m1);
            }
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            for (uint32_t r = 0; r < rows; ++r) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + r * 8U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, xFTmp + r * 128U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, xFTmp + r * 128U + 64U);
                Reg::Mul(f0, f0, invV, allF);
                Reg::Mul(f1, f1, invV, allF);
                Reg::Mul(f0, f0, g0, allF);
                Reg::Mul(f1, f1, g1, allF);
                Reg::Cast<half, float, toH0>(yh0, f0, allH);
                Reg::Cast<half, float, toH1>(yh1, f1, allH);
                Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
                Reg::StoreAlign(dstH + r * 128U, yh, allH);
            }
            return;
        }
    }

    // 2-Pass Zero-Stall for ALL H (rows * H <= 8192 floats fits xFTmp = 32 KB!):
    // Unit-stride ++i inner loops so BiSheng emits hardware VLOOPV2_V310 for EVERY H=896/1024/1536!
    const uint32_t nVec = H >> 7U;
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* xp0 = x0H + r * H;
        __ubuf__ half* xp1 = x1H + r * H;
        __ubuf__ float* xfp = xFTmp + r * H;
        Reg::Duplicate(sumAcc, 0.0f);
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp0);
            xp0 += 128U;
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            if constexpr (HasRes) {
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1h, xp1);
                Reg::Cast<float, half, toF0>(t0, x1h, allH);
                Reg::Cast<float, half, toF1>(t1, x1h, allH);
                Reg::Add(f0, f0, t0, allF);
                Reg::Add(f1, f1, t1, allF);
                Reg::Cast<half, float, toH0>(yh0, f0, allH);
                Reg::Cast<half, float, toH1>(yh1, f1, allH);
                Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
                Reg::StoreAlign(xp1, yh, allH);
                xp1 += 128U;
            }
            Reg::StoreAlign(xfp, f0, allF);
            Reg::StoreAlign(xfp + 64U, f1, allF);
            xfp += 128U;
            Reg::Mul(t0, f0, f0, allF);
            Reg::Mul(t1, f1, f1, allF);
            Reg::Add(sumAcc, sumAcc, t0, allF);
            Reg::Add(sumAcc, sumAcc, t1, allF);
        }
        Reg::ReduceSum(sumV, sumAcc, allF);
        Reg::Mul(sumV, sumV, vInvH, m1);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + r * 8U, sumV, m1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ half* dp0 = dstH + r * H;
        __ubuf__ float* xfp = xFTmp + r * H;
        __ubuf__ half* gp = gH;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + r * 8U);
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f0, xfp);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(f1, xfp + 64U);
            xfp += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gp);
            gp += 128U;
            Reg::Cast<float, half, toF0>(g0, gh, allH);
            Reg::Cast<float, half, toF1>(g1, gh, allH);
            Reg::Mul(f0, f0, invV, allF);
            Reg::Mul(f1, f1, invV, allF);
            Reg::Mul(f0, f0, g0, allF);
            Reg::Mul(f1, f1, g1, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(dp0, yh, allH);
            dp0 += 128U;
        }
    }
}

// OP 3b: Fused QK-Norm (exact FP32, D=128 or D=256) in-place before RoPE (100% VLOOPV2_V310, 1 LocalMemBar for all
// heads!)
__simd_vf__ inline void RoPeQkNormInPlaceVF(__ubuf__ half* xH, __ubuf__ half* gH, __ubuf__ float* scTmp,
                                            uint32_t nHeads, uint32_t D, float invD, float eps) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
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

    Reg::RegTensor<float> vInvD, vEps, vOne, sumV, invV, f0, f1, t0, t1, g0, g1, g2, g3;
    Reg::RegTensor<half> xh, gh, yh0, yh1, yh;
    Reg::Duplicate(vInvD, invD);
    Reg::Duplicate(vEps, eps);
    Reg::Duplicate(vOne, 1.0f);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gH);
    Reg::Cast<float, half, toF0>(g0, gh, allH);
    Reg::Cast<float, half, toF1>(g1, gh, allH);
    if (D == 256U) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, gH + 128U);
        Reg::Cast<float, half, toF0>(g2, gh, allH);
        Reg::Cast<float, half, toF1>(g3, gh, allH);
    }

    for (uint32_t h = 0; h < nHeads; ++h) {
        __ubuf__ half* xp = xH + h * D;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(t0, f0, f0, allF);
        Reg::Mul(t1, f1, f1, allF);
        Reg::Add(t0, t0, t1, allF);
        if (D == 256U) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp + 128U);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::MulAddDst(t0, f0, f0, allF);
            Reg::MulAddDst(t0, f1, f1, allF);
        }
        Reg::ReduceSum(sumV, t0, allF);
        Reg::Mul(sumV, sumV, vInvD, m1);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + h * 8U, sumV, m1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t h = 0; h < nHeads; ++h) {
        __ubuf__ half* xp = xH + h * D;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + h * 8U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(f0, f0, invV, allF);
        Reg::Mul(f1, f1, invV, allF);
        Reg::Mul(f0, f0, g0, allF);
        Reg::Mul(f1, f1, g1, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(xp, yh, allH);
        if (D == 256U) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp + 128U);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(f0, f0, invV, allF);
            Reg::Mul(f1, f1, invV, allF);
            Reg::Mul(f0, f0, g2, allF);
            Reg::Mul(f1, f1, g3, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(xp + 128U, yh, allH);
        }
    }
}

__simd_vf__ inline void RoPeInterleaved64VF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ half* cos64,
                                            __ubuf__ half* sin64, uint32_t nHeads) {
    uint32_t cnt32 = 32U;
    uint32_t cnt64 = 64U;
    Reg::MaskReg m32 = Reg::UpdateMask<half>(cnt32);
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);

    Reg::RegTensor<half> c0, s0, cE, cO, sE, sO, x0, xE, xO, a0, a1, b0, b1, yE, yO, r0, r1;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(c0, cos64);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(s0, sin64);
    Reg::DeInterleave(cE, cO, c0, c0);
    Reg::DeInterleave(sE, sO, s0, s0);

    __ubuf__ half* sp = src;
    __ubuf__ half* dp = dst;
    for (uint32_t h = 0; h < nHeads; ++h) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, sp);
        sp += 64U;
        Reg::DeInterleave(xE, xO, x0, x0);
        Reg::Mul(a0, xE, cE, m32);
        Reg::Mul(a1, xO, sE, m32);
        Reg::Mul(b0, xO, cE, m32);
        Reg::Mul(b1, xE, sE, m32);
        Reg::Sub(yE, a0, a1, m32);
        Reg::Add(yO, b0, b1, m32);
        Reg::Interleave(r0, r1, yE, yO);
        Reg::StoreAlign(dp, r0, m64);
        dp += 64U;
    }
}

// Post-RoPE Unit-Weight Exact FP32 RMSNorm for D=64 (100% VLOOPV2_V310, 1 LocalMemBar for all heads!)
__simd_vf__ inline void RoPeUnitNorm64InPlaceVF(__ubuf__ half* xH, __ubuf__ float* scTmp, uint32_t nHeads, float eps) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt64 = 64U;
    Reg::MaskReg m64 = Reg::UpdateMask<half>(cnt64);
    uint32_t cnt1 = 1U;
    Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> vInvH, vEps, vOne, sumV, invV, f0, t0;
    Reg::RegTensor<half> xh, xEven, xTmp, yh, yPack;
    Reg::Duplicate(vInvH, 1.0f / 64.0f);
    Reg::Duplicate(vEps, eps);
    Reg::Duplicate(vOne, 1.0f);

    for (uint32_t h = 0; h < nHeads; ++h) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xH + h * 64U);
        Reg::Interleave(xEven, xTmp, xh, xh);
        Reg::Cast<float, half, toF0>(f0, xEven, allH);
        Reg::Mul(t0, f0, f0, allF);
        Reg::ReduceSum(sumV, t0, allF);
        Reg::Mul(sumV, sumV, vInvH, m1);
        Reg::Add(sumV, sumV, vEps, m1);
        Reg::Sqrt(sumV, sumV, m1);
        Reg::Div(sumV, vOne, sumV, m1);
        Reg::StoreAlign(scTmp + h * 8U, sumV, m1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint32_t h = 0; h < nHeads; ++h) {
        __ubuf__ half* xp = xH + h * 64U;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + h * 8U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
        Reg::Interleave(xEven, xTmp, xh, xh);
        Reg::Cast<float, half, toF0>(f0, xEven, allH);
        Reg::Mul(f0, f0, invV, allF);
        Reg::Cast<half, float, toH0>(yh, f0, allH);
        Reg::DeInterleave(yPack, xTmp, yh, yh);
        Reg::StoreAlign(xp, yPack, m64);
    }
}

// OP 4a: Causal/Tail Mask VF (ONLY invoked on diagonal/tail tiles! Sets invalid lanes >= validK to -65504.0h)
__simd_vf__ inline void FlashCausalMaskVF(__ubuf__ half* halfBuf, uint32_t rStart, uint32_t mRows, uint32_t kvTile,
                                          uint32_t kCur, uint32_t kv0, uint32_t pastLen, uint32_t isCausal) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cntKvH = kvTile;
    Reg::MaskReg mKvH = Reg::UpdateMask<half>(cntKvH);
    Reg::RegTensor<half> xh, vOne, vNeg, vM, vInvM;
    Reg::Duplicate(vOne, static_cast<half>(1.0f));
    Reg::Duplicate(vNeg, static_cast<half>(-65504.0f));
    for (uint32_t r = rStart; r < mRows; ++r) {
        uint32_t validK = kCur;
        if (isCausal != 0U) {
            const uint32_t maxPos = pastLen + r;
            if (kv0 + kCur > maxPos + 1U) {
                validK = (maxPos + 1U) - kv0;
            }
        }
        if (validK < kvTile) {
            __ubuf__ half* rp = halfBuf + r * kvTile;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, rp);
            uint32_t c0 = validK;
            Reg::MaskReg mVk = Reg::UpdateMask<half>(c0);
            Reg::Mul(vM, vOne, vOne, mVk);
            Reg::Sub(vInvM, vOne, vM, allH);
            Reg::Mul(xh, xh, vOne, mVk);
            Reg::MulAddDst(xh, vInvM, vNeg, allH);
            Reg::StoreAlign(rp, xh, mKvH);
        }
    }
}

// OP 4b: 1-Pass In-Register VBRCB Pure-FP16 Softmax VF (First tile kv0 == 0: zero LocalMemBar, 2x less UB traffic!)
__simd_vf__ inline void FlashSoftmaxFirstVF(__ubuf__ half* halfBuf, __ubuf__ half* mOld16, __ubuf__ float* lAcc8,
                                            uint32_t mRows, uint32_t mPad, uint32_t kvTile) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt1F = 1U;
    Reg::MaskReg m1F = Reg::UpdateMask<float>(cnt1F);
    uint32_t cnt1H = 1U;
    Reg::MaskReg m1H = Reg::UpdateMask<half>(cnt1H);
    uint32_t cntKvH = kvTile;
    Reg::MaskReg mKvH = Reg::UpdateMask<half>(cntKvH);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

    Reg::RegTensor<half> xh, rmH, mV, lsH, zH;
    Reg::RegTensor<float> lsF;
    Reg::Duplicate(zH, static_cast<half>(0.0f));

    for (uint32_t r = 0; r < mRows; ++r) {
        __ubuf__ half* rp = halfBuf + r * kvTile;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, rp);
        Reg::ReduceMax(rmH, xh, mKvH);
        Reg::StoreAlign(mOld16 + r * 16U, rmH, m1H);
        Reg::Duplicate(mV, rmH, allH);
        Reg::Sub(xh, xh, mV, mKvH);
        Reg::Exp(xh, xh, mKvH);
        Reg::StoreAlign(rp, xh, mKvH);
        Reg::ReduceSum(lsH, xh, mKvH);
        Reg::Cast<float, half, toF0>(lsF, lsH, allH);
        Reg::StoreAlign(lAcc8 + r * 8U, lsF, m1F);
    }
    for (uint32_t r = mRows; r < mPad; ++r) {
        Reg::StoreAlign(halfBuf + r * kvTile, zH, mKvH);
    }
}

// OP 4c: 1-Pass In-Register VBRCB Pure-FP16 Softmax VF (Subsequent tiles kv0 > 0: zero LocalMemBar, 2x less UB
// traffic!)
__simd_vf__ inline void FlashSoftmaxNextVF(__ubuf__ half* halfBuf, __ubuf__ half* mOld16, __ubuf__ float* lAcc8,
                                           __ubuf__ half* rmArr16, uint32_t rStart, uint32_t mRows, uint32_t mPad,
                                           uint32_t kvTile) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt1F = 1U;
    Reg::MaskReg m1F = Reg::UpdateMask<float>(cnt1F);
    uint32_t cnt1H = 1U;
    Reg::MaskReg m1H = Reg::UpdateMask<half>(cnt1H);
    uint32_t cntKvH = kvTile;
    Reg::MaskReg mKvH = Reg::UpdateMask<half>(cntKvH);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

    Reg::RegTensor<half> xh, rmH, rmV, mPrevV, mNewV, alphaH, lsH, zH;
    Reg::RegTensor<float> alphaF, lsF, lPrevF;
    Reg::Duplicate(zH, static_cast<half>(0.0f));
    __ubuf__ float* alphaArr8 = reinterpret_cast<__ubuf__ float*>(rmArr16);

    for (uint32_t r = 0; r < rStart; ++r) {
        Reg::StoreAlign(halfBuf + r * kvTile, zH, mKvH);
    }
    for (uint32_t r = rStart; r < mRows; ++r) {
        __ubuf__ half* rp = halfBuf + r * kvTile;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, rp);
        Reg::ReduceMax(rmH, xh, mKvH);
        Reg::Duplicate(rmV, rmH, allH);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(mPrevV, mOld16 + r * 16U);
        Reg::Max(mNewV, mPrevV, rmV, allH);
        Reg::StoreAlign(mOld16 + r * 16U, mNewV, m1H);
        Reg::Sub(alphaH, mPrevV, mNewV, allH);
        Reg::Exp(alphaH, alphaH, allH);
        Reg::Cast<float, half, toF0>(alphaF, alphaH, allH);
        Reg::StoreAlign(alphaArr8 + r * 8U, alphaF, m1F);

        Reg::Sub(xh, xh, mNewV, mKvH);
        Reg::Exp(xh, xh, mKvH);
        Reg::StoreAlign(rp, xh, mKvH);
        Reg::ReduceSum(lsH, xh, mKvH);
        Reg::Cast<float, half, toF0>(lsF, lsH, allH);

        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lPrevF, lAcc8 + r * 8U);
        Reg::Mul(lPrevF, lPrevF, alphaF, m1F);
        Reg::Add(lPrevF, lPrevF, lsF, m1F);
        Reg::StoreAlign(lAcc8 + r * 8U, lPrevF, m1F);
    }
    for (uint32_t r = mRows; r < mPad; ++r) {
        Reg::StoreAlign(halfBuf + r * kvTile, zH, mKvH);
    }
}

// OP 4d: Unified oAcc Rescaling VF (single instance for D=64/128/256 saves ~1 KB I-cache!)
__simd_vf__ inline void FlashRescaleOAccVF(__ubuf__ float* oAcc, __ubuf__ float* alphaArr8, uint32_t rows,
                                           uint32_t HeadD) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> alphaF, o0;
    const uint32_t nVec = HeadD >> 6U;
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(alphaF, alphaArr8 + r * 8U);
        __ubuf__ float* op = oAcc + r * HeadD;
        for (uint32_t v = 0; v < nVec; ++v) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o0, op);
            Reg::Mul(o0, o0, alphaF, allF);
            Reg::StoreAlign(op, o0, allF);
            op += 64U;
        }
    }
}

// OP 4e: 100% VLOOPV2_V310 Flat Output Accum VF (unit-step ++i -> VLOOPV2_V310!)
template <bool IsFirst>
__simd_vf__ inline void FlashAccumFlatVF(__ubuf__ float* oAcc, __ubuf__ half* halfBuf, uint32_t nElems) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};

    Reg::RegTensor<half> xh;
    Reg::RegTensor<float> ev, od, f0, f1, o0, o1;
    const uint32_t nVec = nElems >> 7U;
    __ubuf__ half* hp = halfBuf;
    __ubuf__ float* op = oAcc;
    for (uint32_t i = 0; i < nVec; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, hp);
        hp += 128U;
        Reg::Cast<float, half, toF0>(ev, xh, allH);
        Reg::Cast<float, half, toF1>(od, xh, allH);
        Reg::Interleave(f0, f1, ev, od);
        if constexpr (!IsFirst) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o0, op);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o1, op + 64U);
            Reg::Add(f0, o0, f0, allF);
            Reg::Add(f1, o1, f1, allF);
        }
        Reg::StoreAlign(op, f0, allF);
        Reg::StoreAlign(op + 64U, f1, allF);
        op += 128U;
    }
}

// OP 4f: Unified Final Normalization VF (single instance for D=64/128/256 saves ~1.8 KB I-cache; runs once/chunk!)
__simd_vf__ inline void FlashNormFlatVF(__ubuf__ half* halfBuf, __ubuf__ float* oAcc, __ubuf__ float* lAcc8,
                                        uint32_t rows, uint32_t HeadD) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cnt64H = 64U;
    Reg::MaskReg m64H = Reg::UpdateMask<half>(cnt64H);
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> vOne, vEps, lV, invLV, o0, o1, ev, od, zF;
    Reg::RegTensor<half> yh0, yh1, yh;
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vEps, 1e-12f);
    Reg::Duplicate(zF, 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lV, lAcc8 + r * 8U);
        Reg::Max(lV, lV, vEps, allF);
        Reg::Div(invLV, vOne, lV, allF);
        __ubuf__ float* op = oAcc + r * HeadD;
        __ubuf__ half* hp = halfBuf + r * HeadD;
        if (HeadD == 64U) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o0, op);
            Reg::Mul(o0, o0, invLV, allF);
            Reg::DeInterleave(ev, od, o0, zF);
            Reg::Cast<half, float, toH0>(yh0, ev, allH);
            Reg::Cast<half, float, toH1>(yh1, od, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(hp, yh, m64H);
        } else {
            const uint32_t nPairs = HeadD >> 7U;
            for (uint32_t p = 0; p < nPairs; ++p) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o0, op + p * 128U);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(o1, op + p * 128U + 64U);
                Reg::Mul(o0, o0, invLV, allF);
                Reg::Mul(o1, o1, invLV, allF);
                Reg::DeInterleave(ev, od, o0, o1);
                Reg::Cast<half, float, toH0>(yh0, ev, allH);
                Reg::Cast<half, float, toH1>(yh1, od, allH);
                Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
                Reg::StoreAlign(hp + p * 128U, yh, allH);
            }
        }
    }
}

// OP 5/6/7: Unified Pure-FP16 Binary VF (Kind 5=Add, 6=Mul, 7=MulSilu; single instance saves ~600 B I-cache!)
__simd_vf__ inline void BinaryOpVF(__ubuf__ half* aH, __ubuf__ half* bH, uint32_t count, uint32_t kind) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> ah, bh, th, vNeg1, vOne, vMaxExp;
    Reg::Duplicate(vNeg1, static_cast<half>(-1.0f));
    Reg::Duplicate(vOne, static_cast<half>(1.0f));
    Reg::Duplicate(vMaxExp, static_cast<half>(11.0f));

    const uint32_t nVec = count >> 7U;
    __ubuf__ half* ap = aH;
    __ubuf__ half* bp = bH;
    if (kind == 5U) {
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(ah, ap);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bp);
            bp += 128U;
            Reg::Add(ah, ah, bh, allH);
            Reg::StoreAlign(ap, ah, allH);
            ap += 128U;
        }
    } else if (kind == 6U) {
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(ah, ap);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bp);
            bp += 128U;
            Reg::Mul(ah, ah, bh, allH);
            Reg::StoreAlign(ap, ah, allH);
            ap += 128U;
        }
    } else {
        for (uint32_t i = 0; i < nVec; ++i) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(ah, ap);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bp);
            bp += 128U;
            Reg::Mul(th, bh, vNeg1, allH);
            Reg::Min(th, th, vMaxExp, allH);
            Reg::Exp(th, th, allH);
            Reg::Add(th, th, vOne, allH);
            Reg::Div(bh, bh, th, allH);
            Reg::Mul(ah, ah, bh, allH);
            Reg::StoreAlign(ap, ah, allH);
            ap += 128U;
        }
    }
}

// OP 8: Unified Pure-FP16 Unary VF (Mode 0 = SiLU, Mode 1 = Sigmoid; single instance saves ~500 B I-cache!)
__simd_vf__ inline void UnaryOpVF(__ubuf__ half* xH, uint32_t nElems, uint32_t mode) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> xh, t0, vOne, vZero, vMaxExp;
    Reg::Duplicate(vOne, static_cast<half>(1.0f));
    Reg::Duplicate(vZero, static_cast<half>(0.0f));
    Reg::Duplicate(vMaxExp, static_cast<half>(11.0f));
    const uint32_t nVec = nElems >> 7U;
    __ubuf__ half* xp = xH;
    for (uint32_t i = 0; i < nVec; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, xp);
        Reg::Sub(t0, vZero, xh, allH);
        Reg::Min(t0, t0, vMaxExp, allH);
        Reg::Exp(t0, t0, allH);
        Reg::Add(t0, t0, vOne, allH);
        if (mode == 0U) {
            Reg::Div(xh, xh, t0, allH);
        } else {
            Reg::Div(xh, vOne, t0, allH);
        }
        Reg::StoreAlign(xp, xh, allH);
        xp += 128U;
    }
}

// OP 10: Exact FP32 Sigmoid + FP16 probs writeback (nElems multiple of 64)
__simd_vf__ inline void SigmoidFlatVF(__ubuf__ float* probsF, __ubuf__ half* probsH, __ubuf__ half* logitsH,
                                      uint32_t nElems) {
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

    Reg::RegTensor<float> f0, f1, e0, e1, vZero, vOne, vMaxExp;
    Reg::RegTensor<half> xh, yh0, yh1, yh;
    Reg::Duplicate(vZero, 0.0f);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vMaxExp, 80.0f);

    const uint32_t nVec = (nElems + 127U) >> 7U;
    for (uint32_t i = 0; i < nVec; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, logitsH + i * 128U);
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Sub(e0, vZero, f0, allF);
        Reg::Sub(e1, vZero, f1, allF);
        Reg::Min(e0, e0, vMaxExp, allF);
        Reg::Min(e1, e1, vMaxExp, allF);
        Reg::Exp(e0, e0, allF);
        Reg::Exp(e1, e1, allF);
        Reg::Add(e0, e0, vOne, allF);
        Reg::Add(e1, e1, vOne, allF);
        Reg::Div(f0, vOne, e0, allF);
        Reg::Div(f1, vOne, e1, allF);
        Reg::RegTensor<float> pf0, pf1;
        Reg::Interleave(pf0, pf1, f0, f1);
        Reg::StoreAlign(probsF + i * 128U, pf0, allF);
        Reg::StoreAlign(probsF + i * 128U + 64U, pf1, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(probsH + i * 128U, yh, allH);
    }
}

// OP 10: Vectorized Top-K Router VF for E <= 64 (100% register-resident, zero scalar UB loads!)
__simd_vf__ inline void TopK64RowsVF(__ubuf__ int32_t* idsOut, __ubuf__ float* probsF, __ubuf__ float* biasF,
                                     uint32_t bCur, uint32_t E, uint32_t topK) {
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::MaskReg allI = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    uint32_t cntE = E;
    Reg::MaskReg maskE = Reg::UpdateMask<float>(cntE);
    Reg::RegTensor<float> biasV, rowP, scores, maxV, maxBrc, vNegInf;
    Reg::RegTensor<int32_t> idxV, winIdx, winBrc;
    Reg::MaskReg eqMask, winMask;
    Reg::UnalignReg uLoad, uStore;

    Reg::Duplicate(vNegInf, -1e30f);
    Reg::Arange(idxV, 0);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(biasV, biasF);

    __ubuf__ int32_t* dstPtr = idsOut;
    for (uint32_t r = 0; r < bCur; ++r) {
        __ubuf__ float* rowPtr = probsF + r * E;
        Reg::DataCopyUnAlignPre(uLoad, rowPtr);
        Reg::DataCopyUnAlign(rowP, uLoad, rowPtr);
        Reg::Add(scores, rowP, biasV, maskE);
        Reg::Select(scores, scores, vNegInf, maskE);
        for (uint32_t k = 0; k < topK; ++k) {
            Reg::ReduceMax(maxV, scores, allF);
            Reg::Duplicate(maxBrc, maxV, allF);
            Reg::Compare<float, CMPMODE::EQ>(eqMask, scores, maxBrc, allF);
            Reg::GatherMask<int32_t, Reg::GatherMaskMode::NO_STORE_REG>(winIdx, idxV, eqMask);
            Reg::DataCopyUnAlign(dstPtr, winIdx, uStore, 1U);
            Reg::Duplicate(winBrc, winIdx, allI);
            Reg::Compare<int32_t, CMPMODE::EQ>(winMask, idxV, winBrc, allI);
            Reg::Select(scores, vNegInf, scores, winMask);
        }
    }
    Reg::DataCopyUnAlignPost(dstPtr, uStore, 0);
}

// OP 9a: Causal Depthwise Conv1D (K=4) + SiLU Tile VF (100% VLOOPV2_V310, unit-step ++v!)
// buf holds (3 + tCur) rows of cTile halfs; w0..w3 each hold cTile halfs; out holds tCur rows of cTile halfs.
__simd_vf__ inline void Conv1dSiluTileVF(__ubuf__ half* out, __ubuf__ half* buf, __ubuf__ half* wBase, uint32_t tCur,
                                         uint32_t cTile) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> x0, x1, x2, x3, w0, w1, w2, w3, acc, e0, vOne, vZero, vMaxExp;
    Reg::Duplicate(vOne, static_cast<half>(1.0f));
    Reg::Duplicate(vZero, static_cast<half>(0.0f));
    Reg::Duplicate(vMaxExp, static_cast<half>(11.0f));
    const uint32_t nVec = cTile >> 7U;
    for (uint32_t t = 0; t < tCur; ++t) {
        __ubuf__ half* p0 = buf + (t + 0U) * cTile;
        __ubuf__ half* p1 = buf + (t + 1U) * cTile;
        __ubuf__ half* p2 = buf + (t + 2U) * cTile;
        __ubuf__ half* p3 = buf + (t + 3U) * cTile;
        __ubuf__ half* wp0 = wBase + 0U * cTile;
        __ubuf__ half* wp1 = wBase + 1U * cTile;
        __ubuf__ half* wp2 = wBase + 2U * cTile;
        __ubuf__ half* wp3 = wBase + 3U * cTile;
        __ubuf__ half* op = out + t * cTile;
        for (uint32_t v = 0; v < nVec; ++v) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, p0);
            p0 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w0, wp0);
            wp0 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, p1);
            p1 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w1, wp1);
            wp1 += 128U;
            Reg::Mul(acc, x0, w0, allH);
            Reg::MulAddDst(acc, x1, w1, allH);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, p2);
            p2 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w2, wp2);
            wp2 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, p3);
            p3 += 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w3, wp3);
            wp3 += 128U;
            Reg::MulAddDst(acc, x2, w2, allH);
            Reg::MulAddDst(acc, x3, w3, allH);
            Reg::Sub(e0, vZero, acc, allH);
            Reg::Min(e0, e0, vMaxExp, allH);
            Reg::Exp(e0, e0, allH);
            Reg::Add(e0, e0, vOne, allH);
            Reg::Div(acc, acc, e0, allH);
            Reg::StoreAlign(op, acc, allH);
            op += 128U;
        }
    }
}

// OP 9b: Overlap-safe Conv1D state copy (copies src[tCur..tCur+2] -> dst[0..2], safe for dst==src and all tCur >= 1!)
__simd_vf__ inline void ShiftConvStateVF(__ubuf__ half* dst, __ubuf__ half* src, uint32_t tCur, uint32_t cTile) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> r0;
    const uint32_t nVec = cTile >> 7U;
    for (uint32_t tap = 0; tap < 3U; ++tap) {
        __ubuf__ half* sp = src + (tCur + tap) * cTile;
        __ubuf__ half* dp = dst + tap * cTile;
        for (uint32_t v = 0; v < nVec; ++v) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r0, sp);
            sp += 128U;
            Reg::StoreAlign(dp, r0, allH);
            dp += 128U;
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

// OP 9c: Exact FP32 Gate-Fold & Beta VF (single instance saves ~1.2 KB I-cache; runs once/layer on Hv=16!)
__simd_vf__ inline void ComputeGateBetaVF(__ubuf__ half* rawA, __ubuf__ half* rawB, __ubuf__ float* gOutF,
                                          __ubuf__ float* coefF, __ubuf__ float* biasF, uint32_t sCur, uint32_t Hv,
                                          uint32_t outDecay, uint32_t gateFold) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t cntHvH = Hv;
    Reg::MaskReg mHvH = Reg::UpdateMask<half>(cntHvH);
    uint32_t cntHvF = Hv;
    Reg::MaskReg mHvF = Reg::UpdateMask<float>(cntHvF);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> vCoef, vBias, zF, vOne, vMaxExp, ev, od, aF, bF, mF, negF, absF, eF, spF, gF, dF, tmpF;
    Reg::RegTensor<half> ah, bh, yh0, yh1, dh;
    Reg::Duplicate(zF, 0.0f);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vMaxExp, 80.0f);
    if (gateFold != 0U) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(vCoef, coefF);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(vBias, biasF);
    }

    for (uint32_t t = 0; t < sCur; ++t) {
        __ubuf__ half* ap = rawA + t * Hv;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(ah, ap);
        Reg::Cast<float, half, toF0>(ev, ah, allH);
        Reg::Cast<float, half, toF1>(od, ah, allH);
        Reg::Interleave(aF, tmpF, ev, od);
        if (gateFold != 0U) {
            Reg::Add(aF, aF, vBias, mHvF);
            Reg::Max(mF, aF, zF, mHvF);
            Reg::Sub(negF, zF, aF, mHvF);
            Reg::Max(absF, aF, negF, mHvF);
            Reg::Sub(negF, zF, absF, mHvF);
            Reg::Exp(eF, negF, mHvF);
            Reg::Add(eF, eF, vOne, mHvF);
            Reg::Log(spF, eF, mHvF);
            Reg::Add(spF, mF, spF, mHvF);
            Reg::Mul(gF, vCoef, spF, mHvF);
        } else {
            gF = aF;
        }
        Reg::StoreAlign(gOutF + t * Hv, gF, mHvF);
        if (outDecay != 0U) {
            Reg::Exp(dF, gF, mHvF);
            Reg::DeInterleave(ev, od, dF, zF);
            Reg::Cast<half, float, toH0>(yh0, ev, allH);
            Reg::Cast<half, float, toH1>(yh1, od, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(dh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(ap, dh, mHvH);
        }

        if (gateFold != 0U) {
            __ubuf__ half* bp = rawB + t * Hv;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bh, bp);
            Reg::Cast<float, half, toF0>(ev, bh, allH);
            Reg::Cast<float, half, toF1>(od, bh, allH);
            Reg::Interleave(bF, tmpF, ev, od);
            Reg::Sub(negF, zF, bF, mHvF);
            Reg::Min(negF, negF, vMaxExp, mHvF);
            Reg::Exp(eF, negF, mHvF);
            Reg::Add(eF, eF, vOne, mHvF);
            Reg::Div(dF, vOne, eF, mHvF);
            Reg::DeInterleave(ev, od, dF, zF);
            Reg::Cast<half, float, toH0>(yh0, ev, allH);
            Reg::Cast<half, float, toH1>(yh1, od, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(dh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(bp, dh, mHvH);
        }
    }
}

class KernelCannVmBase {
protected:
    __aicore__ inline void InitVmBase(GM_ADDR cmd_buf, GM_ADDR status, uint32_t cElems) {
        cmdElems = cElems;
        cmdGm.SetGlobalBuffer((__gm__ int32_t*)cmd_buf, cmdElems);
        statusGm.SetGlobalBuffer((__gm__ half*)status, 16U);

        pipe.InitBuffer(bufL1Main, 466944U);
        pipe.InitBuffer(bufB1, 32768U);
        pipe.InitBuffer(bufA2, 32768U);
        pipe.InitBuffer(bufB2, 32768U);
        pipe.InitBuffer(outQueueCO1, 2, 32768U);

        pipe.InitBuffer(ubPoolA, 32768U);
        pipe.InitBuffer(ubPoolB, 32768U);
        pipe.InitBuffer(ubPoolC, 32768U);
        pipe.InitBuffer(ubSmall, 16384U);
    }

    __aicore__ inline void WriteVmDoneStatus() {
        LocalTensor<half> st = ubPoolA.Get<half>();
        Duplicate(st, static_cast<half>(1.0f), 16U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(statusGm, st, 16U);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline float BitsToFloat(int32_t bits) {
        union {
            int32_t i;
            float f;
        } u;
        u.i = bits;
        return u.f;
    }

    template <bool EnableGated128>
    __aicore__ inline void RunRmsNormBatchCommon(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR resOutBase,
                                                 GM_ADDR normOutBase, GM_ADDR wBase, uint32_t M, uint32_t H,
                                                 uint32_t in0Off, int32_t in1Off, uint32_t gOff, int32_t resOutOff,
                                                 uint32_t normOutOff, float eps) {
        const bool isGated = (in1Off >= 0) && (resOutOff == -2);
        const bool hasRes = (in1Off >= 0) && !isGated;
        const bool loadIn1 = (in1Off >= 0);
        GlobalTensor<half> x0Gm, x1Gm, gGm, resGm, yGm;
        x0Gm.SetGlobalBuffer((__gm__ half*)(in0Base + in0Off), M * H);
        if (loadIn1) {
            x1Gm.SetGlobalBuffer((__gm__ half*)(in1Base + static_cast<uint32_t>(in1Off)), M * H);
        }
        if (hasRes) {
            resGm.SetGlobalBuffer((__gm__ half*)(resOutBase + static_cast<uint32_t>(resOutOff)), M * H);
        }
        gGm.SetGlobalBuffer((__gm__ half*)(wBase + gOff), H);
        yGm.SetGlobalBuffer((__gm__ half*)(normOutBase + normOutOff), M * H);

        LocalTensor<float> xFTmp = ubPoolA.Get<float>();
        LocalTensor<half> x0H0 = ubPoolB.Get<half>()[0];
        LocalTensor<half> x1H0 = ubPoolB.Get<half>()[8192];
        LocalTensor<half> x0H1 = ubPoolC.Get<half>()[0];
        LocalTensor<half> x1H1 = ubPoolC.Get<half>()[8192];
        LocalTensor<half> gH = ubSmall.Get<half>()[0];
        LocalTensor<float> scTmp = ubSmall.Get<float>()[3072];

        DataCopy(gH, gGm, H);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

        const float invH = 1.0f / static_cast<float>(static_cast<int32_t>(H));
        uint32_t maxB = 8192U / H;
        if (maxB > 64U) {
            maxB = 64U;
        }
        if (maxB == 0U) {
            maxB = 1U;
        }
        const uint32_t nBatches = (M + maxB - 1U) / maxB;
        if (nBatches == 0U) {
            return;
        }

        {
            const uint32_t b0 = (maxB <= M) ? maxB : M;
            DataCopy(x0H0, x0Gm[0], b0 * H);
            if (loadIn1) {
                DataCopy(x1H0, x1Gm[0], b0 * H);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t bi = 0; bi < nBatches; ++bi) {
            const uint32_t slot = bi & 1U;
            const uint32_t m = bi * maxB;
            const uint32_t bCur = ((m + maxB) <= M) ? maxB : (M - m);
            const uint32_t elems = bCur * H;

            if (bi + 1U < nBatches) {
                const uint32_t nSlot = (bi + 1U) & 1U;
                const uint32_t nm = (bi + 1U) * maxB;
                const uint32_t nbCur = ((nm + maxB) <= M) ? maxB : (M - nm);
                const uint32_t nElems = nbCur * H;
                if (bi + 1U >= 2U) {
                    if (nSlot == 0U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    } else {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                    }
                }
                LocalTensor<half> nx0 = (nSlot == 0U) ? x0H0 : x0H1;
                LocalTensor<half> nx1 = (nSlot == 0U) ? x1H0 : x1H1;
                DataCopy(nx0, x0Gm[nm * H], nElems);
                if (loadIn1) {
                    DataCopy(nx1, x1Gm[nm * H], nElems);
                }
                if (nSlot == 0U) {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
            }

            if (slot == 0U) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (bi >= 2U) {
                if (slot == 0U) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                }
            }

            LocalTensor<half> cx0 = (slot == 0U) ? x0H0 : x0H1;
            LocalTensor<half> cx1 = (slot == 0U) ? x1H0 : x1H1;

            if constexpr (EnableGated128) {
                if (isGated && H == 128U) {
                    VF_CALL<RmsNormGated128VF>((__ubuf__ half*)cx0.GetPhyAddr(), (__ubuf__ half*)cx1.GetPhyAddr(),
                                               (__ubuf__ half*)gH.GetPhyAddr(), (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                               (__ubuf__ float*)scTmp.GetPhyAddr(), bCur, invH, eps);
                } else if (hasRes) {
                    VF_CALL<RmsNormBatchVF<true>>((__ubuf__ half*)cx0.GetPhyAddr(), (__ubuf__ half*)cx1.GetPhyAddr(),
                                                  (__ubuf__ half*)gH.GetPhyAddr(), (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                  (__ubuf__ float*)scTmp.GetPhyAddr(), bCur, H, invH, eps);
                } else {
                    VF_CALL<RmsNormBatchVF<false>>((__ubuf__ half*)cx0.GetPhyAddr(), (__ubuf__ half*)cx1.GetPhyAddr(),
                                                   (__ubuf__ half*)gH.GetPhyAddr(), (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                   (__ubuf__ float*)scTmp.GetPhyAddr(), bCur, H, invH, eps);
                }
            } else {
                if (hasRes) {
                    VF_CALL<RmsNormBatchVF<true>>((__ubuf__ half*)cx0.GetPhyAddr(), (__ubuf__ half*)cx1.GetPhyAddr(),
                                                  (__ubuf__ half*)gH.GetPhyAddr(), (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                  (__ubuf__ float*)scTmp.GetPhyAddr(), bCur, H, invH, eps);
                } else {
                    VF_CALL<RmsNormBatchVF<false>>((__ubuf__ half*)cx0.GetPhyAddr(), (__ubuf__ half*)cx1.GetPhyAddr(),
                                                   (__ubuf__ half*)gH.GetPhyAddr(), (__ubuf__ float*)xFTmp.GetPhyAddr(),
                                                   (__ubuf__ float*)scTmp.GetPhyAddr(), bCur, H, invH, eps);
                }
            }

            if (slot == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (hasRes) {
                    DataCopy(resGm[m * H], cx1, elems);
                }
                DataCopy(yGm[m * H], cx0, elems);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                if (hasRes) {
                    DataCopy(resGm[m * H], cx1, elems);
                }
                DataCopy(yGm[m * H], cx0, elems);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (nBatches >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    __aicore__ inline void PrefetchAChunk(const LocalTensor<half>& a1Full, const GlobalTensor<half>& xGm, uint32_t m0,
                                          uint32_t mSub0, uint32_t mPad0, bool dualSlab, uint32_t mSub1, uint32_t mPad1,
                                          uint32_t K, uint32_t slab1OffHalf, uint32_t slotOffHalf, uint32_t ki0,
                                          uint32_t kCnt) {
        Nd2NzParams a0P;
        a0P.ndNum = 1;
        a0P.nValue = static_cast<uint16_t>(mSub0);
        a0P.dValue = static_cast<uint16_t>(kCnt * 64U);
        a0P.srcNdMatrixStride = 0;
        a0P.srcDValue = static_cast<uint16_t>(K);
        a0P.dstNzC0Stride = static_cast<uint16_t>(mPad0);
        a0P.dstNzNStride = 1;
        a0P.dstNzMatrixStride = 0;
        DataCopy(a1Full[slotOffHalf], xGm[m0 * K + ki0 * 64U], a0P);
        if (dualSlab) {
            Nd2NzParams a1P;
            a1P.ndNum = 1;
            a1P.nValue = static_cast<uint16_t>(mSub1);
            a1P.dValue = static_cast<uint16_t>(kCnt * 64U);
            a1P.srcNdMatrixStride = 0;
            a1P.srcDValue = static_cast<uint16_t>(K);
            a1P.dstNzC0Stride = static_cast<uint16_t>(mPad1);
            a1P.dstNzNStride = 1;
            a1P.dstNzMatrixStride = 0;
            DataCopy(a1Full[slotOffHalf + slab1OffHalf], xGm[(m0 + 128U) * K + ki0 * 64U], a1P);
        }
    }

    __aicore__ inline void LoadVdeqBatchToL1(const LocalTensor<half>& sAllHalf, const LocalTensor<half>& tmpHalfChunk,
                                             const LocalTensor<float>& deqUbF32, const LocalTensor<uint64_t>& curDeqL1,
                                             const GlobalTensor<half>& sGm, bool scalesPreloaded, uint32_t nPadTotal,
                                             uint32_t n0, float scaleMul, bool waitPrevFix, uint32_t bankId) {
        const uint32_t nRem = nPadTotal - n0;
        const uint32_t batchN = (nRem >= 512U) ? 512U : nRem;
        if (waitPrevFix) {
            if (bankId == 0U)
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
            else
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
        }
        __ubuf__ half* srcS = (__ubuf__ half*)sAllHalf[n0].GetPhyAddr();
        if (!scalesPreloaded) {
            DataCopy(tmpHalfChunk, sGm[n0], batchN);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            srcS = (__ubuf__ half*)tmpHalfChunk.GetPhyAddr();
        }
        VF_CALL<BuildVdeq512VF>((__ubuf__ float*)deqUbF32.GetPhyAddr(), srcS, scaleMul);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(curDeqL1.ReinterpretCast<float>(), deqUbF32, batchN * 2U);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        if (!scalesPreloaded) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
    }

    template <bool StaticCausalOnly>
    __aicore__ inline void
    RunFlashGroupCommon(const LocalTensor<half>& a1Buf, const LocalTensor<half>& pBuf, const LocalTensor<half>& b1Buf,
                        const LocalTensor<half>& kL1Base, const LocalTensor<half>& vL1Base, bool kvCachedInL1,
                        uint32_t kvTile, const GlobalTensor<half>& kCacheGm, const GlobalTensor<half>& vCacheGm,
                        const GlobalTensor<half>& outGm, uint32_t kh, uint32_t mRows, uint32_t mPad, uint32_t D,
                        uint32_t qDim, uint32_t maxSeq, uint32_t pastLen, uint32_t validS, bool dynIsCausal,
                        uint32_t outBaseQh, bool dynIsSingleToken) {
        const bool isCausal = StaticCausalOnly ? true : dynIsCausal;
        const bool isSingleToken = StaticCausalOnly ? false : dynIsSingleToken;
        LocalTensor<float> oAcc0 = ubPoolA.Get<float>();       // 32 KB (rows 0..63 for D=128, or all rows for D=64/256)
        LocalTensor<float> oAcc1 = ubPoolB.Get<float>();       // 32 KB (rows 64..127 for D=128)
        LocalTensor<half> halfBuf = ubPoolC.Get<half>();       // 32 KB (128x128 halfs)
        LocalTensor<half> mOld16 = ubSmall.Get<half>()[0];     // 128 x 16 halfs = 4096 B ([0..4095 B])
        LocalTensor<half> rmArr16 = ubSmall.Get<half>()[2048]; // 128 x 16 halfs = 4096 B ([4096..8191 B])
        LocalTensor<float> lAcc8 = ubSmall.Get<float>()[2048]; // 128 x 8 floats = 4096 B ([8192..12287 B])

        const uint32_t totalLen = pastLen + validS;
        const uint32_t mBlocks = mPad / 16U;
        const uint32_t dBlocks = D / 16U;
        const uint32_t k16Cnt = kvTile >> 4U; // 8 for kvTile=128, 4 for kvTile=64
        const uint32_t kvTileElems = kvTile * D;

        LocalTensor<half> a2 = bufA2.Get<half>();
        LocalTensor<half> b2 = bufB2.Get<half>();
        const uint32_t khCacheBase = kh * maxSeq * D;

        // When kvCachedInL1 (all Prefill S<=512, D<=128):
        //   - Launch kv0=0 QK Mmad BEFORE loop into outQueueCO1 slot 0;
        //   - Overlap LoadData(b2, V) with Fixpipe(QK) + Softmax + Rescale + DataCopy(pBuf);
        //   - Overlap next kv0+1 LoadData(Q, K) + Mmad(QK) into outQueueCO1 slot 1 with Fixpipe(PV) + FlashAccumFlatVF!
        if (kvCachedInL1 && totalLen > 0U) {
            LoadData2DParamsV2 loadA0(0, 0, 1, static_cast<uint16_t>(dBlocks * mBlocks), 1, 1, false, 0);
            LoadData(a2, a1Buf, loadA0);
            LoadData2DParamsV2 loadB0(0, 0, 1, static_cast<uint16_t>(dBlocks * k16Cnt), 1, 1, false, 0);
            LoadData(b2, kL1Base[0], loadB0);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
            LocalTensor<half> c1Init = outQueueCO1.AllocTensor<half>();
            MmadParams mmadQK0;
            mmadQK0.m = static_cast<uint16_t>(mPad);
            mmadQK0.n = static_cast<uint16_t>(kvTile);
            mmadQK0.k = static_cast<uint16_t>(D);
            mmadQK0.cmatrixInitVal = true;
            mmadQK0.cmatrixSource = false;
            Mmad(c1Init, a2, b2, mmadQK0);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            outQueueCO1.EnQue(c1Init);
        }

        for (uint32_t kv0 = 0; kv0 < totalLen; kv0 += kvTile) {
            const uint32_t kCur = ((kv0 + kvTile) <= totalLen) ? kvTile : (totalLen - kv0);
            const uint32_t tileIdx = (kvTile == 128U) ? (kv0 >> 7U) : (kv0 >> 6U);
            const uint32_t kvElemOff = khCacheBase + kv0 * D;

            if (!kvCachedInL1) {
                Nd2NzParams kNd2Nz;
                kNd2Nz.ndNum = 1;
                kNd2Nz.nValue = static_cast<uint16_t>(kCur);
                kNd2Nz.dValue = static_cast<uint16_t>(D);
                kNd2Nz.srcNdMatrixStride = 0;
                kNd2Nz.srcDValue = static_cast<uint16_t>(D);
                kNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kvTile);
                kNd2Nz.dstNzNStride = 1;
                kNd2Nz.dstNzMatrixStride = 0;
                DataCopy(b1Buf, kCacheGm[kvElemOff], kNd2Nz);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                LoadData2DParamsV2 loadA(0, 0, 1, static_cast<uint16_t>(dBlocks * mBlocks), 1, 1, false, 0);
                LoadData(a2, a1Buf, loadA);
                LoadData2DParamsV2 loadB(0, 0, 1, static_cast<uint16_t>(dBlocks * k16Cnt), 1, 1, false, 0);
                LoadData(b2, b1Buf, loadB);
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                LocalTensor<half> c1 = outQueueCO1.AllocTensor<half>();
                MmadParams mmadQK;
                mmadQK.m = static_cast<uint16_t>(mPad);
                mmadQK.n = static_cast<uint16_t>(kvTile);
                mmadQK.k = static_cast<uint16_t>(D);
                mmadQK.cmatrixInitVal = true;
                mmadQK.cmatrixSource = false;
                Mmad(c1, a2, b2, mmadQK);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                outQueueCO1.EnQue(c1);
            } else {
                // Overlapped path: wait for QK Mmad to finish reading b2, then IMMEDIATELY start 8x transposed V loads
                // into b2 in parallel with Fixpipe(QK) + Softmax + Rescale + DataCopy(pBuf)!
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                LocalTensor<half> vSrcL1 = vL1Base[tileIdx * kvTileElems];
                LoadData2DParamsV2 loadV(0, 0, 1, static_cast<uint16_t>(dBlocks), static_cast<uint16_t>(k16Cnt), 1U,
                                         true, 0);
                for (uint32_t k16 = 0; k16 < k16Cnt; ++k16) {
                    LoadData(b2[(k16 * dBlocks) * 256U], vSrcL1[k16 * 256U], loadV);
                }
            }

            LocalTensor<half> c1 = outQueueCO1.DeQue<half>();
            FixpipeParamsV220 fixQK;
            fixQK.nSize = static_cast<uint16_t>(kvTile);
            fixQK.mSize = static_cast<uint16_t>(mRows);
            fixQK.srcStride = static_cast<uint16_t>(mPad);
            fixQK.dstStride = kvTile;
            fixQK.quantPre = QuantMode_t::NoQuant;
            fixQK.ndNum = 1;
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            Fixpipe<half, half, CFG_ROW_MAJOR>(halfBuf, c1, fixQK);
            outQueueCO1.FreeTensor(c1);

            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);

            const bool fullValid = (kCur == kvTile) && ((!isCausal) || (kv0 + kvTile <= pastLen + 1U));
            const uint32_t rStart = (isCausal && kv0 > pastLen) ? (kv0 - pastLen) : 0U;
            if (!fullValid && rStart < mRows) {
                VF_CALL<FlashCausalMaskVF>((__ubuf__ half*)halfBuf.GetPhyAddr(), rStart, mRows, kvTile, kCur, kv0,
                                           pastLen, isCausal ? 1U : 0U);
                PipeBarrier<PIPE_V>();
            }
            if (kv0 == 0U) {
                VF_CALL<FlashSoftmaxFirstVF>((__ubuf__ half*)halfBuf.GetPhyAddr(), (__ubuf__ half*)mOld16.GetPhyAddr(),
                                             (__ubuf__ float*)lAcc8.GetPhyAddr(), mRows, mPad, kvTile);
            } else {
                VF_CALL<FlashSoftmaxNextVF>((__ubuf__ half*)halfBuf.GetPhyAddr(), (__ubuf__ half*)mOld16.GetPhyAddr(),
                                            (__ubuf__ float*)lAcc8.GetPhyAddr(), (__ubuf__ half*)rmArr16.GetPhyAddr(),
                                            rStart, mRows, mPad, kvTile);
                PipeBarrier<PIPE_V>();
                if (rStart < mRows) {
                    const uint32_t oSplit = (D == 128U) ? 64U : 128U;
                    __ubuf__ float* alphaPtr = (__ubuf__ float*)rmArr16.GetPhyAddr();
                    if (rStart < oSplit) {
                        const uint32_t rEnd0 = (mRows < oSplit) ? mRows : oSplit;
                        const uint32_t cnt0 = rEnd0 - rStart;
                        VF_CALL<FlashRescaleOAccVF>((__ubuf__ float*)oAcc0[rStart * D].GetPhyAddr(),
                                                    alphaPtr + rStart * 8U, cnt0, D);
                    }
                    if (mRows > oSplit && D == 128U) {
                        const uint32_t rBeg1 = (rStart > oSplit) ? rStart : oSplit;
                        const uint32_t cnt1 = mRows - rBeg1;
                        VF_CALL<FlashRescaleOAccVF>((__ubuf__ float*)oAcc1[(rBeg1 - oSplit) * 128U].GetPhyAddr(),
                                                    alphaPtr + rBeg1 * 8U, cnt1, 128U);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            Nd2NzParams pNd2Nz;
            pNd2Nz.ndNum = 1;
            pNd2Nz.nValue = static_cast<uint16_t>(mRows);
            pNd2Nz.dValue = static_cast<uint16_t>(kvTile);
            pNd2Nz.srcNdMatrixStride = 0;
            pNd2Nz.srcDValue = static_cast<uint16_t>(kvTile);
            pNd2Nz.dstNzC0Stride = static_cast<uint16_t>(mPad);
            pNd2Nz.dstNzNStride = 1;
            pNd2Nz.dstNzMatrixStride = 0;
            DataCopy(pBuf, halfBuf, pNd2Nz);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

            if (!kvCachedInL1) {
                if (kCur < kvTile) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    Duplicate(halfBuf, static_cast<half>(0.0f), kvTile * D);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyParams zParams;
                    zParams.blockCount = 1;
                    zParams.blockLen = static_cast<uint16_t>((kvTile * D * sizeof(half)) / 32U);
                    zParams.srcStride = 0;
                    zParams.dstStride = 0;
                    DataCopy(b1Buf, halfBuf, zParams);
                    PipeBarrier<PIPE_ALL>();
                }
                Nd2NzParams vNd2Nz;
                vNd2Nz.ndNum = 1;
                vNd2Nz.nValue = static_cast<uint16_t>(kCur);
                vNd2Nz.dValue = static_cast<uint16_t>(D);
                vNd2Nz.srcNdMatrixStride = 0;
                vNd2Nz.srcDValue = static_cast<uint16_t>(D);
                vNd2Nz.dstNzC0Stride = static_cast<uint16_t>(kvTile);
                vNd2Nz.dstNzNStride = 1;
                vNd2Nz.dstNzMatrixStride = 0;
                DataCopy(b1Buf, vCacheGm[kvElemOff], vNd2Nz);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            LoadData2DParamsV2 loadP(0, 0, 1, static_cast<uint16_t>(k16Cnt * mBlocks), 1, 1, false, 0);
            LoadData(a2, pBuf, loadP);
            if (!kvCachedInL1) {
                LoadData2DParamsV2 loadV(0, 0, 1, static_cast<uint16_t>(dBlocks), static_cast<uint16_t>(k16Cnt), 1U,
                                         true, 0);
                for (uint32_t k16 = 0; k16 < k16Cnt; ++k16) {
                    LoadData(b2[(k16 * dBlocks) * 256U], b1Buf[k16 * 256U], loadV);
                }
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

            c1 = outQueueCO1.AllocTensor<half>();
            MmadParams mmadPV;
            mmadPV.m = static_cast<uint16_t>(mPad);
            mmadPV.n = static_cast<uint16_t>(D);
            mmadPV.k = static_cast<uint16_t>(kvTile);
            mmadPV.cmatrixInitVal = true;
            mmadPV.cmatrixSource = false;
            Mmad(c1, a2, b2, mmadPV);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            outQueueCO1.EnQue(c1);

            // Launch NEXT tile's QK Mmad into 2nd CO1 slot in parallel with Fixpipe(PV) + FlashAccumFlatVF!
            if (kvCachedInL1 && (kv0 + kvTile) < totalLen) {
                LoadData2DParamsV2 loadAN(0, 0, 1, static_cast<uint16_t>(dBlocks * mBlocks), 1, 1, false, 0);
                LoadData(a2, a1Buf, loadAN);
                LoadData2DParamsV2 loadBN(0, 0, 1, static_cast<uint16_t>(dBlocks * k16Cnt), 1, 1, false, 0);
                LoadData(b2, kL1Base[(tileIdx + 1U) * kvTileElems], loadBN);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
                LocalTensor<half> c1Next = outQueueCO1.AllocTensor<half>();
                MmadParams mmadQKN;
                mmadQKN.m = static_cast<uint16_t>(mPad);
                mmadQKN.n = static_cast<uint16_t>(kvTile);
                mmadQKN.k = static_cast<uint16_t>(D);
                mmadQKN.cmatrixInitVal = true;
                mmadQKN.cmatrixSource = false;
                Mmad(c1Next, a2, b2, mmadQKN);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                outQueueCO1.EnQue(c1Next);
            }

            c1 = outQueueCO1.DeQue<half>();
            FixpipeParamsV220 fixPV;
            fixPV.nSize = static_cast<uint16_t>(D);
            fixPV.mSize = static_cast<uint16_t>(mRows);
            fixPV.srcStride = static_cast<uint16_t>(mPad);
            fixPV.dstStride = D;
            fixPV.quantPre = QuantMode_t::NoQuant;
            fixPV.ndNum = 1;
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            Fixpipe<half, half, CFG_ROW_MAJOR>(halfBuf, c1, fixPV);
            outQueueCO1.FreeTensor(c1);

            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);

            const uint32_t oSplit = (D == 128U) ? 64U : 128U;
            const uint32_t rows0 = (mRows < oSplit) ? mRows : oSplit;
            const uint32_t elems0 = ((rows0 * D + 127U) / 128U) * 128U;
            if (kv0 == 0U) {
                VF_CALL<FlashAccumFlatVF<true>>((__ubuf__ float*)oAcc0.GetPhyAddr(),
                                                (__ubuf__ half*)halfBuf.GetPhyAddr(), elems0);
                if (mRows > oSplit && D == 128U) {
                    VF_CALL<FlashAccumFlatVF<true>>((__ubuf__ float*)oAcc1.GetPhyAddr(),
                                                    (__ubuf__ half*)halfBuf[oSplit * 128U].GetPhyAddr(),
                                                    (mRows - oSplit) * 128U);
                }
            } else {
                VF_CALL<FlashAccumFlatVF<false>>((__ubuf__ float*)oAcc0.GetPhyAddr(),
                                                 (__ubuf__ half*)halfBuf.GetPhyAddr(), elems0);
                if (mRows > oSplit && D == 128U) {
                    VF_CALL<FlashAccumFlatVF<false>>((__ubuf__ float*)oAcc1.GetPhyAddr(),
                                                     (__ubuf__ half*)halfBuf[oSplit * 128U].GetPhyAddr(),
                                                     (mRows - oSplit) * 128U);
                }
            }
            PipeBarrier<PIPE_V>();
        }

        const uint32_t oSplit = (D == 128U) ? 64U : 128U;
        const uint32_t rows0 = (mRows < oSplit) ? mRows : oSplit;
        VF_CALL<FlashNormFlatVF>((__ubuf__ half*)halfBuf.GetPhyAddr(), (__ubuf__ float*)oAcc0.GetPhyAddr(),
                                 (__ubuf__ float*)lAcc8.GetPhyAddr(), rows0, D);
        if (D == 128U && mRows > oSplit) {
            VF_CALL<FlashNormFlatVF>((__ubuf__ half*)halfBuf[oSplit * 128U].GetPhyAddr(),
                                     (__ubuf__ float*)oAcc1.GetPhyAddr(),
                                     (__ubuf__ float*)lAcc8[oSplit * 8U].GetPhyAddr(), mRows - oSplit, 128U);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        if (isSingleToken) {
            DataCopy(outGm[outBaseQh * D], halfBuf, mRows * D);
        } else {
            DataCopyParams outP;
            outP.blockCount = static_cast<uint16_t>(mRows);
            outP.blockLen = static_cast<uint16_t>((D * sizeof(half)) / 32U);
            outP.srcStride = 0;
            outP.dstStride = static_cast<uint16_t>(((qDim - D) * sizeof(half)) / 32U);
            DataCopy(outGm[outBaseQh * D], halfBuf, outP);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void RunBinaryCommon(GM_ADDR in0Base, GM_ADDR in1Base, GM_ADDR outBase, uint32_t kind,
                                           uint32_t total, uint32_t aOff, uint32_t bOff, uint32_t yOff) {
        GlobalTensor<half> aGm, bGm, yGm;
        aGm.SetGlobalBuffer((__gm__ half*)(in0Base + aOff), total);
        bGm.SetGlobalBuffer((__gm__ half*)(in1Base + bOff), total);
        yGm.SetGlobalBuffer((__gm__ half*)(outBase + yOff), total);

        // 2-slot ping-pong: kTile=8192 halfs (16 KB per buffer; ubPoolA/B hold 2 slots of aH+bH!)
        const uint32_t kTile = 8192U;
        LocalTensor<half> aH0 = ubPoolA.Get<half>()[0];
        LocalTensor<half> bH0 = ubPoolA.Get<half>()[8192];
        LocalTensor<half> aH1 = ubPoolB.Get<half>()[0];
        LocalTensor<half> bH1 = ubPoolB.Get<half>()[8192];

        const uint32_t nTiles = (total + kTile - 1U) / kTile;
        if (nTiles == 0U)
            return;

        // Prefetch tile 0
        {
            const uint32_t cur0 = (kTile <= total) ? kTile : total;
            const uint32_t pad0 = ((cur0 + 15U) / 16U) * 16U;
            DataCopy(aH0, aGm[0], pad0);
            DataCopy(bH0, bGm[0], pad0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t ti = 0; ti < nTiles; ++ti) {
            const uint32_t slot = ti & 1U;
            const uint32_t off = ti * kTile;
            const uint32_t cur = ((off + kTile) <= total) ? kTile : (total - off);
            const uint32_t pad = ((cur + 15U) / 16U) * 16U;

            if (ti + 1U < nTiles) {
                const uint32_t nSlot = (ti + 1U) & 1U;
                const uint32_t nOff = (ti + 1U) * kTile;
                const uint32_t nCur = ((nOff + kTile) <= total) ? kTile : (total - nOff);
                const uint32_t nPad = ((nCur + 15U) / 16U) * 16U;
                if (ti + 1U >= 2U) {
                    if (nSlot == 0U)
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
                LocalTensor<half> naH = (nSlot == 0U) ? aH0 : aH1;
                LocalTensor<half> nbH = (nSlot == 0U) ? bH0 : bH1;
                DataCopy(naH, aGm[nOff], nPad);
                DataCopy(nbH, bGm[nOff], nPad);
                if (nSlot == 0U)
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (slot == 0U)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (ti >= 2U) {
                if (slot == 0U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }

            LocalTensor<half> aH = (slot == 0U) ? aH0 : aH1;
            LocalTensor<half> bH = (slot == 0U) ? bH0 : bH1;

            const uint32_t vecPad = ((pad + 127U) / 128U) * 128U;
            VF_CALL<BinaryOpVF>((__ubuf__ half*)aH.GetPhyAddr(), (__ubuf__ half*)bH.GetPhyAddr(), vecPad, kind);

            if (slot == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(yGm[off], aH, pad);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(yGm[off], aH, pad);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (nTiles >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    __aicore__ inline void RunUnarySiluCommon(GM_ADDR inBase, GM_ADDR outBase, uint32_t total, uint32_t xOff,
                                              uint32_t yOff, uint32_t unaryMode) {
        GlobalTensor<half> xGm, yGm;
        xGm.SetGlobalBuffer((__gm__ half*)(inBase + xOff), total);
        yGm.SetGlobalBuffer((__gm__ half*)(outBase + yOff), total);

        const uint32_t kTile = 16384U; // 32 KB per slot (ubPoolA / ubPoolB)
        LocalTensor<half> xH0 = ubPoolA.Get<half>();
        LocalTensor<half> xH1 = ubPoolB.Get<half>();

        const uint32_t nTiles = (total + kTile - 1U) / kTile;
        if (nTiles == 0U)
            return;

        {
            const uint32_t cur0 = (kTile <= total) ? kTile : total;
            const uint32_t pad0 = ((cur0 + 15U) / 16U) * 16U;
            DataCopy(xH0, xGm[0], pad0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        for (uint32_t ti = 0; ti < nTiles; ++ti) {
            const uint32_t slot = ti & 1U;
            const uint32_t off = ti * kTile;
            const uint32_t cur = ((off + kTile) <= total) ? kTile : (total - off);
            const uint32_t pad = ((cur + 15U) / 16U) * 16U;

            if (ti + 1U < nTiles) {
                const uint32_t nSlot = (ti + 1U) & 1U;
                const uint32_t nOff = (ti + 1U) * kTile;
                const uint32_t nCur = ((nOff + kTile) <= total) ? kTile : (total - nOff);
                const uint32_t nPad = ((nCur + 15U) / 16U) * 16U;
                if (ti + 1U >= 2U) {
                    if (nSlot == 0U)
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
                DataCopy((nSlot == 0U) ? xH0 : xH1, xGm[nOff], nPad);
                if (nSlot == 0U)
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (slot == 0U)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (ti >= 2U) {
                if (slot == 0U)
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }

            LocalTensor<half> xH = (slot == 0U) ? xH0 : xH1;
            const uint32_t vecPad = ((pad + 127U) / 128U) * 128U;
            VF_CALL<UnaryOpVF>((__ubuf__ half*)xH.GetPhyAddr(), vecPad, unaryMode);

            if (slot == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(yGm[off], xH, pad);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(yGm[off], xH, pad);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (nTiles >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    __aicore__ inline void RunMoeTopKRouteCommon(GM_ADDR logitsBase, GM_ADDR probsBase, GM_ADDR idsBase,
                                                 GM_ADDR biasBase, uint32_t S, uint32_t E, uint32_t topK,
                                                 uint32_t logitsOff, uint32_t biasOff, uint32_t probsOff,
                                                 uint32_t idsOff) {
        GlobalTensor<half> logitsGm, biasGm, probsGm;
        GlobalTensor<int32_t> idsGm;
        logitsGm.SetGlobalBuffer((__gm__ half*)(logitsBase + logitsOff), S * E);
        biasGm.SetGlobalBuffer((__gm__ half*)(biasBase + biasOff), E);
        probsGm.SetGlobalBuffer((__gm__ half*)(probsBase + probsOff), S * E);
        idsGm.SetGlobalBuffer((__gm__ int32_t*)(idsBase + idsOff), S * topK);

        LocalTensor<half> logitsH = ubPoolA.Get<half>();           // up to 16384 half
        LocalTensor<float> probsF = ubPoolB.Get<float>();          // up to 8192 float
        LocalTensor<half> probsH = ubPoolC.Get<half>();            // up to 16384 half
        LocalTensor<half> biasH = ubSmall.Get<half>()[0];          // 256 half
        LocalTensor<float> biasF = ubSmall.Get<float>()[256];      // 256 float (byte 1024)
        LocalTensor<int32_t> idsUb = ubSmall.Get<int32_t>()[1024]; // 3056 int32 (byte 4096..16319)

        const uint32_t ePad16 = (E + 15U) & ~15U;
        DataCopy(biasH, biasGm[0], ePad16);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(biasF, biasH, RoundMode::CAST_NONE, ePad16);
        PipeBarrier<PIPE_V>();

        const bool vecTopK = (E <= 64U);
        float biasReg[256];
        if (!vecTopK) {
            PipeBarrier<PIPE_ALL>();
            for (uint32_t e = 0; e < E; ++e) {
                biasReg[e] = biasF.GetValue(e);
            }
        }

        uint32_t bRows = 16U;
        if (vecTopK) {
            bRows = (8192U / E) & ~15U;
            if (bRows > 128U)
                bRows = 128U;
            if (bRows < 16U)
                bRows = 16U;
        }
        for (uint32_t s0 = 0; s0 < S; s0 += bRows) {
            const uint32_t bCur = ((s0 + bRows) <= S) ? bRows : (S - s0);
            const uint32_t nElems = bCur * E;
            const uint32_t nPad16 = (nElems + 15U) & ~15U;
            const uint32_t nPad128 = (nElems + 127U) & ~127U;

            DataCopy(logitsH, logitsGm[s0 * E], nPad16);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            VF_CALL<SigmoidFlatVF>((__ubuf__ float*)probsF.GetPhyAddr(), (__ubuf__ half*)probsH.GetPhyAddr(),
                                   (__ubuf__ half*)logitsH.GetPhyAddr(), nPad128);
            if (vecTopK) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                VF_CALL<TopK64RowsVF>((__ubuf__ int32_t*)idsUb.GetPhyAddr(), (__ubuf__ float*)probsF.GetPhyAddr(),
                                      (__ubuf__ float*)biasF.GetPhyAddr(), bCur, E, topK);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(probsGm[s0 * E], probsH, nPad16);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(idsGm[s0 * topK], idsUb, ((bCur * topK) + 7U) & ~7U);
                if (s0 + bRows < S) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(probsGm[s0 * E], probsH, nPad16);
                PipeBarrier<PIPE_ALL>();

                __ubuf__ float* pfPtr = (__ubuf__ float*)probsF.GetPhyAddr();
                __ubuf__ int32_t* idPtr = (__ubuf__ int32_t*)idsUb.GetPhyAddr();
                for (uint32_t r = 0; r < bCur; ++r) {
                    const uint32_t base = r * E;
                    float bestV[16];
                    int32_t bestI[16];
                    for (uint32_t k = 0; k < topK; ++k) {
                        bestV[k] = -1e30f;
                        bestI[k] = 0;
                    }
                    for (uint32_t e = 0; e < E; ++e) {
                        const float sc = pfPtr[base + e] + biasReg[e];
                        if (sc > bestV[topK - 1U]) {
                            uint32_t pos = topK - 1U;
                            while (pos > 0U && sc > bestV[pos - 1U]) {
                                bestV[pos] = bestV[pos - 1U];
                                bestI[pos] = bestI[pos - 1U];
                                --pos;
                            }
                            bestV[pos] = sc;
                            bestI[pos] = static_cast<int32_t>(e);
                        }
                    }
                    for (uint32_t k = 0; k < topK; ++k) {
                        idPtr[r * topK + k] = bestI[k];
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(idsGm[s0 * topK], idsUb, ((bCur * topK) + 7U) & ~7U);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    TPipe pipe;
    TBuf<TPosition::A1> bufL1Main;
    TBuf<TPosition::B1> bufB1;
    TBuf<TPosition::A2> bufA2;
    TBuf<TPosition::B2> bufB2;
    TQue<TPosition::CO1, 2> outQueueCO1;
    TBuf<TPosition::VECCALC> ubPoolA, ubPoolB, ubPoolC, ubSmall;
    GlobalTensor<int32_t> cmdGm;
    GlobalTensor<half> statusGm;
    uint32_t cmdElems;
};

#endif // MNN_CANN_VM_COMMON_H
