#include "cann_vm_common.h"

// OP 3 Fast 100% VLOOPV2_V310 VF: In-place Pure FP16 RoPE across sCur tokens x nHeads (1 VF_CALL per batch, zero tail
// copy!)
__simd_vf__ inline void RoPeHeadsVF(__ubuf__ half* xBuf, __ubuf__ half* cosBase, __ubuf__ half* sinBase, uint32_t sCur,
                                    uint32_t nHeads, uint32_t D, uint32_t ropeDim) {
    const uint32_t halfR = ropeDim >> 1U;
    uint32_t cntR = halfR;
    Reg::MaskReg mR = Reg::UpdateMask<half>(cntR);
    const uint32_t rowStride = nHeads * D;

    Reg::RegTensor<half> cE, cO, sE, sO, xE, xO, a0, a1, b0, b1, yE, yO;
    for (uint32_t t = 0; t < sCur; ++t) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(cE, cosBase + t * ropeDim);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(cO, cosBase + t * ropeDim + halfR);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sE, sinBase + t * ropeDim);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(sO, sinBase + t * ropeDim + halfR);
        __ubuf__ half* rowP = xBuf + t * rowStride;
        for (uint32_t h = 0; h < nHeads; ++h) {
            __ubuf__ half* p = rowP + h * D;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xE, p);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xO, p + halfR);
            Reg::Mul(a0, xE, cE, mR);
            Reg::Mul(a1, xO, sE, mR);
            Reg::Mul(b0, xO, cO, mR);
            Reg::Mul(b1, xE, sO, mR);
            Reg::Sub(yE, a0, a1, mR);
            Reg::Add(yO, b0, b1, mR);
            Reg::StoreAlign(p, yE, mR);
            Reg::StoreAlign(p + halfR, yO, mR);
        }
    }
}

// OP 9e: Chunkwise WY Prefill Prep VF (C=64, D=128): L2-norm Q/K, zero-pad tail, compute FP32 expG/expBG/expTail
__simd_vf__ inline void WyPrepChunkVF(__ubuf__ half* qMat, __ubuf__ half* kMat, __ubuf__ half* vMat,
                                      __ubuf__ float* gCum, __ubuf__ float* betaH, __ubuf__ float* expG,
                                      __ubuf__ float* expBG, __ubuf__ float* expTail, __ubuf__ float* scTmp,
                                      uint32_t cLen, uint32_t useL2, float qScale, float l2Eps) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t cnt1 = 1U;
    Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
    uint32_t cntValid = cLen;
    Reg::MaskReg mValid = Reg::UpdateMask<float>(cntValid);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> f0, f1, t0, t1, sumV, invV, vEps, vOne, vQSc, gV, gLastV, bV, egV, ebgV, etV, zF;
    Reg::RegTensor<half> xh, yh0, yh1, yh, zH;
    Reg::Duplicate(vEps, l2Eps);
    Reg::Duplicate(vOne, 1.0f);
    Reg::Duplicate(vQSc, qScale);
    Reg::Duplicate(zF, 0.0f);
    Reg::Duplicate(zH, static_cast<half>(0.0f));

    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(gV, gCum);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(bV, betaH);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gLastV, gCum + 63U);
    Reg::Exp(egV, gV, allF);
    Reg::Mul(ebgV, egV, bV, allF);
    Reg::Sub(etV, gLastV, gV, allF);
    Reg::Min(etV, etV, zF, allF);
    Reg::Exp(etV, etV, allF);
    Reg::Duplicate(t0, 0.0f);
    Reg::Add(t0, etV, zF, mValid);
    Reg::StoreAlign(expG, egV, allF);
    Reg::StoreAlign(expBG, ebgV, allF);
    Reg::StoreAlign(expTail, t0, allF);

    if (useL2 == 1U) {
        for (uint32_t t = 0; t < cLen; ++t) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qMat + t * 128U);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(t0, f0, f0, allF);
            Reg::Mul(t1, f1, f1, allF);
            Reg::Add(t0, t0, t1, allF);
            Reg::ReduceSum(sumV, t0, allF);
            Reg::Add(sumV, sumV, vEps, m1);
            Reg::Sqrt(sumV, sumV, m1);
            Reg::Div(sumV, vQSc, sumV, m1);
            Reg::StoreAlign(scTmp + t * 8U, sumV, m1);

            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, kMat + t * 128U);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(t0, f0, f0, allF);
            Reg::Mul(t1, f1, f1, allF);
            Reg::Add(t0, t0, t1, allF);
            Reg::ReduceSum(sumV, t0, allF);
            Reg::Add(sumV, sumV, vEps, m1);
            Reg::Sqrt(sumV, sumV, m1);
            Reg::Div(sumV, vOne, sumV, m1);
            Reg::StoreAlign(scTmp + (64U + t) * 8U, sumV, m1);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        for (uint32_t t = 0; t < cLen; ++t) {
            __ubuf__ half* qp = qMat + t * 128U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + t * 8U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qp);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(f0, f0, invV, allF);
            Reg::Mul(f1, f1, invV, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(qp, yh, allH);

            __ubuf__ half* kp = kMat + t * 128U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invV, scTmp + (64U + t) * 8U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, kp);
            Reg::Cast<float, half, toF0>(f0, xh, allH);
            Reg::Cast<float, half, toF1>(f1, xh, allH);
            Reg::Mul(f0, f0, invV, allF);
            Reg::Mul(f1, f1, invV, allF);
            Reg::Cast<half, float, toH0>(yh0, f0, allH);
            Reg::Cast<half, float, toH1>(yh1, f1, allH);
            Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
            Reg::StoreAlign(kp, yh, allH);
        }
    } else if (useL2 == 0U) {
        Reg::RegTensor<half> vQScH;
        Reg::Duplicate(vQScH, static_cast<half>(qScale));
        for (uint32_t t = 0; t < cLen; ++t) {
            __ubuf__ half* qp = qMat + t * 128U;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, qp);
            Reg::Mul(xh, xh, vQScH, allH);
            Reg::StoreAlign(qp, xh, allH);
        }
    }
    for (uint32_t t = cLen; t < 64U; ++t) {
        if (useL2 != 2U) {
            Reg::StoreAlign(qMat + t * 128U, zH, allH);
            Reg::StoreAlign(kMat + t * 128U, zH, allH);
        }
        Reg::StoreAlign(vMat + t * 128U, zH, allH);
    }
}

// OP 9f: Exact FP32 Row-Scale VF (VLOOPV2_V310, zero FP16 exponent flush!)
__simd_vf__ inline void WyScaleRowsVF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ float* scale64) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<half> xh, yh0, yh1, yh;
    Reg::RegTensor<float> f0, f1, sv;
    __ubuf__ half* sp = src;
    __ubuf__ half* dp = dst;
    __ubuf__ float* sc = scale64;
    for (uint32_t r = 0; r < 64U; ++r) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sv, sc);
        sc += 1U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, sp);
        sp += 128U;
        Reg::Cast<float, half, toF0>(f0, xh, allH);
        Reg::Cast<float, half, toF1>(f1, xh, allH);
        Reg::Mul(f0, f0, sv, allF);
        Reg::Mul(f1, f1, sv, allF);
        Reg::Cast<half, float, toH0>(yh0, f0, allH);
        Reg::Cast<half, float, toH1>(yh1, f1, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(dp, yh, allH);
        dp += 128U;
    }
}

// OP 9g: Build causal masked P = tril(P_raw)*Gamma, strictly lower-tri negL = -beta*Gamma*M, and 2-way unrolled T =
// (I+L)^-1!
__simd_vf__ inline void WyBuildTAndPVF(__ubuf__ half* mHalf, __ubuf__ float* negL, __ubuf__ half* pHalf,
                                       __ubuf__ float* tMat, __ubuf__ half* tHalf, __ubuf__ float* gCum,
                                       __ubuf__ float* betaH) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::MaskReg allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t cnt64H = 64U;
    Reg::MaskReg m64H = Reg::UpdateMask<half>(cnt64H);
    static constexpr Reg::CastTrait toF0 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toF1 = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

    Reg::RegTensor<float> gVec, gRow, bRow, zF, vOne, diff, gam, gamLe, gamLt, mLeV, mLtV, eyeV;
    Reg::RegTensor<float> ev, od, tmpF, pF, mF, acc0, acc1, acc2, acc3, tj0, nl0, nl1;
    Reg::RegTensor<half> xh, yh0, yh1, yh;
    Reg::Duplicate(zF, 0.0f);
    Reg::Duplicate(vOne, 1.0f);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(gVec, gCum);

    for (uint32_t i = 0; i < 64U; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(gRow, gCum + i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bRow, betaH + i);
        Reg::Sub(diff, gRow, gVec, allF);
        Reg::Min(diff, diff, zF, allF);
        Reg::Exp(gam, diff, allF);

        uint32_t cntLe = i + 1U;
        Reg::MaskReg mLe = Reg::UpdateMask<float>(cntLe);
        uint32_t cntLt = i;
        Reg::MaskReg mLt = Reg::UpdateMask<float>(cntLt);

        Reg::Duplicate(gamLe, 0.0f);
        Reg::Add(gamLe, gam, zF, mLe);
        Reg::Duplicate(gamLt, 0.0f);
        Reg::Sub(gamLt, zF, gam, mLt);
        Reg::Duplicate(mLeV, 0.0f);
        Reg::Add(mLeV, vOne, zF, mLe);
        Reg::Duplicate(mLtV, 0.0f);
        Reg::Add(mLtV, vOne, zF, mLt);
        Reg::Sub(eyeV, mLeV, mLtV, allF);
        Reg::StoreAlign(tMat + i * 64U, eyeV, allF);

        __ubuf__ half* pp = pHalf + i * 64U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, pp);
        Reg::Cast<float, half, toF0>(ev, xh, allH);
        Reg::Cast<float, half, toF1>(od, xh, allH);
        Reg::Interleave(pF, tmpF, ev, od);
        Reg::Mul(pF, pF, gamLe, allF);
        Reg::DeInterleave(ev, od, pF, zF);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(pp, yh, m64H);

        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(xh, mHalf + i * 64U);
        Reg::Cast<float, half, toF0>(ev, xh, allH);
        Reg::Cast<float, half, toF1>(od, xh, allH);
        Reg::Interleave(mF, tmpF, ev, od);
        Reg::Mul(mF, mF, gamLt, allF);
        Reg::Mul(mF, mF, bRow, allF);
        Reg::StoreAlign(negL + i * 64U, mF, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // 4-row blocked forward substitution: T[i..i+3] = e + sum_{j=0}^{i-1} negL * T[j] + 4x4 in-reg solve + fused FP16
    // store! 4x fewer T[j] UB loads, 4x independent FP32 FMA chains, 4x fewer barriers, eliminates reload pass!
    for (uint32_t i = 0U; i < 64U; i += 4U) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(acc0, tMat + (i + 0U) * 64U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(acc1, tMat + (i + 1U) * 64U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(acc2, tMat + (i + 2U) * 64U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(acc3, tMat + (i + 3U) * 64U);
        __ubuf__ float* tp = tMat;
        __ubuf__ float* lp0 = negL + (i + 0U) * 64U;
        __ubuf__ float* lp1 = negL + (i + 1U) * 64U;
        __ubuf__ float* lp2 = negL + (i + 2U) * 64U;
        __ubuf__ float* lp3 = negL + (i + 3U) * 64U;
        for (uint32_t j = 0; j < i; ++j) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(tj0, tp);
            tp += 64U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp0);
            lp0 += 1U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl1, lp1);
            lp1 += 1U;
            Reg::MulAddDst(acc0, tj0, nl0, allF);
            Reg::MulAddDst(acc1, tj0, nl1, allF);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp2);
            lp2 += 1U;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl1, lp3);
            lp3 += 1U;
            Reg::MulAddDst(acc2, tj0, nl0, allF);
            Reg::MulAddDst(acc3, tj0, nl1, allF);
        }
        // In-register 4x4 strictly lower-triangular resolve (ZERO UB reload!)
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp1);
        Reg::MulAddDst(acc1, acc0, nl0, allF);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp2);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl1, lp2 + 1U);
        Reg::MulAddDst(acc2, acc0, nl0, allF);
        Reg::MulAddDst(acc2, acc1, nl1, allF);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp3);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl1, lp3 + 1U);
        Reg::MulAddDst(acc3, acc0, nl0, allF);
        Reg::MulAddDst(acc3, acc1, nl1, allF);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(nl0, lp3 + 2U);
        Reg::MulAddDst(acc3, acc2, nl0, allF);

        Reg::StoreAlign(tMat + (i + 0U) * 64U, acc0, allF);
        Reg::StoreAlign(tMat + (i + 1U) * 64U, acc1, allF);
        Reg::StoreAlign(tMat + (i + 2U) * 64U, acc2, allF);
        Reg::StoreAlign(tMat + (i + 3U) * 64U, acc3, allF);

        Reg::DeInterleave(ev, od, acc0, zF);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(tHalf + (i + 0U) * 64U, yh, m64H);

        Reg::DeInterleave(ev, od, acc1, zF);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(tHalf + (i + 1U) * 64U, yh, m64H);

        Reg::DeInterleave(ev, od, acc2, zF);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(tHalf + (i + 2U) * 64U, yh, m64H);

        Reg::DeInterleave(ev, od, acc3, zF);
        Reg::Cast<half, float, toH0>(yh0, ev, allH);
        Reg::Cast<half, float, toH1>(yh1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh), reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(yh1), allH);
        Reg::StoreAlign(tHalf + (i + 3U) * 64U, yh, m64H);

        if (i + 4U < 64U) {
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }
}

// OP 9h: Unified FP16 elementwise helper for Chunkwise WY (mode 0: dst-=src, 1: dst+=src, 2: dst+=alpha*src)
__simd_vf__ inline void WyElemVF(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ float* alphaPtr, uint32_t nVec,
                                 uint32_t mode) {
    Reg::MaskReg allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> d, s, vA;
    if (mode == 2U) {
        Reg::RegTensor<float> aF, ev, od;
        Reg::RegTensor<half> ah0, ah1;
        static constexpr Reg::CastTrait toH0 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait toH1 = {Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                RoundMode::CAST_RINT};
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(aF, alphaPtr);
        Reg::DeInterleave(ev, od, aF, aF);
        Reg::Cast<half, float, toH0>(ah0, ev, allH);
        Reg::Cast<half, float, toH1>(ah1, od, allH);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(vA), reinterpret_cast<Reg::RegTensor<uint16_t>&>(ah0),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(ah1), allH);
    }
    __ubuf__ half* dp = dst;
    __ubuf__ half* sp = src;
    for (uint32_t i = 0; i < nVec; ++i) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(d, dp);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(s, sp);
        sp += 128U;
        if (mode == 0U) {
            Reg::Sub(d, d, s, allH);
        } else if (mode == 1U) {
            Reg::Add(d, d, s, allH);
        } else {
            Reg::MulAddDst(d, s, vA, allH);
        }
        Reg::StoreAlign(dp, d, allH);
        dp += 128U;
    }
}

class KernelCannPrefillVm : public KernelCannVmBase {
public:
    __aicore__ inline KernelCannPrefillVm() {}

    __aicore__ inline void Init(GM_ADDR cmd_buf, GM_ADDR status, uint32_t cElems) {
        InitVmBase(cmd_buf, status, cElems);

        lastA1XBase = nullptr;
        lastA1XOff = 0xFFFFFFFFU;
        lastA1M = 0U;
        lastA1K = 0U;
        lastQ8XBase = nullptr;
        lastQ8XOff = 0xFFFFFFFFU;
        lastQ8M = 0U;
        lastQ8K = 0U;
        lastQ8RefScale = 1.0f;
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
        RunRmsNormBatchCommon<true>(in0Base, in1Base, resOutBase, normOutBase, wBase, M, H, in0Off, in1Off, gOff,
                                    resOutOff, normOutOff, eps);
    }

    __aicore__ inline void EmitMatMulSlabOut(LocalTensor<half>& c1, const LocalTensor<half>& wFp16_0,
                                             const LocalTensor<half>& biasTile, const GlobalTensor<half>& yGm,
                                             int32_t bOff, uint32_t flags, uint32_t rowStart, uint32_t mSub,
                                             uint32_t mPad, uint32_t n0, uint32_t nValid, uint32_t N) {
        const uint32_t nTile = 128U;
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        outQueueCO1.EnQue(c1);
        c1 = outQueueCO1.DeQue<half>();
        FixpipeParamsV220 fixP;
        fixP.mSize = static_cast<uint16_t>(mSub);
        fixP.srcStride = static_cast<uint16_t>(mPad);
        fixP.quantPre = QuantMode_t::NoQuant;
        fixP.ndNum = 1;
        if (bOff < 0 && !fuseSwiGLU) {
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
                VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)wFp16_0.GetPhyAddr(), (__ubuf__ half*)biasTile.GetPhyAddr(),
                                           mSub, 0U);
                PipeBarrier<PIPE_V>();
            }
            if (fuseSwiGLU) {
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
                                          uint32_t yOff, int32_t zOff, uint32_t flags = 0U) {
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
        const uint32_t aSubTiles = reuseB1 ? 2U : 4U; // reuseB1: 2x64KB streamA + 256KB b1Cache = 384KB <= 456KB L1!
        const uint32_t aSubShift = reuseB1 ? 1U : 2U;
        const uint32_t aSubMask = aSubTiles - 1U;
        const uint32_t kBurst = 8U; // MUST match CANNConvolution fixed kBurst=8 packing!
        const uint32_t gTiles = (kTiles + kBurst - 1U) / kBurst;
        const uint32_t totalSuper = nTiles * gTiles;
        const uint32_t aChunksPerN = (kTiles + aSubMask) >> aSubShift;
        const uint32_t totalAChunks = reuseB1 ? aChunksPerN : (nTiles * aChunksPerN);
        LocalTensor<half> b1Cache = a1Full[102400]; // 256 KB (131,072 halfs) at [102400..233471] when reuseB1!

        const bool canCacheA1 = (!streamA) && (M <= mChunkMax);
        const bool a1CacheHit =
            canCacheA1 && (xBase == lastA1XBase) && (xOff == lastA1XOff) && (M == lastA1M) && (K == lastA1K);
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

                const bool needUbEpilogue = (bOff >= 0) || ((flags & 1U) != 0U);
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
                    EmitMatMulSlabOut(cRef, wFp16_0, biasTile, yGm, bOff, flags, (sl == 0U) ? m0 : (m0 + 128U),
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

        if (canCacheA1 && !(yBase == xBase && yOff == xOff)) {
            lastA1XBase = xBase;
            lastA1XOff = xOff;
            lastA1M = M;
            lastA1K = K;
        } else {
            lastA1XOff = 0xFFFFFFFFU;
        }
    }

    // OP 12: A-Resident L1-Cached Direct W8A8 MMAD.s8 Prefill (K <= 16384, M <= 256 per L1 pass for K <= 1024 -> 2x
    // less weight DDR!)
    __aicore__ inline void RunW8A8MatMul(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, uint32_t M, uint32_t K,
                                         uint32_t N, uint32_t xOff, uint32_t wOff, uint32_t sOff, int32_t bOff,
                                         uint32_t yOff, uint32_t flags = 0U) {
        lastA1XOff = 0xFFFFFFFFU;
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const uint32_t nTile = 128U;
        const uint32_t kTile = 128U;
        uint32_t maxChunk = 16U;
        if (K <= 1024U) {
            maxChunk = 256U;
        } else if (K <= 2048U) {
            maxChunk = 128U;
        } else if (K <= 4096U) {
            maxChunk = 64U;
        } else if (K <= 8192U) {
            maxChunk = 32U;
        }
        const uint32_t mChunkMax = (M < maxChunk) ? M : maxChunk;
        const uint32_t kTiles = K / kTile;
        const bool quadCap = (mChunkMax > 128U);
        const uint32_t mMaxSlabs = (mChunkMax + 63U) >> 6U;
        const uint32_t mMaxPadPerSlab = (mChunkMax > 64U) ? 64U : (((mChunkMax + 15U) / 16U) * 16U);
        const uint32_t a1NeedBytes = mMaxSlabs * mMaxPadPerSlab * K;
        const bool use128KBurst = (!quadCap) && (a1NeedBytes <= 196608U);
        const uint32_t kBurst = quadCap ? 4U : (use128KBurst ? 8U : 6U);
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t nPadTotal = nTiles * nTile;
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

        LocalTensor<int8_t> a1Full = bufL1Main.Get<int8_t>();
        LocalTensor<int8_t> b1Slot0 = bufL1Main.Get<int8_t>()[use128KBurst ? 196608U : 262144U];
        LocalTensor<int8_t> b1Slot1 = bufL1Main.Get<int8_t>()[(quadCap || use128KBurst) ? 327680U : 360448U];
        LocalTensor<int8_t> b1Ring2 = bufL1Main.Get<int8_t>()[393216U];
        LocalTensor<uint64_t> deqL1_0 = bufL1Main.Get<uint64_t>()[57344];
        LocalTensor<uint64_t> deqL1_1 = bufL1Main.Get<uint64_t>()[57856];

        LocalTensor<half> yUb0 = ubPoolA.Get<half>();             // [0..16383 B]
        LocalTensor<half> yUb1 = ubPoolB.Get<half>();             // [0..16383 B]
        LocalTensor<half> sAllHalf = ubPoolC.Get<half>();         // [0..14335 B]
        LocalTensor<half> bAllHalf = ubPoolC.Get<half>()[7168];   // [14336..28671 B]
        LocalTensor<float> deqUbF32 = ubPoolC.Get<float>()[7168]; // [28672..32767 B]

        // Share [0..8191 B] between Phase-A actScale8 (256x8 float) and Phase-B actRatio16 (256x16 half)!
        LocalTensor<float> actScale8 = ubSmall.Get<float>()[0];      // [0..8191 B]
        LocalTensor<half> actRatio16 = ubSmall.Get<half>()[0];       // [0..8191 B]
        LocalTensor<half> invTmp16 = ubSmall.Get<half>()[4096];      // [8192..8447 B]
        LocalTensor<half> tmpHalfChunk = ubSmall.Get<half>()[4224];  // [8448..9471 B]
        LocalTensor<half> biasHalfChunk = ubSmall.Get<half>()[4736]; // [9472..10495 B]

        const bool canCacheQ8 = (M <= mChunkMax);
        const bool l1CacheHit =
            canCacheQ8 && (xBase == lastQ8XBase) && (xOff == lastQ8XOff) && (M == lastQ8M) && (K == lastQ8K);
        if (!canCacheQ8) {
            lastQ8XOff = 0xFFFFFFFFU;
        }
        float savedRefScale = lastQ8RefScale;

        for (uint32_t m0 = 0; m0 < M; m0 += mChunkMax) {
            const uint32_t mCur = ((m0 + mChunkMax) <= M) ? mChunkMax : (M - m0);
            const bool quadSub = (mCur > 128U);
            const uint32_t nSub = quadSub ? 2U : 1U;
            float refScale = lastQ8RefScale;

            if (!l1CacheHit) {
                refScale = 1e-6f;
                uint32_t rBatch = 16384U / K;
                if (rBatch > 8U)
                    rBatch = 8U;
                if (rBatch == 0U)
                    rBatch = 1U;
                LocalTensor<half> xHalf = ubPoolA.Get<half>();
                LocalTensor<half> qHalf = ubPoolB.Get<half>();
                LocalTensor<int8_t> q8 = ubPoolC.Get<int8_t>();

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
                        const uint32_t slabIdx = r >> 6U;
                        const uint32_t rLocal = r & 63U;
                        const uint32_t remRows = mCur - (slabIdx << 6U);
                        const uint32_t subRows = (remRows >= 64U) ? 64U : remRows;
                        const uint32_t curPad = ((subRows + 15U) / 16U) * 16U;
                        const uint32_t baseOff = slabIdx * (64U * K);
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
                const float invRef = 1.0f / refScale;
                for (uint32_t r = 0; r < mCur; ++r) {
                    const float s = actScale8.GetValue(r * 8U);
                    actRatio16.SetValue(r * 16U, static_cast<half>(s * invRef));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }

            savedRefScale = refScale;
            const uint32_t qSub = (kTiles > 4U) ? 2U : 1U;
            const uint32_t totalQ = nTiles * qSub;
            if (quadSub) {
                const uint32_t initQ = (totalQ < 3U) ? totalQ : 3U;
                for (uint32_t hIdx = 0; hIdx < initQ; ++hIdx) {
                    const uint32_t cNi = (qSub == 2U) ? (hIdx >> 1U) : hIdx;
                    const uint32_t cKi0 = (qSub == 2U) ? ((hIdx & 1U) * 4U) : 0U;
                    const uint32_t cKCnt = ((cKi0 + 4U) <= kTiles) ? 4U : (kTiles - cKi0);
                    LocalTensor<int8_t> dstR = (hIdx == 0U) ? b1Slot0 : ((hIdx == 1U) ? b1Slot1 : b1Ring2);
                    DataCopy(dstR, wGm[(cNi * kTiles + cKi0) * 16384U], cKCnt * 16384U);
                    if (hIdx == 0U)
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    else if (hIdx == 1U)
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    else
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
            } else {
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

                for (uint32_t sp = 0; sp < nSub; ++sp) {
                    const uint32_t spRowOff = sp * 128U;
                    const uint32_t spRows = quadSub ? ((sp == 0U) ? 128U : (mCur - 128U)) : mCur;
                    const bool dualSlab = (spRows > 64U);
                    const uint32_t mSub0 = dualSlab ? 64U : spRows;
                    const uint32_t mPad0 = ((mSub0 + 15U) / 16U) * 16U;
                    const uint32_t mBlocks0 = mPad0 / 16U;
                    const uint32_t mSub1 = dualSlab ? (spRows - 64U) : 0U;
                    const uint32_t mPad1 = dualSlab ? (((mSub1 + 15U) / 16U) * 16U) : 0U;
                    const uint32_t mBlocks1 = mPad1 / 16U;
                    const uint32_t aBase0 = spRowOff * K;
                    const uint32_t aBase1 = (spRowOff + 64U) * K;

                    LocalTensor<int32_t> c1_0 = outQueueCO1.AllocTensor<int32_t>();
                    LocalTensor<int32_t> c1_1;
                    if (dualSlab) {
                        c1_1 = outQueueCO1.AllocTensor<int32_t>();
                    }

                    const uint32_t gStep = quadSub ? 4U : kBurst;
                    const uint32_t gLim = quadSub ? qSub : gTiles;
                    const uint32_t totG = quadSub ? totalQ : totalSuper;
                    for (uint32_t gi = 0; gi < gLim; ++gi) {
                        const uint32_t gIdx = ni * gLim + gi;
                        const uint32_t ki0 = gi * gStep;
                        const uint32_t kCnt = ((ki0 + gStep) <= kTiles) ? gStep : (kTiles - ki0);
                        const uint32_t rSlot = quadSub ? (gIdx % 3U) : (gIdx & 1U);

                        if (!quadSub && (gIdx + 1U < totG)) {
                            const uint32_t nIdx = gIdx + 1U;
                            const uint32_t nSlot = nIdx & 1U;
                            const uint32_t nNi = nIdx / gLim;
                            const uint32_t nKi0 = (nIdx % gLim) * gStep;
                            const uint32_t nKCnt = ((nKi0 + gStep) <= kTiles) ? gStep : (kTiles - nKi0);
                            if (nIdx >= 2U) {
                                if (nSlot == 0U)
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                else
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                            }
                            DataCopy((nSlot == 0U) ? b1Slot0 : b1Slot1, wGm[(nNi * kTiles + nKi0) * 16384U],
                                     nKCnt * 16384U);
                            if (nSlot == 0U)
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        }

                        if (sp == 0U) {
                            if (rSlot == 0U)
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            else if (rSlot == 1U)
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                            else
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        }

                        LocalTensor<int8_t> b1Cur = (rSlot == 0U) ? b1Slot0 : ((rSlot == 1U) ? b1Slot1 : b1Ring2);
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
                            LoadData(a2Cur[0], a1Full[aBase0 + (ki * 4U) * mBlocks0 * 512U], loadA0);
                            if (dualSlab) {
                                LoadData2DParamsV2 loadA1(0, 0, 1, static_cast<uint16_t>(4U * mBlocks1), 1, 1, false,
                                                          0);
                                LoadData(a2Cur[8192], a1Full[aBase1 + (ki * 4U) * mBlocks1 * 512U], loadA1);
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

                        if (quadSub) {
                            if (sp == 1U && (gIdx + 3U < totG)) {
                                const uint32_t nIdx = gIdx + 3U;
                                const uint32_t nNi = (qSub == 2U) ? (nIdx >> 1U) : nIdx;
                                const uint32_t nKi0 = (qSub == 2U) ? ((nIdx & 1U) * 4U) : 0U;
                                const uint32_t nKCnt = ((nKi0 + 4U) <= kTiles) ? 4U : (kTiles - nKi0);
                                if (rSlot == 0U) {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                    DataCopy(b1Slot0, wGm[(nNi * kTiles + nKi0) * 16384U], nKCnt * 16384U);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                                } else if (rSlot == 1U) {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                                    DataCopy(b1Slot1, wGm[(nNi * kTiles + nKi0) * 16384U], nKCnt * 16384U);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                                } else {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                    DataCopy(b1Ring2, wGm[(nNi * kTiles + nKi0) * 16384U], nKCnt * 16384U);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                                }
                            }
                        } else if (gIdx + 2U < totG) {
                            if (rSlot == 0U)
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            else
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        }
                    }

                    outQueueCO1.EnQue(c1_0);
                    if (dualSlab) {
                        outQueueCO1.EnQue(c1_1);
                    }

                    if (sp == 0U && subNi == 0U) {
                        if (ni == 0U && scalesPreloaded) {
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        }
                        LoadVdeqBatchToL1(sAllHalf, tmpHalfChunk, deqUbF32, curDeqL1, sGm, scalesPreloaded, nPadTotal,
                                          n0, refScale, (batchIdx >= 2U), bankId);
                        if (bOff >= 0 && !scalesPreloaded) {
                            const uint32_t nRem = nPadTotal - n0;
                            const uint32_t batchN = (nRem >= 512U) ? 512U : nRem;
                            DataCopy(biasHalfChunk, bGm[n0], batchN);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        }
                    }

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
                    if ((sp + 1U == nSub) && subNi == 3U && (ni + 5U < nTiles)) {
                        if (bankId == 0U)
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        else
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);

                    if (spRows > 1U) {
                        VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                    (__ubuf__ half*)actRatio16[spRowOff * 16U].GetPhyAddr(), mSub0);
                        if (dualSlab) {
                            VF_CALL<ScaleRowsByRatioVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                        (__ubuf__ half*)actRatio16[(spRowOff + 64U) * 16U].GetPhyAddr(),
                                                        mSub1);
                        }
                    }
                    if (bOff >= 0) {
                        PipeBarrier<PIPE_V>();
                        LocalTensor<half> bCur = scalesPreloaded ? bAllHalf[n0] : biasHalfChunk[subNi * nTile];
                        VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb0.GetPhyAddr(), (__ubuf__ half*)bCur.GetPhyAddr(),
                                                   mSub0, 0U);
                        if (dualSlab) {
                            VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                       (__ubuf__ half*)bCur.GetPhyAddr(), mSub1, 0U);
                        }
                        if ((sp + 1U == nSub) && subNi == 3U && (ni + 1U < nTiles) && !scalesPreloaded) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        }
                    }
                    if (fuseSwiGLU) {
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
                    const uint32_t rowBase = m0 + spRowOff;
                    DataCopyParams out0;
                    out0.blockCount = static_cast<uint16_t>(mSub0);
                    out0.blockLen = static_cast<uint16_t>((outValid * sizeof(half)) / 32U);
                    out0.srcStride = static_cast<uint16_t>(((srcTileW - outValid) * sizeof(half)) / 32U);
                    out0.dstStride = static_cast<uint16_t>(((outRowElems - outValid) * sizeof(half)) / 32U);
                    DataCopy(yGm[rowBase * outRowElems + dstCol0], yUb0, out0);
                    if (dualSlab) {
                        DataCopyParams out1 = out0;
                        out1.blockCount = static_cast<uint16_t>(mSub1);
                        DataCopy(yGm[(rowBase + 64U) * outRowElems + dstCol0], yUb1, out1);
                    }
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    pendingMte3 = true;
                }
            }

            if (ping >= 1U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            if (ping >= 2U)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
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

    // OP 13: 6-Slot Ring-Buffered L1-Overlapped (PIPE_V Unpack || PIPE_M MMAD.s8) W4A8 Prefill (128 <= K <= 16384)!
    __aicore__ inline void RunL1CachedW4A8Prefill(GM_ADDR xBase, GM_ADDR yBase, GM_ADDR wBase, GM_ADDR scBase,
                                                  uint32_t M, uint32_t K, uint32_t N, uint32_t xOff, uint32_t wOff,
                                                  uint32_t sOff, int32_t bOff, uint32_t yOff, int32_t zOff,
                                                  uint32_t flags, uint32_t w8MetaOff, uint32_t scOff) {
        lastA1XOff = 0xFFFFFFFFU;
        lastQ8XOff = 0xFFFFFFFFU;

        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        if (M == 0U || K == 0U || K > 16384U || (K & 127U) != 0U || N == 0U || (K > 3072U && fuseSwiGLU)) {
            return;
        }
        const bool hasZero = (zOff >= 0);
        const uint32_t nTile = 128U;
        const uint32_t nTiles = (N + nTile - 1U) / nTile;
        const uint32_t nPadTotal = nTiles * nTile;
        const uint32_t kTiles64 = K >> 6U;
        const uint32_t outRowElems = fuseSwiGLU ? (N >> 1U) : N;
        const uint32_t szStride = hasZero ? 256U : 128U;
        const uint32_t kSlabMax = (K <= 3072U) ? K : 2048U;

        GlobalTensor<half> xGm, sGm, invS64Gm, szGm, bGm, yGm, q8RatioGm;
        GlobalTensor<uint8_t> w4Gm;
        GlobalTensor<int8_t> q8ScratchGm;
        xGm.SetGlobalBuffer((__gm__ half*)(xBase + xOff), M * K);
        w4Gm.SetGlobalBuffer((__gm__ uint8_t*)(wBase + wOff), nTiles * kTiles64 * 4096U);
        szGm.SetGlobalBuffer((__gm__ half*)(wBase + sOff), nTiles * kTiles64 * szStride);
        sGm.SetGlobalBuffer((__gm__ half*)(wBase + w8MetaOff), nPadTotal);
        invS64Gm.SetGlobalBuffer((__gm__ half*)(wBase + w8MetaOff + nPadTotal * 2U), nPadTotal);
        if (bOff >= 0) {
            bGm.SetGlobalBuffer((__gm__ half*)(wBase + static_cast<uint32_t>(bOff)), nPadTotal);
        }
        yGm.SetGlobalBuffer((__gm__ half*)(yBase + yOff), M * outRowElems);
        q8ScratchGm.SetGlobalBuffer((__gm__ int8_t*)(scBase + scOff), 1572864U);
        q8RatioGm.SetGlobalBuffer((__gm__ half*)(scBase + scOff + 1572864U), 65536U);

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

            for (uint32_t k0 = 0; k0 < K; k0 += kSlabMax) {
                const uint32_t kCur = ((k0 + kSlabMax) <= K) ? kSlabMax : (K - k0);
                const uint32_t kCurTiles128 = kCur >> 7U;
                const uint32_t kCurTiles64 = kCur >> 6U;
                const uint32_t kBaseTile64 = k0 >> 6U;
                const bool isFirstK = (k0 == 0U);
                const bool isLastK = (k0 + kCur >= K);

                const uint32_t q8Mode = 2U;
                const bool canHitGmQ8 = (M <= 512U) && (K <= 3072U);
                const bool gmQ8Hit = canHitGmQ8 && (lastGmQ8Mode == q8Mode) && (xBase == lastGmQ8XBase) &&
                                     (xOff == lastGmQ8XOff) && (M == lastGmQ8M) && (K == lastGmQ8K);

                float globalRefScale = gmQ8Hit ? lastGmQ8GlobalScale : 1e-7f;
                if (!gmQ8Hit) {
                    LocalTensor<half> xHalf = ubPoolA.Get<half>();
                    LocalTensor<int8_t> q8Ub = ubPoolC.Get<int8_t>();
                    LocalTensor<float> actScale8 = ubSmall.Get<float>()[0];
                    LocalTensor<half> invTmp16 = ubSmall.Get<half>()[4096];
                    const uint32_t batchR = ((16384U / kCur) < 8U) ? (16384U / kCur) : 8U;
                    globalRefScale = 1e-7f;

                    LocalTensor<float> allScales = ubPoolB.Get<float>()[4096];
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
                            DataCopyParams xSliceP;
                            xSliceP.blockCount = static_cast<uint16_t>(rCur);
                            xSliceP.blockLen = static_cast<uint16_t>((kCur * sizeof(half)) >> 5U);
                            xSliceP.srcStride = static_cast<uint16_t>(((K - kCur) * sizeof(half)) >> 5U);
                            xSliceP.dstStride = 0U;
                            DataCopy(xHalf, xGm[(mPass0 + cRow0 + r0) * K + k0], xSliceP);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            VF_CALL<QuantPermRowsFp16ToS8VF>(
                                (__ubuf__ int8_t*)q8Ub.GetPhyAddr(), (__ubuf__ float*)actScale8[r0 * 8U].GetPhyAddr(),
                                (__ubuf__ half*)invTmp16.GetPhyAddr(), (__ubuf__ half*)xHalf.GetPhyAddr(), rCur, kCur);
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                            DataCopyParams ub2gm;
                            ub2gm.blockCount = static_cast<uint16_t>(kCurTiles128);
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
                                             q8Ub[k * kCur + f * 32U], ub2gm);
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
                    LocalTensor<half> actRatio16 = ubSmall.Get<half>()[2048];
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

                LocalTensor<half> yUb0 = ubPoolA.Get<half>();
                LocalTensor<half> yUb1 = ubPoolA.Get<half>()[8192];
                LocalTensor<uint8_t> wIn4 = ubPoolB.Get<uint8_t>()[0];
                LocalTensor<int8_t> wS8_0 = ubPoolC.Get<int8_t>()[0];
                LocalTensor<int8_t> wS8_1 = ubPoolC.Get<int8_t>()[8192];
                LocalTensor<half> sAllHalf = ubPoolC.Get<half>()[0];
                LocalTensor<float> deqUbF32 = ubPoolC.Get<float>()[7168];
                LocalTensor<half> szB0 = ubSmall.Get<half>()[0];
                LocalTensor<half> actRatio16 = ubSmall.Get<half>()[2048];
                LocalTensor<half> tmpHalfChunk = ubSmall.Get<half>()[4224];
                LocalTensor<half> biasHalfChunk = ubSmall.Get<half>()[4736];
                LocalTensor<half> invS64Slot0 = ubSmall.Get<half>()[5248];
                LocalTensor<half> invS64Slot1 = ubSmall.Get<half>()[5376];

                const uint32_t kBurst4 = 8U;
                const uint32_t gTiles4 = (kCurTiles64 + kBurst4 - 1U) / kBurst4;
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
                        if (isLastK && bOff >= 0) {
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

                        const uint32_t aStep = 2U;
                        const uint32_t aGroups = (kCurTiles128 + aStep - 1U) / aStep;
                        {
                            if (a1Dirty0) {
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                a1Dirty0 = false;
                            }
                            const uint32_t aCnt0 = (kCurTiles128 >= aStep) ? aStep : kCurTiles128;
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
                                const bool unpackCurNi = (!didStepUnpack) && (ni == 0U) && (mIdx == 0U) &&
                                                         (ag < aGroups) && ((ag & 1U) == 0U);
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
                                const uint32_t uKCnt = ((uKi0 + 8U) <= kCurTiles64) ? 8U : (kCurTiles64 - uKi0);
                                const uint32_t uTileBase = uNi * kTiles64 + kBaseTile64 + uKi0;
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
                                        VF_CALL<UnpackW4TileToS8VF<false>>(
                                            (__ubuf__ int8_t*)wS8Cur.GetPhyAddr(),
                                            (__ubuf__ uint8_t*)wIn4[ug * 256U].GetPhyAddr(),
                                            (__ubuf__ half*)szB0[ug * 8U].GetPhyAddr(), nullptr,
                                            (__ubuf__ half*)uInv.GetPhyAddr(), uKCnt);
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
                            const uint32_t aCnt = ((ki0 + aStep) <= kCurTiles128) ? aStep : (kCurTiles128 - ki0);
                            const uint32_t curASlot = ag & 1U;
                            const uint32_t nextASlot = (ag + 1U) & 1U;

                            if (ag + 1U < aGroups) {
                                const uint32_t nKi0 = (ag + 1U) * aStep;
                                const uint32_t nACnt = ((nKi0 + aStep) <= kCurTiles128) ? aStep : (kCurTiles128 - nKi0);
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
                                LoadData2DParamsV2 loadA0(0, 0, 1, static_cast<uint16_t>(4U * mBlocks0), 1, 1, false,
                                                          0);
                                LoadData(a2Cur[0], a1Cur[g * chunkK128Bytes], loadA0);
                                if (dualS) {
                                    LoadData2DParamsV2 loadA1(0, 0, 1, static_cast<uint16_t>(4U * mBlocks1), 1, 1,
                                                              false, 0);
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

                        const uint32_t outValid = fuseSwiGLU ? (nValid >> 1U) : nValid;
                        const uint32_t srcTileW = fuseSwiGLU ? 64U : nTile;
                        const uint32_t dstCol0 = fuseSwiGLU ? (n0 >> 1U) : n0;
                        const uint32_t rowBase = mPass0 + cRow0;
                        DataCopyParams out0;
                        out0.blockCount = static_cast<uint16_t>(mSub0);
                        out0.blockLen = static_cast<uint16_t>((outValid * sizeof(half)) / 32U);
                        out0.srcStride = static_cast<uint16_t>(((srcTileW - outValid) * sizeof(half)) / 32U);
                        out0.dstStride = static_cast<uint16_t>(((outRowElems - outValid) * sizeof(half)) / 32U);

                        if (!isFirstK) {
                            LocalTensor<half> prevY0 = ubPoolB.Get<half>()[0];
                            LocalTensor<half> prevY1 = ubPoolB.Get<half>()[8192];
                            DataCopyParams inY0;
                            inY0.blockCount = out0.blockCount;
                            inY0.blockLen = out0.blockLen;
                            inY0.srcStride = out0.dstStride;
                            inY0.dstStride = out0.srcStride;
                            DataCopy(prevY0, yGm[rowBase * outRowElems + dstCol0], inY0);
                            if (dualS) {
                                DataCopyParams inY1 = inY0;
                                inY1.blockCount = static_cast<uint16_t>(mSub1);
                                DataCopy(prevY1, yGm[(rowBase + 64U) * outRowElems + dstCol0], inY1);
                            }
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                            PipeBarrier<PIPE_V>();
                            VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                       (__ubuf__ half*)prevY0.GetPhyAddr(), mSub0, 128U);
                            if (dualS) {
                                VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                           (__ubuf__ half*)prevY1.GetPhyAddr(), mSub1, 128U);
                            }
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                        }

                        if (isLastK && bOff >= 0) {
                            PipeBarrier<PIPE_V>();
                            LocalTensor<half> bCur = biasHalfChunk[subNi * nTile];
                            VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb0.GetPhyAddr(),
                                                       (__ubuf__ half*)bCur.GetPhyAddr(), mSub0, 0U);
                            if (dualS) {
                                VF_CALL<AddBiasRowsStepVF>((__ubuf__ half*)yUb1.GetPhyAddr(),
                                                           (__ubuf__ half*)bCur.GetPhyAddr(), mSub1, 0U);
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
                if (!isLastK || (mPass0 + 512U < M)) {
                    PipeBarrier<PIPE_ALL>();
                }
                if (canHitGmQ8) {
                    const uint32_t outBytes = M * outRowElems * 2U;
                    const bool clobbersX =
                        (yBase == xBase) && (yOff < (xOff + M * K * 2U)) && ((yOff + outBytes) > xOff);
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
        const bool fuseQkNorm = (qgOffPlus1 > 0U) && (D >= 64U) && (D <= 256U) && ((D & 63U) == 0U);
        const float invD = 1.0f / static_cast<float>(static_cast<int32_t>(D));
        const uint32_t ropeDim = (ropeDimArg > 0U && ropeDimArg <= D) ? ropeDimArg : D;
        const uint32_t halfR = ropeDim / 2U;
        const uint32_t qDim = nQ * D;
        const uint32_t kDim = nKV * D;
        GlobalTensor<half> qGm, kGm, cosGm, sinGm, qoGm, koGm, qgGm, kgGm;
        qGm.SetGlobalBuffer((__gm__ half*)(qBase + qOff), S * qDim);
        kGm.SetGlobalBuffer((__gm__ half*)(kBase + kOff), S * kDim);
        cosGm.SetGlobalBuffer((__gm__ half*)(cosBase + cosOff), S * ropeDim);
        sinGm.SetGlobalBuffer((__gm__ half*)(sinBase + sinOff), S * ropeDim);
        qoGm.SetGlobalBuffer((__gm__ half*)(qoBase + qoOff), S * qDim);
        koGm.SetGlobalBuffer((__gm__ half*)(koBase + koOff), S * kDim);

        const uint32_t tokBatch = (qDim <= 2048U && kDim <= 1024U && ropeDim <= 128U)
                                      ? 8U
                                      : ((qDim <= 4096U && kDim <= 2048U && ropeDim <= 128U) ? 4U : 1U);
        LocalTensor<half> qIn0 = ubPoolB.Get<half>();
        LocalTensor<half> qIn1 = ubPoolC.Get<half>();
        LocalTensor<half> kIn0 = ubPoolA.Get<half>()[0];
        LocalTensor<half> kIn1 = ubPoolA.Get<half>()[8192];
        LocalTensor<half> cos0 = ubSmall.Get<half>()[0];
        LocalTensor<half> sin0 = ubSmall.Get<half>()[1024];
        LocalTensor<half> cos1 = ubSmall.Get<half>()[2048];
        LocalTensor<half> sin1 = ubSmall.Get<half>()[3072];
        LocalTensor<half> qGH = ubSmall.Get<half>()[4096];
        LocalTensor<half> kGH = ubSmall.Get<half>()[4352];
        LocalTensor<float> scTmp = ubSmall.Get<float>()[2304];

        if (fuseQkNorm) {
            qgGm.SetGlobalBuffer((__gm__ half*)(wBase + (qgOffPlus1 - 1U)), D);
            kgGm.SetGlobalBuffer((__gm__ half*)(wBase + kgOff), D);
            DataCopy(qGH, qgGm, D);
            DataCopy(kGH, kgGm, D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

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
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    else
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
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

            LocalTensor<half> cB = (slot == 0U) ? cos0 : cos1;
            LocalTensor<half> sB = (slot == 0U) ? sin0 : sin1;
            LocalTensor<half> qI = (slot == 0U) ? qIn0 : qIn1;
            LocalTensor<half> kI = (slot == 0U) ? kIn0 : kIn1;

            if (fuseQkNorm) {
                VF_CALL<RoPeQkNormInPlaceVF>((__ubuf__ half*)qI.GetPhyAddr(), (__ubuf__ half*)qGH.GetPhyAddr(),
                                             (__ubuf__ float*)scTmp.GetPhyAddr(), sCur * nQ, D, invD, qkEps);
                VF_CALL<RoPeQkNormInPlaceVF>((__ubuf__ half*)kI.GetPhyAddr(), (__ubuf__ half*)kGH.GetPhyAddr(),
                                             (__ubuf__ float*)scTmp.GetPhyAddr(), sCur * nKV, D, invD, qkEps);
                PipeBarrier<PIPE_V>();
            }
            VF_CALL<RoPeHeadsVF>((__ubuf__ half*)qI.GetPhyAddr(), (__ubuf__ half*)cB.GetPhyAddr(),
                                 (__ubuf__ half*)sB.GetPhyAddr(), sCur, nQ, D, ropeDim);
            VF_CALL<RoPeHeadsVF>((__ubuf__ half*)kI.GetPhyAddr(), (__ubuf__ half*)cB.GetPhyAddr(),
                                 (__ubuf__ half*)sB.GetPhyAddr(), sCur, nKV, D, ropeDim);

            if (slot == 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(qoGm[s0 * qDim], qI, sCur * qDim);
                DataCopy(koGm[s0 * kDim], kI, sCur * kDim);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(qoGm[s0 * qDim], qI, sCur * qDim);
                DataCopy(koGm[s0 * kDim], kI, sCur * kDim);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (nBatches >= 2U) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    // OP 4: Ultra-Fast 128x128 Pure-FP16 Softmax + FP32 Accum GQA Causal FlashAttention!
    __aicore__ inline void RunFlashGroup(const LocalTensor<half>& a1Buf, const LocalTensor<half>& pBuf,
                                         const LocalTensor<half>& b1Buf, const LocalTensor<half>& kL1Base,
                                         const LocalTensor<half>& vL1Base, bool kvCachedInL1, uint32_t kvTile,
                                         const GlobalTensor<half>& kCacheGm, const GlobalTensor<half>& vCacheGm,
                                         const GlobalTensor<half>& outGm, uint32_t kh, uint32_t mRows, uint32_t mPad,
                                         uint32_t D, uint32_t qDim, uint32_t maxSeq, uint32_t pastLen, uint32_t validS,
                                         uint32_t outBaseQh) {
        RunFlashGroupCommon<true>(a1Buf, pBuf, b1Buf, kL1Base, vL1Base, kvCachedInL1, kvTile, kCacheGm, vCacheGm, outGm,
                                  kh, mRows, mPad, D, qDim, maxSeq, pastLen, validS, true, outBaseQh, false);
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

        // Chunked K/V cache write (skipped here when directKvToL1 writes BOTH kvCache AND L1 in one pass,
        // or when readOnlyKv is set for kv_shared_layer_index consumer layers!)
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

            for (uint32_t g = 0; g < gqaGroup; ++g) {
                const uint32_t qh = kh * gqaGroup + g;
                for (uint32_t q0 = 0; q0 < S; q0 += qChunk) {
                    const uint32_t curS = ((q0 + qChunk) <= S) ? qChunk : (S - q0);
                    const uint32_t mRows = curS;
                    const uint32_t mPad = ((curS + 15U) / 16U) * 16U;
                    const uint32_t curPast = pastLen + q0;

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

                    RunFlashGroup(a1Buf, pBuf, b1Buf, kL1, vL1, canCacheKvL1, kvTile, kCacheGm, vCacheGm,
                                  outGm[q0 * qDim], kh, mRows, mPad, D, qDim, maxSeq, curPast, curS, qh);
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

    // OP 8: Double-buffered Zero-Stall Pure-FP16 VLOOPV2_V310 Unary SiLU (mode=0) or Sigmoid (mode=1)
    __aicore__ inline void RunUnarySilu(GM_ADDR inBase, GM_ADDR outBase, uint32_t total, uint32_t xOff, uint32_t yOff,
                                        uint32_t unaryMode) {
        if (outBase == lastA1XBase && yOff == lastA1XOff) {
            lastA1XOff = 0xFFFFFFFFU;
        }
        RunUnarySiluCommon(inBase, outBase, total, xOff, yOff, unaryMode);
    }

    __aicore__ inline void WyUbToL1NzKick(const LocalTensor<half>& dstL1, const LocalTensor<half>& srcUb,
                                          uint16_t mRows, uint16_t kCols) {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = mRows;
        p.dValue = kCols;
        p.srcNdMatrixStride = 0;
        p.srcDValue = kCols;
        p.dstNzC0Stride = mRows;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        DataCopy(dstL1, srcUb, p);
    }

    __aicore__ inline void WyCubeLaunchAndKickFix(const LocalTensor<half>& dstUb, const LocalTensor<half>& aL1,
                                                  const LocalTensor<half>& bL1, uint32_t mBlk, uint32_t kBlk,
                                                  uint32_t nBlk, bool bIsNK, bool skipA, bool skipB) {
        LocalTensor<half> a2 = bufA2.Get<half>();
        LocalTensor<half> b2 = bufB2.Get<half>();
        if (!skipA) {
            LoadData2DParamsV2 loadA(0, 0, 1, static_cast<uint16_t>(kBlk * mBlk), 1, 1, false, 0);
            LoadData(a2, aL1, loadA);
        }
        if (!skipB) {
            if (bIsNK) {
                LoadData2DParamsV2 loadB(0, 0, 1, static_cast<uint16_t>(kBlk * nBlk), 1, 1, false, 0);
                LoadData(b2, bL1, loadB);
            } else {
                LoadData2DParamsV2 loadBT(0, 0, 1, static_cast<uint16_t>(nBlk), static_cast<uint16_t>(kBlk), 1U, true,
                                          0);
                for (uint32_t k16 = 0; k16 < kBlk; ++k16) {
                    LoadData(b2[(k16 * nBlk) * 256U], bL1[k16 * 256U], loadBT);
                }
            }
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);
        LocalTensor<half> c1 = outQueueCO1.AllocTensor<half>();
        MmadParams mm;
        mm.m = static_cast<uint16_t>(mBlk * 16U);
        mm.n = static_cast<uint16_t>(nBlk * 16U);
        mm.k = static_cast<uint16_t>(kBlk * 16U);
        mm.cmatrixInitVal = true;
        mm.cmatrixSource = false;
        Mmad(c1, a2, b2, mm);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        outQueueCO1.EnQue(c1);
        c1 = outQueueCO1.DeQue<half>();
        FixpipeParamsV220 fixP;
        fixP.nSize = static_cast<uint16_t>(nBlk * 16U);
        fixP.mSize = static_cast<uint16_t>(mBlk * 16U);
        fixP.srcStride = static_cast<uint16_t>(mBlk * 16U);
        fixP.dstStride = static_cast<uint16_t>(nBlk * 16U);
        fixP.quantPre = QuantMode_t::NoQuant;
        fixP.ndNum = 1;
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        Fixpipe<half, half, CFG_ROW_MAJOR>(dstUb, c1, fixP);
        outQueueCO1.FreeTensor(c1);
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
        if (S > 1U || (outBase == lastA1XBase && outOff == lastA1XOff)) {
            lastA1XOff = 0xFFFFFFFFU;
        }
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

        constexpr bool fastDec = false;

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

        // ---- Stage 3B: Compact L1-Resident Cube MMAD.f16 Chunkwise WY Representation (C = 64)! ----
        {
            LocalTensor<half> l1Base = bufL1Main.Get<half>();
            // Offsets (in halfs) inside bufL1Main:
            //   0:S0(16K), 16K:Q(8K), 24K:K(8K), 32K:Kbg(8K), 40K:Vb(8K),
            //   48K:Qg(8K), 56K:Ktail(8K), 64K:T(4K), 68K:W(8K), 76K:Delta(8K), 84K:P(4K), 88K:S0Raw(16K)
            //   oS0Raw keeps S_0 resident in L1 across chunks (eliminates 87.5% of rnnStateGm DDR traffic!)
            constexpr uint32_t oS0 = 0U, oQ = 16384U, oK = 24576U, oKbg = 32768U, oVb = 40960U;
            constexpr uint32_t oQg = 49152U, oKt = 57344U, oT = 65536U, oW = 69632U, oDel = 77824U, oP = 86016U;
            constexpr uint32_t oS0Raw = 90112U;

            LocalTensor<half> ubA = ubPoolA.Get<half>();
            LocalTensor<half> ubB = ubPoolB.Get<half>();
            LocalTensor<half> ubC = ubPoolC.Get<half>();
            LocalTensor<float> ubAF = ubPoolA.Get<float>();
            LocalTensor<float> ubCF = ubPoolC.Get<float>();
            LocalTensor<float> scPrep = ubPoolC.Get<float>()[4096];

            LocalTensor<float> gCumAll = ubSmall.Get<float>()[0];    // 512 FP32 (8 chunks x 64)
            LocalTensor<float> betaAll = ubSmall.Get<float>()[512];  // 512 FP32 (8 chunks x 64)
            LocalTensor<float> expG = ubSmall.Get<float>()[1024];    // 64 FP32
            LocalTensor<float> expBG = ubSmall.Get<float>()[1088];   // 64 FP32
            LocalTensor<float> expTail = ubSmall.Get<float>()[1152]; // 64 FP32

            const uint32_t cSize = 64U;
            const uint32_t nChunks = (S + cSize - 1U) / cSize;
            DataCopyParams l1ToUb16K;
            l1ToUb16K.blockCount = 1;
            l1ToUb16K.blockLen = 1024U;
            l1ToUb16K.srcStride = 0;
            l1ToUb16K.dstStride = 0;

            for (uint32_t h = 0; h < Hv; ++h) {
                const uint32_t kh = h / gqaGrp;
                const uint32_t qCol = kh * 128U;
                const uint32_t kCol = keyDim + kh * 128U;
                const uint32_t vCol = (2U * keyDim) + h * 128U;
                const uint32_t oCol = h * 128U;

                const uint32_t gStep = (Hv <= 16U) ? 512U : 256U;
                for (uint32_t b0 = 0; b0 < S; b0 += gStep) {
                    const uint32_t sCur = ((b0 + gStep) <= S) ? gStep : (S - b0);
                    DataCopy(ubAF, gLogGm[b0 * Hv], sCur * Hv);
                    DataCopy(ubB, betaGm[b0 * Hv], sCur * Hv);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    const uint32_t cStart = b0 >> 6U;
                    const uint32_t cCnt = (sCur + 63U) >> 6U;
                    for (uint32_t cc = 0; cc < cCnt; ++cc) {
                        const uint32_t ci = cStart + cc;
                        const uint32_t locBase = cc * 64U;
                        const uint32_t cLen = ((locBase + 64U) <= sCur) ? 64U : (sCur - locBase);
                        float gAcc = 0.0f;
                        for (uint32_t r = 0; r < 64U; ++r) {
                            if (r < cLen) {
                                gAcc += ubAF.GetValue((locBase + r) * Hv + h);
                                betaAll.SetValue(ci * 64U + r,
                                                 static_cast<float>(ubB.GetValue((locBase + r) * Hv + h)));
                            } else {
                                betaAll.SetValue(ci * 64U + r, 0.0f);
                            }
                            gCumAll.SetValue(ci * 64U + r, gAcc);
                        }
                    }
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                }
                if (!resetState) {
                    DataCopy(ubA, rnnStateGm[h * 16384U], 16384U);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopy(l1Base[oS0Raw], ubA, 16384U);
                    WyUbToL1NzKick(l1Base[oS0], ubA, 128U, 128U);
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }

                for (uint32_t ci = 0; ci < nChunks; ++ci) {
                    const uint32_t t0 = ci * cSize;
                    const uint32_t cLen = ((t0 + cSize) <= S) ? cSize : (S - t0);
                    const bool hasS0 = !(resetState && ci == 0U);
                    LocalTensor<float> gCum = gCumAll[ci * 64U];
                    LocalTensor<float> betaH = betaAll[ci * 64U];

                    DataCopyParams qkvP;
                    qkvP.blockCount = static_cast<uint16_t>(cLen);
                    qkvP.blockLen = 8U;
                    qkvP.srcStride = qkvSrcStride;
                    qkvP.dstStride = 0;
                    DataCopy(ubA[0], convOutGm[t0 * Dconv + qCol], qkvP);
                    DataCopy(ubB[0], convOutGm[t0 * Dconv + kCol], qkvP);
                    DataCopy(ubC[0], convOutGm[t0 * Dconv + vCol], qkvP);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    VF_CALL<WyPrepChunkVF>((__ubuf__ half*)ubA[0].GetPhyAddr(), (__ubuf__ half*)ubB[0].GetPhyAddr(),
                                           (__ubuf__ half*)ubC[0].GetPhyAddr(), (__ubuf__ float*)gCum.GetPhyAddr(),
                                           (__ubuf__ float*)betaH.GetPhyAddr(), (__ubuf__ float*)expG.GetPhyAddr(),
                                           (__ubuf__ float*)expBG.GetPhyAddr(), (__ubuf__ float*)expTail.GetPhyAddr(),
                                           (__ubuf__ float*)scPrep.GetPhyAddr(), cLen, useL2, qScale, l2Eps);

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WyUbToL1NzKick(l1Base[oQ], ubA[0], 64U, 128U);
                    WyUbToL1NzKick(l1Base[oK], ubB[0], 64U, 128U);

                    if (hasS0) {
                        VF_CALL<WyScaleRowsVF>((__ubuf__ half*)ubA[8192].GetPhyAddr(),
                                               (__ubuf__ half*)ubA[0].GetPhyAddr(), (__ubuf__ float*)expG.GetPhyAddr());
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WyUbToL1NzKick(l1Base[oQg], ubA[8192], 64U, 128U);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

                        VF_CALL<WyScaleRowsVF>((__ubuf__ half*)ubC[8192].GetPhyAddr(),
                                               (__ubuf__ half*)ubB[0].GetPhyAddr(),
                                               (__ubuf__ float*)expBG.GetPhyAddr());
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                        WyUbToL1NzKick(l1Base[oKbg], ubC[8192], 64U, 128U);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    VF_CALL<WyScaleRowsVF>((__ubuf__ half*)ubA[8192].GetPhyAddr(), (__ubuf__ half*)ubB[0].GetPhyAddr(),
                                           (__ubuf__ float*)expTail.GetPhyAddr());
                    PipeBarrier<PIPE_V>();
                    {
                        TransDataTo5HDParams tp;
                        tp.dstHighHalf = false;
                        tp.srcHighHalf = false;
                        tp.repeatTimes = 8U;
                        tp.dstRepStride = 64U;
                        tp.srcRepStride = 1U;
                        uint64_t srcL[16], dstL[16];
                        const uint64_t sBase = reinterpret_cast<uint64_t>(ubA[8192].GetPhyAddr());
                        const uint64_t dBase = reinterpret_cast<uint64_t>(ubB[8192].GetPhyAddr());
                        for (uint32_t r16 = 0; r16 < 4U; ++r16) {
                            for (uint32_t j = 0; j < 16U; ++j) {
                                srcL[j] = sBase + ((r16 * 16U + j) * 128U) * 2U;
                                dstL[j] = dBase + (j * 64U + r16 * 16U) * 2U;
                            }
                            TransDataTo5HD<half>(dstL, srcL, tp);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WyUbToL1NzKick(l1Base[oKt], ubB[8192], 128U, 64U);

                    if (hasS0)
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    VF_CALL<WyScaleRowsVF>((__ubuf__ half*)ubC[8192].GetPhyAddr(), (__ubuf__ half*)ubC[0].GetPhyAddr(),
                                           (__ubuf__ float*)betaH.GetPhyAddr());
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WyUbToL1NzKick(l1Base[oVb], ubC[8192], 64U, 128U);
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

                    // Unified 8-Step Single-Slot CO1 Cube Driver (EXACTLY 1 WyCubeLaunchAndKickFix call site; zero 64KB
                    // L0C aliasing!)
                    for (uint32_t st = 0; st < 8U; ++st) {
                        if (!hasS0 && (st == 2U || st == 4U || st == 5U))
                            continue;
                        uint32_t aOffL1 = oK, bOffL1 = oK, mB = 4U, kB = 8U, nB = 8U;
                        bool bNK = false, skA = false, skB = false;
                        LocalTensor<half> dstU = ubA[0];
                        if (st == 0U) {
                            aOffL1 = oK;
                            bOffL1 = oK;
                            mB = 4U;
                            kB = 8U;
                            nB = 4U;
                            bNK = true;
                            dstU = ubA[0];
                        } else if (st == 1U) {
                            aOffL1 = oQ;
                            bOffL1 = oK;
                            mB = 4U;
                            kB = 8U;
                            nB = 4U;
                            bNK = true;
                            dstU = ubB[0];
                            skB = true;
                        } else if (st == 2U) {
                            aOffL1 = oT;
                            bOffL1 = oKbg;
                            mB = 4U;
                            kB = 4U;
                            nB = 8U;
                            dstU = ubA[0];
                        } else if (st == 3U) {
                            aOffL1 = oT;
                            bOffL1 = oVb;
                            mB = 4U;
                            kB = 4U;
                            nB = 8U;
                            dstU = ubB[0];
                            skA = hasS0;
                        } else if (st == 4U) {
                            aOffL1 = oW;
                            bOffL1 = oS0;
                            mB = 4U;
                            kB = 8U;
                            nB = 8U;
                            dstU = ubA[0];
                        } else if (st == 5U) {
                            aOffL1 = oQg;
                            bOffL1 = oS0;
                            mB = 4U;
                            kB = 8U;
                            nB = 8U;
                            dstU = ubC[0];
                            skB = true;
                        } else if (st == 6U) {
                            aOffL1 = oP;
                            bOffL1 = oDel;
                            mB = 4U;
                            kB = 4U;
                            nB = 8U;
                            dstU = hasS0 ? ubC[8192] : ubC[0];
                        } else {
                            aOffL1 = oKt;
                            bOffL1 = oDel;
                            mB = 8U;
                            kB = 4U;
                            nB = 8U;
                            dstU = ubA[0];
                            skB = true;
                        }

                        WyCubeLaunchAndKickFix(dstU, l1Base[aOffL1], l1Base[bOffL1], mB, kB, nB, bNK, skA, skB);

                        if (st == 1U) {
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            VF_CALL<WyBuildTAndPVF>(
                                (__ubuf__ half*)ubA[0].GetPhyAddr(), (__ubuf__ float*)ubAF[4096].GetPhyAddr(),
                                (__ubuf__ half*)ubB[0].GetPhyAddr(), (__ubuf__ float*)ubCF[0].GetPhyAddr(),
                                (__ubuf__ half*)ubC[8192].GetPhyAddr(), (__ubuf__ float*)gCum.GetPhyAddr(),
                                (__ubuf__ float*)betaH.GetPhyAddr());
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WyUbToL1NzKick(l1Base[oP], ubB[0], 64U, 64U);
                            WyUbToL1NzKick(l1Base[oT], ubC[8192], 64U, 64U);
                            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        } else if (st == 3U) {
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            if (hasS0) {
                                WyUbToL1NzKick(l1Base[oW], ubA[0], 64U, 128U);
                            } else {
                                WyUbToL1NzKick(l1Base[oDel], ubB[0], 64U, 128U);
                            }
                            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        } else if (st == 5U) {
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            VF_CALL<WyElemVF>((__ubuf__ half*)ubB[0].GetPhyAddr(), (__ubuf__ half*)ubA[0].GetPhyAddr(),
                                              nullptr, 64U, 0U);
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                            WyUbToL1NzKick(l1Base[oDel], ubB[0], 64U, 128U);
                            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                            DataCopy(ubB, l1Base[oS0Raw], l1ToUb16K);
                            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
                        } else if (st == 7U) {
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            if (hasS0) {
                                VF_CALL<WyElemVF>((__ubuf__ half*)ubC[0].GetPhyAddr(),
                                                  (__ubuf__ half*)ubC[8192].GetPhyAddr(), nullptr, 64U, 1U);
                            }
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            DataCopyParams outP;
                            outP.blockCount = static_cast<uint16_t>(cLen);
                            outP.blockLen = 8U;
                            outP.srcStride = 0;
                            outP.dstStride = outDstStride;
                            DataCopy(outGm[t0 * outDim + oCol], ubC[0], outP);
                        }
                    }

                    if (hasS0) {
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
                        VF_CALL<WyElemVF>((__ubuf__ half*)ubA.GetPhyAddr(), (__ubuf__ half*)ubB.GetPhyAddr(),
                                          (__ubuf__ float*)expG[63].GetPhyAddr(), 128U, 2U);
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    if (ci + 1U < nChunks) {
                        DataCopy(l1Base[oS0Raw], ubA, 16384U);
                        WyUbToL1NzKick(l1Base[oS0], ubA, 128U, 128U);
                        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    } else {
                        DataCopy(rnnStateGm[h * 16384U], ubA, 16384U);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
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
            const bool hasNext = (ci + 1U < nExec);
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

            if (op != 12U) {
                lastQ8XOff = 0xFFFFFFFFU;
            }
            if (op != 13U) {
                lastGmQ8Mode = 0U;
            }

            if (op == 1U) {
                RunRmsNorm(s0, s1, s2, s3, s4, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                           static_cast<uint32_t>(p3), p4, static_cast<uint32_t>(p5), p6, static_cast<uint32_t>(p7),
                           BitsToFloat(p8));
            } else if (op == 2U) {
                RunW4A16MatMul(s0, s1, s2, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                               static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                               static_cast<uint32_t>(p6), p7, static_cast<uint32_t>(p8), p9,
                               static_cast<uint32_t>(p10));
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
            } else if (op == 8U) {
                RunUnarySilu(s0, s1, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2), static_cast<uint32_t>(p3),
                             static_cast<uint32_t>(p4));
            } else if (op == 9U) {
                RunLinearAttn(s0, s1, s2, s3, s4, s5, s6, s7, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                              static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                              static_cast<uint32_t>(p6), static_cast<uint32_t>(p7), static_cast<uint32_t>(p8),
                              static_cast<uint32_t>(p9), static_cast<uint32_t>(p10), static_cast<uint32_t>(p11),
                              static_cast<uint32_t>(p12), BitsToFloat(p13), BitsToFloat(p14));
            } else if (op == 12U) {
                RunW8A8MatMul(s0, s1, s2, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
                              static_cast<uint32_t>(p3), static_cast<uint32_t>(p4), static_cast<uint32_t>(p5),
                              static_cast<uint32_t>(p6), p7, static_cast<uint32_t>(p8), static_cast<uint32_t>(p10));
            } else if (op == 13U) {
                RunL1CachedW4A8Prefill(s0, s1, s2, s3, static_cast<uint32_t>(p1), static_cast<uint32_t>(p2),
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
    GM_ADDR lastQ8XBase;
    uint32_t lastQ8XOff;
    uint32_t lastQ8M;
    uint32_t lastQ8K;
    float lastQ8RefScale;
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
    KernelCannPrefillVm op;
    op.Init(cmd_buf, status, tiling_data.cmdElems);
    op.Process(act_arena, kv_arena, w_bank0, w_bank1, w_bank2, w_bank3, w_bank4, w_bank5, w_bank6, w_bank7);
}
