#include <stdbool.h>
#include <stdint.h>

#include "dsp/hvx_utils.h"
#include "dsp/ops.h"

// One output row oy of channel block (b, cb). Rows are independent, so the flat (b, cb, oy)
// unit space spreads cleanly across worker pool jobs.
void hvx_conv_depthwise2d_fp16_unit_range(__fp16* restrict dst, const __fp16* restrict src,
                                          const __fp16* restrict weight, const __fp16* restrict bias,
                                          int batch, int ih, int iw, int oh, int ow, int c4,
                                          int kernelY, int kernelX, int strideY, int strideX, int padY, int padX,
                                          int dilateY, int dilateX, int relu, int relu6,
                                          int unit_start, int unit_end) {
    const int pack = __HVX_LENGTH__ / (int)sizeof(__fp16);
    const HVX_Vector vZero = Q6_V_vzero();
    __fp16 relu6_val = (__fp16)6.0f;
    const HVX_Vector vRelu6 = Q6_Vh_vsplat_R(fp16_to_bits(&relu6_val));

    for (int u = unit_start; u < unit_end; ++u) {
        const int oy = u % oh;
        const int t = u / oh;
        const int cb = t % c4;
        const int b = t / c4;
        const __fp16* srcBase = src + ((size_t)(cb * batch + b) * ih * iw * pack);
        __fp16* dstBase = dst + ((size_t)(cb * batch + b) * oh * ow * pack);
        const __fp16* wBase = weight + ((size_t)cb * kernelY * kernelX * pack);
        const HVX_Vector vBias = vmemu((const HVX_Vector*)(bias + (size_t)cb * pack));
        const int inYOrigin = oy * strideY - padY;

        for (int ox = 0; ox < ow; ++ox) {
            const int inXOrigin = ox * strideX - padX;
            HVX_Vector acc = vBias;
            for (int ky = 0; ky < kernelY; ++ky) {
                const int inY = inYOrigin + ky * dilateY;
                if (inY < 0 || inY >= ih) {
                    continue;
                }
                for (int kx = 0; kx < kernelX; ++kx) {
                    const int inX = inXOrigin + kx * dilateX;
                    if (inX < 0 || inX >= iw) {
                        continue;
                    }
                    const HVX_Vector vIn = vmemu((const HVX_Vector*)(srcBase + ((size_t)inY * iw + inX) * pack));
                    const HVX_Vector vW = vmemu((const HVX_Vector*)(wBase + ((size_t)ky * kernelX + kx) * pack));
                    acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, vIn, vW);
                }
            }
            if (relu || relu6) {
                acc = Q6_Vhf_vfmax_VhfVhf(acc, vZero);
                if (relu6) {
                    acc = Q6_Vhf_vfmin_VhfVhf(acc, vRelu6);
                }
            }
            vmemu((HVX_Vector*)(dstBase + ((size_t)oy * ow + ox) * pack)) = acc;
        }
    }
}

// 3x3 stride-1 dilate-1 depthwise with a column-blocked sliding register window.
// Unit space is (b, cb, ox-block): within a block the 3-row x (bx+2)-column window stays
// L1-resident and each output pixel reloads only the 3 new edge columns instead of 9 taps
// from L2/DDR. Weights are hoisted to registers. Tap order matches the generic kernel
// exactly, so results are bit-identical.
void hvx_conv_depthwise2d_fp16_k3s1_unit_range(__fp16* restrict dst, const __fp16* restrict src,
                                               const __fp16* restrict weight, const __fp16* restrict bias,
                                               int batch, int ih, int iw, int oh, int ow, int c4,
                                               int padY, int padX, int relu, int relu6, int bx,
                                               int unit_start, int unit_end) {
    const int pack = __HVX_LENGTH__ / (int)sizeof(__fp16);
    const int noxb = (ow + bx - 1) / bx;
    const HVX_Vector vZero = Q6_V_vzero();
    __fp16 relu6_val = (__fp16)6.0f;
    const HVX_Vector vRelu6 = Q6_Vh_vsplat_R(fp16_to_bits(&relu6_val));

#define DW_LOAD_COL(rowp, inX) \
    (((rowp) != NULL && (inX) >= 0 && (inX) < iw) ? vmemu((const HVX_Vector*)((rowp) + (size_t)(inX)*pack)) : vZero)

    for (int u = unit_start; u < unit_end; ++u) {
        const int oxb = u % noxb;
        const int t = u / noxb;
        const int cb = t % c4;
        const int b = t / c4;
        const int ox0 = oxb * bx;
        const int oxEnd = (ox0 + bx < ow) ? ox0 + bx : ow;
        const __fp16* srcPlane = src + ((size_t)(cb * batch + b) * ih * iw * pack);
        __fp16* dstPlane = dst + ((size_t)(cb * batch + b) * oh * ow * pack);
        const __fp16* wBase = weight + ((size_t)cb * 9 * pack);
        const HVX_Vector w00 = vmemu((const HVX_Vector*)(wBase + 0 * pack));
        const HVX_Vector w01 = vmemu((const HVX_Vector*)(wBase + 1 * pack));
        const HVX_Vector w02 = vmemu((const HVX_Vector*)(wBase + 2 * pack));
        const HVX_Vector w10 = vmemu((const HVX_Vector*)(wBase + 3 * pack));
        const HVX_Vector w11 = vmemu((const HVX_Vector*)(wBase + 4 * pack));
        const HVX_Vector w12 = vmemu((const HVX_Vector*)(wBase + 5 * pack));
        const HVX_Vector w20 = vmemu((const HVX_Vector*)(wBase + 6 * pack));
        const HVX_Vector w21 = vmemu((const HVX_Vector*)(wBase + 7 * pack));
        const HVX_Vector w22 = vmemu((const HVX_Vector*)(wBase + 8 * pack));
        const HVX_Vector vBias = vmemu((const HVX_Vector*)(bias + (size_t)cb * pack));

        for (int oy = 0; oy < oh; ++oy) {
            const int iy = oy - padY;
            const __fp16* row0 = (iy >= 0 && iy < ih) ? srcPlane + (size_t)iy * iw * pack : NULL;
            const __fp16* row1 = (iy + 1 >= 0 && iy + 1 < ih) ? srcPlane + (size_t)(iy + 1) * iw * pack : NULL;
            const __fp16* row2 = (iy + 2 >= 0 && iy + 2 < ih) ? srcPlane + (size_t)(iy + 2) * iw * pack : NULL;
            const int ix0 = ox0 - padX;

            HVX_Vector r0c0 = DW_LOAD_COL(row0, ix0);
            HVX_Vector r0c1 = DW_LOAD_COL(row0, ix0 + 1);
            HVX_Vector r0c2 = DW_LOAD_COL(row0, ix0 + 2);
            HVX_Vector r1c0 = DW_LOAD_COL(row1, ix0);
            HVX_Vector r1c1 = DW_LOAD_COL(row1, ix0 + 1);
            HVX_Vector r1c2 = DW_LOAD_COL(row1, ix0 + 2);
            HVX_Vector r2c0 = DW_LOAD_COL(row2, ix0);
            HVX_Vector r2c1 = DW_LOAD_COL(row2, ix0 + 1);
            HVX_Vector r2c2 = DW_LOAD_COL(row2, ix0 + 2);

            for (int ox = ox0; ox < oxEnd; ++ox) {
                if (ox > ox0) {
                    const int inX = ox - padX + 2;
                    r0c0 = r0c1; r0c1 = r0c2; r0c2 = DW_LOAD_COL(row0, inX);
                    r1c0 = r1c1; r1c1 = r1c2; r1c2 = DW_LOAD_COL(row1, inX);
                    r2c0 = r2c1; r2c1 = r2c2; r2c2 = DW_LOAD_COL(row2, inX);
                }
                HVX_Vector acc = vBias;
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r0c0, w00);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r0c1, w01);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r0c2, w02);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r1c0, w10);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r1c1, w11);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r1c2, w12);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r2c0, w20);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r2c1, w21);
                acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, r2c2, w22);
                if (relu || relu6) {
                    acc = Q6_Vhf_vfmax_VhfVhf(acc, vZero);
                    if (relu6) {
                        acc = Q6_Vhf_vfmin_VhfVhf(acc, vRelu6);
                    }
                }
                vmemu((HVX_Vector*)(dstPlane + ((size_t)oy * ow + ox) * pack)) = acc;
            }
        }
    }
#undef DW_LOAD_COL
}

// 7x7 stride-1 dilate-1 depthwise: a block of up to DW_K7_BX_MAX output columns stages its
// 7 x (n+6) input columns in L1, amortizing the L2/DDR reads the generic kernel pays per tap.
// A register sliding window does not scale to 7x7. Tap order matches the generic kernel exactly.
#define DW_K7_BX_MAX 8
#define DW_K7_WIN_W  (DW_K7_BX_MAX + 6)

void hvx_conv_depthwise2d_fp16_k7s1_unit_range(__fp16* restrict dst, const __fp16* restrict src,
                                               const __fp16* restrict weight, const __fp16* restrict bias,
                                               int batch, int ih, int iw, int oh, int ow, int c4,
                                               int padY, int padX, int relu, int relu6, int bx,
                                               int unit_start, int unit_end) {
    const int pack = __HVX_LENGTH__ / (int)sizeof(__fp16);
    const int noxb = (ow + bx - 1) / bx;
    const HVX_Vector vZero = Q6_V_vzero();
    __fp16 relu6_val = (__fp16)6.0f;
    const HVX_Vector vRelu6 = Q6_Vh_vsplat_R(fp16_to_bits(&relu6_val));
    // 7 x 14 x 128B = 12.25KB, L1-backed; well inside the worker stack budget.
    _Alignas(128) HVX_Vector win[7][DW_K7_WIN_W];

#define DW7_LOAD_COL(rowp, inX) \
    (((rowp) != NULL && (inX) >= 0 && (inX) < iw) ? vmemu((const HVX_Vector*)((rowp) + (size_t)(inX)*pack)) : vZero)

    for (int u = unit_start; u < unit_end; ++u) {
        const int oxb = u % noxb;
        const int t = u / noxb;
        const int cb = t % c4;
        const int b = t / c4;
        const int ox0 = oxb * bx;
        const int oxEnd = (ox0 + bx < ow) ? ox0 + bx : ow;
        const __fp16* srcPlane = src + ((size_t)(cb * batch + b) * ih * iw * pack);
        __fp16* dstPlane = dst + ((size_t)(cb * batch + b) * oh * ow * pack);
        const __fp16* wBase = weight + ((size_t)cb * 49 * pack);
        const HVX_Vector vBias = vmemu((const HVX_Vector*)(bias + (size_t)cb * pack));

        for (int oy = 0; oy < oh; ++oy) {
            const int iy = oy - padY;
            const __fp16* row[7];
            for (int ky = 0; ky < 7; ++ky) {
                const int inY = iy + ky;
                row[ky] = (inY >= 0 && inY < ih) ? srcPlane + (size_t)inY * iw * pack : NULL;
            }
            // Sub-block so the window stays within DW_K7_WIN_W whatever bx the dispatcher picked.
            for (int cs = ox0; cs < oxEnd; cs += DW_K7_BX_MAX) {
                const int ce = (cs + DW_K7_BX_MAX < oxEnd) ? cs + DW_K7_BX_MAX : oxEnd;
                const int n = ce - cs;
                const int ix0 = cs - padX;
                for (int ky = 0; ky < 7; ++ky) {
                    for (int j = 0; j < n + 6; ++j) {
                        win[ky][j] = DW7_LOAD_COL(row[ky], ix0 + j);
                    }
                }
                // Emit pixels in pairs so one weight load serves two accumulators (acc0+acc1+
                // weight+window = HVX's four registers). Same tap order, bit-identical.
                int ox = cs;
                for (; ox + 1 < ce; ox += 2) {
                    const int j0 = ox - cs;
                    HVX_Vector acc0 = vBias;
                    HVX_Vector acc1 = vBias;
                    for (int ky = 0; ky < 7; ++ky) {
                        for (int kx = 0; kx < 7; ++kx) {
                            const HVX_Vector vW = vmemu((const HVX_Vector*)(wBase + (size_t)(ky * 7 + kx) * pack));
                            acc0 = Q6_Vhf_vmpyacc_VhfVhfVhf(acc0, win[ky][j0 + kx], vW);
                            acc1 = Q6_Vhf_vmpyacc_VhfVhfVhf(acc1, win[ky][j0 + 1 + kx], vW);
                        }
                    }
                    if (relu || relu6) {
                        acc0 = Q6_Vhf_vfmax_VhfVhf(acc0, vZero);
                        acc1 = Q6_Vhf_vfmax_VhfVhf(acc1, vZero);
                        if (relu6) {
                            acc0 = Q6_Vhf_vfmin_VhfVhf(acc0, vRelu6);
                            acc1 = Q6_Vhf_vfmin_VhfVhf(acc1, vRelu6);
                        }
                    }
                    __fp16* d0 = dstPlane + ((size_t)oy * ow + ox) * pack;
                    vmemu((HVX_Vector*)d0) = acc0;
                    vmemu((HVX_Vector*)(d0 + pack)) = acc1;
                }
                if (ox < ce) {  // odd trailing column
                    const int j0 = ox - cs;
                    HVX_Vector acc = vBias;
                    for (int ky = 0; ky < 7; ++ky) {
                        for (int kx = 0; kx < 7; ++kx) {
                            const HVX_Vector vW = vmemu((const HVX_Vector*)(wBase + (size_t)(ky * 7 + kx) * pack));
                            acc = Q6_Vhf_vmpyacc_VhfVhfVhf(acc, win[ky][j0 + kx], vW);
                        }
                    }
                    if (relu || relu6) {
                        acc = Q6_Vhf_vfmax_VhfVhf(acc, vZero);
                        if (relu6) {
                            acc = Q6_Vhf_vfmin_VhfVhf(acc, vRelu6);
                        }
                    }
                    vmemu((HVX_Vector*)(dstPlane + ((size_t)oy * ow + ox) * pack)) = acc;
                }
            }
        }
    }
#undef DW7_LOAD_COL
}

int hvx_conv_depthwise2d_fp16(__fp16* restrict dst, const __fp16* restrict src, const __fp16* restrict weight,
                              const __fp16* restrict bias, int batch, int ih, int iw, int oh, int ow, int c4,
                              int kernelY, int kernelX, int strideY, int strideX, int padY, int padX, int dilateY,
                              int dilateX, int relu, int relu6) {
    if (batch <= 0 || ih <= 0 || iw <= 0 || oh <= 0 || ow <= 0 || c4 <= 0) {
        return -1;
    }
    hvx_conv_depthwise2d_fp16_unit_range(dst, src, weight, bias, batch, ih, iw, oh, ow, c4, kernelY, kernelX,
                                         strideY, strideX, padY, padX, dilateY, dilateX, relu, relu6,
                                         0, batch * c4 * oh);
    return 0;
}
