#include <stdbool.h>
#include <stdint.h>

#include "dsp/hvx_utils.h"
#include "dsp/ops.h"

// One output row `oy` of channel block (b, cb). Fast path skips bounds/inited bookkeeping when the
// whole kernel window lands inside the input; border pixels fall back to the generic path.
static inline void pool2d_one_unit(__fp16* restrict dst, const __fp16* restrict src, int batch, int ih, int iw,
                                   int oh, int ow, int c4, int kernelY, int kernelX, int strideY, int strideX,
                                   int padY, int padX, int countType, int isMax, int b, int cb, int oy) {
    const int pack = __HVX_LENGTH__ / (int)sizeof(__fp16);
    const __fp16* srcBase = src + ((size_t)(cb * batch + b) * ih * iw * pack);
    __fp16* dstBase = dst + ((size_t)(cb * batch + b) * oh * ow * pack);
    const HVX_Vector vZero = Q6_V_vzero();
    const int inYOrigin = oy * strideY - padY;
    const bool yInside = (inYOrigin >= 0 && inYOrigin + kernelY <= ih);

    for (int ox = 0; ox < ow; ++ox) {
        const int inXOrigin = ox * strideX - padX;
        __fp16* outPtr = dstBase + (size_t)(oy * ow + ox) * pack;

        if (yInside && inXOrigin >= 0 && inXOrigin + kernelX <= iw) {
            const __fp16* p0 = srcBase + ((size_t)inYOrigin * iw + inXOrigin) * pack;
            HVX_Vector acc = vmemu((const HVX_Vector*)p0);
            for (int ky = 0; ky < kernelY; ++ky) {
                const HVX_Vector* row = (const HVX_Vector*)(p0 + (size_t)ky * iw * pack);
                const int kxStart = (ky == 0) ? 1 : 0;
                for (int kx = kxStart; kx < kernelX; ++kx) {
                    HVX_Vector v = vmemu(row + kx);
                    acc = isMax ? Q6_Vhf_vfmax_VhfVhf(acc, v) : Q6_Vhf_vadd_VhfVhf(acc, v);
                }
            }
            if (isMax) {
                vmemu((HVX_Vector*)outPtr) = acc;
            } else {
                const int denom = kernelY * kernelX;  // full window: padding-exclusive count is the same
                __fp16 inv = (__fp16)(1.0f / (float)denom);
                HVX_Vector invV = Q6_Vh_vsplat_R(fp16_to_bits(&inv));
                vmemu((HVX_Vector*)outPtr) = Q6_Vhf_vmpy_VhfVhf(acc, invV);
            }
            continue;
        }

        bool inited = false;
        HVX_Vector acc = vZero;
        int validCount = 0;
        for (int ky = 0; ky < kernelY; ++ky) {
            int inY = inYOrigin + ky;
            if (inY < 0 || inY >= ih) {
                continue;
            }
            for (int kx = 0; kx < kernelX; ++kx) {
                int inX = inXOrigin + kx;
                if (inX < 0 || inX >= iw) {
                    continue;
                }
                HVX_Vector v = vmemu((const HVX_Vector*)(srcBase + ((size_t)inY * iw + inX) * pack));
                if (!inited) {
                    acc = v;
                    inited = true;
                } else {
                    acc = isMax ? Q6_Vhf_vfmax_VhfVhf(acc, v) : Q6_Vhf_vadd_VhfVhf(acc, v);
                }
                ++validCount;
            }
        }
        if (!inited) {
            vmemu((HVX_Vector*)outPtr) = vZero;
        } else if (isMax) {
            vmemu((HVX_Vector*)outPtr) = acc;
        } else {
            int denom = (countType == 1) ? kernelY * kernelX : validCount;
            if (denom <= 0) {
                denom = 1;
            }
            __fp16 inv = (__fp16)(1.0f / (float)denom);
            HVX_Vector invV = Q6_Vh_vsplat_R(fp16_to_bits(&inv));
            vmemu((HVX_Vector*)outPtr) = Q6_Vhf_vmpy_VhfVhf(acc, invV);
        }
    }
}

void hvx_pool2d_fp16_unit_range(__fp16* restrict dst, const __fp16* restrict src, int batch, int ih, int iw, int oh,
                                int ow, int c4, int kernelY, int kernelX, int strideY, int strideX, int padY, int padX,
                                int padType, int countType, int poolType, int unit_start, int unit_end) {
    (void)padType;
    const int isMax = (poolType == 0);
    // Flat unit space (b, cb, oy) with oy fastest, so a range is mostly consecutive output rows.
    for (int u = unit_start; u < unit_end; ++u) {
        const int oy = u % oh;
        const int t = u / oh;
        const int cb = t % c4;
        const int b = t / c4;
        pool2d_one_unit(dst, src, batch, ih, iw, oh, ow, c4, kernelY, kernelX, strideY, strideX, padY, padX,
                        countType, isMax, b, cb, oy);
    }
}

int hvx_pool2d_fp16(__fp16* restrict dst, const __fp16* restrict src, int batch, int ih, int iw, int oh, int ow,
                    int c4, int kernelY, int kernelX, int strideY, int strideX, int padY, int padX, int padType,
                    int countType, int poolType) {
    if (batch <= 0 || ih <= 0 || iw <= 0 || oh <= 0 || ow <= 0 || c4 <= 0) {
        return -1;
    }
    hvx_pool2d_fp16_unit_range(dst, src, batch, ih, iw, oh, ow, c4, kernelY, kernelX, strideY, strideX, padY, padX,
                               padType, countType, poolType, 0, batch * c4 * oh);
    return 0;
}
