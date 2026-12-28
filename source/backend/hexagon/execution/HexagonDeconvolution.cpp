#include "HexagonDeconvolution.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>
#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "MNN_generated.h"
#include "backend/hexagon/htp-ops-lib/include/dsp/ops.h"
#include "htp_command.h"

namespace MNN {
static_assert(sizeof(ConvolutionCommon::Im2ColParameter) == sizeof(Im2ColParameter), "Im2ColParameter layout mismatch");

namespace {

struct TileShape {
    int mp;
    int np;
};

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

static TileShape chooseIm2ColTileShape(int totalMp, int totalNp, int kAlign, int availSize) {
    if (totalMp <= 0 || totalNp <= 0 || kAlign <= 0 || availSize <= 0) {
        return {0, 0};
    }
    const int64_t tileBytes = (int64_t)64 * kAlign;
    const int maxSum = (int)(availSize / tileBytes);
    if (maxSum < 2) {
        return {0, 0};
    }
    TileShape best{0, 0};
    int64_t bestCost = INT64_MAX;
    int bestChunkPairs = INT_MAX;
    int bestTileArea = 0;
    const int maxMp = std::min(totalMp, maxSum - 1);
    for (int candMp = 1; candMp <= maxMp; ++candMp) {
        const int maxNp = std::min(totalNp, maxSum - candMp);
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
                best.mp = candMp;
                best.np = candNp;
            }
        }
    }
    return best;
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

// Stride-2 deconv parity phase for one axis: class d covers output y = 2yc + d. A virtual tap ky
// reads real input only when (y + ky - p') is even, p' = k - 1 - p, so the live taps are
// ky = k0 + 2a with k0 = (p' + d) & 1; as a k/2 sub-conv they read iy = yc - pad + a.
struct PhaseAxisGeom {
    int k0;
    int pad;
};
static PhaseAxisGeom deconvPhaseAxis(int k, int p, int d) {
    const int pp = k - 1 - p;
    PhaseAxisGeom g;
    g.k0 = (pp + d) & 1;
    g.pad = (pp - d - g.k0) / 2;
    return g;
}

static void transformDeconvWeightToConv(float* dst, const float* src, int inputChannels, int outputChannels,
                                        int kernelY, int kernelX) {
    for (int ic = 0; ic < inputChannels; ++ic) {
        for (int oc = 0; oc < outputChannels; ++oc) {
            for (int ky = 0; ky < kernelY; ++ky) {
                const int convKy = kernelY - 1 - ky;
                for (int kx = 0; kx < kernelX; ++kx) {
                    const int convKx = kernelX - 1 - kx;
                    const size_t srcIndex = (((size_t)ic * outputChannels + oc) * kernelY + ky) * kernelX + kx;
                    const size_t dstIndex = (((size_t)oc * inputChannels + ic) * kernelY + convKy) * kernelX + convKx;
                    dst[dstIndex] = src[srcIndex];
                }
            }
        }
    }
}

static void setDeconvAsConvIm2ColParameter(ConvolutionCommon::Im2ColParameter& param,
                                           const Convolution2DCommon* common, Tensor* input, Tensor* output,
                                           int convPadX, int convPadY, int pack, int stride) {
    ::memset(&param, 0, sizeof(param));
    param.dilateX = 1;
    param.dilateY = 1;
    param.strideX = 1;
    param.strideY = 1;
    param.icDiv4 = UP_DIV(input->channel(), pack);
    param.kernelX = common->kernelX();
    param.kernelY = common->kernelY();
    param.padX = convPadX;
    param.padY = convPadY;
    if (stride == 2) {
        // Conv over a virtual 2x zero-inserted view; the fill reads real (sy >> 1, sx >> 1) at even
        // taps and zeroes the rest. Strides below stay in real-input units.
        param.ih = input->height() * 2 - 1;
        param.iw = input->width() * 2 - 1;
        param.srcZeroInsert2 = 1;
    } else {
        param.ih = input->height();
        param.iw = input->width();
    }
    param.oh = output->height();
    param.ow = output->width();
    param.srcZStep = input->stride(1) * pack * input->batch();
    param.srcYStep = input->stride(2) * pack;
    param.packCUnit = pack;
    param.destICStride = input->height() * param.srcYStep;
    param.ic = input->channel();
    param.icup4 = UP_DIV(input->channel(), 32) * 32;

}

} // namespace

HexagonDeconvolution::Resource::~Resource() {
    if (allocator != nullptr) {
        if (weight.first != nullptr) {
            allocator->free(weight);
        }
        if (phaseWeight.first != nullptr) {
            allocator->free(phaseWeight);
        }
        if (bias.first != nullptr) {
            allocator->free(bias);
        }
    }
}

HexagonDeconvolution::HexagonDeconvolution(Backend* backend, std::shared_ptr<Resource> res, const Op* op)
    : HexagonExecution(backend), mResource(std::move(res)), mOp(op) {
}

HexagonDeconvolution* HexagonDeconvolution::create(Backend* backend, const Op* op,
                                                   const std::vector<Tensor*>& inputs,
                                                   const std::vector<Tensor*>& outputs) {
    if (op == nullptr || op->type() != OpType_Deconvolution || inputs.size() != 1 || outputs.size() != 1 ||
        HexagonRuntime::getDstFunctions() == nullptr) {
        return nullptr;
    }
    if (inputs[0] == nullptr || outputs[0] == nullptr || inputs[0]->dimensions() != 4 || outputs[0]->dimensions() != 4) {
        return nullptr;
    }
    auto conv2d = op->main_as_Convolution2D();
    if (conv2d == nullptr || conv2d->common() == nullptr) {
        return nullptr;
    }
    auto common = conv2d->common();
    if (common->group() != 1 || common->dilateX() != 1 || common->dilateY() != 1) {
        return nullptr;
    }
    // Stride 1 runs as a flipped conv directly; stride 2 runs as a flipped conv over a virtual
    // 2x zero-inserted view of the input (see Im2ColParameter::srcZeroInsert2 in the DSP fill).
    const int strideX = common->strideX();
    const int strideY = common->strideY();
    const bool stride1 = (strideX == 1 && strideY == 1);
    const bool stride2 = (strideX == 2 && strideY == 2);
    if (!stride1 && !stride2) {
        return nullptr;
    }
    if (!((common->kernelX() == 1 && common->kernelY() == 4) ||
          (common->kernelX() == 3 && common->kernelY() == 3) ||
          (stride2 && common->kernelX() == common->kernelY() &&
           common->kernelX() >= 2 && common->kernelX() <= 4))) {
        return nullptr;
    }
    int inputChannels = common->inputCount();
    int outputChannels = common->outputCount();
    const int kernelX = common->kernelX();
    const int kernelY = common->kernelY();
    if (inputChannels <= 0) {
        inputChannels = inputs[0]->channel();
    }
    if (inputChannels <= 0 || outputChannels <= 0 || kernelX <= 0 || kernelY <= 0) {
        return nullptr;
    }

    // Reject old skels and full-K shapes whose minimum (1,1) tile cannot fit in VTCM.
    {
        auto hexBackend = static_cast<HexagonBackend*>(backend);
        auto runtime = static_cast<const HexagonRuntime*>(hexBackend->getRuntime());
        if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_IM2COL_ABI_V2) == 0) {
            return nullptr;
        }
        const int vtcmSize = runtime->info().vtcmSize > 0 ? runtime->info().vtcmSize : (4 * 1024 * 1024);
        const int availSize = vtcmSize - 8 * 1024;
        const int64_t fullK = (int64_t)kernelY * kernelX * UP_DIV(inputChannels, 32) * 32;
        if (availSize <= 0 || fullK * 128 > availSize) {
            return nullptr;
        }
    }
    // Reject negative flipped-conv pad and asymmetric stride-2 pad at create time for CPU fallback.
    {
        const auto deconvPad = ConvolutionCommon::convolutionTransposePad(inputs[0], outputs[0], common);
        const int convPadX = kernelX - 1 - deconvPad.first;
        const int convPadY = kernelY - 1 - deconvPad.second;
        if (convPadX < 0 || convPadY < 0) {
            return nullptr;
        }
        if (stride2) {
            const int expectOh = (inputs[0]->height() - 1) * 2 + kernelY - 2 * deconvPad.second;
            const int expectOw = (inputs[0]->width() - 1) * 2 + kernelX - 2 * deconvPad.first;
            if (expectOh != outputs[0]->height() || expectOw != outputs[0]->width()) {
                return nullptr;
            }
        }
    }

    const float* originWeight = nullptr;
    int originWeightSize = 0;
    std::shared_ptr<ConvolutionCommon::Int8Common> quanCommon;
    ConvolutionCommon::getConvParameters(&quanCommon, backend, op, &originWeight, &originWeightSize);
    const size_t expectedWeightSize = (size_t)inputChannels * outputChannels * kernelY * kernelX;
    if (originWeight == nullptr || (size_t)originWeightSize < expectedWeightSize) {
        return nullptr;
    }

    auto allocator = static_cast<HexagonBackend*>(backend)->getAllocator(2);
    std::shared_ptr<Resource> res(new Resource);
    res->allocator = allocator;
    res->inputChannels = inputChannels;
    res->outputChannels = outputChannels;
    res->kernelX = kernelX;
    res->kernelY = kernelY;

    const float* originBias = nullptr;
    int originBiasSize = 0;
    if (conv2d->bias() != nullptr) {
        originBias = conv2d->bias()->data();
        originBiasSize = conv2d->bias()->size();
    }
    constexpr int pack = 32;
    const int ocP = UP_DIV(outputChannels, pack);
    res->hasBias = hasNonZeroBias(originBias, std::min(outputChannels, originBiasSize));
    if (res->hasBias) {
        const int biasSize = ocP * pack * (int)sizeof(int16_t) + 64;
        res->bias = allocator->alloc((size_t)biasSize);
        if (res->bias.first == nullptr) {
            return nullptr;
        }
        auto biasPtr = HexagonBackend::getPtr(res->bias);
        ::memset(biasPtr, 0, (size_t)biasSize);
        HexagonBackend::fp32ToFp16(originBias, (int16_t*)biasPtr, std::min(outputChannels, originBiasSize));
        static_cast<HexagonBackend*>(backend)->markHostInput(res->bias, biasSize);
    }

    std::vector<float> convWeight(expectedWeightSize);
    transformDeconvWeightToConv(convWeight.data(), originWeight, inputChannels, outputChannels, kernelY, kernelX);

    // Parity-phase mode (stride 2, even square kernel): four k/2 sub-convs, 4x less fill traffic
    // than the zero-inserted virtual view.
    bool phaseMode = false;
    if (stride2 && kernelX == kernelY && (kernelX % 2) == 0) {
        auto hexBackend = static_cast<HexagonBackend*>(backend);
        auto runtime = static_cast<const HexagonRuntime*>(hexBackend->getRuntime());
        const int owR = outputs[0]->width();
        phaseMode = outputs[0]->length(0) == 1 && owR > 0 && (owR % 64) == 0 && runtime != nullptr &&
                    (runtime->info().capabilities & DSP_CAP_DECONV_S2_PHASE) != 0;
    }
    if (phaseMode) {
        const int kSub = kernelX / 2;
        const auto deconvPad = ConvolutionCommon::convolutionTransposePad(inputs[0], outputs[0], common);
        const int icP = UP_DIV(inputChannels, pack);
        const size_t phaseElems = (size_t)ocP * icP * kSub * kSub * pack * pack;
        res->phaseWeight = allocator->alloc(4 * phaseElems * sizeof(int16_t));
        if (res->phaseWeight.first != nullptr) {
            res->phaseBytes = (int)(phaseElems * sizeof(int16_t));
            res->phasePadX = deconvPad.first;
            res->phasePadY = deconvPad.second;
            std::vector<float> subW((size_t)outputChannels * inputChannels * kSub * kSub);
            std::vector<int16_t> subH(subW.size());
            int16_t* phaseBase = (int16_t*)HexagonBackend::getPtr(res->phaseWeight);
            for (int dy = 0; dy < 2; ++dy) {
                const PhaseAxisGeom gy = deconvPhaseAxis(kernelY, deconvPad.second, dy);
                for (int dx = 0; dx < 2; ++dx) {
                    const PhaseAxisGeom gx = deconvPhaseAxis(kernelX, deconvPad.first, dx);
                    for (int o = 0; o < outputChannels; ++o) {
                        for (int i = 0; i < inputChannels; ++i) {
                            for (int a = 0; a < kSub; ++a) {
                                for (int b = 0; b < kSub; ++b) {
                                    const size_t srcIdx = (((size_t)o * inputChannels + i) * kernelY + gy.k0 + 2 * a) *
                                                              kernelX + gx.k0 + 2 * b;
                                    const size_t dstIdx = (((size_t)o * inputChannels + i) * kSub + a) * kSub + b;
                                    subW[dstIdx] = convWeight[srcIdx];
                                }
                            }
                        }
                    }
                    HexagonBackend::fp32ToFp16(subW.data(), subH.data(), subW.size());
                    const int q = dy * 2 + dx;
                    reorderFp16WeightForHmx(phaseBase + q * phaseElems, subH.data(), inputChannels, outputChannels,
                                            kSub, kSub);
                }
            }
            static_cast<HexagonBackend*>(backend)->markHostInput(res->phaseWeight, (int)(4 * phaseElems * sizeof(int16_t)));
            res->phaseOK = true;
        }
    }

    // Also build res->weight for dynamic resizes that fall back from phase mode to srcZeroInsert2.
    const int icP = UP_DIV(inputChannels, pack);
    const size_t reorderedWeightSize = (size_t)ocP * icP * kernelY * kernelX * pack * pack;
    res->weight = allocator->alloc(reorderedWeightSize * sizeof(int16_t));
    if (res->weight.first == nullptr) {
        return nullptr;
    }
    std::vector<int16_t> tempWeight(expectedWeightSize);
    HexagonBackend::fp32ToFp16(convWeight.data(), tempWeight.data(), tempWeight.size());
    reorderFp16WeightForHmx((int16_t*)HexagonBackend::getPtr(res->weight), tempWeight.data(),
                            inputChannels, outputChannels, kernelX, kernelY);
    static_cast<HexagonBackend*>(backend)->markHostInput(res->weight, (int)(reorderedWeightSize * sizeof(int16_t)));

    return new HexagonDeconvolution(backend, res, op);
}

ErrorCode HexagonDeconvolution::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                           std::vector<HexagonCommand>& dst) {
    if (inputs.size() != 1 || outputs.size() != 1 || mResource == nullptr || mOp == nullptr) {
        return NOT_SUPPORT;
    }
    auto input = inputs[0];
    auto output = outputs[0];
    if (input == nullptr || output == nullptr || input->dimensions() != 4 || output->dimensions() != 4) {
        return NOT_SUPPORT;
    }
    if (input->getType().code != halide_type_float || output->getType().code != halide_type_float ||
        HexagonBackend::getBytes(input) != 2 || HexagonBackend::getBytes(output) != 2) {
        return NOT_SUPPORT;
    }
    if (input->length(1) != mResource->inputChannels || output->length(1) != mResource->outputChannels) {
        return NOT_SUPPORT;
    }
    auto conv2d = mOp->main_as_Convolution2D();
    if (conv2d == nullptr || conv2d->common() == nullptr) {
        return NOT_SUPPORT;
    }
    auto common = conv2d->common();
    auto deconvPad = ConvolutionCommon::convolutionTransposePad(input, output, common);
    const int convPadX = common->kernelX() - 1 - deconvPad.first;
    const int convPadY = common->kernelY() - 1 - deconvPad.second;
    if (convPadX < 0 || convPadY < 0) {
        return NOT_SUPPORT;
    }
    if (common->strideX() == 2) {
        // The zero-insert equivalence only closes with symmetric padding (no output adjustment).
        const int expectOh = (input->height() - 1) * 2 + common->kernelY() - 2 * deconvPad.second;
        const int expectOw = (input->width() - 1) * 2 + common->kernelX() - 2 * deconvPad.first;
        if (expectOh != output->height() || expectOw != output->width()) {
            return NOT_SUPPORT;
        }
    }

    const auto runtime = static_cast<const HexagonRuntime*>(backend()->getRuntime());
    int vtcmSize = runtime->info().vtcmSize;
    if (vtcmSize <= 0) {
        vtcmSize = 4 * 1024 * 1024;
    }
    const int ohR = output->height();
    const int owR = output->width();
    const bool canUsePhase = mResource->phaseOK && output->length(0) == 1 && owR > 0 && (owR % 64) == 0 &&
                             deconvPad.first == mResource->phasePadX && deconvPad.second == mResource->phasePadY;
    if (canUsePhase) {
        const int kSub = common->kernelY() / 2;
        const int ic = input->length(1);
        const int oc = output->length(1);
        const int kC = kSub * kSub * UP_DIV(ic, 32) * 32;
        const int kAlignC = UP_DIV(kC, 32) * 32;
        const int availSize = vtcmSize - 8 * 1024;
        auto inputDev = HexagonBackend::getDevicePtr(input);
        auto outputDev = HexagonBackend::getDevicePtr(output);
        const auto wBase = HexagonBackend::getDevicePtr(mResource->phaseWeight);
        std::pair<int, int> biasDev = {-1, 0};
        if (mResource->hasBias) {
            biasDev = HexagonBackend::getDevicePtr(mResource->bias);
        }
        if (inputDev.first <= 0 || outputDev.first <= 0 || wBase.first <= 0) {
            return NOT_SUPPORT;
        }
        for (int dy = 0; dy < 2; ++dy) {
            const int ohC = (ohR - dy + 1) / 2;
            const PhaseAxisGeom gy = deconvPhaseAxis(common->kernelY(), deconvPad.second, dy);
            for (int dx = 0; dx < 2; ++dx) {
                const int owC = (owR - dx + 1) / 2;
                const PhaseAxisGeom gx = deconvPhaseAxis(common->kernelX(), deconvPad.first, dx);
                HmxIm2ColConvParam ph{};
                ::memset(&ph, 0, sizeof(ph));
                ph.im2col.dilateX = 1;
                ph.im2col.dilateY = 1;
                ph.im2col.strideX = 1;
                ph.im2col.strideY = 1;
                ph.im2col.icDiv4 = UP_DIV(ic, 64);
                ph.im2col.kernelX = kSub;
                ph.im2col.kernelY = kSub;
                ph.im2col.padX = gx.pad;
                ph.im2col.padY = gy.pad;
                ph.im2col.ih = input->height();
                ph.im2col.iw = input->width();
                ph.im2col.oh = ohC;
                ph.im2col.ow = owC;
                ph.im2col.srcZStep = input->stride(1) * 64 * input->batch();
                ph.im2col.srcYStep = input->stride(2) * 64;
                ph.im2col.packCUnit = 64;
                ph.im2col.destICStride = input->height() * ph.im2col.srcYStep;
                ph.im2col.ic = ic;
                ph.im2col.icup4 = UP_DIV(ic, 32) * 32;
                ph.im2col.kernelCountUnit = kSub * kSub * UP_DIV(ic, 32);
                ph.oc = oc;
                const TileShape tile = chooseIm2ColTileShape(UP_DIV(ohC * owC, 32), UP_DIV(oc, 32), kAlignC, availSize);
                if (tile.mp <= 0 || tile.np <= 0) {
                    return NOT_SUPPORT;
                }
                ph.mp = tile.mp;
                ph.np = tile.np;
                ph.relu = common->relu() ? 1 : 0;
                ph.relu6 = common->relu6() ? 1 : 0;
                ph.batch = 1;
                ph.outputBytes = (int32_t)static_cast<HexagonBackend*>(backend())->getSize(output);
                ph.outPixStep = 2;
                ph.outRealOw = owR;
                ph.outMReal = ohR * owR;
                ph.outClassPlane = ohC * owC;
                ph.outClassOw = owC;
                ph.outPhaseDy = dy;
                ph.outPhaseDx = dx;
                const int q = dy * 2 + dx;
                const std::pair<int, int> wDev{wBase.first, wBase.second + q * mResource->phaseBytes};
                dst.emplace_back();
                dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_IM2COL_CONVOLUTION_FP16,
                                 &ph, sizeof(ph), {inputDev, wDev, biasDev}, {outputDev}, inputs, outputs);
            }
        }
        return NO_ERROR;
    }
    const int batch = output->length(0);
    const int oc = output->length(1);
    const int oh = output->height();
    const int ow = output->width();
    const int ic = input->length(1);
    const int area = batch * oh * ow;
    const int k = common->kernelY() * common->kernelX() * UP_DIV(ic, 32) * 32;
    const int kAlign = UP_DIV(k, 32) * 32;
    const int totalMp = UP_DIV(area, 32);
    const int totalNp = UP_DIV(oc, 32);
    const int availSize = vtcmSize - 8 * 1024;
    TileShape tile = chooseIm2ColTileShape(totalMp, totalNp, kAlign, availSize);
    if (tile.mp <= 0 || tile.np <= 0) {
        return NOT_SUPPORT;
    }

    HmxIm2ColConvParam params{};
    setDeconvAsConvIm2ColParameter(mParam, common, input, output, convPadX, convPadY, 64, common->strideX());
    mParam.kernelCountUnit = common->kernelX() * common->kernelY() * UP_DIV(ic, 32);
    mParam.ic = UP_DIV(ic, 32) * 32;
    mParam.icup4 = UP_DIV(ic, 32) * 32;
    ::memcpy(&params.im2col, &mParam, sizeof(mParam));
    params.oc = oc;
    params.mp = tile.mp;
    params.np = tile.np;
    params.relu = common->relu() ? 1 : 0;
    params.relu6 = common->relu6() ? 1 : 0;
    params.batch = batch;
    params.outputBytes = (int32_t)static_cast<HexagonBackend*>(backend())->getSize(output);

    auto inputDev = HexagonBackend::getDevicePtr(input);
    auto outputDev = HexagonBackend::getDevicePtr(output);
    auto weightDev = HexagonBackend::getDevicePtr(mResource->weight);
    std::pair<int, int> biasDev = {-1, 0};
    if (mResource->hasBias) {
        biasDev = HexagonBackend::getDevicePtr(mResource->bias);
    }
    if (inputDev.first <= 0 || outputDev.first <= 0 || weightDev.first <= 0) {
        return NOT_SUPPORT;
    }
    std::vector<std::pair<int, int>> inputFds = {inputDev, weightDev, biasDev};
    std::vector<std::pair<int, int>> outputFds = {outputDev};
    dst.emplace_back();
    dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_IM2COL_CONVOLUTION_FP16,
                     &params, sizeof(params), inputFds, outputFds, inputs, outputs);
    return NO_ERROR;
}

bool HexagonDeconvolution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (dst == nullptr) {
        return true;
    }
    if (!canCloneTo(bn, true)) {
        return false;
    }
    *dst = new HexagonDeconvolution(bn, mResource, op);
    return true;
}

} // namespace MNN
