//
//  MetalConvolutionCommon.mm
//  MNN
//
//  Created by MNN on 2019/02/25.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "backend/metal/MetalConvolutionCommon.hpp"
#import "core/Macro.h"
#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MetalConvolution1x1.hpp"
#import "backend/metal/MetalConvolutionWinograd.hpp"
#import "core/TensorUtils.hpp"
#include "core/OpCommonUtils.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "MetalShaderSource.hpp"
#ifdef MNN_EXPERT_STREAMING
#include "core/IndexedLinearCommon.hpp"
#endif
#include "MetalMatMul.hpp"
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
#include "MetalFp8ConvolutionShader.hpp"
#endif
#include <climits>
#include <cstring>

#if MNN_METAL_ENABLED
#include <cmath>
#include <new>
#include "core/FileLoader.hpp"
namespace MNN {

bool MetalConvolutionCommon::isUnpadded1x1(const Convolution2DCommon* common) {
    if (common->kernelX() != 1 || common->kernelY() != 1 ||
        common->dilateX() != 1 || common->dilateY() != 1 ||
        common->strideX() != 1 || common->strideY() != 1 ||
        common->padX() != 0 || common->padY() != 0) {
        return false;
    }
    // A bottom or right pad changes the output stride even when the input origin is unchanged.
    if (auto pads = common->pads()) {
        for (auto pad : *pads) {
            if (pad != 0) {
                return false;
            }
        }
    }
    return true;
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
// Im2col/GEMM/output is an algorithm choice; scratch follows the backend dynamic memory plan.
struct MetalConvolutionCommon::GemmState {
    explicit GemmState(Backend* backend) : gemm(backend) {}
    MetalMatMul gemm;
    std::shared_ptr<Tensor> packedInput;
    std::shared_ptr<Tensor> accumulator;
    id<MTLComputePipelineState> packPipeline = nil;
    id<MTLComputePipelineState> outputPipeline = nil;
    std::pair<MTLSize, MTLSize> packThreads;
    std::pair<MTLSize, MTLSize> outputThreads;
    int paddedK = 0;
    int paddedN = 0;
};

#endif
MetalConvolutionCommon::~MetalConvolutionCommon() = default;

ErrorCode MetalConvolutionCommon::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    invalidateReplay();
    return NO_ERROR;
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
bool MetalConvolutionCommon::canUseRawFp8Weight(Backend* backend, const Op* op) {
#ifndef MNN_METAL_FP8_SDK_AVAILABLE
    return false;
#else
    if (op->type() != OpType_Convolution) {
        return false;
    }
    auto mtbn = static_cast<MetalBackend*>(backend);
    auto conv = op->main_as_Convolution2D();
    auto common = conv->common();
    auto quan = conv->quanParameter();
    return mtbn->runtime()->supportFp8Compute() && quan != nullptr &&
           quan->type() == ConvolutionCommon::QUANT_FP8_E4M3 && !quan->has_scaleInt() && common->group() == 1 &&
           common->outputCount() > 0 && common->kernelX() > 0 && common->kernelY() > 0;
#endif
}

bool MetalConvolutionCommon::loadFp8Weight(const Op* op) {
    if (!mValid || !canUseRawFp8Weight(backend(), op)) {
        return false;
    }
    auto conv = op->main_as_Convolution2D();
    auto common = conv->common();
    auto buffer = conv->quanParameter()->buffer();
    // Raw E4M3 has one byte per element. Recover the same padded allocation on cache hits
    // even when the input channel count is inferred from external weight metadata.
    const size_t count = buffer ? buffer->size() : (USE_EXTERNAL_DATA(conv) ? conv->external()->Get(1) : 0);
    if (count == 0 || count > INT_MAX || common->inputCount() < 0) {
        return false;
    }
    const int oc = common->outputCount();
    const size_t kernelArea = size_t(common->kernelX()) * common->kernelY();
    const size_t ic = common->inputCount() > 0 ? size_t(common->inputCount()) : count / oc / kernelArea;
    if (kernelArea > INT_MAX - 127 || ic == 0 || ic > (INT_MAX - 127) / kernelArea || count / oc != ic * kernelArea ||
        count % oc != 0 || oc > INT_MAX - 63) {
        return false;
    }
    const int paddedK = ROUND_UP(int(ic * kernelArea), 128);
    const int paddedN = ROUND_UP(oc, 64);
    const size_t weightBytes = size_t(paddedN) * paddedK;
    if (weightBytes > INT_MAX - 127) {
        return false;
    }
    std::shared_ptr<Tensor> weight(Tensor::createDevice<uint8_t>({int(weightBytes + 127)}));
    if (!backend()->onAcquireBuffer(weight.get(), Backend::STATIC)) {
        return false;
    }
    if (!static_cast<MetalBackend*>(backend())->isCachedStaticBuffer(weight.get())) {
        auto raw = ConvolutionCommon::load(op, backend(), false, true);
        if (!raw || !raw->weight.get() || raw->weight.size() != count) {
            return false;
        }
        auto storage = MetalBackend::getBuffer(weight.get());
        auto dst = (uint8_t*)storage.first.contents + ROUND_UP(storage.second, 128);
        ::memset(dst, 0, weightBytes);
        for (int channel = 0; channel < oc; ++channel) {
            ::memcpy(dst + size_t(channel) * paddedK, raw->weight.get() + size_t(channel) * ic * kernelArea,
                     ic * kernelArea);
        }
    }
    mWeight = std::move(weight);
    mWeightFormat = WeightFormat::Fp8E4M3;
    mInputChannels = int(ic);
    return true;
}

#endif
bool MetalConvolutionCommon::canCloneWeight(Backend* backend, const Op* op) const {
    // StaticModule probes cloneability without a destination backend.
    if (backend == nullptr) {
        backend = this->backend();
    }
    if (!mValid || backend->type() != MNN_FORWARD_METAL) {
        return false;
    }
    auto mtbn = static_cast<MetalBackend*>(backend);
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    if (usesIm2ColGemm() && !canUseRawFp8Weight(backend, op)) {
        return false;
    }
#endif
    return mtbn->useFp16InsteadFp32() == static_cast<MetalBackend*>(this->backend())->useFp16InsteadFp32();
}

MetalConvolutionCommon::MetalConvolutionCommon(Backend* backend, const Op* op, const MetalConvolutionCommon& src)
    : MetalConvolutionCommon(backend, op, src.mBias) {
    mWeight = src.mWeight;
    mDequantScaleBias = src.mDequantScaleBias;
    mWeightFormat = src.mWeightFormat;
    mInputChannels = src.mInputChannels;
    mDequantBits = src.mDequantBits;
    mScaleCoef = src.mScaleCoef;
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
// matmul2d tiles the M axis, so a tile wider than the rows is padded work. Pick
// the widest tile the rows actually fill, keeping the padding below one tile.
static int fp8TileRowsFor(int rows) {
    if (rows >= 128) {
        return 128;
    }
    if (rows >= 64) {
        return 64;
    }
    return rows >= 32 ? 32 : 16;
}

ErrorCode MetalConvolutionCommon::onResizeGemm(const std::vector<Tensor*>& inputs,
                                               const std::vector<Tensor*>& outputs) {
#ifndef MNN_METAL_FP8_SDK_AVAILABLE
    return NOT_SUPPORT;
#else
    if (@available(macOS 27.0, iOS 27.0, *)) {
    if (!mGemm) {
        mGemm.reset(new GemmState(backend()));
    }
    auto& gemm = *mGemm;
    gemm.paddedK = ROUND_UP(mInputChannels * mKernelX * mKernelY, 128);
    gemm.paddedN = ROUND_UP(mOp->main_as_Convolution2D()->common()->outputCount(), 64);
    auto input = inputs[0];
    auto output = outputs[0];
    if (input->channel() != mInputChannels || input->batch() != output->batch() || input->batch() <= 0 ||
        input->width() <= 0 || input->height() <= 0 || output->width() <= 0 || output->height() <= 0 ||
        output->channel() != mOp->main_as_Convolution2D()->common()->outputCount() ||
        input->getType() != halide_type_of<float>() || output->getType() != halide_type_of<float>() ||
        TensorUtils::getDescribe(input)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
        TensorUtils::getDescribe(output)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
        return NOT_SUPPORT;
    }
    const size_t rows = size_t(output->batch()) * output->height() * output->width();
    if (rows > INT_MAX - 127) {
        return NOT_SUPPORT;
    }
    const int tileRows = fp8TileRowsFor(int(rows));
    const int paddedM = ROUND_UP(int(rows), tileRows);
    const size_t inputBytes = size_t(paddedM) * gemm.paddedK;
    const size_t outputBytes = size_t(paddedM) * gemm.paddedN * sizeof(float);
    if (inputBytes > INT_MAX || outputBytes > INT_MAX) {
        return OUT_OF_MEMORY;
    }
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto runtime = mtbn->runtime();
    auto context = (__bridge MNNMetalContext*)mtbn->context();
    const std::string ftype = mtbn->useFp16InsteadFp32() ? "half" : "float";
    const char* names[] = {"conv_im2col_fp8", "conv_fp8_output"};
    id<MTLComputePipelineState> pipelines[2];
    for (int i = 0; i < 2; ++i) {
        std::vector<std::string> keys = {names[i], ftype};
        pipelines[i] = runtime->findPipeline(keys);
        if (pipelines[i] == nil) {
            if (runtime->pipelineCompileFailed(keys)) {
                return NOT_SUPPORT;
            }
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            options.preprocessorMacros = @{@"ftype" : @(ftype.c_str())};
            pipelines[i] = mtbn->makeComputePipelineWithSourceOption(gMetalFp8Convolution(), names[i], options);
            runtime->insertPipeline(keys, pipelines[i]);
            if (pipelines[i] == nil) {
                return NOT_SUPPORT;
            }
        }
    }
    gemm.packPipeline = pipelines[0];
    gemm.outputPipeline = pipelines[1];
    if (!gemm.packedInput) {
        gemm.packedInput.reset(Tensor::createDevice<uint8_t>({int(inputBytes)}));
        gemm.accumulator.reset(Tensor::createDevice<uint8_t>({int(outputBytes)}));
    } else {
        gemm.packedInput->setLength(0, int(inputBytes));
        gemm.accumulator->setLength(0, int(outputBytes));
    }
    if (!backend()->onAcquireBuffer(gemm.packedInput.get(), Backend::DYNAMIC)) {
        return OUT_OF_MEMORY;
    }
    if (!backend()->onAcquireBuffer(gemm.accumulator.get(), Backend::DYNAMIC)) {
        backend()->onReleaseBuffer(gemm.packedInput.get(), Backend::DYNAMIC);
        return OUT_OF_MEMORY;
    }
    // Both regions remain live through GEMM. Physical addresses are bound only at encode.
    backend()->onReleaseBuffer(gemm.packedInput.get(), Backend::DYNAMIC);
    backend()->onReleaseBuffer(gemm.accumulator.get(), Backend::DYNAMIC);
    auto code = gemm.gemm.onResizeGemm(gemm.packedInput.get(), mWeight.get(), gemm.accumulator.get(),
                                       paddedM, gemm.paddedN, gemm.paddedK, tileRows);
    if (code != NO_ERROR) {
        return code;
    }
    auto pads = ConvolutionCommon::convolutionPad(input, output, mOp->main_as_Convolution2D()->common());
    int params[] = {input->width(),    input->height(), mInputChannels, output->width(), output->height(),
                    output->channel(), input->batch(),  mKernelX,       mKernelY,        mStrideX,
                    mStrideY,          mDilateX,        mDilateY,       pads.first,      pads.second,
                    paddedM,           gemm.paddedK,    gemm.paddedN,   mActivationType};
    if (mConstBuffer == nil) {
        mConstBuffer = mtbn->getConstBuffer(sizeof(params));
    }
    ::memcpy(mConstBuffer.contents, params, sizeof(params));
    gemm.packThreads =
        [context computeBestGroupAndLocal:gemm.packPipeline threads:MTLSizeMake(gemm.paddedK, paddedM, 1)];
    gemm.outputThreads = [context computeBestGroupAndLocal:gemm.outputPipeline
                                                   threads:MTLSizeMake(ROUND_UP(output->channel(), 4), rows, 1)];
    return NO_ERROR;
    }
    return NOT_SUPPORT;
#endif
}

void MetalConvolutionCommon::onEncodeGemm(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                          id<MTLComputeCommandEncoder> encoder) {
    const auto& gemm = *mGemm;
    [encoder setComputePipelineState:gemm.packPipeline];
    MetalBackend::setTensor(inputs[0], encoder, 0);
    MetalBackend::setTensor(gemm.packedInput.get(), encoder, 1);
    [encoder setBuffer:mConstBuffer offset:0 atIndex:2];
    [encoder dispatchThreadgroups:gemm.packThreads.first threadsPerThreadgroup:gemm.packThreads.second];
    gemm.gemm.onEncodeGemm(encoder);
    [encoder setComputePipelineState:gemm.outputPipeline];
    MetalBackend::setTensor(gemm.accumulator.get(), encoder, 0);
    MetalBackend::setTensor(outputs[0], encoder, 1);
    [encoder setBuffer:mConstBuffer offset:0 atIndex:2];
    MetalBackend::setTensor(mBias.get(), encoder, 3);
    [encoder dispatchThreadgroups:gemm.outputThreads.first threadsPerThreadgroup:gemm.outputThreads.second];
}

#endif
static inline MNN_METAL_SHADER(gWeightTrans, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct weight_shape {
    int group;
    int goc;
    int goc_4;
    int gic;
    int gic_4;
    int kh;
    int kw;
};
kernel void int4_weight_transform_fast(const device uint8_t* src [[buffer(0)]],
    device uint8_t* dst [[buffer(1)]],
    constant weight_shape &uConstant [[buffer(2)]], 
    uint3 gid [[thread_position_in_grid]]
) {
    if ((int)gid.x < uConstant.goc && (int)gid.y < uConstant.gic) {
        auto zo = gid.x / 4, ro = gid.x % 4;
        auto zi = gid.y / 4, ri = gid.y % 4;

        dst[((zo * uConstant.gic_4 + zi) * 16 + ro * 4 + ri) / 2] = src[(gid.x * uConstant.gic + gid.y) / 2];
    }
}

kernel void int4_weight_transform_c4_fast(const device uint16_t* src [[buffer(0)]],
    device uint16_t* dst [[buffer(1)]],
    constant weight_shape &uConstant [[buffer(2)]], 
    uint3 gid [[thread_position_in_grid]]
) {
    if ((int)gid.x < uConstant.goc && (int)gid.y < uConstant.gic_4) {
        auto zo = gid.x / 4, ro = gid.x % 4;
        dst[(zo * uConstant.gic_4 + gid.y) * 4 + ro] = src[gid.x * uConstant.gic_4 + gid.y];
    }
}

kernel void weight_transform_common(const device IType* src [[buffer(0)]],
    device OType* dst [[buffer(1)]],
    constant weight_shape &uConstant [[buffer(2)]], 
    uint3 gid [[thread_position_in_grid]]
) {
    if ((int)gid.x < uConstant.group * uConstant.goc && (int)gid.y < uConstant.gic && (int)gid.z < uConstant.kh * uConstant.kw) {

        auto g = gid.x / uConstant.goc;
        auto goc = gid.x % uConstant.goc;
        auto zo = goc / 4, ro = goc % 4;
        auto zi = gid.y / 4, ri = gid.y % 4;
        auto h = gid.z / uConstant.kw;
        auto w = gid.z % uConstant.kw;

        int dx = g * uConstant.goc_4 * uConstant.gic_4 * uConstant.kh * uConstant.kw * 16 + zo * uConstant.gic_4 * uConstant.kh * uConstant.kw * 16 + ro * 4 + zi * uConstant.kh * uConstant.kw * 16 + ri + (h * uConstant.kw + w) * 16;
        int sx = (gid.x * uConstant.gic + gid.y) * uConstant.kh * uConstant.kw + gid.z;

        dst[dx] = (OType)src[sx];
    }
}
)metal");
    
static std::shared_ptr<MNN::Tensor> biasForConv(MetalBackend* bn, const Op* op, const Convolution2D* conv, bool fp16) {
    auto bias   = conv->bias();
    auto oc     = conv->common()->outputCount();
    int bytes = fp16 ? 2 : 4;

    auto bias_size_unit = UP_DIV(oc, 16) * 16;
    std::shared_ptr<MNN::Tensor> t(MNN::Tensor::createDevice<float>({bias_size_unit}));
    auto res = bn->onAcquireBuffer(t.get(), Backend::STATIC);
    if (!res) {
        return nullptr;
    }

    if (bn->isCachedStaticBuffer(t.get())) {
        return t;
    }
    const unsigned biasIndex = conv->quanParameter() ? 3 : 2;
    if (bn->isStaticWeightCached() && USE_EXTERNAL_DATA(conv) && (!bias || bias->size() < oc) &&
        conv->external()->size() > biasIndex && conv->external()->Get(biasIndex) > 0) {
        // Cached loads can omit both the external bias and its file locator.
        return nullptr;
    }

    auto buffer = MetalBackend::getBuffer(t.get());
    auto dstOrigin = (uint8_t*)[buffer.first contents] + buffer.second;
    ::memset(dstOrigin, 0, bias_size_unit * bytes);

    const float* src = nullptr;
    std::unique_ptr<float[]> externalBias;
    if (nullptr != bias && bias->size() >= oc) {
        src = bias->data();
    } else if (nullptr != op && nullptr != op->externalPath() && USE_EXTERNAL_DATA(conv) && nullptr != conv->external() && conv->external()->size() >= 3 && conv->external()->data()[2] > 0) {
        auto externalInfo = conv->external()->data();
        const size_t expectedBytes = (size_t)oc * sizeof(float);
        if (externalInfo[0] < 0 || externalInfo[1] < 0 || externalInfo[0] > INT64_MAX - externalInfo[1] ||
            uint64_t(externalInfo[2]) < expectedBytes) {
            return nullptr;
        }
        externalBias.reset(new float[oc]);
        FileLoader external(op->externalPath()->c_str());
        if (external.offset(externalInfo[0] + externalInfo[1]) != 0 ||
            !external.read(reinterpret_cast<char*>(externalBias.get()), expectedBytes)) {
            return nullptr;
        }
        src = externalBias.get();
    }

    if (nullptr == src) {
        return t;
    }

    if (fp16) {
        auto dst = (__fp16 *)dstOrigin;
    #pragma clang loop vectorize(enable) unroll(enable)
        for (int i = 0; i < oc; i++) {
            dst[i] = src[i];
        }
    } else {
        ::memcpy(dstOrigin, src, oc * sizeof(float));
    }

    return t;
}

MetalConvolutionCommon::MetalConvolutionCommon(Backend *backend, const MNN::Op *op,
                                               std::shared_ptr<MNN::Tensor> bias, bool dynamicBias)
    : MetalExecution(backend) {
    auto mtbn = static_cast<MetalBackend*>(backend);
    auto conv       = op->main_as_Convolution2D();
    auto common     = conv->common();
    mWeightFormat = mtbn->useFp16InsteadFp32() ? WeightFormat::Fp16 : WeightFormat::Fp32;
    mOp             = op;
    mKernelX        = common->kernelX();
    mKernelY        = common->kernelY();
    mStrideX        = common->strideX();
    mStrideY        = common->strideY();
    mDilateX        = common->dilateX();
    mDilateY        = common->dilateY();
    mActivationType = common->relu() ? 1 : (common->relu6() ? 2 : 0);
    if (dynamicBias) {
        return; // Depthwise resize supplies its mutable weight and bias buffers.
    }
    if (nullptr != bias) {
        mBias = bias;
    } else {
        mBias = biasForConv(mtbn, op, conv, mtbn->useFp16InsteadFp32());
    }
    if (nullptr == mBias) {
        mValid = false;
    }
}

template <typename FType, typename TType>
    void MetalConvolutionCommon::convertWeightFormat(int group, int oc, int ic, int kh, int kw, const FType *src, TType* dstOrigion, Tensor* dstTensor, id<MTLBuffer> srcGpuBuffer) {
    auto goc    = oc / group;
    auto gic    = ic / group;
    auto goc_4  = UP_DIV(goc, 4);
    auto gic_4  = UP_DIV(gic, 4);

    auto backend = static_cast<MetalBackend *>(this->backend());
    auto context = (__bridge MNNMetalContext *)static_cast<MetalBackend *>(backend)->context();
    if(srcGpuBuffer == nil) {
        srcGpuBuffer  = [context newDeviceBuffer:group * goc * gic * kh * kw * sizeof(FType) access:CPUReadWrite];
        if (!srcGpuBuffer.contents) {
            mValid = false;
            return;
        }
        ::memcpy((void *)srcGpuBuffer.contents, (void *)src, group * goc * gic * kh * kw * sizeof(FType));
    }
    std::string IType = "float";
    std::string OType = "float";
    if(std::is_same<FType, int8_t>::value) {
        IType = "int8_t";
    }
    if(std::is_same<TType, __fp16>::value) {
        OType = "half";
    } else if(std::is_same<TType, int8_t>::value) {
        OType = "int8_t";
    }
    MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
    auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
    [dic setValue:@(IType.c_str()) forKey:@"IType"];
    [dic setValue:@(OType.c_str()) forKey:@"OType"];
    option.preprocessorMacros = dic;
    // create const buffer
    int constants[] = {group,
                       goc,
                       goc_4,
                       gic,
                       gic_4,
                       kh,
                       kw};
    auto constBuffer = backend->getConstBuffer(sizeof(constants));
    if (!constBuffer.contents) {
        mValid = false;
        return;
    }
    ::memcpy(constBuffer.contents, constants, sizeof(constants));
    
    auto pipeline = backend->makeComputePipelineWithSourceOption(gWeightTrans(), "weight_transform_common", option);
    if (!pipeline) {
        mValid = false;
        return;
    }
    auto command = backend->getCommandBufferForBufferCopy();
    auto encoder = [command computeCommandEncoder];
    if (!encoder) {
#ifdef MNN_EXPERT_STREAMING
        if (backend->buildingStaticWeights()) {
            backend->failStaticWeights(NO_EXECUTION, "encode GPU weight initialization");
        }
#endif
        mValid = false;
        return;
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:srcGpuBuffer offset:0 atIndex:0];
    MetalBackend::setTensor(dstTensor, encoder, 1);
    [encoder setBuffer:constBuffer offset:0 atIndex:2];
    auto gl = [context computeBestGroupAndLocal:pipeline threads:MTLSizeMake((NSInteger)group * goc, (NSInteger)gic, (NSInteger)kh * kw)];
    [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
    [encoder endEncoding];
    // just commit, don‘t wait for not block
    backend->commit();
#ifdef MNN_EXPERT_STREAMING
    if (backend->buildingStaticWeights() && !backend->finishStaticWeightCopy(command)) {
        mValid = false;
    }
#endif
}

static inline float readDequantScale(float value) {
    return value;
}

static inline float readDequantScale(int16_t bits) {
    __fp16 value;
    ::memcpy(&value, &bits, sizeof(value));
    return value;
}

#ifdef MNN_LOW_MEMORY
static bool packInt4OnHost(int oc, int ic) {
    auto core = MNNGetCoreFunctions();
    return core && core->pack == 4 && core->MNNPackCUnitInt16 && oc > 0 && ic > 0 && oc % 4 == 0 && ic % 32 == 0;
}

// Each int16_t holds four INT4 channels. Save four rows before interleaving
// in place because the C4 packer requires non-overlapping input and output.
static bool packInt4Oc4(const int16_t* src, int16_t* dst, int oc, int ic) {
    auto pack = MNNGetCoreFunctions()->MNNPackCUnitInt16;
    const int area = ic / 4;
    int offsets[] = {area, area};
    if (src != dst) {
        pack(dst, src, area, oc, offsets);
        return true;
    }
    std::unique_ptr<int16_t[]> rows(new (std::nothrow) int16_t[ic]);
    if (!rows) {
        return false;
    }
    for (int z = 0; z < oc; z += 4) {
        ::memcpy(rows.get(), dst, ic * sizeof(int16_t));
        pack(dst, rows.get(), area, 4, offsets);
        dst += ic;
    }
    return true;
}
#endif

template<typename DType, typename SType>
static std::pair<std::shared_ptr<MNN::Tensor>, float> getDequantScale(const SType* scale, int size, MetalBackend* backend,
                                                                  bool asymmetric, int oc) {
    int totalCount = 0;
    if (asymmetric) {
        totalCount = size / 2;
    } else {
        totalCount = size;
    }
    int blockCount = totalCount / oc;
    int alignOutputCount = ALIGN_UP4(oc);
    std::shared_ptr<MNN::Tensor> dequantScale(MNN::Tensor::createDevice<uint8_t>({alignOutputCount * blockCount * (int)(sizeof(DType) * 2) + (int)sizeof(float)}));
    bool res = backend->onAcquireBuffer(dequantScale.get(), Backend::STATIC);
    if (!res) {
        MNN_ERROR("Buffer allocated error!\n");
        return std::make_pair(nullptr, 1.0);
    }
    auto buffer0 = MetalBackend::getBuffer(dequantScale.get());
    if (!buffer0.first || !buffer0.first.contents) {
        MNN_ERROR("Invalid dequant scale buffer in MetalConvolutionCommon.\n");
        return std::make_pair(nullptr, 1.0f);
    }
    DType* dst_scale = (DType*)((uint8_t*)[buffer0.first contents] + buffer0.second);
    auto coefPtr = (float*)((uint8_t*)dst_scale + alignOutputCount * blockCount * (int)(sizeof(DType) * 2));
    if (backend->isStaticWeightCached()) {
        return std::make_pair(dequantScale, *coefPtr);
    }
    auto core = MNNGetCoreFunctions();
    bool packHalf = std::is_same<SType, int16_t>::value && std::is_same<DType, __fp16>::value &&
                    asymmetric && oc % 4 == 0 && size == 2 * oc * blockCount &&
                    core && core->pack == 4 && core->MNNPackCUnitInt16;
    float coef = 1.0f;
    if (std::is_same<DType, __fp16>::value) {
        float max_data = 0.0f;
        if (packHalf) {
            // Finite binary16 magnitudes are ordered by their unsigned bits.
            int maximum = 0;
            for (int i = 0; i < size; ++i) {
                maximum = std::max(maximum, static_cast<int16_t>(scale[i]) & 0x7fff);
            }
            packHalf = maximum < 0x7c00;
            if (packHalf) {
                max_data = readDequantScale((int16_t)maximum);
            }
        }
        if (!packHalf && asymmetric) {
            for (int z=0; z<oc; ++z) {
                auto srcZ = scale + z * blockCount * 2;
                for (int bi=0; bi<blockCount; ++bi) {
                    float s = fabs(readDequantScale(srcZ[2*bi+1]));
                    float b = fabs(readDequantScale(srcZ[2*bi+0]));
                    float temp = ALIMAX(s, b);
                    if(temp > max_data) {
                        max_data = temp;
                    }
                }
            }
        } else if (!asymmetric) {
            for (int z=0; z<oc; ++z) {
                auto srcZ = scale + z * blockCount;
                for (int bi=0; bi<blockCount; ++bi) {
                    float s = readDequantScale(srcZ[bi]);
                    if(s > max_data) {
                        max_data = s;
                    }
                }
            }
        }
        // Normalize into [512, 1024) without rounding the scale and offset by
        // different amounts. Keep the multiplier finite for tiny or all-zero tables.
        if (max_data > 1e-35f) {
            int exponent = 0;
            std::frexp(max_data, &exponent);
            coef = std::ldexp(1.0f, 10 - exponent);
        }
    }
    if (packHalf) {
        int offsets[] = {2 * blockCount, 2 * blockCount};
        core->MNNPackCUnitInt16((int16_t*)dst_scale, (const int16_t*)scale, offsets[0], oc, offsets);
        // C4 packing produces [bias4, scale4]. Swap the halves while scaling.
        for (int i = 0; i < size; i += 8) {
            for (int j = 0; j < 4; ++j) {
                float bias = dst_scale[i + j];
                dst_scale[i + j] = dst_scale[i + j + 4] * coef;
                dst_scale[i + j + 4] = bias * coef;
            }
        }
        *coefPtr = coef;
        return std::make_pair(dequantScale, coef);
    }
    ::memset(dst_scale, 0, dequantScale->usize());
    if (asymmetric) {
        for (int z=0; z<oc; ++z) {
            int zo = z / 4;
            int zi = z % 4;
            auto srcZ = scale + z * blockCount * 2;
            auto dstSZ = dst_scale + zo * blockCount * 8 + zi;
            auto dstBZ = dst_scale + zo * blockCount * 8 + zi + 4;
            for (int bi=0; bi<blockCount; ++bi) {
                float s = readDequantScale(srcZ[2*bi+1]);
                float b = readDequantScale(srcZ[2*bi+0]);
                dstSZ[bi * 8] = (DType)(s * coef);
                dstBZ[bi * 8] = (DType)(b * coef);
            }
        }
    } else {
        for (int z=0; z<oc; ++z) {
            int zo = z / 4;
            int zi = z % 4;
            auto srcZ = scale + z * blockCount;
            auto dstSZ = dst_scale + zo * blockCount * 8 + zi;
            auto dstBZ = dst_scale + zo * blockCount * 8 + zi + 4;
            for (int bi=0; bi<blockCount; ++bi) {
                float s = readDequantScale(srcZ[bi]);
                float b = 0.0f;
                dstSZ[bi * 8] = (DType)(s * coef);
                dstBZ[bi * 8] = b;
            }
        }
    }
    *coefPtr = coef;
    return std::make_pair(dequantScale, coef);
}

void MetalConvolutionCommon::loadTransformedWeight() {
    auto metal = static_cast<MetalBackend*>(backend());
    const auto conv = mOp->main_as_Convolution2D();
    const auto common = conv->common();
    if (!conv->quanParameter() || !metal->isStaticWeightCached() || metal->reusingStaticWeights() ||
        common->inputCount() <= 0) {
        loadWeight(mOp);
        return;
    }
    if (!mValid) {
        return;
    }
    // Cached quantized loads can return a float buffer without decoding it.
    // Only a mapped destination can be used without source data.
    mWeight = weightTransform(common->group(), common->outputCount(), common->inputCount(), mKernelY, mKernelX, nullptr);
    mValid = mWeight != nullptr;
}

void MetalConvolutionCommon::loadWeight(const MNN::Op* op, bool loadWeightInt8, bool allowGemm) {
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    if (allowGemm && loadFp8Weight(op)) {
        return;
    }
#endif
    if (loadWeightInt8) {
        mWeightFormat = WeightFormat::Quantized;
    }
    auto conv = op->main_as_Convolution2D();
    auto common = conv->common();
    auto kw     = common->kernelX();
    auto kh     = common->kernelY();
    auto group  = common->group();
    auto oc     = common->outputCount();
    int ic     = common->inputCount();

    if (!mValid) {
        return;
    }
#ifdef MNN_EXPERT_STREAMING
    auto metal = static_cast<MetalBackend*>(backend());
    if (metal->reusingStaticWeights()) {
        const auto* layout = metal->weightLayout();
        if (!layout || (ic > 0 && uint32_t(ic) != layout->inputChannels) || bool(layout->bits) != loadWeightInt8 ||
            (layout->bits && (oc <= 0 || layout->alphaCount % (uint64_t(oc) * (layout->asymmetric ? 2 : 1))))) {
            metal->failStaticWeights(INVALID_VALUE, "match static convolution layout");
            mValid = false;
            return;
        }
        mInputChannels = layout->inputChannels;
        mDequantBits = layout->bits;
        const int subBits = mDequantBits == 2 || mDequantBits == 3 ? mDequantBits : 0;
        mWeight = weightTransform(group, oc, layout->inputChannels, kh, kw, nullptr,
                                  mDequantBits == 8, mDequantBits == 4, nil, subBits);
        if (loadWeightInt8 && mWeight) {
            const auto params = metal->useFp16InsteadFp32()
                ? getDequantScale<__fp16>((const float*)nullptr, layout->alphaCount, metal, layout->asymmetric, oc)
                : getDequantScale<float>((const float*)nullptr, layout->alphaCount, metal, layout->asymmetric, oc);
            mDequantScaleBias = params.first;
            mScaleCoef = params.second;
        }
        mValid = mWeight && (!loadWeightInt8 || mDequantScaleBias);
        return;
    }
#endif

    std::shared_ptr<ConvolutionCommon::Int8Common> qnt;
    void* weightMemPtr = nullptr;
#ifdef MNN_LOW_MEMORY
    std::shared_ptr<Tensor> directWeight;
    ConvolutionCommon::WeightAllocator allocDirectWeight;
    bool directAllocFailed = false;
#endif
    id<MTLBuffer> srcGpuBuffer = nil;
    auto useOriginMmap = backend()->getRuntime()->hint().useCachedMmap > 1;
    // Replay the packed float allocation. A cache hit has neither IDST bytes nor scales to decode.
    const auto quant = conv->quanParameter();
    if (useOriginMmap && !loadWeightInt8 && quant &&
        (quant->type() == 1 || quant->type() == 2 || quant->type() == 4)) {
        if (ic <= 0) {
            mValid = false;
            return;
        }
        mInputChannels = ic;
        mWeight = weightTransform(group, oc, ic, kh, kw, nullptr);
        if (!static_cast<MetalBackend*>(backend())->isCachedStaticBuffer(mWeight.get())) {
            mValid = false;
        }
        return;
    }
    bool preAllocGpuMem = ic != 0 && quant;
    int quantBit;
    // Decode directly into a shared Metal buffer even for CPU packing. This
    // avoids retaining large temporary INT4 allocations in the malloc cache.
    if (loadWeightInt8) {
        quantBit = conv->quanParameter()->aMaxOrBits();
        // 3.1.2 and after has aMaxOrBits for quant bits
        if (quantBit == 0) {
            // support old model for external weight file with int4/int8 quant
            quantBit = ConvolutionCommon::getQuantBitFromExternalFile(op);
        }
#ifdef MNN_LOW_MEMORY
        // Defer STATIC allocation until ReadQuanData_c confirms a dense linear
        // INT4 payload matching the expected byte size, avoiding pool desync or
        // overflow on non-linear or mismatched encodings.
        if (!useOriginMmap && quantBit == 4 && conv->quanParameter()->type() == 1 &&
            !conv->quanParameter()->index() && group == 1 && kh == 1 && kw == 1 && packInt4OnHost(oc, ic)) {
            if (ROUND_UP((size_t)oc, 16) * ic > INT_MAX) {
                mValid = false;
                return;
            }
            preAllocGpuMem = false;
            const size_t expectedBytes = (size_t)oc * ic / 2;
            allocDirectWeight = [&](size_t bytes, int bits) -> void* {
                if (bits != 4 || bytes != expectedBytes) {
                    return nullptr;
                }
                directWeight = weightTransform(group, oc, ic, kh, kw, nullptr, false, true);
                if (!directWeight) {
                    directAllocFailed = true;
                    return nullptr;
                }
                auto buffer = MetalBackend::getBuffer(directWeight.get());
                if (!buffer.first || !buffer.first.contents) {
                    directWeight.reset();
                    directAllocFailed = true;
                    return nullptr;
                }
                weightMemPtr = (uint8_t*)buffer.first.contents + buffer.second;
                return weightMemPtr;
            };
        }
#endif
        if(quantBit != 2 && quantBit != 3 && quantBit != 4 && quantBit != 8) {
            preAllocGpuMem = false;
        }
    }
    if (preAllocGpuMem && (!useOriginMmap)) {
        size_t size = oc * ic * kh * kw / group;
        
        if (loadWeightInt8) {
            if(quantBit == 4) {
                size = UP_DIV(size, 2);
            }
        } else {
            size *= sizeof(float);
        }

        auto backend = static_cast<MetalBackend *>(this->backend());
        auto context = (__bridge MNNMetalContext *)static_cast<MetalBackend *>(backend)->context();
        
        srcGpuBuffer = [context newDeviceBuffer:size access:CPUReadWrite];
        if (srcGpuBuffer && !srcGpuBuffer.contents) {
            // Let the decoder allocate its own storage when preallocation is unavailable.
            srcGpuBuffer = nil;
        }
        weightMemPtr = srcGpuBuffer.contents;
    }

    if (loadWeightInt8) {
#ifdef MNN_LOW_MEMORY
        qnt = ConvolutionCommon::load(op, backend(), false, true, weightMemPtr, true, allocDirectWeight);
        if (directAllocFailed) {
            mValid = false;
            return;
        }
#else
        qnt = ConvolutionCommon::load(op, backend(), false, true, weightMemPtr, true);
#endif
        // Cached mmap loads the converted scales without reading either source array.
        if (!qnt || (!useOriginMmap && !qnt->alpha.get() && !qnt->alphaHalf.get())) {
            mValid = false;
            return;
        }
    } else if (conv->quanParameter()) {
        qnt = ConvolutionCommon::load(op, backend(), true, false, (void *)srcGpuBuffer.contents);
        if (!qnt) {
            mValid = false;
            return;
        }
    }
    if ((loadWeightInt8 || conv->quanParameter()) && !qnt && !useOriginMmap) {
        mValid = false;
        return;
    }
    // param
    size_t size = 0;
    if (ic > 0) {
        size = oc * ic * kh * kw / group;
    } else {
        if (qnt) {
            size = MAX(qnt->weight.size(), qnt->weightFloat.size());
        } else if (nullptr != conv->weight()) {
            size = conv->weight()->size();
        } else {
            mValid = false;
            return;
        }
        ic = size / kw / kh / (oc / group);
    }
    mInputChannels = ic;
    // convert
    if (loadWeightInt8) {
        auto backend = static_cast<MetalBackend *>(this->backend());
        bool useInt2 = false;
        bool useInt3 = false;
#ifdef MNN_SUPPORT_SUB4BIT_WEIGHT
        useInt2 = qnt->canUseInt2;
        useInt3 = qnt->canUseInt3;
#endif
        bool int4Path = qnt->canUseInt4 && !useInt2 && !useInt3;
        bool int8Path = !int4Path && !useInt2 && !useInt3;
        int subBits = useInt2 ? 2 : (useInt3 ? 3 : 0);
        mDequantBits = useInt2 ? 2 : (useInt3 ? 3 : (int4Path ? 4 : 8));
#ifdef MNN_LOW_MEMORY
        if (!useOriginMmap && !weightMemPtr && (int4Path || int8Path) &&
            (!qnt->weight.get() || qnt->weight.size() < (int4Path ? UP_DIV(size, 2) : size))) {
            mValid = false;
            return;
        }
        if (directWeight) {
            if (!int4Path || qnt->weight.get() != weightMemPtr ||
                !packInt4Oc4(reinterpret_cast<const int16_t*>(qnt->weight.get()),
                             static_cast<int16_t*>(weightMemPtr), oc, ic)) {
                mValid = false;
                return;
            }
            mWeight = std::move(directWeight);
        } else
#endif
        {
            mWeight = weightTransform(group, oc, ic, kh, kw, (float*)qnt->weight.get(), int8Path, int4Path, srcGpuBuffer, subBits);
        }
        if (!mValid || !mWeight) {
            mValid = false;
            return;
        }
        const bool directHalf = qnt->alpha.get() == nullptr && qnt->alphaHalf.get() != nullptr;
        std::pair<std::shared_ptr<MNN::Tensor>, float> dequantParams;
        if (backend->useFp16InsteadFp32()) {
            dequantParams = directHalf
                ? getDequantScale<__fp16>(qnt->alphaHalf.get(), qnt->alphaSize, backend, qnt->asymmetric, oc)
                : getDequantScale<__fp16>(qnt->alpha.get(), qnt->alphaSize, backend, qnt->asymmetric, oc);
        } else {
            dequantParams = directHalf
                ? getDequantScale<float>(qnt->alphaHalf.get(), qnt->alphaSize, backend, qnt->asymmetric, oc)
                : getDequantScale<float>(qnt->alpha.get(), qnt->alphaSize, backend, qnt->asymmetric, oc);
        }
        mDequantScaleBias = dequantParams.first;
        if (!mDequantScaleBias) {
            mValid = false;
            return;
        }
        mScaleCoef = dequantParams.second;
    } else if (qnt && qnt->weightFloat.get()) {
        mWeight = weightTransform(group, oc, ic, kh, kw, qnt->weightFloat.get(), false, false, srcGpuBuffer);
    } else {
        const float* src = nullptr;
        std::unique_ptr<float[]> externalWeight;
        if (nullptr != conv->weight() && conv->weight()->size() > 0) {
            src = conv->weight()->data();
        } else {
            const bool useCachedMmap = (backend()->getRuntime() && backend()->getRuntime()->hint().useCachedMmap > 1);
            if (!useCachedMmap && nullptr != op->externalPath() && USE_EXTERNAL_DATA(conv) && nullptr != conv->external() && conv->external()->size() >= 2 && conv->external()->data()[1] > 0) {
                auto externalInfo = conv->external()->data();
                size_t weightBytes = externalInfo[1];
                size_t expectedBytes = size * sizeof(float);
                if (weightBytes < expectedBytes) {
                    mValid = false;
                    return;
                }
                externalWeight.reset(new float[size]);
                FileLoader external(op->externalPath()->c_str(), true);
                if (external.offset(externalInfo[0]) != 0 ||
                    !external.read(reinterpret_cast<char*>(externalWeight.get()), expectedBytes)) {
                    mValid = false;
                    return;
                }
                src = externalWeight.get();
            }
        }
        if (!src && !useOriginMmap) {
            mValid = false;
            return;
        }
        mWeight = weightTransform(group, oc, ic, kh, kw, src, false, false, srcGpuBuffer);
    }
    mValid = mValid && mWeight && (!loadWeightInt8 || mDequantScaleBias);
#ifdef MNN_EXPERT_STREAMING
    if (mValid && metal->buildingStaticWeights()) {
        mValid = metal->recordWeightLayout(op, ic, mDequantBits,
                                         loadWeightInt8 ? qnt->alphaSize : 0, loadWeightInt8 && qnt->asymmetric);
    }
#endif
}

std::shared_ptr<MNN::Tensor> MetalConvolutionCommon::weightTransform(int group, int oc, int ic, int kh, int kw, const float *src, bool int8Weight, bool int4Weight, id<MTLBuffer> srcGpuBuffer, int subBits) {
    // W2/W3 decode returns a temp buffer and packing reads src, so the identity only holds elsewhere.
    if(srcGpuBuffer != nil && subBits != 2 && subBits != 3) {
        MNN_ASSERT((void*)src == (void*)srcGpuBuffer.contents);
    }
    auto backend = static_cast<MetalBackend *>(this->backend());
    auto context = (__bridge MNNMetalContext *)static_cast<MetalBackend *>(backend)->context();
    auto goc    = oc / group;
    auto gic    = ic / group;
    auto goc_4  = UP_DIV(goc, 4);
    auto gic_4  = UP_DIV(gic, 4);
    auto weight_len = group * ROUND_UP(goc_4, 4) * gic_4 * kw * kh * 16;
    auto ori_len = group * goc * gic * kh * kw;
    bool needMemset = (goc % 4 != 0 || gic % 4 != 0);
#ifdef MNN_LOW_MEMORY
#ifdef MNN_SUPPORT_SUB4BIT_WEIGHT
    if (subBits == 3) {
        // 3-bit packed: 6 bytes / (4 OC, 4 IC) tile.
        size_t weight_bytes = (size_t)group * goc_4 * gic_4 * kh * kw * 6;
        std::shared_ptr<MNN::Tensor> weightLow(MNN::Tensor::createDevice<int8_t>({(int)weight_bytes}));
        if (!backend->onAcquireBuffer(weightLow.get(), Backend::STATIC)) {
            MNN_ERROR("Memory alloc error!\n");
            return nullptr;
        }
        if (nil == src) {
            return weightLow;
        }
        auto buf = MetalBackend::getBuffer(weightLow.get());
        auto dstPtr = (uint8_t*)[buf.first contents] + buf.second;
        ::memset(dstPtr, 0, weight_bytes);
        auto srcPtr = (const int8_t*)src;
        for (int g = 0; g < group; g++) {
            for (int o = 0; o < goc; o++) {
                int zo = o / 4, ro = o % 4;
                for (int i = 0; i < gic; i++) {
                    int zi = i / 4, ri = i % 4;
                    for (int h = 0; h < kh; h++) {
                        for (int w = 0; w < kw; w++) {
                            int srcIdx = ((g * goc + o) * gic + i) * kh * kw + h * kw + w;
                            int sv = (int)srcPtr[srcIdx] + 4;
                            int tileBase = (((g * goc_4 + zo) * gic_4 + zi) * kh + h) * kw * 6 + w * 6;
                            dstPtr[tileBase + ro] |= (uint8_t)((sv & 3) << (6 - ri * 2));
                            int hiByte = tileBase + 4 + (ro / 2);
                            int hiShift = (ro % 2 == 0 ? 4 : 0) + (3 - ri);
                            dstPtr[hiByte] |= (uint8_t)(((sv >> 2) & 1) << hiShift);
                        }
                    }
                }
            }
        }
        return weightLow;
    }
    if (subBits == 2) {
        // 2-bit packed: 4 bytes / (4 OC, 4 IC) tile.
        size_t weight_bytes = (size_t)group * goc_4 * gic_4 * kh * kw * 4;
        std::shared_ptr<MNN::Tensor> weightLow(MNN::Tensor::createDevice<int8_t>({(int)weight_bytes}));
        if (!backend->onAcquireBuffer(weightLow.get(), Backend::STATIC)) {
            MNN_ERROR("Memory alloc error!\n");
            return nullptr;
        }
        if (nil == src) {
            return weightLow;
        }
        auto buf = MetalBackend::getBuffer(weightLow.get());
        auto dstPtr = (uint8_t*)[buf.first contents] + buf.second;
        ::memset(dstPtr, 0, weight_bytes);
        auto srcPtr = (const int8_t*)src;
        for (int g = 0; g < group; g++) {
            for (int o = 0; o < goc; o++) {
                int zo = o / 4, ro = o % 4;
                for (int i = 0; i < gic; i++) {
                    int zi = i / 4, ri = i % 4;
                    for (int h = 0; h < kh; h++) {
                        for (int w = 0; w < kw; w++) {
                            int srcIdx = ((g * goc + o) * gic + i) * kh * kw + h * kw + w;
                            int sv = (int)srcPtr[srcIdx] + 2;
                            int tileBase = (((g * goc_4 + zo) * gic_4 + zi) * kh + h) * kw * 4 + w * 4;
                            dstPtr[tileBase + ro] |= (uint8_t)((sv & 3) << (6 - ri * 2));
                        }
                    }
                }
            }
        }
        return weightLow;
    }
#endif
    if (int4Weight) {
        weight_len = UP_DIV(weight_len, 2);
        std::shared_ptr<MNN::Tensor> weightLow(MNN::Tensor::createDevice<int8_t>({weight_len}));
        auto res = backend->onAcquireBuffer(weightLow.get(), Backend::STATIC);
        if (!res) {
            MNN_ERROR("Memory alloc error!\n");
            return nullptr;
        }
        if (nil == src) {
            // Cache hit or allocation for direct decoding into this buffer.
            return weightLow;
        }
        
        auto buf = MetalBackend::getBuffer(weightLow.get());
        auto dstPtr = (uint8_t*)[buf.first contents] + buf.second;
        if (needMemset) {
            ::memset(dstPtr, 0, weight_len);
        }
        bool fastBlit = (group == 1 && kh == 1 && kw == 1 && ic % 2 == 0);
        if (fastBlit && packInt4OnHost(goc, gic) &&
            packInt4Oc4((const int16_t*)src, (int16_t*)dstPtr, goc, gic)) {
            return weightLow;
        }
        
        auto oc_4  = UP_DIV(oc, 4);
        auto ic_4  = UP_DIV(ic, 4);
        // fast int4 reorder
        if (fastBlit) {
            if(srcGpuBuffer == nil) {
                srcGpuBuffer  = [context newDeviceBuffer:UP_DIV(ori_len, 2) access:CPUReadWrite];
                if (!srcGpuBuffer.contents) {
                    return nullptr;
                }
                ::memcpy((void *)srcGpuBuffer.contents, (void *)src, UP_DIV(ori_len, 2));
            }

            MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            [dic setValue:@"uint8_t" forKey:@"IType"];
            [dic setValue:@"uint8_t" forKey:@"OType"];
            option.preprocessorMacros = dic;
            // create const buffer
            int constants[] = {group,
                               goc,
                               goc_4,
                               gic,
                               gic_4,
                               kh,
                               kw};
            auto constBuffer = backend->getConstBuffer(sizeof(constants));
            if (!constBuffer.contents) {
                mValid = false;
                return nullptr;
            }
            ::memcpy(constBuffer.contents, constants, sizeof(constants));
            
            id<MTLComputePipelineState> pipeline;
            bool c4_fast = ic % 4 == 0;
            if(c4_fast) {
                pipeline = backend->makeComputePipelineWithSourceOption(gWeightTrans(), "int4_weight_transform_c4_fast", option);
            } else {
                pipeline = backend->makeComputePipelineWithSourceOption(gWeightTrans(), "int4_weight_transform_fast", option);
            }
            auto command = backend->getCommandBufferForBufferCopy();
            auto encoder = [command computeCommandEncoder];
            if (!pipeline || !encoder) {
#ifdef MNN_EXPERT_STREAMING
                if (backend->buildingStaticWeights()) {
                    backend->failStaticWeights(NO_EXECUTION, "encode GPU int4 weight initialization");
                }
#endif
                mValid = false;
                if (encoder) { [encoder endEncoding]; }
                return nullptr;
            }
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:srcGpuBuffer offset:0 atIndex:0];
            MetalBackend::setTensor(weightLow.get(), encoder, 1);
            [encoder setBuffer:constBuffer offset:0 atIndex:2];
            MTLSize totalThread;
            if(c4_fast) {
                totalThread = MTLSizeMake((NSInteger)goc, (NSInteger)gic_4, (NSInteger)1);
            } else {
                totalThread = MTLSizeMake((NSInteger)goc, (NSInteger)gic, (NSInteger)1);
            }
            auto gl = [context computeBestGroupAndLocal:pipeline threads:totalThread];
            [encoder dispatchThreadgroups:gl.first threadsPerThreadgroup:gl.second];
            [encoder endEncoding];
            // just commit, don‘t wait for not block
            backend->commit();
#ifdef MNN_EXPERT_STREAMING
            if (backend->buildingStaticWeights() && !backend->finishStaticWeightCopy(command)) {
                mValid = false;
                return nullptr;
            }
#endif
        } else {
            auto srcPtr = (int8_t*)src;
            // slow int4 reorder
            int sx = 0;
            auto goc_4  = UP_DIV(goc, 4);
            auto gic_4  = UP_DIV(gic, 4);
            for (int g = 0; g < group; g++) {
                for (int o = 0; o < goc; o++) {
                    auto zo = o / 4, ro = o % 4;
                    for (int i = 0; i < gic; i++) {
                        auto zi = i / 4, ri = i % 4;
                        for (int h = 0; h < kh; h++) {
                            for (int w = 0; w < kw; w++) {
                                // to   [g][o/4][i/4][h][w][16]
                                // from [g][o][i][h][w]
                                int dx = g * goc_4 * gic_4 * kh * kw * 16 + zo * gic_4 * kh * kw * 16 + ro * 4 + zi * kh * kw * 16 + ri + (h * kw + w) * 16;
                                uint8_t s = srcPtr[sx/2];
                                s = (sx % 2) ? (s & 0xf) : (s >> 4);
                                s = (dx % 2) ? s : (s << 4);
                                dstPtr[dx/2] |= s;
                                sx++;
                            }
                        }
                    }
                }
            }
        }
        return weightLow;
    }
#endif
    std::shared_ptr<MNN::Tensor> t(MNN::Tensor::createDevice<float>({weight_len}));
    if (int8Weight || int4Weight) {
        t.reset(MNN::Tensor::createDevice<int8_t>({weight_len}));
    }
    bool res = backend->onAcquireBuffer(t.get(), Backend::STATIC);
    if (!res) {
        return nullptr;
    }
    if (nullptr == src) {
        // No need to compute
        return t;
    }
    auto buffer = MetalBackend::getBuffer(t.get());
    auto dst = (uint8_t*)[buffer.first contents] + buffer.second;
    if (int8Weight) {
        if(needMemset) {
            ::memset(dst, 0, weight_len);
        }
        convertWeightFormat<int8_t, int8_t>(group, oc, ic, kh, kw, (const int8_t*)src, (int8_t *)dst, t.get(), srcGpuBuffer);
    } else if (backend->useFp16InsteadFp32()) {
        if(needMemset) {
            ::memset(dst, 0, weight_len * sizeof(__fp16));
        }
        convertWeightFormat<float, __fp16>(group, oc, ic, kh, kw, (const float*)src, (__fp16 *)dst, t.get(), srcGpuBuffer);
    } else {
        if(needMemset) {
            ::memset(dst, 0, weight_len * sizeof(float));
        }
        convertWeightFormat<float, float>(group, oc, ic, kh, kw, (const float*)src, (float *)dst, t.get(), srcGpuBuffer);
    }

    return t;
}

NSMutableDictionary* conv1x1Macros(bool fp16) {
    const std::string type = fp16 ? "half" : "float";
    auto macros = [NSMutableDictionary dictionaryWithCapacity:0];
    [macros setValue:@(type.c_str()) forKey:@"ftype"];
    [macros setValue:@((type + "2").c_str()) forKey:@"ftype2"];
    [macros setValue:@((type + "4").c_str()) forKey:@"ftype4"];
    [macros setValue:@((type + "2x4").c_str()) forKey:@"ftype2x4"];
    [macros setValue:@((type + "4x4").c_str()) forKey:@"ftype4x4"];
    [macros setValue:@"1" forKey:@"MNN_METAL_FLOAT32_COMPUTER"];
    if (fp16) {
        [macros setValue:@"1" forKey:@"MNN_METAL_FLOAT16_STORAGE"];
    }
    return macros;
}

id<MTLComputePipelineState> loadConv1x1Pipeline(MetalBackend* backend,
    const std::vector<std::string>& keys, const std::string& source, const char* name, NSDictionary* macros) {
    auto rt = backend->runtime();
    auto pipeline = rt->findPipeline(keys);
    if (pipeline == nil) {
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.preprocessorMacros = macros;
        pipeline = backend->makeComputePipelineWithSourceOption(source.c_str(), name, options);
        if (pipeline != nil) {
            rt->insertPipeline(keys, pipeline);
        }
    }
    return pipeline;
}

} // namespace MNN

#endif
