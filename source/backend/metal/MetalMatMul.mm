//
//  MetalMatMul.mm
//  MNN
//
//  Created by MNN on 2019/01/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "backend/metal/MetalMatMul.hpp"
#import "backend/metal/MNNMetalContext.h"
#import "core/Macro.h"
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
#include "MetalShaderSource.hpp"
#endif

#if MNN_METAL_ENABLED
namespace MNN {
struct matP {
    int size[4];
    int stride[4];
};
MetalMatMul::MetalMatMul(Backend* backend) : MetalExecution(backend) {
    mConstBuffer = static_cast<MetalBackend*>(backend)->getConstBuffer(sizeof(matP));
}

MetalMatMul::MetalMatMul(Backend* backend, const MatMul* matmul, bool withBias) : MetalMatMul(backend) {
    mTransposeA = matmul->transposeA();
    mTransposeB = matmul->transposeB();
    auto mkbn = static_cast<MetalBackend*>(backend);
    auto context = (__bridge MNNMetalContext*)mkbn->context();
    if (withBias) {
        mPipeline = [context pipelineWithName:@"matmul_bias" fp16:mkbn->useFp16InsteadFp32()];
    } else {
        mPipeline = [context pipelineWithName:@"matmul" fp16:mkbn->useFp16InsteadFp32()];
    }
}
MetalMatMul::~MetalMatMul() {
    auto mkbn = static_cast<MetalBackend*>(backend());
    mkbn->returnConstBuffer(mConstBuffer);
}

ErrorCode MetalMatMul::onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    invalidateReplay();
    Tensor* C = outputs[0];
    auto w0 = inputs[0]->length(1);
    auto h0 = inputs[0]->length(0);
    auto e = C->length(0);
    auto h = C->length(1);
    auto l = w0;
    if (mTransposeA) {
        l = h0;
    }
    matP buffer = {};
    buffer.size[0] = h;
    buffer.size[1] = e;
    buffer.size[2] = l;
    if (mTransposeA) {
        buffer.stride[0] = 1;
        buffer.stride[1] = e;
    } else {
        buffer.stride[0] = l;
        buffer.stride[1] = 1;
    }
    if (mTransposeB) {
        buffer.stride[2] = l;
        buffer.stride[3] = 1;
    } else {
        buffer.stride[2] = 1;
        buffer.stride[3] = h;
    }

    ::memcpy(mConstBuffer.contents, &buffer, sizeof(matP));
    auto backend = static_cast<MetalBackend*>(this->backend());
    auto context = (__bridge MNNMetalContext*)static_cast<MetalBackend*>(backend)->context();
    mThreads = [context computeBestGroupAndLocal:mPipeline threads:MTLSizeMake(h, e, 1)];
    return NO_ERROR;
}

void MetalMatMul::onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                           id<MTLComputeCommandEncoder> encoder) {
    auto input0 = inputs[0], input1 = inputs[1], output = outputs[0];
    Tensor* C = outputs[0];
    auto e = C->length(0);
    auto h = C->length(1);

    if (inputs.size() > 2) {
        [encoder setComputePipelineState:mPipeline];
        MetalBackend::setTensor(input0, encoder, 0);
        MetalBackend::setTensor(input1, encoder, 1);
        MetalBackend::setTensor(inputs[2], encoder, 2);
        MetalBackend::setTensor(output, encoder, 3);
        [encoder setBuffer:mConstBuffer offset:0 atIndex:4];
    } else {
        [encoder setComputePipelineState:mPipeline];
        MetalBackend::setTensor(input0, encoder, 0);
        MetalBackend::setTensor(input1, encoder, 1);
        MetalBackend::setTensor(output, encoder, 2);
        [encoder setBuffer:mConstBuffer offset:0 atIndex:3];
    }
    [encoder dispatchThreadgroups:mThreads.first threadsPerThreadgroup:mThreads.second];
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
static inline MNN_METAL_FP8_SHADER(gMetalMatMul, R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct matmul_constants {
    int m, n, k;
};
kernel void matmul_fp8(device uchar* input [[buffer(0)]],
                      device uchar* weight [[buffer(1)]],
                      device float* output [[buffer(2)]],
                      constant matmul_constants& p [[buffer(3)]],
                      uint2 tgid [[threadgroup_position_in_grid]]) {
    auto a = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>(p.k, p.m), array<int, 2>{1, p.k});
    auto b = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(p.k, p.n), array<int, 2>{1, p.k});
    auto at = a.slice<dynamic_extent, TILE_M>(0, int(tgid.y) * TILE_M);
    auto bt = b.slice<dynamic_extent, TILE_N>(0, int(tgid.x) * TILE_N);
    constexpr auto desc = matmul2d_descriptor(TILE_M, TILE_N, int(dynamic_extent), false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SIMD_GROUPS>> op;
    auto c = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        output, dextents<int32_t, 2>(p.n, p.m), array<int, 2>{1, p.n});
    auto ct = c.slice<TILE_N, TILE_M>(int(tgid.x) * TILE_N, int(tgid.y) * TILE_M);
    op.run(at, bt, ct);
}
)metal");
#endif

ErrorCode MetalMatMul::onResizeGemm(const Tensor* input, const Tensor* weight, const Tensor* output,
                                    int m, int n, int k, int tileM) {
#ifdef MNN_METAL_FP8_SDK_AVAILABLE
    invalidateReplay();
    auto metal = static_cast<MetalBackend*>(backend());
    auto runtime = metal->runtime();
    constexpr int tileN = 64;
    constexpr int simdgroups = 4;
    if (!runtime->supportFp8Compute() || !input || !weight || !output || !weight->deviceId() ||
        input == output || weight == output || m <= 0 || n <= 0 || k <= 0 ||
        (tileM != 16 && tileM != 32 && tileM != 64 && tileM != 128) ||
        m % tileM != 0 || n % tileN != 0 || k % 128 != 0) {
        return NOT_SUPPORT;
    }
    const auto base = MetalBackend::getBuffer(weight).second;
    const size_t offset = ROUND_UP(size_t(base), 128) - base;
    if (metal->getTensorSizeInBytes(input) < size_t(m) * k ||
        metal->getTensorSizeInBytes(weight) < offset + size_t(n) * k ||
        metal->getTensorSizeInBytes(output) < size_t(m) * n * sizeof(float)) {
        return NOT_SUPPORT;
    }
    std::vector<std::string> keys = {"matmul_fp8", std::to_string(tileM)};
    mPipeline = runtime->findPipeline(keys);
    if (mPipeline == nil && !runtime->pipelineCompileFailed(keys)) {
        MTLCompileOptions* options = [MTLCompileOptions new];
        setFp8LanguageVersion(options);
        options.mathMode = MTLMathModeSafe;
        options.preprocessorMacros = @{@"TILE_M" : @(tileM), @"TILE_N" : @(tileN), @"SIMD_GROUPS" : @(simdgroups)};
        mPipeline = metal->makeComputePipelineWithSourceOption(gMetalMatMul(), "matmul_fp8", options);
        runtime->insertPipeline(keys, mPipeline);
    }
    if (mPipeline == nil || mPipeline.threadExecutionWidth != 32 ||
        mPipeline.maxTotalThreadsPerThreadgroup < NSUInteger(simdgroups * 32)) {
        return NOT_SUPPORT;
    }
    mGemmInput = input;
    mGemmWeight = weight;
    mGemmOutput = output;
    mWeightOffset = offset;
    const int params[] = {m, n, k};
    ::memcpy(mConstBuffer.contents, params, sizeof(params));
    mThreads = {MTLSizeMake(n / tileN, m / tileM, 1), MTLSizeMake(simdgroups * 32, 1, 1)};
    return NO_ERROR;
#else
    return NOT_SUPPORT;
#endif
}

void MetalMatMul::onEncodeGemm(id<MTLComputeCommandEncoder> encoder) const {
    [encoder setComputePipelineState:mPipeline];
    MetalBackend::setTensor(mGemmInput, encoder, 0);
    MetalBackend::setTensor(mGemmWeight, encoder, 1, mWeightOffset);
    MetalBackend::setTensor(mGemmOutput, encoder, 2);
    [encoder setBuffer:mConstBuffer offset:0 atIndex:3];
    [encoder dispatchThreadgroups:mThreads.first threadsPerThreadgroup:mThreads.second];
}
#endif

class MetalMatMulCreator : public MetalBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const MNN::Op* op, Backend* backend,
                                const std::vector<Tensor*>& outputs) const override {
        if (inputs.size() < 2) {
            MNN_PRINT("metal not support matmul inpt size less than 2\n");
            return nullptr;
        }
        return new MetalMatMul(backend, op->main_as_MatMul(), inputs.size() > 2);
    }
};
REGISTER_METAL_OP_CREATOR(MetalMatMulCreator, OpType_MatMul);
} // namespace MNN
#endif /* MNN_METAL_ENABLED */
