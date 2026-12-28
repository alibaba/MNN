//
//  MetalHyperConnection.mm
//  MNN
//
//  Created by MNN on 2026/12/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MetalExecution.hpp"
#import "backend/metal/MetalHyperConnectionShader.hpp"
#import "core/AttentionCommon.hpp"
#import "core/Macro.h"

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

namespace MNN {

class MetalHyperConnection : public MetalExecution {
public:
    MetalHyperConnection(Backend* backend, const HyperConnectionConfig& config)
        : MetalExecution(backend), mPhase(config.phase) {
        mParams.streams = config.streams;
        mParams.hidden = config.hiddenSize;
        mParams.rank = config.rank;
        mParams.epsilon = config.epsilon;
        mParams.hasInject = config.hasInject;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        invalidateReplay();
        auto mtbn = static_cast<MetalBackend*>(backend());
        auto rt = mtbn->runtime();
        mParams.tokens = inputs[0]->length(0) * inputs[0]->length(1);
        const bool simdReduce = mPhase == 0 && rt->supportSimdGroupReduce();
        mThreads = 32;
        if (simdReduce) {
            const bool smallGrid = mParams.tokens * mParams.streams <= 32;
            if (mParams.hidden >= 1024) {
                mThreads = smallGrid ? 256 : 128;
            } else if (mParams.hidden >= 512) {
                mThreads = smallGrid ? 128 : 64;
            } else if (smallGrid && mParams.hidden >= 256) {
                mThreads = 64;
            }
        }
        const char* kernels[] = {"hyper_connection_norm", "hyper_connection_prepare",
                                 "hyper_connection_mix", "hyper_connection_combine"};
        const char* kernel = kernels[mPhase];
        const std::string ftype = mtbn->useFp16InsteadFp32() ? "half" : "float";
        const std::string ftype4 = ftype + "4";
        const std::string packedFtype4 = "packed_" + ftype4;
        const std::vector<std::string> keys = {kernel, ftype, std::to_string(mThreads), simdReduce ? "simd" : "shared"};
        mPipeline = rt->findPipeline(keys);
        if (mPipeline == nil) {
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            NSMutableDictionary* macros =
                [@{@"ftype": @(ftype.c_str()), @"ftype4": @(ftype4.c_str()),
                   @"packed_ftype4": @(packedFtype4.c_str()), @"HC_NORM_THREADS": @(mThreads)} mutableCopy];
            if (simdReduce) {
                macros[@"HAS_SIMD_GROUP_REDUCE"] = @1;
            }
            options.preprocessorMacros = macros;
            mPipeline = mtbn->makeComputePipelineWithSourceOption(gHyperConnection, kernel, options);
            if (mPipeline == nil) {
                return NOT_SUPPORT;
            }
            rt->insertPipeline(keys, mPipeline);
        }
        if (mPipeline.maxTotalThreadsPerThreadgroup < mThreads) {
            return NOT_SUPPORT;
        }
        mConst = mtbn->getConstBuffer(sizeof(Params));
        if (mConst == nil) {
            return OUT_OF_MEMORY;
        }
        memcpy(mConst.contents, &mParams, sizeof(Params));
        if (mPhase == 0) {
            mGroups = MTLSizeMake(mParams.streams, mParams.tokens, 1);
        } else {
            int width = (mParams.hidden - 1) / 4 + 1;
            if (mPhase == 1) {
                width = mParams.rank + mParams.hasInject * mParams.streams;
            }
            if (mPhase == 3) {
                width *= mParams.streams;
            }
            mGroups = MTLSizeMake((width - 1) / mThreads + 1, mParams.tokens, 1);
        }
        return NO_ERROR;
    }

    void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                  id<MTLComputeCommandEncoder> encoder) override {
        [encoder setComputePipelineState:mPipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        if (mPhase == 0 || mPhase == 2 || mPhase == 3) {
            MetalBackend::setTensor(inputs[1], encoder, 1);
        }
        if (mPhase == 3) {
            MetalBackend::setTensor(inputs[2], encoder, 2);
            MetalBackend::setTensor(outputs[0], encoder, 3);
        } else {
            MetalBackend::setTensor(outputs[0], encoder, 2);
            if (mPhase == 1) {
                MetalBackend::setTensor(outputs[mParams.hasInject ? 1 : 0], encoder, 3);
            }
        }
        [encoder setBuffer:mConst offset:0 atIndex:4];
        [encoder dispatchThreadgroups:mGroups threadsPerThreadgroup:MTLSizeMake(mThreads, 1, 1)];
    }

private:
    struct Params {
        int streams = 0;
        int hidden = 0;
        int rank = 0;
        int tokens = 0;
        float epsilon = 0.0f;
        int hasInject = 0;
    } mParams;
    static_assert(sizeof(Params) == 6 * sizeof(int), "HyperConnection parameter layout");
    int mPhase = 0;
    NSUInteger mThreads = 32;
    id<MTLComputePipelineState> mPipeline = nil;
    id<MTLBuffer> mConst = nil;
    MTLSize mGroups = {};
};

class MetalHyperConnectionCreator : public MetalBackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const Op* op, Backend* backend,
                        const std::vector<Tensor*>& outputs) const override {
        HyperConnectionConfig config;
        if (!validateHyperConnection(op, inputs, outputs, &config)) {
            return nullptr;
        }
        return new MetalHyperConnection(backend, config);
    }
};
REGISTER_METAL_OP_TRANSFORMER_CREATOR(MetalHyperConnectionCreator, OpType_HyperConnection);

}
#else
namespace MNN {
void ___MetalHyperConnectionCreator__OpType_HyperConnection__() {}
}
#endif
#endif
