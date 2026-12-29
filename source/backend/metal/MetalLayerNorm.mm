//
//  MetalLayerNorm.mm
//  MNN
//
//  Created by MNN on 2022/06/14.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "backend/metal/MetalLayerNorm.hpp"
#import "backend/metal/MNNMetalContext.h"
#import "backend/metal/MetalBackend.hpp"
#import "LayerNormSimdGroupShader.hpp"
#import "backend/metal/MetalEnv.hpp"
#import "core/TensorUtils.hpp"
#import "core/OpCommonUtils.hpp"

#if MNN_METAL_ENABLED
#if defined(MNN_EXPERT_STREAMING)
#import "MetalRoutePrefetch.hpp"
#endif

namespace MNN {

MetalLayerNorm::MetalLayerNorm(Backend *backend, std::shared_ptr<Resource> res, int prefetchLayer)
    : MetalExecution(backend) {
#ifdef MNN_EXPERT_STREAMING
    mPrefetchLayer = prefetchLayer;
#endif
    auto context = (__bridge MNNMetalContext *)static_cast<MetalBackend *>(backend)->context();

    mShapeBuffer = [context newDeviceBuffer:3 * sizeof(int) + sizeof(float) access:CPUWriteOnly];
    mResource = res;
}

bool MetalLayerNorm::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (nullptr == dst) {
        return true;
    }
#ifdef MNN_EXPERT_STREAMING
    *dst = new MetalLayerNorm(bn, mResource, mPrefetchLayer);
#else
    *dst = new MetalLayerNorm(bn, mResource);
#endif
    MNN_METAL_PROFILE_REGISTER_CLONE(bn, op, *dst);
    return true;
}

std::shared_ptr<MetalLayerNorm::Resource> MetalLayerNorm::makeResource(Backend *backend, const LayerNorm *layernorm) {
    auto metal = static_cast<MetalBackend*>(backend);
    const bool useCache = metal->isStaticWeightCached();
    const int gamma_size = OpCommonUtils::layerNormWeightCount(layernorm, useCache);
    if (gamma_size < 0) {
        return nullptr;
    }
    std::shared_ptr<MetalLayerNorm::Resource> res(new Resource);
    res->mGroup = layernorm->group();
    res->mEps = layernorm->epsilon();
    res->mRMSNorm = layernorm->useRMSNorm();
    int axis_size = 0;
    if (nullptr != layernorm->axis()) {
        axis_size = layernorm->axis()->size();
    }
    res->mAxisSize = axis_size;
    res->mGammaSize = gamma_size;
    if (gamma_size > 0) {
        res->mHasGammaBeta = true;
        res->mGammaBuffer.reset(Tensor::createDevice<uint8_t>({(int)(gamma_size * sizeof(float))}));
        res->mBetaBuffer.reset(Tensor::createDevice<uint8_t>({(int)(gamma_size * sizeof(float))}));
        auto allocRes = backend->onAcquireBuffer(res->mGammaBuffer.get(), Backend::STATIC);
        allocRes = allocRes && backend->onAcquireBuffer(res->mBetaBuffer.get(), Backend::STATIC);
        if (!allocRes) {
            MNN_ERROR("MetalLayerNorm: Alloca gamma and beta buffer error!\n");
            return nullptr;
        }
    }
    const bool cachedStatic = gamma_size > 0 &&
                              metal->isCachedStaticBuffer(res->mGammaBuffer.get()) &&
                              metal->isCachedStaticBuffer(res->mBetaBuffer.get());
    if (gamma_size > 0 && !cachedStatic) {
        if (!layernorm->gamma() || !layernorm->beta() ||
            layernorm->gamma()->size() != gamma_size || layernorm->beta()->size() != gamma_size) {
            MNN_ERROR("Invalid gamma or beta size in MetalLayerNorm.\n");
            return nullptr;
        }
        const float* gamma_data = layernorm->gamma()->data();
        auto gammaPtr = MetalBackend::getBuffer(res->mGammaBuffer.get());
        auto betaPtr = MetalBackend::getBuffer(res->mBetaBuffer.get());
        if (!gammaPtr.first || !gammaPtr.first.contents || !betaPtr.first || !betaPtr.first.contents) {
            MNN_ERROR("MetalLayerNorm: invalid gamma or beta buffer.\n");
            return nullptr;
        }
        memcpy((uint8_t*)gammaPtr.first.contents + gammaPtr.second, (const void *)gamma_data, gamma_size * sizeof(float));

        const float* beta_data = layernorm->beta()->data();
        memcpy((uint8_t*)betaPtr.first.contents + betaPtr.second, (const void *)beta_data, gamma_size * sizeof(float));
    }
    return res;
}

int MetalLayerNorm::rmsSimdGroups(int legacy) const {
    // One row per threadgroup. Prefill has many rows and widening steals
    // occupancy; decode runs a single threadgroup where more simdgroups help.
    if (mOutside > 1) {
        return legacy;
    }
    // Below this the row cannot keep even the legacy lanes busy, and the extra
    // threadgroup barrier costs more than the split saves.
    constexpr int kMinChannelUnit = 128;
    if (mChannelUnit < kMinChannelUnit) {
        return legacy;
    }
    return 8;
}

int MetalLayerNorm::rmsTokensPerGroup() const {
    // Packing several tokens into one threadgroup keeps the per-simdgroup work and the
    // reduction identical while cutting the threadgroup count by the pack width. Only
    // pays with far more tokens than that width, so decode stays one token per group.
    constexpr int kMinOutside = 256;
    if (mOutside < kMinOutside) {
        return 1;
    }
    const int env = MetalEnv::get().lnRowParallel;
    return (env >= 1 && env <= 32) ? env : 1;
}

ErrorCode MetalLayerNorm::onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    mCanOutputFp8 = false;
    mFp8Output = nullptr;
#endif
    auto backend = static_cast<MetalBackend *>(this->backend());
    auto context = (__bridge MNNMetalContext *)backend->context();

    auto input = inputs[0], output = outputs[0];
    auto c4 = TensorUtils::getDescribe(input)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;

    mOutside = 1;
    mInside = 1;
    int rank = input->dimensions();
    const bool channelNCHW = !c4 && rank == 4 && input->length(2) == 1 && input->length(3) == 1 &&
                             mResource->mAxisSize == 1 && mResource->mGammaSize == input->length(1);
    if (c4) {
        mOutside = input->length(0);
        mInside = input->length(1);
    } else if (channelNCHW) {
        mOutside = input->length(0);
        mInside = input->length(1);
    } else if (mResource->mGroup > 1) {
        mOutside = input->length(0) * mResource->mGroup;
        for (int i = 1; i < rank; i++) {
            mInside *= input->length(i);
        }
        mInside /= mResource->mGroup;
    } else {
        for (int i = 0; i < rank - mResource->mAxisSize; ++i) {
            mOutside *= input->length(i);
        }
        for (int i = rank - mResource->mAxisSize; i < rank; ++i) {
            mInside *= input->length(i);
        }
    }

    ((int *)mShapeBuffer.contents)[0]   = mInside;
    ((int *)mShapeBuffer.contents)[1]   = mOutside;
    ((float *)mShapeBuffer.contents)[2] = mResource->mEps;
    ((int *)mShapeBuffer.contents)[3]   = (int)mResource->mHasGammaBeta;

    bool parallel = (mInside > 32) && ((mInside & 3) == 0);
    auto inside = parallel ? mInside/4 : mInside;
    auto rt = (MetalRuntime *)backend->runtime();

    if (c4) {
        mIsNC4HW4 = true;
        mChannelUnit = UP_DIV(mInside, 4);
        if (inputs.size() == 2 && outputs.size() == 2) {
            if(rt->supportSimdGroupReduce()) {
                std::string ftype = "float";
                std::string ftype4 = "float4";
                if (backend->useFp16InsteadFp32()) {
                    ftype = "half";
                    ftype4 = "half4";
                }

                MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
                option.preprocessorMacros = @{
                    @"ftype" : @(ftype.c_str()),
                    @"ftype4" : @(ftype4.c_str()),
                };
                std::vector<std::string> baseKeys = {"layernorm_sg_reduce", ftype};
                if(mResource->mRMSNorm) {
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
                    mCanOutputFp8 = backend->useFp16InsteadFp32() && rt->supportFp8Compute();
#endif
                    const int tokensPerTg = rmsTokensPerGroup();
                    const bool rowParallel = tokensPerTg > 1;
                    const int simds = rowParallel ? tokensPerTg : rmsSimdGroups(2);
                    const char* fname = rowParallel ? "binary_layernorm_c4_rms_row_sg"
                                                    : "binary_layernorm_c4_rms_sg";
                    auto keys = baseKeys;
                    keys.emplace_back(fname);
                    keys.emplace_back(std::to_string(simds));
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        auto rmsOption = [[MTLCompileOptions alloc] init];
                        rmsOption.preprocessorMacros = @{
                            @"ftype" : @(ftype.c_str()),
                            @"ftype4" : @(ftype4.c_str()),
                            @"LN_SIMDS" : @(simds),
                        };
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), fname, rmsOption);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    if (rowParallel) {
                        mThreads = std::make_pair(MTLSizeMake(1, UP_DIV(mOutside, simds), 1), MTLSizeMake(simds * 32, 1, 1));
                    } else {
                        mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(simds * 32, 1, 1));
                    }
                } else {
                    auto keys = baseKeys;
                    keys.emplace_back("binary_layernorm_c4_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "binary_layernorm_c4_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(64, 1, 1));
                }
            } else {
                if(mResource->mRMSNorm) {
                    mPipeline = [context pipelineWithName:@"binary_layernorm_c4_rms" fp16:backend->useFp16InsteadFp32()];
                } else {
                    mPipeline = [context pipelineWithName:@"binary_layernorm_c4" fp16:backend->useFp16InsteadFp32()];
                }
                mThreads = [context computeBestGroupAndLocal:mPipeline threads:MTLSizeMake((NSUInteger)mChannelUnit, (NSUInteger)mOutside, 1)];
            }
        } else if(rt->supportSimdGroupReduce()) {
            std::string ftype = "float";
            std::string ftype4 = "float4";
            if (backend->useFp16InsteadFp32()) {
                ftype = "half";
                ftype4 = "half4";
            }

            MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            option.preprocessorMacros = @{
                @"ftype" : @(ftype.c_str()),
                @"ftype4" : @(ftype4.c_str()),
            };
            std::vector<std::string> baseKeys = {"layernorm_sg_reduce", ftype};
            if(mResource->mRMSNorm) {
                const int tokensPerTg = rmsTokensPerGroup();
                const bool rowParallel = tokensPerTg > 1;
                const int simds = rowParallel ? tokensPerTg : rmsSimdGroups(1);
                const char* fname = rowParallel ? "layernorm_c4_rms_row_sg" : "layernorm_c4_rms_sg";
                auto keys = baseKeys;
                keys.emplace_back(fname);
                keys.emplace_back(std::to_string(simds));
                auto pipeline = rt->findPipeline(keys);
                if (nil == pipeline) {
                    auto rmsOption = [[MTLCompileOptions alloc] init];
                    rmsOption.preprocessorMacros = @{
                        @"ftype" : @(ftype.c_str()),
                        @"ftype4" : @(ftype4.c_str()),
                        @"LN_SIMDS" : @(simds),
                    };
                    pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), fname, rmsOption);
                    rt->insertPipeline(keys, pipeline);
                }
                mPipeline = pipeline;
                if (rowParallel) {
                    mThreads = std::make_pair(MTLSizeMake(1, UP_DIV(mOutside, simds), 1), MTLSizeMake(simds * 32, 1, 1));
                } else {
                    mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(simds * 32, 1, 1));
                }
            } else {
                auto keys = baseKeys;
                keys.emplace_back("layernorm_c4_sg");
                auto pipeline = rt->findPipeline(keys);
                if (nil == pipeline) {
                    pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_c4_sg", option);
                    rt->insertPipeline(keys, pipeline);
                }
                mPipeline = pipeline;
                mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(32, 1, 1));
            }
        } else {
            if(mResource->mRMSNorm) {
                mPipeline = [context pipelineWithName:@"layernorm_c4_rms" fp16:backend->useFp16InsteadFp32()];
            } else {
                mPipeline = [context pipelineWithName:@"layernorm_c4" fp16:backend->useFp16InsteadFp32()];
            }
            mThreads = [context computeBestGroupAndLocal:mPipeline threads:MTLSizeMake((NSUInteger)mChannelUnit, (NSUInteger)mOutside, 1)];
        }
    } else {
        mIsNC4HW4 = false;
        mIsBinaryNCHW = inputs.size() == 2 && outputs.size() == 2 && channelNCHW;
        if(rt->supportSimdGroupReduce()) {
            // basic marco info
            std::string ftype = "float";
            std::string ftype4 = "float4";
            if (backend->useFp16InsteadFp32()) {
                ftype = "half";
                ftype4 = "half4";
            }

            MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
            auto dic = [NSMutableDictionary dictionaryWithCapacity:0];
            option.preprocessorMacros = @{
                @"ftype" : @(ftype.c_str()),
                @"ftype4" : @(ftype4.c_str()),
            };
            std::vector<std::string> baseKeys = {"layernorm_sg_reduce", ftype};
            if (mIsBinaryNCHW) {
                auto keys = baseKeys;
                if (mResource->mRMSNorm) {
                    keys.emplace_back("binary_layernorm_x4_rms_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "binary_layernorm_x4_rms_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                } else {
                    keys.emplace_back("binary_layernorm_x4_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "binary_layernorm_x4_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                }
                mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(64, 1, 1));
            } else if(mResource->mRMSNorm) {
                // One threadgroup covers all inside dims. Taken at small outside
                // only while the x4 grid can't fill the GPU; past that, the
                // single-simdgroup in_all form serializes.
                const int mInsideSg = (mInside + 3) / 4;  // grid width for x4_rms_sg
                const bool smallXforInAll = (mInsideSg * mOutside) <= 32;
                if(mOutside / 512.0 * mInside / 512.0 > 1.0 ||
                   (mOutside <= 4 && mInside > 128 && smallXforInAll)) {
                    auto keys = baseKeys;
                    keys.emplace_back("layernorm_in_all_rms_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_in_all_rms_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(32, 1, 1));
                } else if(parallel) {
                    if(inside >= 16 && inside * mOutside >= 2048) {
                        auto keys = baseKeys;
                        keys.emplace_back("layernorm_x16_rms_sg");
                        auto pipeline = rt->findPipeline(keys);
                        if (nil == pipeline) {
                            pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_x16_rms_sg", option);
                            rt->insertPipeline(keys, pipeline);
                        }
                        mPipeline = pipeline;
                        mThreads = std::make_pair(MTLSizeMake(UP_DIV(inside, 4), mOutside, 1), MTLSizeMake(32, 1, 1));
                    } else {
                        auto keys = baseKeys;
                        keys.emplace_back("layernorm_x4_rms_sg");
                        auto pipeline = rt->findPipeline(keys);
                        if (nil == pipeline) {
                            pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_x4_rms_sg", option);
                            rt->insertPipeline(keys, pipeline);
                        }
                        mPipeline = pipeline;
                        mThreads = std::make_pair(MTLSizeMake(inside, mOutside, 1), MTLSizeMake(32, 1, 1));
                    }
                } else {
                    auto keys = baseKeys;
                    keys.emplace_back("layernorm_x1_rms_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_x1_rms_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(inside, mOutside, 1), MTLSizeMake(32, 1, 1));
                }
            } else {
                if(mOutside / 512.0 * mInside / 512.0 > 1.0) {
                    auto keys = baseKeys;
                    keys.emplace_back("layernorm_in_all_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_in_all_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(1, mOutside, 1), MTLSizeMake(32, 1, 1));
                } else if(parallel) {
                    auto keys = baseKeys;
                    keys.emplace_back("layernorm_x4_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_x4_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(inside, mOutside, 1), MTLSizeMake(32, 1, 1));
                } else {
                    auto keys = baseKeys;
                    keys.emplace_back("layernorm_x1_sg");
                    auto pipeline = rt->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), "layernorm_x1_sg", option);
                        rt->insertPipeline(keys, pipeline);
                    }
                    mPipeline = pipeline;
                    mThreads = std::make_pair(MTLSizeMake(inside, mOutside, 1), MTLSizeMake(32, 1, 1));
                }
            }
        } else {
            if (mIsBinaryNCHW) {
                return NOT_SUPPORT;
            }
            if(mResource->mRMSNorm){
                mPipeline = [context pipelineWithName:parallel ? @"layernorm_x4_rms" : @"layernorm_x1_rms" fp16:backend->useFp16InsteadFp32()];
            }else{
                mPipeline = [context pipelineWithName:parallel ? @"layernorm_x4" : @"layernorm_x1" fp16:backend->useFp16InsteadFp32()];
            }
            mThreads = [context computeBestGroupAndLocal:mPipeline threads:MTLSizeMake((NSUInteger)inside, (NSUInteger)mOutside, 1)];
        }
    }

#if defined(MNN_EXPERT_STREAMING)
    if (WeightStreamingPolicy::fromBackend(backend) != nullptr && mPrefetchLayer >= 0 &&
        inputs.size() == 2 && outputs.size() == 2 && (mIsNC4HW4 || mIsBinaryNCHW) &&
        mOutside == 1 && mPipeline != nil && mResource->mHasGammaBeta) {
        auto& hub = backend->routePrefetchHub();
        if (auto* spec = hub.matchHidden(mPrefetchLayer, mInside)) {
            spec->lnPipe = mPipeline;
            spec->lnShape = mShapeBuffer;
            auto gBuf = MetalBackend::getBuffer(mResource->mGammaBuffer.get());
            auto bBuf = MetalBackend::getBuffer(mResource->mBetaBuffer.get());
            spec->lnGamma = gBuf.first;
            spec->lnGammaOff = (NSUInteger)gBuf.second;
            spec->lnBeta = bBuf.first;
            spec->lnBetaOff = (NSUInteger)bBuf.second;
            spec->lnGrid = mThreads.first;
            spec->lnThreads = mThreads.second;
        }
    }
#endif
    return NO_ERROR;
}

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
bool MetalLayerNorm::useFp8Output(const Tensor* output, int area, int packedK) {
#ifndef MNN_METAL_FP8_SDK_AVAILABLE
    return false;
#else
    if (!mCanOutputFp8 || output == nullptr || area < 64 || area != mOutside ||
        mInside % 4 != 0 || packedK != ROUND_UP(mInside, 128) ||
        output->elementSize() < (int64_t)area * packedK) {
        return false;
    }
    if (@available(macOS 27.0, iOS 27.0, *)) {
        auto backend = static_cast<MetalBackend*>(this->backend());
        auto rt = backend->runtime();
        const bool rowParallel = rmsTokensPerGroup() > 1;
        auto context = (__bridge MNNMetalContext*)backend->context();
        const int quads = mInside / 4;
        const int quadsPerLane = UP_DIV(quads, 32);
        // Eight half4 residuals occupy at most sixteen 32-bit registers per lane.
        constexpr int maxSavedQuadsPerLane = 8;
        const bool retainResidual = rowParallel && quads % 32 == 0 && quadsPerLane <= maxSavedQuadsPerLane;
        // A full group can transpose partial sums without masking lanes at either barrier.
        const bool transpose = rowParallel && MetalEnv::get().lnAutoRows &&
                               area % 16 == 0 && quadsPerLane >= 2 * maxSavedQuadsPerLane &&
                               context.device.maxThreadgroupMemoryLength >= 16 * (32 * 16 + 4);
        const int simds = transpose ? 16 : (rowParallel ? rmsTokensPerGroup() : rmsSimdGroups(2));
        const char* name = rowParallel ? "binary_layernorm_c4_rms_row_fp8_sg" : "binary_layernorm_c4_rms_fp8_sg";
        std::vector<std::string> keys = {"layernorm_sg_reduce", "half", name, std::to_string(simds),
                                         transpose ? "LN_FP8_TRANSPOSE" : "LN_FP8_OUTPUT"};
        const int residualQuads = retainResidual ? quads : 0;
        if (residualQuads) {
            keys.emplace_back("LN_FP8_RESIDUAL_QUADS_" + std::to_string(residualQuads));
        }
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline && !rt->pipelineCompileFailed(keys)) {
            auto option = [[MTLCompileOptions alloc] init];
            option.languageVersion = MTLLanguageVersion4_1;
            option.preprocessorMacros = @{
                @"ftype" : @"half", @"ftype4" : @"half4", @"LN_SIMDS" : @(simds), @"LN_FP8_OUTPUT" : @1,
                @"LN_FP8_TRANSPOSE" : @(transpose ? 1 : 0),
                @"LN_FP8_RESIDUAL_QUADS" : @(residualQuads),
            };
            pipeline = backend->makeComputePipelineWithSourceOption(gLayerNormSgReduce(), name, option, true);
            rt->insertPipeline(keys, pipeline);
        }
        if (nil == pipeline || pipeline.maxTotalThreadsPerThreadgroup < simds * 32 ||
            pipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength) {
            return false;
        }
        mPipeline = pipeline;
        mFp8Output = output;
        if (transpose) {
            mThreads = std::make_pair(MTLSizeMake(1, area / simds, 1), MTLSizeMake(simds * 32, 1, 1));
        }
        return true;
    }
    return false;
#endif
}

#endif
void MetalLayerNorm::onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, id<MTLComputeCommandEncoder> encoder) {

    auto backend = static_cast<MetalBackend *>(this->backend());
    auto context = (__bridge MNNMetalContext *)backend->context();
    auto input = inputs[0], output = outputs[0];

    if (mPipeline == nil) {
        MNN_ERROR("MetalLayerNorm: mPipeline is nil!\n");
        return;
    }

    [encoder setComputePipelineState:mPipeline];
    if (inputs.size() == 2 && outputs.size() == 2 && (mIsNC4HW4 || mIsBinaryNCHW)) {
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(inputs[1], encoder, 1);
        MetalBackend::setTensor(outputs[0], encoder, 2);
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
        MetalBackend::setTensor(mFp8Output ? mFp8Output : outputs[1], encoder, 3);
#else
        MetalBackend::setTensor(outputs[1], encoder, 3);
#endif
        [encoder setBuffer:mShapeBuffer offset:0 atIndex:4];
        if (!mResource->mHasGammaBeta) {
            MetalBackend::setTensor(inputs[0], encoder, 5);
            MetalBackend::setTensor(inputs[0], encoder, 6);
        } else {
            MetalBackend::setTensor(mResource->mGammaBuffer.get(), encoder, 5);
            MetalBackend::setTensor(mResource->mBetaBuffer.get(), encoder, 6);
        }
    } else {
        MetalBackend::setTensor(input, encoder, 0);
        MetalBackend::setTensor(output, encoder, 1);
        [encoder setBuffer:mShapeBuffer offset:0 atIndex:2];
        if (!mResource->mHasGammaBeta) {
            // Set fake buffer to avoid validate
            MetalBackend::setTensor(input, encoder, 3);
            MetalBackend::setTensor(input, encoder, 4);
        } else {
            MetalBackend::setTensor(mResource->mGammaBuffer.get(), encoder, 3);
            MetalBackend::setTensor(mResource->mBetaBuffer.get(), encoder, 4);
        }
    }
    [encoder dispatchThreadgroups:mThreads.first threadsPerThreadgroup:mThreads.second];
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    if (mFp8Output) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
#endif
    MNN_PRINT_ENCODER(context, encoder);
}

class MetalLayerNormCreator : public MetalBackend::Creator {
public:
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const MNN::Op *op, Backend *backend,
                                const std::vector<Tensor *> &outputs) const {
        if (inputs.empty() || outputs.empty()) {
            return nullptr;
        }
        const bool c4 = op->defaultDimentionFormat() == MNN_DATA_FORMAT_NC4HW4 ||
                        TensorUtils::getDescribe(inputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
        if (c4 && (inputs[0]->dimensions() < 2 ||
                   (inputs[0]->length(1) > 0 && inputs[0]->length(1) % 4 != 0))) {
            return nullptr;
        }
        auto res = MetalLayerNorm::makeResource(backend, op->main_as_LayerNorm());
        if (nullptr == res) {
            return nullptr;
        }
#if defined(MNN_EXPERT_STREAMING)
        const int layer = metalPrefetchParseLayer(op->name() ? op->name()->c_str() : nullptr);
        return new MetalLayerNorm(backend, res, layer);
#else
        return new MetalLayerNorm(backend, res);
#endif
    }
};
REGISTER_METAL_OP_CREATOR(MetalLayerNormCreator, OpType_LayerNorm);
} // namespace MNN
#endif /* MNN_METAL_ENABLED */
