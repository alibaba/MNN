//
//  MetalGatedRMSNorm.mm
//  MNN
//
//  Metal execution for OpType_GatedRMSNorm: out = RMSNorm(x) * silu(z).
//
//  The exporter emits this op directly, so the backend runs one execution instead
//  of matching a Raster/Cast/RMSNorm/SILU/MUL/Raster chain at runtime.
//
//  The kernel (MetalGatedNormShader.hpp) mirrors layernorm_c4_rms_sg's RMS
//  reduction line for line, which is what makes the result bit-identical to the
//  unfused chain in fp32 builds. Do not "optimize" the grid or the reduction
//  order — see skills/metal-optimize/kernel-dev-and-optimize.md §2.4.4.
//
//  Layout: x is NC4HW4 [outside, inside] with the head folded into the batch axis
//  (outside = z_batch * heads); z and the output are NC4HW4
//  [z_batch, heads*inside]. Indexing z and out at (head*CU + c)*z_batch + b
//  absorbs the two C4 repacks that bracket the chain (they are exact inverses).
//  Decode is the z_batch == 1 case, where that folds back to a contiguous index.
//

#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MetalExecution.hpp"
#import "backend/metal/MetalGatedNormShader.hpp"
#import "MNN_generated.h"
#import "core/TensorUtils.hpp"
#import "core/OpCommonUtils.hpp"
#import "core/Macro.h"

#if MNN_METAL_ENABLED
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

namespace MNN {
#ifdef MNN_GATED_RMS_NORM

class MetalGatedRMSNorm : public MetalExecution {
public:
    struct Resource {
        std::shared_ptr<Tensor> mGamma;
        std::shared_ptr<Tensor> mBeta;
        float mEps = 0.f;
        int mGammaSize = 0;
    };

    MetalGatedRMSNorm(Backend *backend, std::shared_ptr<Resource> res)
        : MetalExecution(backend), mResource(res) {}
    virtual ~MetalGatedRMSNorm() = default;

    virtual bool onClone(Backend *bn, const Op *op, Execution **dst) override {
        if (nullptr == dst) {
            return true;
        }
        *dst = new MetalGatedRMSNorm(bn, mResource);
        return true;
    }

    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs,
                               const std::vector<Tensor *> &outputs) override {
        auto mtbn = static_cast<MetalBackend *>(backend());
        auto rt   = (MetalRuntime *)mtbn->runtime();
        auto x    = inputs[0];
        mOutside  = x->length(0);
        mInside   = x->length(1);
        mZBatch   = inputs[1]->length(0);
        if (mOutside <= 0 || mInside <= 0 || (mInside % 4) != 0) {
            return NOT_SUPPORT;
        }
        if (mZBatch <= 0 || (mOutside % mZBatch) != 0) {
            return NOT_SUPPORT;
        }
        if (mResource->mGammaSize != mInside) {
            return NOT_SUPPORT;
        }

        const bool fp16   = mtbn->useFp16InsteadFp32();
        std::string ftype  = fp16 ? "half" : "float";
        std::string ftype4 = fp16 ? "half4" : "float4";
        // Two simdgroups per TG, each handling an independent head (h = gid.y
        // * SGS_PER_TG + sgitg). The RMS reduction stays inside a single
        // simdgroup (simd_sum only), so the per-head reduction order is
        // unchanged and the fp32 result remains bit-identical to the unfused
        // chain — only the threadgroup occupancy improves.
        const int sgsPerTG = 2;

        std::vector<std::string> keys = {"linear_attn_gated_norm", ftype,
                                         "sgs" + std::to_string(sgsPerTG)};
        auto pipeline = rt->findPipeline(keys);
        if (nil == pipeline) {
            MTLCompileOptions *option = [[MTLCompileOptions alloc] init];
            option.preprocessorMacros = @{
                @"ftype" : @(ftype.c_str()),
                @"ftype4" : @(ftype4.c_str()),
                @"SGS_PER_TG" : @(std::to_string(sgsPerTG).c_str()),
            };
            pipeline = mtbn->makeComputePipelineWithSourceOption(gLinearAttnGatedNorm(),
                                                                 "linear_attn_gated_norm", option);
            if (nil == pipeline) {
                return NOT_SUPPORT;
            }
            rt->insertPipeline(keys, pipeline);
        }
        if (pipeline.maxTotalThreadsPerThreadgroup < (NSUInteger)(sgsPerTG * 32)) {
            return NOT_SUPPORT;
        }
        mPipeline = pipeline;

        mParam     = mtbn->getConstBuffer(5 * sizeof(int));
        auto param = (int *)mParam.contents;
        param[0]   = mInside;
        param[1]   = mOutside;
        ((float *)param)[2] = mResource->mEps;
        param[3]   = 1; // gamma/beta are required, see the creator
        param[4]   = mZBatch;

        mThreads = std::make_pair(MTLSizeMake(1, UP_DIV(mOutside, sgsPerTG), 1),
                                  MTLSizeMake(sgsPerTG * 32, 1, 1));
        return NO_ERROR;
    }

    virtual void onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                          id<MTLComputeCommandEncoder> encoder) override {
        [encoder setComputePipelineState:mPipeline];
        MetalBackend::setTensor(inputs[0], encoder, 0);   // x, [outside, inside]
        MetalBackend::setTensor(inputs[1], encoder, 1);   // z, [1, outside*inside]
        MetalBackend::setTensor(outputs[0], encoder, 2);
        [encoder setBuffer:mParam offset:0 atIndex:3];
        MetalBackend::setTensor(mResource->mGamma.get(), encoder, 4);
        MetalBackend::setTensor(mResource->mBeta.get(), encoder, 5);
        [encoder dispatchThreadgroups:mThreads.first threadsPerThreadgroup:mThreads.second];
    }

private:
    std::shared_ptr<Resource> mResource;
    id<MTLComputePipelineState> mPipeline = nil;
    id<MTLBuffer> mParam = nil;
    std::pair<MTLSize, MTLSize> mThreads;
    int mOutside = 0;
    int mInside  = 0;
    int mZBatch  = 1;
};

class MetalGatedRMSNormCreator : public MetalBackend::Creator {
public:
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const MNN::Op *op, Backend *backend,
                                const std::vector<Tensor *> &outputs) const override {
        auto mtbn = static_cast<MetalBackend *>(backend);
        auto rt   = (MetalRuntime *)mtbn->runtime();
        // Same predicate the geometry gate uses: if it fails there the op was
        // already decomposed, so reaching here with a false means the two drifted.
        if (!OpCommonUtils::gatedRMSNormFusable(op, inputs, outputs, rt->supportSimdGroupReduce())) {
            return nullptr;
        }
        auto param = op->main_as_LayerNorm();
        const bool useCachedMmap = mtbn->getRuntime()->hint().useCachedMmap > 1;
        const int gammaSize = OpCommonUtils::layerNormWeightCount(param, useCachedMmap);
        if (gammaSize <= 0) {
            return nullptr;
        }
        const bool inlineGammaBeta = (param->gamma() != nullptr && param->beta() != nullptr &&
                                      (int)param->gamma()->size() == gammaSize &&
                                      (int)param->beta()->size() == gammaSize);
        if (!inlineGammaBeta && !useCachedMmap) {
            return nullptr;
        }

        auto res = std::make_shared<MetalGatedRMSNorm::Resource>();
        res->mEps       = param->epsilon();
        res->mGammaSize = gammaSize;
        res->mGamma.reset(Tensor::createDevice<uint8_t>({(int)(gammaSize * sizeof(float))}));
        res->mBeta.reset(Tensor::createDevice<uint8_t>({(int)(gammaSize * sizeof(float))}));
        if (!backend->onAcquireBuffer(res->mGamma.get(), Backend::STATIC) ||
            !backend->onAcquireBuffer(res->mBeta.get(), Backend::STATIC)) {
            MNN_ERROR("MetalGatedRMSNorm: failed to allocate gamma/beta\n");
            return nullptr;
        }
        const bool useCache = mtbn->isCachedStaticBuffer(res->mGamma.get()) &&
                              mtbn->isCachedStaticBuffer(res->mBeta.get());
        if (!useCache) {
            if (!inlineGammaBeta) {
                return nullptr;
            }
            auto gammaPtr = MetalBackend::getBuffer(res->mGamma.get());
            auto betaPtr = MetalBackend::getBuffer(res->mBeta.get());
            if (!gammaPtr.first || !gammaPtr.first.contents || !betaPtr.first || !betaPtr.first.contents) {
                MNN_ERROR("MetalGatedRMSNorm: invalid gamma/beta buffer\n");
                return nullptr;
            }
            ::memcpy((uint8_t *)gammaPtr.first.contents + gammaPtr.second, param->gamma()->data(),
                     gammaSize * sizeof(float));
            ::memcpy((uint8_t *)betaPtr.first.contents + betaPtr.second, param->beta()->data(),
                     gammaSize * sizeof(float));
        }
        return new MetalGatedRMSNorm(backend, res);
    }
};
REGISTER_METAL_OP_TRANSFORMER_CREATOR(MetalGatedRMSNormCreator, OpType_GatedRMSNorm);
#else
void ___MetalGatedRMSNormCreator__OpType_GatedRMSNorm__() {
}
#endif

} // namespace MNN
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* MNN_METAL_ENABLED */
