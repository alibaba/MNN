//
//  MetalLayerNorm.hpp
//  MNN
//
//  Created by MNN on 2019/01/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalLayerNorm_hpp
#define MetalLayerNorm_hpp

#import "MetalExecution.hpp"
#import "MNN_generated.h"

#if MNN_METAL_ENABLED
namespace MNN {

class MetalLayerNorm : public MetalExecution {
public:
    struct Resource {
        int mGroup = 1;
        float mEps;
        int mAxisSize;

        bool mHasGammaBeta = false;
        bool mRMSNorm = false;
        int mGammaSize = 0;
        std::shared_ptr<Tensor> mGammaBuffer;
        std::shared_ptr<Tensor> mBetaBuffer;
    };
    MetalLayerNorm(Backend *backend, std::shared_ptr<Resource> res, int prefetchLayer = -1);
    virtual ~MetalLayerNorm() = default;
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual void onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, id<MTLComputeCommandEncoder> encoder) override;
    static std::shared_ptr<Resource> makeResource(Backend *backend, const LayerNorm *layernorm);
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

    // FusedLinear reads these when its Decode plan folds LayerNorm into GEMV.
    std::shared_ptr<Tensor> getGamma() const { return mResource->mGammaBuffer; }
    float getEps() const { return mResource->mEps; }
    bool isRMSNormWithGammaBeta() const { return mResource->mRMSNorm && mResource->mHasGammaBeta; }
    bool isNC4HW4() const { return mIsNC4HW4; }
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    // Owning FusedLinear must ensure all consumers use this row-major A8 buffer.
    bool useFp8Output(const Tensor* output, int area, int packedK);
#endif

private:
    // Simdgroups per threadgroup for the NC4HW4 RMS simdgroup-reduce kernels.
    // `legacy` is the count the kernel used before it was parameterized (1 for
    // single-input, 2 for binary) and stays the answer whenever the widened
    // reduction cannot pay off, so those cases keep their exact old arithmetic.
    int rmsSimdGroups(int legacy) const;

    // How many tokens share one threadgroup in the C4 RMSNorm; 1 keeps the
    // legacy one-threadgroup-per-token dispatch.
    int rmsTokensPerGroup() const;

#ifdef MNN_EXPERT_STREAMING
    int mPrefetchLayer = -1;
#endif
    int mOutside;
    int mInside;
    bool mIsNC4HW4 = false;
    bool mIsBinaryNCHW = false;
    int mChannelUnit;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    bool mCanOutputFp8 = false;
    const Tensor* mFp8Output = nullptr;
#endif
    std::shared_ptr<Resource> mResource;
    id<MTLBuffer> mShapeBuffer;
    id<MTLComputePipelineState> mPipeline;
    std::pair<MTLSize, MTLSize> mThreads;
    
};

} // namespace MNN
#endif /* MNN_METAL_ENABLED */
#endif /* MetalLayerNorm_hpp */
