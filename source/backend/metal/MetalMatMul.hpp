//
//  MetalMatMul.hpp
//  MNN
//
//  Created by MNN on 2019/01/30.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalMatMul_hpp
#define MetalMatMul_hpp

#import "MetalExecution.hpp"
#import "MNN_generated.h"
#import "MetalBackend.hpp"

#if MNN_METAL_ENABLED
namespace MNN {

class MetalMatMul : public MetalExecution {
public:
    explicit MetalMatMul(Backend* backend);
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    // Contiguous E4M3 A[M,K] and B[N,K] produce FP32 C[M,N]. Dimensions include padding.
    // Only the static weights need an alignment offset. Bind dynamic tensors at encode.
    ErrorCode onResizeGemm(const Tensor* input, const Tensor* weight, const Tensor* output,
                           int m, int n, int k, int tileM);
    void onEncodeGemm(id<MTLComputeCommandEncoder> encoder) const;

#endif
    MetalMatMul(Backend* backend, const MatMul* matmul, bool withBias);
    virtual ~MetalMatMul();
    virtual void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                          id<MTLComputeCommandEncoder> encoder) override;
    virtual ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;

private:
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    const Tensor* mGemmInput = nullptr;
    const Tensor* mGemmWeight = nullptr;
    const Tensor* mGemmOutput = nullptr;
    size_t mWeightOffset = 0;
#endif
    id<MTLBuffer> mConstBuffer = nil;
    bool mTransposeA = false;
    bool mTransposeB = false;
    id<MTLComputePipelineState> mPipeline = nil;
    std::pair<MTLSize, MTLSize> mThreads;
};

} // namespace MNN
#endif /* MNN_METAL_ENABLED */
#endif /* MetalMatMul_hpp */
