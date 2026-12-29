//
//  MetalConvolutionCommon.hpp
//  MNN
//
//  Created by MNN on 2019/02/25.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MetalConvolutionCommon_hpp
#define MetalConvolutionCommon_hpp

#import "core/ConvolutionCommon.hpp"
#import "MetalBackend.hpp"
#import "MetalExecution.hpp"
#import "MNNMetalContext.h"
#if MNN_METAL_ENABLED
namespace MNN {

class MetalConvolutionCommon : public MetalExecution {
public:
    MetalConvolutionCommon(Backend *backend, const MNN::Op *op, std::shared_ptr<MNN::Tensor> bias,
                           bool dynamicBias = false);
    virtual ~MetalConvolutionCommon();

#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    static bool canUseRawFp8Weight(Backend* backend, const Op* op);
    bool usesIm2ColGemm() const { return mWeightFormat == WeightFormat::Fp8E4M3; }
#else
    bool usesIm2ColGemm() const { return false; }
#endif
    static bool isUnpadded1x1(const Convolution2DCommon* common);

protected:
    MetalConvolutionCommon(Backend* backend, const Op* op, const MetalConvolutionCommon& src);
    enum class WeightFormat { Fp16, Fp32, Quantized, Fp8E4M3 };
    void loadWeight(const Op* op, bool loadWeightInt8 = false, bool allowGemm = false);
    void loadTransformedWeight();
    bool canCloneWeight(Backend* backend, const Op* op) const;
    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    ErrorCode onResizeGemm(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs);
    void onEncodeGemm(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                      id<MTLComputeCommandEncoder> encoder);

#endif
    virtual std::shared_ptr<MNN::Tensor> weightTransform(int group, int oc, int ic, int kh, int kw, const float *src, bool int8Weight = false, bool int4Weight = false, id<MTLBuffer> srcGpuBuffer = nil, int subBits = 0);
private:
#if defined(MNN_METAL_FP8) && defined(MNN_METAL_TENSOR)
    bool loadFp8Weight(const Op* op);
    struct GemmState;
    std::unique_ptr<GemmState> mGemm;
#endif
    WeightFormat mWeightFormat;
    int mInputChannels = 0;

    template <typename FType, typename TType>
    void convertWeightFormat(int group, int oc, int ic, int kh, int kw, const FType *src, TType* dstOrigion, Tensor* dstTensor, id<MTLBuffer> srcGpuBuffer);
protected:
    struct Param {
        int inputSize;
        int inputDepthQuad;
        int outputWidth;
        int outputHeight;
        int outputSize;
        int outputDepthQuad;
        int outputChannel;
        int batch;
        int blockCount;
        int activation;
        float scaleCoef;
    };
    
protected:
    int mKernelX        = 0;
    int mKernelY        = 0;
    int mStrideX        = 0;
    int mStrideY        = 0;
    int mDilateX        = 0;
    int mDilateY        = 0;
    int mActivationType = 0;
    const MNN::Op *mOp  = nullptr;

    std::shared_ptr<MNN::Tensor> mWeight;
    std::shared_ptr<MNN::Tensor> mBias;
    std::shared_ptr<MNN::Tensor> mDequantScaleBias;
    int mDequantBits = 0;
    float mScaleCoef = 1.0f;
    id<MTLBuffer> mConstBuffer = nil;
};

// Pipeline-load helpers shared by the FP and weight-quant conv1x1 prepare stages.
NSMutableDictionary* conv1x1Macros(bool fp16);
id<MTLComputePipelineState> loadConv1x1Pipeline(MetalBackend* backend,
                                                const std::vector<std::string>& keys,
                                                const std::string& source,
                                                const char* name,
                                                NSDictionary* macros);

} // namespace MNN
#endif /* MNN_METAL_ENABLED */

#endif /* MetalConvolutionCommon_hpp */
