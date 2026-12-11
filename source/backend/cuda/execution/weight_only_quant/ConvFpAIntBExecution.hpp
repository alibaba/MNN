//
//  ConvFpAIntBExecution.hpp
//  MNN
//
//  Created by MNN on 2024/03/11.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#ifndef ConvFpAIntBExecution_hpp
#define ConvFpAIntBExecution_hpp

#include <mutex>
#include "backend/cuda/core/CUDABackend.hpp"
#include "core/Execution.hpp"
#include "../MNNCUDADefine.hpp"
#include "../MNNCUDAFunction.cuh"
#include "../cutlass_common/CutlassConvCommonExecution.hpp"

namespace MNN {
namespace CUDA {

struct W4A16Projection;

class ConvFpAIntBExecution : public CutlassConvCommonExecution {
public:
    struct Resource {
        Resource(Backend* bn, const MNN::Op* op);
        ~ Resource();
        void* mFilter = nullptr;
        void* mScale = nullptr;
        void* mOffset = nullptr;
        void* mBias = nullptr;
        int mQuanC = 0;
        std::shared_ptr<Tensor> weightTensor;
        std::shared_ptr<Tensor> scaleTensor;
        std::shared_ptr<Tensor> offsetTensor;
        std::shared_ptr<Tensor> biasTensor;
        Backend* mBackend = nullptr;
        bool mIsWeightInt4 = false;
        
        std::shared_ptr<Tensor> mSumBQTensor;
        void* mSumBQ = nullptr;

        // R6: Pre-computed GEMV params: float2 array [oc * num_qg]
        // .x = scale (float32), .y = adj_offset = offset - 8*scale (float32)
        // Eliminates scattered offset loads and runtime adj_off computation
        ErrorCode ensureGemvParams(float2*& params);
        float2* mGemvParams = nullptr;  // Access under mGemvParamsMutex; freed with the shared resource.
        size_t mGemvParamCount = 0;
        std::mutex mGemvParamsMutex;
        int mNumQg = 0;  // number of quantization groups per OC

        bool mPlainInt4 = false;
        int mInputChannels = 0, mInputChannelsPadded = 0;
        int mOutputChannels = 0, mOutputChannelsPadded = 0;
        int mSourceDevice = -1, mSourcePrecision = -1;
        CUDARuntime* mSourceRuntime = nullptr;
        bool mValid = false;
    };
    struct Int4Gemv {
        const void* input;
        const uint8_t* filter;
        const float2* params;
        const void* bias;
        void* output;
        int ic, icp, oc, ocp, numQg;
        float minValue, maxValue;
        const void* halfScale;
        const void* halfOffset;
    };
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    bool hasCachedDenseProjection(int rows, int columns, int depth) const;
    static ErrorCode runCachedProjections(ConvFpAIntBExecution* const members[], int count, const void* input,
                                          void* const outputs[], const void* siluTable, bool& executed);
#endif
    bool getW4A16Projection(int rows, int columns, int depth, W4A16Projection& projection) const;
    bool getInt4Gemv(const Tensor* input, const Tensor* output, Int4Gemv& args) const;
    ErrorCode prepareInt4GemvParams(Int4Gemv& args) const;
    static ErrorCode runInt4GemvGroup(const Int4Gemv* args, int count, bool fp16);
    static bool tryRunInt4GemvGateUp(const Int4Gemv* args, void* output, bool fp16, int sm);
    static bool isValid(const Convolution2D* conv, Backend* backend);
    ConvFpAIntBExecution(Backend* backend, const MNN::Op* op, std::shared_ptr<Resource> res);
    virtual ~ConvFpAIntBExecution();
    virtual ErrorCode onResize(const std::vector<Tensor*> &inputs, const std::vector<Tensor*> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*> &inputs, const std::vector<Tensor*> &outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    struct DenseWeightCacheBundle;
    // Drops only the new STATIC expansion. Legacy DYNAMIC tensors retain their
    // existing live-Backend/planner lifetime contract.
    ErrorCode retireDenseWeightCache(bool finalRelease);
    void abandonDenseWeightCache();
    std::unique_ptr<DenseWeightCacheBundle> mDenseWeightCache;
    std::shared_ptr<Resource> mResource;

    std::shared_ptr<Tensor> mDequantFilterTensor;
    void* mDequantFilter = nullptr;

    // When true, STATIC dequant buffer allocation failed (OOM for large models).
    // Dequantization will be done just-in-time in onExecute using DYNAMIC buffer.
    bool mNeedRuntimeDequant = false;
    bool mDequantIsStatic = false;  // Track whether dequant buffer is STATIC or DYNAMIC

    // Strict W4A16 prefill keeps activations in their native precision.
    bool mUseW4A16 = false;
    bool mUseHalfGemvMetadata = false;

};

} // namespace CUDA
} // namespace MNN

#endif /* ConvFpAIntBExecution */