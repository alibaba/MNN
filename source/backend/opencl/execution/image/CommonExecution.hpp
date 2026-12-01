//
//  CommonExecution.hpp
//  MNN
//
//  Created by MNN on 2019/02/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef CommonExecution_hpp
#define CommonExecution_hpp
#include "core/ConvolutionCommon.hpp"
#include "core/Execution.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "backend/opencl/core/OpenCLBackend.hpp"
#include "backend/opencl/core/OpenCLRunningUtils.hpp"
namespace MNN {
namespace OpenCL {

// Check kernel after buildKernel in constructor; set mValid=false on failure
#define OPENCL_CHECK_KERNEL_CTOR(kernel)                                            \
    do {                                                                            \
        if (kernel == nullptr) {                                                    \
            MNN_ERROR("OpenCL kernel build failed at %s:%d\n", __FILE__, __LINE__); \
            mValid = false;                                                         \
            return;                                                                 \
        }                                                                           \
    } while (0)

// Check kernel after buildKernel in onResize/onEncode; return NOT_SUPPORT on failure
#define OPENCL_CHECK_KERNEL(kernel)                                                 \
    do {                                                                            \
        if (kernel == nullptr) {                                                    \
            MNN_ERROR("OpenCL kernel build failed at %s:%d\n", __FILE__, __LINE__); \
            return NOT_SUPPORT;                                                     \
        }                                                                           \
    } while (0)

// Check onAcquireBuffer in constructor; set mValid=false on failure
#define OPENCL_CHECK_ALLOC_CTOR(expr) \
    do {                              \
        if (!(expr)) {                \
            mValid = false;           \
            return;                   \
        }                             \
    } while (0)

// Check onAcquireBuffer in onResize/onEncode; return OUT_OF_MEMORY on failure
#define OPENCL_CHECK_ALLOC(expr)  \
    do {                          \
        if (!(expr)) {            \
            return OUT_OF_MEMORY; \
        }                         \
    } while (0)

// Check pointer (e.g. ConvolutionCommon::load) in constructor; set mValid=false on failure
#define OPENCL_CHECK_PTR_CTOR(ptr) \
    do {                           \
        if (ptr == nullptr) {      \
            mValid = false;        \
            return;                \
        }                          \
    } while (0)

inline bool convHasNoPadding(const MNN::Convolution2DCommon* common, const Tensor* input, const Tensor* output) {
    if (nullptr == common) {
        return false;
    }
    if (common->padMode() == MNN::PadMode_SAME) {
        // SAME derives padding from the actual shapes: an explicitly given output size can still imply padding.
        auto pad = MNN::ConvolutionCommon::convolutionPadFull(input, output, common);
        return 0 == std::get<0>(pad) && 0 == std::get<1>(pad) && 0 == std::get<2>(pad) && 0 == std::get<3>(pad);
    }
    if (nullptr != common->pads()) {
        auto pads = common->pads();
        for (int i = 0; i < (int)pads->size(); ++i) {
            if (pads->data()[i] != 0) {
                return false;
            }
        }
        if (pads->size() < 2) {
            return common->padX() == 0 && common->padY() == 0;
        }
        return true;
    }
    return common->padX() == 0 && common->padY() == 0;
}

struct Unit {
    std::shared_ptr<KernelWrap> kernel;
    cl::NDRange globalWorkSize;
    cl::NDRange localWorkSize;
};

class CommonExecution : public Execution {
public:
    CommonExecution(Backend *backend, const MNN::Op *Op);
    virtual ~CommonExecution(){
        if(mRecording != NULL){
#ifdef MNN_USE_LIB_WRAPPER
            clReleaseRecordingQCOM(mRecording);
#endif
        }
    }
    virtual ErrorCode onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
        return NO_ERROR;
    }
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual void prebuildOpenCLPrograms(const std::vector<Tensor*>& /*inputs*/,
                                        const std::vector<Tensor*>& /*outputs*/) {}

protected:
    std::vector<Unit> mUnits;
    const MNN::Op *mOp;
    OpType mOpType;
    cl_recording_qcom mRecording{NULL};
    std::vector<RecordUpdateInfo*> mOpRecordUpdateInfo;
};

inline Execution* checkExeValid(CommonExecution* exe, const std::vector<Tensor*>& inputs,
                                const std::vector<Tensor*>& outputs) {
    if (exe != nullptr && !exe->valid()) {
        delete exe;
        return nullptr;
    }
    if (exe != nullptr) {
        exe->prebuildOpenCLPrograms(inputs, outputs);
    }
    return exe;
}
#define OPENCL_CREATOR_CHECK(p) return checkExeValid(p, inputs, outputs)

} // namespace OpenCL
} // namespace MNN
#endif /* CommonExecution_hpp */
