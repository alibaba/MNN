//
//  CommonExecution.cpp
//  MNN
//
//  Created by MNN on 2019/02/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/opencl/execution/image/CommonExecution.hpp"
namespace MNN {
namespace OpenCL {

CommonExecution::CommonExecution(Backend *backend, const MNN::Op *Op)
    : Execution(backend), mOp(Op) {
    mOpType = Op->type();
}

ErrorCode CommonExecution::onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs){
    auto openCLBackend = static_cast<OpenCLBackend*>(backend());
    auto runtime = openCLBackend->getOpenCLRuntime();
    openCLBackend->startRecord(mRecording);
    
    auto error = onEncode(inputs, outputs);
    if (NO_ERROR != error) {
        openCLBackend->endRecord(mRecording);
        return error;
    }
    for (auto& unit : mUnits) {
        if (nullptr == unit.kernel) {
            MNN_ERROR("CommonExecution::onResize null kernel for op %s\n", EnumNameOpType(mOp->type()));
            openCLBackend->endRecord(mRecording);
            return NOT_SUPPORT;
        }
    }

    for (auto &unit : mUnits) {
        bool lws_null = true;
        for (size_t i = 0; i < unit.globalWorkSize.dimensions(); ++i) {
            unit.globalWorkSize.get()[i] = ROUND_UP(unit.globalWorkSize.get()[i], std::max((size_t)1, unit.localWorkSize.get()[i]));
            if(unit.localWorkSize.get()[i] != 0) {
                lws_null = false;
            }
        }
        if(lws_null){
            unit.localWorkSize = cl::NullRange;
        }
    }
    openCLBackend->endRecord(mRecording);
    return NO_ERROR;
}

ErrorCode CommonExecution::onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    auto openCLBackend = static_cast<OpenCLBackend*>(backend());
    auto runtime = openCLBackend->getOpenCLRuntime();
#ifdef ENABLE_OPENCL_TIME_PROFILER
    int idx = 0;
#else
    if(openCLBackend->isUseRecordQueue()){
        openCLBackend->addRecord(mRecording, mOpRecordUpdateInfo);
        return NO_ERROR;
    }
#endif
    // Once an earlier op marked the runtime failed, skip the rest of the pass instead of
    // enqueueing onto stale inputs; Pipeline stops on the returned error code.
    if (NO_ERROR != openCLBackend->getRuntime()->pExecutionStatus) {
        MNN_ERROR("CommonExecution::onExecute skipped op %s, runtime in error state %d\n", EnumNameOpType(mOpType),
                  openCLBackend->getRuntime()->pExecutionStatus);
        return NO_EXECUTION;
    }
    auto res = CL_SUCCESS;
    for (auto &unit : mUnits) {
        if (nullptr == unit.kernel) {
            MNN_ERROR("CommonExecution::onExecute null kernel for op %s\n", EnumNameOpType(mOp->type()));
            return NO_EXECUTION;
        }
#ifdef ENABLE_OPENCL_TIME_PROFILER
        cl::Event event;
        res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(),
                                                    cl::NullRange,
                                                    unit.globalWorkSize,
                                                    unit.localWorkSize,
                                                    nullptr,
                                                    &event);
        runtime->pushEvent({EnumNameOpType(mOpType) + std::to_string(idx++), event});
#else
        res = runtime->commandQueue().enqueueNDRangeKernel(unit.kernel->get(),
                                                    cl::NullRange,
                                                    unit.globalWorkSize,
                                                    unit.localWorkSize);
#endif
        if (CL_SUCCESS != res) {
            MNN_ERROR("CL ERROR CODE : %d, op:%s \n", (int)res, EnumNameOpType(mOpType));
            runtime->setEnqueueError();
            return NO_EXECUTION;
        }
    }
    return NO_ERROR;
}
} // namespace OpenCL
}; // namespace MNN

// Share this translation unit so the OpenCL C++ headers do not add another
// set of process-start global constructors for IndexedLinear.
#include "../buffer/IndexedLinearBufExecution.cpp.inc"
