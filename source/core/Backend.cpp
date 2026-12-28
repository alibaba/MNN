//
//  Backend.cpp
//  MNN
//
//  Created by MNN on 2018/07/06.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "core/Backend.hpp"
#include <stdio.h>
#include <mutex>
#include "MNN_generated.h"
#include "backend/cpu/CPUTensorConvert.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "geometry/GeometryComputer.hpp"
#include "shape/SizeComputer.hpp"
#ifdef MNN_INTERNAL_ENABLED
#include "internal/logging/Log.hpp"
#endif

namespace MNN {

static std::mutex& GetExtraCreatorMutex() {
    static std::mutex* gMutex = new std::mutex;
    return *gMutex;
}

static std::map<MNNForwardType, std::pair<const RuntimeCreator*, bool>>& GetExtraCreator() {
    static std::once_flag gInitFlag;
    static std::map<MNNForwardType, std::pair<const RuntimeCreator*, bool>>* gExtraCreator;
    std::call_once(gInitFlag,
                   [&]() { gExtraCreator = new std::map<MNNForwardType, std::pair<const RuntimeCreator*, bool>>; });
    return *gExtraCreator;
}

extern void registerCPURuntimeCreator();

#if MNN_METAL_ENABLED
extern void registerMetalRuntimeCreator();
#endif
#if MNN_OPENCL_ENABLED
namespace OpenCL {
extern void registerOpenCLRuntimeCreator();
}
#endif
#if MNN_COREML_ENABLED
extern void registerCoreMLRuntimeCreator();
#endif
#if MNN_NNAPI_ENABLED
extern void registerNNAPIRuntimeCreator();
#endif
#if MNN_QNN_ENABLED
extern void registerQNNRuntimeCreator();
#endif
#if MNN_RKNN_ENABLED
namespace RKNN {
void registerRKNNPlugin();
}
#endif
#ifdef MNN_NEUROPILOT
extern void registerNeuroPilot();
#endif
#ifdef MNN_HEXAGON_ENABLED
extern void registerHexagon();
#endif
#ifdef MNN_CANN_ENABLED
namespace CANN {
extern void registerCANNBackend();
}
#endif
static std::once_flag s_flag;
void registerBackend() {
    std::call_once(s_flag, [&]() {
#ifdef MNN_INTERNAL_ENABLED
        LogInit();
#endif
        registerCPURuntimeCreator();
#ifndef MNN_SKIPBUILD_GEOMETRY
        SizeComputerSuite::init();
        GeometryComputer::init();
#endif
#if MNN_COREML_ENABLED
        registerCoreMLRuntimeCreator();
#endif
#ifdef MNN_NNAPI_ENABLED
        registerNNAPIRuntimeCreator();
#endif
#if MNN_QNN_ENABLED
        registerQNNRuntimeCreator();
#endif
#if MNN_RKNN_ENABLED
        RKNN::registerRKNNPlugin();
#endif
#ifdef MNN_HEXAGON_ENABLED
        registerHexagon();
#endif
#ifdef MNN_CANN_ENABLED
        CANN::registerCANNBackend();
#endif
#if MNN_OPENCL_ENABLED
        OpenCL::registerOpenCLRuntimeCreator();
#endif
#if MNN_METAL_ENABLED
        registerMetalRuntimeCreator();
#endif
#ifdef MNN_NEUROPILOT
        registerNeuroPilot();
#endif
    });
}

const RuntimeCreator* MNNGetExtraRuntimeCreator(MNNForwardType type) {
    registerBackend();

    const RuntimeCreator* creator = nullptr;
    bool needCheck = false;
    {
        std::lock_guard<std::mutex> lock(GetExtraCreatorMutex());
        auto& gExtraCreator = GetExtraCreator();
        auto iter = gExtraCreator.find(type);
        if (iter == gExtraCreator.end()) {
            return nullptr;
        }
        creator = iter->second.first;
        needCheck = iter->second.second;
    }
    if (!needCheck) {
        return creator;
    }
    Backend::Info info;
    info.type = type;
    std::shared_ptr<Runtime> bn(creator->onCreate(info));
    if (nullptr != bn.get()) {
        return creator;
    }
    return nullptr;
}

bool MNNInsertExtraRuntimeCreator(MNNForwardType type, const RuntimeCreator* creator, bool needCheck) {
    std::lock_guard<std::mutex> lock(GetExtraCreatorMutex());
    auto& gExtraCreator = GetExtraCreator();
    if (gExtraCreator.find(type) != gExtraCreator.end()) {
        MNN_ASSERT(false && "duplicate type");
        return false;
    }
    gExtraCreator.insert(std::make_pair(type, std::make_pair(creator, needCheck)));
    return true;
}

bool MNNCPUCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) {
    auto& srcBuffer = srcTensor->buffer();
    auto& dstBuffer = dstTensor->buffer();

    MNN_ASSERT(srcBuffer.dimensions == dstBuffer.dimensions);
    MNN_ASSERT(srcBuffer.type == dstBuffer.type);
    if (nullptr == srcBuffer.host || nullptr == dstBuffer.host) {
        return false;
    }
    auto code = CPUTensorConverter::convert(srcTensor, dstTensor);
    if (NO_ERROR != code) {
        MNN_ERROR("Error in CPUBackend::onCopyBuffer\n");
    }
    return true;
}

bool Backend::onAcquireBuffer(const Tensor* tensor, StorageType storageType) {
    auto mem = this->onAcquire(tensor, storageType);
    if (nullptr == mem) {
        return false;
    }
    if (mem == TensorUtils::getDescribeOrigin(tensor)->mem.get()) {
        return true;
    }
    TensorUtils::getDescribeOrigin(tensor)->mem = mem;
    if (nullptr == TensorUtils::getDescribeOrigin(tensor)->getBackend()) {
        TensorUtils::getDescribeOrigin(tensor)->setBackend(this);
    }
    return true;
}
bool Backend::onReleaseBuffer(const Tensor* tensor, StorageType storageType) {
    TensorUtils::getDescribeOrigin(tensor)->mem = nullptr;
    return true;
}

bool Runtime::hasAsyncWork() const {
    return mFuture.valid();
}
void Runtime::setAsyncWork(std::future<int>&& future) {
    mFuture = std::move(future);
}
void Runtime::waitAsyncWork() {
    if (mFuture.valid()) {
        mFuture.wait();
    }
}

} // namespace MNN
