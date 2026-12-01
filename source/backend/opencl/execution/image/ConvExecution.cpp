//
//  ConvExecution.cpp
//  MNN
//
//  Created by MNN on 2019/02/28.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "ConvExecution.hpp"
#include "ConvWinograd.hpp"
#include "core/ConvolutionCommon.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include "backend/opencl/core/OpenCLBackend.hpp"
#include "backend/opencl/core/OpenCLRunningUtils.hpp"
#include "ConvLowMemoryExecution.hpp"

namespace MNN {
namespace OpenCL {

ConvCommonExecution::ConvCommonExecution(const Convolution2D *conv2dParams, Backend *backend) {
    mResource.reset(new ConvResource);
    mOpenCLBackend           = (OpenCLBackend *)backend;
    auto runtime             = mOpenCLBackend->getOpenCLRuntime();
    int biasSize             = conv2dParams->bias()->size();
    const float *biasDataPtr = conv2dParams->bias()->data();
    
    int buffer_size = ALIGN_UP8(biasSize) * sizeof(float);
    cl::Buffer biasBuffer(runtime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size);
    cl_int error;
    auto biasPtrCL = runtime->commandQueue().enqueueMapBuffer(biasBuffer, true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
    if(biasPtrCL != nullptr && error == CL_SUCCESS){
        ::memset(biasPtrCL, 0, ALIGN_UP8(biasSize) * sizeof(float));
        ::memcpy(biasPtrCL, biasDataPtr, biasSize * sizeof(float));
    }else{
        MNN_ERROR("Map error biasPtrCL == nullptr \n");
    }
    runtime->commandQueue().enqueueUnmapMemObject(biasBuffer, biasPtrCL);
    mResource->mBias.reset(Tensor::createDevice<float>({1, 1, 1, biasSize}));
    if (!(backend->onAcquireBuffer(mResource->mBias.get(), Backend::STATIC))) {
        mConvComValid = false;
        return;
    }
    copyBufferToImage(runtime, biasBuffer, openCLImage(mResource->mBias.get()), UP_DIV(biasSize, 4), 1, mOpenCLBackend->getPrecision());
}

ConvCommonExecution::ConvCommonExecution(const Op *op, Backend *backend, bool isExtra) {
    mResource.reset(new ConvResource);
    mOpenCLBackend           = (OpenCLBackend *)backend;
    auto runtime             = mOpenCLBackend->getOpenCLRuntime();
    const Convolution2D *conv2dParams = nullptr;
    if(isExtra){
        conv2dParams = flatbuffers::GetRoot<Convolution2D>(op->main_as_Extra()->attr()->GetAs<Attribute>(0)->tensor()->uint8s()->data());
    }else{
        conv2dParams = op->main_as_Convolution2D();
    }
    int biasSize             = conv2dParams->bias()->size();
    const float *biasDataPtr = conv2dParams->bias()->data();
    
    int buffer_size = ALIGN_UP8(biasSize) * sizeof(float);
    cl::Buffer biasBuffer(runtime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size);
    cl_int error;
    auto biasPtrCL = runtime->commandQueue().enqueueMapBuffer(biasBuffer, true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
    if(biasPtrCL != nullptr && error == CL_SUCCESS){
        ::memset(biasPtrCL, 0, ALIGN_UP8(biasSize) * sizeof(float));
        ::memcpy(biasPtrCL, biasDataPtr, biasSize * sizeof(float));
    }else{
        MNN_ERROR("Map error biasPtrCL == nullptr \n");
    }
    runtime->commandQueue().enqueueUnmapMemObject(biasBuffer, biasPtrCL);
    mResource->mBias.reset(Tensor::createDevice<float>({1, 1, 1, biasSize}));
    if (!(backend->onAcquireBuffer(mResource->mBias.get(), Backend::STATIC))) {
        mConvComValid = false;
        return;
    }
    copyBufferToImage(runtime, biasBuffer, openCLImage(mResource->mBias.get()), UP_DIV(biasSize, 4), 1, mOpenCLBackend->getPrecision());

    if(isExtra){
        const PRelu* preluParam = flatbuffers::GetRoot<PRelu>(op->main_as_Extra()->attr()->GetAs<Attribute>(1)->tensor()->uint8s()->data());
        const float *slopeDataPtr = preluParam->slope()->data();
        cl::Buffer slopeBuffer(runtime->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size);
        cl_int error;
        auto slopePtrCL = runtime->commandQueue().enqueueMapBuffer(slopeBuffer, true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
        if(slopePtrCL != nullptr && error == CL_SUCCESS){
            ::memset(slopePtrCL, 0, ALIGN_UP8(biasSize) * sizeof(float));
            ::memcpy(slopePtrCL, slopeDataPtr, biasSize * sizeof(float));
        }else{
            MNN_ERROR("Map error slopePtrCL == nullptr \n");
        }
        runtime->commandQueue().enqueueUnmapMemObject(slopeBuffer, slopePtrCL);
        mResource->mSlope.reset(Tensor::createDevice<float>({1, 1, 1, biasSize}));
        if (!(backend->onAcquireBuffer(mResource->mSlope.get(), Backend::STATIC))) {
            mConvComValid = false;
            return;
        }
        copyBufferToImage(runtime, slopeBuffer, openCLImage(mResource->mSlope.get()), UP_DIV(biasSize, 4), 1, mOpenCLBackend->getPrecision());
    }
}

ConvCommonExecution::~ConvCommonExecution() {
    // Do nothinng
}

ConvExecution::ConvExecution(std::shared_ptr<ConvResource> resource, const MNN::Op* op, Backend *backend)
    : CommonExecution(backend, op), ConvCommonExecution(backend) {
    mResource = resource;
    const auto *conv2dParams       = op->main_as_Convolution2D();
    const auto *conv2dCommonParams = conv2dParams->common();
    mResource->mConv2dParams       = conv2dParams;
    mResource->mConv2dCommonParams  = conv2dCommonParams;
}

bool ConvExecution::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (!mValid) {
        return false;
    }
    if (nullptr == dst) {
        return true;
    }
    *dst = new ConvExecution(mResource, op, bn);
    return true;
}

ConvExecution::ConvExecution(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, const MNN::Op *op, Backend *backend, bool isExtra)
: CommonExecution(backend, op), ConvCommonExecution(op, backend, isExtra) {
    if (!mConvComValid) {
        mValid = false;
        return;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("Start ConvExecution init !\n");
#endif
    mOpenCLBackend = static_cast<OpenCLBackend *>(backend);
    const Convolution2D* conv2dParams = nullptr;
    if(isExtra){
        conv2dParams = flatbuffers::GetRoot<Convolution2D>(op->main_as_Extra()->attr()->GetAs<Attribute>(0)->tensor()->uint8s()->data());
        mResource->mPrelu = true;
    }else{
        conv2dParams       = op->main_as_Convolution2D();
    }
    const auto *conv2dCommonParams = conv2dParams->common();
    mResource->mConv2dCommonParams = conv2dCommonParams;
    mResource->mStrides            = {conv2dCommonParams->strideY(), conv2dCommonParams->strideX()};
    mResource->mDilations          = {conv2dCommonParams->dilateY(), conv2dCommonParams->dilateX()};
    mResource->mRelu               = conv2dCommonParams->relu();
    mResource->mRelu6              = conv2dCommonParams->relu6();

    int kernelWidth   = conv2dCommonParams->kernelX();
    int kernelHeight  = conv2dCommonParams->kernelY();
    int outputChannel = conv2dCommonParams->outputCount();
    auto gpuType = mOpenCLBackend->getOpenCLRuntime()->getGpuType();
#ifndef MNN_OPENCL_BUFFER_CLOSED
    mResource->mWeightUseBuffer = gpuType == GpuType::MALI;
#endif
    
    int weightSize             = 0;
    const float *filterDataPtr = nullptr;
        
    std::shared_ptr<MNN::ConvolutionCommon::Int8Common> quanCommon;
    if (nullptr != conv2dParams->quanParameter()) {
        quanCommon = ConvolutionCommon::load(op, backend, true);
        if (nullptr == quanCommon) {
            MNN_ERROR("Memory not Enough, can't extract IDST Convolution: %s \n", op->name()->c_str());
        }
        if (quanCommon->weightFloat.get() == nullptr) {
            MNN_PRINT("quanCommon->weightFloat.get() == nullptr \n");
        }
        // Back to float
        filterDataPtr = quanCommon->weightFloat.get();
        weightSize    = quanCommon->weightFloat.size();
    } else if (nullptr == conv2dParams->weight() || nullptr == conv2dParams->bias()) {
        MNN_ERROR("%s has no weight or bias. The model may be benchmark model, please revert the weight/bias firstly\n", op->name()->c_str());
    }
        
    if (nullptr == filterDataPtr) {
        weightSize    = conv2dParams->weight()->size();
        filterDataPtr = conv2dParams->weight()->data();
    }
    int inputChannel = weightSize / (kernelWidth * kernelHeight * outputChannel);

    // select opt conv method
    bool is1x1Op = (kernelHeight == kernelWidth && kernelHeight == 1);
    if (is1x1Op) {
        mResource->mConv1x1Opt = (mResource->mStrides[0] == 1 && mResource->mStrides[1] == 1 &&
                                  gpuType == GpuType::MALI && !mResource->mWeightUseBuffer);
    }

    if(mResource->mConv1x1Opt){
        cl_int error;
        std::shared_ptr<Tensor> filterBuffer(Tensor::createDevice<float>({UP_DIV(outputChannel, 4)*4, UP_DIV(inputChannel, 4)*4, kernelWidth, kernelHeight}));
        
        int buffer_size = filterBuffer->elementSize();
        if(mOpenCLBackend->getPrecision() != BackendConfig::Precision_High) {
            buffer_size *= sizeof(half_float::half);
        } else {
            buffer_size *= sizeof(float);
        }
        
        mResource->mKernelBuffer.reset(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size));
        auto kernelBufferPtr = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(*(mResource->mKernelBuffer.get()), true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
        if(kernelBufferPtr != nullptr && error == CL_SUCCESS){
            ::memset(kernelBufferPtr, 0, buffer_size);
            for(int o = 0; o < outputChannel; o++){
                for(int i = 0 ; i < inputChannel; i++){
                    int bufferIdx = (o/4) * ROUND_UP(inputChannel, 4)*4 + (i/4)*16 + (o%4)*4 + (i%4);
                    int filterIdx = o*inputChannel + i;
                    if(mOpenCLBackend->getPrecision() != BackendConfig::Precision_High){
                        ((half_float::half*)kernelBufferPtr)[bufferIdx] = (half_float::half)(filterDataPtr[filterIdx]);
                    }else{
                        ((float*)kernelBufferPtr)[bufferIdx] = (float)(filterDataPtr[filterIdx]);
                    }
                }
            }
        }else{
            MNN_ERROR("Map error ptrCL == nullptr \n");
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*(mResource->mKernelBuffer.get()), kernelBufferPtr);

    } else if (is1x1Op && mResource->mWeightUseBuffer) {
        cl_int error;
        std::shared_ptr<Tensor> filterBuffer(Tensor::createDevice<float>({UP_DIV(outputChannel, 4), ROUND_UP(inputChannel, 4), 4}));
        
        int buffer_size = filterBuffer->elementSize();
        if(mOpenCLBackend->getPrecision() != BackendConfig::Precision_High) {
            buffer_size *= sizeof(half_float::half);
        } else {
            buffer_size *= sizeof(float);
        }
        
        mResource->mKernelBuffer.reset(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size));
        auto kernelBufferPtr = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(*(mResource->mKernelBuffer.get()), true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
        if(kernelBufferPtr != nullptr && error == CL_SUCCESS){
            ::memset(kernelBufferPtr, 0, buffer_size);
            for(int o = 0; o < outputChannel; o++){
                for(int i = 0 ; i < inputChannel; i++){
                    int bufferIdx = (o/4) * ROUND_UP(inputChannel, 4)*4 + i*4 + (o%4);
                    int filterIdx = o*inputChannel + i;
                    if(mOpenCLBackend->getPrecision() != BackendConfig::Precision_High){
                        ((half_float::half*)kernelBufferPtr)[bufferIdx] = (half_float::half)(filterDataPtr[filterIdx]);
                    }else{
                        ((float*)kernelBufferPtr)[bufferIdx] = (float)(filterDataPtr[filterIdx]);
                    }
                }
            }
        }else{
            MNN_ERROR("Map error ptrCL == nullptr \n");
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(*(mResource->mKernelBuffer.get()), kernelBufferPtr);
    } else {
        std::vector<int> filterImageShape{(int)ROUND_UP(inputChannel, 4), (int)(UP_DIV(outputChannel, 4) * kernelWidth * kernelHeight)};
        std::shared_ptr<Tensor> filterBuffer(
                                             Tensor::createDevice<float>({outputChannel, ROUND_UP(inputChannel, 4), kernelWidth, kernelHeight}));
        
        size_t buffer_size = filterBuffer->elementSize() * sizeof(float);
        cl::Buffer filterBufferCL(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, buffer_size);
        filterBuffer->buffer().device = (uint64_t)(&filterBufferCL);
        
        cl_int error;
        auto ptrCL = mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueMapBuffer(filterBufferCL, true, CL_MAP_WRITE, 0, buffer_size, nullptr, nullptr, &error);
        if(ptrCL != nullptr && error == CL_SUCCESS) {
            ::memset(ptrCL, 0, buffer_size);
            int cpySrcNum = inputChannel * kernelWidth * kernelHeight;
            int cpyDstNum = ROUND_UP(inputChannel, 4) * kernelWidth * kernelHeight;
            int cpysize = cpySrcNum * sizeof(float);
            for(int o = 0; o < outputChannel; ++o){
                ::memcpy((float*)ptrCL + o * cpyDstNum, filterDataPtr + o * cpySrcNum, cpysize);
            }
            
        }else{
            MNN_ERROR("Map error ptrCL == nullptr \n");
        }
        mOpenCLBackend->getOpenCLRuntime()->commandQueue().enqueueUnmapMemObject(filterBufferCL, ptrCL);
#ifndef MNN_OPENCL_BUFFER_CLOSED
        if(mResource->mWeightUseBuffer){
            mResource->mFilter.reset(Tensor::createDevice<float>({UP_DIV(inputChannel, 4)*4, UP_DIV(outputChannel, 4), kernelWidth * kernelHeight, 4}));
            int kernel_buffer_size = UP_DIV(outputChannel, 4)*4* UP_DIV(inputChannel, 4)*4* kernelWidth* kernelHeight;
            if(mOpenCLBackend->getPrecision() != BackendConfig::Precision_High) {
                kernel_buffer_size *= sizeof(half_float::half);
            } else {
                kernel_buffer_size *= sizeof(float);
            }
            mResource->mKernelBuffer.reset(new cl::Buffer(mOpenCLBackend->getOpenCLRuntime()->context(), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, kernel_buffer_size));
            mResource->mFilter.get()->buffer().device = (uint64_t)mResource->mKernelBuffer.get();
            MNN::OpenCL::BufferConvertor bufferConvertor{mOpenCLBackend->getOpenCLRuntime()};
            
            bool needTrans = true;
            bufferConvertor.convertToNC4HW4Buffer(filterBuffer.get(), MNN::OpenCL::CONV2D_FILTER, mResource->mFilter.get(), mOpenCLBackend->getPrecision(), needTrans);
        } else
#endif
        {
            mResource->mFilter.reset(Tensor::createDevice<float>({1, filterImageShape[1], 1, 4 * filterImageShape[0]}));
            OPENCL_CHECK_ALLOC_CTOR(mOpenCLBackend->onAcquireBuffer(mResource->mFilter.get(), Backend::STATIC));
            MNN::OpenCL::ImageBufferConvertor imageBufferConvertor{mOpenCLBackend->getOpenCLRuntime()};
            
            std::string buildOption = "-DBUFFER_INP_FP32";
            imageBufferConvertor.convertBufferToImage(filterBuffer.get(), MNN::OpenCL::CONV2D_FILTER, mResource->mFilter.get(), mOpenCLBackend->getPrecision(), false, buildOption);
        }
    }

    // Create Kernel
    if (mResource->mStrides[0] == 1 && mResource->mStrides[1] == 1 && mResource->mDilations[0] == 1 && mResource->mDilations[1] == 1) {
        mResource->mBuildOptions.emplace("-DMNN_CONV_S1D1");
    }
    mResource->mBuildOptions.emplace("-DBIAS");
    if (mResource->mRelu) {
        mResource->mBuildOptions.emplace("-DRELU");
    } else if (mResource->mRelu6) {
        mResource->mBuildOptions.emplace("-DRELU6");
    }else if(mResource->mPrelu){
        mResource->mBuildOptions.emplace("-DPRELU");
    }

    if(mResource->mWeightUseBuffer){
        mResource->mBuildOptions.emplace("-DUSE_BUFFER");
    }
    
#ifdef LOG_VERBOSE
    MNN_PRINT("end ConvExecution init !\n");
#endif
}

ConvExecution::~ConvExecution() {
    // Do nothing
}

ErrorCode ConvExecution::onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
#ifdef LOG_VERBOSE
    MNN_PRINT("Start ConvExecution onResize !\n");
#endif
    mUnits.resize(1);
    auto &unit = mUnits[0];
    auto input  = inputs[0];
    auto output = outputs[0];
    
    std::vector<int> inputShape  = tensorShapeFormat(input);
    std::vector<int> outputShape = tensorShapeFormat(output);
    const int height             = outputShape.at(1);
    const int width              = outputShape.at(2);
    const int channel            = outputShape.at(3);
    
    const int inputHeight   = inputShape.at(1);
    const int inputWidth    = inputShape.at(2);
    const int inputChannels = inputShape.at(3);
    
    const int inputChannelBlocks = UP_DIV(inputChannels, 4);
    int kernelHeight = mResource->mConv2dCommonParams->kernelY();
    int kernelWidth  = mResource->mConv2dCommonParams->kernelX();
    
    auto pad = ConvolutionCommon::convolutionPad(input, output, mResource->mConv2dCommonParams);
    mPaddings[0] = pad.second;
    mPaddings[1] = pad.first;

    std::string info = std::to_string(inputChannels) + "_" + std::to_string(channel) + "_" +
                       std::to_string(kernelHeight) + "_" + std::to_string(kernelWidth) + "_" +
                       std::to_string(mResource->mStrides[0]) + "_" + std::to_string(mResource->mStrides[1]) + "_" +
                       std::to_string(mResource->mDilations[0]) + "_" + std::to_string(mResource->mDilations[1]);
    bool is1x1 = (kernelHeight == kernelWidth && kernelHeight == 1);
    if (is1x1) {
        auto padFull = ConvolutionCommon::convolutionPadFull(input, output, mResource->mConv2dCommonParams);
        const bool hasPad = (0 != std::get<0>(padFull) || 0 != std::get<1>(padFull) || 0 != std::get<2>(padFull) ||
                             0 != std::get<3>(padFull));
        info += "_pad" + std::to_string(hasPad ? 1 : 0);
        int padShapeArr[2] = {mPaddings[0], mPaddings[1]};
        int padInfoArr[4] = {mPaddings[0], mPaddings[1], inputHeight, inputWidth};
        if (mResource->mConv1x1Opt) {
            std::string kernelName = "conv_2d_1x1_mali";
            std::set<std::string> maliBuildOption = mResource->mBuildOptions;
            if (hasPad) {
                maliBuildOption.emplace("-DHAS_PAD");
            }
            unit.kernel = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d", kernelName, maliBuildOption,
                                                                          mOpenCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(unit.kernel);
            uint32_t idx            = 0;
            
            mGlobalWorkSize = {static_cast<uint32_t>(UP_DIV(outputShape.at(3), 4) * UP_DIV(outputShape.at(2), 4)),
                static_cast<uint32_t>(outputShape.at(0) * outputShape.at(1))};
            unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
            unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
            unit.kernel->get().setArg(idx++, UP_DIV(width, 4));
            unit.kernel->get().setArg(idx++, openCLImage(input));
            unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
            unit.kernel->get().setArg(idx++, openCLImage(mResource->mBias.get()));
            unit.kernel->get().setArg(idx++, openCLImage(output));
            unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
            unit.kernel->get().setArg(idx++, height);
            unit.kernel->get().setArg(idx++, width);
            if (hasPad) {
                unit.kernel->get().setArg(idx++, sizeof(padInfoArr), padInfoArr);
            }
            if(mResource->mPrelu){
                unit.kernel->get().setArg(idx++, openCLImage(mResource->mSlope.get()));
            }

            uint32_t maxWorkGroupSize =
                static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(unit.kernel));
            mLocalWorkSize =
                localWS2DDefault(mGlobalWorkSize, maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(),
                                 kernelName + info, unit.kernel, mOpenCLBackend->getCLTuneLevel(), "conv_2d")
                    .first;
            mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
        } else {
            int inputImageShape[2]  = {inputHeight, inputWidth};
            int outputImageShape[2] = {height, width};
            int stideShape[2]       = {mResource->mStrides[0], mResource->mStrides[1]};
            const int total_kernel = 2;
            std::string kernelName[total_kernel] = {"conv_2d_1x1", "conv_2d_1x1_c8h1w4"};
            int itemC[total_kernel] = {4, 8};
            int itemH[total_kernel] = {1, 1};
            int itemW[total_kernel] = {4, 4};

            // Candidate 1 (conv_2d_1x1_c8h1w4) stays untuned, as before this series.
            int actual_kernel = 1;

            std::shared_ptr<KernelWrap> kernel[total_kernel];
            std::vector<uint32_t> globalWorkSize[total_kernel];
            std::vector<uint32_t> localWorkSize[total_kernel];
            std::pair<int, int> min_cost(INT_MAX, 0); //(min_time, min_index)
            int firstBuilt = -1;
            mLocalWorkSize = {0, 0};

            for (int knl_idx = 0; knl_idx < actual_kernel; knl_idx++) {
                std::set<std::string> buildOption = mResource->mBuildOptions;
                if(itemC[knl_idx] == 8 && outputShape.at(3) % itemC[knl_idx] > 0 && outputShape.at(3) % itemC[knl_idx] <= 4){
                    buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
                }
                if (hasPad) {
                    buildOption.emplace("-DHAS_PAD");
                }
                kernel[knl_idx]        = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d", kernelName[knl_idx], buildOption, mOpenCLBackend->getPrecision());
                if (nullptr == kernel[knl_idx]) {
                    MNN_ERROR("OpenCL tuning candidate %s build failed, skip\n", kernelName[knl_idx].c_str());
                    continue;
                }
                if (firstBuilt < 0) {
                    firstBuilt = knl_idx;
                }
                uint32_t maxWorkGroupSize = static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(kernel[knl_idx]));
                
                globalWorkSize[knl_idx] = {static_cast<uint32_t>(UP_DIV(outputShape.at(3), itemC[knl_idx]) * UP_DIV(outputShape.at(2), itemW[knl_idx])), static_cast<uint32_t>(outputShape.at(0) * UP_DIV(outputShape.at(1), itemH[knl_idx]))};
                uint32_t idx            = 0;
                kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][0]);
                kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][1]);
                kernel[knl_idx]->get().setArg(idx++, openCLImage(input));
                if(mResource->mWeightUseBuffer){
                    kernel[knl_idx]->get().setArg(idx++, *mResource->mKernelBuffer.get());
                }else{
                    kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mFilter.get()));
                }
                kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mBias.get()));
                kernel[knl_idx]->get().setArg(idx++, openCLImage(output));
                kernel[knl_idx]->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
                kernel[knl_idx]->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
                kernel[knl_idx]->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
                kernel[knl_idx]->get().setArg(idx++, sizeof(stideShape), stideShape);
                kernel[knl_idx]->get().setArg(idx++, UP_DIV(width, 4));
                kernel[knl_idx]->get().setArg(idx++, UP_DIV(outputShape.at(3), 4));
                if (hasPad) {
                    kernel[knl_idx]->get().setArg(idx++, sizeof(padShapeArr), padShapeArr);
                }
                if(mResource->mPrelu){
                    kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mSlope.get()));
                }
                
                std::pair<std::vector<uint32_t>, uint32_t> retTune;
                retTune = localWS2DDefault(globalWorkSize[knl_idx], maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), kernelName[knl_idx] + info, kernel[knl_idx], mOpenCLBackend->getCLTuneLevel(), "conv_2d");
                
                //printf("conv1x1 kernel_%d = %d  [%d, %d]\n", knl_idx, retTune.second, retTune.first[0], retTune.first[1]);
                if(min_cost.first > retTune.second) {
                    min_cost.first = retTune.second;
                    min_cost.second = knl_idx;
                    mLocalWorkSize = {retTune.first[0], retTune.first[1]};
                }
            }
            if (firstBuilt < 0) {
                MNN_ERROR("ConvExecution: all tuning candidates failed to build\n");
                return NOT_SUPPORT;
            }
            int min_index  = min_cost.second;
            if (nullptr == kernel[min_index]) {
                min_index = firstBuilt;
            }
            //printf("min_index = %d  %d\n", min_index, min_cost.first);
            mGlobalWorkSize = {globalWorkSize[min_index][0], globalWorkSize[min_index][1]};
            std::set<std::string> buildOption = mResource->mBuildOptions;
            if(itemC[min_index] == 8 && outputShape.at(3) % itemC[min_index] > 0 && outputShape.at(3) % itemC[min_index] <= 4){
                buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
            }
            if (hasPad) {
                buildOption.emplace("-DHAS_PAD");
            }
            unit.kernel        = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d", kernelName[min_index], buildOption, mOpenCLBackend->getPrecision());
            OPENCL_CHECK_KERNEL(unit.kernel);

            uint32_t idx = 0;
            unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
            unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
            unit.kernel->get().setArg(idx++, openCLImage(input));
            if(mResource->mWeightUseBuffer){
                unit.kernel->get().setArg(idx++, *mResource->mKernelBuffer.get());
            }else{
                unit.kernel->get().setArg(idx++, openCLImage(mResource->mFilter.get()));
            }
            unit.kernel->get().setArg(idx++, openCLImage(mResource->mBias.get()));
            unit.kernel->get().setArg(idx++, openCLImage(output));
            unit.kernel->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
            unit.kernel->get().setArg(idx++, static_cast<int>(inputChannelBlocks));
            unit.kernel->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
            unit.kernel->get().setArg(idx++, sizeof(stideShape), stideShape);
            unit.kernel->get().setArg(idx++, UP_DIV(width, 4));
            unit.kernel->get().setArg(idx++, UP_DIV(outputShape.at(3), 4));
            if (hasPad) {
                unit.kernel->get().setArg(idx++, sizeof(padShapeArr), padShapeArr);
            }
            if(mResource->mPrelu){
                unit.kernel->get().setArg(idx++, openCLImage(mResource->mSlope.get()));
            }
            mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
        }
    } else {
        int inputImageShape[2]  = {inputHeight, inputWidth};
        int outputImageShape[2] = {height, width};
        int kernelShape[2]      = {kernelHeight, kernelWidth};
        int strideShape[2]      = {mResource->mStrides[0], mResource->mStrides[1]};
        int paddingShape[2]     = {mPaddings[0], mPaddings[1]};
        int dilationShape[2]    = {mResource->mDilations[0], mResource->mDilations[1]};
        
        const int total_kernel = 3;
        std::string kernelName[total_kernel] = {"conv_2d_c4h1w4", "conv_2d_c4h4w1", "conv_2d_c8h4w1" };
        int itemC[total_kernel] = {4, 4, 8};
        int itemH[total_kernel] = {1, 4, 4};
        int itemW[total_kernel] = {4, 1, 1};
        
        
        int actual_kernel = total_kernel;
        
        std::shared_ptr<KernelWrap> kernel[total_kernel];
        std::vector<uint32_t> globalWorkSize[total_kernel];
        std::vector<uint32_t> localWorkSize[total_kernel];
        std::pair<int, int> min_cost(INT_MAX, 0); //(min_time, min_index)
        int firstBuilt = -1;
        mLocalWorkSize = {0, 0};

        for(int knl_idx = 0; knl_idx < total_kernel; knl_idx++) {
            std::set<std::string> buildOption = mResource->mBuildOptions;
            if(itemC[knl_idx] == 8 && outputShape.at(3) % itemC[knl_idx] > 0 && outputShape.at(3) % itemC[knl_idx] <= 4){
                buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
            }
            kernel[knl_idx]        = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d", kernelName[knl_idx], buildOption, mOpenCLBackend->getPrecision());
            if (nullptr == kernel[knl_idx]) {
                MNN_ERROR("OpenCL tuning candidate %s build failed, skip\n", kernelName[knl_idx].c_str());
                continue;
            }
            if (firstBuilt < 0) {
                firstBuilt = knl_idx;
            }
            uint32_t maxWorkGroupSize = static_cast<uint32_t>(mOpenCLBackend->getOpenCLRuntime()->getMaxWorkGroupSize(kernel[knl_idx]));
            
            globalWorkSize[knl_idx] = {static_cast<uint32_t>(UP_DIV(outputShape.at(3), itemC[knl_idx]) * UP_DIV(outputShape.at(2), itemW[knl_idx])), static_cast<uint32_t>(outputShape.at(0) * UP_DIV(outputShape.at(1), itemH[knl_idx]))};
            uint32_t idx            = 0;
            cl_int ret = CL_SUCCESS;
            ret |= kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][0]);
            ret |= kernel[knl_idx]->get().setArg(idx++, globalWorkSize[knl_idx][1]);
            ret |= kernel[knl_idx]->get().setArg(idx++, openCLImage(input));
            if(mResource->mWeightUseBuffer){
                ret |= kernel[knl_idx]->get().setArg(idx++, openCLBuffer(mResource->mFilter.get()));
            }else{
                ret |= kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mFilter.get()));
            }
            ret |= kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mBias.get()));
            ret |= kernel[knl_idx]->get().setArg(idx++, openCLImage(output));
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, inputChannelBlocks);
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(kernelShape), kernelShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(strideShape), strideShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(paddingShape), paddingShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, sizeof(dilationShape), dilationShape);
            ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(width, itemW[knl_idx]));
            ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(outputShape.at(3), 4));
            ret |= kernel[knl_idx]->get().setArg(idx++, UP_DIV(height, itemH[knl_idx]));
            if(mResource->mPrelu){
                ret |= kernel[knl_idx]->get().setArg(idx++, openCLImage(mResource->mSlope.get()));
            }
            MNN_CHECK_CL_SUCCESS(ret, "setArg ConvExecution Kernel Select");
            
            std::pair<std::vector<uint32_t>, uint32_t> retTune;
            retTune = localWS2DDefault(globalWorkSize[knl_idx], maxWorkGroupSize, mOpenCLBackend->getOpenCLRuntime(), kernelName[knl_idx] + info, kernel[knl_idx], mOpenCLBackend->getCLTuneLevel(), "conv_2d");
            
            if(min_cost.first > retTune.second) {
                min_cost.first = retTune.second;
                min_cost.second = knl_idx;
                mLocalWorkSize = {retTune.first[0], retTune.first[1]};
            }
        }
        if (firstBuilt < 0) {
            MNN_ERROR("ConvExecution: all tuning candidates failed to build\n");
            return NOT_SUPPORT;
        }
        int min_index  = min_cost.second;
        if (nullptr == kernel[min_index]) {
            min_index = firstBuilt;
        }
        mGlobalWorkSize = {globalWorkSize[min_index][0], globalWorkSize[min_index][1]};
        std::set<std::string> buildOption = mResource->mBuildOptions;
        if(itemC[min_index] == 8 && outputShape.at(3) % itemC[min_index] > 0 && outputShape.at(3) % itemC[min_index] <= 4){
            buildOption.emplace("-DCHANNEL_BOUNDARY_PROTECT");
        }
        unit.kernel        = mOpenCLBackend->getOpenCLRuntime()->buildKernel("conv_2d", kernelName[min_index], buildOption, mOpenCLBackend->getPrecision());
        OPENCL_CHECK_KERNEL(unit.kernel);

        uint32_t idx            = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[0]);
        ret |= unit.kernel->get().setArg(idx++, mGlobalWorkSize[1]);
        ret |= unit.kernel->get().setArg(idx++, openCLImage(input));
        if(mResource->mWeightUseBuffer){
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(mResource->mFilter.get()));
        }else{
            ret |= unit.kernel->get().setArg(idx++, openCLImage(mResource->mFilter.get()));
        }
        ret |= unit.kernel->get().setArg(idx++, openCLImage(mResource->mBias.get()));
        ret |= unit.kernel->get().setArg(idx++, openCLImage(output));
        ret |= unit.kernel->get().setArg(idx++, sizeof(inputImageShape), inputImageShape);
        ret |= unit.kernel->get().setArg(idx++, inputChannelBlocks);
        ret |= unit.kernel->get().setArg(idx++, sizeof(outputImageShape), outputImageShape);
        ret |= unit.kernel->get().setArg(idx++, sizeof(kernelShape), kernelShape);
        ret |= unit.kernel->get().setArg(idx++, sizeof(strideShape), strideShape);
        ret |= unit.kernel->get().setArg(idx++, sizeof(paddingShape), paddingShape);
        ret |= unit.kernel->get().setArg(idx++, sizeof(dilationShape), dilationShape);
        ret |= unit.kernel->get().setArg(idx++, UP_DIV(width, itemW[min_index]));
        ret |= unit.kernel->get().setArg(idx++, UP_DIV(outputShape.at(3), 4));
        ret |= unit.kernel->get().setArg(idx++, UP_DIV(height, itemH[min_index]));
        if(mResource->mPrelu){
            ret |= unit.kernel->get().setArg(idx++, openCLImage(mResource->mSlope.get()));
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg ConvExecution");
        mOpenCLBackend->recordKernel2d(unit.kernel, mGlobalWorkSize, mLocalWorkSize);
    }

    unit.globalWorkSize = {mGlobalWorkSize[0], mGlobalWorkSize[1]};
    unit.localWorkSize = {mLocalWorkSize[0], mLocalWorkSize[1]};
#ifdef LOG_VERBOSE
    MNN_PRINT("end ConvExecution onResize !\n");
#endif
    return NO_ERROR;
}

class ConvolutionCreator : public OpenCLBackend::Creator {
public:
    virtual ~ConvolutionCreator() = default;
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                const MNN::Op *op, Backend *backend) const override {
        auto conv2D = op->main_as_Convolution2D();
        std::vector<int> inputShape  = tensorShapeFormat(inputs[0]);
        const int inputChannels = inputShape.at(3);
#if defined(MNN_LOW_MEMORY) && not defined(MNN_OPENCL_BUFFER_CLOSED)
        if (static_cast<OpenCLBackend *>(backend)->getMemory() == BackendConfig::Memory_Low){
            auto conv2dParams = op->main_as_Convolution2D();
            if (conv2dParams->quanParameter() != nullptr) {
                if (((conv2dParams->quanParameter()->type() == 4) ||
                     (conv2dParams->quanParameter()->type() == 1) ||
                     (conv2dParams->quanParameter()->type() == 2))) {
                    if ((1 == conv2dParams->quanParameter()->type() || 2 == conv2dParams->quanParameter()->type()) && conv2dParams->quanParameter()->has_scaleInt()) {
                        // Don't support IDST-int8 because of error
                        return nullptr;
                    }
                    OPENCL_CREATOR_CHECK(new ConvLowMemoryExecution(inputs, outputs, op, backend));
                } else {
                    //MNN_ERROR("OpenCL Conv buf low memory init error. For Opencl Backend, only support low memory mode of int8 or int4 dequantization currently.\n");
                    return nullptr;
                }
            }
        }
#endif
        if(op->main_as_Convolution2D()->common()->group() > 1){
            // Don't support group > 1 now
            return nullptr;
        }
        
        if (inputs.size() > 1) {
            return nullptr;
        }
        if (nullptr != op->main_as_Convolution2D()->quanParameter()) {
            auto quan = op->main_as_Convolution2D()->quanParameter();
            if (1 == quan->type() || 2 == quan->type()) {
                if (quan->has_scaleInt()) {
                    // Don't support IDST-int8 because of error
                    return nullptr;
                }
            }
        }
        auto clBackend = static_cast<OpenCLBackend *>(backend);
        int maxWidth  = clBackend->getOpenCLRuntime()->getMaxImage2DSize()[0];
        int maxHeight = clBackend->getOpenCLRuntime()->getMaxImage2DSize()[1];
        if (ConvWinograd::valid(conv2D->common(), inputs[0], outputs[0], maxWidth, maxHeight, 8192,
                                clBackend->fpBytes(), clBackend->getMemory())) {
            OPENCL_CREATOR_CHECK(new ConvWinograd(op, backend));
        }
        
        OPENCL_CREATOR_CHECK(new ConvExecution(inputs, outputs, op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR(ConvolutionCreator, OpType_Convolution, IMAGE);

} // namespace OpenCL
} // namespace MNN
