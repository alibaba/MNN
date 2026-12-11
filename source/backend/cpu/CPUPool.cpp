//
//  CPUPool.cpp
//  MNN
//
//  Created by MNN on 2018/07/15.
//  Copyright © 2018, Alibaba Group Holding Limited
//
#include "backend/cpu/CPUBackend.hpp"
#include "core/Concurrency.h"
#include "backend/cpu/CPUPool.hpp"
#include "backend/cpu/CPUPoolInt8.hpp"
#include "compute/CommonOptFunction.h"
#include "math/Vec.hpp"
#include "core/TensorUtils.hpp"

using Vec4 = MNN::Math::Vec<float, 4>;
using Vec16 = MNN::Math::Vec<int8_t, 16>;

namespace MNN {

class CPUPool : public Execution {
public:
    CPUPool(Backend* b, const Pool* parameter, void* func, int bytes, bool returnRedice, bool isAverage = false)
        : MNN::Execution(b), mParameter(parameter) {
        if(returnRedice){
            mComputeRedice = (decltype(mComputeRedice))func;
        } else if (isAverage) {
            mComputeAvg = (decltype(mComputeAvg))func;
        } else {
            mCompute = (decltype(mCompute))func;
        }
        mBytes = bytes;
    }
    virtual ~CPUPool() = default;
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override {
        auto layer       = mParameter;
        int strideWidth  = layer->strideX();
        int strideHeight = layer->strideY();
        int padWidth     = layer->padX();
        int padHeight    = layer->padY();
        int padRight = padWidth;
        int padBottom = padHeight;
        auto core   = static_cast<CPUBackend*>(backend())->functions();
        
        // edit const if global
        auto input       = inputs[0];
        auto output      = outputs[0];
        int kernelWidth  = layer->kernelX();
        int kernelHeight = layer->kernelY();
        if (layer->isGlobal()) {
            kernelWidth  = input->width();
            kernelHeight = input->height();
            strideWidth  = input->width();
            strideHeight = input->height();
            padWidth     = 0;
            padHeight    = 0;
            padRight = 0;
            padBottom = 0;
        }
        if (layer->padType() == PoolPadType_SAME) {
            int padNeededWidth  = (output->width() - 1) * strideWidth + kernelWidth - input->width();
            int padNeededHeight = (output->height() - 1) * strideHeight + kernelHeight - input->height();
            padWidth            = padNeededWidth > 0 ? padNeededWidth / 2 : 0;
            padHeight           = padNeededHeight > 0 ? padNeededHeight / 2 : 0;
            padRight = padNeededWidth > 0 ? padNeededWidth - padWidth : 0;
            padBottom = padNeededHeight > 0 ? padNeededHeight - padHeight : 0;
        } else if (layer->padType() == PoolPadType_VALID) {
            padWidth = padHeight = 0;
            padRight = padBottom = 0;
        }
        auto totalDepth        = input->batch() * UP_DIV(input->channel(), core->pack);
        auto inputPlaneStride  = core->pack * input->width() * input->height();
        auto outputPlaneStride = core->pack * output->width() * output->height();
        int threadNumber       = ((CPUBackend *)backend())->threadNumber();
        auto padType           = layer->padType();
        auto countType         = layer->countType();
        if (!layer->isGlobal() && layer->pads() != nullptr && padType == PoolPadType_CAFFE) {
            if (layer->pads()->size() == 4) {
                padHeight = layer->pads()->data()[0];
                padWidth = layer->pads()->data()[1];
                padBottom = layer->pads()->data()[2];
                padRight = layer->pads()->data()[3];
            }
        }
        if(outputs.size() == 2){
            mFunction = std::make_pair(threadNumber, [=](int tId) {
                for (int channel = (int)tId; channel < totalDepth; channel += threadNumber) {
                    auto inputData         = input->host<uint8_t>();
                    auto outputData        = output->host<uint8_t>();
                    auto rediceData        = outputs[1]->host<uint8_t>();
                    // run
                    mComputeRedice(inputData + channel * inputPlaneStride * mBytes, input->width(), input->height(),
                             outputData + outputPlaneStride * channel * mBytes, output->width(), output->height(), kernelWidth,
                             kernelHeight, strideWidth, strideHeight, padWidth, padHeight, padType, countType, rediceData + outputPlaneStride * channel * mBytes);
                }
            });
        }else{
            mFunction = std::make_pair(threadNumber, [=](int tId) {
                for (int channel = (int)tId; channel < totalDepth; channel += threadNumber) {
                    auto inputData         = input->host<uint8_t>();
                    auto outputData        = output->host<uint8_t>();
                    // run
                    if (mComputeAvg) {
                        mComputeAvg(inputData + channel * inputPlaneStride * mBytes, input->width(), input->height(),
                                    outputData + outputPlaneStride * channel * mBytes, output->width(),
                                    output->height(), kernelWidth, kernelHeight, strideWidth, strideHeight, padWidth,
                                    padHeight, padRight, padBottom, padType, countType);
                    } else {
                        mCompute(inputData + channel * inputPlaneStride * mBytes, input->width(), input->height(),
                                 outputData + outputPlaneStride * channel * mBytes, output->width(), output->height(),
                                 kernelWidth, kernelHeight, strideWidth, strideHeight, padWidth, padHeight, padType,
                                 countType);
                    }
                }
            });
        }
        return NO_ERROR;
    }
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override {
        MNN_CONCURRENCY_BEGIN(tId, mFunction.first) {
            mFunction.second((int)tId);
        }
        MNN_CONCURRENCY_END();
        return NO_ERROR;
    }

private:
    const Pool *mParameter;
    void (*mCompute)(const void* channelInput, int inputWidth, int inputHeight, void* channelOutput, int outputWidth,
                     int outputHeight, int kernelWidth, int kernelHeight, int strideWidth, int strideHeight,
                     int padWidth, int padHeight, int padType, int countType) = nullptr;
    void (*mComputeAvg)(const void* channelInput, int inputWidth, int inputHeight, void* channelOutput, int outputWidth,
                        int outputHeight, int kernelWidth, int kernelHeight, int strideWidth, int strideHeight,
                        int padWidth, int padHeight, int padRight, int padBottom, int padType, int countType) = nullptr;
    void (*mComputeRedice)(const void* channelInput, int inputWidth, int inputHeight, void* channelOutput,
                           int outputWidth, int outputHeight, int kernelWidth, int kernelHeight, int strideWidth,
                           int strideHeight, int padWidth, int padHeight, int padType, int countType,
                           void* rediceOutput) = nullptr;
    std::pair<int, std::function<void(int)> > mFunction;
    int mBytes;
};
class CPUPoolCreator : public CPUBackend::Creator {
public:
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
                                const MNN::Op *op, Backend *backend) const override {
        void* func = nullptr;
        bool returnRedice = false;
        
        bool useInt8Pool = false;
        useInt8Pool = CPUBackend::getDataType(inputs[0]) == DataType_DT_INT8 || inputs[0]->getType().bytes() == 1;
        useInt8Pool &= (CPUBackend::getDataType(outputs[0]) == DataType_DT_INT8 || outputs[0]->getType().bytes() == 1);
        if (useInt8Pool) {
            return new CPUPoolInt8(backend, op->main_as_Pool());
        }
        if (inputs[0]->getType() == halide_type_of<int8_t>()) {
            if (op->main_as_Pool()->type() == PoolType_AVEPOOL) {
                func = (void*)(poolingAvg<int8_t, Vec16, 4>);
            } else {
                func = (void*)(poolingMax<int8_t, Vec16, 4, -128>);
            }
            return new CPUPool(backend, op->main_as_Pool(), func, 1, returnRedice,
                               op->main_as_Pool()->type() == PoolType_AVEPOOL);
        }
        auto core = static_cast<CPUBackend*>(backend)->functions();
        if (op->main_as_Pool()->type() == PoolType_AVEPOOL) {
            func = (void*)(core->MNNPoolingAvg);
            return new CPUPool(backend, op->main_as_Pool(), func, core->bytes, false, true);
        } else {
            func = (void*)(core->MNNPoolingMax);
            if(outputs.size() == 2){
                func = (void*)(core->MNNPoolingMaxWithRedice);
                returnRedice = true;
            }
        }
        return new CPUPool(backend, op->main_as_Pool(), func, core->bytes, returnRedice);
    }
};

REGISTER_CPU_OP_CREATOR(CPUPoolCreator, OpType_Pooling);

} // namespace MNN
