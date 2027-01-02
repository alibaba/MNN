//
//  CPUPoolInt8.cpp
//  MNN
//
//  Created by MNN on 2019/06/10.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/cpu/CPUPoolInt8.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"
#include <math.h>
#ifdef MNN_USE_NEON
#include <arm_neon.h>
#endif
#include "compute/Int8FunctionsOpt.h"
#include "core/Concurrency.h"
#include "backend/cpu/compute/CommonOptFunction.h"

namespace MNN {

static void poolingAvgNC16HW16Int8(const CoreInt8Functions* core, const Tensor* src, Tensor* dst, int strideX,
                                   int strideY, int kernelX, int kernelY, int padLeft, int padTop, int padRight,
                                   int padBottom, bool includePadding, const int* zeroPoint) {
    constexpr int pack = 16;
    const int inputHeight = src->height();
    const int inputWidth = src->width();
    const int outputHeight = dst->height();
    const int outputWidth = dst->width();
    const size_t planes = src->batch() * UP_DIV(dst->channel(), pack);
    for (size_t plane = 0; plane < planes; ++plane) {
        auto input = src->host<int8_t>() + plane * inputHeight * inputWidth * pack;
        auto output = dst->host<int8_t>() + plane * outputHeight * outputWidth * pack;
        for (int oy = 0; oy < outputHeight; ++oy) {
            const int iy = oy * strideY - padTop;
            const int sy = std::max(iy, 0);
            const int height = std::min(iy + kernelY, inputHeight) - sy;
            // Padding contributes to the divisor, but any extra overhang from ceil mode does not.
            const int countY = includePadding ? std::min(kernelY, inputHeight + padBottom - iy) : height;
            for (int ox = 0; ox < outputWidth;) {
                const int ix = ox * strideX - padLeft;
                const int sx = std::max(ix, 0);
                const int width = std::min(ix + kernelX, inputWidth) - sx;
                const int countX = includePadding ? std::min(kernelX, inputWidth + padRight - ix) : width;
                auto dstPtr = output + (static_cast<size_t>(oy) * outputWidth + ox) * pack;
                // Group adjacent windows with the same horizontal overlap.
                int span = 1;
                if (width == kernelX && kernelX > 0) {
                    span = std::min(outputWidth - ox, (inputWidth - sx - kernelX) / strideX + 1);
                }
                const bool empty = height <= 0 || width <= 0;
                auto srcPtr = empty ? nullptr : input + (static_cast<size_t>(sy) * inputWidth + sx) * pack;
                const int64_t count = static_cast<int64_t>(countX) * countY;
                if (empty || width != countX || height != countY) {
                    core->MNNAvgPoolInt8WithPadding(dstPtr, srcPtr, span, inputWidth, width, height, strideX, count,
                                                    zeroPoint);
                } else {
                    core->MNNAvgPoolInt8(dstPtr, srcPtr, span, inputWidth, width, height, strideX, 0,
                                         (1 << 24) / count);
                }
                ox += span;
            }
        }
    }
}

static void poolingMaxNC16HW16Int8(void poolfunc(int8_t*, int8_t*, size_t, size_t, size_t, size_t, size_t), const Tensor *src, Tensor *dst, int stridesx, int stridesy, int kernelx, int kernely, int paddingx, int paddingy)
{
    const int inputHeight = src->height();
    const int inputWidth = src->width();
    const int outputHeight = dst->height();
    const int outputWidth = dst->width();
    const int channel = dst->channel();
    const int batchsize = src->batch();
    int pack = 16;
    int thred0 = UP_DIV(paddingx, stridesx);
    int thred1 = inputWidth + paddingx - kernelx;
    thred1 = UP_DIV(thred1, stridesx);     // ix + kernelx >= inputWidth;

    const auto srcPtr = src->host<int8_t>();
    auto dstPtr       = dst->host<int8_t>();

    const int channel16 = UP_DIV(channel, pack);
    for (int oc = 0; oc < channel16; ++oc){
        for(int ob = 0; ob < batchsize; ++ob){
            for (int oy = 0; oy < outputHeight; ++oy) {

                int iy = oy * stridesy - paddingy;
                const int kernely_ = std::min(iy + kernely, inputHeight) - std::max(iy, 0);
                iy = std::max(iy, 0);
                int ox = 0;
                for (ox = 0; ox < thred0; ++ox) { // ix < 0;
                    int ix = ox * stridesx - paddingx;
                    const int kernelx_ = std::min(ix + kernelx, inputWidth) - std::max(ix, 0);
                    ix = std::max(ix, 0);

                    const int indexOutput = pack* (ox + outputWidth * (oy + outputHeight * (ob + batchsize * oc)));
                    const int indexInput = pack * (ix + inputWidth * (iy + inputHeight * (ob + batchsize * oc)));
                    int8_t* dstCur = dstPtr + indexOutput;
                    int8_t* srcCur = srcPtr + indexInput;

                    poolfunc(dstCur, srcCur, 1, inputWidth, kernelx_, kernely_, stridesx);

                } // ix < 0;

                // ix > 0 && ix + kernelx < inputWidth;
                if (thred1 - thred0 > 0) {
                    int ix = ox * stridesx - paddingx;
                    const int kernelx_ = std::min(ix + kernelx, inputWidth) - std::max(ix, 0);
                    ix = std::max(ix, 0);

                    const int indexOutput = pack * (ox + outputWidth * (oy + outputHeight * (ob + batchsize * oc)));
                    const int indexInput = pack * (ix + inputWidth * (iy + inputHeight * (ob + batchsize * oc)));

                    int8_t* dstCur = dstPtr + indexOutput;
                    int8_t* srcCur = srcPtr + indexInput;

                    poolfunc(dstCur, srcCur, thred1 - thred0, inputWidth, kernelx_, kernely_, stridesx);
                }

                for (ox = thred1; ox < outputWidth; ++ox) { // ix + kernelx > inputWidth;
                    int ix = ox * stridesx - paddingx;
                    const int kernelx_ = std::min(ix + kernelx, inputWidth) - std::max(ix, 0);
                    ix = std::max(ix, 0);

                    const int indexOutput = pack* (ox + outputWidth * (oy + outputHeight * (ob + batchsize * oc)));
                    const int indexInput = pack * (ix + inputWidth * (iy + inputHeight * (ob + batchsize * oc)));
                    int8_t* dstCur = dstPtr + indexOutput;
                    int8_t* srcCur = srcPtr + indexInput;

                    poolfunc(dstCur, srcCur, 1, inputWidth, kernelx_, kernely_, stridesx);

                }
            }
        }
    }
}

CPUPoolInt8::CPUPoolInt8(Backend *backend, const Pool *parameter) : Execution(backend), mParameter(parameter) {
}

ErrorCode CPUPoolInt8::onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    const auto input = inputs[0];
    auto output      = outputs[0];

    auto core = static_cast<CPUBackend*>(backend())->int8Functions();

    int strideWidth  = mParameter->strideX();
    int strideHeight = mParameter->strideY();
    int padWidth     = mParameter->padX();
    int padHeight    = mParameter->padY();
    auto padType = mParameter->padType();
    int kernelWidth  = mParameter->kernelX();
    int kernelHeight = mParameter->kernelY();

    const int inputWidth   = input->width();
    const int inputHeight  = input->height();
    const int outputWidth  = output->width();
    const int outputHeight = output->height();

    if (mParameter->type() != PoolType_AVEPOOL) {
        kernelWidth = std::min(kernelWidth, inputWidth);
        kernelHeight = std::min(kernelHeight, inputHeight);
    }
    if (mParameter->isGlobal()) {
        kernelWidth  = inputWidth;
        kernelHeight = inputHeight;
        strideWidth  = inputWidth;
        strideHeight = inputHeight;
        padWidth     = 0;
        padHeight    = 0;
    }
    int padRight = padWidth;
    int padBottom = padHeight;
    if (padType == PoolPadType_SAME) {
        int padNeededWidth  = (outputWidth - 1) * strideWidth + kernelWidth - inputWidth;
        int padNeededHeight = (outputHeight - 1) * strideHeight + kernelHeight - inputHeight;
        padWidth            = padNeededWidth > 0 ? padNeededWidth / 2 : 0;
        padHeight           = padNeededHeight > 0 ? padNeededHeight / 2 : 0;
        padRight = std::max(0, padNeededWidth - padWidth);
        padBottom = std::max(0, padNeededHeight - padHeight);
    }
    if (!mParameter->isGlobal() && mParameter->pads() != nullptr && padType == PoolPadType_CAFFE) {
        if (mParameter->pads()->size() == 4) {
            padHeight = mParameter->pads()->data()[0];
            padWidth = mParameter->pads()->data()[1];
            padBottom = mParameter->pads()->data()[2];
            padRight = mParameter->pads()->data()[3];
        }
        // As in CPUPool, explicit ONNX pads default to excluding padding.
        padType = PoolPadType_VALID;
    }

    const int channel = input->channel();

    mThreadFunction = [=](const Tensor *src, Tensor *dst) {
        poolingMaxNC16HW16Int8(core->MNNMaxPoolInt8, src, dst, strideWidth, strideHeight, kernelWidth, kernelHeight, padWidth, padHeight);
    };
    if (mParameter->type() == MNN::PoolType_AVEPOOL) {
        const auto countType = mParameter->countType();
        const bool includePadding = countType == AvgPoolCountType_INCLUDE_PADDING ||
                                    (countType == AvgPoolCountType_DEFAULT && padType == PoolPadType_CAFFE);
        const auto desc = TensorUtils::getDescribe(input);
        const bool quantized = desc->applyQuant && desc->quantAttr;
        const int zeroPoint = quantized ? static_cast<int>(desc->quantAttr->zero) : 0;
        mThreadFunction = [=](const Tensor* src, Tensor* dst) {
            poolingAvgNC16HW16Int8(core, src, dst, strideWidth, strideHeight, kernelWidth, kernelHeight, padWidth,
                                   padHeight, padRight, padBottom, includePadding, quantized ? &zeroPoint : nullptr);
        };
    }

    mInputTemp.reset(Tensor::createDevice<int8_t>({input->batch(), inputHeight, inputWidth, UP_DIV(channel, 16) * 16}));
    mOutputTemp.reset(Tensor::createDevice<int8_t>({output->batch(), outputHeight, outputWidth, UP_DIV(channel, 16) * 16}));

    bool allocSucc = backend()->onAcquireBuffer(mInputTemp.get(), Backend::DYNAMIC);
    allocSucc      = allocSucc && backend()->onAcquireBuffer(mOutputTemp.get(), Backend::DYNAMIC);
    if (!allocSucc) {
        return OUT_OF_MEMORY;
    }

    backend()->onReleaseBuffer(mInputTemp.get(), Backend::DYNAMIC);
    backend()->onReleaseBuffer(mOutputTemp.get(), Backend::DYNAMIC);
    return NO_ERROR;
}

ErrorCode CPUPoolInt8::onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    auto input  = inputs[0];
    auto output = outputs[0];
    auto channel_input = input->channel();
    auto plane_in = input->width() * input->height() * input->batch();
    auto plane_out = output->width() * output->height() * output->batch();
    auto core = static_cast<CPUBackend*>(backend())->functions();
    auto depth = UP_DIV(channel_input, core->pack);

    if (core->pack == 8) {
        MNNPackC2Origin(mInputTemp.get()->host<double>(), input->host<double>(), plane_in, depth, plane_in);
        mThreadFunction(mInputTemp.get(), mOutputTemp.get());
        MNNUnpackC2Origin(output->host<double>(), mOutputTemp.get()->host<double>(), plane_out, depth, plane_out);
    }
    else if (core->pack == 4) {
        MNNPackC4Origin(mInputTemp.get()->host<float>(), input->host<float>(), plane_in, depth, plane_in);
        mThreadFunction(mInputTemp.get(), mOutputTemp.get());
        MNNUnpackC4Origin(output->host<float>(), mOutputTemp.get()->host<float>(), plane_out, depth, plane_out);
    }
    else if (core->pack == 16) {
        mThreadFunction(input, output);
    }
    return NO_ERROR;
}


} // namespace MNN
