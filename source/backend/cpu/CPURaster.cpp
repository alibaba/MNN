//
//  CPURaster.cpp
//  MNN
//
//  Created by MNN on b'2020/04/02'.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "CPURaster.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#if defined(__riscv) && defined(MNN_USE_RVV)
#include "riscv/rvv/MNNRvvC4Functions.hpp"
#endif
#include "compute/CommonOptFunction.h"
#include "CPUTensorConvert.hpp"
#include "math/Vec.hpp"
#include "core/Concurrency.h"
#include "compute/ConvOpt.h"
#include "CPUMatMul.hpp"
#include "CPUUnary.hpp"
#include "CPUBinary.hpp"
#include "core/BufferAllocator.hpp"
#include "CPUResizeCache.hpp"

using Vec4 = MNN::Math::Vec<float, 4>;
namespace MNN {
typedef void (*FP16ToFP32)(const int16_t* src, float* dst, size_t size);
typedef void (*FP32ToFP16)(const float* src, int16_t* dst, size_t size);
struct ReduceInfo {
    int reduceMask[3] = {0, 0, 0};
    int reduceNum = 0;
    int reduceIndex[3];
    int normalIndex[3];
    int normalNum = 0;
    bool compute(const Tensor::InsideDescribe::Region& slice) {
        normalNum = 0;
        reduceNum = 0;
        for (int i=0; i<3; ++i) {
            if (slice.size[i] > 1 && slice.dst.stride[i] == 0) {
                reduceMask[i] = 1;
                reduceIndex[reduceNum] = i;
                reduceNum ++;
            } else {
                MNN_ASSERT(normalNum < 3);
                normalIndex[normalNum] = i;
                normalNum++;
            }
        }
        if (0 == reduceNum) {
            return false;
        }
        return true;
    }
};

static void _transpose(int32_t* dstO, const int32_t* srcO, const Tensor::InsideDescribe::Region& region, int bytes) {
    int dims[4], keepDim = -1;
    for (int i = 0; i < 3; i++) {
        if (region.src.stride[i] == 1 && region.size[i] != 1) {
            dims[1] = region.size[i];
            dims[3] = region.dst.stride[i];
        }else if (region.dst.stride[i] == 1 && region.size[i] != 1) {
            dims[0] = region.size[i];
            dims[2] = region.src.stride[i];
        } else {
            keepDim = i;
        }
    }
    if (bytes == 4) {
        for (int z=0; z<region.size[keepDim]; ++z) {
            auto srcZ = srcO + region.src.stride[keepDim] * z;
            auto dstZ = dstO + region.dst.stride[keepDim] * z;
            MNNTranspose32Bit(dstZ, srcZ, dims);
        }
        return;
    }
    if (bytes == 2) {
        auto srcH = reinterpret_cast<const int16_t*>(srcO);
        auto dstH = reinterpret_cast<int16_t*>(dstO);
        for (int z = 0; z < region.size[keepDim]; ++z) {
            auto srcZ = srcH + region.src.stride[keepDim] * z;
            auto dstZ = dstH + region.dst.stride[keepDim] * z;
            MNNTranspose16Bit(dstZ, srcZ, dims);
        }
        return;
    }
}
typedef void (*BlitProc)(uint8_t* dstO, const uint8_t* srcO, int size, int stride, int ds);

static void _4BitcopyWithStrideC4(uint8_t* dstO, const uint8_t* srcO, int size, int stride, int ds) {
    auto src = (float*)srcO;
    auto dst = (float*)dstO;
    for (int i=0; i<size; ++i) {
        Vec4::save(dst, Vec4::load(src));
        src+= (4 * stride);
        dst+= (4 * ds);
    }
}

static void _2BitcopyWithStrideC4(uint8_t* dstO, const uint8_t* srcO, int size, int stride, int ds) {
    auto src = (uint64_t*)srcO;
    auto dst = (uint64_t*)dstO;
    for (int i=0; i<size; ++i) {
        *dst = *src;
        src+=stride;
        dst+=ds;
    }
}

void CPURaster::executeFaster(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
    auto input = inputs[0];
    auto output = outputs[0];
    auto bytes = CPUBackend::getBytes(backend(), output);
    auto core = static_cast<const CPUBackend*>(backend())->functions();
    int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
    auto byteC4 = bytes * core->pack;
    auto C4proc = core->MNN4BitcopyWithStride;
    switch (byteC4) {
        case 16:
            C4proc = _4BitcopyWithStrideC4;
#if defined(__riscv) && defined(MNN_USE_RVV)
            if (core->supportRVV && core->pack == 4) {
                C4proc = MNNBlitC4_RVV;
            }
#endif
            break;
        case 8:
            C4proc = _2BitcopyWithStrideC4;
            break;
        case 4:
            C4proc = core->MNN4BitcopyWithStride;
            break;
        default:
            C4proc = core->MNNSelectBlitFunction(byteC4);
            break;
    }
    if (!mUseThreads) {
        threadNum = 1;
    }
    mTasks.emplace_back(std::make_pair([threadNum, this, output, bytes, C4proc, byteC4](int tId) {
        for (int u=(int)tId; u<mFastBlit.size(); u+=threadNum) {
            auto& iter = mFastBlit[u];
            if (iter.first->host<uint8_t>() == nullptr) {
                // Avoid crash when has zero shape input blit
                continue;
            }
            auto& slice = iter.second;
            //Offset use byte
            auto srcPtr = iter.first->host<uint8_t>() + slice.src.offset * bytes;
            auto dstPtr = output->host<uint8_t>() + slice.dst.offset * bytes;
            if (slice.src.stride[1] == slice.size[2] && slice.dst.stride[1] == slice.size[2] && slice.src.stride[2] == 1) {
                for (int z=0; z<slice.size[0]; ++z) {
                    auto srcZ = srcPtr + z * slice.src.stride[0] * byteC4;
                    auto dstZ = dstPtr + z * slice.dst.stride[0] * byteC4;
                    ::memcpy(dstZ, srcZ, slice.size[1] * slice.src.stride[1] * byteC4);
                }
                continue;
            }
            if (1 == slice.src.stride[2] && 1 == slice.dst.stride[2]) {
                for (int z=0; z<slice.size[0]; ++z) {
                    auto srcZ = srcPtr + z * slice.src.stride[0] * byteC4;
                    auto dstZ = dstPtr + z * slice.dst.stride[0] * byteC4;
                    for (int y=0; y<slice.size[1]; ++y) {
                        auto srcY = srcZ + y * slice.src.stride[1] * byteC4;
                        auto dstY = dstZ + y * slice.dst.stride[1] * byteC4;
                        ::memcpy(dstY, srcY, slice.size[2] * byteC4);
                    }
                }
                continue;
            }
            for (int z=0; z<slice.size[0]; ++z) {
                auto srcZ = srcPtr + z * slice.src.stride[0] * byteC4;
                auto dstZ = dstPtr + z * slice.dst.stride[0] * byteC4;
                for (int y=0; y<slice.size[1]; ++y) {
                    auto srcY = srcZ + y * slice.src.stride[1] * byteC4;
                    auto dstY = dstZ + y * slice.dst.stride[1] * byteC4;
                    C4proc(dstY, srcY, slice.size[2], slice.src.stride[2], slice.dst.stride[2]);
                }
            }
        }
    }, threadNum));
}

static BlitProc _selectUnitProc(int bytes, int stride, int ds) {
    auto core = MNNGetCoreFunctions();
    auto proc = core->MNN1BitcopyFast;
    switch (bytes) {
        case 4:
            if (ds == 1 && (stride == 1 || stride == 0)) {
                proc = core->MNN4BitcopyFast;
            } else {
                proc = core->MNN4BitcopyWithStride;
            }
            break;
        case 2:
            if (ds == 1 && (stride == 1 || stride == 0)) {
                proc = core->MNN2BitcopyFast;
            } else {
                proc = core->MNN2BitcopyWithStride;
            }
            break;
        case 1:
            if (ds == 1 && (stride == 1 || stride == 0)) {
                proc = core->MNN1BitcopyFast;
            } else {
                proc = core->MNN1BitcopyWithStride;
            }
            break;
        default:
            MNN_ASSERT(false);
            break;
    }
    return proc;
}
static void _zero(const Tensor::InsideDescribe::Region& slice, int bytes, uint8_t* dstPtr) {
    for (int z=0; z<slice.size[0]; ++z) {
        auto dstZ = dstPtr + (z) * slice.dst.stride[0] * bytes;
        for (int y=0; y<slice.size[1]; ++y) {
            auto dstY = dstZ + y * slice.dst.stride[1] * bytes;
            ::memset(dstY, 0, slice.size[2] * bytes);
        }
    }
}
static bool _reduceblit(const Tensor::InsideDescribe::Region& slice, int bytes, const uint8_t* srcPtr, uint8_t* dstPtr, FP16ToFP32 funcFp16ToFp32 = nullptr, FP32ToFP16 funcFp32ToFp16 = nullptr) {
    ReduceInfo reduceInfo;
    reduceInfo.compute(slice);
    auto normalIndex = reduceInfo.normalIndex;
    auto reduceIndex = reduceInfo.reduceIndex;
    switch (reduceInfo.reduceNum) {
        case 3:
        {
            float summer = 0.0f;
            float fp32Buffer[1];
            for (int z=0; z<slice.size[0]; ++z) {
                auto srcZ = srcPtr + z * slice.src.stride[0] * bytes;
                for (int y=0; y<slice.size[1]; ++y) {
                    auto srcY = srcZ + y * slice.src.stride[1] * bytes;
                    for (int x=0; x<slice.size[2]; ++x) {
                        auto S = (float*)srcY;
                        if (bytes == 2) {
                            funcFp16ToFp32((int16_t*)srcY, fp32Buffer, 1);
                            S = fp32Buffer;
                        }
                        summer += S[slice.src.stride[2] * x];
                    }
                }
            }
            if (bytes == 4) {
                ((float*)dstPtr)[0] = summer;
            } else {
                funcFp32ToFp16(&summer, (int16_t*)dstPtr, 1);
            }
            return true;
        }
        case 2:
        {
            float fp32Buffer[1];
            int sizeZ = slice.size[normalIndex[0]];
            int srcStrideZ = slice.src.stride[normalIndex[0]];
            int dstStrideZ = slice.dst.stride[normalIndex[0]];
            int sizeY = slice.size[reduceIndex[0]];
            int srcStrideY = slice.src.stride[reduceIndex[0]];
            int dstStrideY = slice.dst.stride[reduceIndex[0]];
            int sizeX = slice.size[reduceIndex[1]];
            int srcStrideX = slice.src.stride[reduceIndex[1]];
            int dstStrideX = slice.dst.stride[reduceIndex[1]];
            for (int z=0; z<sizeZ; ++z) {
                float summer = 0.0f;
                auto srcZ = srcPtr + z * srcStrideZ * bytes;
                auto dstZ = dstPtr + z * dstStrideZ * bytes;
                for (int y=0; y<sizeY; ++y) {
                    auto srcY = srcZ + y * srcStrideY * bytes;
                    for (int x=0; x<sizeX; ++x) {
                        auto S = (float*)srcY;
                        if (bytes == 2) {
                            funcFp16ToFp32((int16_t*)srcY, fp32Buffer, 1);
                            S = fp32Buffer;
                        }
                        summer += S[srcStrideX * x];
                    }
                }
                if (bytes == 4) {
                    ((float*)dstZ)[0] = summer;
                } else {
                    funcFp32ToFp16(&summer, (int16_t*)dstZ, 1);
                }
            }
            return true;
        }
        case 1:
        {
            int sizeZ = slice.size[normalIndex[0]];
            int srcStrideZ = slice.src.stride[normalIndex[0]];
            int dstStrideZ = slice.dst.stride[normalIndex[0]];
            int sizeY = slice.size[normalIndex[1]];
            int srcStrideY = slice.src.stride[normalIndex[1]];
            int dstStrideY = slice.dst.stride[normalIndex[1]];
            int sizeX = slice.size[reduceIndex[0]];
            int srcStrideX = slice.src.stride[reduceIndex[0]];
            int dstStrideX = slice.dst.stride[reduceIndex[0]];
            std::vector<float> fp32Buffer(sizeX);
            for (int z=0; z<sizeZ; ++z) {
                auto srcZ = srcPtr + z * srcStrideZ * bytes;
                auto dstZ = dstPtr + z * dstStrideZ * bytes;
                for (int y=0; y<sizeY; ++y) {
                    float summer = 0.0f;
                    auto srcY = srcZ + y * srcStrideY * bytes;
                    auto dstY = dstZ + y * dstStrideY * bytes;
                    float* S = (float*)srcY;
                    float* D = (float*)dstY;
                    if (bytes == 2) {
                        funcFp16ToFp32((int16_t*)srcY, fp32Buffer.data(), sizeX);
                        S = fp32Buffer.data();
                    }
                    for (int x=0; x<sizeX; ++x) {
                        summer += S[srcStrideX * x];
                    }
                    if (bytes == 2) {
                        funcFp32ToFp16(&summer, (int16_t*)dstY, 1);
                    } else {
                        D[0] = summer;
                    }
                }
            }
            return true;
        }
        default:
            break;
    }
    return false;
}

static void _blit(const Tensor::InsideDescribe::Region& slice, int bytes, const uint8_t* srcPtr, uint8_t* dstPtr, bool hasReduce, FP16ToFP32 funcFp16ToFp32 = nullptr, FP32ToFP16 funcFp32ToFp16 = nullptr) {
    if (hasReduce && (bytes == 2 || bytes == 4)) {
        if (_reduceblit(slice, bytes, srcPtr, dstPtr, funcFp16ToFp32, funcFp32ToFp16)) {
            return;
        }
    }
    if (slice.src.stride[1] == slice.size[2] && slice.dst.stride[1] == slice.size[2] && slice.src.stride[2] == 1) {
        for (int z = 0; z < slice.size[0]; ++z) {
            auto srcZ = srcPtr + z * slice.src.stride[0] * bytes;
            auto dstZ = dstPtr + z * slice.dst.stride[0] * bytes;
#ifdef DEBUG
            ::memset(dstZ, 0, slice.size[1] * slice.src.stride[1] * bytes);
#endif
            ::memcpy(dstZ, srcZ, slice.size[1] * slice.src.stride[1] * bytes);
        }
        return;
    }
    int srcOne, dstOne;
    if (OpCommonUtils::isTranspose(slice, srcOne, dstOne) && (4 == bytes || 2 == bytes)) {
        // if (OpCommonUtils::isTranspose(slice, srcOne, dstOne) && 4 == bytes) {
        _transpose((int32_t*)dstPtr, (const int32_t*)srcPtr, slice, bytes);
        return;
    }
    if (1 == slice.src.stride[2] && 1 == slice.dst.stride[2]) {
        for (int z = 0; z < slice.size[0]; ++z) {
            auto srcZ = srcPtr + z * slice.src.stride[0] * bytes;
            auto dstZ = dstPtr + z * slice.dst.stride[0] * bytes;
            for (int y = 0; y < slice.size[1]; ++y) {
                auto srcY = srcZ + y * slice.src.stride[1] * bytes;
                auto dstY = dstZ + y * slice.dst.stride[1] * bytes;
#ifdef DEBUG
                ::memset(dstY, 0, slice.size[2] * bytes);
#endif
                ::memcpy(dstY, srcY, slice.size[2] * bytes);
            }
        }
        return;
    }
    if (bytes != 1 && bytes != 2 && bytes != 4) {
        for (int z = 0; z < slice.size[0]; ++z) {
            auto srcZ = srcPtr + z * slice.src.stride[0] * bytes;
            auto dstZ = dstPtr + z * slice.dst.stride[0] * bytes;
            for (int y = 0; y < slice.size[1]; ++y) {
                auto srcY = srcZ + y * slice.src.stride[1] * bytes;
                auto dstY = dstZ + y * slice.dst.stride[1] * bytes;
                for (int x = 0; x < slice.size[2]; ++x) {
                    ::memcpy(dstY + x * slice.dst.stride[2] * bytes, srcY + x * slice.src.stride[2] * bytes, bytes);
                }
            }
        }
        return;
    }
    auto proc = _selectUnitProc(bytes, slice.src.stride[2], slice.dst.stride[2]);
    for (int z = 0; z < slice.size[0]; ++z) {
        auto srcZ = srcPtr + z * slice.src.stride[0] * bytes;
        auto dstZ = dstPtr + z * slice.dst.stride[0] * bytes;
        for (int y = 0; y < slice.size[1]; ++y) {
            auto srcY = srcZ + y * slice.src.stride[1] * bytes;
            auto dstY = dstZ + y * slice.dst.stride[1] * bytes;
            proc(dstY, srcY, slice.size[2], slice.src.stride[2], slice.dst.stride[2]);
        }
    }
}

void CPURaster::tensorConvert(Tensor* input, Tensor* output, int bytes) {
    std::pair<std::function<void(int)>, int> task;
    auto core = static_cast<CPUBackend*>(backend())->functions();
    auto threadNumber = static_cast<CPUBackend*>(backend())->threadNumber();
    if (!mUseThreads) {
        threadNumber = 1;
    }
    task.first = [input, output, bytes, threadNumber, core](int tId) {
        auto& subIb     = input->buffer();
        auto& subOb     = output->buffer();
        auto source = TensorUtils::getDescribe(input)->dimensionFormat;
        auto dest   = TensorUtils::getDescribe(output)->dimensionFormat;
        if (subIb.dimensions <= 1 || source == dest) {
            ::memcpy(subOb.host, subIb.host, input->elementSize() * bytes);
            return;
        }
        auto tup = CPUTensorConverter::splitDimensions(subIb, source);
        int area = std::get<1>(tup), batch = std::get<0>(tup), channel = std::get<2>(tup);
        const int bitLength = bytes;
        CPUTensorConverter::convert(subIb.host, subOb.host, source, dest, batch, area, channel, bitLength, core, tId, threadNumber);
    };
    task.second = threadNumber;
    mTasks.emplace_back(task);
}
ErrorCode CPURaster::onResize(const std::vector<Tensor *> &____inputs, const std::vector<Tensor *> &outputs) {
    MNN_ASSERT(outputs.size() == 1);
    auto output = outputs[0];
    OpCommonUtils::rasterInputReset(____inputs, outputs[0]);
    auto des = TensorUtils::getDescribe(output);
    auto outputDes = TensorUtils::getDescribe(output);
    mNeedZero = !TensorUtils::regionIsFull(output);
    mZeroPoint = 0;
    mUseThreads = false;
    int threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
    if (outputDes->quantAttr != nullptr && outputDes->applyQuant) {
#ifdef MNN_USE_SSE
        mZeroPoint = (int)outputDes->quantAttr->zero + 128;
#else
        mZeroPoint = (int)outputDes->quantAttr->zero;
#endif
    }
    size_t bytes = (size_t)(CPUBackend::getBytes(backend(), output));
    mTempInput.clear();
    mMidTensors.clear();
    mFastBlit.clear();
    mCacheRegions.clear();
    mTempOutput = nullptr;
    mTasks.clear();
    auto midFormat = MNN_DATA_FORMAT_NCHW;
    mTempInputCopy.clear();
    mFast = false;
    auto core = static_cast<CPUBackend*>(backend())->functions();
    mSingleConvert.type = 0;
    // all_srcFormat == dstFormat == NC4HW4 : Fast Exe
    if (outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        mFast = true;
        for (int i=0; i< des->regions.size(); ++i) {
            auto& slice = des->regions[i];
            if (TensorUtils::getDescribe(slice.origin)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
                mFast = false;
                break;
            }
            if (!OpCommonUtils::canBlitFast(slice, output, core->pack, true)) {
                mFast = false;
                break;
            }
        }
        if (mFast) {
            mUseThreads = des->regions.size() > 16 ? true : false;
            for (int i=0; i< des->regions.size(); ++i) {
                auto& slice = des->regions[i];
                if (slice.origin == nullptr) {
                    continue;
                }
                Tensor::InsideDescribe::Region newRegion;
                OpCommonUtils::turnToPackRegion(slice, newRegion, output, core->pack, true);
                mFastBlit.emplace_back(std::make_pair(slice.origin, std::move(newRegion)));
            }
            executeFaster(____inputs, outputs);
            return NO_ERROR;
        }
    }
    // srcNum == 1 && srcFormat != dstFormat : Single Convert
    if (des->regions.size() == 1) {
        OpCommonUtils::turnRegion2Convert(des->regions[0], output, mSingleConvert);
        if (mSingleConvert.type > 0) {
            std::pair<std::function<void(int)>, int> task;
            mUseThreads = (mSingleConvert.batch * mSingleConvert.channel * mSingleConvert.area > LAUNCH_MULTI_THREADS_WORKLOAD) ? true : false;
            auto realInput = ____inputs[0];
            int srcBatch = mSingleConvert.batch, srcChannel = mSingleConvert.channel, srcArea = mSingleConvert.area;
            auto sourceFormat = TensorUtils::getDescribe(realInput)->dimensionFormat;
            auto destFormat = TensorUtils::getDescribe(output)->dimensionFormat;
            auto channelC4 = UP_DIV(srcChannel, core->pack);
            auto batchStrideC4 = channelC4 * core->pack * srcArea * bytes;
            auto batchStride = srcChannel * srcArea * bytes;
            auto inputBatchStride = batchStride;
            auto outputBatchStride = batchStride;
            if (MNN_DATA_FORMAT_NC4HW4 == sourceFormat) {
                if (realInput->dimensions() <= 1) {
                    task.first = [output, realInput, bytes](int tId) {
                        ::memcpy(output->host<uint8_t>(), realInput->host<uint8_t>(), realInput->elementSize() * bytes);
                    };
                    task.second = 1;
                    mTasks.emplace_back(task);
                    return NO_ERROR;
                }
                inputBatchStride = batchStrideC4;
                if (2 == mSingleConvert.type) {
                    destFormat = MNN_DATA_FORMAT_NHWC;
                } else {
                    destFormat = MNN_DATA_FORMAT_NCHW;
                }
            } else if (MNN_DATA_FORMAT_NC4HW4 == destFormat) {
                if (output->dimensions() <= 1) {
                    task.first = [output, realInput, bytes](int tId) {
                        ::memcpy(output->host<uint8_t>(), realInput->host<uint8_t>(), realInput->elementSize() * bytes);
                    };
                    task.second = 1;
                    mTasks.emplace_back(task);
                    return NO_ERROR;
                }
                outputBatchStride = batchStrideC4;
                if (2 == mSingleConvert.type) {
                    sourceFormat = MNN_DATA_FORMAT_NHWC;
                } else {
                    sourceFormat = MNN_DATA_FORMAT_NCHW;
                }
            }
            if (!mUseThreads) {
                threadNum = 1;
            }
            task.first = [realInput, output, sourceFormat, destFormat, srcBatch, srcArea, srcChannel, bytes, core, threadNum](int tId) {
                CPUTensorConverter::convert(realInput->host<uint8_t>(), output->host<uint8_t>(), sourceFormat, destFormat, srcBatch, srcArea, srcChannel, bytes, core, tId, threadNum);
            };
            task.second = threadNum;
            mTasks.emplace_back(task);
            return NO_ERROR;
        }
    }
    // Acquire Buffer for temp output
    // TODO: optimize it
    if (MNN_DATA_FORMAT_NC4HW4 == outputDes->dimensionFormat) {
        mTempOutput.reset(new Tensor);
        TensorUtils::setupTensorInfo(output, mTempOutput.get(), midFormat);
    }
    if (nullptr != mTempOutput) {
        auto res = backend()->onAcquireBuffer(mTempOutput.get(), Backend::DYNAMIC);
        if (!res) {
            return OUT_OF_MEMORY;
        }
    }
    // input is NC4HW4 add Convert
    std::vector<Tensor*> forRelease;
    TensorUtils::FuseWrap fuseUtils;
    for (int i=0; i< des->regions.size(); ++i) {
        auto& slice = des->regions[i];
        auto origin = slice.origin;
        if (nullptr == origin /*|| nullptr == origin->host<void>()*/) {
            continue;
        }
        // if tensor is not NC4HW4 or has been merged, don't need deal
        if (TensorUtils::getDescribe(origin)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
            if (slice.size[0] * slice.size[1] * slice.size[2] > LAUNCH_MULTI_THREADS_WORKLOAD) {
                mUseThreads = true;
            }
            mTempInputCopy.emplace_back(std::make_pair(origin, &slice));
            continue;
        }
        // if NC4HW4's C%4 == 0, change convert to transpose and fuse it
        if (origin->batch() == 1 && origin->channel() % core->pack == 0) {
            int channel = origin->channel();
            int area = 1;
            // conv3d/pool3d will has 5 dims, area = depth * width * height, otherwise area = width * height
            for (int d = 2; d < origin->dimensions(); d++) {
                area *= origin->length(d);
            }
            Tensor::InsideDescribe::Region regionTmp;
            regionTmp.src.offset = 0;
            regionTmp.src.stride[0] = area * core->pack;
            regionTmp.src.stride[1] = 1;
            regionTmp.src.stride[2] = core->pack;
            regionTmp.dst.offset = 0;
            regionTmp.dst.stride[0] = area * core->pack;
            regionTmp.dst.stride[1] = area;
            regionTmp.dst.stride[2] = 1;
            regionTmp.size[0] = channel / core->pack;
            regionTmp.size[1] = core->pack;
            regionTmp.size[2] = area;
            regionTmp.origin = slice.origin;
            bool merge = fuseUtils.match(regionTmp, slice);
            if (merge) {
                std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
                *newSlice = slice;
                fuseUtils.apply(regionTmp, *newSlice);
                // cache the merged tensor
                if (newSlice->size[0] * newSlice->size[1] * newSlice->size[2] > LAUNCH_MULTI_THREADS_WORKLOAD) {
                    mUseThreads = true;
                }
                mTempInputCopy.emplace_back(std::make_pair(origin, newSlice.get()));
                mCacheRegions.emplace_back(newSlice);
                continue;
            }
        }
        auto cache = static_cast<CPUBackend*>(backend())->getCache();
        auto midHolder = cache->findCacheTensor(origin, midFormat);
        //MNN_ASSERT(CPUBackend::getBytes(backend(), origin) == 4);
        if (nullptr == midHolder) {
            std::shared_ptr<Tensor> newTensor(new Tensor);
            TensorUtils::copyShape(origin, newTensor.get());
            TensorUtils::getDescribe(newTensor.get())->dimensionFormat = midFormat;
            TensorUtils::getDescribe(newTensor.get())->quantAttr = TensorUtils::getDescribe(origin)->quantAttr;
            TensorUtils::getDescribe(newTensor.get())->applyQuant = TensorUtils::getDescribe(origin)->applyQuant;;
            newTensor->buffer().type = origin->getType();
            TensorUtils::setLinearLayout(newTensor.get());
            mTempInput.insert(std::make_pair(origin, newTensor.get()));
            auto res = backend()->onAcquireBuffer(newTensor.get(), Backend::DYNAMIC);
            if (!res) {
                return OUT_OF_MEMORY;
            }
            TensorUtils::getDescribe(newTensor.get())->useCount = TensorUtils::getDescribe(origin)->useCount;
            cache->pushCacheTensor(newTensor, origin, midFormat);
            midHolder = newTensor;
        }
        auto tempTensor = midHolder.get();
        // The cache drops its entries at the end of every resize, so this execution owns
        // the mid tensor for as long as its tasks refer to it.
        mMidTensors.emplace_back(midHolder);
        if (--TensorUtils::getDescribe(tempTensor)->useCount == 0) {
            forRelease.emplace_back(tempTensor);
        }
        if (slice.size[0] * slice.size[1] * slice.size[2] > LAUNCH_MULTI_THREADS_WORKLOAD) {
            mUseThreads = true;
        }
        mTempInputCopy.emplace_back(std::make_pair(tempTensor, &slice));
    }
    for (auto t : forRelease) {
        backend()->onReleaseBuffer(t, Backend::DYNAMIC);
    }
    if (nullptr != mTempOutput) {
        backend()->onReleaseBuffer(mTempOutput.get(), Backend::DYNAMIC);
    }
    auto threadNumber = static_cast<CPUBackend*>(backend())->threadNumber();
    mHasReduce = false;
    ReduceInfo reduceInfo;
    for (auto& iter : mTempInputCopy) {
        if (reduceInfo.compute(*iter.second)) {
            mHasReduce = true;
            break;
        }
    }
    // Encode convert
    for (auto& iter : mTempInput) {
        tensorConvert(iter.first, iter.second, (int)bytes);
    }
    do {
        if (mTempInputCopy.size() == 1 && threadNumber > 1 && (!mHasReduce)) {
            // Split to multi region
            auto region = mTempInputCopy[0].second;
            if (region->size[0] * region->size[1] * region->size[2] < LAUNCH_MULTI_THREADS_WORKLOAD) {
                mUseThreads = false;
                break;
            }
            if (region->size[0] * region->size[1] * region->size[2] > LAUNCH_MULTI_THREADS_WORKLOAD) {
                mUseThreads = true;
            }
            auto tensorPtr = mTempInputCopy[0].first;
            int pos = -1;
            for (int i=0; i<3; ++i) {
                if (region->size[i] > 1) {
                    pos = i;
                    break;
                }
            }
            if (-1 == pos) {
                // Don't need divide
                break;
            }
            mTempInputCopy.clear();
            int divSize = UP_DIV(region->size[pos], threadNumber);
            for (int i=0; i<threadNumber; ++i) {
                std::shared_ptr<Tensor::InsideDescribe::Region> cacheRegPtr(new Tensor::InsideDescribe::Region);
                auto& cacheReg = *cacheRegPtr;
                int sta = i * divSize;
                int fin = sta + divSize;
                fin = std::min(fin, region->size[pos]);
                if (fin <= sta) {
                    break;
                }
                for (int v=0; v<3; ++v) {
                    cacheReg.src.stride[v] = region->src.stride[v];
                    cacheReg.dst.stride[v] = region->dst.stride[v];
                }
                int curSize = fin - sta;
                for (int v=0; v<pos; ++v) {
                    cacheReg.size[v] = region->size[v];
                }
                cacheReg.size[pos] = curSize;
                cacheReg.src.offset = region->src.offset + sta * region->src.stride[pos];
                cacheReg.dst.offset = region->dst.offset + sta * region->dst.stride[pos];
                for (int v=pos+1; v<3; ++v) {
                    cacheReg.size[v] = region->size[v];
                }
                mTempInputCopy.emplace_back(std::make_pair(tensorPtr, cacheRegPtr.get()));
                mCacheRegions.emplace_back(cacheRegPtr);
            }
        }
    } while (false);
    if (mHasReduce) {
        // Don't support reduce with multi thread now
        threadNum = 1;
    }
    if (!mUseThreads) {
        threadNum = 1;
    }
    
    // StrideSliceWrite should not use multi threads
    auto outputDescribe = TensorUtils::getDescribe(output);
    if (outputDescribe->overlap) {
        threadNum = 1;
    }
    mTasks.emplace_back(std::make_pair([this, threadNum, output, bytes, core](int tId){
        void* mOutputPtr = nullptr;
        if (nullptr != mTempOutput) {
            mOutputPtr = mTempOutput->host<void>();
        } else {
            mOutputPtr = output->host<void>();
        }
        for (int u=tId; u<mTempInputCopy.size(); u+=threadNum) {
            auto& iter = mTempInputCopy[u];
            auto& slice = *(iter.second);
            if (nullptr == iter.first->host<uint8_t>()) {
                // Avoid crash when has zero shape input blit
                continue;
            }
            auto srcPtr = iter.first->host<uint8_t>() + slice.src.offset * bytes;
            auto dstPtr = (uint8_t*)mOutputPtr + slice.dst.offset * bytes;
            _blit(slice, (int)bytes, srcPtr, dstPtr, mHasReduce, core->MNNLowpToFp32, core->MNNFp32ToLowp);
        }
    }, threadNum));
    if (nullptr != mTempOutput) {
        tensorConvert(mTempOutput.get(), output, (int)bytes);
    }
    return NO_ERROR;
}


ErrorCode CPURaster::onExecute(const std::vector<Tensor *> &____inputs, const std::vector<Tensor *> &outputs) {
    void* mOutputPtr = nullptr;
    if (nullptr != mTempOutput) {
        mOutputPtr = mTempOutput->host<void>();
    } else {
        mOutputPtr = outputs[0]->host<void>();
    }
    auto core = static_cast<CPUBackend*>(backend())->functions();
    auto output = outputs[0];
    size_t bytes = (size_t)(CPUBackend::getBytes(backend(), output));
    auto outputEleSize = static_cast<CPUBackend*>(backend())->getTensorSize(output);
    auto threadNum = static_cast<CPUBackend*>(backend())->threadNumber();
    if (mNeedZero) {
        if (mTempOutput == nullptr) {
            ::memset(output->host<void>(), mZeroPoint, outputEleSize * bytes);
        } else {
            ::memset(mTempOutput->host<void>(), mZeroPoint, mTempOutput->elementSize() * bytes);
        }
    }
    for (auto& task : mTasks) {
        MNN_CONCURRENCY_ENQUEUE(task);
    }
    return NO_ERROR;
}
static bool _computeRegionSpan(const int32_t size[3], const int32_t stride[3], int64_t& minDelta, int64_t& maxDelta) {
    if (size[0] < 0 || size[1] < 0 || size[2] < 0) {
        return false;
    }
    minDelta = 0;
    maxDelta = 0;
    if (size[0] == 0 || size[1] == 0 || size[2] == 0) {
        return true;
    }
    const int64_t kMaxSpan = INT64_MAX / 4;
    for (int d = 0; d < 3; ++d) {
        const int64_t span = static_cast<int64_t>(size[d] - 1) * static_cast<int64_t>(stride[d]);
        if (span > kMaxSpan || span < -kMaxSpan) {
            return false;
        }
        if (span < 0) {
            minDelta += span;
        } else {
            maxDelta += span;
        }
    }
    return true;
}

static bool _safeViewOffset(int32_t rawOffset, int32_t step, int32_t baseOffset, int64_t& outOffset) {
    const int64_t kMaxOffset = INT64_MAX / 4;
    const int64_t scaled = static_cast<int64_t>(rawOffset) * static_cast<int64_t>(step);
    if (scaled > kMaxOffset || scaled < -kMaxOffset) {
        return false;
    }
    outOffset = scaled + static_cast<int64_t>(baseOffset);
    return outOffset <= kMaxOffset && outOffset >= -kMaxOffset;
}

class CPULoop : public Execution {
public:
    struct ThreadContainer {
        std::vector<std::shared_ptr<Execution>> exe;
        std::vector<uint8_t*> stackPtr;
    };
    struct CmdViewSpan {
        int64_t minDelta = 0;
        int64_t maxDelta = 0;
    };
    CPULoop(Backend* bn, const LoopParam* loop) : Execution(bn) {
        // The LoopParam is created by geometry, won't be released
        mLoop = loop;
        mStack.resize(loop->tensorNumber());
        int numberThread = mLoop->parallel() ? static_cast<CPUBackend*>(backend())->threadNumber() : 1;
        mContainer.resize(numberThread);
        for (int i=0; i<numberThread; ++i) {
            mContainer[i].stackPtr.resize(mLoop->tensorNumber());
            mContainer[i].exe.resize(mLoop->commands()->size());
        }
    }
    virtual ~ CPULoop() {
        // Do nothing
    }
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override {
        auto commands = mLoop->commands();
        if (nullptr == commands || nullptr == mLoop->inputIndexes() || nullptr == mLoop->outputIndexes()) {
            return INVALID_VALUE;
        }
        auto cpubackend = static_cast<CPUBackend*>(backend());
        std::fill(mStack.begin(), mStack.end(), nullptr);
        int inputIndexSize = mLoop->inputIndexes()->size();
        if (static_cast<size_t>(inputIndexSize) != inputs.size()) {
            return INVALID_VALUE;
        }
        for (int i=0; i<inputIndexSize; ++i) {
            const int idx = mLoop->inputIndexes()->data()[i];
            if (idx < 0 || static_cast<size_t>(idx) >= mStack.size()) {
                return INVALID_VALUE;
            }
            mStack[idx] = inputs[i];
        }
        int outputIndexSize = mLoop->outputIndexes()->size();
        if (static_cast<size_t>(outputIndexSize) != outputs.size()) {
            return INVALID_VALUE;
        }
        for (int i=0; i<outputIndexSize; ++i) {
            const int idx = mLoop->outputIndexes()->data()[i];
            if (idx < 0 || static_cast<size_t>(idx) >= mStack.size()) {
                return INVALID_VALUE;
            }
            mStack[idx] = outputs[i];
        }
        mStackCap.assign(mStack.size(), 0);
        for (size_t i = 0; i < mStack.size(); ++i) {
            if (nullptr != mStack[i]) {
                mStackCap[i] = cpubackend->getTensorSize(mStack[i], false);
            }
        }
        if (mLoop->initCommand() != nullptr) {
            for (uint32_t i = 0; i < mLoop->initCommand()->size(); ++i) {
                auto cmd = mLoop->initCommand()->GetAs<RegionCommand>(i);
                if (nullptr == cmd || nullptr == cmd->indexes() || cmd->indexes()->size() < 1) {
                    return INVALID_VALUE;
                }
                const int dstIdx = cmd->indexes()->data()[0];
                if (dstIdx < 0 || static_cast<size_t>(dstIdx) >= mStack.size() || nullptr == mStack[dstIdx]) {
                    return INVALID_VALUE;
                }
                if (cmd->op() != nullptr) {
                    if (cmd->indexes()->size() < 2 || nullptr == cmd->size() || cmd->size()->size() < 3 ||
                        nullptr == cmd->view() || cmd->view()->size() < 2) {
                        return INVALID_VALUE;
                    }
                    const int srcIdx = cmd->indexes()->data()[1];
                    if (srcIdx < 0 || static_cast<size_t>(srcIdx) >= mStack.size() || nullptr == mStack[srcIdx]) {
                        return INVALID_VALUE;
                    }
                    auto dstView = cmd->view()->GetAs<View>(0);
                    auto srcView = cmd->view()->GetAs<View>(1);
                    if (nullptr == dstView || nullptr == srcView || nullptr == dstView->stride() ||
                        dstView->stride()->size() < 3 || nullptr == srcView->stride() ||
                        srcView->stride()->size() < 3) {
                        return INVALID_VALUE;
                    }
                    const int32_t* sz = cmd->size()->data();
                    int64_t srcMin = 0, srcMax = 0, dstMin = 0, dstMax = 0;
                    if (!_computeRegionSpan(sz, srcView->stride()->data(), srcMin, srcMax) ||
                        !_computeRegionSpan(sz, dstView->stride()->data(), dstMin, dstMax)) {
                        return INVALID_VALUE;
                    }
                    if (sz[0] > 0 && sz[1] > 0 && sz[2] > 0) {
                        const size_t srcCap = mStackCap[srcIdx];
                        const size_t dstCap = mStackCap[dstIdx];
                        if (srcMin < 0 || static_cast<uint64_t>(srcMax) >= srcCap || dstMin < 0 ||
                            static_cast<uint64_t>(dstMax) >= dstCap) {
                            MNN_ERROR("CPULoop initCommand region exceeds tensor bounds\n");
                            return INVALID_VALUE;
                        }
                    }
                }
            }
        }
        int numberThread = mLoop->parallel() ? cpubackend->threadNumber() : 1;
        mMaxCacheSize = 0;
        auto bytes = cpubackend->functions()->bytes;
        mMaxFuseBufferSize = 0;
        mCmdSpans.assign(commands->size(), {});
        for (int i=0; i<commands->size(); ++i) {
            auto cmd = commands->GetAs<RegionCommand>(i);
            if (nullptr == cmd || nullptr == cmd->op() || nullptr == cmd->indexes() || nullptr == cmd->size() ||
                cmd->size()->size() < 3 || nullptr == cmd->view() || nullptr == cmd->steps() ||
                nullptr == cmd->iterIndexes()) {
                return INVALID_VALUE;
            }
            const uint32_t idxCount = cmd->indexes()->size();
            if (idxCount < 2 || cmd->view()->size() < idxCount || cmd->steps()->size() < idxCount ||
                cmd->iterIndexes()->size() < idxCount) {
                return INVALID_VALUE;
            }
            for (uint32_t v = 0; v < idxCount; ++v) {
                const int tIdx = cmd->indexes()->data()[v];
                if (tIdx < 0 || static_cast<size_t>(tIdx) >= mStack.size() || nullptr == mStack[tIdx]) {
                    return INVALID_VALUE;
                }
                const int iterIdx = cmd->iterIndexes()->data()[v];
                if (iterIdx >= 0 && (static_cast<size_t>(iterIdx) >= mStack.size() || nullptr == mStack[iterIdx] ||
                                     mStack[iterIdx]->elementSize() < mLoop->loopNumber())) {
                    return INVALID_VALUE;
                }
                auto view = cmd->view()->GetAs<View>(v);
                if (nullptr == view || nullptr == view->stride() || view->stride()->size() < 3) {
                    return INVALID_VALUE;
                }
            }
            const int32_t* cmdSz = cmd->size()->data();
            if (cmdSz[0] < 0 || cmdSz[1] < 0 || cmdSz[2] < 0) {
                return INVALID_VALUE;
            }
            auto op = cmd->op();
            if (cmd->fuse() >= 0) {
                if (bytes != 4) {
                    return NOT_SUPPORT;
                }
                // Make Temp output buffer
                int64_t fuseElems = static_cast<int64_t>(cmdSz[0]) * static_cast<int64_t>(cmdSz[2]);
                if (op->type() != OpType_MatMul) {
                    if (cmdSz[1] > 0 && fuseElems > INT_MAX / cmdSz[1]) {
                        return INVALID_VALUE;
                    }
                    fuseElems *= static_cast<int64_t>(cmdSz[1]);
                }
                if (fuseElems > INT_MAX / bytes) {
                    return INVALID_VALUE;
                }
                mMaxFuseBufferSize = std::max(mMaxFuseBufferSize, static_cast<int>(fuseElems * bytes));
            }
            mCmdSpans[i].resize(idxCount);
            if (OpType_MatMul == op->type()) {
                const int64_t e = cmdSz[0], l = cmdSz[1], h = cmdSz[2];
                const int64_t counts[4] = {e * h, e * l, l * h, h};
                for (uint32_t v = 0; v < idxCount && v < 4; ++v) {
                    if (counts[v] > INT64_MAX / 4) {
                        return INVALID_VALUE;
                    }
                    mCmdSpans[i][v].minDelta = 0;
                    mCmdSpans[i][v].maxDelta = counts[v] > 0 ? counts[v] - 1 : 0;
                }
            } else {
                for (uint32_t v = 0; v < idxCount; ++v) {
                    if (!_computeRegionSpan(cmdSz, cmd->view()->GetAs<View>(v)->stride()->data(),
                                            mCmdSpans[i][v].minDelta, mCmdSpans[i][v].maxDelta)) {
                        return INVALID_VALUE;
                    }
                }
            }
            if (OpType_UnaryOp == op->type()) {
                if (nullptr != op->main() && nullptr == op->main_as_UnaryOp()) {
                    return INVALID_VALUE;
                }
                if (nullptr != op->main_as_UnaryOp()) {
                    auto view0 = cmd->view()->GetAs<View>(0);
                    auto view1 = cmd->view()->GetAs<View>(1);
                    MNN_ASSERT(view0->stride()->data()[2] == 1 || cmd->fuse() >= 0);
                    if (view1->stride()->data()[2] != 1) {
                        if (static_cast<int64_t>(cmdSz[2]) * bytes > INT_MAX) {
                            return INVALID_VALUE;
                        }
                        mMaxCacheSize = std::max(mMaxCacheSize, cmdSz[2] * bytes);
                    }
                }
                continue;
            }
            if (OpType_BinaryOp == op->type()) {
                if (idxCount < 3 || nullptr == op->main_as_BinaryOp()) {
                    return INVALID_VALUE;
                }
                auto view0 = cmd->view()->GetAs<View>(0);
                auto view1 = cmd->view()->GetAs<View>(1);
                auto view2 = cmd->view()->GetAs<View>(2);
                MNN_ASSERT(view0->stride()->data()[2] == 1 || cmd->fuse() >= 0);
                if (view1->stride()->data()[2] != 1 || view2->stride()->data()[2] != 1) {
                    if (static_cast<int64_t>(cmdSz[2]) * 2 * bytes > INT_MAX) {
                        return INVALID_VALUE;
                    }
                    mMaxCacheSize = std::max(mMaxCacheSize, 2 * cmdSz[2] * bytes);
                }
                continue;
            }
            if (OpType_MatMul == op->type()) {
                if (idxCount < 3 || nullptr == op->main_as_MatMul()) {
                    return INVALID_VALUE;
                }
                bool transposeC = true;
                int e = cmd->size()->data()[0];
                int l = cmd->size()->data()[1];
                int h = cmd->size()->data()[2];
                std::shared_ptr<Tensor> A, B, C, Bias;
                C.reset(Tensor::createDevice<float>({e, h}));
                if (op->main_as_MatMul()->transposeA()) {
                    A.reset(Tensor::createDevice<float>({l, e}));
                } else {
                    A.reset(Tensor::createDevice<float>({e, l}));
                }
                if (op->main_as_MatMul()->transposeB()) {
                    B.reset(Tensor::createDevice<float>({h, l}));
                } else {
                    B.reset(Tensor::createDevice<float>({l, h}));
                }
                auto view = cmd->view()->GetAs<View>(0);
                if (view->stride()->data()[0] == 1) {
                    transposeC = false;
                }
                std::vector<Tensor*> inputs, outputs;
                if (cmd->indexes()->size() > 3) {
                    Bias.reset(Tensor::createDevice<float>({h}));
                    inputs = {A.get(), B.get(), Bias.get()};
                } else {
                    inputs = {A.get(), B.get()};
                }
                outputs = {C.get()};
                auto bufferPool = static_cast<CPUBackend*>(backend())->getBufferAllocator();
                auto code = NO_ERROR;
                if (numberThread > 1) {
                    bufferPool->barrierBegin();
                }
                for (int v=0; v<numberThread; ++v) {
                    if (numberThread > 1) {
                        bufferPool->beginGroup();
                    }
                    do {
                        // If not loop parallel, parallel inside
                        bool needParallel = numberThread == 1;
                        mContainer[v].exe[i].reset(new CPUMatMul(backend(), op->main_as_MatMul()->transposeA(),  op->main_as_MatMul()->transposeB(), transposeC, needParallel));
                        if (nullptr == mContainer[v].exe[i]) {
                            code = OUT_OF_MEMORY;
                            break;
                        }
                        code = mContainer[v].exe[i]->onResize(inputs, outputs);
                    } while (false);
                    if (numberThread > 1) {
                        bufferPool->endGroup();
                    }
                    if (NO_ERROR != code) {
                        break;
                    }
                }
                if (numberThread > 1) {
                    bufferPool->barrierEnd();
                }
                if (NO_ERROR != code) {
                    return code;
                }
                continue;
            }
        }
        auto threadNumber = static_cast<CPUBackend*>(backend())->threadNumber();
        if (mMaxCacheSize > 0 || mMaxFuseBufferSize > 0) {
            const size_t perThreadBytes = static_cast<size_t>(mMaxCacheSize) + static_cast<size_t>(mMaxFuseBufferSize);
            if (threadNumber <= 0 || perThreadBytes > SIZE_MAX / static_cast<size_t>(threadNumber)) {
                return OUT_OF_MEMORY;
            }
            mCacheBuffer = static_cast<CPUBackend*>(backend())->getBufferAllocator()->alloc(
                static_cast<size_t>(threadNumber) * perThreadBytes);
            if (mCacheBuffer.invalid()) {
                return OUT_OF_MEMORY;
            }
            mFuseBuffer = mCacheBuffer + static_cast<size_t>(threadNumber) * static_cast<size_t>(mMaxCacheSize);
            static_cast<CPUBackend*>(backend())->getBufferAllocator()->free(mCacheBuffer);
        }
        return NO_ERROR;
    }

    virtual ErrorCode onExecute(const std::vector<Tensor *> &originInputs, const std::vector<Tensor *> &originOutputs) override {
        auto cpubackend = static_cast<CPUBackend*>(backend());
        auto precision = cpubackend->precisionMode();
        auto threadNumber = cpubackend->threadNumber();
        auto commands = mLoop->commands();
        if (nullptr == commands) {
            return INVALID_VALUE;
        }
        if (mLoop->initCommand() != nullptr) {
            for (int i=0; i<mLoop->initCommand()->size(); ++i) {
                auto cmd = mLoop->initCommand()->GetAs<RegionCommand>(i);
                if (cmd->op() == nullptr) {
                    auto output = mStack[cmd->indexes()->data()[0]];
                    ::memset(output->host<void>(), 0, cpubackend->getTensorSize(output, true));
                } else {
                    Tensor::InsideDescribe::Region reg;
                    auto srcView = cmd->view()->GetAs<View>(1);
                    auto dstView = cmd->view()->GetAs<View>(0);
                    ::memcpy(reg.size, cmd->size()->data(), 3 * sizeof(int32_t));
                    ::memcpy(reg.src.stride, srcView->stride()->data(), 3 * sizeof(int32_t));
                    ::memcpy(reg.dst.stride, dstView->stride()->data(), 3 * sizeof(int32_t));
                    auto input = mStack[cmd->indexes()->data()[1]];
                    auto inputSize = input->elementSize();
                    auto output = mStack[cmd->indexes()->data()[0]];
                    auto bytes = input->getType().bytes();
                    if (halide_type_float == input->getType().code) {
                        bytes = cpubackend->functions()->bytes;
                    }
                    _blit(reg, bytes, input->host<uint8_t>(), output->host<uint8_t>(), false);
                }

            }
        }
        if (1 == commands->size()) {
            auto cmd = commands->GetAs<RegionCommand>(0);
            auto op = cmd->op();
            if (OpType_UnaryOp == op->type() && nullptr == op->main() && cmd->fuse() < 0) {
                // For Gather / Single Unary
                auto index0 = cmd->iterIndexes()->data()[0];
                auto index1 = cmd->iterIndexes()->data()[1];
                int32_t iter = 0;
                int32_t* iter0 = &iter;
                int32_t* iter1 = &iter;
                int32_t iter0Stride = 0;
                int32_t iter1Stride = 0;
                auto loopNumber = mLoop->loopNumber();
                if (index0 >= 0) {
                    if (static_cast<size_t>(index0) >= originInputs.size()) {
                        return INVALID_VALUE;
                    }
                    if (loopNumber > 0) {
                        if (originInputs[index0]->elementSize() < loopNumber ||
                            nullptr == originInputs[index0]->host<int32_t>()) {
                            return INVALID_VALUE;
                        }
                        iter0 = originInputs[index0]->host<int32_t>();
                        iter0Stride = 1;
                    }
                }
                if (index1 >= 0) {
                    if (static_cast<size_t>(index1) >= originInputs.size()) {
                        return INVALID_VALUE;
                    }
                    if (loopNumber > 0) {
                        if (originInputs[index1]->elementSize() < loopNumber ||
                            nullptr == originInputs[index1]->host<int32_t>()) {
                            return INVALID_VALUE;
                        }
                        iter1 = originInputs[index1]->host<int32_t>();
                        iter1Stride = 1;
                    }
                }
                if (loopNumber <= 0) {
                    return NO_ERROR;
                }
                Tensor::InsideDescribe::Region reg;
                auto srcView = cmd->view()->GetAs<View>(1);
                auto dstView = cmd->view()->GetAs<View>(0);
                ::memcpy(reg.size, cmd->size()->data(), 3 * sizeof(int32_t));
                ::memcpy(reg.src.stride, srcView->stride()->data(), 3 * sizeof(int32_t));
                ::memcpy(reg.dst.stride, dstView->stride()->data(), 3 * sizeof(int32_t));
                if (reg.size[0] <= 0 || reg.size[1] <= 0 || reg.size[2] <= 0) {
                    return NO_ERROR;
                }
                const int srcIdx = cmd->indexes()->data()[1];
                const int dstIdx = cmd->indexes()->data()[0];
                auto input = mStack[srcIdx];
                auto output = mStack[dstIdx];
                auto bytes = input->getType().bytes();
                if (halide_type_float == input->getType().code) {
                    bytes = static_cast<CPUBackend*>(backend())->functions()->bytes;
                }
                if (bytes == 0) {
                    return INVALID_VALUE;
                }
                const size_t inputCap = mStackCap[srcIdx];
                const size_t outputCap = mStackCap[dstIdx];
                int64_t srcMin = 0, srcMax = 0, dstMin = 0, dstMax = 0;
                if (!_computeRegionSpan(reg.size, reg.src.stride, srcMin, srcMax) ||
                    !_computeRegionSpan(reg.size, reg.dst.stride, dstMin, dstMax)) {
                    return INVALID_VALUE;
                }
                auto step0 = cmd->steps()->data()[0];
                auto step1 = cmd->steps()->data()[1];
                for (; iter<loopNumber; ++iter) {
                    auto srcIter = *(iter1 + iter1Stride * iter);
                    auto dstIter = *(iter0 + iter0Stride * iter);
                    int64_t srcOffset = 0;
                    int64_t dstOffset = 0;
                    const bool dstValid = _safeViewOffset(dstIter, step0, dstView->offset(), dstOffset) &&
                                          dstOffset + dstMin >= 0 &&
                                          static_cast<uint64_t>(dstOffset + dstMax) < outputCap;
                    if (dstValid) {
                        const bool srcValid = _safeViewOffset(srcIter, step1, srcView->offset(), srcOffset) &&
                                              srcOffset + srcMin >= 0 &&
                                              static_cast<uint64_t>(srcOffset + srcMax) < inputCap;
                        if (srcValid) {
                            _blit(reg, bytes, input->host<uint8_t>() + bytes * srcOffset, output->host<uint8_t>() + bytes * dstOffset, false);
                        } else {
                            _zero(reg, bytes, output->host<uint8_t>() + bytes * dstOffset);
                        }
                    }
                }
                return NO_ERROR;
            }
        }
        auto bytes = static_cast<CPUBackend*>(backend())->functions()->bytes;
        auto func = [&](int iter, int tId) {
            int fuseOutputStride[3];
            const int32_t* outputStride = nullptr;
            auto fuseBuffer = mFuseBuffer + mMaxFuseBufferSize * tId;
            for (int index=0; index<commands->size(); ++index) {
                auto cmd = commands->GetAs<RegionCommand>(index);
                const int32_t* cmdSz = cmd->size()->data();
                if (cmdSz[0] <= 0 || cmdSz[1] <= 0 || cmdSz[2] <= 0) {
                    continue;
                }
                auto blit = _selectUnitProc(bytes, cmd->view()->GetAs<View>(1)->stride()->data()[2], 1);
                auto op = cmd->op();
                int iterIndexsize = cmd->iterIndexes()->size();
                
                if (cmd->fuse() >= 0) {
                    outputStride = fuseOutputStride;
                    fuseOutputStride[0] = cmdSz[1] * cmdSz[2];
                    fuseOutputStride[1] = cmdSz[2];
                    fuseOutputStride[2] = 1;
                } else {
                    // Loop Op's command's first index must be output
                    outputStride = cmd->view()->GetAs<View>(0)->stride()->data();
                }
                halide_type_t inputType;
                bool outOfBounds = false;
                for (int v=0; v<iterIndexsize; ++v) {
                    auto tensorIndex = cmd->indexes()->data()[v];
                    auto tensor = mStack[tensorIndex];
                    auto iterIndex = cmd->iterIndexes()->data()[v];
                    int32_t rawOffset = iter;
                    if (1 == v) {
                        inputType = tensor->getType();
                    }
                    if (iterIndex >= 0) {
                        auto iterPtr = mStack[iterIndex]->host<int32_t>();
                        if (nullptr == iterPtr) {
                            outOfBounds = true;
                            break;
                        }
                        rawOffset = iterPtr[iter];
                    }
                    auto view = cmd->view()->GetAs<View>(v);
                    int64_t offset = 0;
                    const auto& span = mCmdSpans[index][v];
                    if (nullptr == tensor->host<uint8_t>() ||
                        !_safeViewOffset(rawOffset, cmd->steps()->data()[v], view->offset(), offset) ||
                        offset + span.minDelta < 0 ||
                        static_cast<uint64_t>(offset + span.maxDelta) >= mStackCap[tensorIndex]) {
                        outOfBounds = true;
                        break;
                    }
                    mContainer[tId].stackPtr[tensorIndex] = tensor->host<uint8_t>() + offset * bytes;
                }
                if (outOfBounds) {
                    continue;
                }
                auto dstOrigin = (uint8_t*)mContainer[tId].stackPtr[cmd->indexes()->data()[0]];
                auto dst = dstOrigin;
                if (cmd->fuse() >= 0) {
                    dst = fuseBuffer.ptr();
                }
                do {
                    if (OpType_UnaryOp == op->type()) {
                        auto src = (uint8_t*)mContainer[tId].stackPtr[cmd->indexes()->data()[1]];
                        if (nullptr == op->main()) {
                            // Copy
                            Tensor::InsideDescribe::Region reg;
                            auto srcView = cmd->view()->GetAs<View>(1);
                            auto dstView = cmd->view()->GetAs<View>(0);
                            ::memcpy(reg.size, cmd->size()->data(), 3 * sizeof(int32_t));
                            ::memcpy(reg.src.stride, srcView->stride()->data(), 3 * sizeof(int32_t));
                            ::memcpy(reg.dst.stride, outputStride, 3 * sizeof(int32_t));
                            auto step0 = cmd->steps()->data()[0];
                            auto step1 = cmd->steps()->data()[1];
                            auto loopNumber = mLoop->loopNumber();
                            _blit(reg, bytes, (const uint8_t*)src, (uint8_t*)dst, false);
                            break;
                        }
                        auto proc = static_cast<CPUBackend*>(backend())->functions()->MNNSelectUnaryFunctionForFloat(op->main_as_UnaryOp()->opType(), static_cast<CPUBackend*>(backend())->precisionMode());
                        auto lastS = cmd->size()->data()[2];
                        if (lastS == 1 || cmd->view()->GetAs<View>(1)->stride()->data()[2] == 1) {
                            for (int z=0; z<cmd->size()->data()[0]; ++z) {
                                auto srcZ = src + z * cmd->view()->GetAs<View>(1)->stride()->data()[0] * bytes;
                                auto dstZ = dst + z * outputStride[0] * bytes;
                                for (int y=0; y<cmd->size()->data()[1]; ++y) {
                                    auto srcY = srcZ + y * cmd->view()->GetAs<View>(1)->stride()->data()[1] * bytes;
                                    auto dstY = dstZ + y * outputStride[1] * bytes;
                                    proc(dstY, srcY, lastS);
                                }
                            }
                        } else {
                            // Blit to cache
                            auto srcCache = mCacheBuffer.ptr() + mMaxCacheSize * tId;
                            for (int z=0; z<cmd->size()->data()[0]; ++z) {
                                auto srcZ = src + z * cmd->view()->GetAs<View>(1)->stride()->data()[0] * bytes;
                                auto dstZ = dst + z * outputStride[0] * bytes;
                                for (int y=0; y<cmd->size()->data()[1]; ++y) {
                                    auto srcY = srcZ + y * cmd->view()->GetAs<View>(1)->stride()->data()[1] * bytes;
                                    auto dstY = dstZ + y * outputStride[1] * bytes;
                                    blit(srcCache, srcY, lastS, cmd->view()->GetAs<View>(1)->stride()->data()[2], 1);
                                    proc(dstY, srcCache, lastS);
                                }
                            }
                        }
                        continue;
                    }
                    if (OpType_MatMul == op->type()) {
                        // TODO: Don't support fuse for matmul currently
                        const float* APtr = nullptr;
                        const float* BPtr = nullptr;
                        const float* BiasPtr = nullptr;
                        float* CPtr = (float*)dst;
                        auto exe = static_cast<CPUMatMul*>(mContainer[tId].exe[index].get());
                        APtr = (const float*)mContainer[tId].stackPtr[cmd->indexes()->data()[1]];
                        BPtr = (const float*)mContainer[tId].stackPtr[cmd->indexes()->data()[2]];
                        if (iterIndexsize > 3) {
                            BiasPtr = (const float*)mContainer[tId].stackPtr[cmd->indexes()->data()[3]];
                        }
                        exe->execute(APtr, BPtr, CPtr, BiasPtr);
                        break;
                    }
                    if (OpType_BinaryOp == op->type()) {
                        auto src0 = mContainer[tId].stackPtr[cmd->indexes()->data()[1]];
                        MNNBinaryExecute proc;
                        if (inputType.code == halide_type_float) {
                            proc = static_cast<CPUBackend*>(backend())->functions()->MNNSelectBinaryFunctionForFloat(op->main_as_BinaryOp()->opType());
                        } else {
                            MNN_ASSERT(inputType.code == halide_type_int);
                            proc = CPUBinary::selectForInt(op->main_as_BinaryOp()->opType());
                        }
                        auto lastS = cmd->size()->data()[2];
                        auto stride0 = outputStride;
                        auto stride1 = cmd->view()->GetAs<View>(1)->stride()->data();
                        MNN_ASSERT(stride0[2] == 1);
                        auto src1 = mContainer[tId].stackPtr[cmd->indexes()->data()[2]];
                        auto stride2 = cmd->view()->GetAs<View>(2)->stride()->data();
                        auto blit1   = _selectUnitProc(bytes, stride1[2], 1);
                        auto blit2   = _selectUnitProc(bytes, stride2[2], 1);
                        if (cmd->size()->data()[2] == 1 || (stride1[2] <= 1 && stride2[2] <= 1 && (stride1[2] + stride1[1] != 0))) {
                            // Support elementwise or one src broadcast
                            int needBroadcastIndex = -1;
                            if (0 == stride1[2]) {
                                needBroadcastIndex = 0;
                            }
                            if (0 == stride2[2]) {
                                needBroadcastIndex = 1;
                            }
                            for (int z=0; z<cmd->size()->data()[0]; ++z) {
                                auto src0Z = src0 + z * stride1[0] * bytes;
                                auto src1Z = src1 + z * stride2[0] * bytes;
                                auto dstZ = dst + z * stride0[0] * bytes;
                                for (int y=0; y<cmd->size()->data()[1]; ++y) {
                                    auto src0Y = src0Z + y * stride1[1] * bytes;
                                    auto src1Y = src1Z + y * stride2[1] * bytes;
                                    auto dstY = dstZ + y * stride0[1] * bytes;
                                    proc(dstY, src0Y, src1Y, cmd->size()->data()[2], needBroadcastIndex);
                                }
                            }
                        } else {
                            auto cache0 = mCacheBuffer.ptr() + mMaxCacheSize * tId;
                            auto cache1 = cache0 + cmd->size()->data()[2] * bytes;
                            for (int z=0; z<cmd->size()->data()[0]; ++z) {
                                auto src0Z = src0 + z * stride1[0] * bytes;
                                auto src1Z = src1 + z * stride2[0] * bytes;
                                auto dstZ = dst + z * stride0[0] * bytes;
                                for (int y=0; y<cmd->size()->data()[1]; ++y) {
                                    auto src0Y = src0Z + y * stride1[1] * bytes;
                                    auto src1Y = src1Z + y * stride2[1] * bytes;
                                    auto dstY = dstZ + y * stride0[1] * bytes;
                                    blit1(cache0, src0Y, cmd->size()->data()[2], stride1[2], 1);
                                    blit2(cache1, src1Y, cmd->size()->data()[2], stride2[2], 1);
                                    proc(dstY, cache0, cache1, cmd->size()->data()[2], -1);
                                }
                            }
                        }
                        break;
                    }
                } while(false);
                if (dst != dstOrigin) {
                    MNN_ASSERT(bytes == 4);
                    // Currently only support add and float32
                    auto dstStride = cmd->view()->GetAs<View>(0)->stride()->data();
                    auto srcF = (const float*)dst;
                    auto dstF = (float*)dstOrigin;
                    int sizeZ = cmd->size()->data()[0];
                    int sizeY = cmd->size()->data()[1];
                    int sizeX = cmd->size()->data()[2];
                    if (cmd->op()->type() == OpType_MatMul) {
                        auto proc = static_cast<CPUBackend*>(backend())->functions()->MNNSelectBinaryFunctionForFloat(cmd->fuse());
                        proc(dstF, dstF, srcF, sizeZ * sizeX, -1);
                        continue;
                    }
                    switch (cmd->fuse()) {
                        case BinaryOpOperation_ADD:
                            for (int z=0; z<sizeZ; ++z) {
                                auto srcZ = srcF + z * outputStride[0];
                                auto dstZ = dstF + z * dstStride[0];
                                for (int y=0; y<sizeY; ++y) {
                                    auto srcY = srcZ + y * outputStride[1];
                                    auto dstY = dstZ + y * dstStride[1];
                                    for (int x=0; x<sizeX; ++x) {
                                        auto dstOffset = x * dstStride[2];
                                        dstY[dstOffset] = dstY[dstOffset] + srcY[x];
                                    }
                                }
                            }
                            break;
                        case BinaryOpOperation_MUL:
                            for (int z=0; z<sizeZ; ++z) {
                                auto srcZ = srcF + z * outputStride[0];
                                auto dstZ = dstF + z * dstStride[0];
                                for (int y=0; y<sizeY; ++y) {
                                    auto srcY = srcZ + y * outputStride[1];
                                    auto dstY = dstZ + y * dstStride[1];
                                    for (int x=0; x<sizeX; ++x) {
                                        auto dstOffset = x * dstStride[2];
                                        dstY[dstOffset] = dstY[dstOffset] * srcY[x];
                                    }
                                }
                            }
                            break;
                        case BinaryOpOperation_SUB:
                            for (int z=0; z<sizeZ; ++z) {
                                auto srcZ = srcF + z * outputStride[0];
                                auto dstZ = dstF + z * dstStride[0];
                                for (int y=0; y<sizeY; ++y) {
                                    auto srcY = srcZ + y * outputStride[1];
                                    auto dstY = dstZ + y * dstStride[1];
                                    for (int x=0; x<sizeX; ++x) {
                                        auto dstOffset = x * dstStride[2];
                                        dstY[dstOffset] = dstY[dstOffset] - srcY[x];
                                    }
                                }
                            }
                            break;
                        default:
                            break;
                    }
                }
            }
        };
        if (mLoop->parallel()) {
            MNN_CONCURRENCY_BEGIN(tId, threadNumber) {
                for (int iter=tId; iter < mLoop->loopNumber(); iter+=threadNumber) {
                    func(iter, tId);
                }
            }
            MNN_CONCURRENCY_END();
        } else {
            for (int iter=0; iter < mLoop->loopNumber(); ++iter) {
                func(iter, 0);
            }
        }
        return NO_ERROR;
    }
private:
    const LoopParam* mLoop;
    std::vector<Tensor*> mStack;
    std::vector<size_t> mStackCap;
    std::vector<std::vector<CmdViewSpan>> mCmdSpans;
    std::vector<ThreadContainer> mContainer;
    MemChunk mCacheBuffer, mFuseBuffer;
    int mMaxCacheSize = 0;
    int mMaxFuseBufferSize = 0;
};

class CPURasterFactory : public CPUBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const {
        if (op->type() == OpType_While) {
            if (op->main_type() != OpParameter_LoopParam) {
                return nullptr;
            }
            auto loop = op->main_as_LoopParam();
            if (nullptr == loop || nullptr == loop->commands() || loop->tensorNumber() <= 0 || loop->loopNumber() < 0) {
                return nullptr;
            }
            return new CPULoop(backend, loop);
        }
        return new CPURaster(backend);
    }
};

REGISTER_CPU_OP_CREATOR(CPURasterFactory, OpType_Raster);
REGISTER_CPU_OP_CREATOR(CPURasterFactory, OpType_While);

}
