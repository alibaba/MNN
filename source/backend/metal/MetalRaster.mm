//
//  MetalRaster.mm
//  MNN
//
//  Created by MNN on 2020/05/09.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#import "backend/metal/MetalRaster.hpp"
#import "backend/metal/MNNMetalContext.h"
#import "core/Macro.h"
#import "backend/metal/MetalBackend.hpp"
#include "core/TensorUtils.hpp"
#include "core/OpCommonUtils.hpp"
#include "MetalShaderSource.hpp"

#if MNN_METAL_ENABLED
namespace MNN {

struct SamplerInfo {
    unsigned int stride[4];//stride[3] + offset
    unsigned int size[4];//size[3] + totalSize
    unsigned int extent[4];//dstStride[3]+dstOffset
};

static void writeSamplerInfo(SamplerInfo& info, const Tensor::InsideDescribe::Region& sampler) {
    int sizeTotal = 1;
    for (int i=0; i<3; ++i) {
        info.size[i] = sampler.size[i];
        info.stride[i] = sampler.src.stride[i];
        info.extent[i] = sampler.dst.stride[i];
        sizeTotal *= info.size[i];
    }
    info.size[3] = sizeTotal;
    info.stride[3] = sampler.src.offset;
    info.extent[3] = sampler.dst.offset;
}
    
static std::string getUnitName(int bytes) {
    std::string unitName;
    switch (bytes) {
        case 1:
            unitName = "uchar";
            break;
        case 2:
            unitName = "short";
            break;
        case 4:
            unitName = "int";
            break;
        case 8:
            unitName = "short4";
            break;
        case 16:
            unitName = "int4";
            break;
        default:
            FUNC_PRINT(bytes);
            break;
    }
    return unitName;
}

static inline MNN_METAL_SHADER(gMultiBlitMetal, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct SamplerInfo {
    uint4 stride;//stride[3] + offset
    uint4 size;//size[3] + totalSize
    uint4 extent;//dstStride[3]+dstOffset
};
kernel void mblit(const device T *in [[buffer(0)]],
                       device T *out [[buffer(1)]],
                       const device uint4* buf [[buffer(2)]],
                       uint3 tgid [[thread_position_in_grid]]) {
    uint4 limit = buf[0];
    const device SamplerInfo* infoP = (const device SamplerInfo*)(buf + 1);
    uint3 gid = tgid;
    gid.x = tgid.x % limit.x;
    uint n = tgid.x / limit.x;
    if (n < limit.y) {
        SamplerInfo info = infoP[n];
        if (gid.x < info.size.x && gid.y < info.size.y && gid.z < info.size.z) {
            uint dstOffset = gid.x * info.extent.x + gid.y * info.extent.y + gid.z * info.extent.z + info.extent.w;
            uint srcOffset = gid.x * info.stride.x + gid.y * info.stride.y + gid.z * info.stride.z + info.stride.w;
            out[int(dstOffset)] = in[int(srcOffset)];
        }
    }
}
)metal");

static inline MNN_METAL_SHADER(gSingleBlitMetal, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct SamplerInfo {
    uint4 stride;//stride[3] + offset
    uint4 size;//size[3] + totalSize
    uint4 extent;//dstStride[3]+dstOffset
};
kernel void sblit(const device T *in [[buffer(0)]],
                       device T *out [[buffer(1)]],
                       constant SamplerInfo &info [[buffer(2)]],
                       uint3 gid [[thread_position_in_grid]]) {
    if (gid.x < info.size.x && gid.y < info.size.y && gid.z < info.size.z) {
        uint dstOffset = gid.x * info.extent.x + gid.y * info.extent.y + gid.z * info.extent.z + info.extent.w;
        uint srcOffset = gid.x * info.stride.x + gid.y * info.stride.y + gid.z * info.stride.z + info.stride.w;
        out[int(dstOffset)] = in[int(srcOffset)];
    }
}
)metal");

static inline MNN_METAL_SHADER(gMultiRasterTemplate, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct SamplerInfo {
    uint4 stride;//stride[3] + offset
    uint4 size;//size[3] + totalSize
    uint4 extent;//dstStride[3]+dstOffset
};
kernel void mraster(const device T *in [[buffer(0)]],
                       device T *out [[buffer(1)]],
                       const device uint4* buf [[buffer(2)]],
                       uint3 tgid [[thread_position_in_grid]]) {
    
    uint4 limit = buf[2];
    const device SamplerInfo* infoP = (const device SamplerInfo*)(buf + 3);
    uint3 gid = tgid;
    gid.x = tgid.x % limit.x;
    uint n = tgid.x / limit.x;
    if (n < limit.y) {
        SamplerInfo info = infoP[n];

        if (gid.x < info.size.x && gid.y < info.size.y && gid.z < info.size.z) {
            uint dstOffset = gid.x * info.extent.x + gid.y * info.extent.y + gid.z * info.extent.z + info.extent.w;
            uint srcOffset = gid.x * info.stride.x + gid.y * info.stride.y + gid.z * info.stride.z + info.stride.w;
        #ifdef INPUT_FORMAT_NCHW
            int srcOffsetReal = srcOffset;
        #elif INPUT_FORMAT_NHWC
            int srcOffsetReal = srcOffset;
        #elif INPUT_FORMAT_C4NHW4
            uint4 src_shape = buf[0];//src nchw
            int src_batch   = src_shape.x;
            int src_channel = src_shape.y;
            int src_height  = src_shape.z;
            int src_width   = src_shape.w;
            int in_w = srcOffset % src_width; srcOffset /= src_width;
            int in_h = srcOffset % src_height; srcOffset /= src_height;
            int in_c = srcOffset % src_channel;
            int in_b = srcOffset / src_channel;
            int srcOffsetReal = (((in_b + (in_c / 4) * src_batch) * src_height + in_h) * src_width + in_w) * 4 + (in_c % 4);
        #endif

        #ifdef OUTPUT_FORMAT_NCHW
            int dstOffsetReal = dstOffset;
        #elif OUTPUT_FORMAT_NHWC
            int dstOffsetReal = dstOffset;
        #elif OUTPUT_FORMAT_C4NHW4
            uint4 dst_shape = buf[1];//dst nchw
            int dst_batch   = dst_shape.x;
            int dst_channel = dst_shape.y;
            int dst_height  = dst_shape.z;
            int dst_width   = dst_shape.w;
            int out_w = dstOffset % dst_width; dstOffset /= dst_width;
            int out_h = dstOffset % dst_height; dstOffset /= dst_height;
            int out_c = dstOffset % dst_channel;
            int out_b = dstOffset / dst_channel;
            int dstOffsetReal = (((out_b + (out_c / 4) * dst_batch) * dst_height + out_h) * dst_width + out_w) * 4 + (out_c % 4);
        #endif
            out[dstOffsetReal] = in[srcOffsetReal];
        }
    }
}
)metal");

static inline MNN_METAL_SHADER(gSingleRasterTemplate, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct SamplerInfo {
    uint4 stride;//stride[3] + offset
    uint4 size;//size[3] + totalSize
    uint4 extent;//dstStride[3]+dstOffset
};
kernel void sraster(const device T *in [[buffer(0)]],
                       device T *out [[buffer(1)]],
                       const device uint4* buf [[buffer(2)]],
                       uint3 gid [[thread_position_in_grid]]) {
    SamplerInfo info = *((const device SamplerInfo*)(buf + 3));
    if (gid.x < info.size.x && gid.y < info.size.y && gid.z < info.size.z) {
        uint dstOffset = gid.x * info.extent.x + gid.y * info.extent.y + gid.z * info.extent.z + info.extent.w;
        uint srcOffset = gid.x * info.stride.x + gid.y * info.stride.y + gid.z * info.stride.z + info.stride.w;
    #ifdef INPUT_FORMAT_NCHW
        int srcOffsetReal = srcOffset;
    #elif INPUT_FORMAT_NHWC
        int srcOffsetReal = srcOffset;
    #elif INPUT_FORMAT_C4NHW4
        uint4 src_shape = buf[0];//src nchw
        int src_batch   = src_shape.x;
        int src_channel = src_shape.y;
        int src_height  = src_shape.z;
        int src_width   = src_shape.w;
        int in_w = srcOffset % src_width; srcOffset /= src_width;
        int in_h = srcOffset % src_height; srcOffset /= src_height;
        int in_c = srcOffset % src_channel;
        int in_b = srcOffset / src_channel;
        int srcOffsetReal = (((in_b + (in_c / 4) * src_batch) * src_height + in_h) * src_width + in_w) * 4 + (in_c % 4);
    #endif

    #ifdef OUTPUT_FORMAT_NCHW
        int dstOffsetReal = dstOffset;
    #elif OUTPUT_FORMAT_NHWC
        int dstOffsetReal = dstOffset;
    #elif OUTPUT_FORMAT_C4NHW4
        uint4 dst_shape = buf[1];//dst nchw
        int dst_batch   = dst_shape.x;
        int dst_channel = dst_shape.y;
        int dst_height  = dst_shape.z;
        int dst_width   = dst_shape.w;
        int out_w = dstOffset % dst_width; dstOffset /= dst_width;
        int out_h = dstOffset % dst_height; dstOffset /= dst_height;
        int out_c = dstOffset % dst_channel;
        int out_b = dstOffset / dst_channel;
        int dstOffsetReal = (((out_b + (out_c / 4) * dst_batch) * dst_height + out_h) * dst_width + out_w) * 4 + (out_c % 4);
    #endif
        out[dstOffsetReal] = in[srcOffsetReal];
    }
}
)metal");

static inline MNN_METAL_SHADER(gFastC4ToNCHWTemplate, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct FastC4ToNCHWInfo {
    uint element;
    uint srcBatch;
    uint srcChannel;
    uint srcArea;
};
kernel void c4_to_nchw(const device T *in [[buffer(0)]],
                       device T *out [[buffer(1)]],
                       constant FastC4ToNCHWInfo& info [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= info.element) {
        return;
    }
    if (info.srcArea == 1 && info.srcBatch == 1) {
        out[gid] = in[gid];
        return;
    }
    uint areaIndex = gid % info.srcArea;
    uint channelBatch = gid / info.srcArea;
    uint channel = channelBatch % info.srcChannel;
    uint batch = channelBatch / info.srcChannel;
    uint srcOffset = (((channel / 4) * info.srcBatch + batch) * info.srcArea + areaIndex) * 4 + (channel % 4);
    out[gid] = in[srcOffset];
}
)metal");

static inline MNN_METAL_SHADER(gFastRawCopyTemplate, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct FastRawCopyInfo {
    uint count;
};
kernel void raw_copy_int4(const device int4 *in [[buffer(0)]],
                          device int4 *out [[buffer(1)]],
                          constant FastRawCopyInfo& info [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= info.count) {
        return;
    }
    out[gid] = in[gid];
}
)metal");

static bool isFullCopyRegion(const Tensor::InsideDescribe::Region& region, const Tensor* output) {
    if (region.src.offset != 0 || region.dst.offset != 0) {
        return false;
    }
    if (!TensorUtils::isCopyRegion(region)) {
        return false;
    }
    return region.size[0] * region.size[1] * region.size[2] == TensorUtils::getRawSize(output);
}

static inline MNN_METAL_SHADER(gFillInt4, R"metal(
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct MemsetInfo {
    int4 value;
    uint4 size;
};
kernel void fill(device int4 *out   [[buffer(0)]],
                       constant MemsetInfo &info        [[buffer(1)]],
                       uint3 gid                 [[thread_position_in_grid]]) {
    if (gid.x < info.size.x) {
        out[gid.x] = info.value;
    }
}
)metal");

id<MTLComputePipelineState> MetalRaster::getBlitPipeline(int bytes, Backend* backend, bool multiRegion) {
    auto mtbn = static_cast<MetalBackend*>(backend);
    std::string pipelineName;
    std::string unitName = getUnitName(bytes);
    if (multiRegion) {
        pipelineName = "blit_multi";
    } else {
        pipelineName = "blit";
    }
    
    std::vector<std::string> keys = {
        unitName,
        pipelineName
    };
    auto pipeline = mtbn->runtime()->findPipeline(keys);
    if (nil == pipeline) {
        MTLCompileOptions *compileOptions = [[MTLCompileOptions alloc] init];
        compileOptions.preprocessorMacros = @{
            @"T" : @(unitName.c_str()),
        };
        if (multiRegion) {
            pipeline = mtbn->makeComputePipelineWithSourceOption(gMultiBlitMetal(), "mblit", compileOptions);
        } else {
            pipeline = mtbn->makeComputePipelineWithSourceOption(gSingleBlitMetal(), "sblit", compileOptions);
        }
        if (nil != pipeline) {
            mtbn->runtime()->insertPipeline(keys, pipeline);
        }
    }
    return pipeline;
}

void MetalRaster::_clear() {
    auto mtbn = static_cast<MetalBackend*>(backend());
    if (nil != mZeroCopy) {
        mtbn->returnConstBuffer(mZeroCopy);
        mZeroCopy = nil;
    }
    if (nil != mFastC4ToNCHWParam) {
        mtbn->returnConstBuffer(mFastC4ToNCHWParam);
        mFastC4ToNCHWParam = nil;
    }
    if (nil != mFastRawCopyParam) {
        mtbn->returnConstBuffer(mFastRawCopyParam);
        mFastRawCopyParam = nil;
    }
    auto bufferAlloc = mtbn->getStaticBufferPool();
    for(auto& iter : mTempInputCopy) {
        bufferAlloc->free(iter.second.blit);
    }
    mTempInputCopy.clear();
    mFastC4ToNCHW = false;
    mFastRawCopy = false;
    mFastInput = nullptr;
}
MetalRaster::MetalRaster(Backend *backend) : MetalExecution(backend) {
    // Do nothing
}
MetalRaster::~MetalRaster() {
    _clear();
}
struct MemsetInfo {
    int value[4];
    uint32_t size[4];
};
ErrorCode MetalRaster::onResize(const std::vector<Tensor *> &____inputs, const std::vector<Tensor *> &outputs) {
    MNN_ASSERT(outputs.size() == 1);
    OpCommonUtils::rasterInputReset(____inputs, outputs[0]);
    auto output = outputs[0];
    auto outputDes = TensorUtils::getDescribe(output);
    auto des = outputDes;
    mNeedZero = !TensorUtils::regionIsFull(output);
    if (outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 && output->length(1) % 4 != 0) {
        mNeedZero = true;
    }
    auto context  = (__bridge MNNMetalContext *)static_cast<MetalBackend *>(backend())->context();
    auto mtbn = static_cast<MetalBackend*>(backend());
    auto bufferAlloc = mtbn->getStaticBufferPool();
    _clear();

    auto bytes = outputs[0]->getType().bytes();
    if (outputs[0]->getType().code == halide_type_float) {
        if (mtbn->useFp16InsteadFp32()) {
            bytes = 2;
        }
    }
    std::string unitName = getUnitName(bytes);
    if (mNeedZero) {
        std::vector<std::string> keys = {
            "fill_int4"
        };
        auto pipeline = mtbn->runtime()->findPipeline(keys);
        if (nil == pipeline) {
            pipeline = mtbn->makeComputePipelineWithSourceOption(gFillInt4(), "fill", nil);
            if (nil != pipeline) {
                mtbn->runtime()->insertPipeline(keys, pipeline);
            }
        }
        if (nil == pipeline) {
            mNeedZero = false;
            return NOT_SUPPORT;
        }
        mZeroPipeline = pipeline;
        mZeroCopy = mtbn->getConstBuffer(sizeof(MemsetInfo));
    }

    mOutputPtr = output;
    if (!mNeedZero && des->regions.size() == 1 && outputDes->dimensionFormat == MNN_DATA_FORMAT_NCHW) {
        auto& slice = des->regions[0];
        auto origin = slice.origin;
        if (origin != nullptr && TensorUtils::getDescribe(origin)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
            isFullCopyRegion(slice, output) && TensorUtils::getRawSize(origin) == TensorUtils::getRawSize(output)) {
            int srcArea = 1;
            for (int i = 2; i < origin->dimensions(); ++i) {
                srcArea *= origin->length(i);
            }
            if (origin->length(0) > 0 && origin->length(1) > 0 && srcArea > 0) {
                size_t rawBytes = (size_t)TensorUtils::getRawSize(output) * bytes;
                if (srcArea == 1 && origin->length(0) == 1 && rawBytes >= 65536 && rawBytes % 16 == 0) {
                    struct FastRawCopyInfo {
                        uint32_t count;
                    };
                    std::vector<std::string> keys = {"fast_raw_copy_int4"};
                    auto pipeline = mtbn->runtime()->findPipeline(keys);
                    if (nil == pipeline) {
                        pipeline = mtbn->makeComputePipelineWithSourceOption(gFastRawCopyTemplate(), "raw_copy_int4",
                                                                              nil);
                        if (nil != pipeline) {
                            mtbn->runtime()->insertPipeline(keys, pipeline);
                        }
                    }
                    if (nil == pipeline) {
                        return NOT_SUPPORT;
                    }
                    mFastRawCopy = true;
                    mFastInput = origin;
                    mFastRawCopyParam = mtbn->getConstBuffer(sizeof(FastRawCopyInfo));
                    auto info = (FastRawCopyInfo*)mFastRawCopyParam.contents;
                    info->count = (uint32_t)(rawBytes / 16);
                    mFastRawCopyPipeline = pipeline;
                    mFastRawCopyThreads = [context computeBestGroupAndLocal:pipeline
                                                                     threads:MTLSizeMake(info->count, 1, 1)];
                    return NO_ERROR;
                }
                struct FastC4ToNCHWInfo {
                    uint32_t element;
                    uint32_t srcBatch;
                    uint32_t srcChannel;
                    uint32_t srcArea;
                };
                std::vector<std::string> keys = {unitName, "fast_c4_to_nchw"};
                auto pipeline = mtbn->runtime()->findPipeline(keys);
                if (nil == pipeline) {
                    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
                    options.preprocessorMacros = @{@"T" : @(unitName.c_str())};
                    pipeline = mtbn->makeComputePipelineWithSourceOption(gFastC4ToNCHWTemplate(), "c4_to_nchw",
                                                                          options);
                    if (nil != pipeline) {
                        mtbn->runtime()->insertPipeline(keys, pipeline);
                    }
                }
                if (nil == pipeline) {
                    return NOT_SUPPORT;
                }
                mFastC4ToNCHW = true;
                mFastInput = origin;
                mFastC4ToNCHWParam = mtbn->getConstBuffer(sizeof(FastC4ToNCHWInfo));
                auto info = (FastC4ToNCHWInfo*)mFastC4ToNCHWParam.contents;
                info->element = (uint32_t)TensorUtils::getRawSize(output);
                info->srcBatch = (uint32_t)origin->length(0);
                info->srcChannel = (uint32_t)origin->length(1);
                info->srcArea = (uint32_t)srcArea;
                mFastC4ToNCHWPipeline = pipeline;
                mFastC4ToNCHWThreads = [context computeBestGroupAndLocal:pipeline
                                                                  threads:MTLSizeMake(info->element, 1, 1)];
                return NO_ERROR;
            }
        }
    }
#ifndef MNN_METAL_FORBID_RASTER_C4
    if (outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4) {
        bool fast = true;
        for (int i=0; i< des->regions.size(); ++i) {
            auto& slice = des->regions[i];
            if (TensorUtils::getDescribe(slice.origin)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
                fast = false;
                break;
            }
            if (!OpCommonUtils::canBlitFast(slice, output, 4, true)) {
                fast = false;
                break;
            }
        }
        if (fast) {
            auto pipeline = getBlitPipeline(bytes * 4, backend(), true);
            if (nil == pipeline) {
                return NOT_SUPPORT;
            }
            mBlitPipeline.resize(1);
            mBlitPipeline[0] = pipeline;
            std::map<Tensor*, std::vector<int>> collectForTensor;
            for (int i=0; i< des->regions.size(); ++i) {
                auto& slice = des->regions[i];
                Tensor* t = slice.origin;
                auto coliter = collectForTensor.find(t);
                if (coliter == collectForTensor.end()) {
                    collectForTensor.insert(std::make_pair(t, std::vector<int>{i}));
                } else {
                    coliter->second.emplace_back(i);
                }
            }
            for (auto& iter : collectForTensor) {
                BlitInfo blit;
                auto memory = bufferAlloc->alloc(sizeof(SamplerInfo) * iter.second.size() + 4 * sizeof(uint32_t));
                blit.blit = std::make_pair(memory.first, memory.second);
                auto buffer = ((MetalRuntimeAllocator::MetalBufferAlloc*)memory.first)->getBuffer();

                auto infoP = (SamplerInfo*)((uint8_t*)[buffer contents] + 4 * sizeof(uint32_t) + memory.second);
                uint32_t maxSize[3] = {1, 1, 1};
                for (int v=0; v<iter.second.size(); ++v) {
                    auto& oldr = des->regions[iter.second[v]];
                    Tensor::InsideDescribe::Region slice;
                    OpCommonUtils::turnToPackRegion(oldr, slice, output, 4, true);
                    slice.dst.offset /= 4;
                    slice.src.offset /= 4;
                    writeSamplerInfo(infoP[v], slice);
                    maxSize[0] = ALIMAX(maxSize[0], slice.size[0]);
                    maxSize[1] = ALIMAX(maxSize[1], slice.size[1]);
                    maxSize[2] = ALIMAX(maxSize[2], slice.size[2]);
                }
                ((uint32_t*)((uint8_t*)[buffer contents] + memory.second))[0] = maxSize[0];
                 ((uint32_t*)((uint8_t*)[buffer contents] + memory.second))[1] = iter.second.size();
                auto local = [context computeBestGroupAndLocal:mBlitPipeline[0] threads:MTLSizeMake(maxSize[0] * iter.second.size(), maxSize[1], maxSize[2])];
                blit.global = local.first;
                blit.local = local.second;
                mTempInputCopy.emplace_back(std::make_pair(iter.first, blit));
            }
            return NO_ERROR;
        }
    }
#endif
    
    std::vector<std::pair<Tensor*, std::vector<int>>> collectForTensor;
    std::map<Tensor*, int> tensorExists;
    for (int i=0; i< des->regions.size(); ++i) {
        auto& slice = des->regions[i];
        if (nullptr == slice.origin) {
            continue;
        }
        Tensor* t = slice.origin;
        auto coliter = tensorExists.find(t);
        if (coliter == tensorExists.end()) {
            collectForTensor.emplace_back(std::make_pair(t, std::vector<int>{i}));
            tensorExists.insert(std::make_pair(t, tensorExists.size()));
        } else {
            auto index = coliter->second;
            collectForTensor[index].second.emplace_back(i);
        }
    }
    
    NSString* input_format;
    NSString* output_format;
    if(outputDes->dimensionFormat == MNN_DATA_FORMAT_NCHW) {
        output_format = @"OUTPUT_FORMAT_NCHW";
    } else if(outputDes->dimensionFormat == MNN_DATA_FORMAT_NHWC) {
        output_format = @"OUTPUT_FORMAT_NHWC";
    } else {
        output_format = @"OUTPUT_FORMAT_C4NHW4";
    }
    mBlitPipeline.resize(collectForTensor.size());
    int index = 0;
    for (auto& iter : collectForTensor) {
        auto origin = iter.first;

        if(TensorUtils::getDescribe(origin)->dimensionFormat == MNN_DATA_FORMAT_NCHW) {
            input_format = @"INPUT_FORMAT_NCHW";
        } else if(TensorUtils::getDescribe(origin)->dimensionFormat == MNN_DATA_FORMAT_NHWC) {
            input_format = @"INPUT_FORMAT_NHWC";
        } else {
            input_format = @"INPUT_FORMAT_C4NHW4";
        }
        std::vector<std::string> keys = {
            std::string([input_format UTF8String]),
            std::string([output_format UTF8String]),
            unitName,
        };
        if(iter.second.size() == 1) {
            keys.emplace_back("direct_raster_single");
        } else {
            keys.emplace_back("direct_raster_multi");
        }
        auto pipeline = mtbn->runtime()->findPipeline(keys);
        
        if(nullptr == pipeline) {
            MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
            options.preprocessorMacros = @{
                input_format : @"1",
                output_format : @"1",
                @"T" : @(unitName.c_str()),
            };
            if(iter.second.size() == 1) {
                pipeline = mtbn->makeComputePipelineWithSourceOption(gSingleRasterTemplate(), "sraster", options);
            } else {
                pipeline = mtbn->makeComputePipelineWithSourceOption(gMultiRasterTemplate(), "mraster", options);
            }
            if (nil != pipeline) {
                mtbn->runtime()->insertPipeline(keys, pipeline);
            }
        }
        if (nil == pipeline) {
            return NOT_SUPPORT;
        }
        mBlitPipeline[index] = pipeline;
        
        BlitInfo blit;
        auto memory = bufferAlloc->alloc(sizeof(SamplerInfo) * iter.second.size() + 12 * sizeof(uint32_t));
        blit.blit = std::make_pair(memory.first, memory.second);
        auto buffer = ((MetalRuntimeAllocator::MetalBufferAlloc*)memory.first)->getBuffer();

        auto infoP = (SamplerInfo*)((uint8_t*)[buffer contents] + 12 * sizeof(uint32_t) + memory.second);

        uint32_t maxSize[3] = {1, 1, 1};
        for (int v=0; v<iter.second.size(); ++v) {
            auto& slice = des->regions[iter.second[v]];
            writeSamplerInfo(infoP[v], slice);
            maxSize[0] = ALIMAX(maxSize[0], slice.size[0]);
            maxSize[1] = ALIMAX(maxSize[1], slice.size[1]);
            maxSize[2] = ALIMAX(maxSize[2], slice.size[2]);
        }
        
        uint32_t* shape = (uint32_t*)((uint8_t*)[buffer contents] + memory.second);
        int origin_area = 1;
        for(int i = 2; i < origin->dimensions(); i++) {
            origin_area *= origin->shape()[i];
        }
        int output_area = 1;
        for(int i = 2; i < output->dimensions(); i++) {
            output_area *= output->length(i);
        }
        shape[0] = ALIMAX(1, origin->length(0));
        shape[1] = ALIMAX(1, origin->length(1));
        shape[2] = ALIMAX(1, origin_area);
        shape[3] = 1;
        shape[4] = ALIMAX(1, output->length(0));
        shape[5] = ALIMAX(1, output->length(1));
        shape[6] = ALIMAX(1, output_area);
        shape[7] = 1;
        shape[8] = maxSize[0];
        shape[9] = iter.second.size();

        auto local = [context computeBestGroupAndLocal:mBlitPipeline[index++] threads:MTLSizeMake(maxSize[0] * iter.second.size(), maxSize[1], maxSize[2])];
        blit.global = local.first;
        blit.local = local.second;
        mTempInputCopy.emplace_back(std::make_pair(iter.first, blit));
    }
    return NO_ERROR;
}

void MetalRaster::onEncode(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, id<MTLComputeCommandEncoder> encoder) {
    auto backend = static_cast<MetalBackend *>(this->backend());
    auto context = (__bridge MNNMetalContext *)backend->context();

    if (mNeedZero) {
        size_t sizeInBytes = backend->getTensorSizeInBytes(outputs[0]);
        size_t size = sizeInBytes / (4 * sizeof(int32_t));
        auto ptr = (MemsetInfo*)[mZeroCopy contents];
        ptr->size[0] = (uint32_t)size;
        [encoder setComputePipelineState:mZeroPipeline];
        MetalBackend::setTensor(mOutputPtr, encoder, 0);
        [encoder setBuffer: mZeroCopy offset:0 atIndex: 1];
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(size, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (mFastRawCopy) {
        [encoder setComputePipelineState:mFastRawCopyPipeline];
        MetalBackend::setTensor(mFastInput, encoder, 0);
        MetalBackend::setTensor(mOutputPtr, encoder, 1);
        [encoder setBuffer:mFastRawCopyParam offset:0 atIndex:2];
        [encoder dispatchThreadgroups:mFastRawCopyThreads.first threadsPerThreadgroup:mFastRawCopyThreads.second];
        return;
    }
    if (mFastC4ToNCHW) {
        [encoder setComputePipelineState:mFastC4ToNCHWPipeline];
        MetalBackend::setTensor(mFastInput, encoder, 0);
        MetalBackend::setTensor(mOutputPtr, encoder, 1);
        [encoder setBuffer:mFastC4ToNCHWParam offset:0 atIndex:2];
        [encoder dispatchThreadgroups:mFastC4ToNCHWThreads.first threadsPerThreadgroup:mFastC4ToNCHWThreads.second];
        return;
    }
    
    bool singlePipeline = false;
    int index = 0;
    if(mBlitPipeline.size() == 1) {
        singlePipeline = true;
        [encoder setComputePipelineState:mBlitPipeline[0]];
    } else {
        MNN_ASSERT(mTempInputCopy.size() == mBlitPipeline.size());
    }
    for (auto& iter : mTempInputCopy) {
        if(!singlePipeline) {
            [encoder setComputePipelineState:mBlitPipeline[index++]];
        }
        MetalBackend::setTensor(iter.first, encoder, 0);
        MetalBackend::setTensor(mOutputPtr, encoder, 1);
        auto& blit = iter.second;
        auto buffer = ((MetalRuntimeAllocator::MetalBufferAlloc*)blit.blit.first)->getBuffer();
        [encoder setBuffer: buffer offset:blit.blit.second atIndex: 2];

        [encoder dispatchThreadgroups:blit.global threadsPerThreadgroup:blit.local];
    }
}

class MetalRasterCreator : public MetalBackend::Creator {
public:
    virtual Execution *onCreate(const std::vector<Tensor *> &inputs, const MNN::Op *op, Backend *backend, const std::vector<Tensor *>& outputs) const {

        return new MetalRaster(backend);
    }
};
REGISTER_METAL_OP_CREATOR(MetalRasterCreator, OpType_Raster);
} // namespace MNN
#endif /* MNN_METAL_ENABLED */
