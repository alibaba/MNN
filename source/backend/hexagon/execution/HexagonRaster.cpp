#include "HexagonRaster.hpp"

#include "backend/hexagon/backend/HexagonBackend.hpp"
#include "backend/hexagon/backend/HexagonRuntime.hpp"
#include "core/TensorUtils.hpp"
#include "core/OpCommonUtils.hpp"
#include "backend/hexagon/htp-ops-lib/include/htp_command.h"
#include <algorithm>
#include <cstdint>
namespace MNN {
//#define HEXAGON_DEBUG

namespace {
static void appendZeroCmd(HexagonBackend* backend, Tensor* output, std::vector<HexagonCommand>& dst) {
    auto dstDev = HexagonBackend::getDevicePtr(output);
    int size = (int)backend->getSize(output);
    int params[] = {size};
    std::vector<std::pair<int, int>> inputFds;
    std::vector<std::pair<int, int>> outputFds = {dstDev};
    std::vector<Tensor*> cmdOutputs = {output};
    dst.emplace_back();
    dst.back().build(backend, DSP_OP_ZERO, params, sizeof(params), inputFds,  outputFds,  {}, cmdOutputs);
}

static int computeArea(const Tensor* tensor) {
    int area = 1;
    for (int d = 2; d < tensor->dimensions(); ++d) {
        area *= tensor->length(d);
    }
    return area;
}

static bool turnArea1ChannelSliceToC4Regions(const Tensor::InsideDescribe::Region& slice, const Tensor* output,
                                             int pack,
                                             std::vector<std::shared_ptr<Tensor::InsideDescribe::Region>>& regions) {
    auto origin = slice.origin;
    if (origin == nullptr || pack <= 0 || origin->dimensions() > 4 || output->dimensions() > 4) {
        return false;
    }
    if (computeArea(origin) != 1 || computeArea(output) != 1) {
        return false;
    }
    const int batch = origin->batch();
    const int srcChannel = origin->channel();
    const int dstBatch = output->batch();
    const int dstChannel = output->channel();
    if (batch <= 0 || srcChannel <= 0 || dstBatch != batch || dstChannel <= 0) {
        return false;
    }
    if (slice.size[0] != batch || slice.size[1] != dstChannel || slice.size[2] != 1) {
        return false;
    }
    if (slice.src.stride[0] != srcChannel || slice.src.stride[1] != 1 ||
        slice.dst.stride[0] != dstChannel || slice.dst.stride[1] != 1) {
        return false;
    }
    if (slice.src.offset < 0 || slice.dst.offset != 0 || slice.src.offset + dstChannel > srcChannel) {
        return false;
    }
    if (slice.src.offset % pack == 0 && dstChannel % pack == 0) {
        return false;
    }

    struct Segment {
        int blockStart;
        int blockCount;
        int srcBlockDelta;
        int srcLane;
        int dstLane;
        int len;
    };
    std::vector<Segment> segments;
    const int dstBlocks = UP_DIV(dstChannel, pack);
    for (int dstBlock = 0; dstBlock < dstBlocks; ++dstBlock) {
        const int valid = std::min(pack, dstChannel - dstBlock * pack);
        int copied = 0;
        while (copied < valid) {
            const int srcAbs = slice.src.offset + dstBlock * pack + copied;
            const int srcBlock = srcAbs / pack;
            const int srcLane = srcAbs % pack;
            const int len = std::min(valid - copied, pack - srcLane);
            const int srcBlockDelta = srcBlock - dstBlock;
            const int dstLane = copied;
            if (!segments.empty()) {
                auto& last = segments.back();
                if (last.blockStart + last.blockCount == dstBlock &&
                    last.srcBlockDelta == srcBlockDelta && last.srcLane == srcLane &&
                    last.dstLane == dstLane && last.len == len) {
                    last.blockCount++;
                    copied += len;
                    continue;
                }
            }
            segments.push_back({dstBlock, 1, srcBlockDelta, srcLane, dstLane, len});
            copied += len;
        }
    }

    for (auto& seg : segments) {
        std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
        auto& c4 = *newSlice;
        c4.origin = origin;
        c4.size[0] = batch;
        c4.size[1] = seg.blockCount;
        c4.size[2] = seg.len;
        const int srcBlock = seg.blockStart + seg.srcBlockDelta;
        c4.src.offset = srcBlock * batch * pack + seg.srcLane;
        c4.dst.offset = seg.blockStart * batch * pack + seg.dstLane;
        c4.src.stride[0] = pack;
        c4.dst.stride[0] = pack;
        c4.src.stride[1] = batch * pack;
        c4.dst.stride[1] = batch * pack;
        c4.src.stride[2] = 1;
        c4.dst.stride[2] = 1;
        regions.emplace_back(std::move(newSlice));
    }
    return !segments.empty();
}

// Flat identity copy between area-1 NC4HW4 views with C2 % C1 == 0 is a 3D affine permutation of pack blocks.
static bool turnPackBlockPermuteRegion(const Tensor::InsideDescribe::Region& slice, const Tensor* output, int pack,
                                       Tensor::InsideDescribe::Region& region) {
    auto origin = slice.origin;
    if (origin == nullptr || pack <= 0) {
        return false;
    }
    if (slice.size[0] != 1 || slice.size[1] != 1 || slice.src.offset != 0 || slice.dst.offset != 0 ||
        slice.src.stride[2] != 1 || slice.dst.stride[2] != 1) {
        return false;
    }
    if (origin->dimensions() != 4 || output->dimensions() != 4 || origin->height() != 1 || origin->width() != 1 ||
        output->height() != 1 || output->width() != 1) {
        return false;
    }
    const int c1 = origin->channel(), b1 = origin->batch();
    const int c2 = output->channel(), b2 = output->batch();
    if (c1 <= 0 || c2 <= 0 || b1 <= 0 || b2 <= 0 || c1 % pack != 0 || c2 % pack != 0 || c2 % c1 != 0) {
        return false;
    }
    if ((int64_t)b1 * c1 != (int64_t)b2 * c2 || (int64_t)slice.size[2] != (int64_t)b2 * c2) {
        return false;
    }
    const int nb1 = c1 / pack;
    const int ratio = c2 / c1;
    region.size[0] = ratio;
    region.size[1] = nb1;
    region.size[2] = b2;
    region.src.offset = 0;
    region.src.stride[0] = 1;
    region.src.stride[1] = b1;
    region.src.stride[2] = ratio;
    region.dst.offset = 0;
    region.dst.stride[0] = nb1 * b2;
    region.dst.stride[1] = b2;
    region.dst.stride[2] = 1;
    return true;
}

static bool turnAlignedC4Region(const Tensor::InsideDescribe::Region& slice, const Tensor* output, int pack,
                                Tensor::InsideDescribe::Region& region) {
    if (!OpCommonUtils::canBlitFast(slice, output, pack, true)) {
        return false;
    }
    OpCommonUtils::turnToPackRegion(slice, region, output, pack, true);
    if (region.src.offset % pack != 0 || region.dst.offset % pack != 0) {
        return false;
    }
    region.src.offset /= pack;
    region.dst.offset /= pack;
    return true;
}
}

HexagonRaster::HexagonRaster(Backend* backend) : HexagonExecution(backend) {
}

HexagonRaster::~HexagonRaster() = default;

void HexagonRaster::releaseDynamicTemps() {
    for (auto& iter : mTempInput) {
        if (iter.second && TensorUtils::getDescribeOrigin(iter.second.get())->mem.get() != nullptr) {
            backend()->onReleaseBuffer(iter.second.get(), Backend::DYNAMIC);
        }
    }
    if (mTempOutput && TensorUtils::getDescribeOrigin(mTempOutput.get())->mem.get() != nullptr) {
        backend()->onReleaseBuffer(mTempOutput.get(), Backend::DYNAMIC);
    }
}

ErrorCode HexagonRaster::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                    std::vector<HexagonCommand>& dst) {
    auto output = outputs[0];
    OpCommonUtils::rasterInputReset(inputs, output);
    mBytes = HexagonBackend::getBytes(outputs[0]);
    auto des = TensorUtils::getDescribe(output);
    auto outputDes = TensorUtils::getDescribe(output);
    auto hexagonBackend = static_cast<HexagonBackend*>(backend());
    const int pack = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().vectorSize;
    dst.reserve(dst.size() + des->regions.size() + inputs.size() + outputs.size() + 8);

    mNeedZero = !TensorUtils::regionIsFull(output);

    releaseDynamicTemps();
    mTempInput.clear();
    mCacheRegions.clear();
    mTempOutput = nullptr;
    mTempInputCopy.clear();

    mSingleConvert.type = 0;
    if (des->regions.size() == 1) {
        OpCommonUtils::turnRegion2Convert(des->regions[0], output, mSingleConvert);
        if (mSingleConvert.type == 1) {
            auto input = inputs[0];
            auto srcDev = HexagonBackend::getDevicePtr(input);
            auto dstDev = HexagonBackend::getDevicePtr(output);

            int batch = mSingleConvert.batch;
            int channel = mSingleConvert.channel;
            int area = mSingleConvert.area;

            auto source = TensorUtils::getDescribe(input)->dimensionFormat;
            auto dest = TensorUtils::getDescribe(output)->dimensionFormat;

            int convertType;
            if (input->dimensions() > 4 && output->dimensions() > 4) {
                convertType = 2;
            } else if (input->dimensions() <= 1 || source == dest) {
                convertType = 2;
                if (source == MNN_DATA_FORMAT_NC4HW4) {
                    auto pack = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().vectorSize;
                    if (pack <= 0) pack = 4;
                    channel = UP_DIV(channel, pack) * pack;
                }
            } else {
                convertType = (source == MNN_DATA_FORMAT_NC4HW4) ? 0 : 1;
            }
            int params[] = {batch, area, channel, mBytes, convertType};
#ifdef HEXAGON_DEBUG
            MNN_PRINT("HexagonRaster single convert cmd params: batch=%d, area=%d, channel=%d, mBytes=%d, convertType=%d\n", batch, area, channel, mBytes, convertType);
#endif
            std::vector<std::pair<int, int>> inputFds = {srcDev};
            std::vector<std::pair<int, int>> outputFds = {dstDev};

            std::vector<Tensor*> cmdInputs = {input};
            std::vector<Tensor*> cmdOutputs = {output};
            dst.emplace_back();
            dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_TENSOR_CONVERT, params, sizeof(params),
                             inputFds,  outputFds,  cmdInputs, cmdOutputs);
            return NO_ERROR;
        }
    }
    mRegionCount = (int)des->regions.size();
    if (mRegionCount == 0) {
        return NO_ERROR;
    }

    if (mBytes == 2 && pack == 64 && output->dimensions() == 4 &&
        outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 && des->regions.size() >= 2 &&
        tryBuildConcatC64(des, output, hexagonBackend, dst)) {
        mRegionCount = 0;
        return NO_ERROR;
    }

    auto midFormat = MNN_DATA_FORMAT_NCHW;
    int rasterBytes = mBytes;
    bool directC4Raster = false;
    bool directC4NeedZero = false;

    if (outputDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 && output->dimensions() == 4 && des->regions.size() == 1) {
        auto& slice = des->regions[0];
        auto origin = slice.origin;
        if (origin != nullptr) {
            auto originDes = TensorUtils::getDescribe(origin);
            int srcArea = 1;
            int dstArea = 1;
            for (int d = 2; d < origin->dimensions(); ++d) {
                srcArea *= origin->length(d);
            }
            for (int d = 2; d < output->dimensions(); ++d) {
                dstArea *= output->length(d);
            }
            const int inner = slice.size[2];
            const bool supportFlattenCW =
                originDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 &&
                origin->batch() == 1 && dstArea == 1 && inner > 0 &&
                origin->channel() % pack == 0 && output->channel() == origin->channel() * inner &&
                output->batch() == slice.size[0] && srcArea == slice.size[0] * inner &&
                slice.src.offset == 0 && slice.dst.offset == 0 &&
                slice.src.stride[0] == origin->width() && slice.src.stride[1] == srcArea && slice.src.stride[2] == 1 &&
                slice.dst.stride[0] == output->channel() && slice.dst.stride[1] == inner && slice.dst.stride[2] == 1;
            if (supportFlattenCW) {
                auto srcDev = HexagonBackend::getDevicePtr(origin);
                auto dstDev = HexagonBackend::getDevicePtr(output);
                int params[] = {output->batch(), inner, origin->channel(), mBytes, 3};
#ifdef HEXAGON_DEBUG
                MNN_PRINT("HexagonRaster flatten-cw convert cmd params: batch=%d, inner=%d, channel=%d, mBytes=%d, convertType=3\n",
                          params[0], params[1], params[2], params[3]);
#endif
                std::vector<std::pair<int, int>> inputFds = {srcDev};
                std::vector<std::pair<int, int>> outputFds = {dstDev};
                std::vector<Tensor*> cmdInputs = {origin};
                std::vector<Tensor*> cmdOutputs = {output};
                dst.emplace_back();
                dst.back().build(hexagonBackend, DSP_OP_TENSOR_CONVERT, params, sizeof(params),
                                 inputFds, outputFds, cmdInputs, cmdOutputs);
                return NO_ERROR;
            }
        }
    }

    if (pack > 0 && MNN_DATA_FORMAT_NC4HW4 == outputDes->dimensionFormat &&
        output->dimensions() > 1 && output->dimensions() <= 4) {
        bool supportArea1C4 = true;
        std::vector<std::pair<Tensor*, Tensor::InsideDescribe::Region*>> c4Copies;
        std::vector<std::shared_ptr<Tensor::InsideDescribe::Region>> c4Regions;
        for (int i = 0; i < des->regions.size(); ++i) {
            auto& slice = des->regions[i];
            auto origin = slice.origin;
            auto originDesc = origin == nullptr ? nullptr : TensorUtils::getDescribe(origin);
            if (originDesc == nullptr || originDesc->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
                supportArea1C4 = false;
                break;
            }
            const size_t oldSize = c4Regions.size();
            if (!turnArea1ChannelSliceToC4Regions(slice, output, pack, c4Regions)) {
                supportArea1C4 = false;
                break;
            }
            for (size_t r = oldSize; r < c4Regions.size(); ++r) {
                c4Copies.emplace_back(origin, c4Regions[r].get());
            }
        }
        if (supportArea1C4) {
            directC4Raster = true;
            directC4NeedZero = output->channel() % pack != 0;
            mTempInputCopy = std::move(c4Copies);
            mCacheRegions = std::move(c4Regions);
        } else {
            bool supportAlignedC4 = output->channel() % pack == 0;
            c4Copies.clear();
            c4Regions.clear();
            for (int i = 0; i < des->regions.size(); ++i) {
                auto& slice = des->regions[i];
                auto origin = slice.origin;
                auto originDesc = origin == nullptr ? nullptr : TensorUtils::getDescribe(origin);
                if (originDesc == nullptr || originDesc->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
                    supportAlignedC4 = false;
                    break;
                }
                std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
                if (!turnAlignedC4Region(slice, output, pack, *newSlice)) {
                    supportAlignedC4 = false;
                    break;
                }
                c4Copies.emplace_back(origin, newSlice.get());
                c4Regions.emplace_back(std::move(newSlice));
            }
            if (supportAlignedC4) {
                directC4Raster = true;
                rasterBytes = mBytes * pack;
                mTempInputCopy = std::move(c4Copies);
                mCacheRegions = std::move(c4Regions);
            }
            if (!directC4Raster) {
                bool supportPackPermute = output->channel() % pack == 0;
                c4Copies.clear();
                c4Regions.clear();
                for (int i = 0; i < des->regions.size(); ++i) {
                    auto& slice = des->regions[i];
                    auto origin = slice.origin;
                    auto originDesc = origin == nullptr ? nullptr : TensorUtils::getDescribe(origin);
                    if (originDesc == nullptr || originDesc->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
                        supportPackPermute = false;
                        break;
                    }
                    std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
                    if (!turnPackBlockPermuteRegion(slice, output, pack, *newSlice)) {
                        supportPackPermute = false;
                        break;
                    }
                    c4Copies.emplace_back(origin, newSlice.get());
                    c4Regions.emplace_back(std::move(newSlice));
                }
                if (supportPackPermute) {
                    directC4Raster = true;
                    rasterBytes = mBytes * pack;
                    mTempInputCopy = std::move(c4Copies);
                    mCacheRegions = std::move(c4Regions);
#ifdef HEXAGON_DEBUG
                    MNN_PRINT("HexagonRaster pack-block permute: %d region(s), out ch=%d src ch=%d\n",
                              (int)mTempInputCopy.size(), output->channel(), des->regions[0].origin->channel());
#endif
                }
            }
        }
    }

    // The regions index the NCHW view, so a packed output always needs the NCHW staging tensor (as CPURaster
    // does) -- including 2-D outputs, whose packed layout [C/pack][N][pack] differs from [N][C] too.
    if (!directC4Raster && MNN_DATA_FORMAT_NC4HW4 == outputDes->dimensionFormat && output->dimensions() >= 2 &&
        output->dimensions() <= 4) {
        mTempOutput.reset(new Tensor);
        TensorUtils::setupTensorInfo(output, mTempOutput.get(), midFormat);
        auto res = backend()->onAcquireBuffer(mTempOutput.get(), Backend::DYNAMIC);
        if (!res) {
            releaseDynamicTemps();
            return OUT_OF_MEMORY;
        }
    }

    TensorUtils::FuseWrap fuseUtils;
    if (!directC4Raster) {
        for (int i = 0; i < des->regions.size(); ++i) {
            auto& slice = des->regions[i];
            auto origin = slice.origin;
            if (nullptr == origin) {
                continue;
            }

            auto originDesc = TensorUtils::getDescribe(origin);
            if (originDesc == nullptr) {
                mTempInputCopy.emplace_back(std::make_pair(origin, &slice));
                continue;
            }
            // Only 4-D NC4HW4 tensors are physically channel-packed; MNN stores >4-D "NC4HW4"
            // tensors linearly, so blit them as-is instead of running a pack64<->NCHW convert.
            if (originDesc->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 || origin->dimensions() > 4) {
                mTempInputCopy.emplace_back(std::make_pair(origin, &slice));
                continue;
            }

            int channel = origin->channel();
            int batch = origin->batch();
            int area = 1;
            for (int d = 2; d < origin->dimensions(); d++) {
                area *= origin->length(d);
            }

            if (batch > 0 && area == 1 && channel % pack == 0 && output->channel() % pack == 0) {
                Tensor::InsideDescribe::Region regionTmp;
                regionTmp.src.offset = 0;
                regionTmp.src.stride[0] = batch * pack;
                regionTmp.src.stride[1] = pack;
                regionTmp.src.stride[2] = 1;
                regionTmp.dst.offset = 0;
                regionTmp.dst.stride[0] = pack;
                regionTmp.dst.stride[1] = channel;
                regionTmp.dst.stride[2] = 1;
                regionTmp.size[0] = channel / pack;
                regionTmp.size[1] = batch;
                regionTmp.size[2] = pack;
                regionTmp.origin = slice.origin;
                bool merge = fuseUtils.match(regionTmp, slice);
                if (merge) {
                    std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
                    *newSlice = slice;
                    fuseUtils.apply(regionTmp, *newSlice);
                    mTempInputCopy.emplace_back(std::make_pair(origin, newSlice.get()));
                    mCacheRegions.emplace_back(newSlice);
                    continue;
                }
            }

            if (batch == 1 && channel % pack == 0 && output->channel() % pack == 0) {
                Tensor::InsideDescribe::Region regionTmp;
                regionTmp.src.offset = 0;
                regionTmp.src.stride[0] = area * pack;
                regionTmp.src.stride[1] = 1;
                regionTmp.src.stride[2] = pack;
                regionTmp.dst.offset = 0;
                regionTmp.dst.stride[0] = area * pack;
                regionTmp.dst.stride[1] = area;
                regionTmp.dst.stride[2] = 1;
                regionTmp.size[0] = channel / pack;
                regionTmp.size[1] = pack;
                regionTmp.size[2] = area;
                regionTmp.origin = slice.origin;
                bool merge = fuseUtils.match(regionTmp, slice);
                if (merge) {
                    std::shared_ptr<Tensor::InsideDescribe::Region> newSlice(new Tensor::InsideDescribe::Region);
                    *newSlice = slice;
                    fuseUtils.apply(regionTmp, *newSlice);
                    mTempInputCopy.emplace_back(std::make_pair(origin, newSlice.get()));
                    mCacheRegions.emplace_back(newSlice);
                    continue;
                }
            }

            auto tempTensor = mTempInput.find(origin);
            if (tempTensor == mTempInput.end()) {
                std::shared_ptr<Tensor> newTensor(new Tensor);
                TensorUtils::copyShape(origin, newTensor.get());
                TensorUtils::getDescribe(newTensor.get())->dimensionFormat = midFormat;
                TensorUtils::getDescribe(newTensor.get())->quantAttr = TensorUtils::getDescribe(origin)->quantAttr;
                TensorUtils::getDescribe(newTensor.get())->applyQuant = TensorUtils::getDescribe(origin)->applyQuant;
                newTensor->buffer().type = origin->getType();
                TensorUtils::setLinearLayout(newTensor.get());
                mTempInput.insert(std::make_pair(origin, newTensor));
                auto res = backend()->onAcquireBuffer(newTensor.get(), Backend::DYNAMIC);
                if (!res) {
                    releaseDynamicTemps();
                    return OUT_OF_MEMORY;
                }
                TensorUtils::getDescribe(newTensor.get())->useCount = TensorUtils::getDescribe(origin)->useCount;
                tempTensor = mTempInput.find(origin);
            }
            mTempInputCopy.emplace_back(std::make_pair(tempTensor->second.get(), &slice));
        }

        for (auto& iter : mTempInput) {
            auto input = iter.first;
            auto output = iter.second.get();
            auto& subIb = input->buffer();
            auto source = TensorUtils::getDescribe(input)->dimensionFormat;
            auto dest = TensorUtils::getDescribe(output)->dimensionFormat;

            int dims = subIb.dimensions;
            int batch = (dims > 0) ? subIb.dim[0].extent : 1;
            int channel = (dims > 1) ? subIb.dim[1].extent : 1;
            int height = (dims > 2) ? subIb.dim[2].extent : 1;
            int width = (dims > 3) ? subIb.dim[3].extent : 1;
            int area = height * width;

            auto srcDev = HexagonBackend::getDevicePtr(input);
            auto dstDev = HexagonBackend::getDevicePtr(output);

            int convertType;
            if (subIb.dimensions <= 1 || source == dest) {
                convertType = 2;
                if (source == MNN_DATA_FORMAT_NC4HW4) {
                    auto pack = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().vectorSize;
                    if (pack <= 0) pack = 4;
                    channel = UP_DIV(channel, pack) * pack;
                }
            } else {
                convertType = (source == MNN_DATA_FORMAT_NC4HW4) ? 0 : 1;
            }
            int params[] = {batch, area, channel, mBytes, convertType};
#ifdef HEXAGON_DEBUG
            MNN_PRINT("HexagonRaster pre convert cmd params: batch=%d, area=%d, channel=%d, mBytes=%d, convertType=%d\n", batch, area, channel, mBytes, convertType);
#endif
            std::vector<std::pair<int, int>> inputFds = {srcDev};
            std::vector<std::pair<int, int>> outputFds = {dstDev};

            std::vector<Tensor*> cmdInputs = {input};
            std::vector<Tensor*> cmdOutputs = {output};
            dst.emplace_back();
            dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_TENSOR_CONVERT, params, sizeof(params),
                             inputFds,  outputFds,  cmdInputs, cmdOutputs);
        }
    }

    auto dstDev = std::make_pair(0, 0);
    if (mTempOutput != nullptr) {
        dstDev = HexagonBackend::getDevicePtr(mTempOutput.get());
    } else {
        dstDev = HexagonBackend::getDevicePtr(output);
    }

    if (mNeedZero || directC4NeedZero) {
        auto zeroTarget = mTempOutput != nullptr ? mTempOutput.get() : output;
        appendZeroCmd(static_cast<HexagonBackend*>(backend()), zeroTarget, dst);
    }
    mRegionCount = (int)mTempInputCopy.size();
    std::vector<RasterRegion> regions(mRegionCount);

    std::map<std::pair<int, int>, int> srcFdToIndex;
    std::vector<std::pair<int, int>> uniqueSrcFds;
    std::vector<Tensor*> uniqueSrcTensors;

    for (int i = 0; i < mRegionCount; ++i) {
        auto& iter = mTempInputCopy[i];
        auto& slice = *(iter.second);
        auto srcDev = HexagonBackend::getDevicePtr(iter.first);

        auto it = srcFdToIndex.find(srcDev);
        int srcIndex = 0;
        if (it == srcFdToIndex.end()) {
            srcIndex = (int)uniqueSrcFds.size();
            srcFdToIndex[srcDev] = srcIndex;
            uniqueSrcFds.push_back(srcDev);
            uniqueSrcTensors.push_back(iter.first);
        } else {
            srcIndex = it->second;
        }

        auto& region = regions[i];
        region.srcIndex = srcIndex;
        region.srcOffset = slice.src.offset;
        region.dstOffset = slice.dst.offset;

        for (int d = 0; d < 3; ++d) {
            region.size[d] = slice.size[d];
            region.srcStride[d] = slice.src.stride[d];
            region.dstStride[d] = slice.dst.stride[d];
        }
        // The DSP only parallelizes a flat strided line, so collapse regions that are one onto the innermost
        // axis; RoPE's stride-2 halves otherwise run per-element. Contiguous copies already vectorize, so keep them.
        const bool contiguous = region.srcStride[2] == 1 && region.dstStride[2] == 1;
        if (region.size[1] == 1 && region.size[2] == 1 && region.size[0] > 1 && region.srcStride[0] > 0 &&
            region.dstStride[0] > 0 && !(region.srcStride[0] == 1 && region.dstStride[0] == 1)) {
            region.size[2] = region.size[0];
            region.srcStride[2] = region.srcStride[0];
            region.dstStride[2] = region.dstStride[0];
            region.size[0] = 1;
            region.srcStride[0] = 0;
            region.dstStride[0] = 0;
            region.srcStride[1] = 1;
            region.dstStride[1] = 1;
        } else if (!contiguous && region.size[0] > 1 && region.size[1] > 1 && region.size[2] > 1 &&
                   region.srcStride[2] > 0 && region.dstStride[2] > 0 &&
                   (int64_t)region.srcStride[1] == (int64_t)region.size[2] * region.srcStride[2] &&
                   (int64_t)region.srcStride[0] == (int64_t)region.size[1] * region.srcStride[1] &&
                   (int64_t)region.dstStride[1] == (int64_t)region.size[2] * region.dstStride[2] &&
                   (int64_t)region.dstStride[0] == (int64_t)region.size[1] * region.dstStride[1] &&
                   (int64_t)region.size[0] * region.size[1] * region.size[2] <= INT32_MAX) {
            region.size[2] = region.size[0] * region.size[1] * region.size[2];
            region.size[0] = 1;
            region.size[1] = 1;
            region.srcStride[0] = 0;
            region.dstStride[0] = 0;
            region.srcStride[1] = 1;
            region.dstStride[1] = 1;
        }
#ifdef HEXAGON_DEBUG
        auto& reg = regions[i];
        MNN_PRINT("i:%d, size: %d, %d, %d, srcIndex: %d, srcOffset:%d, dstOffset:%d, srcStride: %d, %d, %d, dstStride: %d, %d, %d\n", i, reg.size[0], reg.size[1], reg.size[2], reg.srcIndex, reg.srcOffset, reg.dstOffset, reg.srcStride[0], reg.srcStride[1], reg.srcStride[2], reg.dstStride[0], reg.dstStride[1], reg.dstStride[2]);
#endif
    }

    const int MAX_SRC_PER_CMD = 10;
    int totalSrcCount = (int)uniqueSrcFds.size();
    int numGroups = (totalSrcCount + MAX_SRC_PER_CMD - 1) / MAX_SRC_PER_CMD;

    for (int g = 0; g < numGroups; ++g) {
        int startIdx = g * MAX_SRC_PER_CMD;
        int endIdx = std::min(startIdx + MAX_SRC_PER_CMD, totalSrcCount);
        int groupSrcCount = endIdx - startIdx;

        std::vector<std::pair<int, int>> groupSrcFds(uniqueSrcFds.begin() + startIdx, uniqueSrcFds.begin() + endIdx);

        std::vector<RasterRegion> groupRegions;
        for (int i = 0; i < mRegionCount; ++i) {
            int origSrcIndex = regions[i].srcIndex;
            if (origSrcIndex >= startIdx && origSrcIndex < endIdx) {
                RasterRegion adjustedRegion = regions[i];
                adjustedRegion.srcIndex = origSrcIndex - startIdx;
                groupRegions.push_back(adjustedRegion);
            }
        }

        if (groupRegions.empty()) {
            continue;
        }

        struct MergedRasterParam {
            int regionCount;
            int bytes;
            int srcNumber;
            // Variable length array of regions follows
        } __attribute__((packed));

        size_t paramSize = sizeof(MergedRasterParam) + groupRegions.size() * sizeof(RasterRegion);
        std::vector<uint8_t> paramData(paramSize);
        MergedRasterParam* params = reinterpret_cast<MergedRasterParam*>(paramData.data());
        params->regionCount = groupRegions.size();
        params->bytes = rasterBytes;
        params->srcNumber = groupSrcCount;
        memcpy(paramData.data() + sizeof(MergedRasterParam), groupRegions.data(), groupRegions.size() * sizeof(RasterRegion));

#ifdef HEXAGON_DEBUG
        MNN_PRINT("HexagonRaster raster blit cmd params: regionCount=%d, mBytes=%d, src_number=%d\n", (int)groupRegions.size(), rasterBytes, groupSrcCount);
#endif
        std::vector<std::pair<int, int>> inputFds = groupSrcFds;
        std::vector<std::pair<int, int>> outputFds = {dstDev};
        auto cmdOutputTensor = mTempOutput != nullptr ? mTempOutput.get() : outputs[0];

        std::vector<Tensor*> cmdInputs;
        for (int i = startIdx; i < endIdx; ++i) {
            cmdInputs.push_back(uniqueSrcTensors[i]);
        }
        std::vector<Tensor*> cmdOutputs = {cmdOutputTensor};

        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_RASTER_BLIT, paramData.data(), paramSize,
                         inputFds,  outputFds,  cmdInputs, cmdOutputs);
    }
    if (nullptr != mTempOutput) {
        auto input = mTempOutput.get();
        auto outputTensor = outputs[0];
        auto& subIb = input->buffer();
        auto source = TensorUtils::getDescribe(input)->dimensionFormat;
        auto dest = TensorUtils::getDescribe(outputTensor)->dimensionFormat;

        int dims = subIb.dimensions;
        int batch = (dims > 0) ? subIb.dim[0].extent : 1;
        int channel = (dims > 1) ? subIb.dim[1].extent : 1;
        int height = (dims > 2) ? subIb.dim[2].extent : 1;
        int width = (dims > 3) ? subIb.dim[3].extent : 1;
        int area = height * width;

        auto srcDev2 = HexagonBackend::getDevicePtr(input);
        auto dstDev2 = HexagonBackend::getDevicePtr(outputTensor);

        int convertType;
        if (subIb.dimensions <= 1 || source == dest) {
            convertType = 2;
            if (source == MNN_DATA_FORMAT_NC4HW4) {
                auto pack = static_cast<const HexagonRuntime*>(backend()->getRuntime())->info().vectorSize;
                if (pack <= 0) pack = 4;
                channel = UP_DIV(channel, pack) * pack;
            }
        } else {
            convertType = (source == MNN_DATA_FORMAT_NC4HW4) ? 0 : 1;
        }
        int params2[] = {batch, area, channel, mBytes, convertType};
#ifdef HEXAGON_DEBUG
        MNN_PRINT("HexagonRaster post convert cmd params: batch=%d, area=%d, channel=%d, mBytes=%d, convertType=%d\n", batch, area, channel, mBytes, convertType);
#endif
        std::vector<std::pair<int, int>> inputFds2 = {srcDev2};
        std::vector<std::pair<int, int>> outputFds2 = {dstDev2};

        std::vector<Tensor*> cmdInputs2 = {input};
        std::vector<Tensor*> cmdOutputs2 = {outputTensor};
        dst.emplace_back();
        dst.back().build(static_cast<HexagonBackend*>(backend()), DSP_OP_TENSOR_CONVERT, params2, sizeof(params2),
                         inputFds2,  outputFds2,  cmdInputs2, cmdOutputs2);
    }

    releaseDynamicTemps();
    return NO_ERROR;
}

HexagonRaster* HexagonRaster::create(Backend* backend, const Op* op) {
    if (op->type() != OpType_Raster) {
        return nullptr;
    }
    return new HexagonRaster(backend);
}

bool HexagonRaster::tryBuildConcatC64(const Tensor::InsideDescribe::NativeInsideDescribe* des, const Tensor* output,
                                      HexagonBackend* hexBackend, std::vector<HexagonCommand>& dst) {
    constexpr int pack = 64;
    auto runtime = static_cast<const HexagonRuntime*>(hexBackend->getRuntime());
    if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_CONCAT_C64) == 0) {
        return false;  // skel predates DSP_OP_CONCAT_C64; use the generic staging raster path
    }
    const int dstC = output->channel();
    const int batch = output->batch();
    const int HW = output->height() * output->width();
    // The merge kernel's [batch][group][HW][64] dst order only matches the backend's pack64
    // readback ([group][batch][HW][64]) when batch == 1; reject otherwise.
    if (dstC <= 0 || batch != 1 || HW <= 0 || (int)des->regions.size() < 2) {
        return false;
    }
    const int groupCount = UP_DIV(dstC, pack);

    struct RegInfo {
        Tensor* origin;
        int srcC0, dstC0, cW, srcC;
        int srcIdx;
    };
    std::vector<RegInfo> regs;
    regs.reserve(des->regions.size());
    for (auto& slice : des->regions) {
        auto origin = slice.origin;
        if (origin == nullptr) {
            return false;
        }
        auto oDes = TensorUtils::getDescribe(origin);
        if (oDes->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 || origin->dimensions() != 4) {
            return false;
        }
        if (origin->batch() != batch || origin->height() != output->height() || origin->width() != output->width()) {
            return false;
        }
        const int srcC = origin->channel();
        const int cW = slice.size[1];
        if (slice.size[0] != batch || slice.size[2] != HW || cW <= 0 || cW > dstC) {
            return false;
        }
        if (slice.src.stride[0] != srcC * HW || slice.src.stride[1] != HW || slice.src.stride[2] != 1 ||
            slice.dst.stride[0] != dstC * HW || slice.dst.stride[1] != HW || slice.dst.stride[2] != 1) {
            return false;
        }
        if (slice.src.offset % HW != 0 || slice.dst.offset % HW != 0) {
            return false;
        }
        // Explicit range check, not modulo: folding an out-of-range offset back into [0,C) would
        // silently address the wrong batch.
        const int srcC0 = (int)(slice.src.offset / HW);
        const int dstC0 = (int)(slice.dst.offset / HW);
        if (srcC0 < 0 || srcC0 >= srcC || dstC0 < 0 || dstC0 >= dstC) {
            return false;
        }
        // Source lanes must sit inside one pack group so the kernel needs a single 128B line per pixel.
        if (srcC0 % pack != 0 || srcC0 + cW > srcC) {
            return false;
        }
        regs.push_back({origin, srcC0, dstC0, cW, srcC, -1});
    }
    std::sort(regs.begin(), regs.end(), [](const RegInfo& a, const RegInfo& b) { return a.dstC0 < b.dstC0; });
    int acc = 0;
    for (auto& r : regs) {
        if (r.dstC0 != acc) {
            return false;  // gap or overlap
        }
        acc += r.cW;
    }
    if (acc != dstC || regs.size() > 60) {
        return false;
    }

    std::map<std::pair<int, int>, int> fdIndex;
    std::vector<std::pair<int, int>> srcFds;
    std::vector<Tensor*> srcTensors;
    for (auto& r : regs) {
        auto dev = HexagonBackend::getDevicePtr(r.origin);
        if (dev.first <= 0) {
            return false;
        }
        auto it = fdIndex.find(dev);
        if (it == fdIndex.end()) {
            r.srcIdx = (int)srcFds.size();
            fdIndex[dev] = r.srcIdx;
            srcFds.push_back(dev);
            srcTensors.push_back(r.origin);
        } else {
            r.srcIdx = it->second;
        }
    }

    // Per destination pack group: up to two source lines combined with one valign (see concat_ops.cc),
    // plus one trailing int32 with the final group's valid byte count for pack64 tail zeroing.
    std::vector<int32_t> params(4 + (size_t)groupCount * 9 + 1);
    params[0] = groupCount;
    params[1] = HW;
    params[2] = batch;
    params[3] = groupCount * HW;
    size_t ri = 0;
    for (int g = 0; g < groupCount; ++g) {
        int32_t* e = &params[4 + (size_t)g * 9];
        while (ri + 1 < regs.size() && regs[ri].dstC0 + regs[ri].cW <= g * pack) {
            ++ri;
        }
        const RegInfo& A = regs[ri];
        if (A.dstC0 > g * pack || A.dstC0 + A.cW <= g * pack) {
            return false;
        }
        // Where the group starts inside region A, on both the dst and the src side.
        const int laneA = g * pack - A.dstC0;
        const int srcAbsA = A.srcC0 + laneA;
        // The kernel shifts ONE 128B source line per pixel, so all lanes A contributes to this
        // group must sit inside that line; reject straddling regions.
        const int aTake = std::min(A.cW - laneA, pack);
        if ((srcAbsA % pack) + aTake > pack) {
            return false;
        }
        const int64_t planeA = (int64_t)(srcAbsA / pack) * HW * 128;
        const int64_t batchA = (int64_t)UP_DIV(A.srcC, pack) * HW * 128;
        if (planeA > INT32_MAX || batchA > INT32_MAX) {
            return false;  // byte offsets must fit the int32 wire fields
        }
        e[0] = A.srcIdx;
        e[1] = (int32_t)planeA;
        e[2] = (int32_t)batchA;
        e[3] = (int32_t)((srcAbsA % pack) * 2);
        if (ri + 2 < regs.size() && regs[ri + 2].dstC0 < (g + 1) * pack) {
            return false;  // three regions in one group: not supported by the merge kernel
        }
        int aLanes = pack;  // lanes of this group covered by region A
        if (ri + 1 < regs.size() && regs[ri + 1].dstC0 < (g + 1) * pack) {
            const RegInfo& B = regs[ri + 1];
            const int64_t planeB = (int64_t)(B.srcC0 / pack) * HW * 128;
            const int64_t batchB = (int64_t)UP_DIV(B.srcC, pack) * HW * 128;
            if (planeB > INT32_MAX || batchB > INT32_MAX) {
                return false;  // byte offsets must fit the int32 wire fields
            }
            e[4] = B.srcIdx;
            e[5] = (int32_t)planeB;
            e[6] = (int32_t)batchB;
            e[7] = (int32_t)((B.srcC0 % pack) * 2);
            aLanes = B.dstC0 - g * pack;
        } else {
            e[4] = -1;
            e[5] = 0;
            e[6] = 0;
            e[7] = 0;
        }
        e[8] = (int32_t)(aLanes * 2);
    }
    const int tailLanes = dstC % pack;
    params[4 + (size_t)groupCount * 9] = (tailLanes > 0) ? (tailLanes * 2) : 128;

    std::vector<std::pair<int, int>> outputFds = {HexagonBackend::getDevicePtr(output)};
    if (outputFds[0].first <= 0) {
        return false;
    }
    dst.emplace_back();
    dst.back().build(hexBackend, DSP_OP_CONCAT_C64, params.data(), (int)(params.size() * sizeof(int32_t)),
                     srcFds, outputFds, srcTensors, {const_cast<Tensor*>(output)});
    return true;
}

} // namespace MNN
