//
//  OpCommonUtils.cpp
//  MNN
//
//  Created by MNN on 2020/03/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "OpCommonUtils.hpp"
#include <climits>
#include <cstdint>
#include "core/Execution.hpp"
#include "MNN_generated.h"
#include "Macro.h"

namespace MNN {
int OpCommonUtils::layerNormWeightCount(const LayerNorm* param, bool useExternal) {
    if (!param) {
        return -1;
    }
    // Both backends allocate byte tensors whose extents must fit in an int.
    if (USE_EXTERNAL_DATA(param)) {
        auto ext = param->external();
        if (!useExternal || ext->size() < 3 || ext->Get(0) < 0) {
            return -1;
        }
        auto bytes = ext->Get(1);
        if (bytes < 0 || bytes > INT32_MAX || bytes % sizeof(float) != 0 || bytes != ext->Get(2)) {
            return -1;
        }
        return static_cast<int>(bytes / sizeof(float));
    }
    if (!param->gamma() || !param->beta()) {
        return 0;
    }
    auto count = param->gamma()->size();
    if (count != param->beta()->size() || count > INT32_MAX / sizeof(float)) {
        return -1;
    }
    return static_cast<int>(count);
}

#ifndef MNN_SKIPBUILD_GEOMETRY
static bool _checkOpIndicesAndShape(const Op* op, size_t tensorCount) {
    if (nullptr == op) {
        return false;
    }
    const int opType = static_cast<int>(op->type());
    if (opType < OpType_MIN || opType > OpType_MAX) {
        return false;
    }
    if (auto inputs = op->inputIndexes()) {
        for (uint32_t i = 0; i < inputs->size(); ++i) {
            const int idx = inputs->Get(i);
            // -1 is used as an optional/null input placeholder by Express/Converter.
            if (idx < -1 || (idx >= 0 && static_cast<size_t>(idx) >= tensorCount)) {
                return false;
            }
        }
    }
    if (auto outputs = op->outputIndexes()) {
        for (uint32_t i = 0; i < outputs->size(); ++i) {
            const int idx = outputs->Get(i);
            if (idx < 0 || static_cast<size_t>(idx) >= tensorCount) {
                return false;
            }
        }
    }
    if (OpType_Const == op->type() || OpType_TrainableParam == op->type()) {
        if (nullptr == op->outputIndexes() || op->outputIndexes()->size() == 0) {
            return false;
        }
        if (OpParameter_Blob != op->main_type() || nullptr == op->main_as_Blob()) {
            return false;
        }
        auto dims = op->main_as_Blob()->dims();
        if (nullptr != dims && dims->size() > MNN_MAX_TENSOR_DIM) {
            return false;
        }
    } else if (OpType_Input == op->type()) {
        if (nullptr == op->outputIndexes() || op->outputIndexes()->size() == 0) {
            return false;
        }
        if (OpParameter_Input != op->main_type() || nullptr == op->main_as_Input()) {
            return false;
        }
        auto dims = op->main_as_Input()->dims();
        if (nullptr != dims && dims->size() > MNN_MAX_TENSOR_DIM) {
            return false;
        }
    }
    return true;
}
#endif

bool OpCommonUtils::checkNet(const void* buffer, size_t length) {
    // For mnn build mini, skip check buffer, it will reduce 100k size
#ifndef MNN_SKIPBUILD_GEOMETRY
    flatbuffers::Verifier verify((const uint8_t*)buffer, length);
    if (false == VerifyNetBuffer(verify)) {
        MNN_PRINT("Invalidate buffer to create MNN Module\n");
        return false;
    }
    // Check Auto Inputs and Outputs
    auto net = GetNet(buffer);
    if (nullptr == net->oplists() || nullptr == net->tensorName()) {
        MNN_ERROR("Invalid net, for null oplist or tensorName\n");
        return false;
    }
    const size_t tensorCount = net->tensorName()->size();
    for (uint32_t i = 0; i < net->oplists()->size(); ++i) {
        if (!_checkOpIndicesAndShape(net->oplists()->GetAs<Op>(i), tensorCount)) {
            MNN_ERROR("Invalid net, op %u failed semantic check\n", i);
            return false;
        }
    }
    if (auto describes = net->extraTensorDescribe()) {
        for (uint32_t i = 0; i < describes->size(); ++i) {
            auto des = describes->GetAs<TensorDescribe>(i);
            if (nullptr == des || des->index() < 0 || static_cast<size_t>(des->index()) >= tensorCount) {
                MNN_ERROR("Invalid net, extraTensorDescribe %u index out of range\n", i);
                return false;
            }
            if (auto blob = des->blob()) {
                if (auto dims = blob->dims()) {
                    if (dims->size() > MNN_MAX_TENSOR_DIM) {
                        MNN_ERROR("Invalid net, extraTensorDescribe %u dims overflow\n", i);
                        return false;
                    }
                }
            }
            if (auto regions = des->regions()) {
                for (uint32_t r = 0; r < regions->size(); ++r) {
                    auto region = regions->GetAs<Region>(r);
                    if (nullptr == region || region->origin() < 0 ||
                        static_cast<size_t>(region->origin()) >= tensorCount || nullptr == region->src() ||
                        nullptr == region->dst() || nullptr == region->size() || region->size()->size() < 3 ||
                        nullptr == region->src()->stride() || region->src()->stride()->size() < 3 ||
                        nullptr == region->dst()->stride() || region->dst()->stride()->size() < 3) {
                        MNN_ERROR("Invalid net, extraTensorDescribe %u region %u invalid\n", i, r);
                        return false;
                    }
                }
            }
        }
    }
    if (auto subgraphs = net->subgraphs()) {
        for (uint32_t g = 0; g < subgraphs->size(); ++g) {
            auto graph = subgraphs->GetAs<SubGraphProto>(g);
            if (nullptr == graph) {
                return false;
            }
            if (auto nodes = graph->nodes()) {
                const size_t subTensorCount = graph->tensors() ? graph->tensors()->size() : 0;
                for (uint32_t i = 0; i < nodes->size(); ++i) {
                    if (!_checkOpIndicesAndShape(nodes->GetAs<Op>(i), subTensorCount)) {
                        MNN_ERROR("Invalid net, subgraph %u op %u failed semantic check\n", g, i);
                        return false;
                    }
                }
            }
        }
    }
#endif
    return true;
}

Tensor::DimensionType OpCommonUtils::convertDimType(MNN_DATA_FORMAT dimensionFormat) {
    auto dimType = Tensor::CAFFE;
    switch (dimensionFormat) {
        case MNN_DATA_FORMAT_NCHW:
            break;
        case MNN_DATA_FORMAT_NC4HW4:
            dimType = Tensor::CAFFE_C4;
            break;
        case MNN_DATA_FORMAT_NHWC:
            dimType = Tensor::TENSORFLOW;
            break;
        default:
            break;
    }
    return dimType;
}

bool OpCommonUtils::loadBlobData(FileLoader* loader, const Op* op, char* ptr, int size) {
    if (nullptr == op || OpParameter_Blob != op->main_type()) {
        return false;
    }
    auto b = op->main_as_Blob();
    if (nullptr == b || size < 0) {
        return false;
    }
    if (0 == size) {
        return true;
    }
    if (nullptr == ptr) {
        return false;
    }
    if (USE_EXTERNAL_DATA(b)) {
        const int64_t extLen = b->external()->data()[1];
        if (extLen < 0 || extLen > static_cast<int64_t>(size)) {
            MNN_ERROR("Invalid blob external data length %lld for buffer size %d\n", (long long)extLen, size);
            return false;
        }
        if (op->externalPath() != nullptr) {
            loader = new FileLoader(op->externalPath()->c_str());
        }
        const bool loaded = loadExternalDatas(loader, {ptr}, b->external()->data());
        if (op->externalPath() != nullptr) {
            delete loader;
        }
        return loaded;
    }
    const void* result = nullptr;
    size_t availableBytes = 0;
    switch (b->dataType()) {
        case DataType_DT_FLOAT:
            if (nullptr != b->float32s()) {
                result = b->float32s()->Data();
                availableBytes = static_cast<size_t>(b->float32s()->size()) * sizeof(float);
            }
            break;
        case DataType_DT_BFLOAT16:
            if (nullptr != b->uint8s()) {
                result = b->uint8s()->Data();
                availableBytes = static_cast<size_t>(b->uint8s()->size());
            }
            break;
        case DataType_DT_INT32:
            if (nullptr != b->int32s()) {
                result = b->int32s()->Data();
                availableBytes = static_cast<size_t>(b->int32s()->size()) * sizeof(int32_t);
            }
            break;
        case DataType_DT_INT64:
            if (nullptr != b->int64s()) {
                result = b->int64s()->Data();
                availableBytes = static_cast<size_t>(b->int64s()->size()) * sizeof(int64_t);
            }
            break;
        case DataType_DT_QUINT8:
        case DataType_DT_UINT8:
            if (nullptr != b->uint8s()) {
                result = b->uint8s()->Data();
                availableBytes = static_cast<size_t>(b->uint8s()->size());
            }
            break;
        case DataType_DT_INT8:
            if (nullptr != b->int8s()) {
                result = b->int8s()->Data();
                availableBytes = static_cast<size_t>(b->int8s()->size());
            }
            break;
        default:
            MNN_ASSERT(false);
            return false;
    }
    if (nullptr == result || availableBytes < static_cast<size_t>(size)) {
        MNN_ERROR("OpCommonUtils::loadBlobData: invalid or truncated blob data (type=%d, need=%d, available=%zu)\n",
                  b->dataType(), size, availableBytes);
        return false;
    }
    ::memcpy(ptr, result, static_cast<size_t>(size));
    return true;
}

static std::tuple<int, int, int> _split(int offset, int axisL, int area) {
    int inside  = offset % area;
    int temp    = offset / area;
    int axis    = temp % axisL;
    int outside = temp / axisL;
    return std::make_tuple(inside, axis, outside);
}
static std::tuple<bool, bool, bool> _computeAxisFused(const std::tuple<int, int, int>& dstTup) {
    bool ncFused = std::get<1>(dstTup) > 0 && std::get<2>(dstTup) > 0;
    bool nwFused = std::get<0>(dstTup) > 0 && std::get<2>(dstTup) > 0;
    bool cwFused = std::get<1>(dstTup) > 0 && std::get<0>(dstTup) > 0;
    return std::make_tuple(ncFused, cwFused, nwFused);
}
static std::tuple<int, int, int> _computeStride(const std::tuple<int, int, int>& srcTup, const std::tuple<int, int, int>& srcSplit, int step, bool swapnc, int stride) {
    int inside  = std::get<0>(srcTup) / step;
    int axis    = std::get<1>(srcTup) / step;
    int outside = std::get<2>(srcTup) / step;
    auto fuse = _computeAxisFused(srcTup);
    if (std::get<0>(fuse)) {
        // nc fused
        if (swapnc) {
            axis = 0;
            outside = stride / std::get<0>(srcSplit);
        } else {
            outside = 0;
            axis = stride / std::get<0>(srcSplit);
        }
    } else if (std::get<2>(fuse)) {
        // nw fused
        outside = 0;
        inside = stride;
    } else if (std::get<1>(fuse)) {
        // cw fused
        axis = 0;
        inside = stride;
    }
    return std::make_tuple(inside, axis, outside);
}

static bool _checkFuseValid(const OpCommonUtils::SPLITS& srcTup, const OpCommonUtils::SPLITS& srcSplits, bool swapnc, bool swapcw, const std::tuple<bool,bool,bool>& valid) {
    auto srcFused = _computeAxisFused(srcTup);
    if (swapnc) {
        // cw can't be fused if n > 1, because layout is c, n, w
        if (std::get<1>(srcFused) && std::get<2>(valid)) {
            return false;
        }
        if (std::get<0>(srcFused)) {
            // nc fuse but n is not full, don't support fuse
            if (std::get<2>(srcTup) + 1 != std::get<2>(srcSplits)) {
                return false;
            }
        }
    } else if (swapcw) {
        // nc can't be fused if w > 1
        if (std::get<0>(srcFused) && std::get<0>(valid)) {
            return false;
        }
        if (std::get<1>(srcFused)) {
            // cw fuse but c is not full, don't support fuse
            if (std::get<1>(srcTup) + 1 != std::get<1>(srcSplits)) {
                return false;
            }
        }
    } else {
        // nw can't be fused if c > 1
        if (std::get<2>(srcFused) && std::get<1>(valid)) {
            return false;
        }
        // nc can't be fused if w > 1
        if (std::get<0>(srcFused) && std::get<0>(valid)) {
            return false;
        }
        // cw can't be fused if n > 1, because layout is c, n, w
        if (std::get<1>(srcFused) && std::get<2>(valid)) {
            return false;
        }
    }
    return true;
}
bool OpCommonUtils::canBlitFast(const Tensor::InsideDescribe::Region& region, const SPLITS& srcSplits,
                                const SPLITS& dstSplits, int pack, bool swapnc, bool swapcw) {
    int srcCOffset = (region.src.offset / std::get<0>(srcSplits)) % std::get<1>(srcSplits);
    if (srcCOffset % pack != 0) {
        return false;
    }
    int dstCOffset = (region.dst.offset / std::get<0>(dstSplits)) % std::get<1>(dstSplits);
    if (dstCOffset % pack != 0) {
        return false;
    }
    auto wValid = std::get<0>(srcSplits) > 1 || std::get<0>(dstSplits) > 1;
    auto cValid = std::get<1>(srcSplits) > 1 || std::get<1>(dstSplits) > 1;
    auto nValid = std::get<2>(srcSplits) > 1 || std::get<2>(dstSplits) > 1;
    auto valid = std::make_tuple(wValid, cValid, nValid);
    // Check Dst stride
    for (int i = 0; i < 3; ++i) {
        if (region.size[i] <= 1) {
            continue;
        }
        int dstStride  = (region.size[i] - 1) * region.dst.stride[i];
        auto srcStride = region.src.stride[i] * (region.size[i] - 1);
        auto dstTup = _split(dstStride, std::get<1>(dstSplits), std::get<0>(dstSplits));
        auto srcTup = _split(srcStride, std::get<1>(srcSplits), std::get<0>(srcSplits));
        if (std::get<1>(dstTup) != std::get<1>(srcTup)) {
            return false;
        }
        if (!_checkFuseValid(srcTup, srcSplits, swapnc, swapcw, valid)) {
            return false;
        }
        if (!_checkFuseValid(dstTup, dstSplits, swapnc, swapcw, valid)) {
            return false;
        }
    }
    return true;
}
void OpCommonUtils::turnToPackRegion(const Tensor::InsideDescribe::Region& region,
                                     Tensor::InsideDescribe::Region& c4Region, const SPLITS& srcSplits,
                                     const SPLITS& dstSplits, int pack, bool swapnc) {
    int srcAxisC4  = UP_DIV(std::get<1>(srcSplits), pack);
    auto dstAxisC4 = UP_DIV(std::get<1>(dstSplits), pack);
    auto fuseSrc = std::get<0>(srcSplits) * std::get<2>(srcSplits);
    auto fuseDst = std::get<0>(dstSplits) * std::get<2>(dstSplits);

    for (int i = 0; i < 3; ++i) {
        int dstStride = (region.size[i] - 1) * region.dst.stride[i];

        // Get Last Point's inside, axis, outside postion
        auto tup = _split(dstStride, std::get<1>(dstSplits), std::get<0>(dstSplits));
        if (std::get<1>(tup) > 0) {
            // The size has axis offset, divide the axis and mul axisC4 instead
            auto midC4       = UP_DIV(std::get<1>(tup) + 1, pack);
            c4Region.size[i] = region.size[i] / (std::get<1>(tup) + 1) * midC4;
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (region.size[i] <= 1) {
            // No need compute stride
            c4Region.src.stride[i] = 0;
            c4Region.dst.stride[i] = 0;
            continue;
        }
        int step = region.size[i] - 1;
        int dstStride  = region.dst.stride[i] * step;
        auto srcStride = region.src.stride[i] * step;
        auto dstTup = _split(dstStride, std::get<1>(dstSplits), std::get<0>(dstSplits));
        auto srcTup = _split(srcStride, std::get<1>(srcSplits), std::get<0>(srcSplits));
        {
            auto tup = _computeStride(srcTup, srcSplits, step, swapnc, region.src.stride[i]);
            int inside  = std::get<0>(tup);
            int axis    = std::get<1>(tup);
            int outside = std::get<2>(tup);
            if (swapnc) {
                c4Region.src.stride[i] =
                    outside * std::get<0>(srcSplits) + axis * std::get<0>(srcSplits) * std::get<2>(srcSplits) + inside;
            } else {
                c4Region.src.stride[i] =
                    outside * srcAxisC4 * std::get<0>(srcSplits) + axis * std::get<0>(srcSplits) + inside;
            }
        }
        {
            auto tup = _computeStride(dstTup, dstSplits, step, swapnc, region.dst.stride[i]);
            int inside  = std::get<0>(tup);
            int axis    = std::get<1>(tup);
            int outside = std::get<2>(tup);
            if (swapnc) {
                c4Region.dst.stride[i] =
                    outside * std::get<0>(dstSplits) + axis * std::get<0>(dstSplits) * std::get<2>(dstSplits) + inside;
            } else {
                c4Region.dst.stride[i] =
                    outside * dstAxisC4 * std::get<0>(dstSplits) + axis * std::get<0>(dstSplits) + inside;
            }
        }
    }
    {
        // Origin offset is compute as NCHW
        auto offsetTup      = _split(region.src.offset, std::get<1>(srcSplits), std::get<0>(srcSplits));
        if (swapnc) {
            // New offset is compute as C4NHW
            c4Region.src.offset = std::get<2>(offsetTup) * pack * std::get<0>(srcSplits)
                + std::get<1>(offsetTup) * std::get<0>(srcSplits) * std::get<2>(srcSplits)
                + std::get<0>(offsetTup) * pack;
        } else {
            c4Region.src.offset = std::get<2>(offsetTup) * srcAxisC4 * pack * std::get<0>(srcSplits) +
                                  std::get<1>(offsetTup) * std::get<0>(srcSplits) + std::get<0>(offsetTup) * pack;
        }
    }
    {
        // Origin offset is compute as NCHW
        auto offsetTup      = _split(region.dst.offset, std::get<1>(dstSplits), std::get<0>(dstSplits));
        if (swapnc) {
            // New offset is compute as C4NHW
            c4Region.dst.offset = std::get<2>(offsetTup) * pack * std::get<0>(dstSplits)
                + std::get<1>(offsetTup) * std::get<0>(dstSplits) * std::get<2>(dstSplits)
                + std::get<0>(offsetTup) * pack;
        } else {
            c4Region.dst.offset = std::get<2>(offsetTup) * dstAxisC4 * pack * std::get<0>(dstSplits) +
                                  std::get<1>(offsetTup) * std::get<0>(dstSplits) + std::get<0>(offsetTup) * pack;
        }
    }
#ifdef MNN_DEBUG_BLIT
    MNN_PRINT("Src WCN: %d-%d-%d, Dst WCN:%d-%d-%d\n", std::get<0>(srcSplits), std::get<1>(srcSplits), std::get<2>(srcSplits), std::get<0>(dstSplits), std::get<1>(dstSplits), std::get<2>(dstSplits));
    MNN_PRINT("Origin:%d, %d, %d, %d, src: %d - %d, %d, %d, dst: %d - %d, %d, %d\n", pack,
    region.size[0],region.size[1], region.size[2], region.src
              .offset, region.src.stride[0], region.src.stride[1], region.src.stride[2], region.dst.offset,
              region.dst.stride[0], region.dst .stride[1], region.dst.stride[2]);


    MNN_PRINT("Pack:%d, %d, %d, %d, src: %d - %d, %d, %d, dst: %d - %d, %d, %d\n", pack,
     c4Region.size[0],c4Region.size[1], c4Region.size[2], c4Region.src
               .offset, c4Region.src.stride[0], c4Region.src.stride[1], c4Region.src.stride[2], c4Region.dst.offset,
               c4Region.dst.stride[0], c4Region.dst .stride[1], c4Region.dst.stride[2]);
#endif
}

bool OpCommonUtils::canBlitFast(const Tensor::InsideDescribe::Region& region, const Tensor* dest, int pack, bool swapnc, bool swapcw) {
    auto src    = region.origin;
    int srcArea = 1;
    // FIXME: Support dimensions = 1
    if (src->dimensions() == 1 || dest->dimensions() == 1) {
        return false;
    }
    for (int i = 2; i < src->dimensions(); ++i) {
        srcArea *= src->length(i);
    }
    int dstArea = 1;
    for (int i = 2; i < dest->dimensions(); ++i) {
        dstArea *= dest->length(i);
    }
    int inputBatch   = 1;
    int inputChannel = 1;
    if (src->dimensions() > 0) {
        inputBatch = src->length(0);
    }
    if (src->dimensions() > 1) {
        inputChannel = src->length(1);
    }
    int dstBatch   = 1;
    int dstChannel = 1;
    if (dest->dimensions() > 0) {
        dstBatch = dest->length(0);
    }
    if (dest->dimensions() > 1) {
        dstChannel = dest->length(1);
    }
    return canBlitFast(region, std::make_tuple(srcArea, inputChannel, inputBatch),
                       std::make_tuple(dstArea, dstChannel, dstBatch), pack, swapnc, swapcw);
}

void OpCommonUtils::turnToPackRegion(const Tensor::InsideDescribe::Region& region,
                                     Tensor::InsideDescribe::Region& c4Region, const Tensor* dest, int pack, bool swapnc) {
    c4Region    = region;
    auto src    = region.origin;
    int srcArea = 1;
    for (int i = 2; i < src->dimensions(); ++i) {
        srcArea *= src->length(i);
    }
    int dstArea = 1;
    for (int i = 2; i < dest->dimensions(); ++i) {
        dstArea *= dest->length(i);
    }
    int inputBatch   = 1;
    int inputChannel = 1;
    if (src->dimensions() > 0) {
        inputBatch = src->length(0);
    }
    if (src->dimensions() > 1) {
        inputChannel = src->length(1);
    }
    int dstBatch   = 1;
    int dstChannel = 1;
    if (dest->dimensions() > 0) {
        dstBatch = dest->length(0);
    }
    if (dest->dimensions() > 1) {
        dstChannel = dest->length(1);
    }
    turnToPackRegion(region, c4Region, std::make_tuple(srcArea, inputChannel, inputBatch),
                     std::make_tuple(dstArea, dstChannel, dstBatch), pack, swapnc);
}
void OpCommonUtils::broastCastComputeDim(int* dims, int* stride, int* iStride0, int* iStride1, const Tensor* input0,
                                         const Tensor* input1, const Tensor* output) {
    for (int i = MNN_MAX_TENSOR_DIM - 1; i >= 0; --i) {
        dims[i]     = 1;
        stride[i]   = 0;
        iStride0[i] = 0;
        iStride1[i] = 0;
        int input0I = i - (output->dimensions() - input0->dimensions());
        int input1I = i - (output->dimensions() - input1->dimensions());
        if (i < output->dimensions()) {
            dims[i]   = output->length(i);
            stride[i] = output->stride(i);
        }
        if (input0I >= 0 && input0->length(input0I) != 1) {
            iStride0[i] = input0->stride(input0I);
        }
        if (input1I >= 0 && input1->length(input1I) != 1) {
            iStride1[i] = input1->stride(input1I);
        }
    }
}

void OpCommonUtils::unravelIndexHelper(int32_t* coordinate, const int32_t* mod, int size,
                                       int indice) {
    int value = indice;
    for (int i = 0; i < size; ++i) {
        coordinate[i] = value / mod[i];
        value         = value % mod[i];
    }
}
int OpCommonUtils::computeStride(int32_t* strides, const int* shape, int length) {
    if (length <= 0) {
        return 1;
    }
    int stride = 1;
    for (int i = length - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return stride;
}

bool OpCommonUtils::opNeedContent(const MNN::Op* op, int index) {
    int type = op->type();
    switch (type) {
        case OpType_ZerosLike:
        case OpType_ZeroGrad:
        case OpType_Shape:
        case OpType_Rank:
        case OpType_Const:
        case OpType_Size:
        case OpType_PriorBox:
            return false;
        case OpType_Interp:
        case OpType_Crop:
        case OpType_Reshape:
        case OpType_Reduction:
        case OpType_Resize:
            if (1 == index) {
                return false;
            }
            break;
        case OpType_GridSample:
            if (2 == index) {
                return false;
            }
            break;
#ifdef MNN_SUPPORT_RENDER
        case OpType_RasterAndInterpolate:
        {
            if (0 == index) {
                int type = 4;
                if (op->main_type() == OpParameter_Extra) {
                    auto extra = op->main_as_Extra();
                    if (nullptr != extra->attr()) {
                        for (int i=0; i<extra->attr()->size(); ++i) {
                            auto attr = extra->attr()->GetAs<Attribute>(i);
                            if (attr->key()->str() == "primitiveType") {
                                type = attr->i();
                                break;
                            }
                        }
                    }
                }
                if (type <= 4) {
                    return false;
                }
            }
            break;
        }
#endif
        default:
            break;
    }
    return true;
}
bool OpCommonUtils::opCompabilityForLowp(const Op* op, int bytes) {
    switch (op->type()) {
        case OpType_While:
        {
            if (bytes == 4) {
                return true;
            }
            if (op->main_type() != OpParameter_LoopParam) {
                return false;
            }
            // Check fuse
            auto loop = op->main_as_LoopParam();
            if (nullptr != loop->initCommand()) {
                for (int i=0; i<loop->initCommand()->size(); ++i) {
                    auto cmd = loop->initCommand()->GetAs<RegionCommand>(i);
                    if (cmd->fuse() >= 0) {
                        return false;
                    }
                }
            }
            if (nullptr != loop->commands()) {
                for (int i=0; i<loop->commands()->size(); ++i) {
                    auto cmd = loop->commands()->GetAs<RegionCommand>(i);
                    if (cmd->fuse() >= 0) {
                        return false;
                    }
                }
            }
            return true;
        }
        case OpType_Scale:
        case OpType_Convolution:
        case OpType_ConvolutionDepthwise:
        case OpType_Deconvolution:
        case OpType_DeconvolutionDepthwise:
        case OpType_MatMul:
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case OpType_IndexedLinear:
        case OpType_HyperConnection:
#endif
        case OpType_BatchMatMul:
        case OpType_BinaryOp:
        case OpType_Eltwise:
        case OpType_UnaryOp:
        case OpType_Pooling:
        case OpType_Raster:
        case OpType_ReLU:
        case OpType_ReLU6:
        case OpType_Select:
        case OpType_PReLU:
        case OpType_GridSample:
        case OpType_ROIPooling:
        case OpType_ROIAlign:
        case OpType_RNNSequenceGRU:
        case OpType_DynamicQuant:
        case OpType_Attention:
        case OpType_SparseAttentionIndexer:
        case OpType_LinearAttention:
        case OpType_FusedLinear:
        case OpType_RoPE:
        case OpType_TopKV2:
        case OpType_LayerNorm:
        case OpType_Softmax:
        case OpType_Plugin:
            return true;
        default:
            break;
    }
    return false;
}
void OpCommonUtils::rasterInputReset(const std::vector<Tensor *> &inputs, Tensor *output) {
    auto outputDes = TensorUtils::getDescribe(output);
    // For output with copy, the region's size may not be the same as input's size
    outputDes->regions.resize(inputs.size());
    for (int i=0; i<outputDes->regions.size(); ++i) {
        outputDes->regions[i].origin = inputs[i];
    }
}
static bool _RebuildExternalOp(FileLoader* external, const MNN::Op* origin, flatbuffers::FlatBufferBuilder& builder) {
    if (nullptr == external) {
        MNN_ERROR("Can't rebuild external op because external is nullptr\n");
        return false;
    }
    builder.Clear();
    bool externalTmp = false;
    bool loaded = true;
    if (nullptr != origin->externalPath()) {
        external = new FileLoader(origin->externalPath()->c_str());
        externalTmp = true;
    }
    flatbuffers::Offset<flatbuffers::String> externalPathFbb = 0;
    flatbuffers::Offset<flatbuffers::String> opNameFbb = 0;
    if (nullptr != origin->name()) {
        opNameFbb = builder.CreateString(origin->name()->str());
    }
    flatbuffers::Offset<void> parameterMain;
    switch (origin->main_type()) {
        case OpParameter_Scale:
        {
            auto scale = origin->main_as_Scale();
            auto externalInfo = scale->external()->data();
            auto externalSize = scale->external()->size();
            int outputCount = static_cast<int>(externalInfo[1] / sizeof(float));
            std::vector<float> scaleData(outputCount);
            loaded = loaded && external->offset(externalInfo[0]) == 0;
            loaded = loaded && external->read((char*)scaleData.data(), externalInfo[1]);
            auto scaleFbb = builder.CreateVector(scaleData);
            flatbuffers::Offset<flatbuffers::Vector<float>> biasFbb = 0;
            if (externalSize > 2) {
                std::vector<float> biasData(outputCount);
                loaded = loaded && external->read((char*)biasData.data(), externalInfo[2]);
                biasFbb = builder.CreateVector(biasData);
            }
            ScaleBuilder builder_(builder);
            builder_.add_biasData(biasFbb);
            builder_.add_scaleData(scaleFbb);
            builder_.add_channels(scale->channels());
            parameterMain = builder_.Finish().Union();
            break;
        }
        case OpParameter_LayerNorm:
        {
            auto layer_norm_param = origin->main_as_LayerNorm();
            int count = OpCommonUtils::layerNormWeightCount(layer_norm_param, true);
            if (count < 0) {
                loaded = false;
                break;
            }
            auto externalInfo = layer_norm_param->external()->data();
            std::vector<float> gamma(count);
            std::vector<float> beta(count);
            loaded = loaded && external->offset(externalInfo[0]) == 0;
            loaded = loaded && external->read((char*)gamma.data(), externalInfo[1]);
            loaded = loaded && external->read((char*)beta.data(), externalInfo[2]);
            flatbuffers::Offset<flatbuffers::Vector<int>> axisFbb = 0;
            if (nullptr != layer_norm_param->axis()) {
                std::vector<int> axis(layer_norm_param->axis()->size());
                ::memcpy(axis.data(), layer_norm_param->axis()->data(), layer_norm_param->axis()->size() * sizeof(int));
                axisFbb = builder.CreateVector(axis);
            }
            auto gemmaFbb = builder.CreateVector(gamma);
            auto betaFbb = builder.CreateVector(beta);
            LayerNormBuilder builder_(builder);
            builder_.add_group(layer_norm_param->group());
            builder_.add_beta(betaFbb);
            builder_.add_gamma(gemmaFbb);
            builder_.add_epsilon(layer_norm_param->epsilon());
            builder_.add_axis(axisFbb);
            builder_.add_useRMSNorm(layer_norm_param->useRMSNorm());
            parameterMain = builder_.Finish().Union();
            break;
        }

        case OpParameter_Convolution2D:
        {
            std::unique_ptr<Convolution2DT> param( origin->main_as_Convolution2D()->UnPack());
            if (param->quanParameter) {
                bool isSparse = param->sparseParameter.get() != nullptr;
                bool isPTQ = param->quanParameter->scaleIn != 0;
                if (isSparse || isPTQ) {
                    loaded = loaded && external->offset(param->external[0]) == 0;
                    if (0 != param->external[1]) {
                        param->quanParameter->buffer.resize(param->external[1]);
                        loaded =
                            loaded && external->read((char*)param->quanParameter->buffer.data(), param->external[1]);
                    }
                    param->quanParameter->alpha.resize(param->external[2] / sizeof(float));
                    loaded = loaded && external->read((char*)param->quanParameter->alpha.data(), param->external[2]);
                } else {
                    // skip weight and dequant alpha for load speed
                    externalPathFbb = builder.CreateString(external->path());
                }
                if (param->bias.empty() && param->external.size() > 3) {
		            if (param->external[3] > 0) {
                       param->bias.resize(param->external[3]/sizeof(float));
                       loaded = loaded &&
                                external->offset(param->external[0] + param->external[1] + param->external[2]) == 0;
                       loaded = loaded && external->read((char*)param->bias.data(), param->external[3]);
                    } else {
                       param->bias.resize(param->common->outputCount);
		            }
		        }
                if (param->quanParameter->index.empty() && param->external.size() > 4) {
                    if (param->external[4] > 0) {
                        param->quanParameter->index.resize(param->external[4]/sizeof(uint32_t));
                        loaded = loaded && external->offset(param->external[0] + param->external[1] +
                                                            param->external[2] + param->external[3]) == 0;
                        loaded =
                            loaded && external->read((char*)param->quanParameter->index.data(), param->external[4]);
                    }
                }
            } else {
                // Create quanParameter, will load external weight in ConvolutionCommon::load
                param->quanParameter.reset(new IDSTQuanT);
                param->quanParameter->type = 8;
                externalPathFbb = builder.CreateString(external->path());
                param->bias.resize(param->external[2] / sizeof(float));
                loaded = loaded && external->offset(param->external[0] + param->external[1]) == 0;
                loaded = loaded && external->read((char*)param->bias.data(), param->external[2]);
            }
            parameterMain = Convolution2D::Pack(builder, param.get()).Union();
            break;
        }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case OpParameter_IndexedLinearParam:
        {
            // Keep expert weights external; IndexedLinearCommon reads each bank
            // member once when constructing the backend's shared static resource.
            externalPathFbb = builder.CreateString(external->path());
            std::unique_ptr<IndexedLinearParamT> param(origin->main_as_IndexedLinearParam()->UnPack());
            parameterMain = IndexedLinearParam::Pack(builder, param.get()).Union();
            break;
        }
#endif
        case OpParameter_FusedLinearParam:
        {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
            std::unique_ptr<FusedLinearParamT> param(origin->main_as_FusedLinearParam()->UnPack());
            for (auto& conv : param->convs) {
                if (conv->external.size() < 3) {
                    continue;
                }
                if (conv->quanParameter) {
                    bool isSparse = conv->sparseParameter.get() != nullptr;
                    bool isPTQ = conv->quanParameter->scaleIn != 0;
                    if (isSparse || isPTQ) {
                        loaded = loaded && external->offset(conv->external[0]) == 0;
                        if (0 != conv->external[1]) {
                            conv->quanParameter->buffer.resize(conv->external[1]);
                            loaded =
                                loaded && external->read((char*)conv->quanParameter->buffer.data(), conv->external[1]);
                        }
                        conv->quanParameter->alpha.resize(conv->external[2] / sizeof(float));
                        loaded = loaded && external->read((char*)conv->quanParameter->alpha.data(), conv->external[2]);
                    } else {
                        // skip weight and dequant alpha for load speed; member convs read
                        // them through the externalPath stamped on the rebuilt op
                        externalPathFbb = builder.CreateString(external->path());
                    }
                    if (conv->bias.empty() && conv->external.size() > 3) {
                        if (conv->external[3] > 0) {
                            conv->bias.resize(conv->external[3] / sizeof(float));
                            loaded = loaded &&
                                     external->offset(conv->external[0] + conv->external[1] + conv->external[2]) == 0;
                            loaded = loaded && external->read((char*)conv->bias.data(), conv->external[3]);
                        } else {
                            conv->bias.resize(conv->common->outputCount);
                        }
                    }
                    if (conv->quanParameter->index.empty() && conv->external.size() > 4) {
                        if (conv->external[4] > 0) {
                            conv->quanParameter->index.resize(conv->external[4] / sizeof(uint32_t));
                            loaded = loaded && external->offset(conv->external[0] + conv->external[1] +
                                                                conv->external[2] + conv->external[3]) == 0;
                            loaded =
                                loaded && external->read((char*)conv->quanParameter->index.data(), conv->external[4]);
                        }
                    }
                } else {
                    conv->quanParameter.reset(new IDSTQuanT);
                    conv->quanParameter->type = 8;
                    externalPathFbb = builder.CreateString(external->path());
                    conv->bias.resize(conv->external[2] / sizeof(float));
                    loaded = loaded && external->offset(conv->external[0] + conv->external[1]) == 0;
                    loaded = loaded && external->read((char*)conv->bias.data(), conv->external[2]);
                }
            }
            if (param->ln && param->ln->external.size() >= 3) {
                loaded = loaded && external->offset(param->ln->external[0]) == 0;
                param->ln->gamma.resize(param->ln->external[1] / sizeof(float));
                loaded = loaded && external->read((char*)param->ln->gamma.data(), param->ln->external[1]);
                param->ln->beta.resize(param->ln->external[2] / sizeof(float));
                loaded = loaded && external->read((char*)param->ln->beta.data(), param->ln->external[2]);
                param->ln->external.clear();
            }
            parameterMain = FusedLinearParam::Pack(builder, param.get()).Union();
#endif
            break;
        }
        default:
            break;
    }
    if (externalTmp) {
        delete external;
    }
    if (!loaded)
        return false;
    OpBuilder builder_(builder);
    builder_.add_name(opNameFbb);
    builder_.add_externalPath(externalPathFbb);
    builder_.add_main(parameterMain);
    builder_.add_type(origin->type());
    builder_.add_main_type(origin->main_type());
    builder_.add_defaultDimentionFormat(origin->defaultDimentionFormat());
    builder.Finish(builder_.Finish());
    return true;
}
Execution* OpCommonUtils::createExecutionWithExternal(Backend* backend, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                              const MNN::Op* op, FileLoader* externalFile, std::shared_ptr<BufferStorage>& tmpstore) {
#ifdef MNN_SKIPBUILD_GEOMETRY
    return backend->onCreate(inputs, outputs, op);
#else
    bool hasExternal = false;
    switch (op->main_type()) {
        case OpParameter_Convolution2D:
            hasExternal = USE_EXTERNAL_DATA(op->main_as_Convolution2D());
            break;
        case OpParameter_Scale:
            hasExternal = USE_EXTERNAL_DATA(op->main_as_Scale());
            break;
        case OpParameter_LayerNorm:
            hasExternal = USE_EXTERNAL_DATA(op->main_as_LayerNorm());
            break;
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case OpParameter_IndexedLinearParam:
        {
            auto param = op->main_as_IndexedLinearParam();
            if (param->linears()) {
                for (auto linear : *param->linears()) {
                    if (USE_EXTERNAL_DATA(linear)) {
                        hasExternal = true;
                        break;
                    }
                }
            }
            break;
        }
#endif
        case OpParameter_FusedLinearParam:
        {
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
            auto param = op->main_as_FusedLinearParam();
            if (nullptr != param->ln() && USE_EXTERNAL_DATA(param->ln())) {
                hasExternal = true;
                break;
            }
            if (nullptr != param->convs()) {
                for (auto conv : *param->convs()) {
                    if (USE_EXTERNAL_DATA(conv)) {
                        hasExternal = true;
                        break;
                    }
                }
            }
#endif
            break;
        }
        default:
            break;
    }
    if (!hasExternal) {
        return backend->onCreate(inputs, outputs, op);
    }
    flatbuffers::FlatBufferBuilder builder;
    bool usemmap = false;
    if (backend && backend->getRuntime()) {
        usemmap = (backend->getRuntime()->hint().useCachedMmap > 1);
    }
    Execution* execution;
    bool rebuildExternal = !usemmap;
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    rebuildExternal = rebuildExternal || op->type() == OpType_IndexedLinear;
#endif
    if (rebuildExternal) {
        bool res = _RebuildExternalOp(externalFile, op, builder);
        if (!res) {
            MNN_ERROR("Rebuild External Op failed\n");
            return nullptr;
        }
        auto newOp = flatbuffers::GetRoot<MNN::Op>(builder.GetBufferPointer());
        execution  = backend->onCreate(inputs, outputs, newOp);
    } else {
        execution  = backend->onCreate(inputs, outputs, op);
    }
    if (nullptr == execution) {
        return execution;
    }
    if (op->main_type() == OpParameter_Convolution2D) {
        // For convolution / deconvolution, execution will need op info after created, try clone it and remove newOp
        Execution* copyExe = nullptr;
        execution->onClone(backend, op, &copyExe);
        if (nullptr != copyExe) {
            delete execution;
            return copyExe;
        } else {
#ifdef DEBUG
            MNN_ERROR("Clone error for convolution/deconvolution, will Increase memory\n");
#endif
            tmpstore.reset(new BufferStorage);
            tmpstore->storage = builder.ReleaseRaw(tmpstore->allocated_size, tmpstore->offset);
        }
    }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
    if (op->main_type() == OpParameter_IndexedLinearParam) {
        tmpstore.reset(new BufferStorage);
        tmpstore->storage = builder.ReleaseRaw(tmpstore->allocated_size, tmpstore->offset);
    }
    else if (op->main_type() == OpParameter_FusedLinearParam && !usemmap) {
        // The fused-proj composite reads the rebuilt op (externalPath, member conv
        // tables, inlined ln gamma) during onResize; keep the builder storage alive.
        tmpstore.reset(new BufferStorage);
        tmpstore->storage = builder.ReleaseRaw(tmpstore->allocated_size, tmpstore->offset);
    }
#endif
    return execution;
#endif
}

bool OpCommonUtils::loadExternalDatas(FileLoader* fileloader, std::vector<char*> addrs, const int64_t* external) {
    if (!fileloader || fileloader->offset(external[0]) != 0)
        return false;
    for (int i = 0; i < addrs.size(); i++) {
        if (!fileloader->read(addrs[i], external[i + 1]))
            return false;
    }
    return true;
}

static void getBatchChannelArea(const Tensor* t, int& batch, int& channel, int& area) {
    if (t->dimensions() == 0) {
        batch = 1;
        channel = 1;
        area = 1;
        return;
    }
    if (t->dimensions() == 1) {
        batch = t->length(0);
        channel = 1;
        area = 1;
        return;
    }
    batch = t->length(0);
    channel = t->length(1);
    area = 1;
    for (int i=2; i<t->dimensions(); ++i) {
        area *= t->length(i);
    }
}

bool OpCommonUtils::isTranspose(const Tensor::InsideDescribe::Region& region, int& srcOne, int& dstOne) {
    srcOne = -1;
    dstOne = -1;
    for (int i = 0; i < 3; i++) {
        if (region.size[i] == 1) {
            continue;
        }
        if (region.src.stride[i] == 1) {
            if (srcOne >= 0) {
                return false;
            }
            srcOne = i;
        }
        if (region.dst.stride[i] == 1) {
            if (dstOne >= 0) {
                return false;
            }
            dstOne = i;
        }
    }
    return srcOne >= 0 && dstOne >= 0 && srcOne != dstOne;
}
bool OpCommonUtils::supportDynamicInputMemory(MNNForwardType type) {
    if (type == MNN_FORWARD_OPENCL || type == MNN_FORWARD_VULKAN) {
        return false;
    }
    return true;
}

void OpCommonUtils::turnRegion2Convert(const Tensor::InsideDescribe::Region& region, const Tensor* dest, OpCommonUtils::TensorConvertParameter& info) {
    auto origin = region.origin;
    auto srcFormat = TensorUtils::getDescribe(origin)->dimensionFormat;
    auto dstFormat = TensorUtils::getDescribe(dest)->dimensionFormat;
    info.type = 0;
    if (srcFormat == dstFormat) {
        return;
    }
    if (srcFormat != MNN_DATA_FORMAT_NC4HW4 && dstFormat != MNN_DATA_FORMAT_NC4HW4) {
        return;
    }
    const Tensor* nc4hw4Tensor = origin;
    const Tensor* originTensor = dest;
    if (dstFormat == MNN_DATA_FORMAT_NC4HW4) {
        nc4hw4Tensor = dest;
        originTensor = origin;
    }
    getBatchChannelArea(nc4hw4Tensor, info.batch, info.channel, info.area);
    if (0 != region.src.offset || 0 != region.dst.offset) {
        return;
    }
    if (TensorUtils::isCopyRegion(region)) {
        if (info.batch * info.channel * info.area == region.size[0] * region.size[1] * region.size[2]) {
            info.type = 1;
            return;
        }
        return;
    }
    int srcOne, dstOne;
    if (isTranspose(region, srcOne, dstOne)) {
        int keepDim = -1;
        for (int i = 0; i < 3; i++) {
            if (i != srcOne && i != dstOne) {
                keepDim = i;
                break;
            }
        }
        if (info.batch == region.size[keepDim]) {
            if ((info.channel == region.size[srcOne] && info.area == region.size[dstOne]) // NCHW
               || (info.area == region.size[srcOne] && info.channel == region.size[dstOne])) {// NHWC
                auto srcSize = TensorUtils::getRawSize(originTensor);
                auto dstSize = TensorUtils::getRawSize(nc4hw4Tensor);
                auto regionSize = region.size[0] * region.size[1] * region.size[2];
                if (srcSize != dstSize || regionSize != srcSize) {
                    return;
                }
                info.type = 2;
                return;
            }
            return;
        }
    }
    return;
}
bool OpCommonUtils::computeMatMulSize(bool transposeA, bool transposeB, const Tensor* A, const Tensor* B, int& e, int& l, int& h) {
    auto i0Dim = A->dimensions();
    auto i1Dim = B->dimensions();
    if (i0Dim < 1 || i1Dim < 1) {
        return false;
    }
    int w0, h0;
    int w1, h1;
    if (i0Dim == 1) {
        w0 = A->length(0);
        h0 = 1;
        transposeA = false;
    } else {
        w0 = A->length(i0Dim - 1);
        h0 = A->length(i0Dim - 2);
    }
    if (i1Dim == 1) {
        w1 = 1;
        h1 = B->length(0);
        transposeB = false;
    } else {
        w1 = B->length(i1Dim - 1);
        h1 = B->length(i1Dim - 2);
    }
    if (transposeA) {
        auto t = w0;
        w0     = h0;
        h0     = t;
    }
    if (transposeB) {
        auto t = w1;
        w1     = h1;
        h1     = t;
    }

    if (w0 != h1) {
        return false;
    }
    e = h0;
    l = w0;
    h = w1;
    return true;
}


DataType OpCommonUtils::convertDataType(halide_type_t type) {
    if (type.code == halide_type_float) {
        return DataType_DT_FLOAT;
    }
    if (type.code == halide_type_uint && type.bits == 8) {
        return DataType_DT_UINT8;
    }
    if (type.code == halide_type_int && type.bits == 8) {
        return DataType_DT_INT8;
    }
    if (type.code == halide_type_int && type.bits == 32) {
        return DataType_DT_INT32;
    }
    return DataType_DT_INVALID;
}

#if defined(MNN_SUPPORT_TRANSFORMER_FUSE) && defined(MNN_GATED_RMS_NORM)
bool OpCommonUtils::gatedRMSNormFusable(const Op* op, const std::vector<Tensor*>& inputs,
                                        const std::vector<Tensor*>& outputs, bool supportSimdGroupReduce) {
    if (!supportSimdGroupReduce) {
        return false;
    }
    if (nullptr == op || inputs.size() != 2 || outputs.size() != 1) {
        return false;
    }
    auto param = op->main_as_LayerNorm();
    if (nullptr == param || !param->useRMSNorm()) {
        return false;
    }
    // The kernel binds gamma and beta unconditionally: it has no no-gamma branch.
    // Converter-folded ops keep them in the external weight file; the loader
    // inlines them before the Metal creator runs, so sizes are all we need here.
    int gammaSize = 0;
    int betaSize  = 0;
    if (nullptr != param->gamma() && nullptr != param->beta()) {
        gammaSize = (int)param->gamma()->size();
        betaSize  = (int)param->beta()->size();
    } else if (nullptr != param->external() && param->external()->size() >= 3) {
        gammaSize = (int)(param->external()->data()[1] / sizeof(float));
        betaSize  = (int)(param->external()->data()[2] / sizeof(float));
    } else {
        return false;
    }
    auto x = inputs[0];
    auto z = inputs[1];
    if (x->dimensions() < 2 || z->dimensions() < 2) {
        return false;
    }
    const int inside = x->length(1);
    const int zBatch = z->length(0);
    if (x->length(0) <= 0 || inside <= 0 || (inside % 4) != 0) {
        return false;
    }
    // The kernel folds the head into x's batch axis (outside = zBatch * heads)
    // and reads z / out at (head * inside/4 + c) * zBatch + b, so it needs
    // exactly the shape contract the size computer enforces. Prefill carries
    // zBatch == seq_len, decode zBatch == 1.
    if (zBatch <= 0 || (x->length(0) % zBatch) != 0) {
        return false;
    }
    if (z->length(1) != (x->length(0) / zBatch) * inside) {
        return false;
    }
    // Both copies in the creator are sized by inside.
    if (gammaSize != inside || betaSize != inside) {
        return false;
    }
    // The absorbed C4 repacks only make sense in NC4HW4.
    for (auto t : {x, z, outputs[0]}) {
        if (TensorUtils::getDescribe(t)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
            return false;
        }
    }
    return true;
}

bool OpCommonUtils::gatedRMSNormOpenCLOk(const Op* op, const std::vector<Tensor*>& inputs,
                                         const std::vector<Tensor*>& outputs, int* outside, int* inside, int* heads,
                                         bool externalGammaOk) {
    if (nullptr == op || inputs.size() != 2 || outputs.size() != 1) {
        return false;
    }
    auto param = op->main_as_LayerNorm();
    if (nullptr == param || !param->useRMSNorm() || param->group() > 1) {
        return false;
    }
    if (nullptr != param->axis() && param->axis()->size() != 1) {
        return false;
    }
    // The loader inlines converter-folded gamma / beta before the creator runs;
    // the kernels bind the pair or neither, so anything left external is out.
    const bool hasGamma = (nullptr != param->gamma() && nullptr != param->beta());
    // External gamma / beta ([offset, gammaBytes, betaBytes]), inlined as a pair before the creator runs.
    int64_t externalGammaBytes = 0;
    if (!hasGamma) {
        if ((nullptr != param->gamma()) != (nullptr != param->beta())) {
            return false;
        }
        if (nullptr != param->external() && param->external()->size() > 1 && param->external()->data()[1] > 0) {
            if (!externalGammaOk || param->external()->size() < 3 ||
                param->external()->data()[2] != param->external()->data()[1]) {
                return false;
            }
            externalGammaBytes = param->external()->data()[1];
        }
    }
    auto x = inputs[0];
    auto z = inputs[1];
    auto out = outputs[0];
    if (x->dimensions() < 2 || z->dimensions() < 2 || out->dimensions() < 2) {
        return false;
    }
    // The absorbed C4 repacks only make sense in NC4HW4, and the kernels' index
    // arithmetic treats both sides as channel-only (no spatial extent).
    for (auto t : {x, z, out}) {
        if (TensorUtils::getDescribe(t)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4) {
            return false;
        }
        for (int i = 2; i < t->dimensions(); ++i) {
            if (t->length(i) != 1) {
                return false;
            }
        }
    }
    const int insideSize = x->length(1);
    if (insideSize <= 0 || x->length(0) <= 0) {
        return false;
    }
    if (hasGamma && ((int)param->gamma()->size() != insideSize || (int)param->beta()->size() != insideSize)) {
        return false;
    }
    if (externalGammaBytes > 0 && externalGammaBytes != (int64_t)insideSize * (int64_t)sizeof(float)) {
        return false;
    }
    // x is [outside, inside] with the head as batch axis; z / out are
    // [batch, heads * inside] with outside == batch * heads.
    const int batch = z->length(0);
    if (batch <= 0 || (z->length(1) % insideSize) != 0) {
        return false;
    }
    const int headNum = z->length(1) / insideSize;
    if (headNum <= 0 || batch * headNum != x->length(0)) {
        return false;
    }
    if (out->length(0) != batch || out->length(1) != z->length(1)) {
        return false;
    }
    if (nullptr != outside) {
        *outside = x->length(0);
    }
    if (nullptr != inside) {
        *inside = insideSize;
    }
    if (nullptr != heads) {
        *heads = headNum;
    }
    return true;
}
#endif
} // namespace MNN
