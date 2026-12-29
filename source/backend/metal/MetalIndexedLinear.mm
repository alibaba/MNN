//
//  MetalIndexedLinear.mm
//  MNN
//
//  Created by MNN on 2026/09/29.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#import "backend/metal/MetalBackend.hpp"
#import "backend/metal/MetalExecution.hpp"
#import "backend/metal/MetalExpertWeightCache.hpp"
#import "backend/metal/MetalIndexedLinearShader.hpp"
#import "backend/metal/MNNMetalContext.h"
#include "core/IndexedLinearCommon.hpp"
#include "core/TensorUtils.hpp"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <set>
#include <unordered_map>

#if MNN_METAL_ENABLED
#if defined(MNN_METAL_TENSOR) && ((defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000) || \
                                (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 260000))
#define MNN_METAL_INDEXED_TENSOR_AVAILABLE
#endif

#if defined(MNN_EXPERT_STREAMING)
#import "MetalRoutePrefetch.hpp"
#import "MetalExpertShader.hpp"
#endif

namespace MNN {
namespace {

// Same layout as indexed_linear_params of the shader: eleven ints, then the two route floats.
struct IndexedLinearParams {
    int values[11];
    float routeEps, routeScale;
};
static_assert(sizeof(IndexedLinearParams) == 11 * sizeof(int) + 2 * sizeof(float), "indexed_linear_params layout moved");
static_assert(offsetof(IndexedLinearParams, routeEps) == 11 * sizeof(int) &&
                  offsetof(IndexedLinearParams, routeScale) == 11 * sizeof(int) + sizeof(float),
              "route floats must follow the eleven ints");

// indexed_linear_rw_reduce writes one NC4HW4 channel quad per thread.
MTLSize weightedReduceGrid(int channels, int tokens) {
    return MTLSizeMake(UP_DIV(UP_DIV(channels, 4), 128), tokens, 1);
}

bool isContiguousNCHW(const Tensor* t) {
    if (TensorUtils::getDescribe(t)->dimensionFormat != MNN_DATA_FORMAT_NCHW) {
        return false;
    }
    int64_t stride = 1;
    for (int d = t->dimensions() - 1; d >= 0; --d) {
        if (t->length(d) < 0 || t->stride(d) != stride) {
            return false;
        }
        stride *= t->length(d);
        if (stride > INT_MAX) {
            return false;
        }
    }
    return true;
}

ErrorCode checkIndexedLinearShape(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                  int experts, int inputChannels, int outputChannels, int inputMode, bool fuseSwiGLU,
                                  int routeWeight, int& tokens, int& topK) {
    if (inputs.size() != (routeWeight ? 3u : 2u) || outputs.size() != 1 || inputs[1]->dimensions() != 2 ||
        inputs[1]->getType() != halide_type_of<int32_t>() || inputs[0]->getType() != halide_type_of<float>() ||
        outputs[0]->getType() != halide_type_of<float>() ||
        (routeWeight && inputs[2]->getType() != halide_type_of<float>())) {
        return NOT_SUPPORT;
    }
    if (!isContiguousNCHW(inputs[1]) || (!routeWeight && !isContiguousNCHW(outputs[0]))) {
        return INPUT_DATA_ERROR;
    }
    tokens = inputs[1]->length(0);
    topK = inputs[1]->length(1);
    if (tokens <= 0 || topK <= 0 || static_cast<int64_t>(tokens) * topK > INT_MAX) {
        return INPUT_DATA_ERROR;
    }
    auto x = inputs[0];
    const bool xC4 = TensorUtils::getDescribe(x)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
    const int xChannels = xC4 ? x->length(1) : x->length(x->dimensions() - 1);
    if (routeWeight) {
        auto w = inputs[2];
        if (inputMode != 1 || fuseSwiGLU || !isContiguousNCHW(w) || xC4) {
            return NOT_SUPPORT;
        }
        const auto yDes = TensorUtils::getDescribe(outputs[0]);
        const bool wOk = (routeWeight == 2 || routeWeight == 3)
                             ? (w->elementSize() == static_cast<int64_t>(tokens) * experts &&
                                w->length(w->dimensions() - 1) == experts)
                             : (w->length(0) == tokens && w->length(1) == topK);
        if (TensorUtils::getDescribe(x)->dimensionFormat != MNN_DATA_FORMAT_NCHW || x->dimensions() != 3 ||
            x->length(0) != tokens || x->length(1) != topK || !wOk ||
            yDes->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 || outputs[0]->dimensions() != 4 ||
            outputs[0]->length(2) != 1 || outputs[0]->length(3) != 1 ||
            outputs[0]->length(0) != tokens || outputs[0]->length(1) != outputChannels ||
            outputs[0]->length(1) % 4 != 0 || outputChannels % 4 != 0) {
            return INPUT_DATA_ERROR;
        }
    } else {
        if (xC4 ? (inputMode != 0 || x->dimensions() != 4 || x->length(2) != 1 || x->length(3) != 1 ||
                   x->length(1) % 4 != 0)
                : (TensorUtils::getDescribe(x)->dimensionFormat != MNN_DATA_FORMAT_NCHW ||
                   x->dimensions() != (inputMode == 0 ? 2 : 3))) {
            return NOT_SUPPORT;
        }
    }
    if (x->length(0) != tokens || (inputMode == 1 && x->length(1) != topK) || xChannels != inputChannels) {
        return INPUT_DATA_ERROR;
    }
    if (!routeWeight) {
        const int resultChannels = outputChannels / (fuseSwiGLU ? 2 : 1);
        if (outputs[0]->dimensions() != 3 || outputs[0]->length(0) != tokens ||
            outputs[0]->length(1) != topK || outputs[0]->length(2) != resultChannels) {
            return INPUT_DATA_ERROR;
        }
    }
    return NO_ERROR;
}

struct IndexedLinearResource {
    std::shared_ptr<Tensor> weight, scale, bias;
    int experts = 0;
    int inputChannels = 0;
    int outputChannels = 0;
    int bits = 0;
    int blockSize = 0;
    int blockCount = 0;
    int weightStride = 0; // Bytes per expert, including a possible final packed nibble.
    bool fp16 = false;
    bool fuseSwiGLU = false;
};

static std::shared_ptr<Tensor> allocIndexedBytes(Backend* backend, size_t bytes, Backend::StorageType storage) {
    if (bytes == 0 || bytes > INT_MAX)
        return nullptr;
    std::shared_ptr<Tensor> tensor(Tensor::createDevice<uint8_t>({static_cast<int>(bytes)}));
    if (!backend->onAcquireBuffer(tensor.get(), storage))
        return nullptr;
    return tensor;
}

static uint8_t* indexedContents(const std::shared_ptr<Tensor>& tensor) {
    auto buffer = MetalBackend::getBuffer(tensor.get());
    return reinterpret_cast<uint8_t*>(buffer.first.contents) + buffer.second;
}

static std::shared_ptr<IndexedLinearResource> loadIndexedResource(const Op* op, MetalBackend* backend) {
    auto res = std::make_shared<IndexedLinearResource>();
    if (!IndexedLinearCommon::dimensions(op, res->experts, res->inputChannels, res->outputChannels))
        return nullptr;
    res->fuseSwiGLU = op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU;
    res->fp16 = backend->useFp16InsteadFp32();
    std::vector<float> bias;
    for (int e = 0; e < res->experts; ++e) {
        auto weight = IndexedLinearCommon::loadLinear(op, e, backend);
        if (!weight || !IndexedLinearCommon::loadBias(op, e, bias))
            return nullptr;
        IndexedLinearPackedLayout layout;
        if (IndexedLinearPackedLayout::resolve(*weight, res->inputChannels, res->outputChannels, res->fuseSwiGLU,
                                               res->fp16, layout) != NO_ERROR)
            return nullptr;
        if (e == 0) {
            res->bits = layout.bits;
            res->blockCount = layout.blockCount;
            res->blockSize = layout.blockSize;
            res->weightStride = layout.weightStride;
            res->weight =
                allocIndexedBytes(backend, static_cast<size_t>(layout.weightStride) * res->experts, Backend::STATIC);
            // FP32 metadata is allocated in bytes so fp16 tensor storage never halves it.
            res->scale = allocIndexedBytes(backend,
                                           static_cast<size_t>(res->experts) * res->outputChannels * layout.blockCount *
                                               2 * sizeof(float),
                                           Backend::STATIC);
            res->bias = allocIndexedBytes(
                backend, static_cast<size_t>(res->experts) * res->outputChannels * sizeof(float), Backend::STATIC);
            if (!res->weight || !res->scale || !res->bias)
                return nullptr;
        } else if (layout.bits != res->bits || layout.blockCount != res->blockCount ||
                   layout.weightStride != res->weightStride) {
            return nullptr;
        }
        IndexedLinearSlot slot;
        slot.weight = indexedContents(res->weight) + static_cast<size_t>(e) * res->weightStride;
        slot.scale = reinterpret_cast<float*>(indexedContents(res->scale)) +
                     static_cast<size_t>(e) * res->outputChannels * res->blockCount * 2;
        slot.bias = reinterpret_cast<float*>(indexedContents(res->bias)) + static_cast<size_t>(e) * res->outputChannels;
        packIndexedLinearExpert(slot, *weight, bias.data(), layout);
    }
    return res;
}
} // namespace

#ifdef MNN_EXPERT_STREAMING
// A routed bank of a strict domain: it holds only the bank's descriptor and a view of the shared
// cache, and streams the experts of a forward in waves of at most slotCount experts.
class MetalIndexedLinearStreaming : public Execution {
    enum Kernel {
        Slot,
        SlotM4,
        BatchSlot,
        Reduce,
        KernelCount
    };
    struct BatchRouteSlot {
        uint64_t weightAddr;
        uint64_t scaleAddr;
        uint64_t biasAddr;
        int route;
        int pad;
    };
    using Params = IndexedLinearParams;

public:
    MetalIndexedLinearStreaming(Backend* backend, std::shared_ptr<MetalExpertWeightCache> cache,
                                int bank, int downBank, const std::string& name, int experts, const IndexedLinearPackedLayout& layout,
                                int inputMode,
                                int routeWeight, float routeEps, float routeScale)
        : Execution(backend),
          mCache(std::move(cache)),
          mName(name),
          mExperts(experts),
          mBank(bank),
          mDownBank(downBank),
          mLayout(layout),
          mInputMode(inputMode),
          mRouteWeight(routeWeight),
          mRouteEps(routeEps),
          mRouteScale(routeScale) {
        mPrefetchLayer = metalPrefetchParseLayer(mName.c_str());
        if (mPrefetchLayer >= 0) {
            auto& hub = static_cast<MetalBackend*>(backend)->routePrefetchHub();
            if (auto* layer = hub.ensureEntry(mPrefetchLayer)) {
                if (!mRouteWeight) {
                    layer->hiddenDim = mLayout.inputChannels;
                    layer->numExperts = mExperts;
                }
            }
        }
    }

    bool onClone(Backend* backend, const Op* op, Execution** dst) override {
        if (!dst) {
            return true;
        }
        auto metal = backend && backend->type() == MNN_FORWARD_METAL ? static_cast<MetalBackend*>(backend) : nullptr;
        // Clones stay on the domain that sized the cache; another runtime or device never borrows it.
        const auto* policy = metal ? WeightStreamingPolicy::fromBackend(metal) : nullptr;
        if (!policy || policy != WeightStreamingPolicy::fromBackend(this->backend()) ||
            !mCache->matches(metal->context(), metal->useFp16InsteadFp32())) {
            return false;
        }
        int experts, inputChannels, outputChannels;
        auto param = op->main_as_IndexedLinearParam();
        if (!IndexedLinearCommon::dimensions(op, experts, inputChannels, outputChannels) || !param ||
            experts != mExperts || inputChannels != mLayout.inputChannels ||
            outputChannels != mLayout.outputChannels || param->inputMode() != mInputMode ||
            (param->fusedActivation() == UnaryOpOperation_SILU) != mLayout.fuseSwiGLU ||
            param->routeWeight() != mRouteWeight || param->routeEps() != mRouteEps ||
            param->routeScale() != mRouteScale) {
            return false;
        }
        *dst = new MetalIndexedLinearStreaming(backend, mCache, mBank, mDownBank, mName, mExperts, mLayout,
                                               mInputMode, mRouteWeight, mRouteEps, mRouteScale);
        MNN_METAL_PROFILE_REGISTER_CLONE(backend, op, *dst);
        return true;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        int tokens = 0, topK = 0;
        auto code = checkShape(inputs, outputs, tokens, topK);
        if (code != NO_ERROR) {
            return code;
        }
        mRoutes = tokens * topK;
        const bool xc4 = TensorUtils::getDescribe(inputs[0])->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
        auto backend = static_cast<MetalBackend*>(this->backend());
        if (!createPipelines()) {
            return NOT_SUPPORT;
        }
        if (nil == mParams) {
            // Own buffers: the backend's const buffer pool hands a buffer to the next caller right away.
            auto device = static_cast<MetalBackend*>(this->backend())->queue().device;
            mParams = [device newBufferWithLength:sizeof(Params) options:MTLResourceStorageModeShared];
            if (nil == mParams) {
                return OUT_OF_MEMORY;
            }
        }
        Params slot = {};
        slot.values[0] = mLayout.inputChannels;
        slot.values[1] = mLayout.outputChannels;
        slot.values[2] = mExperts; // Slot kernels use expert zero. Reduce needs the full bank width.
        slot.values[3] = topK;
        slot.values[4] = mRoutes;
        slot.values[5] = mInputMode;
        slot.values[6] = mLayout.blockSize;
        slot.values[7] = mLayout.blockCount;
        slot.values[8] = mLayout.weightStride;
        slot.values[9] = tokens;
        slot.values[10] = xc4 ? 1 : 0;
        slot.routeEps = mRouteEps;
        slot.routeScale = mRouteScale;
        ::memcpy(mParams.contents, &slot, sizeof(slot));
        return NO_ERROR;
    }

    // Runs on its own instead of onEncode: it commits and joins command buffers in the middle of the
    // forward, which encode replay can't model, and returns the failure instead of swallowing it.
    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        // Streaming commits multiple wave command buffers directly instead of going
        // through MetalExecution::onExecute, so drain autoreleased Metal objects here.
        @autoreleasepool {
            auto backend = static_cast<MetalBackend*>(this->backend());
            return backend->expertExecutor().execute(*this, inputs, outputs);
        }
    }

private:
    friend class MetalExpertExecutor;
    ErrorCode checkShape(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs, int& tokens,
                         int& topK) {
        return checkIndexedLinearShape(inputs, outputs, mExperts, mLayout.inputChannels, mLayout.outputChannels,
                                       mInputMode, mLayout.fuseSwiGLU, mRouteWeight, tokens, topK);
    }

    bool createPipeline(__strong id<MTLComputePipelineState>& pipeline, const char* name, int threads, bool slot,
                        bool batchSlot = false) {
        if (nil != pipeline) {
            return true;
        }
        auto backend = static_cast<MetalBackend*>(this->backend());
        auto runtime = static_cast<MetalRuntime*>(backend->getRuntime());
        auto context = (__bridge MNNMetalContext*)backend->context();
        const bool matrix = runtime->supportSimdGroupMatrix();
        const bool raw =mRouteWeight == 2 || mRouteWeight == 3;
        const bool logit = mRouteWeight == 3;
        const std::string tag = std::string(name) + (slot ? (batchSlot ? "_batchslot" : "_slot") : "");
        std::vector<std::string> keys{tag,
                                      mLayout.fp16 ? "half" : "float",
                                      std::to_string(mLayout.bits),
                                      matrix ? "matrix" : "scalar",
                                      mLayout.fuseSwiGLU ? "swiglu" : "linear",
                                      "scalar32",
                                      "m16",
                                      "n64",
                                      "e1"};
        if (raw) {
            keys.emplace_back("raw");
        }
        if (logit) {
            keys.emplace_back("logit");
        }
        auto found = runtime->findPipeline(keys);
        if (nil == found) {
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            if (batchSlot) {
                if (@available(iOS 16.0, macOS 13.0, *)) {
                    options.languageVersion = MTLLanguageVersion3_0;
                } else {
                    return false;
                }
            }
            options.preprocessorMacros = @{
                @"ftype" : mLayout.fp16 ? @"half" : @"float",
                @"ftype4" : mLayout.fp16 ? @"half4" : @"float4",
                @"WEIGHT_BITS" : @(mLayout.bits),
                @"USE_SIMDGROUP_MATRIX" : @(matrix ? 1 : 0),
                @"FUSE_SILU_MUL" : @(mLayout.fuseSwiGLU ? 1 : 0),
                @"RW_RAW" : @(raw ? 1 : 0),
                @"RW_LOGIT" : @(logit ? 1 : 0),
                @"IDX_BATCH_SLOT" : @(batchSlot ? 1 : 0)
            };
            NSString* source = @(gIndexedLinear());
            if (slot) {
                source = [source stringByAppendingString:@(gIndexedLinearExpert())];
            }
            found = [context pipelineWithSourceOption:source name:@(name) options:options];
            if (nil == found) {
                return false;
            }
            runtime->insertPipeline(keys, found);
        }
        if (found.maxTotalThreadsPerThreadgroup < (NSUInteger)threads) {
            return false;
        }
        pipeline = found;
        return true;
    }

    bool createPipelines() {
        const int packed =mLayout.bits != 0;
        const char* slot = !mRouteWeight ? (packed ? "indexed_expert_gemv_packed" : "indexed_expert_gemv")
                                        : "indexed_expert_gemv_rw";
        if (!createPipeline(mPipelines[Slot], slot, packed ? 64 : 128, true)) {
            return false;
        }
        if (packed) {
            const char* slotM4 = !mRouteWeight ? "indexed_linear_slot_m4_packed" : "indexed_linear_slot_m4_rw";
            createPipeline(mPipelines[SlotM4], slotM4, 64, true);
            if (@available(iOS 16.0, macOS 13.0, *)) {
                createPipeline(mPipelines[BatchSlot], slot, 64, true, true);
            }
        }
        if (mRouteWeight && !createPipeline(mPipelines[Reduce], "indexed_linear_rw_reduce", 128, false)) {
            return false;
        }
        return true;
    }

    void encodeExpert(const ExpertLayerPlan& plan, id<MTLComputeCommandEncoder> encoder,
                      const std::vector<Tensor*>& inputs, const std::pair<id<MTLBuffer>, int>& output, int slot,
                      int expert) {
        const auto& offsets = plan.offsets;
        const int routeCount = offsets[expert + 1] - offsets[expert];
        const bool useM4 = routeCount >= 2 && mPipelines[SlotM4] != nil;
        [encoder setComputePipelineState:useM4 ? mPipelines[SlotM4] : mPipelines[Slot]];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(inputs[1], encoder, 1);
        [encoder setBuffer:output.first offset:(NSUInteger)output.second atIndex:2];
        [encoder setBuffer:mParams offset:0 atIndex:3];
        auto buffer = mCache->buffer(slot);
        const auto& layout = mCache->slotLayout(slot);
        [encoder setBuffer:buffer offset:0 atIndex:4];
        [encoder setBuffer:buffer offset:layout.scaleOffset atIndex:5];
        [encoder setBuffer:buffer offset:layout.biasOffset atIndex:6];
        if (mRouteWeight) {
            MetalBackend::setTensor(inputs[2], encoder, 7);
        }
        [encoder setBuffer:mCache->workspace.worklist[mRouteWeight != 0]
                    offset:(NSUInteger)offsets[expert] * sizeof(int)
                   atIndex:8];
        if (useM4) {
            [encoder setBytes:&routeCount length:sizeof(int) atIndex:9];
        }
        const int channels = mRouteWeight ? mLayout.outputChannels : mLayout.resultChannels();
        const NSUInteger groups = mLayout.bits ? UP_DIV(UP_DIV(channels, 4), 2) : UP_DIV(channels, 16);
        const NSUInteger gridY = useM4 ? (NSUInteger)UP_DIV(routeCount, mRouteWeight ? 4 : 2) : (NSUInteger)routeCount;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, gridY, 1)
                threadsPerThreadgroup:MTLSizeMake(mLayout.bits ? 64 : 128, 1, 1)];
    }

    ErrorCode fail(ErrorCode code, const char* stage) {
        // Execution errors belong to this run, not the shared model load status.
        MNN_ERROR("IndexedLinear: streaming bank '%s' failed at %s (%d)\n", mName.c_str(), stage, (int)code);
        return code;
    }

    bool supportsBatch() const { return mPipelines[BatchSlot] != nil; }

    void bindBatch(id<MTLComputeCommandEncoder> encoder, const std::vector<Tensor*>& inputs,
                   const std::pair<id<MTLBuffer>, int>& staged) {
        [encoder setComputePipelineState:mPipelines[BatchSlot]];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(inputs[1], encoder, 1);
        [encoder setBuffer:staged.first offset:(NSUInteger)staged.second atIndex:2];
        [encoder setBuffer:mParams offset:0 atIndex:3];
        [encoder setBuffer:mCache->workspace.batchSlots[mRouteWeight != 0] offset:0 atIndex:4];
        if (mRouteWeight) {
            MetalBackend::setTensor(inputs[2], encoder, 7);
        }
    }

    void dispatchBatch(id<MTLComputeCommandEncoder> encoder, const ExpertLayerPlan& plan,
                       const ExpertLayerPlan::Wave& wave, const std::vector<int>& slots,
                       std::vector<id<MTLResource>>& resources) {
        if (@available(iOS 16.0, macOS 13.0, *)) {
            auto* dst = static_cast<BatchRouteSlot*>(mCache->workspace.batchSlots[mRouteWeight != 0].contents);
            int outIdx = 0;
            for (size_t i = 0; i < wave.demand.count; ++i) {
                const int expert = wave.demand.ids[i];
                const int slot = slots[i];
                auto buffer = mCache->buffer(slot);
                const auto& layout = mCache->slotLayout(slot);
                resources.push_back(buffer);
                const uint64_t wAddr = buffer.gpuAddress;
                const uint64_t sAddr = wAddr + layout.scaleOffset;
                const uint64_t bAddr = wAddr + layout.biasOffset;
                const int rStart = plan.offsets[expert];
                const int rCount = plan.offsets[expert + 1] - rStart;
                for (int r = 0; r < rCount; ++r) {
                    dst[outIdx++] = {wAddr, sAddr, bAddr, plan.sorted[rStart + r], 0};
                }
            }
            [encoder useResources:resources.data() count:resources.size() usage:MTLResourceUsageRead];
            resources.clear();
            const int channels = mRouteWeight ? mLayout.outputChannels : mLayout.resultChannels();
            const NSUInteger groups = UP_DIV(UP_DIV(channels, 4), 2);
            [encoder dispatchThreadgroups:MTLSizeMake(groups, (NSUInteger)wave.routes, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void encodeReduce(id<MTLComputeCommandEncoder> encoder, const std::vector<Tensor*>& inputs,
                      const std::vector<Tensor*>& outputs) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setComputePipelineState:mPipelines[Reduce]];
        [encoder setBuffer:mCache->workspace.reduceTmp offset:0 atIndex:0];
        MetalBackend::setTensor(inputs[2], encoder, 1);
        MetalBackend::setTensor(outputs[0], encoder, 2);
        [encoder setBuffer:mParams offset:0 atIndex:3];
        MetalBackend::setTensor(inputs[1], encoder, 4);
        [encoder
             dispatchThreadgroups:weightedReduceGrid(mLayout.outputChannels, inputs[1]->length(0))
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    std::shared_ptr<MetalExpertWeightCache> mCache;
    std::string mName;
    int mExperts;
    const int mBank;
    const int mDownBank;
    int mPrefetchLayer = -1;
    IndexedLinearPackedLayout mLayout;
    int mInputMode = 0;
    int mRouteWeight = 0;
    float mRouteEps = 0.0f;
    float mRouteScale = 1.0f;
    int mRoutes = 0;
    id<MTLComputePipelineState> mPipelines[KernelCount] = {};
    id<MTLBuffer> mParams = nil;
};

void ExpertLayerPlan::groupRoutes(int experts) {
    const int routes = (int)routeIds.size();
    offsets.assign(experts + 1, 0);
    for (int route = 0; route < routes; ++route) {
        const int expert = routeIds[route];
        if (expert >= 0 && expert < experts) {
            offsets[expert]++;
        }
    }
    present.clear();
    int total = 0;
    for (int expert = 0; expert < experts; ++expert) {
        if (offsets[expert] > 0) {
            present.push_back(expert);
        }
        total += offsets[expert];
        offsets[expert] = total;
    }
    offsets[experts] = total;
    // Backfill from exclusive ends to preserve route order and leave the starts in place.
    sorted.resize(total);
    for (int route = routes - 1; route >= 0; --route) {
        const int expert = routeIds[route];
        if (expert >= 0 && expert < experts) {
            sorted[--offsets[expert]] = route;
        }
    }
}

ExpertLayerPlan::Wave ExpertLayerPlan::wave(int bank, size_t begin, size_t capacity) const {
    const size_t end = std::min(begin + capacity, present.size());
    const size_t count = end - begin;
    const bool last = end == present.size();
    const int routes = count ? offsets[present[end - 1] + 1] - offsets[present[begin]] : 0;
    return {{bank, count ? present.data() + begin : nullptr, count}, routes, last};
}

// Shared buffers the CPU writes only while no command reading them is in flight.
bool MetalExpertExecutor::ensure(__strong id<MTLBuffer>& buffer, size_t bytes) {
    if (nil != buffer && buffer.length >= bytes) {
        // Release large prefill buffers once we drop back to small decode steps.
        if (bytes <= 65536 && buffer.length > 262144) {
            buffer = nil;
        } else {
            return true;
        }
    }
    buffer = nil;
    auto device = mBackend->queue().device;
    buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return nil != buffer;
}

bool MetalExpertExecutor::stageIds(id<MTLCommandBuffer> command, const std::pair<id<MTLBuffer>, int>& source,
                                   size_t bytes) {
    if (!ensure(mIdsStage, bytes)) {
        return false;
    }
    mBackend->flushEncoder();
    auto blit = [command blitCommandEncoder];
    if (!blit) {
        return false;
    }
    [blit copyFromBuffer:source.first
             sourceOffset:(NSUInteger)source.second
                 toBuffer:mIdsStage
        destinationOffset:0
                     size:bytes];
    [blit endEncoding];
    return true;
}

// Only the tensor's own bytes of its backing buffer: the allocator packs other tensors around it.
static void fillZeros(id<MTLCommandBuffer> command, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger bytes) {
    auto blit = [command blitCommandEncoder];
    [blit fillBuffer:buffer range:NSMakeRange(offset, bytes) value:0];
    [blit endEncoding];
}

ErrorCode MetalExpertExecutor::execute(MetalIndexedLinearStreaming& op, const std::vector<Tensor*>& inputs,
                                       const std::vector<Tensor*>& outputs) {
    if (mBackend->runtime()->runFailed()) {
        flush();
        return NO_EXECUTION;
    }
    auto& h = mPending;
    const auto idsSrc = MetalBackend::getBuffer(inputs[1]);
    bool reusedHandoff = false;
    uint64_t lease = 0;
    id<MTLCommandBuffer> priorCmd = nil;
    id<MTLCommandBuffer> deferred = nil;
    if (op.mRouteWeight != 0 && h.downBank == op.mBank && h.ids == inputs[1] && h.lease != 0 && h.cache == op.mCache &&
        h.idsBuf == (__bridge const void*)idsSrc.first && h.idsOffset == idsSrc.second &&
        mPlan.routeIds.size() == size_t(op.mRoutes)) {
        reusedHandoff = true;
        lease = h.lease;
        priorCmd = h.cmd;
        h = Pending();
    } else if (op.mRouteWeight == 0 && h.isDownDefer() && h.lease != 0 && h.cache == op.mCache) {
        deferred = h.cmd;
        priorCmd = h.gateCmd;
        lease = h.lease;
        h = Pending();
    } else {
        flush();
        if (mBackend->runtime()->runFailed()) {
            return NO_EXECUTION;
        }
        lease = op.mCache->acquireLease(inputs[1]->length(0));
    }
    auto code = stream(op, lease, inputs, outputs, reusedHandoff, deferred);
    const bool handedOff = mPending.lease != 0;
    // Check the gate at the down fence, leaving the CPU free to encode
    // the next layer while both projections run on the same queue.
    if (reusedHandoff && handedOff) {
        h.gateCmd = priorCmd;
    } else if (priorCmd && !mBackend->waitCommandBuffer(priorCmd)) {
        code = NO_EXECUTION;
        if (handedOff) {
            flush();
        }
    }
    if (!handedOff) {
        op.mCache->scheduler.releaseLease(lease);
    }
    return mBackend->runtime()->runFailed() ? NO_EXECUTION : code;
}

ErrorCode MetalExpertExecutor::prepareRoutes(MetalIndexedLinearStreaming& op, uint64_t& lease, const Tensor* ids,
                                             id<MTLCommandBuffer> deferred) {
    id<MTLCommandBuffer> cmd = nil;
    const auto source = MetalBackend::getBuffer(ids);
    const size_t bytes = (size_t)op.mRoutes * sizeof(int);
    const bool shared = source.first.storageMode == MTLStorageModeShared;
    // Include private ID readback in the router fence whenever its encoder is still open.
    auto producer = shared ? nil : mBackend->pendingCommand();
    const bool staged = producer && stageIds(producer, source, bytes);
    if (!mBackend->commitEncoded(cmd)) {
        if (deferred) {
            mBackend->waitCommandBuffer(deferred);
        }
        return NO_EXECUTION;
    }
    bool reusedDownLease = deferred != nil;
    auto& hub = mBackend->routePrefetchHub();
    if (!op.mRouteWeight && op.mRoutes <= 16 && hub.hasPending(op.mPrefetchLayer)) {
        if (hub.waitPending()) {
            if (reusedDownLease) {
                op.mCache->scheduler.releaseLease(lease);
                lease = op.mCache->acquireLease(ids->length(0));
                reusedDownLease = false;
            }
            const auto* layer = hub.findEntry(op.mPrefetchLayer);
            const auto* policy = WeightStreamingPolicy::fromBackend(mBackend);
            const int prefK = layer && policy ? std::min(policy->config.prefetchTopK, layer->topK) : 0;
            const int* predIds = static_cast<const int*>(hub.predIdsBuf.contents);
            if (prefK > 0) {
                op.mCache->scheduler.startPrefetch(lease, {op.mBank, predIds, size_t(prefK)});
            }
        }
    } else if (hub.pendingLayer >= 0) {
        hub.clearPending();
    }
    mPlan.routeIds.resize(op.mRoutes);
    if ((shared || staged) && !op.mRouteWeight && ids->length(0) == 1 && op.mRoutes > 1 && op.mRoutes <= 16 &&
        op.supportsBatch()) {
        mBackend->encoder_for_net();
    }
    // The router follows Down on this queue. Join the later command first so a
    // periodic commit cannot cause two wakeups. Check both errors before reuse.
    const bool routerOK = !cmd || mBackend->waitCommandBuffer(cmd);
    if (deferred && deferred != cmd && !mBackend->waitCommandBuffer(deferred)) {
        return NO_EXECUTION;
    }
    if (!routerOK) {
        return NO_EXECUTION;
    }
    if (!shared && !staged) {
        // A periodic commit may already have submitted the producer.
        if (!stageIds(mBackend->getCommandBufferForBufferCopy(), source, bytes) ||
            !mBackend->commitEncoded(cmd) || !mBackend->waitCommandBuffer(cmd)) {
            return NO_EXECUTION;
        }
    }
    const void* data = shared ? static_cast<const uint8_t*>(source.first.contents) + source.second : mIdsStage.contents;
    ::memcpy(mPlan.routeIds.data(), data, bytes);
    if (reusedDownLease) {
        op.mCache->scheduler.releaseLease(lease);
        lease = op.mCache->acquireLease(ids->length(0));
    }
    return NO_ERROR;
}

// All hits in this wave are already pinned. Read the next group while the GPU consumes the
// previous one, keeping the worklist and all slots live until the normal wave handoff.
ErrorCode MetalExpertExecutor::encodePrefillWave(MetalIndexedLinearStreaming& op, uint64_t lease,
                                                 const std::vector<Tensor*>& inputs,
                                                 const std::pair<id<MTLBuffer>, int>& staged, size_t begin,
                                                 size_t batchSize) {
    id<MTLCommandBuffer> pending = nil;
    for (size_t offset = 0; offset < mMissExperts.size(); offset += batchSize) {
        const size_t end = std::min(offset + batchSize, mMissExperts.size());
        const size_t first = mPinned.size();
        auto code =
            op.mCache->scheduler.fillExperts(lease, {op.mBank, mMissExperts.data() + offset, end - offset}, mPinned);
        if (pending != nil && !mBackend->waitCommandBuffer(pending)) {
            return NO_EXECUTION;
        }
        if (code != NO_ERROR) {
            return op.fail(code, "read");
        }
        auto encoder = mBackend->encoder_concurrent_net();
        if (offset == 0) {
            for (size_t i = 0; i < mEntrySlot.size(); ++i) {
                if (mEntrySlot[i] >= 0) {
                    op.encodeExpert(mPlan, encoder, inputs, staged, mEntrySlot[i], mPlan.present[begin + i]);
                }
            }
        }
        for (size_t i = 0; i < end - offset; ++i) {
            op.encodeExpert(mPlan, encoder, inputs, staged, mPinned[first + i], mMissExperts[offset + i]);
        }
        mBackend->flushEncoder();
        if (end < mMissExperts.size()) {
            if (!mBackend->commitEncoded(pending) || !pending) {
                return NO_EXECUTION;
            }
        }
    }
    return NO_ERROR;
}

ErrorCode MetalExpertExecutor::stream(MetalIndexedLinearStreaming& op, uint64_t& lease,
                                      const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                      bool reusedHandoff, id<MTLCommandBuffer> deferred) {
    if (!reusedHandoff) {
        auto code = prepareRoutes(op, lease, inputs[1], deferred);
        if (code != NO_ERROR) {
            return code;
        }
    }
    auto& ws = op.mCache->workspace;
    if (!reusedHandoff || mPlan.offsets.size() != size_t(op.mExperts + 1)) {
        mPlan.groupRoutes(op.mExperts);
    }
    auto& scheduler = op.mCache->scheduler;
    const auto& present = mPlan.present;
    const auto& sorted = mPlan.sorted;
    const int total = (int)sorted.size();
    const int projection = op.mRouteWeight != 0;
    if (op.mRouteWeight &&
        !ensure(ws.reduceTmp, (size_t)op.mRoutes * op.mLayout.outputChannels * (op.mLayout.fp16 ? 2 : 4))) {
        return op.fail(OUT_OF_MEMORY, "tmp");
    }
    bool worklistReady = false;
    auto prepareWorklist = [&]() -> bool {
        if (worklistReady) {
            return true;
        }
        if (!ensure(ws.worklist[projection], (size_t)op.mRoutes * sizeof(int))) {
            return false;
        }
        ::memcpy(ws.worklist[projection].contents, sorted.data(), sorted.size() * sizeof(int));
        worklistReady = true;
        return true;
    };

    // A route of an invalid id keeps the zeros written once below; no wave ever writes its row.
    std::pair<id<MTLBuffer>, int> staged =
        op.mRouteWeight ? std::make_pair(ws.reduceTmp, 0) : MetalBackend::getBuffer(outputs[0]);
    const int slots = scheduler.slotCount(op.mBank);
    if (slots < 1) {
        return op.fail(OUT_OF_MEMORY, "slots");
    }
    constexpr int kPrefillMinBatch = 17;
    const bool prefill = inputs[1]->length(0) >= kPrefillMinBatch;
    scheduler.setNoCache(prefill);
    // The last gate/up group already overlaps the first down read. Use smaller down groups
    // to leave less GPU work on the critical path before the reduction.
    const size_t batchSize = op.mRouteWeight ? 64 : 128;

    bool cleared = (total == op.mRoutes);
    for (size_t begin = 0; begin < present.size() || !cleared; begin += (size_t)slots) {
        const auto wave = mPlan.wave(op.mBank, begin, slots);
        const bool asyncHandoff = !op.mRouteWeight && begin == 0 && wave.last &&
                                  scheduler.canHandoff(op.mBank, op.mDownBank, present.size());
        const auto& batch = wave.demand;
        const size_t count = batch.count;

        auto command = mBackend->getCommandBufferForBufferCopy();
        if (!cleared) {
            // fp16 storage halves the bytes a float-sized tensor reports.
            const uint64_t width = mBackend->useFp16InsteadFp32() ? 2 : 4;
            const uint64_t bytes = op.mRouteWeight ? ws.reduceTmp.length : (uint64_t)outputs[0]->elementSize() * width;
            mBackend->flushEncoder();
            fillZeros(command, staged.first, (NSUInteger)staged.second, (NSUInteger)bytes);
            cleared = true;
        }
        mPinned.clear();
        if (count > 0) {
            if (!op.mRouteWeight && op.mRoutes <= 16 && begin == 0) {
                scheduler.cancelUnneededPrefetch(lease, op.mBank, op.mDownBank, present);
            }
            scheduler.resolveWave(lease, batch, mEntrySlot, mMissExperts, mPinned);
        }
        if (prefill && count > batchSize && mMissExperts.size() > batchSize) {
            if (!prepareWorklist()) {
                return op.fail(OUT_OF_MEMORY, "worklist");
            }
            auto code = encodePrefillWave(op, lease, inputs, staged, begin, batchSize);
            if (code != NO_ERROR) {
                return code;
            }
        } else if (count > 0) {
            auto retirePinned = [&]() {
                scheduler.retireBatch(lease, mPinned);
                mPinned.clear();
            };
            bool batchReady = false;
            // Keep even a single expert tail on the batched reduction path.
            if (present.size() > 1 && op.mRoutes <= 64 && op.supportsBatch() && wave.routes > 0) {
                if (@available(iOS 16.0, macOS 13.0, *)) {
                    batchReady = ensure(ws.batchSlots[projection],
                                        (size_t)wave.routes * sizeof(MetalIndexedLinearStreaming::BatchRouteSlot));
                }
            }
            auto bindBatch = [&]() { op.bindBatch(mBackend->encoder_for_net(), inputs, staged); };
            // Only bind independent buffers during demand IO. Slot addresses,
            // resource declarations and dispatch require a successful join.
            const bool overlap = batchReady && inputs[1]->length(0) == 1 && op.mRoutes <= 16 && begin == 0 && wave.last;
            std::function<void()> prepare;
            if (overlap) {
                prepare = std::ref(bindBatch);
            }
            // Gate and Down may use separate pools. Only pair a complete Down wave that fits.
            const bool pair = asyncHandoff && op.mRoutes <= 16 &&
                              present.size() <= (size_t)scheduler.slotCount(op.mDownBank);
            auto code = scheduler.fillWave(lease, batch, mEntrySlot, mMissExperts, mPinned,
                                           pair ? op.mDownBank : -1, prepare);
            if (code != NO_ERROR) {
                retirePinned();
                return op.fail(code, "read");
            }
            if (batchReady) {
                if (!overlap) {
                    bindBatch();
                }
                op.dispatchBatch(mBackend->encoder_for_net(), mPlan, wave, mEntrySlot, mBatchResources);
            } else {
                if (!prepareWorklist()) {
                    retirePinned();
                    return op.fail(OUT_OF_MEMORY, "worklist");
                }
                const bool concurrentWave = (count > 1);
                auto encoder = concurrentWave ? mBackend->encoder_concurrent_net() : mBackend->encoder_for_net();
                for (size_t i = 0; i < count; ++i) {
                    op.encodeExpert(mPlan, encoder, inputs, staged, mEntrySlot[i], batch.ids[i]);
                }
                if (concurrentWave) {
                    mBackend->flushEncoder();
                }
            }
        }
        // Slots are overwritten and the worklist reused only after this wave's readers completed.
        // The final wave of a routed-weight bank stays open so Reduce joins once with it.
        const bool deferJoinForReduce = (op.mRouteWeight != 0 && wave.last);
        if (asyncHandoff) {
            id<MTLCommandBuffer> cmd = nil;
            if (!mBackend->commitEncoded(cmd, inputs[1]->length(0) == 1) || !cmd) {
                return NO_EXECUTION;
            }
            const auto idsSrc = MetalBackend::getBuffer(inputs[1]);
            mPending.cache = op.mCache;
            mPending.lease = lease;
            mPending.downBank = op.mDownBank;
            mPending.ids = inputs[1];
            mPending.idsBuf = (__bridge const void*)idsSrc.first;
            mPending.idsOffset = idsSrc.second;
            mPending.cmd = cmd;
        } else if (!deferJoinForReduce) {
            if (!join()) {
                return NO_EXECUTION;
            }
            scheduler.retireBatch(lease, mPinned);
        }
    }
    if (op.mRouteWeight) {
        op.encodeReduce(mBackend->encoder_for_net(), inputs, outputs);
        if (present.size() <= (size_t)slots) {
            // Leave down+Reduce in the open command buffer so shared_expert and next layer
            // Attention/Router execute back-to-back on GPU with zero CPU wait in between.
            mPending.cache = op.mCache;
            mPending.lease = lease;
            mPending.cmd = mBackend->getCommandBufferForBufferCopy();
            mPending.singleToken = inputs[1]->length(0) == 1;
        } else {
            // Join it too: once this op returns the pipeline may recycle its input tensors.
            if (!join()) {
                return NO_EXECUTION;
            }
            scheduler.retireBatch(lease, mPinned);
        }
    }
    return NO_ERROR;
}

// Commits what the wave encoded and joins that exact command buffer.
bool MetalExpertExecutor::join() {
    id<MTLCommandBuffer> command = nil;
    return mBackend->commitEncoded(command) && mBackend->waitCommandBuffer(command);
}

namespace {

Execution* createStreaming(const Op* op, MetalBackend* metal, WeightStreamingPolicy* domain) {
    const std::string bank = op->name() ? op->name()->str() : "";
    auto fail = [domain, &bank](ErrorCode code, const char* stage) -> Execution* {
        domain->fail(code, bank, stage);
        MNN_ERROR("IndexedLinear: strict streaming bank '%s' failed at %s (%d)\n", bank.c_str(), stage, (int)code);
        return nullptr;
    };
    if (!metal->runtime()->supportSimdGroupReduce()) {
        return fail(NOT_SUPPORT, "device");
    }
    if (!domain->resource || domain->resource->backendType != metal->type()) {
        return fail(NOT_SUPPORT, "backend");
    }
    auto cache = static_cast<MetalWeightStreamingResource*>(domain->resource.get())->cache;
    if (!cache || !cache->matches(metal->context(), metal->useFp16InsteadFp32())) {
        return fail(INVALID_VALUE, "cache");
    }
    int experts, ic, oc;
    IndexedLinearPackedLayout layout;
    int downBank = -1;
    const int bankIndex = cache->findBank(bank, layout, downBank);
    if (!IndexedLinearCommon::dimensions(op, experts, ic, oc) || bankIndex < 0 ||
        layout.inputChannels != ic || layout.outputChannels != oc) {
        return fail(INVALID_VALUE, "bank dimensions");
    }
    auto param = op->main_as_IndexedLinearParam();
    if (layout.fuseSwiGLU != (param->fusedActivation() == UnaryOpOperation_SILU)) {
        return fail(INVALID_VALUE, "bank activation");
    }
    return new MetalIndexedLinearStreaming(metal, cache, bankIndex, downBank, bank, experts, layout, param->inputMode(),
                                           param->routeWeight(), param->routeEps(), param->routeScale());
}
} // namespace
#endif // MNN_EXPERT_STREAMING

class MetalIndexedLinear : public MetalExecution {
    enum Kernel {
        Gemv,
        PackedGemv,
        Clear,
        Histogram,
        Prefix,
        Scatter,
        GroupedSimd,
        GroupedTensor,
        WeightedGemv,
        WeightedReduce,
        Route,
        ZeroY,
        PermuteA,
        KernelCount
    };

public:
    MetalIndexedLinear(Backend* backend, std::shared_ptr<IndexedLinearResource> resource, int inputMode,
                       bool fuseSwiGLU, int routeWeight, float routeEps, float routeScale)
        : MetalExecution(backend), mResource(std::move(resource)), mInputMode(inputMode), mFuseSwiGLU(fuseSwiGLU),
          mRouteWeight(routeWeight), mRouteEps(routeEps), mRouteScale(routeScale) {}

    bool onClone(Backend* backend, const Op* op, Execution** dst) override {
        if (!dst)
            return true;
        if (!backend || backend->type() != MNN_FORWARD_METAL ||
            static_cast<MetalBackend*>(backend)->useFp16InsteadFp32() != mResource->fp16)
            return false;
        int experts, inputChannels, outputChannels;
        if (!IndexedLinearCommon::dimensions(op, experts, inputChannels, outputChannels) ||
            experts != mResource->experts || inputChannels != mResource->inputChannels ||
            outputChannels != mResource->outputChannels ||
            op->main_as_IndexedLinearParam()->inputMode() != mInputMode ||
            (op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU) != mFuseSwiGLU)
            return false;
        if (op->main_as_IndexedLinearParam()->routeWeight() != mRouteWeight ||
            op->main_as_IndexedLinearParam()->routeEps() != mRouteEps ||
            op->main_as_IndexedLinearParam()->routeScale() != mRouteScale)
            return false;
        auto context = (__bridge MNNMetalContext*)static_cast<MetalBackend*>(backend)->context();
        if (MetalBackend::getBuffer(mResource->weight.get()).first.device != context.device)
            return false;
        *dst = new MetalIndexedLinear(backend, mResource, mInputMode, mFuseSwiGLU, mRouteWeight, mRouteEps,
                                      mRouteScale);
        MNN_METAL_PROFILE_REGISTER_CLONE(backend, op, *dst);
        return true;
    }

    ErrorCode onResize(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        if (mRouteWeight) {
            return onResizeRouteWeight(inputs, outputs);
        }
        int tokens = 0, topK = 0;
        auto shapeCode = checkIndexedLinearShape(inputs, outputs, mResource->experts, mResource->inputChannels,
                                                 mResource->outputChannels, mInputMode, mFuseSwiGLU, mRouteWeight,
                                                 tokens, topK);
        if (shapeCode != NO_ERROR) {
            return shapeCode;
        }
        mRoutes = tokens * topK;
        auto xDes = TensorUtils::getDescribe(inputs[0]);
        auto backend = static_cast<MetalBackend*>(this->backend());
        mGrouped = tokens > 1;
        auto code = preparePipelines();
        if (code != NO_ERROR) return code;
        if (nil == mParams) {
            mParams = backend->getConstBuffer(sizeof(IndexedLinearParams));
            if (nil == mParams) {
                return OUT_OF_MEMORY;
            }
        }
        const IndexedLinearParams params = {{
            mResource->inputChannels, mResource->outputChannels, mResource->experts,     topK, mRoutes, mInputMode,
            mResource->blockSize,     mResource->blockCount,     mResource->weightStride, tokens,
            xDes->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 ? 1 : 0}, 0.0f, 0.0f};
        ::memcpy(mParams.contents, &params, sizeof(params));
        if (mGrouped) {
            const size_t sizes[] = {static_cast<size_t>(mResource->experts), static_cast<size_t>(mRoutes),
                                    static_cast<size_t>(mResource->experts) + 1,
                                    static_cast<size_t>(mResource->experts) + 1, static_cast<size_t>(mRoutes)};
            std::shared_ptr<Tensor> work[5];
            std::shared_ptr<Tensor> aPerm;
            std::vector<std::shared_ptr<Tensor>> staged;
            auto fail = [&]() {
                for (auto& t : staged) {
                    backend->onReleaseBuffer(t.get(), Backend::DYNAMIC);
                }
                return OUT_OF_MEMORY;
            };
            for (int i = 0; i < 5; ++i) {
                work[i] = allocIndexedBytes(backend, sizes[i] * sizeof(int), Backend::DYNAMIC);
                if (!work[i]) return fail();
                staged.push_back(work[i]);
            }
            if (mAdev) {
                aPerm = allocIndexedBytes(backend, (int64_t)mRoutes * mResource->inputChannels *
                                                        (mResource->fp16 ? 2 : 4),
                                           Backend::DYNAMIC);
                if (!aPerm) return fail();
                staged.push_back(aPerm);
            }
            for (auto& t : staged) {
                backend->onReleaseBuffer(t.get(), Backend::DYNAMIC);
            }
            for (int i = 0; i < 5; ++i) {
                mWork[i] = std::move(work[i]);
            }
            mAPerm = std::move(aPerm);
        } else {
            for (auto& work : mWork) {
                work.reset();
            }
            mAPerm.reset();
        }
        // Resizing changes the parameter buffer and workspace captured by encode replay.
        mReplayEvents.clear();
        mReplayState = 0;
        mReplayStable = 0;
        return NO_ERROR;
    }

    ErrorCode onResizeRouteWeight(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
        int tokens = 0, topK = 0;
        auto shapeCode = checkIndexedLinearShape(inputs, outputs, mResource->experts, mResource->inputChannels,
                                                 mResource->outputChannels, mInputMode, mFuseSwiGLU, mRouteWeight,
                                                 tokens, topK);
        if (shapeCode != NO_ERROR) {
            return shapeCode;
        }
        mRoutes = tokens * topK;
        auto backend = static_cast<MetalBackend*>(this->backend());
        mGrouped = tokens > 1;
        auto code = preparePipelines();
        if (code != NO_ERROR) return code;
        if (nil == mParams) {
            mParams = backend->getConstBuffer(sizeof(IndexedLinearParams));
            if (nil == mParams) {
                return OUT_OF_MEMORY;
            }
        }
        const IndexedLinearParams params = {{
            mResource->inputChannels, mResource->outputChannels, mResource->experts, topK, mRoutes, mInputMode,
            mResource->blockSize, mResource->blockCount, mResource->weightStride, tokens, 0}, mRouteEps, mRouteScale};
        ::memcpy(mParams.contents, &params, sizeof(params));
        if (mGrouped) {
            const size_t sizes[] = {static_cast<size_t>(mResource->experts), static_cast<size_t>(mRoutes),
                                    static_cast<size_t>(mResource->experts) + 1,
                                    static_cast<size_t>(mResource->experts) + 1, static_cast<size_t>(mRoutes)};
            std::shared_ptr<Tensor> work[5];
            std::shared_ptr<Tensor> routeTmp;
            std::shared_ptr<Tensor> aPerm;
            std::vector<std::shared_ptr<Tensor>> staged;
            auto fail = [&]() {
                for (auto& t : staged) {
                    backend->onReleaseBuffer(t.get(), Backend::DYNAMIC);
                }
                return OUT_OF_MEMORY;
            };
            for (int i = 0; i < 5; ++i) {
                work[i] = allocIndexedBytes(backend, sizes[i] * sizeof(int), Backend::DYNAMIC);
                if (!work[i]) return fail();
                staged.push_back(work[i]);
            }
            if (!mAtomicRw) {
                routeTmp = allocIndexedBytes(backend, (int64_t)mRoutes * mResource->outputChannels *
                                                           (mResource->fp16 ? 2 : 4),
                                              Backend::DYNAMIC);
                if (!routeTmp) return fail();
                staged.push_back(routeTmp);
            }
            if (mAdev) {
                aPerm = allocIndexedBytes(backend, (int64_t)mRoutes * mResource->inputChannels *
                                                        (mResource->fp16 ? 2 : 4),
                                           Backend::DYNAMIC);
                if (!aPerm) return fail();
                staged.push_back(aPerm);
            }
            for (auto& t : staged) {
                backend->onReleaseBuffer(t.get(), Backend::DYNAMIC);
            }
            for (int i = 0; i < 5; ++i) {
                mWork[i] = std::move(work[i]);
            }
            mRouteTmp = std::move(routeTmp);
            mAPerm = std::move(aPerm);
        } else {
            for (auto& work : mWork) {
                work.reset();
            }
            mRouteTmp.reset();
            mAPerm.reset();
        }
        mReplayEvents.clear();
        mReplayState = 0;
        mReplayStable = 0;
        return NO_ERROR;
    }

    void onEncodeRouteWeight(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                             id<MTLComputeCommandEncoder> encoder) {
        const int tokens = inputs[1]->length(0);
        const int resultChannels = mResource->outputChannels;
        if (!mGrouped) {
            [encoder setComputePipelineState:mPipelines[mDecodeKernel]];
            MetalBackend::setTensor(inputs[0], encoder, 0);
            MetalBackend::setTensor(inputs[1], encoder, 1);
            MetalBackend::setTensor(outputs[0], encoder, 2);
            [encoder setBuffer:mParams offset:0 atIndex:3];
            MetalBackend::setTensor(mResource->weight.get(), encoder, 4);
            MetalBackend::setTensor(mResource->scale.get(), encoder, 5);
            MetalBackend::setTensor(mResource->bias.get(), encoder, 6);
            MetalBackend::setTensor(inputs[2], encoder, 7);
            [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(UP_DIV(resultChannels, 4), 2), tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (mAtomicRw) {
            [encoder setComputePipelineState:mPipelines[ZeroY]];
            MetalBackend::setTensor(outputs[0], encoder, 0);
            [encoder setBuffer:mParams offset:0 atIndex:1];
            [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(tokens * resultChannels / 2, 128), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        encodeRouting(inputs, mAtomicRw ? outputs[0] : mRouteTmp.get(), encoder);
        if (mAdev) {
            encodePermuteA(inputs, encoder);
        }
        [encoder setComputePipelineState:mPipelines[mGroupedKernel]];
        MetalBackend::setTensor(mAdev ? mAPerm.get() : inputs[0], encoder, 0);
        MetalBackend::setTensor(mAtomicRw ? outputs[0] : mRouteTmp.get(), encoder, 1);
        [encoder setBuffer:mParams offset:0 atIndex:2];
        MetalBackend::setTensor(mResource->weight.get(), encoder, 3);
        MetalBackend::setTensor(mResource->scale.get(), encoder, 4);
        MetalBackend::setTensor(mResource->bias.get(), encoder, 5);
        MetalBackend::setTensor(mWork[2].get(), encoder, 6);
        MetalBackend::setTensor(mWork[3].get(), encoder, 7);
        MetalBackend::setTensor(mWork[4].get(), encoder, 8);
        if (mAtomicRw) {
            MetalBackend::setTensor(inputs[2], encoder, 9);
            MetalBackend::setTensor(inputs[1], encoder, 10);
        }
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mResource->outputChannels, mTileN),
                                                  UP_DIV(mRoutes, mTileM) + mResource->experts, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (!mAtomicRw) {
            [encoder setComputePipelineState:mPipelines[WeightedReduce]];
            MetalBackend::setTensor(mRouteTmp.get(), encoder, 0);
            MetalBackend::setTensor(inputs[2], encoder, 1);
            MetalBackend::setTensor(outputs[0], encoder, 2);
            [encoder setBuffer:mParams offset:0 atIndex:3];
            MetalBackend::setTensor(inputs[1], encoder, 4);
            [encoder dispatchThreadgroups:weightedReduceGrid(mResource->outputChannels, tokens)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encodeRouting(const std::vector<Tensor*>& inputs, Tensor* zeroFill,
                       id<MTLComputeCommandEncoder> encoder) {
        if (mFusedRoute) {
            [encoder setComputePipelineState:mPipelines[Route]];
            MetalBackend::setTensor(inputs[1], encoder, 0);
            MetalBackend::setTensor(mWork[1].get(), encoder, 1);
            MetalBackend::setTensor(mWork[2].get(), encoder, 2);
            MetalBackend::setTensor(mWork[3].get(), encoder, 3);
            MetalBackend::setTensor(mWork[4].get(), encoder, 4);
            MetalBackend::setTensor(zeroFill, encoder, 5);
            [encoder setBuffer:mParams offset:0 atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            return;
        }
        [encoder setComputePipelineState:mPipelines[Clear]];
        MetalBackend::setTensor(mWork[0].get(), encoder, 0);
        [encoder setBuffer:mParams offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mResource->experts, 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder setComputePipelineState:mPipelines[Histogram]];
        MetalBackend::setTensor(inputs[1], encoder, 0);
        MetalBackend::setTensor(mWork[0].get(), encoder, 1);
        MetalBackend::setTensor(mWork[1].get(), encoder, 2);
        [encoder setBuffer:mParams offset:0 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mRoutes, 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder setComputePipelineState:mPipelines[Prefix]];
        MetalBackend::setTensor(mWork[0].get(), encoder, 0);
        MetalBackend::setTensor(mWork[2].get(), encoder, 1);
        MetalBackend::setTensor(mWork[3].get(), encoder, 2);
        [encoder setBuffer:mParams offset:0 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder setComputePipelineState:mPipelines[Scatter]];
        MetalBackend::setTensor(inputs[1], encoder, 0);
        MetalBackend::setTensor(mWork[1].get(), encoder, 1);
        MetalBackend::setTensor(mWork[2].get(), encoder, 2);
        MetalBackend::setTensor(mWork[4].get(), encoder, 3);
        MetalBackend::setTensor(zeroFill, encoder, 4);
        [encoder setBuffer:mParams offset:0 atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mRoutes, 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encodePermuteA(const std::vector<Tensor*>& inputs, id<MTLComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:mPipelines[PermuteA]];
        MetalBackend::setTensor(inputs[0], encoder, 0);
        MetalBackend::setTensor(mWork[4].get(), encoder, 1);
        MetalBackend::setTensor(mAPerm.get(), encoder, 2);
        [encoder setBuffer:mParams offset:0 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mRoutes, 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                  id<MTLComputeCommandEncoder> encoder) override {
        if (mRouteWeight) {
            onEncodeRouteWeight(inputs, outputs, encoder);
            return;
        }
        if (!mGrouped) {
            [encoder setComputePipelineState:mPipelines[mDecodeKernel]];
            MetalBackend::setTensor(inputs[0], encoder, 0);
            MetalBackend::setTensor(inputs[1], encoder, 1);
            MetalBackend::setTensor(outputs[0], encoder, 2);
            [encoder setBuffer:mParams offset:0 atIndex:3];
            MetalBackend::setTensor(mResource->weight.get(), encoder, 4);
            MetalBackend::setTensor(mResource->scale.get(), encoder, 5);
            MetalBackend::setTensor(mResource->bias.get(), encoder, 6);
            const int resultChannels = mResource->outputChannels / (mFuseSwiGLU ? 2 : 1);
            if (mResource->bits == 4 || mResource->bits == 8) {
                [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(UP_DIV(resultChannels, 4), 2), mRoutes, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(resultChannels, 16), mRoutes, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        encodeRouting(inputs, outputs[0], encoder);
        if (mAdev) {
            encodePermuteA(inputs, encoder);
        }
        [encoder setComputePipelineState:mPipelines[mGroupedKernel]];
        MetalBackend::setTensor(mAdev ? mAPerm.get() : inputs[0], encoder, 0);
        MetalBackend::setTensor(outputs[0], encoder, 1);
        [encoder setBuffer:mParams offset:0 atIndex:2];
        MetalBackend::setTensor(mResource->weight.get(), encoder, 3);
        MetalBackend::setTensor(mResource->scale.get(), encoder, 4);
        MetalBackend::setTensor(mResource->bias.get(), encoder, 5);
        MetalBackend::setTensor(mWork[2].get(), encoder, 6);
        MetalBackend::setTensor(mWork[3].get(), encoder, 7);
        MetalBackend::setTensor(mWork[4].get(), encoder, 8);
        [encoder dispatchThreadgroups:MTLSizeMake(UP_DIV(mResource->outputChannels, mTileN),
                                                  UP_DIV(mRoutes, mTileM) + mResource->experts, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

private:
    Kernel selectGroupedKernel() const {
        if ((mResource->bits != 4 && mResource->bits != 8) ||
            mResource->outputChannels < 64 || mRoutes < 4LL * mResource->experts) {
            return GroupedSimd;
        }
#ifdef MNN_METAL_INDEXED_TENSOR_AVAILABLE
        if (@available(macOS 26.0, iOS 26.0, *)) {
            auto backend = static_cast<MetalBackend*>(this->backend());
            auto runtime = static_cast<MetalRuntime*>(backend->getRuntime());
            const auto& gpu = runtime->gpuInfo();
            if (gpu.gen >= 16) {
                return GroupedTensor;
            }
        }
#endif
        return GroupedSimd;
    }

    bool vecStageEnabled() const {
        return (mResource->inputChannels % 4) == 0 &&
               mResource->blockSize >= 16 &&
               (64 % mResource->blockSize == 0 || mResource->blockSize % 64 == 0);
    }

    void pickTileM() {
        int tileM = 16;
        if (mGroupedKernel == GroupedTensor && vecStageEnabled()) {
            const int avgRows = mRoutes / mResource->experts;
            const int m32Floor = mResource->experts >= 128 ? 8 : 24;
            tileM = avgRows >= 48 ? 64 : (avgRows >= m32Floor ? 32 : 16);
        }
        if (tileM != mTileM) {
            mTileM = tileM;
            mPipelines[Prefix] = nil;
            mPipelines[Route] = nil;
            mPipelines[GroupedTensor] = nil;
            mPipelines[GroupedSimd] = nil;
        }
    }

    bool createPipeline(Kernel kernel) {
        if (nil != mPipelines[kernel]) return true;
        static const char* const names[] = {
            "indexed_linear_gemv", "indexed_linear_gemv_packed",
            "indexed_linear_clear", "indexed_linear_histogram", "indexed_linear_prefix",
            "indexed_linear_scatter", "indexed_linear_grouped_simd", "indexed_linear_grouped_tensor",
            "indexed_linear_gemv_rw", "indexed_linear_rw_reduce",
            "indexed_linear_route", "indexed_linear_zero_y", "indexed_linear_permute_a"
        };
        static_assert(sizeof(names) / sizeof(names[0]) == KernelCount, "Missing IndexedLinear kernel name");
        auto backend = static_cast<MetalBackend*>(this->backend());
        auto runtime = static_cast<MetalRuntime*>(backend->getRuntime());
        auto context = (__bridge MNNMetalContext*)backend->context();
        const bool useSimdGroupMatrix = runtime->supportSimdGroupMatrix();
        const bool rawWeights = (mRouteWeight == 2 || mRouteWeight == 3) &&
                                (kernel == WeightedGemv || kernel == WeightedReduce ||
                                 kernel == Route || kernel == GroupedTensor);
        const bool vecStage = vecStageEnabled();
        if (kernel == GroupedTensor && vecStage && !mResource->fp16 && !mAdev) {
            // The FP32 vector kernel stages A, B and one float2 per 16 weights.
            // Check before compilation so the existing SIMD fallback can handle 32 KiB devices.
            const size_t tileK = 64;
            const size_t bytes = tileK * (mTileM + mTileN) * sizeof(float) +
                                 (tileK / 16) * mTileN * 2 * sizeof(float);
            if (bytes > context.device.maxThreadgroupMemoryLength) {
                return false;
            }
        }
        std::vector<std::string> keys{names[kernel], mResource->fp16 ? "half" : "float",
                                      std::to_string(mResource->bits), useSimdGroupMatrix ? "matrix" : "scalar",
                                      mFuseSwiGLU ? "swiglu" : "linear", vecStage ? "vec64" : "scalar32",
                                      "m" + std::to_string(mTileM), "n" + std::to_string(mTileN),
                                      "e" + std::to_string(mResource->experts)};
        if (rawWeights) keys.emplace_back("raw");
        if (mRouteWeight == 3) keys.emplace_back("logit");
        if (mAtomicRw) keys.emplace_back("rwat");
        if (mAdev) keys.emplace_back("adev");
        auto pipeline = runtime->findPipeline(keys);
        if (nil == pipeline) {
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            NSMutableDictionary* macros = [@{
                @"ftype" : mResource->fp16 ? @"half" : @"float",
                @"ftype4" : mResource->fp16 ? @"half4" : @"float4",
                @"WEIGHT_BITS" : @(mResource->bits), @"USE_SIMDGROUP_MATRIX" : @(useSimdGroupMatrix ? 1 : 0),
                @"FUSE_SILU_MUL" : @(mFuseSwiGLU ? 1 : 0), @"RW_RAW" : @(rawWeights ? 1 : 0),
                @"RW_LOGIT" : @(mRouteWeight == 3 && rawWeights ? 1 : 0),
                @"IDX_VEC" : @(vecStage ? 1 : 0), @"IDX_M" : @(mTileM), @"IDX_N" : @(mTileN),
                @"IDX_E" : @(mResource->experts), @"RW_ATOMIC" : @(mAtomicRw ? 1 : 0),
                @"IDX_ADEV" : @(mAdev ? 1 : 0)
            } mutableCopy];
            options.preprocessorMacros = macros;
            NSString* source = @(gIndexedLinear());
            if (kernel == GroupedTensor) {
#ifdef MNN_METAL_INDEXED_TENSOR_AVAILABLE
                if (@available(macOS 26.0, iOS 26.0, *)) {
                    options.languageVersion = MTLLanguageVersion4_0;
                    source = [source stringByAppendingString:@(gIndexedLinearTensor())];
                } else {
                    return false;
                }
#else
                return false;
#endif
            }
            pipeline = [context pipelineWithSourceOption:source name:@(names[kernel]) options:options];
            if (nil == pipeline) return false;
            if (MetalEnv::get().pipelineInfo) {
                MNN_PRINT("[PipelineInfo] %s maxThreads=%lu execWidth=%lu smem=%lu macros=%s\n", names[kernel],
                          (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                          (unsigned long)pipeline.threadExecutionWidth,
                          (unsigned long)pipeline.staticThreadgroupMemoryLength,
                          options.preprocessorMacros.description.UTF8String);
            }
        }
        const NSUInteger threads = kernel == Prefix ? 1 :
                                   (kernel == Route ? 1024 :
                                    (kernel == PackedGemv || kernel == WeightedGemv ? 64 : 128));
        if (pipeline.maxTotalThreadsPerThreadgroup < threads ||
            pipeline.staticThreadgroupMemoryLength > context.device.maxThreadgroupMemoryLength) {
            return false;
        }
        runtime->insertPipeline(keys, pipeline);
        mPipelines[kernel] = pipeline;
        return true;
    }

    ErrorCode preparePipelines() {
        if (!mGrouped) {
            const bool packed = mResource->bits == 4 || mResource->bits == 8;
            mDecodeKernel = mRouteWeight ? WeightedGemv : (packed ? PackedGemv : Gemv);
            return createPipeline(mDecodeKernel) ? NO_ERROR : NOT_SUPPORT;
        }
        mGroupedKernel = selectGroupedKernel();
        pickTileM();
        mAtomicRw = mRouteWeight != 0 && mGroupedKernel == GroupedTensor &&
                    mResource->fp16 && !mFuseSwiGLU;
        mAdev = mGroupedKernel == GroupedTensor && vecStageEnabled() &&
                (mResource->bits == 4 || mResource->bits == 8) && !mFuseSwiGLU;
        if (!createPipeline(mGroupedKernel)) {
            if (mGroupedKernel != GroupedTensor) return NOT_SUPPORT;
            MNN_PRINT("Metal IndexedLinear Tensor pipeline unavailable; selecting grouped SIMD.\n");
            mGroupedKernel = GroupedSimd;
            mAtomicRw = false;
            mAdev = false;
            pickTileM();
            if (!createPipeline(mGroupedKernel)) return NOT_SUPPORT;
        }
        if (mAdev && !createPipeline(PermuteA)) {
            mAdev = false;
            mPipelines[mGroupedKernel] = nil;
            if (!createPipeline(mGroupedKernel)) return NOT_SUPPORT;
        }
        mFusedRoute = createPipeline(Route);
        if (!mFusedRoute && mAtomicRw) {
            mAtomicRw = false;
            mPipelines[mGroupedKernel] = nil;
            if (!createPipeline(mGroupedKernel)) return NOT_SUPPORT;
        }
        if (mFusedRoute) {
            if (mAtomicRw && !createPipeline(ZeroY)) return NOT_SUPPORT;
        } else {
            for (auto kernel : {Clear, Histogram, Prefix, Scatter}) {
                if (!createPipeline(kernel)) return NOT_SUPPORT;
            }
        }
        if (mRouteWeight && !mAtomicRw && !createPipeline(WeightedReduce)) return NOT_SUPPORT;
        return NO_ERROR;
    }

    std::shared_ptr<IndexedLinearResource> mResource;
    std::shared_ptr<Tensor> mWork[5]; // counts, local ranks, offsets, tile offsets, sorted routes.
    std::shared_ptr<Tensor> mRouteTmp;
    std::shared_ptr<Tensor> mAPerm;
    bool mAdev = false;
    id<MTLComputePipelineState> mPipelines[KernelCount] = {};
    Kernel mDecodeKernel = Gemv;
    Kernel mGroupedKernel = GroupedSimd;
    int mTileM = 16;
    int mTileN = 64;
    bool mFusedRoute = true;
    bool mAtomicRw = false;
    id<MTLBuffer> mParams = nil;
    int mInputMode = 0;
    bool mFuseSwiGLU = false;
    int mRouteWeight = 0;
    float mRouteEps = 0.0f;
    float mRouteScale = 1.0f;
    int mRoutes = 0;
    bool mGrouped = false;
};

class MetalIndexedLinearCreator : public MetalBackend::Creator {
public:
    Execution* onCreate(const std::vector<Tensor*>& inputs, const Op* op, Backend* backend,
                        const std::vector<Tensor*>& outputs) const override {
        auto metal = static_cast<MetalBackend*>(backend);
#ifdef MNN_EXPERT_STREAMING
        if (auto* policy = WeightStreamingPolicy::fromBackend(metal)) {
            return createStreaming(op, metal, policy);
        }
#endif
        if (!metal->runtime()->supportSimdGroupReduce())
            return nullptr;
        auto resource = loadIndexedResource(op, metal);
        if (!resource)
            return nullptr;
        return new MetalIndexedLinear(backend, resource, op->main_as_IndexedLinearParam()->inputMode(),
                                      (op->main_as_IndexedLinearParam()->fusedActivation() == UnaryOpOperation_SILU),
                                      op->main_as_IndexedLinearParam()->routeWeight(),
                                      op->main_as_IndexedLinearParam()->routeEps(),
                                      op->main_as_IndexedLinearParam()->routeScale());
    }
};
REGISTER_METAL_OP_TRANSFORMER_CREATOR(MetalIndexedLinearCreator, OpType_IndexedLinear);
} // namespace MNN
#endif

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
