//
//  MetalRoutePrefetch.hpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//
//  Predictive MoE expert prefetch: a shadow router on h_{L}_in runs before Layer L's qkv_fused
//  and signals mid-command-buffer, so gate_up preadv overlaps Layer L attention on the GPU.
//

#ifndef MetalRoutePrefetch_hpp
#define MetalRoutePrefetch_hpp

#import "MetalBackend.hpp"
#if MNN_METAL_ENABLED && defined(MNN_EXPERT_STREAMING)

#include "core/IndexedLinearCommon.hpp"
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <vector>

namespace MNN {

constexpr int kMaxSupportedLayers = 1024;

inline int metalPrefetchParseLayer(const char* name) {
    if (!name) {
        return -1;
    }
    const char* p = std::strstr(name, "/layers.");
    if (p) {
        p += 8;
    } else {
        p = std::strstr(name, "/blocks.");
        if (!p) {
            return -1;
        }
        p += 8;
    }
    if (*p < '0' || *p > '9') {
        return -1;
    }
    int layer = 0;
    while (*p >= '0' && *p <= '9') {
        layer = layer * 10 + (*p - '0');
        if (layer >= kMaxSupportedLayers) {
            return -1;
        }
        ++p;
    }
    return (*p == '/' || *p == '.') ? layer : -1;
}

struct MetalRoutePrefetchHub {
    struct WaitState {
        std::mutex mutex;
        std::condition_variable cv;
        uint64_t notifiedVal = 0;
    };
    struct Layer {
        int hiddenDim = 0;
        int numExperts = 0;
        int topK = 0;

        // Post-attention AddRMSNorm (2-input -> 2-output)
        id<MTLComputePipelineState> lnPipe = nil;
        id<MTLBuffer> lnShape = nil;
        id<MTLBuffer> lnGamma = nil;
        NSUInteger lnGammaOff = 0;
        id<MTLBuffer> lnBeta = nil;
        NSUInteger lnBetaOff = 0;
        MTLSize lnGrid = {};
        MTLSize lnThreads = {};

        // Router GEMV (hidden -> numExperts, area == 1)
        id<MTLComputePipelineState> routerPipe = nil;
        id<MTLBuffer> routerConst = nil;
        id<MTLBuffer> routerWeight = nil;
        NSUInteger routerWeightOff = 0;
        id<MTLBuffer> routerBias = nil;
        NSUInteger routerBiasOff = 0;
        id<MTLBuffer> routerScale = nil;
        NSUInteger routerScaleOff = 0;
        MTLSize routerGrid = {};
        MTLSize routerThreads = {};

        // Small-row simd TopKV2 (numExperts -> topK, numRows == 1)
        id<MTLComputePipelineState> topkPipe = nil;
        id<MTLBuffer> topkParam = nil;
        MTLSize topkGrid = {};
        MTLSize topkThreads = {};

        bool ready() const {
            return lnPipe != nil && routerPipe != nil && topkPipe != nil;
        }
    };

    std::vector<Layer> layers;

    id<MTLBuffer> predSumBuf = nil;
    id<MTLBuffer> predNormBuf = nil;
    id<MTLBuffer> predLogitsBuf = nil;
    id<MTLBuffer> predValsBuf = nil;
    id<MTLBuffer> predIdsBuf = nil;

    id<MTLSharedEvent> sharedEvent = nil;
    MTLSharedEventListener* listener = nil;

    std::shared_ptr<WaitState> waitState = std::make_shared<WaitState>();
    uint64_t nextSignalVal = 1;

    id<MTLCommandBuffer> signalCommand = nil;
    int pendingLayer = -1;
    uint64_t pendingSignal = 0;

    Layer* ensureEntry(int layer) {
        if (layer < 0 || layer >= kMaxSupportedLayers) {
            return nullptr;
        }
        if (layer >= (int)layers.size()) {
            layers.resize((size_t)layer + 1);
        }
        return &layers[layer];
    }

    Layer* findEntry(int layer) {
        return (layer >= 0 && layer < (int)layers.size()) ? &layers[layer] : nullptr;
    }

    Layer* matchHidden(int layer, int hiddenDim) {
        auto* entry = findEntry(layer);
        return entry && hiddenDim > 0 && entry->hiddenDim == hiddenDim ? entry : nullptr;
    }

    Layer* matchRouter(int layer, int inDim, int outDim) {
        auto* entry = matchHidden(layer, inDim);
        return entry && outDim > 0 && entry->numExperts == outDim ? entry : nullptr;
    }

    Layer* matchTopK(int layer, int rowSize, int k) {
        auto* entry = findEntry(layer);
        return entry && entry->numExperts == rowSize && k > 0 && k <= rowSize ? entry : nullptr;
    }

    bool ensureResources(id<MTLDevice> device, size_t hiddenBytes, size_t logitsBytes, size_t topkBytes) {
        const size_t needHidden = std::max<size_t>(2048 * 4, hiddenBytes);
        const size_t needLogits = std::max<size_t>(256 * 4, logitsBytes);
        const size_t needTopK = std::max<size_t>(64, (topkBytes + 63) & ~size_t(63));
        if (@available(iOS 12.0, macOS 10.14, *)) {
            // Retry each missing or undersized resource independently after a partial allocation.
            auto ensure = [device](__strong id<MTLBuffer>& buffer, size_t bytes, MTLResourceOptions options) {
                if (buffer == nil || buffer.length < bytes) {
                    buffer = [device newBufferWithLength:bytes options:options];
                }
                return buffer != nil;
            };
            if (!ensure(predSumBuf, needHidden, MTLResourceStorageModePrivate) ||
                !ensure(predNormBuf, needHidden, MTLResourceStorageModePrivate) ||
                !ensure(predLogitsBuf, needLogits, MTLResourceStorageModePrivate) ||
                !ensure(predValsBuf, needTopK, MTLResourceStorageModePrivate) ||
                !ensure(predIdsBuf, needTopK, MTLResourceStorageModeShared)) {
                return false;
            }
            if (sharedEvent == nil) {
                sharedEvent = [device newSharedEvent];
            }
            if (listener == nil) {
                auto eventQueue = dispatch_queue_create("com.mnn.metal.route_prefetch",
                    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
                if (eventQueue == nil) {
                    return false;
                }
                listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eventQueue];
            }
            return sharedEvent != nil && listener != nil;
        }
        return false;
    }

    bool canPrefetchLayer(const MetalBackend* backend, int layer) {
        const auto* policy = backend ? WeightStreamingPolicy::fromBackend(backend) : nullptr;
        if (!policy) {
            return false;
        }
        const auto& cfg = policy->config;
        if (cfg.prefetchTopK <= 0 || layer < cfg.prefetchMinLayer) {
            return false;
        }
        const auto* entry = findEntry(layer);
        return entry != nullptr && entry->topK > 0 && entry->ready();
    }

    bool encodeShadowAndSignal(MetalBackend* backend, int layer, const Tensor* resIn0, const Tensor* resIn1) {
        if (!canPrefetchLayer(backend, layer) || resIn0 == nullptr || resIn1 == nullptr) {
            return false;
        }
        const auto& entry = layers[layer];
        const size_t hiddenBytes = std::max(static_cast<size_t>(resIn0->elementSize()) * sizeof(float),
                                            static_cast<size_t>(entry.hiddenDim) * sizeof(float));
        const size_t logitsBytes = static_cast<size_t>(entry.numExperts) * sizeof(float);
        const size_t topkBytes = static_cast<size_t>(entry.topK) * sizeof(float);
        if (!ensureResources(backend->queue().device, hiddenBytes, logitsBytes, topkBytes)) {
            return false;
        }
        if (@available(iOS 12.0, macOS 10.14, *)) {
            auto encoder = backend->encoder_for_net();

            [encoder setComputePipelineState:entry.lnPipe];
            MetalBackend::setTensor(resIn0, encoder, 0);
            MetalBackend::setTensor(resIn1, encoder, 1);
            [encoder setBuffer:predSumBuf offset:0 atIndex:2];
            [encoder setBuffer:predNormBuf offset:0 atIndex:3];
            [encoder setBuffer:entry.lnShape offset:0 atIndex:4];
            [encoder setBuffer:entry.lnGamma offset:entry.lnGammaOff atIndex:5];
            [encoder setBuffer:entry.lnBeta offset:entry.lnBetaOff atIndex:6];
            [encoder dispatchThreadgroups:entry.lnGrid threadsPerThreadgroup:entry.lnThreads];

            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:entry.routerPipe];
            [encoder setBuffer:predNormBuf offset:0 atIndex:0];
            [encoder setBuffer:predLogitsBuf offset:0 atIndex:1];
            [encoder setBuffer:entry.routerConst offset:0 atIndex:2];
            [encoder setBuffer:entry.routerWeight offset:entry.routerWeightOff atIndex:3];
            [encoder setBuffer:entry.routerBias offset:entry.routerBiasOff atIndex:4];
            [encoder setBuffer:entry.routerScale offset:entry.routerScaleOff atIndex:5];
            [encoder dispatchThreadgroups:entry.routerGrid threadsPerThreadgroup:entry.routerThreads];

            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:entry.topkPipe];
            [encoder setBuffer:predValsBuf offset:0 atIndex:0];
            [encoder setBuffer:predIdsBuf offset:0 atIndex:1];
            [encoder setBuffer:predLogitsBuf offset:0 atIndex:2];
            [encoder setBuffer:entry.topkParam offset:0 atIndex:3];
            [encoder dispatchThreadgroups:entry.topkGrid threadsPerThreadgroup:entry.topkThreads];

            // Signals without committing the command buffer.
            backend->flushEncoder();
            const uint64_t sigVal = nextSignalVal++;
            std::shared_ptr<WaitState> state = waitState;
            [sharedEvent notifyListener:listener atValue:sigVal block:^(id<MTLSharedEvent> ev, uint64_t val) {
                {
                    std::lock_guard<std::mutex> lk(state->mutex);
                    if (val > state->notifiedVal) {
                        state->notifiedVal = val;
                    }
                }
                state->cv.notify_one();
            }];
            signalCommand = backend->getCommandBufferForBufferCopy();
            [signalCommand encodeSignalEvent:sharedEvent value:sigVal];
            pendingLayer = layer;
            pendingSignal = sigVal;
            return true;
        }
        return false;
    }

    bool hasPending(int layer) const {
        return pendingLayer == layer && pendingSignal > 0 && predIdsBuf != nil;
    }

    void clearPending() {
        signalCommand = nil;
        pendingLayer = -1;
        pendingSignal = 0;
    }

    bool waitPending() {
        auto cmd = signalCommand;
        const uint64_t target = pendingSignal;
        clearPending();
        if (target == 0 || sharedEvent == nil || !cmd || cmd.status < MTLCommandBufferStatusCommitted) {
            return false;
        }
        if (@available(iOS 12.0, macOS 10.14, *)) {
            if (sharedEvent.signaledValue >= target) {
                return true;
            }
            std::unique_lock<std::mutex> lk(waitState->mutex);
            while (waitState->notifiedVal < target) {
                if (sharedEvent.signaledValue >= target) {
                    return true;
                }
                if (cmd.status >= MTLCommandBufferStatusCompleted) {
                    return sharedEvent.signaledValue >= target;
                }
                waitState->cv.wait_for(lk, std::chrono::milliseconds(2), [&]() { return waitState->notifiedVal >= target; });
            }
            return true;
        }
        return false;
    }
};

} // namespace MNN

#endif // MNN_METAL_ENABLED && MNN_EXPERT_STREAMING
#endif /* MetalRoutePrefetch_hpp */
