//
//  MetalExpertWeightCache.hpp
//  MNN
//
//  Created by MNN on 2026/11/26.
//  Copyright © 2018, Alibaba Group Holding Limited
//
//  Expert slots of one model domain; context is the backend's MNNMetalContext.

#ifndef MetalExpertWeightCache_hpp
#define MetalExpertWeightCache_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/IndexedLinearCommon.hpp"
#include "half.hpp"
#include <MNN/MNNDefine.h>
#include <climits>
#include <cstring>

namespace MNN {

struct IndexedLinearSlot {
    uint8_t* weight;
    float* scale; // outputChannels * blockCount pairs of [scale, offset]
    float* bias;
};

struct IndexedLinearPackedLayout {
    int inputChannels = 0;
    int outputChannels = 0;
    int bits = 0;
    int blockCount = 0;
    int blockSize = 0;
    int weightStride = 0;
    bool fp16 = false;
    bool fuseSwiGLU = false;

    int resultChannels() const { return fuseSwiGLU ? outputChannels / 2 : outputChannels; }
#ifdef MNN_EXPERT_STREAMING
    int64_t scaleBytes() const { return int64_t(outputChannels) * blockCount * 2 * sizeof(float); }
    int64_t biasBytes() const { return int64_t(outputChannels) * sizeof(float); }
#endif

    // Each field changes the bytes packIndexedLinearExpert produces, so records from layouts that
    // differ in any one of them must never be treated as interchangeable.
    bool sameAs(const IndexedLinearPackedLayout& other) const {
        return inputChannels == other.inputChannels && outputChannels == other.outputChannels && bits == other.bits &&
               blockCount == other.blockCount && blockSize == other.blockSize && weightStride == other.weightStride &&
               fp16 == other.fp16 && fuseSwiGLU == other.fuseSwiGLU;
    }

    static ErrorCode resolve(const ConvolutionCommon::Int8Common& weight, int inputChannels, int outputChannels,
                             bool fuseSwiGLU, bool fp16, IndexedLinearPackedLayout& layout) {
        if (weight.canUseInt2 || weight.canUseInt3) {
            return NOT_SUPPORT;
        }
        IndexedLinearPackedLayout result;
        result.inputChannels = inputChannels;
        result.outputChannels = outputChannels;
        result.fp16 = fp16;
        result.fuseSwiGLU = fuseSwiGLU;
        const size_t elements = static_cast<size_t>(inputChannels) * outputChannels;
        if (elements > INT_MAX) {
            return INVALID_VALUE;
        }
        result.bits = weight.weight.get() ? (weight.canUseInt4 ? 4 : 8) : 0;
        result.blockCount = 1;
        if (result.bits != 0) {
            const int divisor = outputChannels * (weight.asymmetric ? 2 : 1);
            if (weight.alphaSize <= 0 || weight.alphaSize % divisor) {
                return INVALID_VALUE;
            }
            result.blockCount = weight.alphaSize / divisor;
            if (inputChannels % result.blockCount) {
                return INVALID_VALUE;
            }
        } else if (!weight.weightFloat.get() || weight.weightFloat.size() < elements) {
            return INVALID_VALUE;
        }
        result.blockSize = inputChannels / result.blockCount;
        if (result.bits != 0 && result.blockSize % 4 != 0) {
            return INVALID_VALUE;
        }
        const int64_t stride = result.bits ? packedWeightBytes(inputChannels, result.resultChannels(), result.bits, fuseSwiGLU)
                                           : static_cast<int64_t>(elements) * (fp16 ? 2 : 4);
        if (stride > INT_MAX ||
            (result.bits != 0 && weight.weight.size() < (static_cast<int64_t>(elements) * result.bits + 7) / 8)) {
            return INVALID_VALUE;
        }
        result.weightStride = static_cast<int>(stride);
        layout = result;
        return NO_ERROR;
    }
    static int64_t packedWeightBytes(int inputChannels, int resultChannels, int bits, bool fuseSwiGLU) {
        return static_cast<int64_t>(bits == 4 ? 8 : 16) * ((resultChannels + 3) / 4) *
               ((static_cast<int64_t>(inputChannels) + 3) / 4) * (fuseSwiGLU ? 2 : 1);
    }
#ifdef MNN_EXPERT_STREAMING
    static ErrorCode resolve(const IndexedLinearCommon::ExpertBankSource& desc, const IndexedLinearCommon::BankLayout& bank,
                             bool fp16, IndexedLinearPackedLayout& layout) {
        IndexedLinearPackedLayout result;
        result.inputChannels = desc.inputChannels;
        result.outputChannels = desc.outputChannels;
        result.bits = bank.bits;
        result.blockCount = bank.blockCount;
        result.blockSize = bank.blockSize;
        result.fp16 = fp16;
        result.fuseSwiGLU = desc.fuseSwiGLU;
        const int64_t stride = packedWeightBytes(desc.inputChannels, result.resultChannels(), bank.bits, desc.fuseSwiGLU);
        if (stride <= 0 || stride > INT_MAX || result.scaleBytes() > INT_MAX) {
            return INVALID_VALUE;
        }
        result.weightStride = int(stride);
        layout = result;
        return NO_ERROR;
    }
#endif
};

inline void packIndexedWeights(uint8_t* dst, const uint8_t* src, const IndexedLinearPackedLayout& layout) {
    const int inputChannels = layout.inputChannels;
    const int bits = layout.bits;
    const bool fuseSwiGLU = layout.fuseSwiGLU;
    const int resultChannels = layout.resultChannels();
    const int streams = fuseSwiGLU ? 2 : 1;
    const int resultQuads = UP_DIV(resultChannels, 4);
    const int inputQuads = UP_DIV(inputChannels, 4);
    const int tileBytes = bits == 4 ? 8 : 16;
    for (int stream = 0; stream < streams; ++stream) {
        auto streamDst = dst + stream * resultQuads * inputQuads * tileBytes;
        for (int quad = 0; quad < resultQuads; ++quad) {
            for (int inputQuad = 0; inputQuad < inputQuads; ++inputQuad) {
                auto tile = streamDst + (quad * inputQuads + inputQuad) * tileBytes;
                ::memset(tile, 0, tileBytes);
                for (int row = 0; row < 4; ++row) {
                    const int resultChannel = quad * 4 + row;
                    if (resultChannel >= resultChannels) {
                        continue;
                    }
                    const int weightChannel = fuseSwiGLU ? resultChannel * 2 + stream : resultChannel;
                    for (int inner = 0; inner < 4; ++inner) {
                        const int inputChannel = inputQuad * 4 + inner;
                        if (inputChannel >= inputChannels) {
                            continue;
                        }
                        const int index = weightChannel * inputChannels + inputChannel;
                        if (bits == 4) {
                            const uint8_t packed = src[index / 2];
                            const uint8_t nibble = index & 1 ? (packed & 15) : (packed >> 4);
                            tile[row * 2 + inner / 2] |= nibble << (4 * (1 - inner % 2));
                        } else {
                            tile[row * 4 + inner] = src[index];
                        }
                    }
                }
            }
        }
    }
}

inline void packIndexedLinearExpert(const IndexedLinearSlot& slot, ConvolutionCommon::Int8Common& weight,
                                    const float* bias, const IndexedLinearPackedLayout& layout) {
    const size_t elements = static_cast<size_t>(layout.inputChannels) * layout.outputChannels;
    if (layout.bits != 0) {
        packIndexedWeights(slot.weight, reinterpret_cast<const uint8_t*>(weight.weight.get()), layout);
    } else if (layout.fp16) {
        // __FLT16_MANT_DIG__ describes _Float16, not __fp16 (e.g. on x86 GCC).
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
        auto half = reinterpret_cast<__fp16*>(slot.weight);
        for (size_t i = 0; i < elements; ++i) {
            half[i] = weight.weightFloat.get()[i];
        }
#else
        auto half = reinterpret_cast<half_float::half*>(slot.weight);
        for (size_t i = 0; i < elements; ++i) {
            half[i] = half_float::half(weight.weightFloat.get()[i]);
        }
#endif
    } else {
        ::memcpy(slot.weight, weight.weightFloat.get(), elements * sizeof(float));
    }
    const float* alpha = layout.bits != 0 ? weight.getAlphaFloat() : nullptr;
    for (int i = 0; i < layout.outputChannels * layout.blockCount; ++i) {
        slot.scale[2 * i] = layout.bits != 0 ? alpha[weight.asymmetric ? 2 * i + 1 : i] : 1.0f;
        slot.scale[2 * i + 1] = layout.bits != 0 && weight.asymmetric ? alpha[2 * i] : 0.0f;
    }
    ::memcpy(slot.bias, bias, layout.outputChannels * sizeof(float));
}

} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE

#if defined(MNN_EXPERT_STREAMING)

#include "core/ExpertScheduler.hpp"
#import <Metal/Metal.h>
#include <memory>
#include <string>
#include <vector>

namespace MNN {

struct ExpertStreamingConfig;

// One scheduler lease protects the workspace across clones. Gate/up can still be reading
// its worklist and batch slots while down prepares its own, so only those buffers are paired.
struct MetalExpertWorkspace {
    __strong id<MTLBuffer> reduceTmp = nil;
    __strong id<MTLBuffer> worklist[2] = {};
    __strong id<MTLBuffer> batchSlots[2] = {};
};

class MetalExpertWeightCache : private ExpertScheduler::SlotProvider {
public:
    // Bank records and scheduler reads borrow the same immutable file index.
    const std::unique_ptr<const ExpertWeightReader> reader;
    MetalExpertWorkspace workspace;
    struct SlotSpec {
        int weightBytes = 0;
        int scaleBytes = 0;
        int biasBytes = 0;
        bool fuseSwiGLU = false;
    };

    static std::shared_ptr<MetalExpertWeightCache> create(void* context, bool fp16, const SlotSpec& spec,
        const ExpertStreamingConfig& config, std::unique_ptr<ExpertWeightReader> reader, ErrorCode& status);

    ExpertScheduler::Lease acquireLease(int tokens) {
        // Keep the decode working set across short follow-up prompts.
        constexpr int kShrinkPrefillTokens = 128;
        if (tokens >= kShrinkPrefillTokens) {
            return scheduler.acquireLeaseBlocked(mPrefillLarge, mPrefillSmall);
        }
        return scheduler.acquireLeaseBlocked();
    }
    bool matches(void* context, bool fp16) const;
    struct Bank {
        const PackedBank* record;
        IndexedLinearPackedLayout layout;
        int downBank;
    };
    bool registerBank(const Bank& bank);
    int findBank(const std::string& name, IndexedLinearPackedLayout& layout, int& downBank) const;

    struct SlotLayout {
        void init(int64_t weightBytes, int64_t scaleBytes, int64_t biasBytes);
        size_t scaleOffset;
        size_t biasOffset;
        size_t bytes;
    };
    id<MTLBuffer> buffer(int slot) const {
        MNN_ASSERT(slot >= 0 && size_t(slot) < mBuffers.size());
        return mBuffers[slot];
    }
    const SlotLayout& slotLayout(int slot) const {
        return scheduler.isSmallSlot(slot) ? mSmallLayout : mLargeLayout;
    }

private:
    MetalExpertWeightCache(std::unique_ptr<ExpertWeightReader> source, int ioThreads)
        : reader(std::move(source)), scheduler(*reader, ioThreads) {}

    bool allocateSlot(int slot, ExpertScheduler::SlotStorage& storage) override;
    void releaseSlot(int slot) override { mBuffers[slot] = nil; }
    int mPrefillLarge = 0, mPrefillSmall = 0;
    id<MTLDevice> mDevice = nil;
    std::vector<id<MTLBuffer>> mBuffers;
    SlotLayout mLargeLayout;
    SlotLayout mSmallLayout;
    std::vector<Bank> mBanks;
    bool mFp16 = false;

public:
    // Keep last so IO workers stop before the slot buffers and workspace are released.
    ExpertScheduler scheduler;
};

class Tensor;
class MetalBackend;
class MetalIndexedLinearStreaming;

// Each backend builds its own routing plan. Gate and down share the order, but
// split it into waves independently because their slot capacities may differ.
struct ExpertLayerPlan {
    std::vector<int> routeIds, offsets, sorted, present;
    void groupRoutes(int experts);

    struct Wave {
        ExpertBatch demand;
        int routes;
        bool last;
    };
    Wave wave(int bank, size_t begin, size_t capacity) const;
};

// One per MetalBackend. Only the pending GPU work owns a lease between calls.
// Shared slot storage and GPU scratch remain exclusively protected by that lease.
class MetalExpertExecutor {
public:
    explicit MetalExpertExecutor(MetalBackend* backend) : mBackend(backend) {}
    ErrorCode execute(MetalIndexedLinearStreaming& op, const std::vector<Tensor*>& inputs,
                      const std::vector<Tensor*>& outputs);
    void flush(bool endOfRun = false);

private:
    struct Pending {
        std::shared_ptr<MetalExpertWeightCache> cache;
        uint64_t lease = 0;
        int downBank = -1;
        const Tensor* ids = nullptr;
        const void* idsBuf = nullptr;
        int idsOffset = 0;
        id<MTLCommandBuffer> cmd = nil;
        id<MTLCommandBuffer> gateCmd = nil;
        bool singleToken = false;
        // A reduction has no subsequent bank to consume its route IDs.
        bool isDownDefer() const { return downBank < 0; }
    };
    Pending mPending;
    MetalBackend* const mBackend;
    ExpertLayerPlan mPlan;
    std::vector<int> mPinned, mEntrySlot, mMissExperts;
    std::vector<id<MTLResource>> mBatchResources;

    bool ensure(__strong id<MTLBuffer>& buffer, size_t bytes);
    // A shadow prefetch may temporarily release the shared workspace while the blit runs.
    __strong id<MTLBuffer> mIdsStage = nil;
    bool stageIds(id<MTLCommandBuffer> command, const std::pair<id<MTLBuffer>, int>& source, size_t bytes);
    ErrorCode prepareRoutes(MetalIndexedLinearStreaming& op, uint64_t& lease, const Tensor* ids,
                            id<MTLCommandBuffer> deferred);
    ErrorCode encodePrefillWave(MetalIndexedLinearStreaming& op, uint64_t lease, const std::vector<Tensor*>& inputs,
                                const std::pair<id<MTLBuffer>, int>& staged, size_t begin, size_t batchSize);
    ErrorCode stream(MetalIndexedLinearStreaming& op, uint64_t& lease, const std::vector<Tensor*>& inputs,
                     const std::vector<Tensor*>& outputs, bool reusedHandoff, id<MTLCommandBuffer> deferred);
    bool join();
};

} // namespace MNN
#endif // MNN_EXPERT_STREAMING
#endif /* MetalExpertWeightCache_hpp */
