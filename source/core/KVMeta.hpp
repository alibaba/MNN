//
//  KVMeta.hpp
//  MNN
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef KVMeta_hpp
#define KVMeta_hpp

#include <memory>
#include <mutex>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>

namespace MNN {

struct KVMeta {
    KVMeta() = default;
    KVMeta(const KVMeta&) = delete;
    KVMeta& operator=(const KVMeta&) = delete;

    enum {
        NoChange,
        PendingWrite,
        PendingRead
    } file_operation;
    size_t block = 4096;
    size_t previous = 0;
    size_t remove = 0;
    int* reserve = nullptr;
    int n_reserve = 0;
    size_t add = 0;
    std::string file_name = "";
    int file_flag = NoChange;
    int seqlen_in_disk = 0;
    int layer_index = 0;
    int layer_nums = 0;
    size_t prefix_session_id = 0;
    std::vector<int> reserveHost;
    // Attention scaling override (gemma4 uses 1.0 instead of 1/sqrt(head_dim))
    float attn_scale = 0.0f; // 0 means use default 1/sqrt(head_dim)
    // Verify block length for this forward; recurrent-state ops must defer their state update
    int spec_block = 0; // 0 means an ordinary prefill/decode
    size_t capacity = 0;

private:
    template <class T> friend class RuntimeStateBinding;
    // Named slots survive plan replacement. Anonymous slots live only as long as their executions.
    struct Slot {
        int layer = -1;
        int* length = nullptr; // Committed length in buffers, owned by this slot.
        int pending = -1;
        const void* type = nullptr;
        const void* device = nullptr;
        std::shared_ptr<void> owner;
        std::shared_ptr<void> buffers;

        void finish(bool success) {
            // Failed compaction may have overwritten the previous prefix in place.
            if (!success) {
                *length = 0;
            } else if (pending >= 0) {
                *length = pending;
            }
            pending = -1;
        }
    };

    std::mutex mMutex;
    std::vector<std::shared_ptr<Slot>> mSlots;
    std::vector<std::weak_ptr<Slot>> mAnonymous;

public:
    void finishStates(bool success) {
        std::lock_guard<std::mutex> lock(mMutex);
        for (auto& slot : mSlots) slot->finish(success);
        for (auto& weak : mAnonymous) {
            if (auto slot = weak.lock()) {
                slot->finish(success);
            }
        }
    }

    // Replace any pending edit. Coordinates refer to the last committed history.
    void eraseHistory(size_t begin = 0, size_t end = 0) {
        remove = previous - begin;
        add = 0;
        reserve = nullptr;
        n_reserve = 0;
        if (end && end < previous) {
            reserveHost = {int(end - begin), int(previous - end)};
            reserve = reserveHost.data();
            n_reserve = 1;
        }
    }

    int computeReverseSize() const {
        int sum = 0;
        for (int i=0; i<n_reserve; ++i) {
            int reserveUnit = reserve[2*i+1];
            if (reserveUnit <= 0) {
                // Invalid
                return -1;
            }
            sum += reserveUnit;
        }
        return sum;
    }
    void sync() {
        finishStates(true);
        int revertNumber = 0;
        for (int i=0; i<n_reserve; ++i) {
            revertNumber += reserve[2*i+1];
        }
        previous = previous - remove + add + revertNumber;
        n_reserve = 0;
        reserve = nullptr;
        remove = 0;
        add = 0;
    }
    // Per-request reservation target, restored on exit so nested chunk forwards keep the outer reservation.
    // Decode headroom is bounded by the prompt size to avoid reserving the whole generation limit for short requests.
    struct CapacityScope {
        CapacityScope(KVMeta* meta, size_t promptLength, int maxTokens)
            : mMeta(meta), mPreviousCapacity(meta->capacity) {
            if (meta->remove > meta->previous || maxTokens < 0 || meta->seqlen_in_disk < 0) {
                return;
            }
            const int reverseSize = meta->computeReverseSize();
            if (reverseSize < 0) {
                return;
            }
            const size_t decodeHeadroom = std::min(promptLength, static_cast<size_t>(maxTokens));
            const size_t limit = std::numeric_limits<int>::max() - 128;
            size_t capacity = meta->previous - meta->remove;
            for (size_t length : {static_cast<size_t>(reverseSize), static_cast<size_t>(meta->seqlen_in_disk),
                                  promptLength, decodeHeadroom}) {
                if (capacity > limit || length > limit - capacity) {
                    return;
                }
                capacity += length;
            }
            meta->capacity = std::max(mPreviousCapacity, capacity);
        }
        ~CapacityScope() {
            mMeta->capacity = mPreviousCapacity;
        }
    private:
        KVMeta* mMeta;
        size_t mPreviousCapacity;
    };
};

template <class T>
class RuntimeStateBinding {
public:
    void bind(KVMeta* meta, const void* device, int layer = -1, std::shared_ptr<void> owner = nullptr,
              bool enabled = true) {
        static const char type = 0;
        mEnabled = enabled;
        if (!enabled) {
            meta = nullptr;
        }
        mMeta = meta;
        std::unique_lock<std::mutex> lock;
        if (meta) {
            lock = std::unique_lock<std::mutex>(meta->mMutex);
            for (const auto& slot : meta->mSlots) {
                if (slot->layer == layer && slot->device == device && slot->type == &type) {
                    mSlot = slot;
                    return;
                }
            }
        }
        mSlot = std::make_shared<KVMeta::Slot>();
        mSlot->device = device;
        mSlot->type = &type;
        mSlot->owner = std::move(owner);
        auto cache = std::make_shared<T>();
        mSlot->length = &cache->length;
        mSlot->buffers = std::move(cache);
        if (!meta) {
            return;
        }
        mSlot->layer = layer;
        if (layer >= 0) {
            meta->mSlots.emplace_back(mSlot);
        } else {
            auto& slots = meta->mAnonymous;
            slots.erase(std::remove_if(slots.begin(), slots.end(),
                                       [](const std::weak_ptr<KVMeta::Slot>& s) { return s.expired(); }), slots.end());
            slots.emplace_back(mSlot);
        }
    }

    // A request supplies its own position. Only standalone executions need a shared cursor.
    void bindPosition(KVMeta* meta, const void* device) {
        mMeta = meta;
        if (!meta) {
            mDevice = device;
            mLocalLength = std::make_shared<int>(0);
        }
    }

    void shareFrom(const RuntimeStateBinding& source) {
        if (mLocalLength && source.mLocalLength && mDevice == source.mDevice) {
            mLocalLength = source.mLocalLength;
        }
        if (mEnabled && source.mEnabled && mSlot->layer < 0 && source.mSlot->layer < 0 &&
            mMeta == source.mMeta && mSlot->device == source.mSlot->device) {
            mSlot = source.mSlot;
        }
    }

    T* operator->() const { return static_cast<T*>(mSlot->buffers.get()); }
    const KVMeta* meta() const { return mMeta; }
    bool enabled() const { return mEnabled; }
    int length() const {
        if (mSlot) {
            return *mSlot->length;
        }
        if (mMeta) {
            return mMeta->previous <= std::numeric_limits<int>::max() ? int(mMeta->previous) : -1;
        }
        return mLocalLength ? *mLocalLength : 0;
    }
    void stage(int length) {
        if (mLocalLength) {
            *mLocalLength = length;
        }
        if (mEnabled) {
            (mMeta ? mSlot->pending : *mSlot->length) = length;
        }
    }

private:
    bool mEnabled = false;
    KVMeta* mMeta = nullptr;
    std::shared_ptr<KVMeta::Slot> mSlot;
    const void* mDevice = nullptr;
    std::shared_ptr<int> mLocalLength;
};

} // namespace MNN
#endif // KVMeta_hpp
