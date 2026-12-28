//
//  KVCache.hpp
//  MNN
//
//  Created by MNN on 2026/12/02.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifndef MNN_KVCACHE_HPP
#define MNN_KVCACHE_HPP

#include <MNN/ErrorCode.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "core/StatePolicies.hpp"
#include "core/MNNFileUtils.h"

namespace MNN {

enum class KVGrowthPolicy {
    Additive,  // alignUp(target + expandChunk, align)
    Geometric, // alignUp(max(target, oldCap * 2), align)
    Paged,     // alignUp(max(1, target), pageSize)
};

// Static and runtime-configurable backend traits used for KV allocation.
struct KVBackendTraits {
    KVGrowthPolicy growthPolicy = KVGrowthPolicy::Additive;
    size_t align = 1;
    size_t expandChunk = 64;
    bool supportsCapacityHint = false;
    bool supportsCompaction = true;
    const std::string* prefixDir = nullptr; // Borrowed from the backend cache during prepare().
    bool fallbackOnPrefixLoadFailure = false;
};

struct KVStepRequest {
    SequenceStatePolicy* meta = nullptr;
    size_t inputSeqLen = 0;
    size_t backendWriteRows = 0; // 0 means backend writes only plan.appendLen rows
    void* backendContext = nullptr;

    StepScope* scope = nullptr;

    KVStepRequest(const Backend* backend, SequenceStatePolicy* m, size_t inSeqLen, size_t writeRows = 0,
                  void* ctx = nullptr)
        : meta(m), inputSeqLen(inSeqLen), backendWriteRows(writeRows), backendContext(ctx) {
        if (m && m == SequenceStatePolicy::fromBackend(backend)) {
            scope = m->executing();
        }
    }
};

// Each backend cache owns one committed cursor and one pending update.
// Storage hooks handle device layout and allocation. A stream transaction publishes
// all writers together, while standalone executions publish on commit.
class KVCache {
public:
    virtual ~KVCache() = default;

    virtual KVBackendTraits traits() const = 0;
    virtual bool isAllocated() const = 0;
    virtual size_t physicalCapacity() const = 0;

    virtual ErrorCode allocate(size_t targetCapacity, void* ctx) = 0;
    virtual ErrorCode growAndCompact(size_t targetCapacity, size_t unchangedPrefixLen,
                                     const std::vector<ReserveSpan>& spans, void* ctx) = 0;

    virtual ErrorCode compactInPlace(const std::vector<ReserveSpan>& spans, void* ctx) {
        (void)spans;
        (void)ctx;
        return NOT_SUPPORT;
    }

    virtual ErrorCode compactOutOfPlace(size_t unchangedPrefixLen, const std::vector<ReserveSpan>& spans, void* ctx) {
        (void)unchangedPrefixLen;
        (void)spans;
        (void)ctx;
        return NOT_SUPPORT;
    }

    virtual void clear(void* ctx) = 0;

    virtual ErrorCode loadPrefix(const std::string& keyPath, const std::string& valuePath, size_t diskSeqLen,
                                 size_t targetCapacity, void* ctx) {
        (void)keyPath;
        (void)valuePath;
        (void)diskSeqLen;
        (void)targetCapacity;
        (void)ctx;
        return NOT_SUPPORT;
    }

    virtual void preparePrefixWrite(const std::string& keyPath, const std::string& valuePath) {
        (void)keyPath;
        (void)valuePath;
    }

    // Mapped caches already contain the written rows. Only device-backed files need a copy.
    virtual ErrorCode savePrefix(const std::string&, const std::string&, size_t) { return NO_ERROR; }

    size_t logicalLength() const { return mLogicalLength; }
    size_t visibleLength() const { return mHasPending ? mPendingOffset + mPendingAppendLen : mLogicalLength; }
    uint64_t storageGeneration() const { return mStorageGeneration; }

    // Write offset of the in-flight step (if pending) or the most recently committed step.
    // Shared-KV layers read this after the owning layer commits without subtracting the append length.
    size_t lastWriteOffset() const { return mHasPending ? mPendingOffset : mLastWriteOffset; }
    size_t appendLength() const { return mHasPending ? mPendingAppendLen : mLogicalLength - mLastWriteOffset; }

    MNN_PUBLIC void abortPending();
    MNN_PUBLIC void resetCache(void* ctx = nullptr);

    // Encode-time shape queries need only the logical lengths, before any prefix load or writes.
    MNN_PUBLIC ErrorCode peekLengths(const ModuleContext* context, int& kept, int* appended = nullptr) const;

    MNN_PUBLIC ErrorCode prepare(const KVStepRequest& req);
    MNN_PUBLIC ErrorCode commit();

private:
    static bool canCompactInPlace(const std::vector<ReserveSpan>& spans);
    static bool alignUp(size_t value, size_t align, size_t& out);
    static bool computeTargetCapacity(size_t required, size_t currentCap, const KVBackendTraits& traits, size_t& out);
    static bool capacityTargets(size_t required, size_t current, size_t hint, const KVBackendTraits& traits,
                                size_t& minimum, size_t& preferred);

    using PrefixAction = SequenceStatePolicy::PrefixAction;
    struct Prefix {
        PrefixAction action = PrefixAction::None;
        size_t sessionId = 0;
        std::string keyPath;
        std::string valuePath;
    };

    Prefix evaluatePrefix(const SequenceStatePolicy* meta, const std::string* dir);
    void confirmPrefix(SequenceStatePolicy* meta, Prefix&& prefix);
    ErrorCode savePendingPrefix();
    bool matchesPending(const KVStepRequest& req, const SequenceStatePolicy::Step& plan) const;
    ErrorCode prepareImpl(const KVStepRequest& req);
    void publish();
    void stage(const KVStepRequest& req, SequenceStatePolicy::Step& standalone, size_t offset);
    void enlist(StepScope& scope, SequenceStatePolicy* meta);
    ErrorCode runCompaction(const SequenceStatePolicy::Step& plan, bool inPlaceSafe, void* ctx);

    Prefix mPrefix;
    size_t mLogicalLength = 0;
    uint64_t mStorageGeneration = 0;
    size_t mLastWriteOffset = 0;
    bool mHasPending = false;
    bool mReady = false;
    const StepScope* mPendingScope = nullptr;
    const SequenceStatePolicy* mPendingMeta = nullptr;
    size_t mPendingOffset = 0;
    size_t mPendingAppendLen = 0;
    // Only standalone preparations need a snapshot to distinguish edits with equal output lengths.
    size_t mPendingPrevLen = 0;
    size_t mPendingKeptLen = 0;
    std::vector<ReserveSpan> mPendingReserves;
};

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
struct KVQuantParameter {
    float qScale;
    float qZero = 0.0f;
    float kScale;
    float kZero = 0.0f;
    float vScale;
    float vZero = 0.0f;
    float qkScale;
    float qkZero = 0.0f;
};

// Only CPU and Metal map cache files. Device layout and byte counts stay with the backend.
class KVCacheFiles : public NonCopyable {
public:
    explicit KVCacheFiles(const RuntimeHint& hint)
        : cacheDir(hint.kvcacheDirPath), prefixDir(hint.prefixcacheDirPath) {}

    const std::string cacheDir, prefixDir;
    void preparePrefixWrite(const std::string& key, const std::string& value);
    bool useDisk() const { return !cacheDir.empty() || mWritingPrefix; }
    ErrorCode create();
    ErrorCode resize(size_t keySize, size_t valueSize);
    ErrorCode map(size_t keySize, size_t valueSize, file_t specKeyFile = INVALID_FILE,
                  file_t specValueFile = INVALID_FILE);
    void unmap(size_t keySize, size_t valueSize);
    void clear();
    void removeKVCacheFile();

    int8_t* key = nullptr;
    int8_t* value = nullptr;
    bool mapped = false;

private:
    void closeKVCacheFile();
    file_t mKeyCacheFD = INVALID_FILE;
    file_t mValueCacheFD = INVALID_FILE;
    std::string mKeyCachePath, mValueCachePath;
    bool mWritingPrefix = false;
};
#endif // MNN_SUPPORT_TRANSFORMER_FUSE

} // namespace MNN

#endif // MNN_KVCACHE_HPP
