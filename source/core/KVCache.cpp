//
//  KVCache.cpp
//  MNN
//
//  Created by MNN on 2024/08/05.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "core/StatePolicies.hpp"

// Policy keys are shared by clients and backends independently of fused kernels.
uint8_t MNN::SequenceStatePolicy::policyId = 0;
uint8_t MNN::RecurrentStatePolicy::policyId = 0;

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "core/KVCache.hpp"
#include <algorithm>
#include <limits>
#include <utility>

namespace MNN {

void KVCache::abortPending() {
    mReady = false;
    mHasPending = false;
    mPendingMeta = nullptr;
}

void KVCache::resetCache(void* ctx) {
    abortPending();
    mPrefix = Prefix();
    mLogicalLength = 0;
    mLastWriteOffset = 0;
    if (isAllocated()) {
        ++mStorageGeneration;
    }
    clear(ctx);
}

ErrorCode KVCache::peekLengths(const ModuleContext* context, int& kept, int* appended) const {
    auto* sequence = context ? context->get<SequenceStatePolicy>() : nullptr;
    if (!sequence) {
        return INPUT_DATA_ERROR;
    }
    SequenceStatePolicy::Step standalone;
    const auto* plan = sequence->resolveStep(standalone);
    if (!plan) {
        return INPUT_DATA_ERROR;
    }
    if (plan->hasCompaction() && !traits().supportsCompaction) {
        return NOT_SUPPORT;
    }
    kept = static_cast<int>(plan->keptLen);
    if (appended) {
        *appended = static_cast<int>(plan->appendLen);
    }
    return NO_ERROR;
}

ErrorCode KVCache::prepare(const KVStepRequest& req) {
    const auto result = prepareImpl(req);
    if (result != NO_ERROR && req.scope) {
        req.scope->fail();
    }
    return result;
}

// CUDA can copy spans in parallel. A destination must not intersect another span's source.
bool KVCache::canCompactInPlace(const std::vector<ReserveSpan>& spans) {
    for (const auto& dst : spans) {
        if (dst.dstBegin > dst.srcBegin) {
            return false;
        }
        for (const auto& src : spans) {
            if (&dst != &src && dst.dstBegin < src.srcBegin + src.length && src.srcBegin < dst.dstBegin + dst.length) {
                return false;
            }
        }
    }
    return true;
}

bool KVCache::alignUp(size_t value, size_t align, size_t& out) {
    if (align <= 1 || value == 0) {
        out = value;
        return true;
    }
    const size_t rem = value % align;
    if (rem == 0) {
        out = value;
        return true;
    }
    const size_t pad = align - rem;
    if (pad > std::numeric_limits<size_t>::max() - value) {
        return false;
    }
    out = value + pad;
    return true;
}

bool KVCache::computeTargetCapacity(size_t required, size_t currentCap, const KVBackendTraits& traits, size_t& out) {
    const size_t maxSize = std::numeric_limits<size_t>::max();
    const size_t align = std::max<size_t>(1, traits.align);

    if (traits.growthPolicy == KVGrowthPolicy::Paged) {
        const size_t pageSize = std::max<size_t>(1, std::max(align, traits.expandChunk));
        const size_t minRows = std::max<size_t>(1, required);
        return alignUp(minRows, pageSize, out);
    }

    if (traits.growthPolicy == KVGrowthPolicy::Geometric) {
        size_t base = required;
        if (currentCap > 0 && currentCap <= maxSize / 2) {
            base = std::max(base, currentCap * 2);
        }
        const size_t stepAlign = std::max<size_t>(align, traits.expandChunk);
        return alignUp(base, stepAlign, out);
    }

    // KVGrowthPolicy::Additive
    if (traits.expandChunk > maxSize - required) {
        return false;
    }
    return alignUp(required + traits.expandChunk, align, out);
}

bool KVCache::capacityTargets(size_t required, size_t current, size_t hint, const KVBackendTraits& traits,
                              size_t& minimum, size_t& preferred) {
    minimum = current;
    if ((!current || required > current) && !computeTargetCapacity(required, current, traits, minimum)) {
        return false;
    }
    preferred = minimum;
    size_t hinted = 0;
    if (traits.supportsCapacityHint && hint > std::max(required, current) &&
        computeTargetCapacity(hint, current, traits, hinted)) {
        preferred = std::max(minimum, hinted);
    }
    return true;
}

KVCache::Prefix KVCache::evaluatePrefix(const SequenceStatePolicy* meta, const std::string* dir) {
    Prefix prefix;
    if (!dir || dir->empty() || !meta || meta->prefixFileName.empty() || meta->prefixAction == PrefixAction::None) {
        mPrefix.action = PrefixAction::None;
        return prefix;
    }
    if ((mPrefix.sessionId == meta->prefixSessionId && mPrefix.action == meta->prefixAction) ||
        (meta->prefixAction == PrefixAction::Load && meta->prefixLength <= 0)) {
        return prefix;
    }
    const auto base = MNNFilePathConcat(*dir, meta->prefixFileName) + "_" + std::to_string(meta->layerIndex);
    prefix.action = meta->prefixAction;
    prefix.sessionId = meta->prefixSessionId;
    prefix.keyPath = base + ".k";
    prefix.valuePath = base + ".v";
    return prefix;
}

// Advance once per layer only after preparation succeeds, so retries use the same files.
void KVCache::confirmPrefix(SequenceStatePolicy* meta, Prefix&& prefix) {
    if (prefix.action == PrefixAction::None) {
        return;
    }
    mPrefix = std::move(prefix);
    meta->takePrefixLayer();
}

ErrorCode KVCache::savePendingPrefix() {
    return mPrefix.action == PrefixAction::Save ? savePrefix(mPrefix.keyPath, mPrefix.valuePath, mLogicalLength)
                                                : NO_ERROR;
}

bool KVCache::matchesPending(const KVStepRequest& req, const SequenceStatePolicy::Step& plan) const {
    if (!mHasPending || req.meta != mPendingMeta) {
        return false;
    }
    // A scope resolves exactly one immutable step. Standalone resize/execute may edit the same plan.
    if (mPendingScope) {
        return req.scope == mPendingScope;
    }
    return mPendingPrevLen == plan.prevLen && mPendingKeptLen == plan.keptLen && mPendingAppendLen == plan.appendLen &&
           mPendingReserves.size() == plan.reserves.size() &&
           std::equal(mPendingReserves.begin(), mPendingReserves.end(), plan.reserves.begin(),
                      [](const ReserveSpan& a, const ReserveSpan& b) {
                          return a.srcBegin == b.srcBegin && a.dstBegin == b.dstBegin && a.length == b.length;
                      });
}

ErrorCode KVCache::prepareImpl(const KVStepRequest& req) {
    if (mPendingScope && mPendingScope != req.scope) {
        return INVALID_VALUE;
    }
    SequenceStatePolicy::Step standalone;
    if (!req.scope) {
        if (!req.meta) {
            standalone.appendLen = req.inputSeqLen;
            standalone.committedLen = req.inputSeqLen;
        } else if (req.meta->analyze(standalone) != SequenceStateError::None) {
            return INPUT_DATA_ERROR;
        }
    }
    const auto& plan = req.scope ? req.meta->step() : standalone;
    const size_t maxSize = std::numeric_limits<size_t>::max();
    const size_t maxLength = static_cast<size_t>(std::numeric_limits<int>::max());
    if (plan.committedLen > maxLength) {
        return INPUT_DATA_ERROR;
    }
    const size_t effectiveWriteRows = std::max(plan.appendLen, req.backendWriteRows);

    // Repeated preparation must not compact or load the same history twice.
    if (matchesPending(req, plan) && effectiveWriteRows <= maxSize - mPendingOffset &&
        mPendingOffset + effectiveWriteRows <= physicalCapacity()) {
        if (!mPendingScope && req.scope) {
            enlist(*req.scope, req.meta);
        }
        return NO_ERROR;
    }

    const KVBackendTraits traits = this->traits();
    if (plan.hasCompaction() && !traits.supportsCompaction) {
        return NOT_SUPPORT;
    }

    const bool inPlaceSafe = canCompactInPlace(plan.reserves);

    // Prefix cache evaluation (Load / Save).
    auto prefix = evaluatePrefix(req.meta, traits.prefixDir);
    if (prefix.action == PrefixAction::Load) {
        const auto diskSeqLen = static_cast<size_t>(req.meta->prefixLength);
        // A single writer cannot discard the disk prefix while its peers restore it.
        const bool allowFallback = traits.fallbackOnPrefixLoadFailure && !req.scope;
        if (diskSeqLen > maxLength - plan.appendLen) {
            return INPUT_DATA_ERROR;
        }
        if (diskSeqLen <= maxSize - effectiveWriteRows) {
            const size_t required = diskSeqLen + effectiveWriteRows;
            size_t minTarget, prefTarget;
            if (capacityTargets(required, 0, plan.capacityHint, traits, minTarget, prefTarget)) {
                ErrorCode loadCode =
                    loadPrefix(prefix.keyPath, prefix.valuePath, diskSeqLen, prefTarget, req.backendContext);
                if (loadCode == OUT_OF_MEMORY && prefTarget > minTarget) {
                    loadCode = loadPrefix(prefix.keyPath, prefix.valuePath, diskSeqLen, minTarget, req.backendContext);
                }
                if (loadCode == NO_ERROR) {
                    confirmPrefix(req.meta, std::move(prefix));
                    if (!req.scope) {
                        mLogicalLength = diskSeqLen;
                    }
                    ++mStorageGeneration;
                    stage(req, standalone, diskSeqLen);
                    return NO_ERROR;
                }
                if (!allowFallback) {
                    return loadCode;
                }
            } else if (!allowFallback) {
                return OUT_OF_MEMORY;
            }
        } else if (!allowFallback) {
            return INPUT_DATA_ERROR;
        }
        // Fall through to normal empty allocation when backend opts into fallback.
    }

    if (effectiveWriteRows > maxSize - plan.keptLen) {
        return INPUT_DATA_ERROR;
    }
    const size_t requiredCapacity = plan.keptLen + effectiveWriteRows;
    const bool allocated = isAllocated();
    const size_t currentCap = allocated ? physicalCapacity() : 0;

    bool reallocated = false;
    if (!allocated || plan.resetsHistory()) {
        size_t minTarget, prefTarget;
        if (!capacityTargets(requiredCapacity, 0, plan.capacityHint, traits, minTarget, prefTarget)) {
            return OUT_OF_MEMORY;
        }
        if (allocated) {
            clear(req.backendContext);
            if (!req.scope) {
                mLogicalLength = 0;
            }
        }
        if (prefix.action == PrefixAction::Save) {
            preparePrefixWrite(prefix.keyPath, prefix.valuePath);
        }

        ErrorCode allocCode = allocate(prefTarget, req.backendContext);
        if (allocCode == OUT_OF_MEMORY && prefTarget > minTarget) {
            allocCode = allocate(minTarget, req.backendContext);
        }
        if (allocCode != NO_ERROR) {
            return allocCode;
        }
        reallocated = true;
    } else {
        const bool needGrow = requiredCapacity > currentCap;
        if (needGrow || (traits.supportsCapacityHint && plan.capacityHint > currentCap)) {
            size_t minTarget, prefTarget;
            if (!capacityTargets(requiredCapacity, currentCap, plan.capacityHint, traits, minTarget, prefTarget)) {
                return OUT_OF_MEMORY;
            }
            // A hint is optional. If it fails, grow only as needed or compact the existing cache.
            if (prefTarget > currentCap) {
                auto result = growAndCompact(prefTarget, plan.unchangedPrefixLen, plan.reserves, req.backendContext);
                if (result == OUT_OF_MEMORY && needGrow && prefTarget > minTarget) {
                    result = growAndCompact(minTarget, plan.unchangedPrefixLen, plan.reserves, req.backendContext);
                }
                if (result != NO_ERROR && (needGrow || result != OUT_OF_MEMORY)) {
                    return result;
                }
                reallocated = result == NO_ERROR;
            }
        }
        if (!reallocated && plan.hasCompaction()) {
            const auto result = runCompaction(plan, inPlaceSafe, req.backendContext);
            if (result != NO_ERROR) {
                return result;
            }
        }
    }

    if (reallocated || !inPlaceSafe) {
        ++mStorageGeneration;
    }
    confirmPrefix(req.meta, std::move(prefix));
    stage(req, standalone, plan.keptLen);
    return NO_ERROR;
}

ErrorCode KVCache::commit() {
    if (!mHasPending) {
        return INVALID_VALUE;
    }
    if (mPendingScope) {
        mReady = true;
        return NO_ERROR;
    }
    publish();
    return savePendingPrefix();
}

void KVCache::publish() {
    mLastWriteOffset = mPendingOffset;
    mLogicalLength = visibleLength();
    abortPending();
}

void KVCache::stage(const KVStepRequest& req, SequenceStatePolicy::Step& standalone, size_t offset) {
    mPendingOffset = offset;
    mPendingMeta = req.meta;
    mHasPending = true;
    mReady = false;
    if (req.scope) {
        mPendingAppendLen = req.meta->step().appendLen;
        if (!mPendingScope) {
            enlist(*req.scope, req.meta);
        }
    } else {
        mPendingAppendLen = standalone.appendLen;
        mPendingPrevLen = standalone.prevLen;
        mPendingKeptLen = standalone.keptLen;
        mPendingReserves = std::move(standalone.reserves);
    }
}

void KVCache::enlist(StepScope& scope, SequenceStatePolicy* meta) {
    mPendingScope = &scope;
    scope.stage([this](bool success) {
        mPendingScope = nullptr;
        if (success) {
            publish();
        } else {
            abortPending();
            mPrefix = Prefix();
        }
    }, [this] { return mReady; }, [this, meta] {
        if (meta->prefixAction == PrefixAction::Save && savePendingPrefix() != NO_ERROR) {
            meta->prefixWriteFailed = true;
        }
    });
}

ErrorCode KVCache::runCompaction(const SequenceStatePolicy::Step& plan, bool inPlaceSafe, void* ctx) {
    if (inPlaceSafe) {
        return compactInPlace(plan.reserves, ctx);
    }
    return compactOutOfPlace(plan.unchangedPrefixLen, plan.reserves, ctx);
}

// Translate an address to a hex number string
static inline std::string addrToHex(void* addr) {
    std::string result = "";
    uint64_t n = (uint64_t)addr;
    for (int i = 15; i >= 0; i--) {
        int t = (n >> (i * 4)) & 0x0f;
        result.push_back((t < 10) ? ('0' + t) : ('A' + t - 10));
    }
    return result;
}

void KVCacheFiles::preparePrefixWrite(const std::string& keyPath, const std::string& valuePath) {
    mWritingPrefix = true;
    mKeyCachePath = keyPath;
    mValueCachePath = valuePath;
    if (!prefixDir.empty() && !MNNCreateDir(prefixDir.c_str())) {
        MNN_PRINT("Failed to create prefix cache file dir: %s\n", prefixDir.c_str());
    }
}

void KVCacheFiles::clear() {
    // Prefix files outlive the cache, but their descriptors never do.
    if (mWritingPrefix) {
        closeKVCacheFile();
        mKeyCachePath.clear();
        mValueCachePath.clear();
    } else {
        removeKVCacheFile();
    }
    mapped = false;
    mWritingPrefix = false;
}

ErrorCode KVCacheFiles::create() {
    if (!mWritingPrefix) {
        const auto base = MNNFilePathConcat(cacheDir.empty() ? prefixDir : cacheDir, addrToHex(this));
        mKeyCachePath = base + ".k";
        mValueCachePath = base + ".v";
    }
    mKeyCacheFD = MNNCreateFile(mKeyCachePath.c_str());
    mValueCacheFD = MNNCreateFile(mValueCachePath.c_str());
    if (mKeyCacheFD == INVALID_FILE) {
        MNN_PRINT("Failed to create the file: %s\n", mKeyCachePath.c_str());
    }
    if (mValueCacheFD == INVALID_FILE) {
        MNN_PRINT("Failed to create the file: %s\n", mValueCachePath.c_str());
    }
    if (mKeyCacheFD == INVALID_FILE || mValueCacheFD == INVALID_FILE) {
        return FILE_CREATE_FAILED;
    }
    return NO_ERROR;
}

void KVCacheFiles::closeKVCacheFile() {
    if (mKeyCacheFD != INVALID_FILE) {
        MNNCloseFile(mKeyCacheFD);
        mKeyCacheFD = INVALID_FILE;
    }
    if (mValueCacheFD != INVALID_FILE) {
        MNNCloseFile(mValueCacheFD);
        mValueCacheFD = INVALID_FILE;
    }
}

void KVCacheFiles::removeKVCacheFile() {
    closeKVCacheFile();
    if (!mKeyCachePath.empty() && MNNRemoveFile(mKeyCachePath.c_str()) != MNN::NO_ERROR) {
        MNN_PRINT("Failed to remove the file: %s\n", mKeyCachePath.c_str());
    }
    if (!mValueCachePath.empty() && MNNRemoveFile(mValueCachePath.c_str()) != MNN::NO_ERROR) {
        MNN_PRINT("Failed to remove the file: %s\n", mValueCachePath.c_str());
    }
    // Keep the destination for an allocation retry after a failed prefix write.
    if (!mWritingPrefix) {
        mKeyCachePath.clear();
        mValueCachePath.clear();
    }
}

ErrorCode KVCacheFiles::resize(size_t keySize, size_t valueSize) {
    if (MNNSetFileSize(mKeyCacheFD, keySize) != MNN::NO_ERROR ||
        MNNSetFileSize(mValueCacheFD, valueSize) != MNN::NO_ERROR) {
        MNN_PRINT("Failed to resize the kvcache files!\n");
        return FILE_RESIZE_FAILED;
    }
    // A reported-success resize can still land short (quota, ENOSPC on the
    // deferred allocation), and the mmap would then be smaller than the rows
    // the shaders write. Verify the size we actually got.
    if (MNNGetFileSize(mKeyCacheFD) < keySize || MNNGetFileSize(mValueCacheFD) < valueSize) {
        MNN_ERROR("MNN: kv cache files shorter than requested (%zu/%zu bytes)\n", keySize, valueSize);
        return FILE_RESIZE_FAILED;
    }
    return NO_ERROR;
}

/*
**  @brief  Memory-map the kvcache file
**  @hint   After memory-mapping, we can access the kvcache files with pointers, just like accessing memory buffer
**          But the data actually resides in disk.
**          The OS will set some kernel page cache and manage the data swaping, which we do not need to care.
*/
ErrorCode KVCacheFiles::map(size_t keySize, size_t valueSize, file_t specKeyFile, file_t specValueFile) {
    // if keyFile or value file not given, use mKeyCacheFD or mValueCacheFD
    auto keyFrom = specKeyFile != INVALID_FILE ? specKeyFile : mKeyCacheFD;
    auto valueFrom = specValueFile != INVALID_FILE ? specValueFile : mValueCacheFD;

    if (key == nullptr) {
        key = (int8_t*)MNNMmapFile(keyFrom, keySize);
        if (key == nullptr) {
            MNN_PRINT("Failed to memory-map the kvcache!\n");
        }
    }

    if (value == nullptr) {
        value = (int8_t*)MNNMmapFile(valueFrom, valueSize);
        if (value == nullptr) {
            MNN_PRINT("Failed to memory-map the kvcache!\n");
        }
    }
    if (key == nullptr || value == nullptr) {
        // A half-mapped pair must not survive: the caller would index the null
        // side, and a later mmap would skip it because the address looks live.
        unmap(keySize, valueSize);
        return OUT_OF_MEMORY;
    }
    return NO_ERROR;
}

void KVCacheFiles::unmap(size_t keySize, size_t valueSize) {
    if (key != nullptr) {
        MNNMmapSync(key, keySize);
        MNNUnmapFile(key, keySize);
        key = nullptr;
    }
    if (value != nullptr) {
        MNNMmapSync(value, valueSize);
        MNNUnmapFile(value, valueSize);
        value = nullptr;
    }
}

} // namespace MNN

#endif // MNN_SUPPORT_TRANSFORMER_FUSE
