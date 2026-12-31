#include "CANNNpuDriver.hpp"
#include "CANNRuntimeInternal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace MNN {
namespace CANN {

// Thread-safe parent adapter connecting each CANNExecutionBackend's dynamic EagerBufferAllocator
// to CANNRuntime's shared mDynamicParentAllocator (matching CPUBackend's recursive allocator pattern).
class CANNDynParentAdapter : public BufferAllocator::Allocator {
public:
    explicit CANNDynParentAdapter(const CANNRuntime* rt) : mRuntime(rt) {}

    virtual MemChunk onAlloc(size_t size, size_t align) override {
        return mRuntime ? mRuntime->allocFromDynamicParent(size, align) : MemChunk(nullptr, 0);
    }

    virtual void onRelease(MemChunk chunk) override {
        if (mRuntime && !cannChunkInvalid(chunk)) {
            mRuntime->freeToDynamicParent(chunk);
        }
    }

private:
    const CANNRuntime* mRuntime = nullptr;
};

// -----------------------------------------------------------------------------
// Uniform 144 MiB ION Page Pool & Mirrored Shared Constants
// -----------------------------------------------------------------------------

CANNIonBank* CANNRuntime::createNewIonBankLocked() const {
    // HarmonyOS NNRt enforces a ~1.586 GiB per-app ION quota (11 x 144 MiB = 1,584 MiB).
    static constexpr int kMaxOsPhysIonBanks = kVmBankSlots + 1; // 11
    if (mNumPhysBanks >= kMaxOsPhysIonBanks) {
        return nullptr;
    }
    OH_NNExecutor* coreExec = nullptr;
    {
        std::lock_guard<std::mutex> vlock(mVmMutex);
        auto it = mVmExecutors.find(static_cast<uint32_t>(CANNVmKind::CoreLlm));
        if (it != mVmExecutors.end())
            coreExec = it->second.executor;
    }
    if (!coreExec) {
        return nullptr;
    }
    NN_TensorDesc* desc = mApi->executorCreateInputDesc(coreExec, 0);
    if (!desc) {
        MNN_ERROR("[MNN_CANN_VM] CreateInputTensorDesc(mem_bank0) failed\n");
        return nullptr;
    }
    NN_Tensor* tensor = mApi->tensorCreate(mDeviceId, desc);
    mApi->tensorDescDestroy(&desc);
    if (!tensor) {
        MNN_PRINT("[MNN_CANN_VM] OH_NNTensor_Create(mem_bank #%zu, %.0f MiB) reached OS ION limit\n", mAllBanks.size(),
                  static_cast<double>(kVmBankBytes) / (1024.0 * 1024.0));
        return nullptr;
    }
    void* ptr = mApi->tensorGetDataBuffer(tensor);
    if (!ptr) {
        MNN_ERROR("[MNN_CANN_VM] GetDataBuffer(mem_bank #%zu) failed\n", mAllBanks.size());
        mApi->tensorDestroy(&tensor);
        return nullptr;
    }

    auto bank = std::unique_ptr<CANNIonBank>(new CANNIonBank());
    bank->bankId = static_cast<int>(mAllBanks.size());
    bank->physSlot = mNumPhysBanks++;
    bank->tensor = tensor;
    bank->hostPtr = static_cast<uint8_t*>(ptr);
    bank->sizeBytes = kVmBankBytes;
    if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
        std::memcpy(bank->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
    }
    CANNIonBank* rawPtr = bank.get();
    mAllBanks.push_back(std::move(bank));
    return rawPtr;
}

CANNIonBank* CANNRuntime::acquireIonBankLocked() const {
    if (!mFreeBanks.empty()) {
        CANNIonBank* reused = mFreeBanks.back();
        if (reused->tensor == nullptr) {
            OH_NNExecutor* coreExec = nullptr;
            {
                std::lock_guard<std::mutex> vlock(mVmMutex);
                auto it = mVmExecutors.find(static_cast<uint32_t>(CANNVmKind::CoreLlm));
                if (it != mVmExecutors.end()) {
                    coreExec = it->second.executor;
                }
            }
            if (!coreExec) {
                return nullptr;
            }
            NN_TensorDesc* desc = mApi->executorCreateInputDesc(coreExec, 0);
            if (!desc) {
                return nullptr;
            }
            NN_Tensor* tensor = mApi->tensorCreate(mDeviceId, desc);
            mApi->tensorDescDestroy(&desc);
            if (!tensor) {
                MNN_PRINT("[MNN_CANN_VM] OH_NNTensor_Create(rehydrate bank #%d, %.0f MiB) reached OS ION limit\n",
                          reused->bankId, static_cast<double>(kVmBankBytes) / (1024.0 * 1024.0));
                return nullptr;
            }
            void* ptr = mApi->tensorGetDataBuffer(tensor);
            if (!ptr) {
                mApi->tensorDestroy(&tensor);
                return nullptr;
            }
            reused->tensor = tensor;
            reused->hostPtr = static_cast<uint8_t*>(ptr);
            reused->sizeBytes = kVmBankBytes;
        }
        mFreeBanks.pop_back();
        if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
            std::memcpy(reused->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
        }
        return reused;
    }

    return createNewIonBankLocked();
}

CANNIonBank* CANNRuntime::createPagedHostBankLocked() const {
    if (!mFreePagedBanks.empty()) {
        CANNIonBank* reused = mFreePagedBanks.back();
        mFreePagedBanks.pop_back();
        if (!reused->hostPtr) {
            void* raw = nullptr;
            if (posix_memalign(&raw, 4096, kVmBankBytes) != 0 || !raw) {
                mFreePagedBanks.push_back(reused);
                return nullptr;
            }
            reused->hostPtr = static_cast<uint8_t*>(raw);
            reused->sizeBytes = kVmBankBytes;
        }
        reused->highWaterBytes = kSharedConstHeaderBytes;
        if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
            std::memcpy(reused->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
        }
        invalidateStagedBank(reused->bankId);
        if (std::find(mPagedBankOrder.begin(), mPagedBankOrder.end(), reused->bankId) == mPagedBankOrder.end()) {
            reused->pagedOrderIdx = static_cast<int>(mPagedBankOrder.size());
            mPagedBankOrder.push_back(reused->bankId);
        }
        return reused;
    }

    void* raw = nullptr;
    if (posix_memalign(&raw, 4096, kVmBankBytes) != 0 || !raw) {
        MNN_ERROR("[MNN_CANN_VM] posix_memalign(paged host bank #%zu, %.0f MiB) failed\n", mAllBanks.size(),
                  static_cast<double>(kVmBankBytes) / (1024.0 * 1024.0));
        return nullptr;
    }
    auto bank = std::unique_ptr<CANNIonBank>(new CANNIonBank());
    bank->bankId = static_cast<int>(mAllBanks.size());
    bank->physSlot = -1;
    bank->pagedOrderIdx = static_cast<int>(mPagedBankOrder.size());
    bank->tensor = nullptr;
    bank->hostPtr = static_cast<uint8_t*>(raw);
    bank->sizeBytes = kVmBankBytes;
    bank->highWaterBytes = kSharedConstHeaderBytes;
    bank->isPagedHost = true;
    if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
        std::memcpy(bank->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
    }
    CANNIonBank* rawPtr = bank.get();
    mAllBanks.push_back(std::move(bank));
    mPagedBankOrder.push_back(rawPtr->bankId);
    return rawPtr;
}

void CANNRuntime::releaseIonBankLocked(CANNIonBank* bank) const {
    if (!bank)
        return;
    if (bank->isPagedHost) {
        invalidateStagedBank(bank->bankId);
        mPagedBankOrder.erase(std::remove(mPagedBankOrder.begin(), mPagedBankOrder.end(), bank->bankId),
                              mPagedBankOrder.end());
        bank->pagedOrderIdx = -1;
        for (size_t i = 0; i < mPagedBankOrder.size(); ++i) {
            const int bid = mPagedBankOrder[i];
            if (bid >= 0 && static_cast<size_t>(bid) < mAllBanks.size() && mAllBanks[static_cast<size_t>(bid)]) {
                mAllBanks[static_cast<size_t>(bid)]->pagedOrderIdx = static_cast<int>(i);
            }
        }
        if (bank->hostPtr) {
            std::free(bank->hostPtr);
            bank->hostPtr = nullptr;
        }
        bank->highWaterBytes = kSharedConstHeaderBytes;
        mFreePagedBanks.push_back(bank);
    } else {
        mStaticPhysBanks.erase(std::remove(mStaticPhysBanks.begin(), mStaticPhysBanks.end(), bank),
                               mStaticPhysBanks.end());
        mFreeBanks.push_back(bank);
    }
    const int numStage = mNumStagingSlots.load(std::memory_order_relaxed);
    if (numStage > 0 && mStaticPhysBanks.empty() && mPagedBankOrder.empty()) {
        invalidateStagedBank(-1);
        for (int s = 0; s < numStage; ++s) {
            if (mStagingBanks[s]) {
                mFreeBanks.push_back(mStagingBanks[s]);
                mStagingBanks[s] = nullptr;
            }
        }
        mNumStagingSlots.store(0, std::memory_order_release);
    }
    if (mStaticPhysBanks.empty() && mPagedBankOrder.empty()) {
        for (CANNIonBank* b : mReservedStagingBanks) {
            if (b) {
                mFreeBanks.push_back(b);
            }
        }
        mReservedStagingBanks.clear();
        for (CANNIonBank* b : mReservedKvDynBanks) {
            if (b) {
                mFreeBanks.push_back(b);
            }
        }
        mReservedKvDynBanks.clear();
    }
    if (mStaticPhysBanks.size() < static_cast<size_t>(kVmBankSlots - 3) && mPagedBankOrder.empty()) {
        mPinnedStaticFull = false;
    }
}

void CANNRuntime::purgeFreeIonBanksLocked() const {
    if (!mApi || !mApi->isLoaded())
        return;
    if (!mStaticPhysBanks.empty() || !mPagedBankOrder.empty()) {
        return;
    }
    for (CANNIonBank* b : mFreeBanks) {
        if (b && b->tensor) {
            mApi->tensorDestroy(&b->tensor);
            b->hostPtr = nullptr;
        }
    }
}

CANNIonBank* CANNRuntime::acquireIonBank(IonPoolKind kind) const {
    std::lock_guard<std::mutex> lock(mBankMutex);
    if (kind == IonPoolKind::Kv || kind == IonPoolKind::Dynamic) {
        if (!mReservedKvDynBanks.empty()) {
            CANNIonBank* bank = mReservedKvDynBanks.back();
            mReservedKvDynBanks.pop_back();
            ++mActiveKvDynBanks;
            if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
                std::memcpy(bank->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
            }
            return bank;
        }
        CANNIonBank* bank = acquireIonBankLocked();
        if (!bank && !mReservedStagingBanks.empty()) {
            bank = mReservedStagingBanks.back();
            mReservedStagingBanks.pop_back();
            if (mSharedConstUsed > 0 && mSharedConstShadow.size() >= mSharedConstUsed) {
                std::memcpy(bank->hostPtr, mSharedConstShadow.data(), mSharedConstUsed);
            }
        }
        if (bank) {
            ++mActiveKvDynBanks;
        }
        return bank;
    }

    if (kind == IonPoolKind::Static) {
        // Keep mStaticAllocator capped at 7 pinned physical ION banks (Banks #0..#6 = 1,008 MiB).
        static constexpr size_t kMaxPinnedStaticBanks = static_cast<size_t>(kVmBankSlots - 3); // 7
        static constexpr size_t kStagingPreReserveThreshold = 3;
        if (mPinnedStaticFull || mNumStagingSlots.load(std::memory_order_relaxed) > 0 ||
            mStaticPhysBanks.size() >= kMaxPinnedStaticBanks) {
            mPinnedStaticFull = true;
            return nullptr;
        }

        // Reserve 2 physical ION banks for KV + Dynamic before Static weights grow, so Dynamic/KV
        // allocations never OOM even when the OS ION quota is tighter than 11 banks.
        while (mActiveKvDynBanks + static_cast<int>(mReservedKvDynBanks.size()) < 2) {
            CANNIonBank* reserved = acquireIonBankLocked();
            if (!reserved) {
                break;
            }
            mReservedKvDynBanks.push_back(reserved);
        }

        // Before claiming the 4th static bank (>432 MiB models such as 1.5B/2B/4B), also pre-reserve
        // up to 2 physical ION staging slots so large models always have double-buffered async paging
        // available regardless of the runtime OS ION quota (e.g. 8, 10, or 11 banks).
        if (mStaticPhysBanks.size() >= kStagingPreReserveThreshold) {
            while (mReservedStagingBanks.size() < 2) {
                CANNIonBank* stageRes = acquireIonBankLocked();
                if (!stageRes) {
                    break;
                }
                mReservedStagingBanks.push_back(stageRes);
            }
        }
        CANNIonBank* bank = acquireIonBankLocked();
        if (bank) {
            bank->highWaterBytes = kSharedConstHeaderBytes;
            mStaticPhysBanks.push_back(bank);
            return bank;
        }
        mPinnedStaticFull = true;
        return nullptr;
    }

    if (kind == IonPoolKind::PagedStatic) {
        // Never demote or mutate already-issued mStaticAllocator physical banks in-place, so every CANNIonBank's
        // hostPtr / tensor / isPagedHost stays immutable for its lifetime and early OS ION exhaustion falls back
        // safely without touching existing static slices. Instead, claim up to 2 dedicated physical ION staging
        // slots (S0 & S1, preferring pre-reserved staging banks) and allocate overflow static banks as virtual
        // paged host banks (P0, P1, ...).
        int numStage = mNumStagingSlots.load(std::memory_order_relaxed);
        if (numStage == 0) {
            mPinnedStaticFull = true;
            int acquired = 0;
            for (int i = 0; i < 2; ++i) {
                CANNIonBank* stage = nullptr;
                if (!mReservedStagingBanks.empty()) {
                    stage = mReservedStagingBanks.back();
                    mReservedStagingBanks.pop_back();
                } else {
                    stage = acquireIonBankLocked();
                }
                if (!stage) {
                    break;
                }
                stage->highWaterBytes = kSharedConstHeaderBytes;
                mStagingBanks[acquired++] = stage;
            }
            if (acquired == 0) {
                mStaticIonCapHits.fetch_add(1, std::memory_order_relaxed);
                return nullptr;
            }
            numStage = acquired;
            mNumStagingSlots.store(numStage, std::memory_order_release);
            {
                std::lock_guard<std::mutex> slock(mStageMutex);
                for (int i = 0; i < 2; ++i) {
                    mStageSlots[i].targetBankId = -1;
                    mStageSlots[i].busy = false;
                }
            }
            MNN_PRINT(
                "[MNN_CANN_VM] Activated %d-Slot Double-Buffered Async Virtual Paged ION Pool (%zu pinned + %d "
                "staging + 2 KV/Dyn physical banks)\n",
                numStage, mStaticPhysBanks.size(), numStage);
        }

        CANNIonBank* paged = createPagedHostBankLocked();
        if (!paged) {
            mStaticIonCapHits.fetch_add(1, std::memory_order_relaxed);
        }
        return paged;
    }

    return acquireIonBankLocked();
}

void CANNRuntime::releaseIonBank(CANNIonBank* bank, IonPoolKind kind) const {
    if (!bank) {
        return;
    }
    std::lock_guard<std::mutex> lock(mBankMutex);
    if ((kind == IonPoolKind::Kv || kind == IonPoolKind::Dynamic) && mActiveKvDynBanks > 0) {
        --mActiveKvDynBanks;
    }
    releaseIonBankLocked(bank);
}

CANNMemSlice CANNRuntime::allocSharedWeight(size_t bytes, size_t align) const {
    CANNMemSlice slice;
    if (!mValid || bytes == 0) {
        return slice;
    }
    if (align < kVmAlignBytes) {
        align = kVmAlignBytes;
    }
    std::lock_guard<std::mutex> lock(mBankMutex);
    const size_t off = alignUp(mSharedConstUsed, align);
    if (off + bytes > kSharedConstHeaderBytes) {
        return slice; // caller falls back to allocStatic()
    }
    if (mSharedConstShadow.size() < kSharedConstHeaderBytes) {
        mSharedConstShadow.resize(kSharedConstHeaderBytes, 0);
    }
    mSharedConstUsed = alignUp(off + bytes, kVmAlignBytes);
    slice.bankId = -1; // bank-agnostic: mirrored at [0..512 KiB) of EVERY ION bank!
    slice.offset = static_cast<uint32_t>(off);
    slice.size = bytes;
    slice.hostPtr = mSharedConstShadow.data() + off;
    return slice;
}

void CANNRuntime::commitSharedWeight(uint32_t offset, const void* data, size_t bytes) const {
    if (!data || bytes == 0 || static_cast<size_t>(offset) + bytes > kSharedConstHeaderBytes) {
        return;
    }
    std::lock_guard<std::mutex> lock(mBankMutex);
    if (mSharedConstShadow.size() < kSharedConstHeaderBytes) {
        mSharedConstShadow.resize(kSharedConstHeaderBytes, 0);
    }
    std::memcpy(mSharedConstShadow.data() + offset, data, bytes);
    for (auto& b : mAllBanks) {
        if (b && b->hostPtr) {
            std::memcpy(b->hostPtr + offset, data, bytes);
        }
    }
}

// -----------------------------------------------------------------------------
// Unified MNN BufferAllocator Wrappers (Static & Dynamic Parent)
// -----------------------------------------------------------------------------

CANNMemSlice CANNRuntime::allocStatic(size_t bytes, size_t align) const {
    CANNMemSlice slice;
    if (!mValid || !mStaticAllocator || bytes == 0) {
        return slice;
    }
    if (align < kVmAlignBytes) {
        align = kVmAlignBytes;
    }
    const size_t reqBytes = alignUp(bytes, kVmAlignBytes);
    std::lock_guard<std::mutex> lock(mStaticAllocMutex);
    bool usePagedAlloc = false;
    {
        std::lock_guard<std::mutex> block(mBankMutex);
        usePagedAlloc = mPinnedStaticFull || (mNumStagingSlots.load(std::memory_order_relaxed) > 0);
    }
    MemChunk c;
    if (!usePagedAlloc) {
        c = mStaticAllocator->alloc(reqBytes, false, align);
        if (cannChunkInvalid(c)) {
            usePagedAlloc = true;
        }
    }
    if (usePagedAlloc) {
        // Strict Monotonic Append-Only Overflow/Paged Static Arena:
        // NEVER backfills into free tail holes of older paged banks P_0 .. P_{last-1}!
        // Guarantees 100% sequential P0 -> P1 -> ... -> P_k traversal in Prefill (eliminating ~30x Write-Combine
        // staging thrashing!) and a single clean NPU -> CPU cut in Decode!
        CANNIonBank* targetBank = nullptr;
        size_t chosenOff = 0;
        if (!mOverflowStaticBanks.empty()) {
            OverflowBankEntry& tail = mOverflowStaticBanks.back();
            const size_t candOff = alignUp(tail.cursor, align);
            if (candOff + reqBytes <= kVmBankBytes) {
                targetBank = tail.bank;
                chosenOff = candOff;
                tail.cursor = candOff + reqBytes;
                ++tail.liveRefs;
                mOverflowStaticBytes += reqBytes;
            }
        }
        if (!targetBank) {
            CANNIonBank* fresh = acquireIonBank(IonPoolKind::PagedStatic);
            if (!fresh) {
                return slice;
            }
            chosenOff = alignUp(kSharedConstHeaderBytes, align);
            if (chosenOff + reqBytes > kVmBankBytes) {
                releaseIonBank(fresh, IonPoolKind::PagedStatic);
                return slice;
            }
            OverflowBankEntry entry = {fresh, chosenOff + reqBytes, 1ULL};
            mOverflowStaticBanks.push_back(entry);
            targetBank = fresh;
            mOverflowStaticBytes += reqBytes;
        }
        c = MemChunk(static_cast<void*>(targetBank), chosenOff);
    }
    if (cannChunkInvalid(c)) {
        return slice;
    }
    auto* bank = static_cast<CANNIonBank*>(cannChunkBase(c));
    slice.chunk = c;
    slice.bankId = bank->bankId;
    slice.offset = static_cast<uint32_t>(cannChunkOffset(c));
    slice.size = reqBytes;
    slice.fromPagedAlloc = usePagedAlloc;
    bool isPaged = false;
    {
        std::lock_guard<std::mutex> block(mBankMutex);
        slice.hostPtr = bank->hostPtr + slice.offset;
        const size_t endBytes = static_cast<size_t>(slice.offset) + reqBytes;
        if (endBytes > bank->highWaterBytes) {
            bank->highWaterBytes = endBytes;
        }
        isPaged = bank->isPagedHost;
    }
    if (isPaged) {
        invalidateStagedBank(bank->bankId);
    }
    return slice;
}

void CANNRuntime::freeStatic(CANNMemSlice& slice) const {
    if (!cannChunkInvalid(slice.chunk)) {
        std::lock_guard<std::mutex> lock(mStaticAllocMutex);
        if (slice.fromPagedAlloc) {
            auto* bank = static_cast<CANNIonBank*>(cannChunkBase(slice.chunk));
            mOverflowStaticBytes = (mOverflowStaticBytes >= slice.size) ? (mOverflowStaticBytes - slice.size) : 0ULL;
            for (auto it = mOverflowStaticBanks.begin(); it != mOverflowStaticBanks.end(); ++it) {
                if (it->bank == bank) {
                    if (it->liveRefs > 0) {
                        --it->liveRefs;
                    }
                    if (it->liveRefs == 0) {
                        CANNIonBank* toRel = it->bank;
                        mOverflowStaticBanks.erase(it);
                        releaseIonBank(toRel, IonPoolKind::PagedStatic);
                    }
                    break;
                }
            }
        } else if (mStaticAllocator) {
            mStaticAllocator->free(slice.chunk);
        }
    }
    slice = {};
}

CANNMemSlice CANNRuntime::allocKv(size_t bytes, size_t align) const {
    CANNMemSlice slice;
    if (!mValid || !mKvAllocator || bytes == 0) {
        return slice;
    }
    if (align < kVmAlignBytes) {
        align = kVmAlignBytes;
    }
    const size_t reqBytes = alignUp(bytes, kVmAlignBytes);
    bool isPaged = false;
    int bankId = -1;
    {
        std::lock_guard<std::mutex> lock(mKvAllocMutex);
        MemChunk c = mKvAllocator->alloc(reqBytes, false, align);
        if (cannChunkInvalid(c)) {
            return slice;
        }
        auto* bank = static_cast<CANNIonBank*>(cannChunkBase(c));
        bankId = bank->bankId;
        slice.chunk = c;
        slice.bankId = bankId;
        slice.offset = static_cast<uint32_t>(cannChunkOffset(c));
        slice.size = reqBytes;
        {
            std::lock_guard<std::mutex> block(mBankMutex);
            slice.hostPtr = bank->hostPtr + slice.offset;
            const size_t endBytes = static_cast<size_t>(slice.offset) + reqBytes;
            if (endBytes > bank->highWaterBytes) {
                bank->highWaterBytes = endBytes;
            }
            isPaged = bank->isPagedHost;
        }
    }
    if (isPaged && bankId >= 0) {
        invalidateStagedBank(bankId);
    }
    if (slice.bankId >= 0) {
        std::lock_guard<std::mutex> elock(mExecMutex);
        eraseOverlappingCpuKvMirrorsLocked(slice.bankId, slice.offset, slice.size);
    }
    return slice;
}

void CANNRuntime::eraseOverlappingCpuKvMirrorsLocked(int bankId, uint32_t offset, size_t bytes) const {
    if (bankId < 0 || mCpuKvMirrors.empty()) {
        return;
    }
    const uint64_t rBegin = static_cast<uint64_t>(offset);
    const uint64_t rEnd = rBegin + std::max<uint64_t>(2ULL, static_cast<uint64_t>(bytes));
    for (auto it = mCpuKvMirrors.begin(); it != mCpuKvMirrors.end();) {
        const CpuKvMirror& mir = it->second;
        const int mirBank = (mir.bankId >= 0) ? mir.bankId : static_cast<int>(static_cast<uint32_t>(it->first >> 32U));
        const uint64_t mBegin =
            (mir.bankId >= 0) ? static_cast<uint64_t>(mir.offset) : static_cast<uint64_t>(it->first & 0xFFFFFFFFULL);
        const uint64_t mEnd =
            mBegin + std::max<uint64_t>(2ULL, static_cast<uint64_t>(mir.data.size()) * sizeof(uint16_t));
        if (mirBank == bankId && rBegin < mEnd && mBegin < rEnd) {
            it = mCpuKvMirrors.erase(it);
        } else {
            ++it;
        }
    }
}

void CANNRuntime::freeKv(CANNMemSlice& slice) const {
    if (slice.bankId >= 0) {
        std::lock_guard<std::mutex> elock(mExecMutex);
        eraseOverlappingCpuKvMirrorsLocked(slice.bankId, slice.offset, slice.size);
    }
    if (!cannChunkInvalid(slice.chunk) && mKvAllocator) {
        std::lock_guard<std::mutex> lock(mKvAllocMutex);
        mKvAllocator->free(slice.chunk);
    }
    slice = {};
}

std::shared_ptr<BufferAllocator::Allocator> CANNRuntime::createDynamicParentAdapter() const {
    return std::make_shared<CANNDynParentAdapter>(this);
}

MemChunk CANNRuntime::allocFromDynamicParent(size_t size, size_t align) const {
    if (!mValid || !mDynamicParentAllocator || size == 0) {
        return MemChunk(nullptr, 0);
    }
    if (align < kVmAlignBytes) {
        align = kVmAlignBytes;
    }
    std::lock_guard<std::mutex> lock(mDynAllocMutex);
    return mDynamicParentAllocator->alloc(alignUp(size, kVmAlignBytes), false, align);
}

void CANNRuntime::freeToDynamicParent(MemChunk chunk) const {
    if (!cannChunkInvalid(chunk) && mDynamicParentAllocator) {
        std::lock_guard<std::mutex> lock(mDynAllocMutex);
        mDynamicParentAllocator->free(chunk);
    }
}

// -----------------------------------------------------------------------------
// Cross-module Resource & KV/RNN State Registries
// -----------------------------------------------------------------------------

std::shared_ptr<void> CANNRuntime::getOrCreateResource(const std::string& key,
                                                       const std::function<std::shared_ptr<void>()>& factory) const {
    if (key.empty()) {
        return factory();
    }
    {
        std::lock_guard<std::mutex> lock(mCacheMutex);
        auto it = mResourceCache.find(key);
        if (it != mResourceCache.end()) {
            return it->second;
        }
    }
    auto res = factory();
    if (!res) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mCacheMutex);
    auto it = mResourceCache.find(key);
    if (it != mResourceCache.end()) {
        return it->second;
    }
    mResourceCache.emplace(key, res);
    return res;
}

static constexpr size_t kStageStripeBytes = 1ULL << 20; // 1 MiB WC staging stripe

void CANNRuntime::ensureStagePoolLocked() const {
    if (!mStageWorkers.empty() || mStageStop) {
        return;
    }
    constexpr int kNumStageWorkers = 2;
    mStageWorkers.reserve(kNumStageWorkers);
    for (int w = 0; w < kNumStageWorkers; ++w) {
        mStageWorkers.emplace_back([this]() {
#if defined(__linux__)
            const CannCalibratedBigTopology& topo = cannGetCalibratedBigTopology();
            if (!topo.bigClusterCpus.empty()) {
                (void)cannPinSelfToCpuMask(topo.bigClusterCpus);
            }
#endif
            while (true) {
                int slot = -1;
                {
                    std::unique_lock<std::mutex> slock(mStageMutex);
                    mStageWorkCv.wait(slock, [&]() {
                        if (mStageStop) {
                            return true;
                        }
                        for (int s = 0; s < 2; ++s) {
                            if (mStageSlots[s].busy &&
                                mStageSlots[s].nextBlock.load(std::memory_order_relaxed) < mStageSlots[s].totalBlocks) {
                                return true;
                            }
                        }
                        return false;
                    });
                    if (mStageStop) {
                        break;
                    }
                    for (int s = 0; s < 2; ++s) {
                        if (mStageSlots[s].busy &&
                            mStageSlots[s].nextBlock.load(std::memory_order_relaxed) < mStageSlots[s].totalBlocks) {
                            slot = s;
                            ++mStageSlots[s].activeHelpers;
                            break;
                        }
                    }
                }
                if (slot >= 0) {
                    StageSlotState& st = mStageSlots[slot];
                    uint8_t* dst = st.dst;
                    const uint8_t* src = st.src;
                    const size_t len = st.len;
                    const size_t nBlocks = st.totalBlocks;
                    while (true) {
                        const size_t b = st.nextBlock.fetch_add(1ULL, std::memory_order_relaxed);
                        if (b >= nBlocks) {
                            break;
                        }
                        const size_t off = b * kStageStripeBytes;
                        const size_t cur = std::min<size_t>(kStageStripeBytes, len - off);
                        std::memcpy(dst + off, src + off, cur);
                    }
                    std::lock_guard<std::mutex> slock(mStageMutex);
                    --st.activeHelpers;
                    if (st.activeHelpers == 0 && st.nextBlock.load(std::memory_order_relaxed) >= st.totalBlocks) {
                        st.busy = false;
                        mStageDoneCv.notify_all();
                    }
                }
            }
        });
    }
}

void CANNRuntime::startAsyncStage(int slot, int bankId, uint8_t* dst, const uint8_t* src, size_t len) const {
    if (slot < 0 || slot >= 2 || bankId < 0) {
        return;
    }
    bool notifyWorkers = false;
    {
        std::unique_lock<std::mutex> slock(mStageMutex);
        StageSlotState& st = mStageSlots[slot];
        if (st.targetBankId == bankId) {
            return; // Already resident (!busy) or currently prefetching this exact bank in flight!
        }
        if (st.busy) {
            mStageDoneCv.wait(slock, [&]() { return !st.busy; });
            if (st.targetBankId == bankId) {
                return;
            }
        }
        st.targetBankId = bankId;
        if (len == 0 || !dst || !src) {
            st.busy = false;
            return;
        }
        ensureStagePoolLocked();
        st.dst = dst;
        st.src = src;
        st.len = len;
        st.nextBlock.store(0ULL, std::memory_order_relaxed);
        st.totalBlocks = (len + kStageStripeBytes - 1ULL) / kStageStripeBytes;
        st.activeHelpers = 0;
        st.busy = true;
        notifyWorkers = true;
    }
    if (notifyWorkers) {
        mStageWorkCv.notify_all();
    }
}

void CANNRuntime::waitAsyncStage(int slot) const {
    if (slot < 0 || slot >= 2) {
        return;
    }
    while (true) {
        bool doDrain = false;
        {
            std::unique_lock<std::mutex> slock(mStageMutex);
            StageSlotState& st = mStageSlots[slot];
            if (!st.busy) {
                break;
            }
            if (st.nextBlock.load(std::memory_order_relaxed) < st.totalBlocks) {
                ++st.activeHelpers;
                doDrain = true;
            } else {
                mStageDoneCv.wait(slock, [&]() { return !st.busy; });
                break;
            }
        }
        if (doDrain) {
            StageSlotState& st = mStageSlots[slot];
            uint8_t* dst = st.dst;
            const uint8_t* src = st.src;
            const size_t len = st.len;
            const size_t nBlocks = st.totalBlocks;
            while (true) {
                const size_t b = st.nextBlock.fetch_add(1ULL, std::memory_order_relaxed);
                if (b >= nBlocks) {
                    break;
                }
                const size_t off = b * kStageStripeBytes;
                const size_t cur = std::min<size_t>(kStageStripeBytes, len - off);
                std::memcpy(dst + off, src + off, cur);
            }
            std::lock_guard<std::mutex> slock(mStageMutex);
            --st.activeHelpers;
            if (st.activeHelpers == 0 && st.nextBlock.load(std::memory_order_relaxed) >= st.totalBlocks) {
                st.busy = false;
                mStageDoneCv.notify_all();
            }
        }
    }
}

void CANNRuntime::invalidateStagedBank(int bankId) const {
    std::unique_lock<std::mutex> slock(mStageMutex);
    for (int s = 0; s < 2; ++s) {
        if (bankId < 0 || mStageSlots[s].targetBankId == bankId) {
            if (mStageSlots[s].busy) {
                mStageDoneCv.wait(slock, [&]() { return !mStageSlots[s].busy; });
            }
            if (bankId < 0 || mStageSlots[s].targetBankId == bankId) {
                mStageSlots[s].targetBankId = -1;
            }
        }
    }
}

void CANNRuntime::shutdownStagePool() const {
    std::vector<std::thread> toJoin;
    {
        std::unique_lock<std::mutex> slock(mStageMutex);
        for (int s = 0; s < 2; ++s) {
            if (mStageSlots[s].busy) {
                mStageDoneCv.wait(slock, [&]() { return !mStageSlots[s].busy; });
            }
            mStageSlots[s].targetBankId = -1;
        }
        mStageStop = true;
        toJoin.swap(mStageWorkers);
    }
    mStageWorkCv.notify_all();
    for (auto& t : toJoin) {
        if (t.joinable()) {
            t.join();
        }
    }
}

} // namespace CANN
} // namespace MNN
