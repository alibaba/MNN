//
//  ExpertScheduler.cpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#include "core/ExpertScheduler.hpp"

#if defined(MNN_EXPERT_STREAMING) && !defined(_WIN32)
#include <algorithm>
#include <atomic>
#include <deque>
#include <thread>

namespace MNN {

class ExpertScheduler::PreadWorkerPool {
public:
    explicit PreadWorkerPool(int numWorkers) {
        mThreads.reserve(numWorkers);
        for (int i = 0; i < numWorkers; ++i) {
            mThreads.emplace_back([this]() { workerLoop(); });
        }
    }
    ~PreadWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mStop = true;
        }
        mCv.notify_all();
        for (auto& t : mThreads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
    void runWithLow(int count, const std::function<void(int)>& fn,
                    std::vector<std::function<void()>> lowTasks, const std::function<void()>& prepare = {}) {
        const bool parallel = count > 1 || (count == 1 && prepare);
        if (parallel || !lowTasks.empty()) {
            {
                std::lock_guard<std::mutex> lock(mMutex);
                if (parallel) {
                    mFn = &fn;
                    mNext.store(0, std::memory_order_relaxed);
                    mCount = count;
                    mHighDone = 0;
                }
                for (auto& task : lowTasks) {
                    mLowTasks.push_back(std::move(task));
                }
            }
            mCv.notify_all();
        }
        // Keep the borrowed demand function alive through the join. Workers can
        // start immediately; the caller helps with any reads left after preparation.
        if (prepare) {
            prepare();
        }
        if (!parallel) {
            if (count == 1) {
                fn(0);
            }
            return;
        }
        while (true) {
            const int idx = mNext.fetch_add(1, std::memory_order_relaxed);
            if (idx >= count) {
                break;
            }
            fn(idx);
            finishDemandRead();
        }
        std::unique_lock<std::mutex> lock(mMutex);
        mDoneCv.wait(lock, [this]() { return mHighDone >= mCount; });
        mFn = nullptr;
        mCount = 0;
    }

private:
    void finishDemandRead() {
        std::lock_guard<std::mutex> lock(mMutex);
        if (++mHighDone >= mCount) {
            mDoneCv.notify_one();
        }
    }

    void workerLoop() {
        while (true) {
            const std::function<void(int)>* highFn = nullptr;
            int highIdx = -1;
            std::function<void()> lowTask;
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mCv.wait(lock, [this]() {
                    return mStop || (mFn != nullptr && mNext.load(std::memory_order_relaxed) < mCount) ||
                           !mLowTasks.empty();
                });
                if (mStop) {
                    return;
                }
                if (mFn != nullptr) {
                    const int idx = mNext.fetch_add(1, std::memory_order_relaxed);
                    if (idx < mCount) {
                        highFn = mFn;
                        highIdx = idx;
                    }
                }
                if (highFn == nullptr && !mLowTasks.empty()) {
                    lowTask = std::move(mLowTasks.front());
                    mLowTasks.pop_front();
                }
            }
            if (highFn != nullptr) {
                (*highFn)(highIdx);
                finishDemandRead();
            } else if (lowTask) {
                lowTask();
            }
        }
    }
    std::vector<std::thread> mThreads;
    std::mutex mMutex;
    std::condition_variable mCv;
    std::condition_variable mDoneCv;
    const std::function<void(int)>* mFn = nullptr;
    std::atomic<int> mNext{0};
    int mCount = 0;
    int mHighDone = 0;
    std::deque<std::function<void()>> mLowTasks;
    bool mStop = false;
};

ExpertScheduler::ExpertScheduler(const ExpertWeightReader& source, int ioThreads)
    : reader(source), preadPool(new PreadWorkerPool(ioThreads > 0 ? ioThreads : 7)) {}

ExpertScheduler::~ExpertScheduler() {
    {
        std::unique_lock<std::mutex> lock(mutex);
        drainPrefetchLocked(lock);
    }
    preadPool.reset();
}

void ExpertScheduler::setSlotStorage(int slot, const SlotStorage& storage) {
    slots[slot].storage = storage;
}

bool ExpertScheduler::readPacked(int bankIndex, int expert, int slotIndex) {
    const auto& bank = banks[bankIndex];
    const auto& storage = slots[slotIndex].storage;
    RecordSlice slices[kRecordSliceMax];
    int count = 0;
    for (size_t i = 0; i < storage.size(); ++i) {
        const auto size = bank.sliceSizes[i];
        if (size > 0) {
            if (!storage[i]) {
                return false;
            }
            slices[count++] = {storage[i], size};
        }
    }
    return reader.readRecord(*bank.record, expert, slices, count);
}

void ExpertScheduler::setNoCache(bool enable) {
    const int want = enable ? 1 : 0;
    if (noCacheState != want) {
        noCacheState = want;
        reader.setNoCache(enable);
    }
}

void ExpertScheduler::releaseLease(Lease token) {
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (!token || token != lease) {
            return;
        }
        drainPrefetchLocked(lock);
        for (int index : touched) {
            auto& slot = slots[index];
            slot.tracked = false;
            if (slot.state == InFlight || slot.state == Ready) {
                slot.state = Reusable;
            }
        }
        touched.clear();
        lease = 0;
    }
    released.notify_all();
}

void ExpertScheduler::configureSlots(int largeSlots, int smallSlots, const SliceSizes& largeSizes,
                                     const SliceSizes& smallSizes, SlotProvider* provider) {
    largeCapacities = largeSizes;
    smallCapacities = smallSizes;
    largeCount = largeSlots;
    activeLarge = largeSlots;
    activeSmall = smallSlots;
    slotProvider = provider;
    slots.resize(largeSlots + smallSlots);
}

// Slots of each size share the same unpadded slice capacities. Large slots come first.
bool ExpertScheduler::addBankLocked(const PackedBank& record, const SliceSizes& sliceSizes) {
    auto fits = [&](const SliceSizes& capacities) {
        for (size_t i = 0; i < sliceSizes.size(); ++i) {
            if (sliceSizes[i] < 0 || sliceSizes[i] > capacities[i]) {
                return false;
            }
        }
        return true;
    };
    if (slots.empty() || !fits(largeCapacities)) {
        return false;
    }
    banks.emplace_back();
    auto& bank = banks.back();
    bank.freq.assign(record.experts, 0);
    bank.slotOf.assign(record.experts, -1);
    bank.isSmall = splitSlots() && fits(smallCapacities);
    bank.record = &record;
    bank.sliceSizes = sliceSizes;
    return true;
}

int ExpertScheduler::slotCount(int bank) const {
    std::lock_guard<std::mutex> lock(mutex);
    if (bank >= 0 && bank < (int)banks.size() && banks[bank].isSmall) {
        return activeSmall;
    }
    return activeLarge;
}

bool ExpertScheduler::canHandoff(int bank, int nextBank, size_t count) const {
    std::lock_guard<std::mutex> lock(mutex);
    if (bank < 0 || bank >= banks.size() || nextBank < 0 || nextBank >= banks.size()) {
        return false;
    }
    // Gate/up stays pinned until the down command completes. Both banks may
    // need large slots even when the arena also contains small ones.
    if (banks[bank].isSmall != banks[nextBank].isSmall) {
        return true;
    }
    const size_t capacity = banks[bank].isSmall ? activeSmall : activeLarge;
    return count <= capacity / 2;
}

ExpertScheduler::Lease ExpertScheduler::acquireLeaseBlocked() {
    return acquireLeaseBlocked(largeCount, (int)slots.size() - largeCount);
}

ExpertScheduler::Lease ExpertScheduler::acquireLeaseBlocked(int largeLimit, int smallLimit) {
    std::unique_lock<std::mutex> lock(mutex);
    released.wait(lock, [this]() { return lease == 0; });
    if (slotProvider && (activeLarge != largeLimit || activeSmall != smallLimit)) {
        auto resizePool = [&](int start, int& active, int limit) {
            for (int i = start + limit; i < start + active; ++i) {
                clearSlotKey(i);
                if (slots[i].storage[0]) {
                    slotProvider->releaseSlot(i);
                }
                slots[i] = Slot{};
            }
            active = limit;
        };
        resizePool(0, activeLarge, std::max(0, std::min(largeLimit, largeCount)));
        resizePool(largeCount, activeSmall, std::max(0, std::min(smallLimit, (int)slots.size() - largeCount)));
    }
    if (++generation == 0) {
        ++generation;
    }
    lease = generation;
    return lease;
}

void ExpertScheduler::retireBatch(Lease token, const std::vector<int>& retired) {
    if (retired.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (!token || token != lease) {
        return;
    }
    const int limit = (int)slots.size();
    for (int slotIndex : retired) {
        if (slotIndex >= 0 && slotIndex < limit && slots[slotIndex].state == InFlight) {
            slots[slotIndex].state = Reusable;
        }
    }
}

int ExpertScheduler::findResidentLocked(int bank, int expert) const {
    if (bank < 0 || bank >= (int)banks.size()) {
        return -1;
    }
    const auto& so = banks[bank].slotOf;
    if (expert < 0 || expert >= (int)so.size()) {
        return -1;
    }
    const int idx = so[expert];
    if (idx >= 0 && idx < (int)slots.size()) {
        const auto& slot = slots[idx];
        if ((slot.state == Ready || slot.state == Reusable) && slot.bank == bank && slot.expert == expert) {
            return idx;
        }
    }
    return -1;
}
// A lease may reuse the same slot in multiple waves. Track it at most once,
// including speculative fills that become Ready without ever being pinned.
void ExpertScheduler::trackLocked(int slotIndex) {
    if (!slots[slotIndex].tracked) {
        touched.push_back(slotIndex);
        slots[slotIndex].tracked = true;
    }
}

void ExpertScheduler::pinLocked(int slotIndex) {
    trackLocked(slotIndex);
    auto& slot = slots[slotIndex];
    slot.used = ++clock;
    if (slot.bank >= 0 && slot.bank < (int)banks.size()) {
        auto& bf = banks[slot.bank].freq;
        if (slot.expert >= 0 && slot.expert < (int)bf.size() && bf[slot.expert] < 65535) {
            ++bf[slot.expert];
        }
    }
    if ((clock & 0xFFFFULL) == 0) {
        for (auto& b : banks) {
            for (auto& c : b.freq) { c >>= 1; }
        }
    }
    slot.state = InFlight;
}
void ExpertScheduler::clearSlotKey(int slotIndex) {
    auto& sl = slots[slotIndex];
    if (sl.bank >= 0 && sl.bank < (int)banks.size()) {
        auto& so = banks[sl.bank].slotOf;
        if (sl.expert >= 0 && sl.expert < (int)so.size() && so[sl.expert] == slotIndex) {
            so[sl.expert] = -1;
        }
    }
    sl.bank = -1;
    sl.expert = -1;
}
void ExpertScheduler::setSlotKey(int slotIndex, int bank, int expert) {
    auto& sl = slots[slotIndex];
    sl.bank = bank;
    sl.expert = expert;
    if (bank >= 0 && bank < (int)banks.size()) {
        auto& so = banks[bank].slotOf;
        if (expert >= 0 && expert < (int)so.size()) {
            so[expert] = slotIndex;
        }
    }
}
// Caller holds mutex and has checked the lease. Prefer a free slot, then the least
// frequently used reusable slot, breaking ties by oldest use.
int ExpertScheduler::claimLocked(bool wantSmall) {
    int victim = -1;
    uint32_t bestFreq = UINT32_MAX;
    uint64_t bestUsed = UINT64_MAX;
    const int startIdx = wantSmall ? largeCount : 0;
    const int endIdx = wantSmall ? largeCount + activeSmall : activeLarge;
    for (int index = startIdx; index < endIdx; ++index) {
        const auto state = slots[index].state;
        if (state == Free) {
            if (slotProvider && !slots[index].storage[0]) {
                SlotStorage storage{};
                if (!slotProvider->allocateSlot(index, storage)) {
                    // Later slots may already have backing or be better eviction candidates.
                    continue;
                }
                slots[index].storage = storage;
            }
            return index;
        }
        if (state == Reusable) {
            uint32_t f = 0;
            const int b = slots[index].bank;
            const int e = slots[index].expert;
            if (b >= 0 && b < (int)banks.size() && e >= 0 && e < (int)banks[b].freq.size()) {
                f = banks[b].freq[e];
            }
            if (victim < 0 || f < bestFreq || (f == bestFreq && slots[index].used < bestUsed)) {
                victim = index;
                bestFreq = f;
                bestUsed = slots[index].used;
            }
        }
    }
    return victim;
}

void ExpertScheduler::finishPrefetchLocked() {
    MNN_ASSERT(activePrefetchPending > 0);
    --activePrefetchPending;
    prefetchDoneCv.notify_all();
}

void ExpertScheduler::cancelQueuedItemLocked(PrefetchItem& item) {
    if (item.status == PrefetchItem::Queued) {
        item.status = PrefetchItem::Cancelled;
        slots[item.slot].state = Free;
        finishPrefetchLocked();
    }
}

void ExpertScheduler::drainPrefetchLocked(std::unique_lock<std::mutex>& lock) {
    for (auto& ptr : activePrefetch) {
        cancelQueuedItemLocked(*ptr);
    }
    prefetchDoneCv.wait(lock, [this]() { return activePrefetchPending == 0; });
    activePrefetch.clear();
}

void ExpertScheduler::preparePrefetchLocked(const ExpertBatch& batch,
                                            std::vector<std::function<void()>>& tasks) {
    const int bank = batch.bank;
    tasks.reserve(batch.count);
    for (size_t i = 0; i < batch.count; ++i) {
        const int expert = batch.ids[i];
        if (bank < 0 || bank >= (int)banks.size() || !banks[bank].record->recordStride ||
            expert < 0 || expert >= banks[bank].record->experts || findResidentLocked(bank, expert) >= 0) {
            continue;
        }
        if (std::any_of(activePrefetch.begin(), activePrefetch.end(), [&](const std::shared_ptr<PrefetchItem>& item) {
                return item->bank == bank && item->expert == expert &&
                       (item->status == PrefetchItem::Queued || item->status == PrefetchItem::Running);
            })) {
            continue;
        }
        const int slot = claimLocked(banks[bank].isSmall);
        if (slot < 0) {
            // All requests in this group use the same slot size.
            break;
        }
        clearSlotKey(slot);
        trackLocked(slot);
        slots[slot].state = Filling;
        auto item = std::make_shared<PrefetchItem>(bank, expert, slot);
        activePrefetch.push_back(item);
        ++activePrefetchPending;
        tasks.push_back(makePrefetchTask(item));
    }
}

std::function<void()> ExpertScheduler::makePrefetchTask(std::shared_ptr<PrefetchItem> itemPtr) {
    return [this, itemPtr]() {
        auto& item = *itemPtr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (item.status != PrefetchItem::Queued) {
                return;
            }
            item.status = PrefetchItem::Running;
        }
        const bool ok = readPacked(item.bank, item.expert, item.slot);
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (ok) {
                slots[item.slot].state = item.status == PrefetchItem::Cancelled ? Reusable : Ready;
                setSlotKey(item.slot, item.bank, item.expert);
            } else {
                slots[item.slot].state = Free;
            }
            item.status = PrefetchItem::Done;
            finishPrefetchLocked();
        }
    };
}

ErrorCode ExpertScheduler::fillExperts(Lease token, const ExpertBatch& demand, std::vector<int>& pinned,
                                       const ExpertBatch& prefetch, const std::function<void()>& prepare) {
    const int bank = demand.bank;
    const int n = (int)demand.count;
    const size_t first = pinned.size();
    std::vector<std::function<void()>> lowTasks;
    auto rollback = [&]() {
        for (size_t j = first; j < pinned.size(); ++j) {
            slots[pinned[j]].state = Free;
        }
        pinned.resize(first);
    };
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (!token || token != lease) {
            return INVALID_VALUE;
        }
        for (int i = 0; i < n; ++i) {
            const int e = demand.ids[i];
            if (bank < 0 || bank >= (int)banks.size() || !banks[bank].record->recordStride ||
                e < 0 || e >= banks[bank].record->experts) {
                rollback();
                return INVALID_VALUE;
            }
            int slot = claimLocked(banks[bank].isSmall);
            if (slot < 0 && activePrefetchPending > 0) {
                drainPrefetchLocked(lock);
                slot = claimLocked(banks[bank].isSmall);
            }
            if (slot < 0) {
                rollback();
                return OUT_OF_MEMORY;
            }
            clearSlotKey(slot);
            slots[slot].state = ExpertScheduler::Filling;
            pinned.push_back(slot);
        }
        // Best effort: low-priority requests do not fail or drain the demand batch.
        if (prefetch.bank >= 0) {
            preparePrefetchLocked(prefetch, lowTasks);
        }
    }
    if (n == 0 && lowTasks.empty() && !prepare) {
        return NO_ERROR;
    }
    std::atomic<bool> allOk{true};
    preadPool->runWithLow(
        n,
        [&](int i) {
            if (!readPacked(bank, demand.ids[i], pinned[first + i])) {
                allOk.store(false);
            }
        },
        std::move(lowTasks), prepare);
    if (n == 0) {
        return NO_ERROR;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (!allOk.load()) {
        rollback();
        return INVALID_VALUE;
    }
    for (int i = 0; i < n; ++i) {
        const int e = demand.ids[i];
        setSlotKey(pinned[first + i], bank, e);
        pinLocked(pinned[first + i]);
    }
    return NO_ERROR;
}

ErrorCode ExpertScheduler::fillWave(Lease token, const ExpertBatch& batch, std::vector<int>& entrySlot,
                                    const std::vector<int>& misses, std::vector<int>& pinned, int prefetchBank,
                                    const std::function<void()>& prepare) {
    MNN_ASSERT(batch.count == entrySlot.size());
    size_t next = pinned.size();
    auto code = fillExperts(token, {batch.bank, misses.data(), misses.size()}, pinned,
                            {prefetchBank, batch.ids, batch.count}, prepare);
    if (code != NO_ERROR) {
        return code;
    }
    for (size_t i = 0; i < entrySlot.size(); ++i) {
        int& slot = entrySlot[i];
        if (slot == NeedLoad) {
            slot = pinned[next++];
        } else if (slot == Prefetching) {
            slot = awaitPrefetchAndPin(token, batch.bank, batch.ids[i]);
            if (slot >= 0) {
                pinned.push_back(slot);
                continue;
            }
            // A failed or cancelled speculative read must not drop a real route.
            code = fillExperts(token, {batch.bank, batch.ids + i, 1}, pinned);
            if (code != NO_ERROR) {
                return code;
            }
            slot = pinned.back();
        }
    }
    return NO_ERROR;
}

void ExpertScheduler::resolveWave(Lease token, const ExpertBatch& batch,
                                  std::vector<int>& entrySlot, std::vector<int>& missExperts,
                                  std::vector<int>& pinnedOut) {
    const int bank = batch.bank;
    pinnedOut.reserve(batch.count);
    entrySlot.assign(batch.count, NeedLoad);
    missExperts.clear();
    std::lock_guard<std::mutex> lock(mutex);
    if (!token || token != lease) {
        return;
    }
    for (size_t i = 0; i < batch.count; ++i) {
        const int expert = batch.ids[i];
        const int slot = findResidentLocked(bank, expert);
        if (slot >= 0) {
            pinLocked(slot);
            entrySlot[i] = slot;
            pinnedOut.push_back(slot);
            continue;
        }
        for (const auto& ptr : activePrefetch) {
            if (ptr->bank != bank || ptr->expert != expert) {
                continue;
            }
            if (ptr->status == PrefetchItem::Running) {
                entrySlot[i] = Prefetching;
                break;
            }
            if (ptr->status == PrefetchItem::Queued) {
                cancelQueuedItemLocked(*ptr);
                break;
            }
        }
        if (entrySlot[i] == NeedLoad) {
            missExperts.push_back(expert);
        }
    }
}

void ExpertScheduler::startPrefetch(Lease token, const ExpertBatch& batch) {
    if (batch.count == 0) {
        return;
    }
    std::vector<std::function<void()>> tasks;
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (!token || token != lease) {
            return;
        }
        drainPrefetchLocked(lock);
        preparePrefetchLocked(batch, tasks);
    }
    preadPool->runWithLow(0, {}, std::move(tasks));
}

void ExpertScheduler::cancelUnneededPrefetch(Lease token, int firstBank, int secondBank,
                                              const std::vector<int>& realExperts) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!token || token != lease) {
        return;
    }
    for (const auto& ptr : activePrefetch) {
        auto& item = *ptr;
        if ((item.bank == firstBank || item.bank == secondBank) &&
            std::find(realExperts.begin(), realExperts.end(), item.expert) != realExperts.end()) {
            continue;
        }
        if (item.status == PrefetchItem::Queued) {
            cancelQueuedItemLocked(item);
        } else if (item.status == PrefetchItem::Running) {
            // The worker owns the Filling slot and pending count until readPacked returns.
            item.status = PrefetchItem::Cancelled;
        } else if (item.status == PrefetchItem::Done) {
            // A completed request may already have been pinned by the GPU or evicted.
            auto& slot = slots[item.slot];
            if (slot.state == Ready && slot.bank == item.bank && slot.expert == item.expert) {
                slot.state = Reusable;
            }
        }
    }
}

int ExpertScheduler::awaitPrefetchAndPin(Lease token, int bank, int expert) {
    std::unique_lock<std::mutex> lock(mutex);
    if (!token || token != lease) {
        return -1;
    }
    for (const auto& item : activePrefetch) {
        if (item->bank == bank && item->expert == expert &&
            (item->status == PrefetchItem::Running || item->status == PrefetchItem::Queued)) {
            auto target = item;
            prefetchDoneCv.wait(lock, [&]() {
                return target->status == PrefetchItem::Done || target->status == PrefetchItem::Cancelled;
            });
            break;
        }
    }
    const int slot = findResidentLocked(bank, expert);
    if (slot >= 0) {
        pinLocked(slot);
    }
    return slot;
}

} // namespace MNN
#endif
