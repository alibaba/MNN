//
//  ExpertScheduler.hpp
//  MNN
//
//  Created by MNN on 2026/12/18.
//  Copyright © 2026, Alibaba Group Holding Limited
//

#ifndef MNN_EXPERT_SCHEDULER_HPP
#define MNN_EXPERT_SCHEDULER_HPP

#if defined(MNN_EXPERT_STREAMING) && !defined(_WIN32)
#include "core/OffloadWeights.hpp"
#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace MNN {

// Borrowed for the duration of a scheduler call. Async tasks copy individual IDs into PrefetchItem.
struct ExpertBatch {
    int bank;
    const int* ids;
    size_t count;
};

// Expert residency and packed-record scheduling. The backend owns slot backing and calls
// retire/release only after the GPU is done with it. One lease owner serializes foreground
// work, including synchronous demand fills, with release. Prefetch may outlive a call, but
// release drains it, and destruction joins workers before the backend frees the backing.
class MNN_PUBLIC ExpertScheduler {
public:
    // Borrowed destination addresses in file order. Capacities are shared per slot size.
    using SlotStorage = std::array<void*, kRecordSliceMax>;
    using SliceSizes = std::array<int64_t, kRecordSliceMax>;

    // Optional backend-owned backing. Calls run under mutex and must not reenter.
    struct SlotProvider {
        virtual bool allocateSlot(int slot, SlotStorage& storage) = 0;
        virtual void releaseSlot(int slot) = 0;
    };

    ExpertScheduler(const ExpertWeightReader& source, int ioThreads);
    ~ExpertScheduler();
    using Lease = uint64_t;
    Lease acquireLeaseBlocked();
    // Apply limits only after the previous lease has retired GPU work and drained IO.
    Lease acquireLeaseBlocked(int largeLimit, int smallLimit);
    void releaseLease(Lease token);
    void retireBatch(Lease token, const std::vector<int>& retired);

    // Slot views, bank metadata and the file are configured before execution and
    // kept stable while workers can read them. The backend holds mutex for compound
    // operations spanning this state and its own metadata.
    void configureSlots(int largeSlots, int smallSlots, const SliceSizes& largeSizes, const SliceSizes& smallSizes,
                        SlotProvider* provider = nullptr);
    void setSlotStorage(int slot, const SlotStorage& storage);
    bool addBankLocked(const PackedBank& record, const SliceSizes& sliceSizes);
    void setNoCache(bool enable);

    // Resolve hits first so the backend can pipeline large groups of misses with GPU work.
    void resolveWave(Lease token, const ExpertBatch& batch, std::vector<int>& entrySlot,
                     std::vector<int>& missExperts, std::vector<int>& pinned);
    // prepare runs on the caller after publishing IO and before joining it. It may
    // prepare independent work but must not consume slots or reenter the scheduler.
    ErrorCode fillWave(Lease token, const ExpertBatch& batch, std::vector<int>& entrySlot,
                       const std::vector<int>& misses, std::vector<int>& pinned, int prefetchBank,
                       const std::function<void()>& prepare = {});
    // Append newly pinned slots in request order. Earlier batches may still be in use.
    ErrorCode fillExperts(Lease token, const ExpertBatch& demand, std::vector<int>& pinned,
                          const ExpertBatch& prefetch = {-1, nullptr, 0},
                          const std::function<void()>& prepare = {});
    void startPrefetch(Lease token, const ExpertBatch& batch);
    void cancelUnneededPrefetch(Lease token, int firstBank, int secondBank, const std::vector<int>& realExperts);
    int slotCount(int bank) const;
    bool canHandoff(int bank, int nextBank, size_t count) const;
    bool isSmallSlot(int slot) const { return slot >= largeCount; }
    bool splitSlots() const { return size_t(largeCount) < slots.size(); }

    mutable std::mutex mutex;

private:
    const ExpertWeightReader& reader;
    enum { NeedLoad = -1, Prefetching = -2 };
    int awaitPrefetchAndPin(Lease token, int bank, int expert);
    bool readPacked(int bank, int expert, int slot);

    enum State { Free, Filling, Ready, InFlight, Reusable };

    struct Slot {
        State state = Free;
        bool tracked = false;
        int bank = -1;
        int expert = -1;
        // Tie-break among reusable slots with equal frequency.
        uint64_t used = 0;
        SlotStorage storage{};
    };
    struct Bank {
        const PackedBank* record = nullptr;
        SliceSizes sliceSizes{};
        std::vector<uint16_t> freq;
        std::vector<int> slotOf;
        bool isSmall = false;
    };

    int findResidentLocked(int bank, int expert) const;
    void trackLocked(int slotIndex);
    void pinLocked(int slotIndex);
    void clearSlotKey(int slotIndex);
    void setSlotKey(int slotIndex, int bank, int expert);
    int claimLocked(bool wantSmall);

    std::vector<Slot> slots;
    std::vector<int> touched;
    std::vector<Bank> banks;
    SliceSizes largeCapacities{}, smallCapacities{};
    int largeCount = 0;
    int activeLarge = 0, activeSmall = 0;
    SlotProvider* slotProvider = nullptr;
    Lease lease = 0;
    std::condition_variable released;
    Lease generation = 0;
    uint64_t clock = 0;
    int noCacheState = -1;

    struct PrefetchItem {
        PrefetchItem(int bank, int expert, int slot) : bank(bank), expert(expert), slot(slot) {}
        const int bank;
        const int expert;
        const int slot;
        enum Status { Queued, Running, Done, Cancelled };
        Status status = Queued;
    };
    class PreadWorkerPool;
    std::vector<std::shared_ptr<PrefetchItem>> activePrefetch;
    int activePrefetchPending = 0;
    std::condition_variable prefetchDoneCv;

    void finishPrefetchLocked();
    void cancelQueuedItemLocked(PrefetchItem& item);
    void drainPrefetchLocked(std::unique_lock<std::mutex>& lock);
    void preparePrefetchLocked(const ExpertBatch& batch,
                               std::vector<std::function<void()>>& tasks);
    std::function<void()> makePrefetchTask(std::shared_ptr<PrefetchItem> itemPtr);
    // Joined before any bookkeeping, file handles or non-owning views are destroyed.
    std::unique_ptr<PreadWorkerPool> preadPool;
};

} // namespace MNN
#endif
#endif
