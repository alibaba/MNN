// HexagonRuntime.hpp
#ifndef HexagonRuntime_hpp
#define HexagonRuntime_hpp

#include "core/Backend.hpp"
#include "HexagonCommandStatus.hpp"
#include "HexagonFunctions.hpp"
#include "core/OpCommonUtils.hpp"
#include "backend/hexagon/htp-ops-lib/include/htp_command.h"
#include "core/BufferAllocator.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>
namespace MNN {
// Owns the FastRPC driver interface (libcdsprpc.so) and embedded DSP host
// dispatch pointers. Managed via a weak_ptr singleton and held by every
// HexagonRuntime; the last runtime destruction releases libcdsprpc.so.
// (defined in HexagonRuntime.cpp)
struct HexagonContext;
class HexagonWeightCache;
struct HexagonBuffer {
public:
    void* ptr;
    int fd;
    size_t size;
    bool lazyMap = false;
    bool mapped = false;
    // Lazy-map buffers only: host wrote since last DSP invalidation.
    bool hostDirty = true;
#ifdef MNN_HEXAGON_ASAN
    size_t requestedSize = 0;
    size_t guardSize = 0;
    uint8_t guardValue = 0;
#endif
};
struct HexagonInfo {
    int vectorSize = 0;
    int EP = 0;
    int LP = 0;
    int HP = 0;
    int vtcmSize = 0;
    int maxThreads = 0;
    float flops[6] = {0.0f}; // 32, 64, 128, 256, 512, 1024
    int hvxArch = 0;
    int reserved[6] = {0};     // getInfo words 13..18
    uint32_t capabilities = 0; // DSPCapability bits, getInfo word 19 (0 for skels that predate it)
};
class HexagonRuntime : public Runtime {
public:
    HexagonRuntime(const Backend::Info& info);
    virtual ~HexagonRuntime();

    virtual Backend* onCreate(const BackendConfig* config = nullptr, Backend* origin = nullptr) const override;
    virtual void onGabageCollect(int level) override;
    virtual bool onCheckInfo(Backend::Info& info) const override;
    // Skel capabilities are read directly from info().capabilities (see enum DSPCapability).
    virtual CompilerType onGetCompilerType() const override { return Compiler_Loop; }
    virtual float onGetMemoryInMB() override;
    virtual void onConcurrencyBegin() const override;
    virtual void onConcurrencyEnd() const override;
    friend class HexagonBackend;
    const HexagonInfo& info() const {
        return mInfo;
    }
    bool isAvailable() const {
        return mAvailable;
    }
    static const HexagonFunctions* getDstFunctions();
#ifdef MNN_HEXAGON_ASAN
    static std::shared_ptr<BufferAllocator> asanWrapAllocator(std::shared_ptr<BufferAllocator> allocator, const char* tag);
    static size_t asanPreciseGuardSize();
    static void asanRegisterRange(const void* owner, const MemChunk& chunk, size_t requestedSize, size_t guardSize, const char* tag);
    static void asanUnregisterRange(const void* owner, const MemChunk& chunk);
    static void asanClearRanges(const void* owner);
#endif
    MemChunk allocCommandSlot(int size) const;
    void freeCommandSlot(const MemChunk& chunk) const;
    bool pushCommand(const MemChunk& cmdChunk, int cmdSize, bool needCopy, bool dirty) const;
    // Submit queued commands and sync ranges; on failure drops pending group and latches dspFailed().
    bool flushCommand() const;
    bool dspFailed() const {
        return mDspFailed;
    }
    void latchCommandStatus(int status) const;
    int consumeCommandStatus() const;
    void markHostInput(int fd, int offset, int size) const;
    void markHostOutput(int fd, int offset, int size) const;
    void markHexagonOutput(int fd, int offset, int size) const;
    bool hasPendingHexagonWrite(int fd, int offset, int size) const;
    // Drop hazard records fully contained in [offset, offset+size) of fd after writeback.
    void clearPendingHexagonWrite(int fd, int offset, int size) const;
    void trackHostUploadRange(int fd, int offset, int size) const;
    void clearTrackedHostUploadRanges() const;
    // Flush dirty DSP L2 lines overlapping the 64B-aligned range before a direct host write.
    bool prepareHostWrite(int fd, int offset, int size) const;
    // Physical slot (fd, offset, paddedSize) + logical shape (n, c, hw); shared across backends on mDynamicBuffer.
    typedef std::tuple<int, int, int, int, int, int> ZeroedHostWriteKey;
    bool hasZeroedHostWrite(const ZeroedHostWriteKey& key) const;
    void markZeroedHostWrite(const ZeroedHostWriteKey& key) const;
    void invalidateZeroedHostWrites(int fd, int offset, int size, const ZeroedHostWriteKey* keep = nullptr) const;
    void clearZeroedHostWrites() const;
    bool hasPendingCommand() const;
    // Whether a queued (not yet flushed) command reads or writes any byte of [offset, offset + size) in fd.
    bool pendingCommandTouches(int fd, int offset, int size) const;
    int commandSerial() const;
    // Runs fn(begin, end) across [0, count) using a lazily created CPU worker pool.
    // maxThreads <= 0 uses the runtime default (up to 8 threads).
    void parallelFor(int count, int chunkSize, const std::function<void(int, int)>& fn, int maxThreads = 0) const;
    HexagonWeightCache* weightCache() const;
    void flushWeightCache() const;
#ifdef MNN_HEXAGON_ASAN
    bool asanCheckAllBuffers(const char* tag) const;
#endif
#ifdef MNN_GPU_TIME_PROFILE
    void recordCopyBuffer(int direction, size_t bytes, uint64_t us, uint64_t flushUs) const;
#endif
private:
    struct SyncTensorRecord {
        int fd = -1;
        int offset = 0;
        int size = 0;
    };
    struct PendingOutputHashSlot {
        uint32_t gen = 0;
        uint32_t zeroGen = 0;
        int fd = -1;
        int offset = 0;
        int size = 0;
    };
    static constexpr size_t kPendingOutputHashSlots = 2048;
    void addSyncRecord(std::vector<SyncTensorRecord>& records, int fd, int offset, int size) const;
    void rebuildPendingOutputHash() const;
    void resetPendingOutputHash() const;
    // Unmap all retained lazy-weight DSP mappings before weight allocators are released.
    void releaseWeightMaps() const;

    // Keeps the host-side DSP libraries loaded for this runtime's lifetime;
    // released (dlclose) when the last runtime is destroyed.
    std::shared_ptr<HexagonContext> mLib;
    std::shared_ptr<BufferAllocator> mStaticAlloc;
    std::shared_ptr<BufferAllocator> mCommandAlloc;
    std::shared_ptr<BufferAllocator> mWeightAlloc;
    std::shared_ptr<BufferAllocator> mLazyWeightAlloc;
    mutable SingleBufferWithAllocator mDynamicBuffer;
    HexagonInfo mInfo;
    bool mSessionAcquired = false;
    bool mAvailable = false;
    bool mRegisteredW8A8Runtime = false;
    // Only instantiated when the backend is built with MNN_HEXAGON_APP_POWER_HOLD (the Android app).
    // Kept declared unconditionally so the class layout does not depend on that flag.
    struct PowerIdleKeeper;
    std::unique_ptr<PowerIdleKeeper> mPowerKeeper;
    struct WeightWorkerPool;
    mutable std::mutex mWeightWorkersMutex;
    mutable std::unique_ptr<WeightWorkerPool> mWeightWorkers;
    std::unique_ptr<HexagonWeightCache> mWeightCache;
    mutable DSPCommandGroup* mCommandGroup = nullptr;
    mutable int mCommandGroupCount = 0;
    mutable int mCommandSerial = 1;
    mutable MemChunk mCommandGroupChunk;
    mutable std::vector<MemChunk> mQueuedCommandChunks;
    mutable std::vector<SyncTensorRecord> mPendingHostInputs;
    mutable std::vector<SyncTensorRecord> mPendingHostOutputs;
    mutable std::vector<SyncTensorRecord> mPendingHexagonOutputs;
    mutable std::vector<SyncTensorRecord> mTrackedHostUploadRanges;
    mutable std::vector<PendingOutputHashSlot> mPendingHexagonOutputHash;
    mutable uint32_t mPendingHexagonOutputGen = 1;
    mutable size_t mPendingHexagonOutputHashCount = 0;
    mutable std::vector<ZeroedHostWriteKey> mZeroedHostWrites;
    mutable uint32_t mZeroedHostWriteGen = 1;
    mutable bool mDspFailed = false;
    mutable std::vector<HexagonBuffer*> mCommandWeightBuffers;
    mutable size_t mCommandWeightBytes = 0;
    mutable HexagonCommandStatus mCommandStatus;
#ifdef MNN_GPU_TIME_PROFILE
    mutable MemChunk mProfileChunk;
    mutable int mProfileFlushCount = 0;
    mutable int mProfileSyncOnlyFlushCount = 0;
    mutable int mProfileCommandCount = 0;
    mutable int mProfileDirtyCommandCount = 0;
    mutable int mProfileCopiedCommandCount = 0;
    mutable int mProfileMaxCommandsPerFlush = 0;
    mutable uint64_t mProfileCopyUs[4] = {0, 0, 0, 0};
    mutable uint64_t mProfileCopyFlushUs[4] = {0, 0, 0, 0};
    mutable uint64_t mProfileCopyBytes[4] = {0, 0, 0, 0};
    mutable int mProfileCopyCalls[4] = {0, 0, 0, 0};
#endif
};

class HexagonRuntimeCreator : public RuntimeCreator {
public:
    virtual Runtime* onCreate(const Backend::Info& info) const override;
    virtual bool onValid(Backend::Info& info) const override;
    virtual bool onSetQuantInfo(const Op* op, const std::vector<Tensor*>& inputs,
                                const std::vector<Tensor*>& outputs) const override;
};

} // namespace MNN

#endif
