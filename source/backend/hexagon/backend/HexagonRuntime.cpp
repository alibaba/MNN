#include "HexagonCommand.hpp"
// HexagonRuntime.cpp
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <MNN/MNNDefine.h>
#include "HexagonRuntime.hpp"
#include "HexagonQuantization.hpp"
#include "HexagonBackend.hpp"
#include "HexagonWeightCache.hpp"
#include "core/TensorUtils.hpp"
#include "dsprpc_interface.h"
#include "dsp_op_name.h"
#include "htp_ops_embedded_host.h"
#include "schema/current/Command_generated.h"

namespace MNN {
static constexpr size_t MAX_MSG_SIZE = 65536;
static constexpr int gCommandGroupCapacity = 4096;
static constexpr int gCommandEntrySize = 3;
static std::atomic<int> gActiveW8A8RuntimeCount{0};

static std::mutex& dspMappedBuffersMutex() {
    static std::mutex mutex;
    return mutex;
}

static std::vector<HexagonBuffer*>& dspMappedBuffers() {
    static std::vector<HexagonBuffer*> buffers;
    return buffers;
}

static std::unordered_map<int, HexagonBuffer*>& dspBuffersByFd() {
    static std::unordered_map<int, HexagonBuffer*> buffers;
    return buffers;
}

static void registerDspMappedBuffer(HexagonBuffer* buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(dspMappedBuffersMutex());
    dspMappedBuffers().push_back(buffer);
    dspBuffersByFd()[buffer->fd] = buffer;
}

static void unregisterDspMappedBuffer(HexagonBuffer* buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(dspMappedBuffersMutex());
    auto& buffers = dspMappedBuffers();
    buffers.erase(std::remove(buffers.begin(), buffers.end(), buffer), buffers.end());
    dspBuffersByFd().erase(buffer->fd);
}

static std::vector<HexagonBuffer*> snapshotDspMappedBuffers() {
    std::lock_guard<std::mutex> lock(dspMappedBuffersMutex());
    return dspMappedBuffers();
}

static HexagonBuffer* findDspBuffer(int fd) {
    std::lock_guard<std::mutex> lock(dspMappedBuffersMutex());
    auto iter = dspBuffersByFd().find(fd);
    return iter == dspBuffersByFd().end() ? nullptr : iter->second;
}

class HexagonMmapManager {
public:
    static HexagonMmapManager& instance() {
        static HexagonMmapManager manager;
        return manager;
    }

    bool map(int domain, HexagonBuffer* buffer) {
        if (buffer == nullptr || buffer->ptr == nullptr || buffer->fd < 0 || buffer->size == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        auto iter = mRecords.find(buffer->fd);
        if (iter != mRecords.end()) {
            auto& record = iter->second;
            if (record.domain == domain && record.ptr == buffer->ptr && record.size == buffer->size) {
                record.refCount++;
                return true;
            }
            MNN_ERROR("[Hexagon] fastrpc mmap conflict fd=%d old(domain=%d,ptr=%p,size=%zu) new(domain=%d,ptr=%p,size=%zu)\n",
                      buffer->fd, record.domain, record.ptr, record.size, domain, buffer->ptr, buffer->size);
            return false;
        }

        int err = fastrpc_mmap(domain, buffer->fd, buffer->ptr, 0, buffer->size, FASTRPC_MAP_FD);
        if (err != 0) {
            FUNC_PRINT(err);
            MNN_PRINT("size=%zu in %s, %d \n", buffer->size, __func__, __LINE__);
            return false;
        }
        MmapRecord record;
        record.domain = domain;
        record.ptr = buffer->ptr;
        record.size = buffer->size;
        record.refCount = 1;
        mRecords[buffer->fd] = record;
        return true;
    }

    void unmap(int domain, HexagonBuffer* buffer) {
        if (buffer == nullptr || buffer->fd < 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        auto iter = mRecords.find(buffer->fd);
        if (iter == mRecords.end()) {
            return;
        }
        auto& record = iter->second;
        if (record.domain != domain || record.ptr != buffer->ptr || record.size != buffer->size) {
            MNN_ERROR("[Hexagon] fastrpc munmap conflict fd=%d old(domain=%d,ptr=%p,size=%zu) new(domain=%d,ptr=%p,size=%zu)\n",
                      buffer->fd, record.domain, record.ptr, record.size, domain, buffer->ptr, buffer->size);
            return;
        }
        record.refCount--;
        if (record.refCount <= 0) {
            fastrpc_munmap(record.domain, buffer->fd, record.ptr, record.size);
            mRecords.erase(iter);
        }
    }

    void unmapAll() {
        std::lock_guard<std::mutex> lock(mMutex);
        for (auto& iter : mRecords) {
            auto fd = iter.first;
            auto& record = iter.second;
            fastrpc_munmap(record.domain, fd, record.ptr, record.size);
        }
        mRecords.clear();
    }

private:
    struct MmapRecord {
        int domain = 0;
        void* ptr = nullptr;
        size_t size = 0;
        int refCount = 0;
    };

    std::mutex mMutex;
    std::unordered_map<int, MmapRecord> mRecords;
};

static HexagonMmapManager& gMmapManager() {
    return HexagonMmapManager::instance();
}

#ifdef MNN_HEXAGON_ASAN
static constexpr size_t gHexagonAsanGuardSize = 4096;
static constexpr size_t gHexagonAsanPreciseGuardSize = 256;
static constexpr size_t gHexagonAsanPageSize = 4096;
static constexpr uint8_t gHexagonAsanGuardValue = 0x7b;

struct HexagonAsanRangeRecord {
    const void* owner = nullptr;
    void* base = nullptr;
    size_t offset = 0;
    size_t requestedSize = 0;
    size_t guardSize = 0;
    const char* tag = nullptr;
};

static std::vector<HexagonAsanRangeRecord>& hexagonAsanRanges() {
    static std::vector<HexagonAsanRangeRecord> ranges;
    return ranges;
}

static bool hexagonAsanInitGuard(HexagonBuffer* buffer) {
    if (buffer == nullptr || buffer->ptr == nullptr || buffer->guardSize == 0) {
        return true;
    }
    auto guard = static_cast<uint8_t*>(buffer->ptr) + buffer->requestedSize;
    ::memset(guard, buffer->guardValue, buffer->guardSize);
    return true;
}

static bool hexagonAsanCheckGuard(const HexagonBuffer* buffer, const char* tag) {
    if (buffer == nullptr || buffer->ptr == nullptr || buffer->guardSize == 0) {
        return true;
    }
    const auto guard = static_cast<const uint8_t*>(buffer->ptr) + buffer->requestedSize;
    for (size_t i = 0; i < buffer->guardSize; ++i) {
        if (guard[i] != buffer->guardValue) {
            MNN_ERROR("[MNN::Hexagon][ASAN] buffer guard corrupted: tag=%s fd=%d requested=%zu mapped=%zu guardOffset=%zu expected=0x%x got=0x%x\n",
                      tag != nullptr ? tag : "", buffer->fd, buffer->requestedSize, buffer->size, i,
                      (unsigned)buffer->guardValue, (unsigned)guard[i]);
            return false;
        }
    }
    return true;
}

static uint8_t* hexagonAsanRangeGuardPtr(const HexagonAsanRangeRecord& record) {
    auto buffer = static_cast<HexagonBuffer*>(record.base);
    if (buffer == nullptr || buffer->ptr == nullptr) {
        return nullptr;
    }
    return static_cast<uint8_t*>(buffer->ptr) + record.offset + record.requestedSize;
}

static bool hexagonAsanCheckRange(const HexagonAsanRangeRecord& record, const char* checkTag) {
    auto guard = hexagonAsanRangeGuardPtr(record);
    if (guard == nullptr || record.guardSize == 0) {
        return true;
    }
    for (size_t i = 0; i < record.guardSize; ++i) {
        if (guard[i] != gHexagonAsanGuardValue) {
            auto buffer = static_cast<HexagonBuffer*>(record.base);
            MNN_ERROR("[MNN::Hexagon][ASAN] precise redzone corrupted: check=%s alloc=%s fd=%d offset=%zu requested=%zu guardOffset=%zu expected=0x%x got=0x%x\n",
                      checkTag != nullptr ? checkTag : "", record.tag != nullptr ? record.tag : "",
                      buffer != nullptr ? buffer->fd : -1, record.offset, record.requestedSize, i,
                      (unsigned)gHexagonAsanGuardValue, (unsigned)guard[i]);
            return false;
        }
    }
    return true;
}

static bool hexagonAsanCheckRanges(const void* owner, const char* tag) {
    bool valid = true;
    for (const auto& record : hexagonAsanRanges()) {
        if (owner != nullptr && record.owner != owner) {
            continue;
        }
        if (!hexagonAsanCheckRange(record, tag)) {
            valid = false;
        }
    }
    return valid;
}

static void hexagonAsanRegisterRange(const void* owner, const MemChunk& chunk, size_t requestedSize,
                                     size_t guardSize, const char* tag) {
    if (chunk.first == nullptr || requestedSize == 0 || guardSize == 0) {
        return;
    }
    HexagonAsanRangeRecord record;
    record.owner = owner;
    record.base = chunk.first;
    record.offset = chunk.second;
    record.requestedSize = requestedSize;
    record.guardSize = guardSize;
    record.tag = tag;
    auto guard = hexagonAsanRangeGuardPtr(record);
    if (guard == nullptr) {
        return;
    }
    ::memset(guard, gHexagonAsanGuardValue, guardSize);
    hexagonAsanRanges().emplace_back(record);
}

static void hexagonAsanUnregisterRange(const void* owner, const MemChunk& chunk) {
    auto& ranges = hexagonAsanRanges();
    for (auto iter = ranges.begin(); iter != ranges.end(); ++iter) {
        if (iter->owner == owner && iter->base == chunk.first && iter->offset == chunk.second) {
            hexagonAsanCheckRange(*iter, "free");
            ranges.erase(iter);
            return;
        }
    }
}

static void hexagonAsanClearRanges(const void* owner) {
    auto& ranges = hexagonAsanRanges();
    ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [owner](const HexagonAsanRangeRecord& record) {
        return owner == nullptr || record.owner == owner;
    }), ranges.end());
}

class HexagonAsanBufferAllocator : public BufferAllocator {
public:
    HexagonAsanBufferAllocator(std::shared_ptr<BufferAllocator> parent, const char* tag) : mParent(parent), mTag(tag) {
        syncTotalSize();
    }
    ~HexagonAsanBufferAllocator() override {
        hexagonAsanCheckRanges(this, "allocator destroy");
        hexagonAsanClearRanges(this);
    }

    MemChunk alloc(size_t size, bool separate = false, size_t align = 0) override {
        if (mParent == nullptr) {
            return MemChunk();
        }
        if (size > static_cast<size_t>(-1) - gHexagonAsanPreciseGuardSize) {
            MNN_ERROR("[MNN::Hexagon][ASAN] precise allocation overflow: size=%zu guard=%zu tag=%s\n",
                      size, gHexagonAsanPreciseGuardSize, mTag != nullptr ? mTag : "");
            return MemChunk();
        }
        auto chunk = mParent->alloc(size + gHexagonAsanPreciseGuardSize, separate, align);
        if (!chunk.invalid()) {
            hexagonAsanRegisterRange(this, chunk, size, gHexagonAsanPreciseGuardSize, mTag);
        }
        syncTotalSize();
        return chunk;
    }

    bool free(MemChunk chunk) override {
        hexagonAsanUnregisterRange(this, chunk);
        bool result = mParent != nullptr && mParent->free(chunk);
        syncTotalSize();
        return result;
    }

    void release(bool allRelease = true) override {
        hexagonAsanCheckRanges(this, "allocator release");
        hexagonAsanClearRanges(this);
        if (mParent != nullptr) {
            mParent->release(allRelease);
        }
        syncTotalSize();
    }

    void barrierBegin() override {
        if (mParent != nullptr) {
            mParent->barrierBegin();
        }
    }
    void barrierEnd() override {
        if (mParent != nullptr) {
            mParent->barrierEnd();
        }
        syncTotalSize();
    }
    void beginGroup() override {
        if (mParent != nullptr) {
            mParent->beginGroup();
        }
    }
    void endGroup() override {
        if (mParent != nullptr) {
            mParent->endGroup();
        }
    }
    void reset() override {
        hexagonAsanCheckRanges(this, "allocator reset");
        hexagonAsanClearRanges(this);
        if (mParent != nullptr) {
            mParent->reset();
        }
        syncTotalSize();
    }
    ErrorCode compute() override {
        if (mParent == nullptr) {
            return NO_ERROR;
        }
        auto code = mParent->compute();
        syncTotalSize();
        return code;
    }
    ErrorCode apply() override {
        if (mParent == nullptr) {
            return NO_ERROR;
        }
        auto code = mParent->apply();
        syncTotalSize();
        return code;
    }
    void sync() override {
        if (mParent != nullptr) {
            mParent->sync();
        }
    }

private:
    void syncTotalSize() {
        mTotalSize = mParent != nullptr ? mParent->totalSize() : 0;
    }

    std::shared_ptr<BufferAllocator> mParent;
    const char* mTag = nullptr;
};
#endif

// Wraps the static pool for direct host-writable allocations (mPageTable, KV pages, constants,
// staging, STATIC tensors). Flushes dirty DSP L2 lines from recycled mDynamicBuffer slices before
// returning the chunk so they cannot later evict onto host writes.
class HexagonHostSafeAllocator : public BufferAllocator {
public:
    HexagonHostSafeAllocator(std::shared_ptr<BufferAllocator> parent, const HexagonRuntime* runtime)
        : mParent(std::move(parent)), mRuntime(runtime) {
        syncTotalSize();
    }

    MemChunk alloc(size_t size, bool separate = false, size_t align = 0) override {
        if (mParent == nullptr) {
            return MemChunk();
        }
        auto chunk = mParent->alloc(size, separate, align);
        if (!chunk.invalid() && chunk.first != nullptr && mRuntime != nullptr && size > 0 &&
            size <= static_cast<size_t>(INT_MAX)) {
            const auto dev = HexagonBackend::getDevicePtr(chunk);
            if (!mRuntime->prepareHostWrite(dev.first, dev.second, static_cast<int>(size))) {
                mParent->free(chunk);
                syncTotalSize();
                return MemChunk();
            }
        }
        syncTotalSize();
        return chunk;
    }

    bool free(MemChunk chunk) override {
        bool result = mParent != nullptr && mParent->free(chunk);
        syncTotalSize();
        return result;
    }

    void release(bool allRelease = true) override {
        if (mParent != nullptr) {
            mParent->release(allRelease);
        }
        syncTotalSize();
    }

    void barrierBegin() override {
        if (mParent != nullptr) {
            mParent->barrierBegin();
        }
    }
    void barrierEnd() override {
        if (mParent != nullptr) {
            mParent->barrierEnd();
        }
        syncTotalSize();
    }
    void beginGroup() override {
        if (mParent != nullptr) {
            mParent->beginGroup();
        }
    }
    void endGroup() override {
        if (mParent != nullptr) {
            mParent->endGroup();
        }
    }
    void reset() override {
        if (mParent != nullptr) {
            mParent->reset();
        }
        syncTotalSize();
    }
    ErrorCode compute() override {
        if (mParent == nullptr) {
            return NO_ERROR;
        }
        auto code = mParent->compute();
        syncTotalSize();
        return code;
    }
    ErrorCode apply() override {
        if (mParent == nullptr) {
            return NO_ERROR;
        }
        auto code = mParent->apply();
        syncTotalSize();
        return code;
    }
    void sync() override {
        if (mParent != nullptr) {
            mParent->sync();
        }
    }

private:
    void syncTotalSize() {
        mTotalSize = mParent != nullptr ? mParent->totalSize() : 0;
    }

    std::shared_ptr<BufferAllocator> mParent;
    const HexagonRuntime* mRuntime = nullptr;
};

class HexagonAllocator : public BufferAllocator::Allocator {
public:
    explicit HexagonAllocator(bool lazyMap = false) : mLazyMap(lazyMap) {}
    virtual ~ HexagonAllocator() = default;
    virtual MemChunk onAlloc(size_t size, size_t align) override {
#ifdef MNN_HEXAGON_ASAN
        if (size > static_cast<size_t>(-1) - gHexagonAsanGuardSize) {
            MNN_ERROR("[MNN::Hexagon][ASAN] allocation size overflow: size=%zu guard=%zu\n", size, gHexagonAsanGuardSize);
            return MemChunk((void*)nullptr);
        }
        const size_t requestedSize = size;
        const size_t guardedSize = size + gHexagonAsanGuardSize;
        if (guardedSize > static_cast<size_t>(-1) - (gHexagonAsanPageSize - 1)) {
            MNN_ERROR("[MNN::Hexagon][ASAN] mapped size overflow: size=%zu guard=%zu page=%zu\n",
                      size, gHexagonAsanGuardSize, gHexagonAsanPageSize);
            return MemChunk((void*)nullptr);
        }
        const size_t mappedSize = ((guardedSize + gHexagonAsanPageSize - 1) / gHexagonAsanPageSize) * gHexagonAsanPageSize;
#else
        const size_t mappedSize = size;
#endif
        void * data = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, mappedSize);
        if (nullptr == data) {
            FUNC_PRINT(1);
            return MemChunk((void*)nullptr);
        }
        auto fd = rpcmem_to_fd(data);
        if (fd == -1) {
            FUNC_PRINT(1);
            rpcmem_free(data);
            return MemChunk((void*)nullptr);
        }
        auto buf = new HexagonBuffer;
        buf->ptr = data;
        buf->fd = fd;
        buf->size = mappedSize;
        buf->lazyMap = mLazyMap;
#ifdef MNN_HEXAGON_ASAN
        buf->requestedSize = requestedSize;
        buf->guardSize = mappedSize - requestedSize;
        buf->guardValue = gHexagonAsanGuardValue;
        hexagonAsanInitGuard(buf);
#endif
        if (!buf->lazyMap && !gMmapManager().map(CDSP_DOMAIN_ID, buf)) {
            rpcmem_free(data);
            delete buf;
            return MemChunk((void*)nullptr);
        }
        buf->mapped = !buf->lazyMap;
        registerDspMappedBuffer(buf);
//        MNN_PRINT("[Hexagon] Alloc %d, size=%d\n", buf->fd, buf->size);
        return buf;
    }
    virtual void onRelease(MemChunk ptr) override {
        auto buf = (HexagonBuffer*)ptr.first;
        if (buf == nullptr) {
            return;
        }
//        MNN_PRINT("[Hexagon] Free %d, size=%d\n", buf->fd, buf->size);
        unregisterDspMappedBuffer(buf);
#ifdef MNN_HEXAGON_ASAN
        hexagonAsanCheckGuard(buf, "release");
#endif
        if (buf->mapped) {
            gMmapManager().unmap(CDSP_DOMAIN_ID, buf);
            buf->mapped = false;
        }
        rpcmem_free(buf->ptr);
        delete buf;
    }
private:
    bool mLazyMap = false;
};

// Host-side DSP backend context: owns the FastRPC driver interface and
// embedded host stub dispatch pointers.
struct HexagonContext {
    std::shared_ptr<DspRpcInterface> rpc;
    bool init = false;
    int(*getHtpInfo)(int fd, int offset) = nullptr;
    int(*getHtpInfoProfile)(int fd, int offset) = nullptr;
    int(*powerAcquire)() = nullptr;
    int(*powerRelease)() = nullptr;
    HexagonFunctions functions{};
    ~HexagonContext();
};

// LibWrapper mechanism (mirrors QNNBackend's QNNLibWrapper): the host-side DSP
// libraries are loaded on demand and dlclose-d when the last HexagonRuntime
// (i.e. the last shared_ptr holder of HexagonContext) is destroyed.
static std::recursive_mutex& hexagonLibMutex() {
    static std::recursive_mutex mutex;
    return mutex;
}
static std::weak_ptr<HexagonContext>& weakHexagonLib() {
    static std::weak_ptr<HexagonContext>* weakLib = new std::weak_ptr<HexagonContext>;
    return *weakLib;
}
// Non-owning pointer to the currently alive wrapper, guarded by hexagonLibMutex().
// Used across the backend (getDstFunctions/flushCommand/...) while a runtime is alive.
static HexagonContext* gActiveHexagonContext = nullptr;

static HexagonContext* getContext() {
    std::lock_guard<std::recursive_mutex> lock(hexagonLibMutex());
    return gActiveHexagonContext;
}

static std::shared_ptr<HexagonContext> getOrCreateHexagonLib() {
    std::lock_guard<std::recursive_mutex> lock(hexagonLibMutex());
    auto lib = weakHexagonLib().lock();
    if (lib) {
        return lib;
    }
    lib = std::make_shared<HexagonContext>();
    lib->rpc = std::make_shared<DspRpcInterface>();
    if (!lib->rpc->valid()) {
        MNN_ERROR("[MNN::Hexagon] Open libcdsprpc.so failed\n");
        return nullptr;
    }
    dsprpc_interface_set_active(lib->rpc);
    lib->getHtpInfo = &mnn_htp_rpc_getInfo;
    lib->getHtpInfoProfile = &mnn_htp_rpc_getInfoProfile;
    lib->powerAcquire = &mnn_htp_rpc_power_acquire;
    lib->powerRelease = &mnn_htp_rpc_power_release;
    lib->functions.execute_command_group = &mnn_htp_rpc_execute_command_group;
    lib->functions.execute_command_group_profile = &mnn_htp_rpc_execute_command_group_profile;
    lib->functions.power_acquire = lib->powerAcquire;
    lib->functions.power_release = lib->powerRelease;
    lib->init = true;
    weakHexagonLib() = lib;
    gActiveHexagonContext = lib.get();
    return lib;
}

HexagonContext::~HexagonContext() {
    std::lock_guard<std::recursive_mutex> lock(hexagonLibMutex());
    if (gActiveHexagonContext == this) {
        gActiveHexagonContext = nullptr;
    }
    getHtpInfo = nullptr;
    getHtpInfoProfile = nullptr;
    powerAcquire = nullptr;
    powerRelease = nullptr;
    functions = HexagonFunctions();
    dsprpc_interface_clear_active(rpc.get());
    rpc.reset();
}

static int gDspSessionRefCount = 0;
static int gDspPowerRefCount = 0;

static std::mutex& dspSessionMutex() {
    static std::mutex mutex;
    return mutex;
}

static void closeDspSessionLocked(HexagonContext* context);

static bool openDspSessionLocked(HexagonContext* context) {
    if (context == nullptr || !context->init) {
        return false;
    }
    int err = mnn_htp_open_dsp_session(CDSP_DOMAIN_ID, 1);
    if (err != 0) {
        FUNC_PRINT(err);
        return false;
    }
    err = mnn_htp_init_backend();
    if (err != 0) {
        FUNC_PRINT(err);
        closeDspSessionLocked(context);
        return false;
    }
    return true;
}

static void closeDspSessionLocked(HexagonContext* context) {
    gMmapManager().unmapAll();
    if (context != nullptr && context->init) {
        mnn_htp_close_dsp_session();
    }
}

static bool ensureDspSessionOnCurrentThreadLocked(HexagonContext* context) {
    return context != nullptr && context->init && gDspSessionRefCount > 0;
}

static bool acquireDspPowerLocked(HexagonContext* context) {
    if (!ensureDspSessionOnCurrentThreadLocked(context) || context->powerAcquire == nullptr) {
        return false;
    }
    if (gDspPowerRefCount > 0) {
        ++gDspPowerRefCount;
        return true;
    }
    int err = context->powerAcquire();
    if (err != 0) {
        MNN_ERROR("[Hexagon] failed to acquire DSP power: %d\n", err);
        return false;
    }
    gDspPowerRefCount = 1;
    return true;
}

static void releaseDspPowerLocked(HexagonContext* context) {
    if (gDspPowerRefCount <= 0) {
        return;
    }
    --gDspPowerRefCount;
    if (gDspPowerRefCount > 0) {
        return;
    }
    if (ensureDspSessionOnCurrentThreadLocked(context) && context->powerRelease != nullptr) {
        int err = context->powerRelease();
        if (err != 0) {
            MNN_ERROR("[Hexagon] failed to release DSP power: %d\n", err);
        }
    }
}

static bool acquireDspPower(HexagonContext* context) {
    std::lock_guard<std::mutex> lock(dspSessionMutex());
    return acquireDspPowerLocked(context);
}

static void releaseDspPower(HexagonContext* context) {
    std::lock_guard<std::mutex> lock(dspSessionMutex());
    releaseDspPowerLocked(context);
}

// Keeps the DSP power vote across flushes and drops it once the DSP has been idle for
// kDspPowerIdleReleaseMs. Re-voting on every flush lets the cDSP clock fall between flushes; inside
// an app process this cut LLM decode throughput by ~40% (39 vs 66 tok/s on SM8850). Builds without
// MNN_HEXAGON_APP_POWER_HOLD (command line tools, servers) keep the original per-flush path.
static constexpr int kDspPowerIdleReleaseMs = 100;

struct HexagonRuntime::PowerIdleKeeper {
    explicit PowerIdleKeeper(HexagonContext* context) : mContext(context) {
    }
    ~PowerIdleKeeper() {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mStop = true;
        }
        mCond.notify_all();
        if (mWorker.joinable()) {
            mWorker.join();
        }
        if (mHeld) {
            releaseDspPower(mContext);
        }
    }
    void begin() {
        bool needNotify = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mBusy++;
            if (!mHeld) {
                mHeld = acquireDspPower(mContext);
                if (mHeld) {
                    mLastUse = std::chrono::steady_clock::now();
                    if (!mWorker.joinable()) {
                        mWorker = std::thread([this]() { run(); });
                    } else {
                        needNotify = true;
                    }
                }
            }
        }
        if (needNotify) {
            mCond.notify_all();
        }
    }
    void end() {
        std::lock_guard<std::mutex> lock(mMutex);
        mBusy--;
        mLastUse = std::chrono::steady_clock::now();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mMutex);
        while (!mStop) {
            if (!mHeld) {
                mCond.wait(lock);
                continue;
            }
            auto now = std::chrono::steady_clock::now();
            auto deadline = mLastUse + std::chrono::milliseconds(kDspPowerIdleReleaseMs);
            if (mBusy == 0 && now >= deadline) {
                releaseDspPower(mContext);
                mHeld = false;
                continue;
            }
            if (deadline <= now) {
                deadline = now + std::chrono::milliseconds(kDspPowerIdleReleaseMs);
            }
            mCond.wait_until(lock, deadline);
        }
    }

    HexagonContext* mContext;
    std::mutex mMutex;
    std::condition_variable mCond;
    std::thread mWorker;
    std::chrono::steady_clock::time_point mLastUse;
    int mBusy = 0;
    bool mHeld = false;
    bool mStop = false;
};

static bool acquireDspSession(HexagonContext* context) {
    std::lock_guard<std::mutex> lock(dspSessionMutex());
    if (context == nullptr || !context->init) {
        return false;
    }
    if (gDspSessionRefCount > 0) {
        ++gDspSessionRefCount;
        return true;
    }

    rpcmem_init();
    if (!openDspSessionLocked(context)) {
        rpcmem_deinit();
        return false;
    }
    gDspSessionRefCount = 1;
    return true;
}

static void releaseDspSession(HexagonContext* context) {
    std::lock_guard<std::mutex> lock(dspSessionMutex());
    if (gDspSessionRefCount <= 0) {
        return;
    }
    --gDspSessionRefCount;
    if (gDspSessionRefCount > 0) {
        return;
    }
    gDspPowerRefCount = 0;
    closeDspSessionLocked(context);
    rpcmem_deinit();
}

const HexagonFunctions* HexagonRuntime::getDstFunctions() {
    auto context = getContext();
    if (nullptr != context) {
        return &context->functions;
    }
    return nullptr;
}

MemChunk HexagonRuntime::allocCommandSlot(int size) const {
    MNN_ASSERT(size <= MAX_MSG_SIZE);
    return mCommandAlloc->alloc(size);
}

void HexagonRuntime::freeCommandSlot(const MemChunk& chunk) const {
    if (chunk.first == nullptr) {
        return;
    }
    mCommandAlloc->free(chunk);
}

void HexagonRuntime::addSyncRecord(std::vector<SyncTensorRecord>& records, int fd, int offset, int size) const {
    if (fd < 0 || size <= 0) {
        return;
    }
    for (const auto& record : records) {
        if (record.fd == fd && record.offset == offset && record.size == size) {
            return;
        }
    }
    SyncTensorRecord record;
    record.fd = fd;
    record.offset = offset;
    record.size = size;
    records.push_back(record);
}

void HexagonRuntime::markHostInput(int fd, int offset, int size) const {
    auto buffer = findDspBuffer(fd);
    if (buffer != nullptr && buffer->lazyMap) {
        // Lazy weight buffers are synced when they are mapped for a command group (pushCommand);
        // remember that the host rewrote this one so the next group re-invalidates it.
        buffer->hostDirty = true;
        return;
    }
    addSyncRecord(mPendingHostInputs, fd, offset, size);
}

void HexagonRuntime::markHostOutput(int fd, int offset, int size) const {
    addSyncRecord(mPendingHostOutputs, fd, offset, size);
}

static inline uint32_t hashSyncRecord(int fd, int offset, int size) {
    uint32_t h = static_cast<uint32_t>(fd) * 2654435761u;
    h ^= static_cast<uint32_t>(offset) * 2246822519u;
    h ^= static_cast<uint32_t>(size) * 3266489917u;
    h ^= h >> 16;
    return h;
}

void HexagonRuntime::resetPendingOutputHash() const {
    if (mPendingHexagonOutputHash.empty()) {
        mPendingHexagonOutputHash.resize(kPendingOutputHashSlots);
    }
    ++mPendingHexagonOutputGen;
    if (mPendingHexagonOutputGen == 0) {
        mPendingHexagonOutputGen = 1;
        for (auto& slot : mPendingHexagonOutputHash) {
            slot.gen = 0;
        }
    }
    mPendingHexagonOutputHashCount = 0;
}

void HexagonRuntime::rebuildPendingOutputHash() const {
    resetPendingOutputHash();
    const uint32_t gen = mPendingHexagonOutputGen;
    const size_t mask = kPendingOutputHashSlots - 1;
    for (const auto& record : mPendingHexagonOutputs) {
        if (mPendingHexagonOutputHashCount * 4 >= kPendingOutputHashSlots * 3) {
            break;
        }
        size_t idx = hashSyncRecord(record.fd, record.offset, record.size) & mask;
        while (mPendingHexagonOutputHash[idx].gen == gen) {
            idx = (idx + 1) & mask;
        }
        auto& dstSlot = mPendingHexagonOutputHash[idx];
        dstSlot.gen = gen;
        dstSlot.zeroGen = 0;
        dstSlot.fd = record.fd;
        dstSlot.offset = record.offset;
        dstSlot.size = record.size;
        ++mPendingHexagonOutputHashCount;
    }
}

void HexagonRuntime::markHexagonOutput(int fd, int offset, int size) const {
    if (fd >= 0 && size > 0) {
        if (mPendingHexagonOutputHash.empty()) {
            mPendingHexagonOutputHash.resize(kPendingOutputHashSlots);
        }
        if (mPendingHexagonOutputHashCount * 4 < kPendingOutputHashSlots * 3) {
            const uint32_t gen = mPendingHexagonOutputGen;
            const size_t mask = kPendingOutputHashSlots - 1;
            size_t idx = hashSyncRecord(fd, offset, size) & mask;
            while (mPendingHexagonOutputHash[idx].gen == gen) {
                auto& slot = mPendingHexagonOutputHash[idx];
                if (slot.fd == fd && slot.offset == offset && slot.size == size) {
                    if (!mZeroedHostWrites.empty() && slot.zeroGen != mZeroedHostWriteGen) {
                        invalidateZeroedHostWrites(fd, offset, size);
                        slot.zeroGen = mZeroedHostWriteGen;
                    }
                    return;
                }
                idx = (idx + 1) & mask;
            }
            if (!mZeroedHostWrites.empty()) {
                invalidateZeroedHostWrites(fd, offset, size);
            }
            auto& dstSlot = mPendingHexagonOutputHash[idx];
            dstSlot.gen = gen;
            dstSlot.zeroGen = mZeroedHostWriteGen;
            dstSlot.fd = fd;
            dstSlot.offset = offset;
            dstSlot.size = size;
            ++mPendingHexagonOutputHashCount;
            SyncTensorRecord record;
            record.fd = fd;
            record.offset = offset;
            record.size = size;
            mPendingHexagonOutputs.push_back(record);
            return;
        } else {
            addSyncRecord(mPendingHexagonOutputs, fd, offset, size);
        }
    }
    // Any DSP write to this range may leave non-zero/NaN bytes in pack64 padding lanes, even if
    // mPendingHexagonOutputs is later folded (>1024) or cleared by a covering upload.
    invalidateZeroedHostWrites(fd, offset, size);
}

bool HexagonRuntime::hasZeroedHostWrite(const ZeroedHostWriteKey& key) const {
    for (const auto& entry : mZeroedHostWrites) {
        if (entry == key) {
            return true;
        }
    }
    return false;
}

void HexagonRuntime::markZeroedHostWrite(const ZeroedHostWriteKey& key) const {
    for (const auto& entry : mZeroedHostWrites) {
        if (entry == key) {
            return;
        }
    }
    mZeroedHostWrites.push_back(key);
    ++mZeroedHostWriteGen;
    if (mZeroedHostWriteGen == 0) {
        mZeroedHostWriteGen = 1;
        for (auto& slot : mPendingHexagonOutputHash) {
            slot.zeroGen = 0;
        }
    }
}

void HexagonRuntime::invalidateZeroedHostWrites(int fd, int offset, int size, const ZeroedHostWriteKey* keep) const {
    if (fd < 0 || size <= 0 || mZeroedHostWrites.empty()) {
        return;
    }
    const int64_t begin = offset;
    const int64_t end = begin + size;
    size_t out = 0;
    for (size_t i = 0; i < mZeroedHostWrites.size(); ++i) {
        const auto& entry = mZeroedHostWrites[i];
        if (keep != nullptr && entry == *keep) {
            mZeroedHostWrites[out++] = entry;
            continue;
        }
        const int entryFd = std::get<0>(entry);
        const int entryOffset = std::get<1>(entry);
        const int entrySize = std::get<2>(entry);
        const int64_t entryBegin = entryOffset;
        const int64_t entryEnd = entryBegin + entrySize;
        if (!(entryFd == fd && entrySize > 0 && begin < entryEnd && entryBegin < end)) {
            mZeroedHostWrites[out++] = entry;
        }
    }
    mZeroedHostWrites.resize(out);
}

void HexagonRuntime::clearZeroedHostWrites() const {
    mZeroedHostWrites.clear();
}

bool HexagonRuntime::hasPendingHexagonWrite(int fd, int offset, int size) const {
    if (fd < 0 || size <= 0) {
        return false;
    }
    const int64_t begin = offset;
    const int64_t end = begin + size;
    for (const auto& record : mPendingHexagonOutputs) {
        if (record.fd != fd || record.size <= 0) {
            continue;
        }
        const int64_t recordBegin = record.offset;
        const int64_t recordEnd = recordBegin + record.size;
        if (begin < recordEnd && recordBegin < end) {
            return true;
        }
    }
    return false;
}

void HexagonRuntime::clearPendingHexagonWrite(int fd, int offset, int size) const {
    if (fd < 0 || size <= 0) {
        return;
    }
    const int64_t begin = offset;
    const int64_t end = begin + size;
    bool modified = false;
    std::vector<SyncTensorRecord> remainders;
    for (auto it = mPendingHexagonOutputs.begin(); it != mPendingHexagonOutputs.end();) {
        const auto& record = *it;
        if (record.fd == fd && record.size > 0) {
            const int64_t rBegin = record.offset;
            const int64_t rEnd = rBegin + record.size;
            if (begin < rEnd && rBegin < end) {
                if (rBegin < begin) {
                    SyncTensorRecord left;
                    left.fd = fd;
                    left.offset = static_cast<int>(rBegin);
                    left.size = static_cast<int>(begin - rBegin);
                    remainders.push_back(left);
                }
                if (end < rEnd) {
                    SyncTensorRecord right;
                    right.fd = fd;
                    right.offset = static_cast<int>(end);
                    right.size = static_cast<int>(rEnd - end);
                    remainders.push_back(right);
                }
                it = mPendingHexagonOutputs.erase(it);
                modified = true;
                continue;
            }
        }
        ++it;
    }
    if (!remainders.empty()) {
        for (const auto& r : remainders) {
            addSyncRecord(mPendingHexagonOutputs, r.fd, r.offset, r.size);
        }
    }
    if (modified) {
        rebuildPendingOutputHash();
    }
}

void HexagonRuntime::trackHostUploadRange(int fd, int offset, int size) const {
    if (fd < 0 || size <= 0 || size > 65536) {
        return;
    }
    for (const auto& r : mTrackedHostUploadRanges) {
        if (r.fd == fd && r.offset == offset && r.size == size) {
            return;
        }
    }
    if (mTrackedHostUploadRanges.size() >= 64) {
        return;
    }
    SyncTensorRecord rec;
    rec.fd = fd;
    rec.offset = offset;
    rec.size = size;
    mTrackedHostUploadRanges.push_back(rec);
}

void HexagonRuntime::clearTrackedHostUploadRanges() const {
    mTrackedHostUploadRanges.clear();
}

bool HexagonRuntime::prepareHostWrite(int fd, int offset, int size) const {
    if (fd < 0 || size <= 0) {
        return true;
    }
    // Expand to 64B Hexagon L2 cache line boundaries (clamped to the backing rpcmem size) so
    // any dirty line sharing bytes with this allocation is written back before the host writes.
    const int64_t alignedStart = static_cast<int64_t>(offset) & ~int64_t(63);
    int64_t alignedEnd = (static_cast<int64_t>(offset) + size + 63) & ~int64_t(63);
    if (auto buf = findDspBuffer(fd)) {
        if (alignedEnd > static_cast<int64_t>(buf->size)) {
            alignedEnd = static_cast<int64_t>(buf->size);
        }
    }
    if (alignedEnd <= alignedStart || alignedEnd - alignedStart > INT_MAX) {
        return true;
    }
    const int start = static_cast<int>(alignedStart);
    const int len = static_cast<int>(alignedEnd - alignedStart);
    if (!hasPendingHexagonWrite(fd, start, len) &&
        !(hasPendingCommand() && pendingCommandTouches(fd, start, len))) {
        return true;
    }
    markHostOutput(fd, start, len);
    if (!flushCommand()) {
        return false;
    }
    clearPendingHexagonWrite(fd, start, len);
    return true;
}

bool HexagonRuntime::pendingCommandTouches(int fd, int offset, int size) const {
    if (fd < 0 || size <= 0 || mCommandGroup == nullptr) {
        return false;
    }
    const int64_t begin = offset;
    const int64_t end = begin + size;
    for (int idx = 0; idx < mCommandGroupCount; ++idx) {
        const int cmdFd = mCommandGroup->commands[idx * gCommandEntrySize];
        const int cmdOffset = mCommandGroup->commands[idx * gCommandEntrySize + 1];
        auto buffer = findDspBuffer(cmdFd);
        if (buffer == nullptr || buffer->ptr == nullptr) {
            // Cannot inspect it, so assume the worst.
            return true;
        }
        auto command = flatbuffers::GetRoot<DSPCOMMAND::Command>((uint8_t*)buffer->ptr + cmdOffset);
        for (auto tensors : {command->inputs(), command->outputs()}) {
            if (tensors == nullptr) {
                continue;
            }
            for (auto t : *tensors) {
                if (t->fd() != fd) {
                    continue;
                }
                const int64_t tBegin = t->offset();
                const int64_t tEnd = tBegin + (t->size() > 0 ? t->size() : 1);
                if (begin < tEnd && tBegin < end) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool HexagonRuntime::hasPendingCommand() const {
    return mCommandGroupCount > 0;
}

int HexagonRuntime::commandSerial() const {
    return mCommandSerial;
}

#ifdef MNN_HEXAGON_ASAN
bool HexagonRuntime::asanCheckAllBuffers(const char* tag) const {
    bool valid = true;
    for (auto buffer : snapshotDspMappedBuffers()) {
        if (!hexagonAsanCheckGuard(buffer, tag)) {
            valid = false;
        }
    }
    if (!hexagonAsanCheckRanges(nullptr, tag)) {
        valid = false;
    }
    return valid;
}

std::shared_ptr<BufferAllocator> HexagonRuntime::asanWrapAllocator(std::shared_ptr<BufferAllocator> allocator, const char* tag) {
    if (allocator == nullptr) {
        return allocator;
    }
    return std::shared_ptr<BufferAllocator>(new HexagonAsanBufferAllocator(allocator, tag));
}

size_t HexagonRuntime::asanPreciseGuardSize() {
    return gHexagonAsanPreciseGuardSize;
}

void HexagonRuntime::asanRegisterRange(const void* owner, const MemChunk& chunk, size_t requestedSize, size_t guardSize, const char* tag) {
    hexagonAsanRegisterRange(owner, chunk, requestedSize, guardSize, tag);
}

void HexagonRuntime::asanUnregisterRange(const void* owner, const MemChunk& chunk) {
    hexagonAsanUnregisterRange(owner, chunk);
}

void HexagonRuntime::asanClearRanges(const void* owner) {
    hexagonAsanClearRanges(owner);
}
#endif

#ifdef MNN_GPU_TIME_PROFILE
void HexagonRuntime::recordCopyBuffer(int direction, size_t bytes, uint64_t us, uint64_t flushUs) const {
    if (direction < 0 || direction >= 4) {
        return;
    }
    mProfileCopyCalls[direction]++;
    mProfileCopyBytes[direction] += bytes;
    mProfileCopyUs[direction] += us;
    mProfileCopyFlushUs[direction] += flushUs;
}
#endif

// Cap retained lazy-weight DSP mappings so large FP16 models cannot exhaust DSP VA space.
static constexpr size_t kWeightMapRetainBytes = 256 * 1024 * 1024;

void HexagonRuntime::releaseWeightMaps() const {
    for (auto buffer : mCommandWeightBuffers) {
        if (buffer != nullptr && buffer->mapped) {
            gMmapManager().unmap(CDSP_DOMAIN_ID, buffer);
            buffer->mapped = false;
        }
    }
    mCommandWeightBuffers.clear();
    mCommandWeightBytes = 0;
}

bool HexagonRuntime::pushCommand(const MemChunk& cmdChunk, int cmdSize, bool needCopy, bool dirty) const {
    if (mDspFailed) {
        // Latched from a failed submission: stop accepting new commands.
        return false;
    }
    if (mCommandStatus.peek() != 0 || mCommandGroup == nullptr || cmdChunk.first == nullptr) {
        return false;
    }
    MNN_ASSERT(cmdSize <= MAX_MSG_SIZE);
    if (mCommandGroupCount >= gCommandGroupCapacity) {
        if (!flushCommand()) {
            return false;
        }
    }
    MemChunk queuedChunk = cmdChunk;
    if (needCopy) {
        const int copyAllocSize = cmdSize;
        queuedChunk = mCommandAlloc->alloc(copyAllocSize);
        if (queuedChunk.first == nullptr && mCommandGroupCount > 0) {
            if (!flushCommand()) {
                return false;
            }
            queuedChunk = mCommandAlloc->alloc(copyAllocSize);
        }
        if (queuedChunk.first == nullptr) {
            MNN_ERROR("[Hexagon] pushCommand: failed to allocate queued command\n");
            return false;
        }
        ::memcpy(HexagonBackend::getPtr(queuedChunk), HexagonBackend::getPtr(cmdChunk), cmdSize);
    }
    // Skip command parsing and lazy weight checks when no lazy FP16 weights are allocated.
    if (mLazyWeightAlloc && mLazyWeightAlloc->totalSize() > 0) {
        auto freeQueuedIfNeeded = [&]() {
            if (needCopy && queuedChunk.first != nullptr) {
                mCommandAlloc->free(queuedChunk);
                queuedChunk = MemChunk();
            }
        };
        std::vector<HexagonBuffer*> commandWeights;
        auto command = flatbuffers::GetRoot<DSPCOMMAND::Command>(HexagonBackend::getPtr(cmdChunk));
        auto collectWeights =
            [&commandWeights](const flatbuffers::Vector<flatbuffers::Offset<DSPCOMMAND::Tensor>>* tensors) {
                if (tensors == nullptr) {
                    return;
                }
                for (auto tensor : *tensors) {
                    auto buffer = findDspBuffer(tensor->fd());
                    if (buffer == nullptr || !buffer->lazyMap) {
                        continue;
                    }
                    if (std::find(commandWeights.begin(), commandWeights.end(), buffer) == commandWeights.end()) {
                        commandWeights.push_back(buffer);
                    }
                }
            };
        collectWeights(command->inputs());
        collectWeights(command->outputs());
        size_t additionalBytes = 0;
        for (auto buffer : commandWeights) {
            if (std::find(mCommandWeightBuffers.begin(), mCommandWeightBuffers.end(), buffer) ==
                mCommandWeightBuffers.end()) {
                additionalBytes += buffer->size;
            }
        }
        if (mCommandWeightBytes + additionalBytes > kWeightMapRetainBytes) {
            if (mCommandGroupCount > 0) {
                if (!flushCommand()) {
                    freeQueuedIfNeeded();
                    return false;
                }
            }
            if (mCommandWeightBytes + additionalBytes > kWeightMapRetainBytes && !mCommandWeightBuffers.empty()) {
                releaseWeightMaps();
            }
        }
        for (auto buffer : commandWeights) {
            if (std::find(mCommandWeightBuffers.begin(), mCommandWeightBuffers.end(), buffer) !=
                mCommandWeightBuffers.end()) {
                // Still mapped from an earlier group: only re-invalidate when the host rewrote it.
                if (buffer->hostDirty) {
                    addSyncRecord(mPendingHostInputs, buffer->fd, 0, static_cast<int>(buffer->size));
                    buffer->hostDirty = false;
                }
                continue;
            }
            if (!gMmapManager().map(CDSP_DOMAIN_ID, buffer)) {
                MNN_ERROR("[Hexagon] failed to map command weight fd=%d size=%zu\n", buffer->fd, buffer->size);
                freeQueuedIfNeeded();
                return false;
            }
            buffer->mapped = true;
            mCommandWeightBuffers.push_back(buffer);
            mCommandWeightBytes += buffer->size;
            addSyncRecord(mPendingHostInputs, buffer->fd, 0, static_cast<int>(buffer->size));
            buffer->hostDirty = false;
        }
    }
    if (needCopy) {
        mQueuedCommandChunks.emplace_back(queuedChunk);
    }
    auto cmdDev = HexagonBackend::getDevicePtr(queuedChunk);
    int idx = mCommandGroupCount;
    mCommandGroup->commands[idx * gCommandEntrySize] = cmdDev.first;
    mCommandGroup->commands[idx * gCommandEntrySize + 1] = cmdDev.second;
    mCommandGroup->commands[idx * gCommandEntrySize + 2] = dirty ? -cmdSize : cmdSize;
#ifdef MNN_GPU_TIME_PROFILE
    if (dirty) {
        mProfileDirtyCommandCount++;
    }
    if (needCopy) {
        mProfileCopiedCommandCount++;
    }
#endif
    mCommandGroupCount++;

    if (mCommandGroupCount >= gCommandGroupCapacity) {
        if (!flushCommand()) {
            return false;
        }
    }
    return true;
}

bool HexagonRuntime::flushCommand() const {
    if (mDspFailed) {
        mCommandStatus.latch(-1);
        return false;
    }
    // Bound cross-group write-hazard tracking by folding into sync-out past threshold.
    constexpr size_t kMaxPendingHexagonOutputs = 1024;
    const bool foldHexagonOutputs = mPendingHexagonOutputs.size() > kMaxPendingHexagonOutputs;
    if (mCommandGroupCount == 0 && mPendingHostOutputs.empty() && mPendingHostInputs.empty() &&
        !foldHexagonOutputs) {
        return mCommandStatus.peek() == 0;
    }
    if (mCommandGroup == nullptr || mCommandGroupChunk.first == nullptr) {
        MNN_ERROR("[Hexagon] flushCommand: command group buffer is not allocated\n");
        mCommandStatus.latch(-1);
        mDspFailed = true;
        pExecutionStatus = OUT_OF_MEMORY;
        return false;
    }
    auto context = getContext();
    auto functions = context != nullptr ? &context->functions : nullptr;
    // Piggyback cache clean for small recurring host-upload ranges (e.g. LLM decode inputs whose
    // dynamic slots were reused by DSP ops) onto this normal command group flush so the next token's
    // CPU_TO_HEXAGON uploads avoid standalone sync-only FastRPC round-trips.
    std::vector<SyncTensorRecord> piggybackedUploads;
    if (mCommandGroupCount > 0 && !foldHexagonOutputs && !mTrackedHostUploadRanges.empty() &&
        !mPendingHexagonOutputs.empty()) {
        for (const auto& r : mTrackedHostUploadRanges) {
            auto buf = findDspBuffer(r.fd);
            if (buf == nullptr || r.offset < 0 || static_cast<size_t>(r.offset) >= buf->size) {
                continue;
            }
            const int64_t clampedEnd =
                std::min<int64_t>(static_cast<int64_t>(r.offset) + r.size, static_cast<int64_t>(buf->size));
            const int clampedSize = static_cast<int>(clampedEnd - r.offset);
            if (clampedSize > 0 && hasPendingHexagonWrite(r.fd, r.offset, clampedSize)) {
                markHostOutput(r.fd, r.offset, clampedSize);
                SyncTensorRecord rec = r;
                rec.size = clampedSize;
                piggybackedUploads.push_back(rec);
            }
        }
    }
    MemChunk syncGroupChunk;
    int syncGroupSize = 0;
    int syncGroupFd = -1;
    int syncGroupOffset = 0;
    if (!mPendingHostInputs.empty() || !mPendingHostOutputs.empty() || foldHexagonOutputs) {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<DSPCOMMAND::Tensor>> inputTensors;
        std::vector<flatbuffers::Offset<DSPCOMMAND::Tensor>> outputTensors;
        inputTensors.reserve(mPendingHostInputs.size());
        outputTensors.reserve(mPendingHostOutputs.size() + (foldHexagonOutputs ? mPendingHexagonOutputs.size() : 0));
        for (const auto& record : mPendingHostInputs) {
            inputTensors.emplace_back(DSPCOMMAND::CreateTensor(builder, record.fd, record.offset, record.size));
        }
        for (const auto& record : mPendingHostOutputs) {
            outputTensors.emplace_back(DSPCOMMAND::CreateTensor(builder, record.fd, record.offset, record.size));
        }
        if (foldHexagonOutputs) {
            for (const auto& record : mPendingHexagonOutputs) {
                outputTensors.emplace_back(DSPCOMMAND::CreateTensor(builder, record.fd, record.offset, record.size));
            }
        }
        auto syncGroup = DSPCOMMAND::CreateSyncGroup(builder, builder.CreateVector(inputTensors), builder.CreateVector(outputTensors));
        builder.Finish(syncGroup);
        syncGroupSize = (int)builder.GetSize();
        syncGroupChunk = mCommandAlloc->alloc(syncGroupSize);
        if (syncGroupChunk.first == nullptr) {
            MNN_ERROR("[Hexagon] flushCommand: failed to allocate sync group\n");
            mCommandStatus.latch(-1);
            mDspFailed = true;
            pExecutionStatus = OUT_OF_MEMORY;
            for (const auto& chunk : mQueuedCommandChunks) {
                mCommandAlloc->free(chunk);
            }
            mQueuedCommandChunks.clear();
            mPendingHostInputs.clear();
            mPendingHostOutputs.clear();
            mCommandGroupCount = 0;
            return false;
        }
        ::memcpy(HexagonBackend::getPtr(syncGroupChunk), builder.GetBufferPointer(), builder.GetSize());
        auto syncDev = HexagonBackend::getDevicePtr(syncGroupChunk);
        syncGroupFd = syncDev.first;
        syncGroupOffset = syncDev.second;
    }
    const int commandCount = mCommandGroupCount;
    bool executeOk = false;
#ifdef MNN_HEXAGON_APP_POWER_HOLD
    if (mPowerKeeper) {
        mPowerKeeper->begin();
    }
#else
    const bool powerAcquired = acquireDspPower(context);
#endif
#ifdef MNN_HEXAGON_ASAN
    const bool asanBeforeFlush = asanCheckAllBuffers("before flushCommand");
#endif
#ifdef MNN_GPU_TIME_PROFILE
    mProfileFlushCount++;
    mProfileCommandCount += commandCount;
    mProfileMaxCommandsPerFlush = ALIMAX(mProfileMaxCommandsPerFlush, commandCount);
    if (commandCount == 0) {
        mProfileSyncOnlyFlushCount++;
    }
    if (
#ifdef MNN_HEXAGON_ASAN
        asanBeforeFlush &&
#endif
        functions && functions->execute_command_group_profile && mProfileChunk.first != nullptr) {
        auto groupDev = HexagonBackend::getDevicePtr(mCommandGroupChunk);
        auto profileDev = HexagonBackend::getDevicePtr(mProfileChunk);
        int ret = 0;
        {
            std::lock_guard<std::mutex> lock(dspSessionMutex());
            if (ensureDspSessionOnCurrentThreadLocked(context)) {
                ret = functions->execute_command_group_profile(groupDev.first, groupDev.second, commandCount,
                                                               syncGroupFd,
                                                               syncGroupOffset,
                                                               syncGroupSize,
                                                               profileDev.first, profileDev.second, 256 * sizeof(int));
            } else {
                ret = -1;
            }
        }
        if (ret != 0) {
            MNN_ERROR("[Hexagon] execute_command_group_profile failed with code %d\n", ret);
            mCommandStatus.latch(ret);
        } else {
            executeOk = true;
        }
    } else if (
#ifdef MNN_HEXAGON_ASAN
        asanBeforeFlush &&
#endif
        functions && functions->execute_command_group) {
        auto groupDev = HexagonBackend::getDevicePtr(mCommandGroupChunk);
        int ret = 0;
        {
            std::lock_guard<std::mutex> lock(dspSessionMutex());
            if (ensureDspSessionOnCurrentThreadLocked(context)) {
                ret = functions->execute_command_group(groupDev.first, groupDev.second, commandCount,
                                                       syncGroupFd,
                                                       syncGroupOffset,
                                                       syncGroupSize);
            } else {
                ret = -1;
            }
        }
        if (ret != 0) {
            MNN_ERROR("[Hexagon] execute_command_group failed with code %d\n", ret);
            mCommandStatus.latch(ret);
        } else {
            executeOk = true;
        }
#ifdef MNN_HEXAGON_ASAN
    } else if (!asanBeforeFlush) {
        MNN_ERROR("[MNN::Hexagon][ASAN] skip execute_command_group because guard is already corrupted\n");
        mCommandStatus.latch(-1);
#endif
    } else {
        MNN_ERROR("[Hexagon] execute_command_group function pointer is null! functions=%p\n", functions);
        mCommandStatus.latch(-1);
    }
#else
    if (
#ifdef MNN_HEXAGON_ASAN
        asanBeforeFlush &&
#endif
        functions && functions->execute_command_group) {
        auto groupDev = HexagonBackend::getDevicePtr(mCommandGroupChunk);
        int ret = 0;
        {
            std::lock_guard<std::mutex> lock(dspSessionMutex());
            if (ensureDspSessionOnCurrentThreadLocked(context)) {
                ret = functions->execute_command_group(groupDev.first, groupDev.second, commandCount,
                                                       syncGroupFd,
                                                       syncGroupOffset,
                                                       syncGroupSize);
            } else {
                ret = -1;
            }
        }
        if (ret != 0) {
            MNN_ERROR("[Hexagon] execute_command_group failed with code %d\n", ret);
            mCommandStatus.latch(ret);
        } else {
            executeOk = true;
        }
#ifdef MNN_HEXAGON_ASAN
    } else if (!asanBeforeFlush) {
        MNN_ERROR("[MNN::Hexagon][ASAN] skip execute_command_group because guard is already corrupted\n");
        mCommandStatus.latch(-1);
#endif
    } else {
        MNN_ERROR("[Hexagon] execute_command_group function pointer is null! functions=%p\n", functions);
        mCommandStatus.latch(-1);
    }
#endif
#ifdef MNN_HEXAGON_APP_POWER_HOLD
    if (mPowerKeeper) {
        mPowerKeeper->end();
    }
#else
    if (powerAcquired) {
        releaseDspPower(context);
    }
#endif
#ifdef MNN_HEXAGON_ASAN
    if (!asanCheckAllBuffers("after flushCommand")) {
        mCommandStatus.latch(-1);
        executeOk = false;
    }
#endif
    if (syncGroupChunk.first != nullptr) {
        mCommandAlloc->free(syncGroupChunk);
    }
    if (!executeOk) {
        // Drop and latch on failure instead of retrying a possibly half-executed group.
        mDspFailed = true;
        pExecutionStatus = CALL_BACK_STOP;
        for (const auto& chunk : mQueuedCommandChunks) {
            mCommandAlloc->free(chunk);
        }
        mQueuedCommandChunks.clear();
        mPendingHostInputs.clear();
        mPendingHostOutputs.clear();
        mCommandGroupCount = 0;
        return false;
    }
    for (const auto& chunk : mQueuedCommandChunks) {
        mCommandAlloc->free(chunk);
    }
    mQueuedCommandChunks.clear();
    mPendingHostInputs.clear();
    mPendingHostOutputs.clear();
    if (foldHexagonOutputs && syncGroupChunk.first != nullptr) {
        mPendingHexagonOutputs.clear();
        resetPendingOutputHash();
    } else if (!piggybackedUploads.empty()) {
        for (const auto& r : piggybackedUploads) {
            clearPendingHexagonWrite(r.fd, r.offset, r.size);
        }
    }

    if (mCommandWeightBytes > kWeightMapRetainBytes) {
        releaseWeightMaps();
    }
    mCommandGroupCount = 0;
    mCommandSerial++;
    if (mCommandSerial == 0) {
        mCommandSerial = 1;
    }
    return mCommandStatus.peek() == 0;
}

int HexagonRuntime::consumeCommandStatus() const {
    return mCommandStatus.consume();
}

void HexagonRuntime::latchCommandStatus(int status) const {
    mCommandStatus.latch(status);
}

float HexagonRuntime::onGetMemoryInMB() {
    auto staticMemoryInMB = (mStaticAlloc ? mStaticAlloc->totalSize() : 0) / 1024.0f / 1024.0f;
    auto commandMemoryInMB = (mCommandAlloc ? mCommandAlloc->totalSize() : 0) / 1024.0f / 1024.0f;
    auto weightInMB = (mWeightAlloc ? mWeightAlloc->totalSize() : 0) / 1024.0f / 1024.0f;
    auto lazyWeightInMB = (mLazyWeightAlloc ? mLazyWeightAlloc->totalSize() : 0) / 1024.0f / 1024.0f;
    float dynamicMemoryInMB = 0.0f;
//    for (auto& buf : mDynamic) {
//        dynamicMemoryInMB += buf.currentSize / 1024.0f / 1024.0f;
//    }
    return staticMemoryInMB + dynamicMemoryInMB + commandMemoryInMB + weightInMB + lazyWeightInMB;
}

HexagonRuntime::HexagonRuntime(const Backend::Info& info) : mWeightCache(new HexagonWeightCache()) {
    mLib = getOrCreateHexagonLib();
    auto context = mLib.get();
    if (!acquireDspSession(context)) {
        MNN_ERROR("[Hexagon] failed to acquire DSP session\n");
        return;
    }
    mSessionAcquired = true;
#ifdef MNN_HEXAGON_APP_POWER_HOLD
    mPowerKeeper.reset(new PowerIdleKeeper(context));
#endif
    std::shared_ptr<EagerBufferAllocator::Allocator> allocator(new HexagonAllocator());
    constexpr size_t staticMinAllocSize = 16 * 1024 * 1024;
    constexpr size_t commandMinAllocSize = 4 * 1024 * 1024;
    constexpr size_t weightMinAllocSize = 64 * 1024 * 1024;
    // Each weight tensor is DMA'd to VTCM as one large block, so where it starts inside the chunk
    // decides how many DSP MMU pages that block straddles. Measured on Qwen3.5-0.8B (v79, -rep 5,
    // alternating): tg128 71.9 at 128 B, 74.4 at 4 KB, 75.6 at 64 KB; pp512 moves the same way but
    // only by 0.6%. Keep it at a DSP large-page boundary; the padding is negligible next to the
    // MB-sized tensors.
    constexpr size_t weightAllocAlign = 64 * 1024;
    std::shared_ptr<BufferAllocator> rawStaticAlloc(new EagerBufferAllocator(allocator, 128, staticMinAllocSize));
    mDynamicBuffer.root = BufferAllocator::Allocator::createRecurse(rawStaticAlloc.get());
    std::shared_ptr<BufferAllocator> staticAlloc(new HexagonHostSafeAllocator(rawStaticAlloc, this));
#ifdef MNN_HEXAGON_ASAN
    staticAlloc = asanWrapAllocator(staticAlloc, "static");
#endif
    mStaticAlloc = staticAlloc;
    std::shared_ptr<BufferAllocator> commandAlloc(new EagerBufferAllocator(allocator, 128, commandMinAllocSize));
#ifdef MNN_HEXAGON_ASAN
    commandAlloc = asanWrapAllocator(commandAlloc, "command");
#endif
    mCommandAlloc = commandAlloc;
    size_t groupSize = sizeof(DSPCommandGroup) + gCommandGroupCapacity * gCommandEntrySize * sizeof(int);
    mCommandGroupChunk = mCommandAlloc->alloc(groupSize);
    if (mCommandGroupChunk.first != nullptr) {
        mCommandGroup = (DSPCommandGroup*)HexagonBackend::getPtr(mCommandGroupChunk);
        uint8_t* ptr = (uint8_t*)mCommandGroup + sizeof(DSPCommandGroup);
        mCommandGroup->commands = (int*)ptr;
        mQueuedCommandChunks.reserve(gCommandGroupCapacity);
    } else {
        MNN_ERROR("[Hexagon] failed to allocate command group buffer\n");
        return;
    }
#ifdef MNN_GPU_TIME_PROFILE
    mProfileChunk = mCommandAlloc->alloc(256 * sizeof(int));
    if (mProfileChunk.first != nullptr) {
        ::memset(HexagonBackend::getPtr(mProfileChunk), 0, 256 * sizeof(int));
    }
#endif
    bool infoOk = false;
    {
        const bool powerAcquired = acquireDspPower(context);
        auto infoMem = mStaticAlloc->alloc(256);
        auto buf = (HexagonBuffer*)infoMem.first;
        if (buf == nullptr) {
            MNN_ERROR("[Hexagon] failed to allocate HTP info buffer\n");
        } else {
            ::memset((uint8_t*)buf->ptr + infoMem.second, 0, 256);
#ifdef MNN_GPU_TIME_PROFILE
        int err = 0;
        {
            std::lock_guard<std::mutex> lock(dspSessionMutex());
            if (!ensureDspSessionOnCurrentThreadLocked(context)) {
                err = -1;
            } else if (context != nullptr && context->getHtpInfoProfile != nullptr) {
                err = context->getHtpInfoProfile(buf->fd, infoMem.second);
            } else if (context != nullptr && context->getHtpInfo != nullptr) {
                err = context->getHtpInfo(buf->fd, infoMem.second);
            } else {
                err = -1;
            }
        }
#else
        int err = 0;
        {
            std::lock_guard<std::mutex> lock(dspSessionMutex());
            if (ensureDspSessionOnCurrentThreadLocked(context) && context != nullptr && context->getHtpInfo != nullptr) {
                err = context->getHtpInfo(buf->fd, infoMem.second);
            } else {
                err = -1;
            }
        }
#endif
            if (0 != err) {
                FUNC_PRINT(err);
            } else {
                infoOk = true;
            }
            auto info = ((int*)((uint8_t*)buf->ptr + infoMem.second));
            ::memset(&mInfo, 0, sizeof(mInfo));
            ::memcpy(&mInfo, info, sizeof(mInfo));
            mStaticAlloc->free(infoMem);
        }
        if (powerAcquired) {
            releaseDspPower(context);
        }
    }
    if (!infoOk) {
        MNN_ERROR("[Hexagon] failed to query HTP info\n");
        return;
    }
    mAvailable = true;
    if ((mInfo.capabilities & DSP_CAP_CONV1X1_W8A8) != 0 && mInfo.vectorSize > 0 && mInfo.vectorSize % 32 == 0) {
        mRegisteredW8A8Runtime = true;
        gActiveW8A8RuntimeCount.fetch_add(1, std::memory_order_acq_rel);
    }
    std::shared_ptr<BufferAllocator> weightAlloc(
        new EagerBufferAllocator(allocator, weightAllocAlign, weightMinAllocSize));
#ifdef MNN_HEXAGON_ASAN
    weightAlloc = asanWrapAllocator(weightAlloc, "weight");
#endif
    mWeightAlloc = weightAlloc;
    std::shared_ptr<EagerBufferAllocator::Allocator> lazyWeightAllocator(new HexagonAllocator(true));
    std::shared_ptr<BufferAllocator> lazyWeightAlloc(
        new EagerBufferAllocator(lazyWeightAllocator, 128, weightMinAllocSize));
#ifdef MNN_HEXAGON_ASAN
    lazyWeightAlloc = asanWrapAllocator(lazyWeightAlloc, "lazy_weight");
#endif
    mLazyWeightAlloc = lazyWeightAlloc;
    if (mInfo.maxThreads <= 0) {
        mInfo.maxThreads = 1;
    }
#ifdef MNN_GPU_TIME_PROFILE
    for (int i=0; i<6; ++i) {
        FUNC_PRINT_ALL(mInfo.flops[i], f);
    }
#endif
    MNN_PRINT("[MNN::Hexagon] vectorSize=%d, vtcmSize=%d, maxThreads=%d, hvxArch=%d\n",
              mInfo.vectorSize, mInfo.vtcmSize, mInfo.maxThreads, mInfo.hvxArch);

    if (false) {
        int err = 0;
        auto aMem = mStaticAlloc->alloc(mInfo.EP * mInfo.LP * sizeof(float));
        auto APtr = (int16_t*)((uint8_t*)((HexagonBuffer*)aMem.first)->ptr + aMem.second);
        for (int i=0; i<mInfo.EP; ++i) {
            for (int j=0; j<mInfo.LP; ++j) {
                APtr[mInfo.LP * i + j] = (i * mInfo.LP + j) / 10.0f;
            }
        }
        auto bMem = mStaticAlloc->alloc(mInfo.HP * mInfo.LP * sizeof(int16_t));
        auto BPtr = (int16_t*)((uint8_t*)((HexagonBuffer*)bMem.first)->ptr + bMem.second);
        for (int i=0; i<mInfo.HP; ++i) {
            for (int j=0; j<mInfo.LP; ++j) {
                BPtr[mInfo.LP * i + j] = (rand() % 100) / 100.0f;

//                if (i ==j) {
//                    BPtr[mInfo.LP * i + j] = 1.0f;
//                } else {
//                    BPtr[mInfo.LP * i + j] = 0.0f;
//                }
            }
        }
        std::vector<float> CTarget(mInfo.EP * mInfo.HP);
        for (int i=0; i<mInfo.HP; ++i) {
            for (int j=0; j<mInfo.EP; ++j) {
                float summer = 0.0f;
                for (int k=0; k<mInfo.LP; ++k) {
                    summer += APtr[k+j*mInfo.LP] * BPtr[i+k*mInfo.LP];
                }
                CTarget[j*mInfo.HP+i] = summer;
            }
        }

        auto testMem = mStaticAlloc->alloc(mInfo.EP * mInfo.HP * sizeof(float));
        auto buf = (HexagonBuffer*)testMem.first;

        if (0 != err) {
            FUNC_PRINT(err);
        }
        auto res = (int16_t*)((uint8_t*)buf->ptr + testMem.second);
        for (int i=0; i<mInfo.HP; ++i) {
            std::ostringstream os;
            for (int j=0; j<mInfo.EP; ++j)
            {
                os << (float)res[j*mInfo.HP+i] << " : " << CTarget[j*mInfo.HP+i] << ", ";
            }
            MNN_PRINT("%s\n", os.str().c_str());
        }
        mStaticAlloc->free(testMem);
        mStaticAlloc->free(aMem);
        mStaticAlloc->free(bMem);
    }
}

HexagonRuntime::~HexagonRuntime() {
    flushCommand();
#ifdef MNN_GPU_TIME_PROFILE
    if (mProfileChunk.first) {
        int* profile_data = (int*)HexagonBackend::getPtr(mProfileChunk);
        MNN_PRINT("Hexagon DSP Profile:\n");
        MNN_PRINT("Command groups: %d, commands: %d, sync-only groups: %d, max commands/group: %d\n",
                  mProfileFlushCount, mProfileCommandCount, mProfileSyncOnlyFlushCount, mProfileMaxCommandsPerFlush);
        MNN_PRINT("Command dirty: %d, clean-skip: %d, copied: %d\n",
                  mProfileDirtyCommandCount,
                  mProfileCommandCount - mProfileDirtyCommandCount,
                  mProfileCopiedCommandCount);
        for (int i = 0; i < 256; i++) {
            if (profile_data[i] > 0) {
                MNN_PRINT("DSPOpType %s (%d): %f ms\n", getDSPOpName(i), i, profile_data[i] / 1000.0f);
            }
        }
        static const char* copyNames[4] = {"HEXAGON_TO_HEXAGON", "HEXAGON_TO_CPU", "CPU_TO_HEXAGON", "CPU_TO_CPU"};
        uint64_t totalCopyUs = 0;
        uint64_t totalCopyFlushUs = 0;
        int totalCopyCalls = 0;
        for (int i = 0; i < 4; ++i) {
            totalCopyUs += mProfileCopyUs[i];
            totalCopyFlushUs += mProfileCopyFlushUs[i];
            totalCopyCalls += mProfileCopyCalls[i];
        }
        if (totalCopyCalls > 0) {
            MNN_PRINT("Hexagon onCopyBuffer Profile:\n");
            MNN_PRINT("onCopyBuffer total: calls=%d, time=%f ms, flush=%f ms, host=%f ms\n",
                      totalCopyCalls, totalCopyUs / 1000.0f, totalCopyFlushUs / 1000.0f,
                      (totalCopyUs - totalCopyFlushUs) / 1000.0f);
            for (int i = 0; i < 4; ++i) {
                if (mProfileCopyCalls[i] > 0) {
                    MNN_PRINT("onCopyBuffer %s: calls=%d, bytes=%llu, time=%f ms, flush=%f ms, host=%f ms\n",
                              copyNames[i], mProfileCopyCalls[i],
                              (unsigned long long)mProfileCopyBytes[i], mProfileCopyUs[i] / 1000.0f,
                              mProfileCopyFlushUs[i] / 1000.0f,
                              (mProfileCopyUs[i] - mProfileCopyFlushUs[i]) / 1000.0f);
                }
            }
        }
        mCommandAlloc->free(mProfileChunk);
        mProfileChunk = MemChunk();
    }
#endif
    if (mCommandGroup) {
        mCommandAlloc->free(mCommandGroupChunk);
        mCommandGroupChunk = MemChunk();
        mCommandGroup = nullptr;
    }

    mDynamicBuffer.release();
    mDynamicBuffer.root.reset();
    mWeightCache.reset();
    mWeightWorkers.reset();
    releaseWeightMaps(); // before the allocators die: retained maps reference their pool buffers
    mLazyWeightAlloc.reset();
    mWeightAlloc.reset();
    mCommandAlloc.reset();
    mStaticAlloc.reset();

#ifdef MNN_HEXAGON_APP_POWER_HOLD
    mPowerKeeper.reset();
#endif
    if (mSessionAcquired) {
        releaseDspSession(getContext());
    }
    if (mRegisteredW8A8Runtime) {
        gActiveW8A8RuntimeCount.fetch_sub(1, std::memory_order_acq_rel);
        mRegisteredW8A8Runtime = false;
    }
}


Backend* HexagonRuntime::onCreate(const BackendConfig* config, Backend* origin) const {
    if (!mAvailable) {
        MNN_ERROR("[Hexagon] runtime is unavailable\n");
        return nullptr;
    }
    Backend::Info info;
    info.type = MNN_FORWARD_HEXAGON;
    info.numThread = 1; // Hexagon 通常单线程调度
    info.mode = Backend::Info::DIRECT;
    auto res = new HexagonBackend(info, this);
    return res;
}

void HexagonRuntime::onConcurrencyBegin() const {
    acquireDspPower(getContext());
}

void HexagonRuntime::onConcurrencyEnd() const {
    releaseDspPower(getContext());
}

struct HexagonRuntime::WeightWorkerPool {
    explicit WeightWorkerPool(int numThreads) {
        const int bgThreads = std::max(0, numThreads - 1);
        mWorkers.reserve(bgThreads);
        for (int i = 0; i < bgThreads; ++i) {
            mWorkers.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    ~WeightWorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mStop = true;
            ++mGeneration;
        }
        mStartCv.notify_all();
        for (auto& t : mWorkers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void run(int count, int chunkSize, const std::function<void(int, int)>& fn, int maxThreads) {
        if (count <= 0) {
            return;
        }
        const int effChunk = std::max(1, chunkSize);
        const int maxBg = maxThreads > 0 ? std::min((int)mWorkers.size(), maxThreads - 1) : (int)mWorkers.size();
        const int64_t tasks = ((int64_t)count + effChunk - 1) / effChunk;
        const int useBg = (int)std::min<int64_t>(maxBg, tasks - 1);
        if (useBg <= 0 || sInWorker) {
            fn(0, count);
            return;
        }
        std::unique_lock<std::mutex> callLock(mCallMutex, std::try_to_lock);
        if (!callLock.owns_lock()) {
            fn(0, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mFn = &fn;
            mCount = count;
            mChunk = effChunk;
            mUseBg = useBg;
            mNext.store(0, std::memory_order_relaxed);
            mActiveWorkers = useBg;
            ++mGeneration;
        }
        mStartCv.notify_all();

        struct ScopeGuard {
            WeightWorkerPool* pool;
            ScopeGuard(WeightWorkerPool* p) : pool(p) { sInWorker = true; }
            ~ScopeGuard() {
                sInWorker = false;
                std::unique_lock<std::mutex> lock(pool->mMutex);
                pool->mDoneCv.wait(lock, [this]() { return pool->mActiveWorkers == 0; });
                pool->mUseBg = 0;
                pool->mFn = nullptr;
            }
        } guard(this);
        drain(fn, count, effChunk);
    }

private:
    static thread_local bool sInWorker;

    void drain(const std::function<void(int, int)>& fn, int count, int chunk) {
        for (;;) {
            const int64_t begin = mNext.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= count) {
                break;
            }
            const int end = (int)std::min<int64_t>(begin + chunk, count);
            fn((int)begin, end);
        }
    }

    void workerLoop(int workerIdx) {
        sInWorker = true;
        uint64_t seenGen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn = nullptr;
            int count = 0;
            int chunk = 1;
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mStartCv.wait(lock, [this, seenGen, workerIdx]() {
                    return mStop || (mGeneration != seenGen && workerIdx < mUseBg);
                });
                if (mStop) {
                    sInWorker = false;
                    return;
                }
                seenGen = mGeneration;
                fn = mFn;
                count = mCount;
                chunk = mChunk;
            }
            if (fn != nullptr) {
                drain(*fn, count, chunk);
            }
            {
                std::lock_guard<std::mutex> lock(mMutex);
                if (--mActiveWorkers == 0) {
                    mDoneCv.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> mWorkers;
    std::mutex mCallMutex;
    std::mutex mMutex;
    std::condition_variable mStartCv;
    std::condition_variable mDoneCv;
    uint64_t mGeneration = 0;
    bool mStop = false;
    int mActiveWorkers = 0;
    int mUseBg = 0;
    const std::function<void(int, int)>* mFn = nullptr;
    int mCount = 0;
    int mChunk = 1;
    std::atomic<int64_t> mNext{0};
};

thread_local bool HexagonRuntime::WeightWorkerPool::sInWorker = false;

void HexagonRuntime::parallelFor(int count, int chunkSize, const std::function<void(int, int)>& fn,
                                 int maxThreads) const {
    if (count <= 0) {
        return;
    }
    const int effChunk = std::max(1, chunkSize);
    if (count <= effChunk) {
        fn(0, count);
        return;
    }
    const int hw = (int)std::thread::hardware_concurrency();
    const int poolThreads = hw >= 8 ? 8 : (hw >= 2 ? hw : 1);
    const int effectiveThreads = maxThreads > 0 ? std::min(poolThreads, maxThreads) : poolThreads;
    if (effectiveThreads <= 1) {
        fn(0, count);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mWeightWorkersMutex);
        if (!mWeightWorkers) {
            mWeightWorkers.reset(new WeightWorkerPool(poolThreads));
        }
    }
    mWeightWorkers->run(count, effChunk, fn, effectiveThreads);
}

HexagonWeightCache* HexagonRuntime::weightCache() const {
    return mWeightCache.get();
}

void HexagonRuntime::flushWeightCache() const {
    if (mWeightCache) {
        mWeightCache->flush();
    }
}

void HexagonRuntime::onGabageCollect(int level) {
    flushCommand();
    clearZeroedHostWrites();
    clearTrackedHostUploadRanges();
    if (mStaticAlloc) {
        mStaticAlloc->release(false);
    }
    if (mCommandAlloc) {
        mCommandAlloc->release(false);
    }
    if (level >= 100 && mWeightAlloc) {
        mWeightAlloc->release(false);
    }
    if (level >= 100 && mLazyWeightAlloc) {
        releaseWeightMaps(); // retained maps reference the pool buffers release() may free
        mLazyWeightAlloc->release(false);
    }
    // The shared dynamic pool root is deliberately NOT released here. The LLM engine runs a full
    // gc after every prefill, and releasing the root made the next forward realloc it: once the
    // decode phase had carved the freed chunk up for its own (much smaller) pool, prefill's
    // realloc landed on a new base address, which re-pointed every dynamic tensor, forced a full
    // command re-encode and left every DSP-side activation buffer cold (~5-7 ms per prefill
    // measured on v81 Qwen3-0.6B pp512). The pool is sized max(prefill, decode) and is reused by
    // both phases; it is released with the runtime. Keeping it trades that bounded residency for
    // stable device addresses across prefill/decode switches.
}

bool HexagonRuntime::onCheckInfo(Backend::Info& info) const {
    if (info.type != MNN_FORWARD_HEXAGON) return false;
    info.numThread = 1; // 强制单线程
    return true;
}

// Creator
Runtime* HexagonRuntimeCreator::onCreate(const Backend::Info& info) const {
    auto* runtime = new HexagonRuntime(info);
    if (!runtime->isAvailable()) {
        delete runtime;
        return nullptr;
    }
    return runtime;
}

bool HexagonRuntimeCreator::onValid(Backend::Info& info) const {
    if (info.type != MNN_FORWARD_HEXAGON) return false;
    info.mode = Backend::Info::DIRECT;
    return true;
}

bool HexagonRuntimeCreator::onSetQuantInfo(const Op* op, const std::vector<Tensor*>& inputs,
                                           const std::vector<Tensor*>& outputs) const {
    const bool runtimeSupportsW8A8 = gActiveW8A8RuntimeCount.load(std::memory_order_acquire) > 0;
    if (op == nullptr) {
        return runtimeSupportsW8A8;
    }
    const bool supported = runtimeSupportsW8A8 && supportsW8A8Conv1x1(op, inputs, outputs);
    for (auto tensor : outputs) {
        if (tensor != nullptr) {
            TensorUtils::getDescribe(tensor)->applyQuant = supported;
        }
    }
    return supported;
}

#if defined(MNN_HEXAGON_EXPLICIT_PLUGIN)
static int32_t registerHexagonRuntimeOnce() {
    static std::once_flag createOnce;
    static bool registered = false;
    std::call_once(createOnce, []() {
        registered = MNNInsertExtraRuntimeCreator(MNN_FORWARD_HEXAGON, new HexagonRuntimeCreator, false);
    });
    return registered ? 0 : -1;
}
#else
extern void registerHexagon() {
    // Validate that libcdsprpc.so can be loaded before registering the runtime
    // creator. The wrapper is released here and reloaded on demand when a
    // HexagonRuntime is actually created.
    auto lib = getOrCreateHexagonLib();
    if (nullptr == lib) {
        return;
    }
    MNNInsertExtraRuntimeCreator(MNN_FORWARD_HEXAGON, new HexagonRuntimeCreator, false);
}
#endif

} // namespace MNN

#if defined(MNN_HEXAGON_EXPLICIT_PLUGIN)
extern "C" MNN_PUBLIC int32_t MNNRegisterHexagonRuntime(void) {
    return MNN::registerHexagonRuntimeOnce();
}
#endif
