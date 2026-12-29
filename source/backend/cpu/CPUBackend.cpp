//
//  CPUBackend.cpp
//  MNN
//
//  Created by MNN on 2018/07/06.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "backend/cpu/CPUBackend.hpp"
#ifdef __OHOS__
#include <algorithm>
#include <cstdio>
#include <sched.h>
#endif
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include "CPUResizeCache.hpp"
#include "core/BufferAllocator.hpp"
#include "CPUTensorConvert.hpp"
#include "compute/CommonOptFunction.h"
#include "core/TensorUtils.hpp"
#include "ThreadPool.hpp"
#include "core/Concurrency.h"
#include "CPUCast.hpp"
#include "core/OpCommonUtils.hpp"
#include "core/WrapExecution.hpp"
#include "core/MNNFileUtils.h"
#include "core/WorkerThread.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif // _OPENMP
#include "backend/cpu/CPURuntime.hpp"
#include "core/Macro.h"
#ifdef MNN_USE_ARMV82
#include "backend/arm82/Arm82Backend.hpp"
#endif
#if defined(__riscv) && defined(MNN_USE_RVV)
#include "riscv/rvv/RVVBackend.hpp"
#endif
#define MAX_THREAD_NUMBER 32
#define LARGE_MEMORY 1024 * 1024 * 500
#ifdef MNN_SUPPORT_BF16
#include "bf16/BF16Functions.hpp"
#endif

#ifdef MNN_USE_SSE
#include "x86_x64/AVX2Backend.hpp"
#endif

#define MNN_CPU_MAX_BUFFER_INDEX 2
#define MNN_CPU_CHECK_NAN 1
#define MNN_CPU_USE_DEFAULT_BACKEND 4

namespace MNN {
void registerCPUOps();
ErrorCode CastWrapExecution::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    auto convertType = mRunType == DataType_DT_INT8 ? CPUCastCreator::FlOAT_TO_INT8 : CPUCastCreator::INT8_TO_FlOAT;
    auto cpuBackend = ((CPUBackend*)backend());
    CPUCastCreator::cast(inputs[0], outputs[0], cpuBackend, convertType);
    return NO_ERROR;
}
void CPUBackend::computeDivideSizes(int size, int* dst, float avgDiv) const {
    const int threads = threadNumber();
    if (mGroupWithComputeRate.size() <= 1 || (avgDiv > 0 && avgDiv < mComputeI)) {
        // Avg divide
        int length = UP_DIV(size, threads);
        int cur = length;
        for (int i=0; i<threads; ++i) {
            dst[i] = cur;
            cur = cur + length;
            cur = ALIMIN(cur, size);
        }
        return;
    }

    int cur = 0;
    int curPos = 0;
    for (auto& group : mGroupWithComputeRate) {
        int currentGroupTotal = (int)(ceilf((float)size*group.first));
        int length = UP_DIV(currentGroupTotal, group.second);
        for (int i=0; i<group.second; ++i) {
            cur = cur + length;
            cur = ALIMIN(cur, size);
            dst[curPos+i] = cur;
        }
        curPos += group.second;
    }
}

void CPURuntime::_bindCPUCore() const {
    if (mCpuIds.empty()) {
        return;
    }
    auto tid = MNNGetCurrentPid();
    if (tid == mCurrentTID) {
        return;
    }
    mCurrentTID = tid;
    // Bind CPU Core
    std::vector<std::pair<const int*, int>> lockCPUIndexes(mThreadNumber);
    for (int v=0; v<mThreadNumber; ++v) {
        lockCPUIndexes[v] = std::make_pair(mCpuIds.data(), mCpuIds.size());
    }
    // Set CPU Affinity
#ifdef _OPENMP
    auto threadsNumber = mThreadNumber;
    std::vector<int> result(threadsNumber, 0);
#pragma omp parallel for
    for (int i = 0; i < threadsNumber; ++i) {
        result[i] = MNNSetSchedAffinity(lockCPUIndexes[i].first, lockCPUIndexes[i].second);
    }
#endif
#ifdef MNN_USE_THREAD_POOL
    if (nullptr != mThreadPool) {
        mThreadPool->active();
        ThreadPool::TASK task = std::make_pair([&](int i) {
            MNNSetSchedAffinity(lockCPUIndexes[i].first, lockCPUIndexes[i].second);
        }, mThreadNumber);
        mThreadPool->enqueue(&task, mTaskIndex);
        mThreadPool->deactive();
    }
#endif
}
void CPURuntime::_resetThreadPool() const {
    mThreadNumber = std::max(1, mThreadNumber);
    mThreadNumber = std::min(mThreadNumber, MAX_THREAD_NUMBER);
#ifdef MNN_USE_THREAD_POOL
    if (mThreadNumber > 1) {
        mThreadNumber = ALIMIN(ThreadPool::init(mThreadNumber, mCpuMask, mThreadPool), mThreadNumber);
    }
#endif
    // Reset tid to rebind cpu if necessary
    mCurrentTID = 0;
}
void CPURuntime::_validateCpuIds() const{
    bool valid = true;

    do {
        if (mCpuIds.empty()) {
            valid = false;
            break;
        }

        auto cpuInfo = MNNGetCPUInfo();
        if (cpuInfo->groups.empty()) {
            valid = false;
            break;
        }

        std::unordered_map<int, bool> cpuLittleMap;
        for (auto id : cpuInfo->groups[0].ids) {
            cpuLittleMap[id] = true;
        }
        for (size_t i = 1; i < cpuInfo->groups.size(); i++) {
            for (auto id : cpuInfo->groups[i].ids) {
                cpuLittleMap[id] = false;
            }
        }

        if (cpuLittleMap.find(mCpuIds[0]) == cpuLittleMap.end()) {
            MNN_ERROR("CPU ID %d is not valid. CpuIds will not be used.\n", mCpuIds[0]);
            valid = false;
            break;
        }

        auto cpuLittle = cpuLittleMap[mCpuIds[0]];
        for (size_t i = 1; i < mCpuIds.size(); i++) {
            if (cpuLittleMap.find(mCpuIds[i]) == cpuLittleMap.end()) {
                MNN_ERROR("CPU ID %d is not valid. CpuIds will not be used.\n", mCpuIds[i]);
                valid = false;
                break;
            }
            // Using the same group of CPU cores helps maximize multi thread performance.
            // Mixing little cores with others can lead to significant performance degradation, so it is strictly prohibited.
            // Even on architectures with more than two clusters, when little cores are not involved,
            // it's still strongly recommended to avoid cross-cluster usage between different big core groups.
            if (cpuLittleMap[mCpuIds[i]] != cpuLittle) {
                MNN_ERROR("CPU ID %d and %d are not from the same group. CpuIds will not be used.\n", mCpuIds[0], mCpuIds[i]);
                valid = false;
                break;
            }
        }

    } while (false);

    if(!valid) {
        mCpuIds.clear();
    }

    if(mCpuIds.empty()) {
        auto cpuInfo = MNNGetCPUInfo();
        if (cpuInfo->groups.size() == 0) {
            return;
        }
        switch (mPower) {
            case BackendConfig::Power_Low:
                    mCpuIds = cpuInfo->groups[0].ids;
                break;
            case BackendConfig::Power_High: {
                int selectCPUSize = 0;
                int groupIndex = cpuInfo->groups.size() - 1;
                while (selectCPUSize < mThreadNumber && groupIndex >= 0) {
                    auto& group = cpuInfo->groups[groupIndex];
                    mCpuIds.insert(mCpuIds.end(), group.ids.begin(), group.ids.end());
                    groupIndex--;
                    selectCPUSize += group.ids.size();
                }
            }
                break;
            default:
                break;
        }
    }
}
void CPURuntime::onReset(int numberThread, const BackendConfig* config, bool full) {
    if (config != nullptr) {
        mPower = config->power;
        if (full) {
            mPrecision = config->precision;
            mMemory = config->memory;
            mFlags = config->flags;
        }
    }
    mThreadNumber = numberThread;
    mCpuIds = hint().cpuIds;
    _validateCpuIds();
    mCpuMask = MNNGetCPUMask(mCpuIds);
    _resetThreadPool();
}

CPURuntime::CPURuntime(const Backend::Info& info) {
    auto rawAlloc = BufferAllocator::Allocator::createDefault();
    mStaticAllocator.reset(new EagerBufferAllocator(rawAlloc));
    mDynamic.resize(MNN_CPU_MAX_BUFFER_INDEX);
    for (auto& buf : mDynamic) {
        buf.root = rawAlloc;
    }
    mThreadNumber = info.numThread;
    mPower   = BackendConfig::Power_Normal;
    mMemory  = BackendConfig::Memory_Normal;
    mPrecision = BackendConfig::Precision_Normal;
    mCpuIds.clear();
    if (info.user != nullptr) {
        mPrecision = info.user->precision;
        mPower = info.user->power;
        mMemory = info.user->memory;
        mFlags = info.user->flags;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("create CPURuntime:%p\n", this);
#endif
}

CPURuntime:: ~ CPURuntime() {
    // Do nothing
}
float CPURuntime::onGetMemoryInMB() {
    auto staticMemoryInMB = mStaticAllocator->totalSize() / 1024.0f / 1024.0f;
    float dynamicMemoryInMB = 0.0f;
    for (auto& buf : mDynamic) {
        dynamicMemoryInMB += buf.currentSize / 1024.0f / 1024.0f;
    }
    return staticMemoryInMB + dynamicMemoryInMB;
}
bool CPURuntime::onCheckInfo(Backend::Info& info) const {
    info.numThread = mThreadNumber;
    return true;
}

Backend* CPURuntime::onCreate(const BackendConfig* config, Backend* origin) const {
    {
        mCpuIds = hint().cpuIds;
        _validateCpuIds();
        mCpuMask = MNNGetCPUMask(mCpuIds);
        _resetThreadPool();
    }
    if (hint().midMemoryPath.size() > 0) {
        if (mDynamicMmap.empty()) {
            // Only support set featuremap dir once
            mDynamicMmap.resize(2);
            auto mmapMem = BufferAllocator::Allocator::createMmap(hint().midMemoryPath.c_str(), "", "dynamic");
            for (auto& buf : mDynamicMmap) {
                buf.root = mmapMem;
            }
        }
    }
    if (hint().weightMemoryPath.size() > 0) {
        // forward_type, precision_type, memory_type, power_type
        std::string prefix = "0_0_0_0_";
        prefix[2] += mPrecision;
        prefix[4] += mMemory;
        prefix[6] += mPower;
        // prefix += hint().modelUUID + "_";
        if (nullptr == mStaticAllocatorMMap.get()) {
            // Only support set weightmap dir once. The sync.static marker must
            // also be evaluated only once, here: later calls would see the
            // sync file this very run wrote at its first onClearBuffer and
            // flip useCachedMmap into trust-cache mode mid-run, so executions
            // created after that (e.g. resize-time re-creations) would skip
            // weight loading while their STATIC buffers no longer come from
            // the mmap pool.
            bool autoRemove = true;
            bool syncValid = false;
            if (hint().useCachedMmap) {
                autoRemove = false;
                syncValid = BufferAllocator::Allocator::validateMmapSync(hint().weightMemoryPath.c_str(), prefix.c_str(), "static");
                const_cast<RuntimeHint&>(hint()).useCachedMmap += syncValid;
            }
            mStaticAllocatorRaw = mStaticAllocator;
            auto mmapMem = BufferAllocator::Allocator::createMmap(hint().weightMemoryPath.c_str(), prefix.c_str(), "static", autoRemove, syncValid);
            size_t mmapSize = static_cast<size_t>(hint().mmapFileSize) * 1024 * 1024;
            mStaticAllocator.reset(new EagerBufferAllocator(mmapMem, 32, mmapSize));
            mStaticAllocatorMMap = mStaticAllocator;
        }
    }
    auto precision = mPrecision;
    auto memory = mMemory;
    size_t flags = mFlags;
    if (nullptr != origin) {
        auto cpuBn = static_cast<CPUBackend*>(origin);
        mSharedDmaInfo = cpuBn->mDmaInfo;
    }
    if (nullptr != config) {
        precision = config->precision;
        flags = config->flags;
        memory = config->memory;
    }
#ifdef LOG_VERBOSE
    MNN_PRINT("cpu backend was created by runtime:%p\n", this);
#endif
    CPUBackend* res = nullptr;
    auto initThreadNumber = hint().initThreadNumber;
    do {
#ifdef MNN_USE_ARMV82
        auto core = MNNGetCoreFunctions();
        if (core->supportFp16arith && precision == BackendConfig::Precision_Low) {
            res = new Arm82Backend(this, memory);
            res->mRelatedFunctions = &(res->functions()->int8MatmulRelatedFunctions);
            break;
        }
#endif
#ifdef MNN_SUPPORT_BF16
        if (precision == BackendConfig::Precision_Low_BF16 && BF16Functions::get()) {
            res = new CPUBackend(this, precision, memory, MNN_FORWARD_CPU_EXTENSION);
            res->mCoreFunctions = BF16Functions::get();
            break;
        }
#endif
        if (flags == MNN_CPU_USE_DEFAULT_BACKEND) {
            // Default don't use multi-thread init
            res = new CPUBackend(this, precision, memory, MNN_FORWARD_CPU);
            break;
        }
#ifdef MNN_USE_SSE
        if (AVX2Backend::isValid()) {
            res = new AVX2Backend(this, memory, flags);
            break;
        }
#endif
#if defined(__riscv) && defined(MNN_USE_RVV)
        if (MNNGetCoreFunctions()->supportRVV) {
            res = new RVVBackend(this, precision, memory, MNN_FORWARD_CPU, flags);
            break;
        }
#endif
        res = new CPUBackend(this, precision, memory, MNN_FORWARD_CPU, flags);
    } while (false);
    mSharedDmaInfo = nullptr;
    return res;
}

int CPURuntime::onGetRuntimeStatus(RuntimeStatus statusEnum) const {
    switch (statusEnum) {
        case STATUS_SUPPORT_FP16: {
            return MNNGetCoreFunctions()->supportFp16arith;
            break;
        }
        case STATUS_SUPPORT_DOT_PRODUCT: {
            return MNNGetCoreFunctions()->supportSDot;
            break;
        }
#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
        case STATUS_SUPPORT_FUSED_PROJ: {
            return 1;
        }
#endif
        default: {
            MNN_ERROR("unsupported interface");
            break;
        }
    }

    return 0;
}

void CPURuntime::onGabageCollect(int level) {
    mStaticAllocator->release(false);
    if (nullptr != mStaticAllocatorMMap) {
        mStaticAllocatorMMap->release(false);
    }
    if (level >= 100) {
        for (auto& buf : mDynamic) {
            buf.release();
        }
    }
}


void CPURuntime::onConcurrencyBegin() const {
#ifdef MNN_USE_THREAD_POOL
    if (mTaskIndex < 0 && nullptr != mThreadPool) {
        mTaskIndex = mThreadPool->acquireWorkIndex();
    }
    if (mTaskIndex >= 0) {
        // mThreadOpen 0 -> 1, active ThreadPool
        // For next onConcurrencyBegin, will only add mThreadOpen
        if (0 == mThreadOpen) {
            mThreadPool->active();
        }
        mThreadOpen++;
    }
#else
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(mThreadNumber);
#endif
#endif
    _bindCPUCore();
}

void CPURuntime::onConcurrencyEnd() const {
#ifdef MNN_USE_THREAD_POOL
    if (mTaskIndex >= 0) {
        mThreadOpen--;
        mThreadOpen = mThreadOpen < 0 ? 0 : mThreadOpen;
        if (0 == mThreadOpen) {
            mThreadPool->releaseWorkIndex(mTaskIndex);
            mThreadPool->deactive();
            mTaskIndex = -1;
        }
    }
#endif
}

std::map<OpType, CPUBackend::Creator*>* CPUBackend::gCreator = nullptr;
void CPUBackend::initCreatorMap() {
    gCreator = new std::map<OpType, CPUBackend::Creator*>;
}

bool CPUBackend::addCreator(OpType t, Creator* c) {
    auto map = gCreator;
    if (map->find(t) != map->end()) {
        MNN_PRINT("Error: %d type has be added\n", t);
        return false;
    }
    map->insert(std::make_pair(t, c));
    return true;
}
BufferAllocator* CPURuntime::createDynamicBufferAlloctor(int index) const {
    if (hint().memoryAllocatorType == Runtime::Allocator_Defer) {
        return new DeferBufferAllocator(buffer(index));
    }
    if (nullptr != mStaticAllocatorRaw.get()) {
        return new EagerBufferAllocator(BufferAllocator::Allocator::createRecurse(mStaticAllocatorRaw.get()));
    }
    return new EagerBufferAllocator(BufferAllocator::Allocator::createRecurse(mStaticAllocator.get()));
}

#ifdef __OHOS__
// cpufreq can list every SMT thread while the app sees one CPU per sibling set.
// Keep the original IDs for affinity and only adjust unbound work distribution.
static std::vector<int> readOhosCoreCounts(const std::vector<CPUGroup>& groups) {
    std::vector<int> counts;
    for (const auto& group : groups) {
        int cores = 0;
        for (int id : group.ids) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", id);
            FILE* file = fopen(path, "r");
            if (!file) {
                return {};
            }
            // Both ranges and comma-separated lists begin with the lowest sibling ID.
            int first = -1;
            int parsed = fscanf(file, "%d", &first);
            fclose(file);
            if (parsed != 1 || first < 0 || first > id) {
                return {};
            }
            if (first == id) {
                ++cores;
            } else if (std::find(group.ids.begin(), group.ids.end(), first) == group.ids.end()) {
                return {};
            }
        }
        counts.emplace_back(cores);
    }
    return counts;
}

static const int* getOhosCoreCounts(const MNNCPUInfo& info, int threads) {
    // The topology has the same lifetime as MNNGetCPUInfo(). Affinity is per thread.
    static const auto counts = readOhosCoreCounts(info.groups);
    int cores = 0;
    for (int count : counts) {
        cores += count;
    }
    if (cores < threads || cores >= info.cpuNumber || cores > CPU_SETSIZE) {
        return nullptr;
    }
    // Require a compact mask covering exactly one CPU per core. Do not infer
    // this mapping from the size of a sparse or restricted affinity mask.
    cpu_set_t mask = {};
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0 || CPU_COUNT(&mask) != cores) {
        return nullptr;
    }
    for (int id = 0; id < cores; ++id) {
        if (!CPU_ISSET(id, &mask)) {
            return nullptr;
        }
    }
    return counts.data();
}
#endif

CPUBackend::CPUBackend(const CPURuntime* runtime, BackendConfig::PrecisionMode precision, BackendConfig::MemoryMode memory, MNNForwardType type, size_t flags) : Backend(type) {
#ifdef LOG_VERBOSE
    MNN_PRINT("cpu backend create\n");
#endif
    mMemory = memory;
    mRuntime = const_cast<CPURuntime*>(runtime);
    auto core = MNNGetCoreFunctions();
    mThreadNumber = mRuntime->mThreadNumber;
    mRelatedFunctions = &core->int8MatmulRelatedFunctions;

    // Compute Group Rate
    do {
        if (mThreadNumber <= 1 || mRuntime->mPower == BackendConfig::Power_Low) {
            break;
        }
        auto rate = mRuntime->hint().cpuDecreaseRate;
        if (rate >= 100 || rate <= 0) {
            break;
        }
        auto cpuInfo = MNNGetCPUInfo();
        if (cpuInfo->groups.size() < 2) {
            break;
        }
        if (cpuInfo->i8mm) {
            mComputeI = 28.f;
        } else if (cpuInfo->dot) {
            mComputeI = 14.f;
        } else {
            mComputeI = 7.f;
        }
        mGroupWithComputeRate.clear();
        float decreaseRate = (float)(rate) / 100.0f;
        int validCpuSize = (int)(cpuInfo->groups[cpuInfo->groups.size()-1].ids.size());
#ifdef __OHOS__
        const int* coreCounts = nullptr;
        if (mRuntime->mCpuIds.empty() && mRuntime->mPower == BackendConfig::Power_Normal) {
            coreCounts = getOhosCoreCounts(*cpuInfo, mThreadNumber);
            if (coreCounts) {
                validCpuSize = coreCounts[cpuInfo->groups.size() - 1];
            }
        }
#endif
        int groupIndex = (int)cpuInfo->groups.size()-2;
        validCpuSize = ALIMIN(validCpuSize, mThreadNumber);
        float totalComputeRate = 1.0f * validCpuSize;
        mGroupWithComputeRate.emplace_back(std::make_pair(totalComputeRate, validCpuSize));
        float currentRate = 1.0f;
        while (validCpuSize < mThreadNumber && groupIndex >= 0) {
            auto& group = cpuInfo->groups[groupIndex];
            auto size = group.ids.size();
#ifdef __OHOS__
            if (coreCounts) {
                size = coreCounts[groupIndex];
            }
#endif
            int selectSize = ALIMIN(mThreadNumber - validCpuSize, (int)size);
            validCpuSize += size;
            currentRate *= decreaseRate;
            totalComputeRate += currentRate * selectSize;
            mGroupWithComputeRate.emplace_back(std::make_pair(currentRate * selectSize, selectSize));
            groupIndex--;
        }
        for (auto& g : mGroupWithComputeRate) {
            g.first = g.first / totalComputeRate;
        }
    } while (false);
    auto dynamicAlloc = mRuntime->mSharedDmaInfo;
    if (nullptr == dynamicAlloc.get()) {
        mDmaInfo.reset(new CPURuntime::DynamicAllocator);
        mDmaInfo->mDynamicAllocator.reset(mRuntime->createDynamicBufferAlloctor(0));
        mDmaInfo->mCurrentDynamicAllocator = mDmaInfo->mDynamicAllocator.get();
        mDmaInfo->mCacheGroup.resize(MNN_CPU_MAX_BUFFER_INDEX);
        for (int i=0; i<mDmaInfo->mCacheGroup.size(); ++i) {
            mDmaInfo->mCacheGroup[i].reset(new CPUResizeCache);
        }
    } else {
        mDmaInfo = dynamicAlloc;
    }
    mPrecisionMode = precision;
    mCoreFunctions = MNNGetCoreFunctions();
    mInt8CoreFunctions = MNNGetInt8CoreFunctions();
    mCache = mDmaInfo->mCacheGroup[0].get();
}

CPUBackend::~CPUBackend() {
    // Do nothing
}

void CPUBackend::_prepareTensorMemory(const Tensor* srcTensor, const Tensor* dstTensor) const {
    // Only prepare the plans backing these tensors. Applying this backend's
    // unrelated plans can replace another graph's live shared arena.
    DeferBufferAllocator* previous = nullptr;
    for (auto tensor : {srcTensor, dstTensor}) {
        auto node = TensorUtils::getDescribeOrigin(tensor)->cpuDynamicNode;
        if (node == nullptr) {
            continue;
        }
        if (node->allocator != previous) {
            mRuntime->pCurrentStatus = node->allocator->apply();
            if (mRuntime->pCurrentStatus != NO_ERROR) {
                return;
            }
            previous = node->allocator;
        }
        // refTensorContent / clone may not be in the allocator's attached tensor list.
        const_cast<Tensor*>(tensor)->buffer().host = static_cast<uint8_t*>(node->base) + node->offset;
    }
}

void CPUBackend::onExecuteBegin() const {
    mInitWorkQueue.reset();
    mRuntime->pCurrentStatus = mDmaInfo->mDynamicAllocator->apply();
    if (NO_ERROR != mRuntime->pCurrentStatus) {
        return;
    }
    if (nullptr != mDmaInfo->mDynamicAllocatorBackup.get()) {
        mRuntime->pCurrentStatus = mDmaInfo->mDynamicAllocatorBackup->apply();
    }
}

void CPUBackend::onExecuteEnd() const {
    // Do nothing
}

void CPUBackend::onResizeBegin() {
    mDmaInfo->mCurrentDynamicAllocator->reset();
}
bool CPUBackend::onSelectDynamicAllocator(int index, int maxIndex) {
    if (maxIndex > 2) {
        return false;
    }
    if (maxIndex == 2 && mDmaInfo->mDynamicAllocatorBackup.get() == nullptr) {
        mDmaInfo->mDynamicAllocatorBackup.reset(mRuntime->createDynamicBufferAlloctor(1));
    }
    if (1 == index) {
        mDmaInfo->mCurrentDynamicAllocator = mDmaInfo->mDynamicAllocatorBackup.get();
    } else {
        mRuntime->buffer(0)->release();
        mDmaInfo->mCurrentDynamicAllocator = mDmaInfo->mDynamicAllocator.get();
    }
    mCache = mDmaInfo->mCacheGroup[index].get();
    return true;
}

ErrorCode CPUBackend::onResizeEnd() {
    getCache()->release();
    auto code = mDmaInfo->mCurrentDynamicAllocator->compute();
    if (NO_ERROR != code) {
        return code;
    }
    return NO_ERROR;
}

Backend::MemObj* CPUBackend::allocBuffer(size_t size, Tensor* dest, StorageType storageType) {
    auto originMem = TensorUtils::getDescribeOrigin(dest)->mem.get();
    if (nullptr != originMem) {
        if (static_cast<CPUMemObj*>(originMem)->getSize() >= size) {
            return originMem;
        } else {
            TensorUtils::getDescribeOrigin(dest)->mem = nullptr;
        }
    }
    TensorUtils::getDescribeOrigin(dest)->cpuDynamicNode = nullptr;
    // MNN_PRINT("Acquire size = %d\n", size);
    if (size <= 0) {
        MNN_PRINT("Acquire buffer size = %lu\n", size);
        MNN_ASSERT(false);
        return nullptr;
    }
    // if (size > LARGE_MEMORY) {
    //     MNN_PRINT("Size larger than 500 M :%d\n", size);
    // }
    auto& buffer = dest->buffer();
    auto des = TensorUtils::getDescribe(dest);
    MemChunk chunk;
    BufferAllocator* staticAllocator = mRuntime->mStaticAllocator.get();
    switch (storageType) {
        case STATIC: {
            chunk = mRuntime->mStaticAllocator->alloc(size, false);
            if (chunk.invalid() && nullptr != mRuntime->mStaticAllocatorRaw.get()) {
                chunk = mRuntime->mStaticAllocatorRaw->alloc(size, false);
                staticAllocator = mRuntime->mStaticAllocatorRaw.get();
            }
            break;
        }
        case DYNAMIC: {
            chunk = mDmaInfo->mCurrentDynamicAllocator->alloc(size, false);
            break;
        }
        case DYNAMIC_SEPERATE: {
            chunk = mDmaInfo->mCurrentDynamicAllocator->alloc(size, true);
            break;
        }
        default:
            MNN_ASSERT(false);
            break;
    }

    if (chunk.invalid()) {
        MNN_ERROR("Alloc buffer error for cpu backend\n");
        return nullptr;
    }

    Backend::MemObj* res = nullptr;

    // CPU tensor allocation uses a whole chunk; sub-chunk offsets are not introduced here.
    MNN_ASSERT(chunk.node() == nullptr || chunk.second == 0);
    TensorUtils::getDescribeOrigin(dest)->cpuDynamicNode = storageType == STATIC ? nullptr : chunk.node();
    if (storageType == STATIC) {
        res = new CPUMemObj(staticAllocator, chunk, size);
    } else {
        res = new CPUMemObj(mDmaInfo->mCurrentDynamicAllocator, chunk, size);
        chunk.attach(dest);
    }
    if (chunk.ptr()) {
        buffer.host = chunk.ptr();
     }
    TensorUtils::getDescribeOrigin(dest)->offset = 0;
    return res;
}

void CPUBackend::enqueueTask(std::function<int()>&& task) {
    if (mInitWorkQueue != nullptr) {
        mInitWorkQueue->postTask(std::move(task));
    } else {
        task();
    }
}

bool CPUBackend::onCanShareBuffer(const Tensor* source, const Tensor* view) const {
    return TensorUtils::isBufferLayoutCompatible(source, view, 0) &&
        getTensorSize(source, true) == getTensorSize(view, true);
}

Backend::MemObj* CPUBackend::onAcquire(const MNN::Tensor* nativeTensorConst, StorageType storageType) {
    if (nativeTensorConst == nullptr) {
        return nullptr;
    }
    //FUNC_PRINT_ALL(nativeTensorConst, p);
    auto nativeTensor = (Tensor*)nativeTensorConst;
    auto size = getTensorSize(nativeTensor, true);
    return allocBuffer(size, nativeTensor, storageType);
}

static OpType _getRealOpType(OpType opType) {
    switch (opType) {
        case OpType_Convolution:
            return OpType_ConvInt8;
        case OpType_ConvolutionDepthwise:
            return OpType_DepthwiseConvInt8;
        default:
            return opType;
    }
}

// A Conv / DepthwiseConv may be promoted to Int8 execution purely based on the
// int8 quantAttr of its input/output tensors. Guard against promoting an op that
// carries no quantized weight data (e.g. a Conv listed in skip_quant_op_names but
// still surrounded by int8 tensors): the ConvInt8 executor would later dereference
// a missing quan weight (null symmetricQuan) and crash. Non-conv ops are unaffected.
static bool _convHasQuantWeight(const MNN::Op* op) {
    auto opType = op->type();
    if (opType != OpType_Convolution && opType != OpType_ConvolutionDepthwise) {
        return true;
    }
    auto conv2d = op->main_as_Convolution2D();
    if (nullptr == conv2d) {
        return false;
    }
    auto quan = conv2d->quanParameter();
    if (nullptr != quan && (nullptr != quan->buffer() || nullptr != conv2d->external())) {
        return true;
    }
    auto symmetric = conv2d->symmetricQuan();
    if (nullptr != symmetric && nullptr != symmetric->weight()) {
        return true;
    }
    return false;
}
void* CPUBackend::onMapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* srcTensor) {
    if (static_cast<int>(getBytes(this, srcTensor)) != srcTensor->getType().bytes()) {
        return nullptr;
    }
    if (OpCommonUtils:: convertDimType(TensorUtils::getDescribe(srcTensor)->dimensionFormat) != dtype) {
        return nullptr;
    }
    _prepareTensorMemory(srcTensor, srcTensor);
    if (mRuntime->pCurrentStatus != NO_ERROR) {
        // Out of memory
        return nullptr;
    }
    return srcTensor->host<void>();
}

bool CPUBackend::onUnmapTensor(Tensor::MapType mtype, Tensor::DimensionType dtype, const Tensor* dstTensor, void* mapPtr) {
    if (static_cast<int>(getBytes(this, dstTensor)) != dstTensor->getType().bytes()) {
        return false;
    }
    if (OpCommonUtils:: convertDimType(TensorUtils::getDescribe(dstTensor)->dimensionFormat) != dtype) {
        return false;
    }
    return true;
}

size_t CPUBackend::getTensorSize(const Tensor* tensor, bool multiBytes) const {
    auto core = mCoreFunctions;
    size_t dataSize = 1;
    auto des = TensorUtils::getDescribe(tensor);
    const int dims = tensor->dimensions();
    if (dims < 0 || dims > MNN_MAX_TENSOR_DIM) {
        return 0;
    }
    for (int i = 0; i < dims; i++) {
        const int dim = tensor->length(i);
        if (dim <= 0) {
            return 0;
        }
        size_t currentDimSize = static_cast<size_t>(dim);
        if (des->dimensionFormat == MNN_DATA_FORMAT_NC4HW4 && 1 == i) {
            if (currentDimSize > SIZE_MAX - static_cast<size_t>(core->pack)) {
                return 0;
            }
            currentDimSize = UP_DIV(currentDimSize, core->pack) * core->pack;
        }
        if (dataSize > SIZE_MAX / currentDimSize) {
            return 0;
        }
        dataSize *= currentDimSize;
    }
    if (multiBytes) {
        size_t bytes = getBytes(this, tensor);
        if (bytes == 0 || dataSize > SIZE_MAX / bytes) {
            return 0;
        }
        return dataSize * bytes;
    }
    return dataSize;
}

size_t CPUBackend::getBytes(const Backend* backend, const Tensor* output) {
    size_t bytes = output->getType().bytes();
    auto core = static_cast<const CPUBackend*>(backend)->functions();
    auto quant = TensorUtils::getDescribe(output)->quantAttr.get();
    if (output->getType().code == halide_type_float) {
        bytes = core->bytes;
    }
    if (nullptr != quant && TensorUtils::getDescribe(output)->applyQuant) {
        bytes = 1;
    }
    return bytes;
}

DataType CPUBackend::getDataType(const Tensor* tensor) {
    auto des = TensorUtils::getDescribe(tensor);
    if (nullptr == des->quantAttr.get() || (!des->applyQuant)) {
        return DataType_DT_FLOAT;
    }
    return des->quantAttr->type;
}

/// get execution
Execution* CPUBackend::onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op) {
    /**
     BatchNorm it will be converted to scale
     for model convert, don't print error log
     */
    if (op->type() == OpType_BatchNorm) {
        return nullptr;
    }
    auto opType = op->type();
    if (outputs.size() > 0 && inputs.size() > 0) {
        bool outputQuant = TensorUtils::getDescribe(outputs[0])->quantAttr != nullptr && TensorUtils::getDescribe(outputs[0])->quantAttr->type == DataType_DT_INT8;
        bool inputQuant = TensorUtils::getDescribe(inputs[0])->quantAttr != nullptr && TensorUtils::getDescribe(inputs[0])->quantAttr->type == DataType_DT_INT8;
        if (inputQuant && outputQuant && _convHasQuantWeight(op)) {
            opType = _getRealOpType(opType);
        }
    }

    // TODO: rm this convert when merge diff datatyoe of op
    auto map  = gCreator;
    auto iter = map->find(opType);
    if (iter == map->end() ) {
        MNN_PRINT("Don't support type [%s]\n", MNN::EnumNameOpType(op->type()));
        return nullptr;
    }
    Execution* exe = nullptr;
    bool needCast = false;
    if (exe == nullptr) {
        exe = iter->second->onCreate(inputs, outputs, op, this);
    }
    return exe;
}
const Runtime* CPUBackend::getRuntime() {
    return mRuntime;
}

bool CPUBackend::onClearBuffer() {
    if (nullptr != mRuntime->mStaticAllocatorRaw.get()) {
        mRuntime->mStaticAllocator->sync();
        mRuntime->mStaticAllocator = mRuntime->mStaticAllocatorRaw;
        mRuntime->mStaticAllocatorRaw = nullptr;
        // The weight-mmap pool is sealed from here on: STATIC buffers acquired
        // later come from the raw allocator and are not backed by the cache
        // files, so executions created later (e.g. resize-time re-creations)
        // must load their weights instead of trusting the cache.
        if (mRuntime->hint().useCachedMmap > 1) {
            const_cast<RuntimeHint&>(mRuntime->hint()).useCachedMmap = 1;
        }
    }
    mCache->reset();
    mDmaInfo->mCurrentDynamicAllocator->release(true);
    return true;
}

std::pair<int, int> CPUBackend::multiThreadDivide(int size) const {
    int sizeDivide = size / threadNumber();
    sizeDivide = UP_DIV(sizeDivide, mCoreFunctions->pack) * mCoreFunctions->pack;
    int scheduleNumber = 1;
    if (sizeDivide > 0) {
        scheduleNumber = UP_DIV(size, sizeDivide);
    }
    return std::make_pair(sizeDivide, scheduleNumber);
}
void CPUBackend::onCopyBuffer(const Tensor* srcTensor, const Tensor* dstTensor) const {
    _prepareTensorMemory(srcTensor, dstTensor);
    if (mRuntime->pCurrentStatus != NO_ERROR) {
        // Out of memory
        return;
    }
    auto& srcBuffer = srcTensor->buffer();
    auto& dstBuffer = dstTensor->buffer();
    if (srcBuffer.dimensions != dstBuffer.dimensions ) {
        if (srcBuffer.dim[srcBuffer.dimensions - 1].extent != 1 && dstBuffer.dim[dstBuffer.dimensions - 1].extent != 1) {
            MNN_ERROR("srcBuffer dimension not equal to dstBuffer, can't copy buffer\n");
        }
    }
    if (srcTensor->getDimensionType() == dstTensor->getDimensionType()) {
        for (int i = 0; i < srcBuffer.dimensions; ++i) {
            MNN_ASSERT(srcBuffer.dim[i].extent <= dstBuffer.dim[i].extent);
        }
    }
    if (nullptr == srcBuffer.host || nullptr == dstBuffer.host) {
        return;
    }
    std::unique_ptr<Tensor> wrapTensor;
    if (getDataType(srcTensor) != getDataType(dstTensor)) {
        auto dimType =  OpCommonUtils::convertDimType(TensorUtils::getDescribe(srcTensor)->dimensionFormat);
        auto convertType = CPUCastCreator::FlOAT_TO_INT8;
        if (getDataType(srcTensor) == DataType_DT_INT8) {
            convertType = CPUCastCreator::INT8_TO_FlOAT;
        }
        wrapTensor.reset(Tensor::createDevice(srcTensor->shape(), dstTensor->getType(), dimType));
        auto dstType = getDataType(dstTensor);
        if (dstType != DataType_DT_FLOAT) {
            wrapTensor->setType(dstType);
        }
        wrapTensor->buffer().host = (uint8_t*)MNNMemoryAllocAlign(getTensorSize(wrapTensor.get()) * wrapTensor->getType().bytes(), MNN_MEMORY_ALIGN_DEFAULT);

#ifdef LOG_VERBOSE
        MNN_PRINT("CPU backend copy tensor ptr:%p -> ptr:%p hostPtr:%p -> %p, format %d -> %d, dims: [",
        srcTensor, dstTensor, srcTensor->host<void>(), dstTensor->host<void>(), TensorUtils::getDescribe(srcTensor)->dimensionFormat, TensorUtils::getDescribe(dstTensor)->dimensionFormat);
        for (int i=0; i<srcTensor->dimensions(); ++i) {
            MNN_PRINT("%d ", srcTensor->length(i));
        }
        MNN_PRINT("]\n");
#endif

        TensorUtils::getDescribe(wrapTensor.get())->memoryType = Tensor::InsideDescribe::MEMORY_HOST;
        auto code = CPUCastCreator::cast(srcTensor, wrapTensor.get(), this, convertType);
        if (NO_ERROR != code) {
            MNN_ERROR("Error in CPUBackend::onCopyBuffer:cast\n");
        }
        srcTensor = wrapTensor.get();
    } else if (srcTensor->getType() != dstTensor->getType()) {
        MNN_ERROR("Input type not match session's tensor\n");
        return;
    }
    auto code = CPUTensorConverter::convert(srcTensor, dstTensor);
    if (NO_ERROR != code) {
        MNN_ERROR("Error in CPUBackend::onCopyBuffer:convert\n");
    }
}

class CPURuntimeCreator : public RuntimeCreator {
public:
    virtual Runtime* onCreate(const Backend::Info& info) const override {
        return new CPURuntime(info);
    }
    static bool _supportQuant(const Op* op, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
        auto otype = op->type();
        for (auto t : inputs) {
            auto des = TensorUtils::getDescribe(t);
            if (des->quantAttr == nullptr) {
                return false;
            }
            auto type = des->quantAttr->type;
            if (type != DataType_DT_INT8) {
                return false;
            }
        }
        switch (otype) {
            case OpType_Convolution:
            case OpType_ConvolutionDepthwise:
                if (inputs.size() > 1) {
                    return false;
                }
                if (op->main_as_Convolution2D() && op->main_as_Convolution2D()->weight() != nullptr) {
                    return false;
                } else {
                    return true;
                }
            case OpType_ConvInt8:
            case OpType_DepthwiseConvInt8:
                return true;
                // case OpType_Eltwise:
            case OpType_Raster:
            {
                for (auto input : inputs) {
                    if (TensorUtils::getDescribe(input)->quantAttr->scale != TensorUtils::getDescribe(outputs[0])->quantAttr->scale || TensorUtils::getDescribe(input)->quantAttr->zero != TensorUtils::getDescribe(outputs[0])->quantAttr->zero) {
                        return false;
                    }
                    if (TensorUtils::getDescribe(input)->quantAttr.get() && TensorUtils::getDescribe(outputs[0])->quantAttr.get() && (TensorUtils::getDescribe(input)->quantAttr.get()->scale == 0 || TensorUtils::getDescribe(outputs[0])->quantAttr.get()->scale == 0)) {
                        return false;
                    }
                }
                return true;
            }
            case OpType_Pooling:
                if (TensorUtils::getDescribe(inputs[0])->quantAttr->scale != TensorUtils::getDescribe(outputs[0])->quantAttr->scale || TensorUtils::getDescribe(inputs[0])->quantAttr->zero != TensorUtils::getDescribe(outputs[0])->quantAttr->zero) {
                    return false;
                }
                if (op->main_as_Pool() && op->main_as_Pool()->type() == PoolType_MAXPOOL ) {
                    return true;
                } else if (op->main_as_Pool() && op->main_as_Pool()->type() == PoolType_AVEPOOL) {
                    return true;
                } else {
                    return false;
                }
            case OpType_Softmax:
                return true;
            case OpType_LayerNorm:
                return true;
#ifdef MNN_SUPPORT_QUANT_EXTEND
            case OpType_ReLU:
                if (TensorUtils::getDescribe(inputs[0])->quantAttr.get() != TensorUtils::getDescribe(outputs[0])->quantAttr.get()) {
                    return false;
                }
                // now just relu without slope support quant
                if ((op->main_as_Relu() == nullptr) || op->main_as_Relu()->slope() == 0.f) {
                    return true;
                } else {
                    return false;
                }
            case OpType_BinaryOp:
                return true;
            case OpType_Scale:
                return true;
            case OpType_Interp:
                return true;
            case OpType_UnaryOp:
                if (op->main_as_UnaryOp()->tableInt8() || op->main_as_UnaryOp()->opType() == UnaryOpOperation_NEG || op->main_as_UnaryOp()->opType() == UnaryOpOperation_ABS || op->main_as_UnaryOp()->opType() == UnaryOpOperation_SIGN) {
                    return true;
                } else {
                    return false;
                }
            case OpType_PReLU:
                return true;
#endif
            default:
                break;
        }
        return false;
    }
    virtual bool onSetQuantInfo(const Op* op, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) const override {
        if (nullptr == op) {
            return true;
        }
        auto res = _supportQuant(op, inputs, outputs);
        for (auto t : outputs) {
            TensorUtils::getDescribe(t)->applyQuant = res;
        }
        return res;
    }
};


#ifdef MNN_SUPPORT_BF16
extern void registerBF16Backend();
#endif
#ifdef ENABLE_ARMV82
extern void registerArm82RuntimeCreator();
#endif
void registerCPURuntimeCreator() {
    MNNCoreFunctionInit();
#if defined(MNN_INTERNAL_ENABLED) && defined(__aarch64__)
    // Stable metric bits describe available dispatch paths, not per-operator execution.
    enum CPUISA : uint32_t {
        ISA_NEON = 0,
        ISA_FP16 = 1u << 0,
        ISA_SDOT = 1u << 1,
        ISA_I8MM = 1u << 2,
        ISA_BFMMLA = 1u << 3,
        ISA_SME2 = 1u << 4,
    };
    auto core = MNNGetCoreFunctions();
    core->isaMask = (core->supportSDot ? ISA_SDOT : ISA_NEON) | (core->supportI8mm ? ISA_I8MM : ISA_NEON);
#ifdef MNN_USE_ARMV82
    core->isaMask |= core->supportFp16arith ? ISA_FP16 : ISA_NEON;
#endif
#ifdef MNN_SUPPORT_BF16
    core->isaMask |= core->supportI8mm ? ISA_BFMMLA : ISA_NEON;
#endif
#ifdef MNN_SME2
    core->isaMask |= core->supportSME2 ? ISA_SME2 : ISA_NEON;
#endif
#endif
    CPUBackend::initCreatorMap();
    registerCPUOps();
#ifdef MNN_SUPPORT_BF16
    registerBF16Backend();
#endif
#ifdef MNN_USE_ARMV82
    registerArm82RuntimeCreator();
#endif
    // TODO: Merge _initCoreFunction MNNFunctionInit and cpuinfo_arm_init
    MNNInsertExtraRuntimeCreator(MNN_FORWARD_CPU, new CPURuntimeCreator);
};
} // namespace MNN
