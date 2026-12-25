#ifndef MNN_CANN_RUNTIME_INTERNAL_HPP
#define MNN_CANN_RUNTIME_INTERNAL_HPP

#include "CANNRuntime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "core/Macro.h"

namespace MNN {
namespace CANN {

inline size_t alignUp(size_t value, size_t align) {
    if (align <= 1) {
        return value;
    }
    return (value + align - 1) & ~(align - 1);
}

inline uint64_t nowUs() {
    auto now = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count());
}

inline float bitsToFloatHost(int32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

#if defined(__linux__)
struct CannCpuMask {
    unsigned long bits[16];
};

inline pid_t cannGetTid() {
    return static_cast<pid_t>(syscall(SYS_gettid));
}

inline int cannGetCurrentCpu() {
    unsigned cpu = 0;
#ifdef __NR_getcpu
    if (syscall(__NR_getcpu, &cpu, nullptr, nullptr) == 0) {
        return static_cast<int>(cpu);
    }
#endif
    return -1;
}

inline int cannPinSelfToCpu(int cpuId) {
    if (cpuId < 0 || cpuId >= static_cast<int>(sizeof(CannCpuMask) * 8)) {
        return -1;
    }
    CannCpuMask mask;
    std::memset(&mask, 0, sizeof(mask));
    const size_t wordBits = sizeof(unsigned long) * 8;
    mask.bits[static_cast<size_t>(cpuId) / wordBits] |= (1UL << (static_cast<size_t>(cpuId) % wordBits));
    return static_cast<int>(syscall(__NR_sched_setaffinity, cannGetTid(), sizeof(mask), &mask));
}

inline int cannPinSelfToCpuMask(const std::vector<int>& cpuIds) {
    if (cpuIds.empty()) {
        return -1;
    }
    CannCpuMask mask;
    std::memset(&mask, 0, sizeof(mask));
    const size_t wordBits = sizeof(unsigned long) * 8;
    bool anyValid = false;
    for (int cpuId : cpuIds) {
        if (cpuId >= 0 && cpuId < static_cast<int>(sizeof(CannCpuMask) * 8)) {
            mask.bits[static_cast<size_t>(cpuId) / wordBits] |= (1UL << (static_cast<size_t>(cpuId) % wordBits));
            anyValid = true;
        }
    }
    if (!anyValid) {
        return -1;
    }
    return static_cast<int>(syscall(__NR_sched_setaffinity, cannGetTid(), sizeof(mask), &mask));
}

inline std::vector<int> cannGetAllowedCpus() {
    std::vector<int> out;
    int maxCpus = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
    if (maxCpus <= 0) {
        maxCpus = 16;
    }
    maxCpus = std::min<int>(maxCpus, 64);
    CannCpuMask mask;
    std::memset(&mask, 0, sizeof(mask));
    const size_t wordBits = sizeof(unsigned long) * 8;
    // Raw Linux __NR_sched_getaffinity returns the positive byte count written on success (< 0 on error).
    // On HarmonyOS NEXT, newly spawned app threads start with a soft primary-thread-only affinity mask (e.g. [0..8]
    // out of 18 SMT threads) even though the app's hard cpuset permits all SMT siblings via sched_setaffinity.
#if !defined(__OHOS__)
    if (syscall(__NR_sched_getaffinity, cannGetTid(), sizeof(mask), &mask) > 0) {
        for (int c = 0; c < maxCpus; ++c) {
            if ((mask.bits[static_cast<size_t>(c) / wordBits] & (1UL << (static_cast<size_t>(c) % wordBits))) != 0UL) {
                out.push_back(c);
            }
        }
        if (static_cast<int>(out.size()) * 2 == maxCpus && out.front() == 0 &&
            out.back() == static_cast<int>(out.size()) - 1) {
            out.clear();
        }
    }
#else
    (void)mask;
    (void)wordBits;
#endif
    if (out.empty()) {
        for (int c = 0; c < maxCpus; ++c) {
            out.push_back(c);
        }
    }
    return out;
}
#endif

struct CannCalibratedBigTopology {
    std::vector<int> bigClusterCpus;
    std::vector<std::vector<int>> physCoreThreads;
};

const CannCalibratedBigTopology& cannGetCalibratedBigTopology();

int getProfOpsMode();
extern std::atomic<uint64_t> gProfCpuGemvUs;

// Allocates uniform 144 MiB ION banks (with [0..512 KiB) reserved for mirrored shared constants)
// underneath MNN's standard EagerBufferAllocator.
class CANNIonBankAllocator : public BufferAllocator::Allocator {
public:
    CANNIonBankAllocator(const CANNRuntime* rt, CANNRuntime::IonPoolKind kind) : mRuntime(rt), mKind(kind) {}

    virtual MemChunk onAlloc(size_t size, size_t align) override {
        (void)align;
        if (!mRuntime || size > kVmUsableBankBytes) {
            MNN_ERROR("[MNN_CANN_VM] Allocation size %zu B exceeds single ION bank capacity (%zu B)\n", size,
                      kVmUsableBankBytes);
            return MemChunk(nullptr, 0);
        }
        CANNIonBank* bank = mRuntime->acquireIonBank(mKind);
        if (!bank) {
            return MemChunk(nullptr, 0);
        }
        return MemChunk(static_cast<void*>(bank), kSharedConstHeaderBytes);
    }

    virtual void onRelease(MemChunk chunk) override {
        if (!mRuntime || cannChunkInvalid(chunk)) {
            return;
        }
        auto* bank = static_cast<CANNIonBank*>(cannChunkBase(chunk));
        mRuntime->releaseIonBank(bank, mKind);
    }

private:
    const CANNRuntime* mRuntime = nullptr;
    CANNRuntime::IonPoolKind mKind = CANNRuntime::IonPoolKind::Static;
};

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_RUNTIME_INTERNAL_HPP
