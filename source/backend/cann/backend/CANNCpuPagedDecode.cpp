#include "CANNExecutionBackend.hpp"
#include "CANNRuntimeInternal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include "core/Macro.h"

namespace MNN {
namespace CANN {

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
static inline int32x4_t sdot16_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}

#if defined(__aarch64__)
static inline float32x4_t neonExpNegClamped4(float32x4_t x) {
    const float32x4_t u = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87.0f)), vdupq_n_f32(80.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(u, 1.4426950408889634f));
    float32x4_t f = vfmsq_n_f32(u, n, 0.693145751953125f);
    f = vfmsq_n_f32(f, n, 1.428606765330187e-6f);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), f, vdupq_n_f32(0.0083333338f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    const int32x4_t pow2Bits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2Bits));
}

static inline float32x4_t neonSilu4(float32x4_t x) {
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), neonExpNegClamped4(x)));
}

static inline float32x4_t neonSigmoid4(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), neonExpNegClamped4(x)));
}
#endif
#endif

__attribute__((noinline)) static double cannBenchNeonCore(int iters) {
    const uint64_t t0 = nowUs();
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    int32x4_t i0 = vdupq_n_s32(1), i1 = vdupq_n_s32(2), i2 = vdupq_n_s32(3), i3 = vdupq_n_s32(4);
    int32x4_t i4 = vdupq_n_s32(5), i5 = vdupq_n_s32(6), i6 = vdupq_n_s32(7), i7 = vdupq_n_s32(8);
    int32x4_t i8 = vdupq_n_s32(9), i9 = vdupq_n_s32(10), i10 = vdupq_n_s32(11), i11 = vdupq_n_s32(12);
    int8x16_t a0 = vdupq_n_s8(3), b0 = vdupq_n_s8(5), a1 = vdupq_n_s8(7), b1 = vdupq_n_s8(2);
    asm volatile("" : "+w"(a0), "+w"(b0), "+w"(a1), "+w"(b1) : :);
    for (int i = 0; i < iters; ++i) {
        i0 = sdot16_s8(i0, a0, b0);
        i1 = sdot16_s8(i1, a1, b1);
        i2 = sdot16_s8(i2, a0, b1);
        i3 = sdot16_s8(i3, a1, b0);
        i4 = sdot16_s8(i4, b0, a1);
        i5 = sdot16_s8(i5, b1, a0);
        i6 = sdot16_s8(i6, a0, a1);
        i7 = sdot16_s8(i7, b0, b1);
        i8 = sdot16_s8(i8, a0, b0);
        i9 = sdot16_s8(i9, a1, b1);
        i10 = sdot16_s8(i10, a0, b1);
        i11 = sdot16_s8(i11, a1, b0);
    }
    asm volatile(""
                 : "+w"(i0), "+w"(i1), "+w"(i2), "+w"(i3), "+w"(i4), "+w"(i5), "+w"(i6), "+w"(i7), "+w"(i8), "+w"(i9),
                   "+w"(i10), "+w"(i11)
                 :
                 :);
#else
    volatile uint64_t sink = 1;
    for (int i = 0; i < iters * 8; ++i) {
        sink = sink * 1315423911ULL + static_cast<uint64_t>(i);
    }
#endif
    const uint64_t dt = std::max<uint64_t>(1ULL, nowUs() - t0);
    return static_cast<double>(iters) / static_cast<double>(dt);
}

// Pure-compute < 4 ms physical Prime/Mid core & 2-way SMT hyper-thread topology auto-calibrator:
// runs entirely inside temporary probe threads so the main RunSync caller thread affinity is NEVER touched,
// requires zero /proc/cpuinfo or /sys/devices/system/cpu SELinux permissions on HarmonyOS NEXT!
const CannCalibratedBigTopology& cannGetCalibratedBigTopology() {
    static std::once_flag sOnce;
    static CannCalibratedBigTopology sTopo;
    std::call_once(sOnce, []() {
#if defined(__linux__)
        const uint64_t tStart = nowUs();
        std::thread probe([&]() {
            const std::vector<int> allowed = cannGetAllowedCpus();
            if (allowed.size() <= 1) {
                return;
            }
            // Warm each CPU individually for ~1.5 ms right before its solo score:
            constexpr int kBenchIters = 32768;
            std::vector<std::pair<double, int>> scored;
            double bestScore = 0.0;
            for (int c : allowed) {
                if (cannPinSelfToCpu(c) != 0) {
                    continue;
                }
                const uint64_t tWarmEnd = nowUs() + 1500ULL;
                while (nowUs() < tWarmEnd) {
                    (void)cannBenchNeonCore(4096);
                }
                const double s0 = cannBenchNeonCore(kBenchIters);
                const double s1 = cannBenchNeonCore(kBenchIters);
                const double sc = std::max(s0, s1);
                scored.emplace_back(sc, c);
                if (sc > bestScore) {
                    bestScore = sc;
                }
            }
            if (scored.size() < 2 || bestScore <= 0.0) {
                return;
            }

            double minScore = scored[0].first;
            for (const auto& kv : scored) {
                if (kv.first > 0.0 && kv.first < minScore) {
                    minScore = kv.first;
                }
            }
            const double cutoff = (minScore > 0.0) ? std::min(0.38 * bestScore, 1.65 * minScore) : (0.38 * bestScore);

            // Filter out narrow Little efficiency cores (A510-class Little cores score ~1.0-1.15x minScore while
            // Prime/Mid cores score >= 2.0x minScore even when thermally throttled) and assign 1 dedicated pinned
            // worker per Prime/Mid hardware SMT thread to hide LPDDR5X DRAM latency across 1.1 GiB INT4 GEMV!
            std::vector<std::pair<double, int>> bigCands;
            int filteredLittle = 0;
            for (const auto& kv : scored) {
                if (kv.first >= cutoff) {
                    bigCands.push_back(kv);
                    sTopo.bigClusterCpus.push_back(kv.second);
                } else {
                    ++filteredLittle;
                }
            }
            for (size_t i = 1; i < bigCands.size(); ++i) {
                const auto cur = bigCands[i];
                size_t j = i;
                while (j > 0) {
                    const auto& prev = bigCands[j - 1];
                    const bool better = (std::fabs(cur.first - prev.first) > 1e-6) ? (cur.first > prev.first)
                                                                                   : (cur.second < prev.second);
                    if (!better) {
                        break;
                    }
                    bigCands[j] = prev;
                    --j;
                }
                bigCands[j] = cur;
            }
            if (bigCands.empty()) {
                return;
            }

            std::string grpStr;
            for (size_t i = 0; i < bigCands.size() && i < 12; ++i) {
                sTopo.physCoreThreads.push_back({bigCands[i].second});
                if (i > 0) {
                    grpStr += ",";
                }
                grpStr += std::to_string(bigCands[i].second);
            }
            MNN_ERROR(
                "[MNN_CANN_VM] Calibrated Big-Core Decode Pool in %.2f ms: %zu Prime/Mid hardware threads [%s] "
                "(probed=%zu, filteredLittle=%d)\n",
                static_cast<double>(nowUs() - tStart) / 1000.0, sTopo.physCoreThreads.size(), grpStr.c_str(),
                scored.size(), filteredLittle);
        });
        probe.join();
#endif
    });
    return sTopo;
}

void CANNRuntime::ensureBigDecodePoolLocked() const {
    if (mBigPoolInited) {
        return;
    }
    mBigPoolInited = true;
    mBigPoolStop.store(false, std::memory_order_relaxed);
    mBigPoolActive.store(false, std::memory_order_relaxed);
    mBigJobSeq = 0ULL;
    mBigJobState.store(0ULL, std::memory_order_relaxed);
    mBigJobTotal.store(0U, std::memory_order_relaxed);
    mBigJobGran.store(1U, std::memory_order_relaxed);
    mBigJobDone.store(0U, std::memory_order_relaxed);
    mBigActiveDrainers.store(0U, std::memory_order_relaxed);
    mBigCallerCpu.store(-1, std::memory_order_relaxed);

    const CannCalibratedBigTopology& topo = cannGetCalibratedBigTopology();
    mBigCoreIds = topo.bigClusterCpus;
    const bool hasDisjointGroups = (topo.physCoreThreads.size() >= 2);
    int numWorkers = hasDisjointGroups ? std::min<int>(10, static_cast<int>(topo.physCoreThreads.size())) : 6;
    const char* warmEnv = std::getenv("MNN_CANN_WARM_BIG");
    const bool forceFullBig = (warmEnv != nullptr && warmEnv[0] == '1');
    const auto powerMode = (mInfo.user != nullptr) ? mInfo.user->power : BackendConfig::Power_Normal;
    if (!forceFullBig && powerMode != BackendConfig::Power_High) {
        const int req = (mInfo.numThread > 0) ? mInfo.numThread : (powerMode == BackendConfig::Power_Low ? 2 : 4);
        const int cap = (powerMode == BackendConfig::Power_Low) ? std::min<int>(req, 4) : req;
        numWorkers = std::max<int>(1, std::min<int>(numWorkers, cap));
    }

    mBigWorkers.reserve(static_cast<size_t>(numWorkers));
    for (int w = 0; w < numWorkers; ++w) {
        std::vector<int> workerMask = hasDisjointGroups ? topo.physCoreThreads[static_cast<size_t>(w)] : mBigCoreIds;
        mBigWorkers.emplace_back([this, workerMask]() {
#if defined(__linux__)
            if (!workerMask.empty()) {
                (void)cannPinSelfToCpuMask(workerMask);
            }
#else
            (void)workerMask;
#endif
            uint64_t localSeq = 0ULL;
            while (!mBigPoolStop.load(std::memory_order_acquire)) {
                uint64_t readySeq = 0ULL;
                uint32_t spins = 0U;
                uint32_t warmTick = 0U;
                while (mBigPoolActive.load(std::memory_order_relaxed) &&
                       !mBigPoolStop.load(std::memory_order_relaxed)) {
                    const uint64_t st = mBigJobState.load(std::memory_order_acquire);
                    const uint64_t seq = (st >> 24);
                    if (seq != 0ULL && seq != localSeq) {
                        localSeq = seq;
                        if (static_cast<uint32_t>(st & 0xFFFFFFULL) != 0xFFFFFFU) {
                            readySeq = seq;
                            break;
                        }
                    }
                    if (mNpuDecodeInFlight.load(std::memory_order_relaxed)) {
                        const uint64_t dl = mNpuDecodeWarmDeadlineUs.load(std::memory_order_relaxed);
                        if (dl == 0ULL || nowUs() >= dl) {
                            mNpuDecodeInFlight.store(false, std::memory_order_relaxed);
                            break;
                        }
#if defined(__linux__)
                        const int callerCpu = mBigCallerCpu.load(std::memory_order_relaxed);
                        if (callerCpu >= 0 && cannGetCurrentCpu() == callerCpu) {
                            std::this_thread::yield();
                            continue;
                        }
#endif
                        // Keep each physical Big core's WALT/schedutil window warm across the short NPU Decode
                        // RunSync so the immediately-following CPU tail runs at boost frequency.
                        (void)cannBenchNeonCore(24);
                        spins = 0U;
                        if ((++warmTick & 31U) == 0U) {
                            std::this_thread::yield();
                        }
                        continue;
                    }
#if defined(__linux__)
                    if ((spins & 255U) == 0U) {
                        const int callerCpu = mBigCallerCpu.load(std::memory_order_relaxed);
                        if (callerCpu >= 0 && cannGetCurrentCpu() == callerCpu) {
                            std::this_thread::yield();
                            ++spins;
                            continue;
                        }
                    }
#endif
                    if (spins < 4096U) {
                        ++spins;
#if defined(__aarch64__) || defined(__arm64__)
                        asm volatile("yield" ::: "memory");
#endif
                    } else {
                        // Bounded idle spin: park on condition variable so an unhandled error or non-session flush()
                        // can NEVER leave background workers spinning at 100% CPU.
                        break;
                    }
                }
                if (readySeq == 0ULL) {
                    std::unique_lock<std::mutex> plock(mBigPoolMutex);
                    mBigPoolCv.wait(plock, [&]() {
                        if (mBigPoolStop.load(std::memory_order_relaxed)) {
                            return true;
                        }
                        const uint64_t st = mBigJobState.load(std::memory_order_acquire);
                        const uint64_t seq = (st >> 24);
                        if (seq != 0ULL && seq != localSeq && static_cast<uint32_t>(st & 0xFFFFFFULL) != 0xFFFFFFU) {
                            return true;
                        }
                        return mNpuDecodeInFlight.load(std::memory_order_relaxed) &&
                               mBigPoolActive.load(std::memory_order_relaxed);
                    });
                    if (mBigPoolStop.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const uint64_t st = mBigJobState.load(std::memory_order_acquire);
                    const uint64_t seq = (st >> 24);
                    if (seq == 0ULL || seq == localSeq) {
                        continue;
                    }
                    localSeq = seq;
                    if (static_cast<uint32_t>(st & 0xFFFFFFULL) == 0xFFFFFFU) {
                        continue;
                    }
                    readySeq = seq;
                }
                drainBigJob(readySeq);
            }
        });
    }
}

void CANNRuntime::setBigPoolActiveLocked(bool active) const {
    if (!mBigPoolInited) {
        return;
    }
    if (active) {
        if (!mBigPoolActive.load(std::memory_order_relaxed)) {
            {
                std::lock_guard<std::mutex> plock(mBigPoolMutex);
                mBigPoolActive.store(true, std::memory_order_release);
            }
            mBigPoolCv.notify_all();
        }
    } else if (mBigPoolActive.load(std::memory_order_relaxed)) {
        mBigCallerCpu.store(-1, std::memory_order_relaxed);
        mBigPoolActive.store(false, std::memory_order_release);
    }
}

void CANNRuntime::drainBigJob(uint64_t targetSeq) const {
    mBigActiveDrainers.fetch_add(1U, std::memory_order_acq_rel);
    uint64_t st = mBigJobState.load(std::memory_order_acquire);
    while ((st >> 24) == targetSeq) {
        const uint32_t cur = static_cast<uint32_t>(st & 0xFFFFFFULL);
        const uint32_t total = mBigJobTotal.load(std::memory_order_relaxed);
        if (cur >= total) {
            break;
        }
        const uint32_t gran = mBigJobGran.load(std::memory_order_relaxed);
        const uint32_t nxt = std::min<uint32_t>(total, cur + gran);
        const uint64_t desired = (targetSeq << 24) | static_cast<uint64_t>(nxt);
        if (mBigJobState.compare_exchange_weak(st, desired, std::memory_order_acquire, std::memory_order_relaxed)) {
            const auto* fnPtr = mBigJobFn;
            if (fnPtr) {
                (*fnPtr)(cur, nxt);
            }
            mBigJobDone.fetch_add(nxt - cur, std::memory_order_acq_rel);
            st = mBigJobState.load(std::memory_order_acquire);
        }
    }
    mBigActiveDrainers.fetch_sub(1U, std::memory_order_acq_rel);
}

void CANNRuntime::runParallelOnBigCoresLocked(uint32_t totalItems, uint32_t gran,
                                              const std::function<void(uint32_t, uint32_t)>& fn) const {
    if (totalItems == 0U) {
        return;
    }
    if (gran == 0U) {
        gran = 1U;
    }
    if (totalItems <= gran) {
        fn(0U, totalItems);
        return;
    }
    ensureBigDecodePoolLocked();
    if (mBigWorkers.empty()) {
        fn(0U, totalItems);
        return;
    }
    // Wait until every worker from the previous seq has completely exited drainBigJob before touching job fields.
    uint32_t fenceSpins = 0U;
    while (mBigActiveDrainers.load(std::memory_order_acquire) != 0U) {
        if (fenceSpins < 4096U) {
            ++fenceSpins;
#if defined(__aarch64__) || defined(__arm64__)
            asm volatile("yield" ::: "memory");
#endif
        } else {
            std::this_thread::yield();
        }
    }

#if defined(__linux__)
    mBigCallerCpu.store(cannGetCurrentCpu(), std::memory_order_relaxed);
#endif
    const uint64_t seq = (++mBigJobSeq) & 0xFFFFFFFFFFULL;
    const uint64_t validSeq = (seq == 0ULL) ? (++mBigJobSeq & 0xFFFFFFFFFFULL) : seq;
    mBigJobTotal.store(totalItems, std::memory_order_relaxed);
    mBigJobGran.store(gran, std::memory_order_relaxed);
    mBigJobDone.store(0U, std::memory_order_relaxed);
    mBigJobFn = &fn;
    {
        std::lock_guard<std::mutex> plock(mBigPoolMutex);
        mBigPoolActive.store(true, std::memory_order_relaxed);
        mBigJobState.store(validSeq << 24, std::memory_order_release);
    }
    mBigPoolCv.notify_all();

    // Caller thread actively steals work immediately alongside the disjoint Big-Core workers.
    drainBigJob(validSeq);

    uint32_t spins = 0U;
    while (mBigJobDone.load(std::memory_order_acquire) < totalItems) {
        if (spins < 32768U) {
            ++spins;
#if defined(__aarch64__) || defined(__arm64__)
            asm volatile("yield" ::: "memory");
#endif
        } else {
            std::this_thread::yield();
        }
    }
    // Seal validSeq with sentinel cur=0xFFFFFF and drain active workers before clearing stack-backed mBigJobFn!
    mBigJobState.store((validSeq << 24) | 0xFFFFFFULL, std::memory_order_release);
    spins = 0U;
    while (mBigActiveDrainers.load(std::memory_order_acquire) != 0U) {
        if (spins < 4096U) {
            ++spins;
#if defined(__aarch64__) || defined(__arm64__)
            asm volatile("yield" ::: "memory");
#endif
        } else {
            std::this_thread::yield();
        }
    }
    mBigJobFn = nullptr;
}

void CANNRuntime::shutdownBigDecodePool() const {
    std::vector<std::thread> toJoin;
    {
        std::lock_guard<std::mutex> elock(mExecMutex);
        if (!mBigPoolInited) {
            return;
        }
        {
            std::lock_guard<std::mutex> plock(mBigPoolMutex);
            mBigPoolActive.store(false, std::memory_order_relaxed);
            mBigPoolStop.store(true, std::memory_order_release);
        }
        mBigPoolCv.notify_all();
        toJoin.swap(mBigWorkers);
        mBigPoolInited = false;
    }
    for (auto& t : toJoin) {
        if (t.joinable()) {
            t.join();
        }
    }
}

static inline uint64_t makeKvMirrorKey(int bankId, uint32_t offset) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(bankId)) << 32) | static_cast<uint64_t>(offset);
}

void CANNRuntime::invalidateCpuDecodeCache() const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    mCpuXCacheValid = false;
}

void CANNRuntime::invalidateCpuKvMirror(int bankId, uint32_t offset) const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    auto it = mCpuKvMirrors.find(makeKvMirrorKey(bankId, offset));
    if (it != mCpuKvMirrors.end()) {
        it->second.syncedFromIon = false;
        it->second.validSyncedLen = 0;
        it->second.hostDirty = false;
    }
}

void CANNRuntime::flushCpuKvMirrorToIon(int bankId, uint32_t offset) const {
    if (bankId < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mExecMutex);
    auto it = mCpuKvMirrors.find(makeKvMirrorKey(bankId, offset));
    if (it == mCpuKvMirrors.end() || !it->second.hostDirty || it->second.data.empty()) {
        return;
    }
    uint8_t* ionBase = nullptr;
    {
        std::lock_guard<std::mutex> block(mBankMutex);
        if (static_cast<size_t>(bankId) < mAllBanks.size() && mAllBanks[static_cast<size_t>(bankId)]) {
            ionBase = mAllBanks[static_cast<size_t>(bankId)]->hostPtr;
        }
    }
    if (ionBase) {
        const size_t copyBytes = it->second.data.size() * sizeof(uint16_t);
        if (static_cast<size_t>(offset) + copyBytes <= kVmBankBytes) {
            std::memcpy(ionBase + offset, it->second.data.data(), copyBytes);
            it->second.hostDirty = false;
        }
    }
}

void CANNRuntime::resetPagedDecodeSession() const {
    std::lock_guard<std::mutex> lock(mExecMutex);
    mInPagedCpuDecodeTail = false;
    mCpuXCacheValid = false;
    setBigPoolActiveLocked(false);
}

void CANNRuntime::syncCpuKvMirrorsBeforeNpuCmdLocked(const int* bankIds, int numBanks, const int32_t cmd[16]) const {
    if (mCpuKvMirrors.empty() || !bankIds) {
        return;
    }
    const uint32_t op = static_cast<uint32_t>(cmd[0]);
    if (op == kVmOpGqaFlashAttn && numBanks >= 6) {
        for (int s = 0; s < 2; ++s) {
            const int bid = bankIds[4 + s];
            const uint32_t off = static_cast<uint32_t>(cmd[10 + s]);
            auto it = mCpuKvMirrors.find(makeKvMirrorKey(bid, off));
            if (it != mCpuKvMirrors.end()) {
                it->second.syncedFromIon = false;
                it->second.validSyncedLen = 0;
                it->second.hostDirty = false;
            }
        }
    } else if (op == kVmOpLinearAttn && numBanks >= 7) {
        const bool resetSt = ((static_cast<uint32_t>(cmd[12]) & 4U) != 0U);
        const int bids[2] = {bankIds[5], bankIds[6]};
        const uint32_t offs[2] = {static_cast<uint32_t>(cmd[9]), static_cast<uint32_t>(cmd[10])};
        for (int s = 0; s < 2; ++s) {
            auto it = mCpuKvMirrors.find(makeKvMirrorKey(bids[s], offs[s]));
            if (it != mCpuKvMirrors.end()) {
                if (it->second.hostDirty && !resetSt && !it->second.data.empty()) {
                    uint8_t* ionBase = nullptr;
                    {
                        std::lock_guard<std::mutex> block(mBankMutex);
                        if (bids[s] >= 0 && static_cast<size_t>(bids[s]) < mAllBanks.size() &&
                            mAllBanks[static_cast<size_t>(bids[s])]) {
                            ionBase = mAllBanks[static_cast<size_t>(bids[s])]->hostPtr;
                        }
                    }
                    if (ionBase) {
                        std::memcpy(ionBase + offs[s], it->second.data.data(),
                                    it->second.data.size() * sizeof(uint16_t));
                    }
                }
                it->second.syncedFromIon = false;
                it->second.hostDirty = false;
            }
        }
    }
}

bool CANNRuntime::tryExecPagedDecodeOnCpuLocked(const int* bankIds, int numBanks, const int32_t cmd[16],
                                                ErrorCode& outRc) const {
    if (mNumStagingSlots.load(std::memory_order_acquire) <= 0 || !bankIds) {
        return false;
    }
    const uint32_t op = static_cast<uint32_t>(cmd[0]);

    // 1. Decode (M == 1) W4A16 GEMV on a virtual paged host weight bank:
    //    Execute directly in-place over cached Host RAM (`kBurst=8` INT4 weights) using 6-thread ARMv8.2 NEON SDOT,
    //    eliminating ~350 ms/tok of Write-Combine uncached ION staging memcpy!
    if (op == kVmOpW4A16MatMul && cmd[1] == 1 && numBanks >= 3) {
        CANNIonBank* xBank = nullptr;
        CANNIonBank* yBank = nullptr;
        CANNIonBank* wBank = nullptr;
        {
            std::lock_guard<std::mutex> block(mBankMutex);
            const int xBid = bankIds[0];
            const int yBid = bankIds[1];
            const int wBid = bankIds[2];
            if (wBid >= 0 && static_cast<size_t>(wBid) < mAllBanks.size()) {
                wBank = mAllBanks[static_cast<size_t>(wBid)].get();
            }
            if (!wBank || !wBank->isPagedHost || !wBank->hostPtr) {
                return false;
            }
            // Keep the first numStage paged banks (P0 in S0, P1 in S1) permanently zero-copy resident on NPU
            // during Decode so ALL 9 physical weight banks (7 pinned + 2 staging = 1,291.5 MiB) execute on NPU!
            // Once mInPagedCpuDecodeTail begins (first P2+ bank), stay strictly on CPU to preserve monotonic cut.
            const int numStage = mNumStagingSlots.load(std::memory_order_relaxed);
            if (!mInPagedCpuDecodeTail && wBank->pagedOrderIdx >= 0 && wBank->pagedOrderIdx < numStage) {
                return false;
            }
            if (xBid >= 0 && static_cast<size_t>(xBid) < mAllBanks.size()) {
                xBank = mAllBanks[static_cast<size_t>(xBid)].get();
            }
            if (yBid >= 0 && static_cast<size_t>(yBid) < mAllBanks.size()) {
                yBank = mAllBanks[static_cast<size_t>(yBid)].get();
            }
        }
        if (!xBank || !xBank->hostPtr || !yBank || !yBank->hostPtr) {
            outRc = COMPUTE_SIZE_ERROR;
            return true;
        }

        // Flush any pending NPU commands (pinned Layers 0..17 + resident P0/P1 Layers 18..19) once upon entering tail!
        if (mCmdCount > 0) {
            ErrorCode frc = flushLocked();
            if (frc != NO_ERROR) {
                outRc = frc;
                return true;
            }
        }

        mInPagedCpuDecodeTail = true;
        ensureBigDecodePoolLocked();
        const uint64_t tCpu0 = (getProfOpsMode() > 0) ? nowUs() : 0ULL;

        const uint32_t K = static_cast<uint32_t>(cmd[2]);
        const uint32_t N = static_cast<uint32_t>(cmd[3]);
        const uint32_t xOff = static_cast<uint32_t>(cmd[4]);
        const uint32_t wOff = static_cast<uint32_t>(cmd[5]);
        const uint32_t sOff = static_cast<uint32_t>(cmd[6]);
        const int32_t bOff = cmd[7];
        const uint32_t yOff = static_cast<uint32_t>(cmd[8]);
        const int32_t zOff = cmd[9];
        const uint32_t flags = static_cast<uint32_t>(cmd[10]);
        const bool fuseSwiGLU = ((flags & 1U) != 0U);
        const bool hasZero = (zOff >= 0);

        if (K == 0U || (K & 63U) != 0U || N == 0U) {
            outRc = COMPUTE_SIZE_ERROR;
            return true;
        }
        const uint32_t kTiles = K / 64U;
        const uint32_t nTiles = (N + 127U) / 128U;
        const uint32_t outElems = fuseSwiGLU ? (N >> 1U) : N;

        // Prepare & quantize X once per unique (xBankId, xOff, K), reusing across sibling projections (xHit)!
        const bool xHit = mCpuXCacheValid && (mCpuXBankId == bankIds[0]) && (mCpuXOff == xOff) && (mCpuXK == K);
        if (!xHit) {
            if (mCpuXRawFp16.size() < K) {
                mCpuXRawFp16.resize(K);
            }
            if (mCpuXLoQ.size() < static_cast<size_t>(kTiles) * 32ULL) {
                mCpuXLoQ.resize(static_cast<size_t>(kTiles) * 32ULL);
                mCpuXHiQ.resize(static_cast<size_t>(kTiles) * 32ULL);
            }
            if (mCpuXScale.size() < kTiles) {
                mCpuXScale.resize(kTiles);
                mCpuXSum.resize(kTiles);
            }
            std::memcpy(mCpuXRawFp16.data(), xBank->hostPtr + xOff, static_cast<size_t>(K) * sizeof(uint16_t));

            float xf[64];
            for (uint32_t ki = 0; ki < kTiles; ++ki) {
                const uint16_t* xh = mCpuXRawFp16.data() + static_cast<size_t>(ki) * 64ULL;
                float blockSum = 0.0f;
                float maxAbs = 0.0f;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                float32x4_t vSum0 = vdupq_n_f32(0.0f);
                float32x4_t vSum1 = vdupq_n_f32(0.0f);
                float32x4_t vMax0 = vdupq_n_f32(0.0f);
                float32x4_t vMax1 = vdupq_n_f32(0.0f);
                for (uint32_t c = 0; c < 64U; c += 8U) {
                    const uint16x8_t vh = vld1q_u16(xh + c);
                    const float32x4_t vf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vh)));
                    const float32x4_t vf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(vh)));
                    vst1q_f32(xf + c + 0U, vf0);
                    vst1q_f32(xf + c + 4U, vf1);
                    vSum0 = vaddq_f32(vSum0, vf0);
                    vSum1 = vaddq_f32(vSum1, vf1);
                    vMax0 = vmaxq_f32(vMax0, vabsq_f32(vf0));
                    vMax1 = vmaxq_f32(vMax1, vabsq_f32(vf1));
                }
                blockSum = vaddvq_f32(vaddq_f32(vSum0, vSum1));
                maxAbs = vmaxvq_f32(vmaxq_f32(vMax0, vMax1));
#else
                CANNExecutionBackend::fp16ToFp32(xh, xf, 64);
                for (int c = 0; c < 64; ++c) {
                    blockSum += xf[c];
                    const float a = std::fabs(xf[c]);
                    if (a > maxAbs)
                        maxAbs = a;
                }
#endif
                mCpuXSum[ki] = blockSum;
                const float xSc = (maxAbs > 1e-12f) ? (maxAbs / 127.0f) : 0.0f;
                const float invSc = (maxAbs > 1e-12f) ? (127.0f / maxAbs) : 0.0f;
                mCpuXScale[ki] = xSc;

                int8_t* dstLo = mCpuXLoQ.data() + static_cast<size_t>(ki) * 32ULL;
                int8_t* dstHi = mCpuXHiQ.data() + static_cast<size_t>(ki) * 32ULL;
                if (maxAbs <= 1e-12f) {
                    std::memset(dstLo, 0, 32);
                    std::memset(dstHi, 0, 32);
                } else {
                    for (int j = 0; j < 8; ++j) {
                        for (int r = 0; r < 4; ++r) {
                            const int kBase = r * 16 + 2 * j;
                            int q0 = static_cast<int>(std::lrintf(xf[kBase + 0] * invSc));
                            int q1 = static_cast<int>(std::lrintf(xf[kBase + 1] * invSc));
                            q0 = std::max(-127, std::min(127, q0));
                            q1 = std::max(-127, std::min(127, q1));
                            dstLo[4 * j + r] = static_cast<int8_t>(q0);
                            dstHi[4 * j + r] = static_cast<int8_t>(q1);
                        }
                    }
                }
            }
            mCpuXCacheValid = true;
            mCpuXBankId = bankIds[0];
            mCpuXOff = xOff;
            mCpuXK = K;
        }

        if (mCpuYOutFp16.size() < outElems) {
            mCpuYOutFp16.resize(outElems);
        }

        const uint8_t* wBasePtr = wBank->hostPtr + wOff;
        const uint16_t* sBasePtr = reinterpret_cast<const uint16_t*>(wBank->hostPtr + sOff);
        const uint16_t* bBasePtr =
            (bOff >= 0) ? reinterpret_cast<const uint16_t*>(wBank->hostPtr + static_cast<uint32_t>(bOff)) : nullptr;
        const int8_t* xLoPtr = mCpuXLoQ.data();
        const int8_t* xHiPtr = mCpuXHiQ.data();
        const float* xScalePtr = mCpuXScale.data();
        const float* xSumPtr = mCpuXSum.data();
        uint16_t* yOutBuf = mCpuYOutFp16.data();
        const uint32_t szTileStride = hasZero ? 256U : 128U;

        auto computeTileSpan = [&](uint32_t niBegin, uint32_t niEnd) {
            alignas(64) float accTile[128];
            for (uint32_t ni = niBegin; ni < niEnd; ++ni) {
#if !(defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__)))
                std::memset(accTile, 0, sizeof(accTile));
#endif
                for (uint32_t ki0 = 0; ki0 < kTiles; ki0 += 8U) {
                    const uint32_t kCnt = std::min<uint32_t>(8U, kTiles - ki0);
                    const size_t burstTileBase =
                        static_cast<size_t>(ni) * static_cast<size_t>(kTiles) + static_cast<size_t>(ki0);
                    const uint8_t* wBurst = wBasePtr + burstTileBase * 4096ULL;
                    const uint16_t* sBurst = sBasePtr + burstTileBase * static_cast<size_t>(szTileStride);
                    const uint16_t* zBurst = hasZero ? (sBurst + static_cast<size_t>(kCnt) * 128ULL) : nullptr;

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                    const int8x16_t vMaskF0 = vdupq_n_s8(static_cast<int8_t>(0xF0));
                    const size_t wBlkStride = static_cast<size_t>(kCnt) * 256ULL;
                    const size_t sBlkStride = static_cast<size_t>(kCnt) * 8ULL;

                    // 4-Block (32-channel) g-outer NEON loop: keeps 8 FP32x4 accumulators in registers across
                    // g=0..kCnt-1, cutting xLo/xHi loads by 75%, and uses 16*qLo = SHL #4 + 16*qHi = AND 0xF0
                    // (compensated by *0.0625f on sF) to cut nibble-unpack shifts by 67% and accumulate Lo+Hi into a
                    // single SDOT register!
                    for (uint32_t p = 0; p < 4U; ++p) {
                        const uint32_t bBase = p * 4U;
                        float32x4_t acc0_0 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 0U) * 8U + 0U);
                        float32x4_t acc0_1 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 0U) * 8U + 4U);
                        float32x4_t acc1_0 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 1U) * 8U + 0U);
                        float32x4_t acc1_1 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 1U) * 8U + 4U);
                        float32x4_t acc2_0 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 2U) * 8U + 0U);
                        float32x4_t acc2_1 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 2U) * 8U + 4U);
                        float32x4_t acc3_0 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 3U) * 8U + 0U);
                        float32x4_t acc3_1 =
                            (ki0 == 0U) ? vdupq_n_f32(0.0f) : vld1q_f32(accTile + (bBase + 3U) * 8U + 4U);

                        const uint8_t* wSlot0 = wBurst + static_cast<size_t>(bBase + 0U) * wBlkStride;
                        const uint8_t* wSlot1 = wSlot0 + wBlkStride;
                        const uint8_t* wSlot2 = wSlot1 + wBlkStride;
                        const uint8_t* wSlot3 = wSlot2 + wBlkStride;
                        const uint16_t* sSlot0 = sBurst + static_cast<size_t>(bBase + 0U) * sBlkStride;
                        const uint16_t* sSlot1 = sSlot0 + sBlkStride;
                        const uint16_t* sSlot2 = sSlot1 + sBlkStride;
                        const uint16_t* sSlot3 = sSlot2 + sBlkStride;

                        for (uint32_t g = 0; g < kCnt; ++g) {
                            const uint32_t ki = ki0 + g;
                            const float xSc16 = xScalePtr[ki] * 0.0625f;
                            const float xSumVal = hasZero ? xSumPtr[ki] : 0.0f;
                            const int8_t* xLo = xLoPtr + static_cast<size_t>(ki) * 32ULL;
                            const int8_t* xHi = xHiPtr + static_cast<size_t>(ki) * 32ULL;
                            const int8x16_t xLo0 = vld1q_s8(xLo + 0);
                            const int8x16_t xLo1 = vld1q_s8(xLo + 16);
                            const int8x16_t xHi0 = vld1q_s8(xHi + 0);
                            const int8x16_t xHi1 = vld1q_s8(xHi + 16);
                            const uint16_t* zRowBase =
                                hasZero ? (zBurst + static_cast<size_t>(g) * 128ULL + bBase * 8U) : nullptr;

#define CANN_CPU_BLK8_STEP(WSLOT, SSLOT, ACC0, ACC1, ZOFF)                                                 \
    do {                                                                                                   \
        __builtin_prefetch((WSLOT) + 512, 0, 0);                                                           \
        __builtin_prefetch((WSLOT) + 640, 0, 0);                                                           \
        const uint16x8_t sH = vld1q_u16(SSLOT);                                                            \
        const float32x4_t sF0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(sH))), xSc16);  \
        const float32x4_t sF1 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(sH))), xSc16); \
        int32x4_t rSum[8];                                                                                 \
        for (int r = 0; r < 8; ++r) {                                                                      \
            const int8_t* wr = reinterpret_cast<const int8_t*>((WSLOT) + r * 32);                          \
            const int8x16_t wb0 = vld1q_s8(wr + 0);                                                        \
            const int8x16_t wb1 = vld1q_s8(wr + 16);                                                       \
            int32x4_t acc = sdot16_s8(vdupq_n_s32(0), vshlq_n_s8(wb0, 4), xLo0);                           \
            acc = sdot16_s8(acc, vandq_s8(wb0, vMaskF0), xHi0);                                            \
            acc = sdot16_s8(acc, vshlq_n_s8(wb1, 4), xLo1);                                                \
            rSum[r] = sdot16_s8(acc, vandq_s8(wb1, vMaskF0), xHi1);                                        \
        }                                                                                                  \
        const int32x4_t dI0 = vpaddq_s32(vpaddq_s32(rSum[0], rSum[1]), vpaddq_s32(rSum[2], rSum[3]));      \
        const int32x4_t dI1 = vpaddq_s32(vpaddq_s32(rSum[4], rSum[5]), vpaddq_s32(rSum[6], rSum[7]));      \
        (ACC0) = vfmaq_f32((ACC0), vcvtq_f32_s32(dI0), sF0);                                               \
        (ACC1) = vfmaq_f32((ACC1), vcvtq_f32_s32(dI1), sF1);                                               \
        if (hasZero) {                                                                                     \
            const uint16x8_t zH = vld1q_u16(zRowBase + (ZOFF));                                            \
            (ACC0) = vfmaq_n_f32((ACC0), vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(zH))), xSumVal);   \
            (ACC1) = vfmaq_n_f32((ACC1), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(zH))), xSumVal);  \
        }                                                                                                  \
        (WSLOT) += 256;                                                                                    \
        (SSLOT) += 8;                                                                                      \
    } while (0)

                            CANN_CPU_BLK8_STEP(wSlot0, sSlot0, acc0_0, acc0_1, 0U);
                            CANN_CPU_BLK8_STEP(wSlot1, sSlot1, acc1_0, acc1_1, 8U);
                            CANN_CPU_BLK8_STEP(wSlot2, sSlot2, acc2_0, acc2_1, 16U);
                            CANN_CPU_BLK8_STEP(wSlot3, sSlot3, acc3_0, acc3_1, 24U);
#undef CANN_CPU_BLK8_STEP
                        }

                        vst1q_f32(accTile + (bBase + 0U) * 8U + 0U, acc0_0);
                        vst1q_f32(accTile + (bBase + 0U) * 8U + 4U, acc0_1);
                        vst1q_f32(accTile + (bBase + 1U) * 8U + 0U, acc1_0);
                        vst1q_f32(accTile + (bBase + 1U) * 8U + 4U, acc1_1);
                        vst1q_f32(accTile + (bBase + 2U) * 8U + 0U, acc2_0);
                        vst1q_f32(accTile + (bBase + 2U) * 8U + 4U, acc2_1);
                        vst1q_f32(accTile + (bBase + 3U) * 8U + 0U, acc3_0);
                        vst1q_f32(accTile + (bBase + 3U) * 8U + 4U, acc3_1);
                    }
#else
                    for (uint32_t blk8 = 0; blk8 < 16U; ++blk8) {
                        const uint8_t* wSlot = wBurst + static_cast<size_t>(blk8 * kCnt) * 256ULL;
                        const uint16_t* sSlot = sBurst + static_cast<size_t>(blk8 * kCnt) * 8ULL;
                        for (uint32_t g = 0; g < kCnt; ++g) {
                            const uint32_t ki = ki0 + g;
                            const float xSc = xScalePtr[ki];
                            const int8_t* xLo = xLoPtr + static_cast<size_t>(ki) * 32ULL;
                            const int8_t* xHi = xHiPtr + static_cast<size_t>(ki) * 32ULL;
                            for (uint32_t r = 0; r < 8U; ++r) {
                                const int8_t* wr = reinterpret_cast<const int8_t*>(wSlot + r * 32U);
                                int32_t dot = 0;
                                for (int m = 0; m < 32; ++m) {
                                    const int8_t b = wr[m];
                                    const int8_t qLo = static_cast<int8_t>(static_cast<int8_t>(b << 4) >> 4);
                                    const int8_t qHi = static_cast<int8_t>(b >> 4);
                                    dot += static_cast<int32_t>(qLo) * static_cast<int32_t>(xLo[m]) +
                                           static_cast<int32_t>(qHi) * static_cast<int32_t>(xHi[m]);
                                }
                                const float sc = CANNExecutionBackend::halfToFloatScalar(sSlot[r]) * xSc;
                                accTile[blk8 * 8U + r] += static_cast<float>(dot) * sc;
                            }
                            wSlot += 256;
                            sSlot += 8;
                        }
                    }
                    if (hasZero) {
                        for (uint32_t g = 0; g < kCnt; ++g) {
                            const float xSumVal = xSumPtr[ki0 + g];
                            const uint16_t* zRow = zBurst + static_cast<size_t>(g) * 128ULL;
                            for (uint32_t c = 0; c < 128U; ++c) {
                                accTile[c] += CANNExecutionBackend::halfToFloatScalar(zRow[c]) * xSumVal;
                            }
                        }
                    }
#endif
                }

                const uint32_t n0 = ni * 128U;
                const uint32_t nValid = std::min<uint32_t>(128U, N - n0);
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                if (bBasePtr && nValid == 128U) {
                    for (uint32_t c = 0; c < 128U; c += 8U) {
                        const uint16x8_t bh = vld1q_u16(bBasePtr + n0 + c);
                        const float32x4_t b0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bh)));
                        const float32x4_t b1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bh)));
                        vst1q_f32(accTile + c + 0U, vaddq_f32(vld1q_f32(accTile + c + 0U), b0));
                        vst1q_f32(accTile + c + 4U, vaddq_f32(vld1q_f32(accTile + c + 4U), b1));
                    }
                } else
#endif
                    if (bBasePtr) {
                    for (uint32_t c = 0; c < nValid; ++c) {
                        accTile[c] += CANNExecutionBackend::halfToFloatScalar(bBasePtr[n0 + c]);
                    }
                }
                if (fuseSwiGLU) {
                    const uint32_t outValid = nValid >> 1U;
                    uint16_t* dst = yOutBuf + (n0 >> 1U);
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                    if (outValid == 64U) {
                        for (uint32_t c = 0; c < 64U; c += 8U) {
                            const float32x4x2_t gu0 = vld2q_f32(accTile + 2U * c + 0U);
                            const float32x4x2_t gu1 = vld2q_f32(accTile + 2U * c + 8U);
                            const float32x4_t r0 = vmulq_f32(neonSilu4(gu0.val[0]), gu0.val[1]);
                            const float32x4_t r1 = vmulq_f32(neonSilu4(gu1.val[0]), gu1.val[1]);
                            const uint16x8_t h8 =
                                vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1)));
                            vst1q_u16(dst + c, h8);
                        }
                    } else
#endif
                    {
                        float swiTmp[64] = {};
                        for (uint32_t c = 0; c < outValid; ++c) {
                            const float gate = accTile[2U * c + 0U];
                            const float up = accTile[2U * c + 1U];
                            const float neg = std::min(-gate, 80.0f);
                            swiTmp[c] = (gate / (1.0f + std::exp(neg))) * up;
                        }
                        CANNExecutionBackend::fp32ToFp16(swiTmp, dst, outValid);
                    }
                } else {
                    CANNExecutionBackend::fp32ToFp16(accTile, yOutBuf + n0, nValid);
                }
            }
        };

        if (nTiles >= 2U) {
            const uint32_t gran = (nTiles >= 256U) ? 2U : 1U;
            runParallelOnBigCoresLocked(nTiles, gran, [&](uint32_t beg, uint32_t end) { computeTileSpan(beg, end); });
        } else {
            computeTileSpan(0U, nTiles);
        }

        std::memcpy(yBank->hostPtr + yOff, yOutBuf, static_cast<size_t>(outElems) * sizeof(uint16_t));
        const bool clobbersX = (bankIds[1] == bankIds[0]) && (yOff < (xOff + K * sizeof(uint16_t))) &&
                               ((yOff + outElems * sizeof(uint16_t)) > xOff);
        if (clobbersX) {
            mCpuXCacheValid = false;
        }
        if (tCpu0 != 0ULL) {
            gProfCpuGemvUs.fetch_add(nowUs() - tCpu0, std::memory_order_relaxed);
        }
        outRc = NO_ERROR;
        return true;
    }

    // 2. Once inside the paged Decode tail with zero pending NPU commands (e.g. Layers 18..31 on Qwen3.5-4B),
    //    execute ALL remaining S==1 ops (RMSNorm/GatedRMSNorm, BinaryAdd/Mul/MulSilu, UnarySilu/Sigmoid,
    //    RoPE+QKNorm, GQA Attention, and GatedDeltaNet LinearAttention) directly on CPU + cached HostKvMirror
    //    so the entire Decode step issues strictly ONE single hiaiserver RunSync!
    if (mInPagedCpuDecodeTail && mCmdCount == 0) {
        auto resolvePtr = [&](int bid, bool allowSharedConst) -> uint8_t* {
            if (bid < 0) {
                return allowSharedConst ? mSharedConstShadow.data() : nullptr;
            }
            if (static_cast<size_t>(bid) < mAllBanks.size() && mAllBanks[static_cast<size_t>(bid)]) {
                return mAllBanks[static_cast<size_t>(bid)]->hostPtr;
            }
            return nullptr;
        };

        // OP 1: RMSNorm (M = 1..64: LayerNorm, per-head Q/K Norm, Fused Residual Add, AND cmd[6] == -2 GatedRMSNorm!)
        if (op == kVmOpRmsNorm && cmd[1] >= 1 && cmd[1] <= 64 && cmd[2] > 0 &&
            (static_cast<int64_t>(cmd[1]) * static_cast<int64_t>(cmd[2])) <= 32768 && numBanks >= 5) {
            const size_t M = static_cast<size_t>(cmd[1]);
            const size_t H = static_cast<size_t>(cmd[2]);
            const size_t total = M * H;
            const bool isGated = (cmd[4] >= 0) && (cmd[6] == -2);
            const bool hasRes = (cmd[4] >= 0) && !isGated;
            const bool needIn1 = (cmd[4] >= 0);

            const uint8_t* in0Base = nullptr;
            const uint8_t* in1Base = nullptr;
            uint8_t* resBase = nullptr;
            uint8_t* normBase = nullptr;
            const uint8_t* gBase = nullptr;
            {
                std::lock_guard<std::mutex> block(mBankMutex);
                in0Base = resolvePtr(bankIds[0], false);
                if (needIn1) {
                    in1Base = resolvePtr(bankIds[1], false);
                }
                if (hasRes) {
                    resBase = resolvePtr(bankIds[2], false);
                }
                normBase = resolvePtr(bankIds[3], false);
                gBase = resolvePtr(bankIds[4], true);
            }
            if (in0Base && normBase && gBase && (!needIn1 || in1Base) && (!hasRes || resBase)) {
                mCpuXCacheValid = false;
                if (mCpuTmp0Fp16.size() < total)
                    mCpuTmp0Fp16.resize(total);
                if (mCpuYOutFp16.size() < total)
                    mCpuYOutFp16.resize(total);
                std::memcpy(mCpuTmp0Fp16.data(), in0Base + static_cast<uint32_t>(cmd[3]), total * sizeof(uint16_t));
                if (needIn1) {
                    if (mCpuTmp1Fp16.size() < total)
                        mCpuTmp1Fp16.resize(total);
                    std::memcpy(mCpuTmp1Fp16.data(), in1Base + static_cast<uint32_t>(cmd[4]), total * sizeof(uint16_t));
                }
                const uint16_t* gPtr = nullptr;
                if (bankIds[4] < 0) {
                    gPtr = reinterpret_cast<const uint16_t*>(gBase + static_cast<uint32_t>(cmd[5]));
                } else {
                    if (mCpuGammaFp16.size() < H)
                        mCpuGammaFp16.resize(H);
                    std::memcpy(mCpuGammaFp16.data(), gBase + static_cast<uint32_t>(cmd[5]), H * sizeof(uint16_t));
                    gPtr = mCpuGammaFp16.data();
                }

                if (mCpuFloatBuf0.size() < total)
                    mCpuFloatBuf0.resize(total);
                if (mCpuFloatBuf1.size() < std::max(total, H))
                    mCpuFloatBuf1.resize(std::max(total, H));
                float* fBuf = mCpuFloatBuf0.data();
                float* f1Buf = mCpuFloatBuf1.data();

                CANNExecutionBackend::fp16ToFp32(mCpuTmp0Fp16.data(), fBuf, total);
                if (needIn1) {
                    CANNExecutionBackend::fp16ToFp32(mCpuTmp1Fp16.data(), f1Buf, total);
                }
                if (hasRes) {
                    for (size_t i = 0; i < total; ++i) {
                        fBuf[i] += f1Buf[i];
                    }
                    CANNExecutionBackend::fp32ToFp16(fBuf, mCpuTmp1Fp16.data(), total);
                    std::memcpy(resBase + static_cast<uint32_t>(cmd[6]), mCpuTmp1Fp16.data(), total * sizeof(uint16_t));
                }

                const float eps = bitsToFloatHost(cmd[8]);
                for (size_t r = 0; r < M; ++r) {
                    float* rowF = fBuf + r * H;
                    double sqSum = 0.0;
                    for (size_t c = 0; c < H; ++c) {
                        sqSum += static_cast<double>(rowF[c]) * static_cast<double>(rowF[c]);
                    }
                    const float invRms = 1.0f / std::sqrt(static_cast<float>(sqSum / static_cast<double>(H)) + eps);
                    if (isGated) {
                        const float* zRow = f1Buf + r * H;
                        size_t c = 0;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                        const float32x4_t vInv = vdupq_n_f32(invRms);
                        for (; c + 8 <= H; c += 8) {
                            const uint16x8_t gh = vld1q_u16(gPtr + c);
                            const float32x4_t g0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(gh)));
                            const float32x4_t g1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(gh)));
                            float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(rowF + c + 0), vInv), g0);
                            float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(rowF + c + 4), vInv), g1);
                            n0 = vcvt_f32_f16(vcvt_f16_f32(n0));
                            n1 = vcvt_f32_f16(vcvt_f16_f32(n1));
                            vst1q_f32(rowF + c + 0, vmulq_f32(n0, neonSilu4(vld1q_f32(zRow + c + 0))));
                            vst1q_f32(rowF + c + 4, vmulq_f32(n1, neonSilu4(vld1q_f32(zRow + c + 4))));
                        }
#endif
                        for (; c < H; ++c) {
                            const float normed =
                                CANNExecutionBackend::halfToFloatScalar(CANNExecutionBackend::floatToHalfScalar(
                                    rowF[c] * invRms * CANNExecutionBackend::halfToFloatScalar(gPtr[c])));
                            const float z = zRow[c];
                            const float siluZ = z / (1.0f + std::exp(std::min(-z, 80.0f)));
                            rowF[c] = normed * siluZ;
                        }
                    } else {
                        for (size_t c = 0; c < H; ++c) {
                            rowF[c] = rowF[c] * invRms * CANNExecutionBackend::halfToFloatScalar(gPtr[c]);
                        }
                    }
                }
                CANNExecutionBackend::fp32ToFp16(fBuf, mCpuYOutFp16.data(), total);
                std::memcpy(normBase + static_cast<uint32_t>(cmd[7]), mCpuYOutFp16.data(), total * sizeof(uint16_t));
                outRc = NO_ERROR;
                return true;
            }
        }

        // OP 5 / 6 / 7: BinaryAdd, BinaryMul, BinaryMulSilu
        if ((op == kVmOpBinaryAdd || op == kVmOpBinaryMul || op == kVmOpBinaryMulSilu) && cmd[1] > 0 &&
            cmd[1] <= 32768 && numBanks >= 3) {
            const size_t n = static_cast<size_t>(cmd[1]);
            const uint8_t* aBase = nullptr;
            const uint8_t* bBase = nullptr;
            uint8_t* cBase = nullptr;
            {
                std::lock_guard<std::mutex> block(mBankMutex);
                aBase = resolvePtr(bankIds[0], false);
                bBase = resolvePtr(bankIds[1], false);
                cBase = resolvePtr(bankIds[2], false);
            }
            if (aBase && bBase && cBase) {
                mCpuXCacheValid = false;
                if (mCpuTmp0Fp16.size() < n)
                    mCpuTmp0Fp16.resize(n);
                if (mCpuTmp1Fp16.size() < n)
                    mCpuTmp1Fp16.resize(n);
                if (mCpuYOutFp16.size() < n)
                    mCpuYOutFp16.resize(n);
                if (mCpuFloatBuf0.size() < n)
                    mCpuFloatBuf0.resize(n);
                if (mCpuFloatBuf1.size() < n)
                    mCpuFloatBuf1.resize(n);
                std::memcpy(mCpuTmp0Fp16.data(), aBase + static_cast<uint32_t>(cmd[2]), n * sizeof(uint16_t));
                std::memcpy(mCpuTmp1Fp16.data(), bBase + static_cast<uint32_t>(cmd[3]), n * sizeof(uint16_t));
                CANNExecutionBackend::fp16ToFp32(mCpuTmp0Fp16.data(), mCpuFloatBuf0.data(), n);
                CANNExecutionBackend::fp16ToFp32(mCpuTmp1Fp16.data(), mCpuFloatBuf1.data(), n);
                float* af = mCpuFloatBuf0.data();
                const float* bf = mCpuFloatBuf1.data();
                if (op == kVmOpBinaryAdd) {
                    for (size_t i = 0; i < n; ++i)
                        af[i] += bf[i];
                } else if (op == kVmOpBinaryMul) {
                    for (size_t i = 0; i < n; ++i)
                        af[i] *= bf[i];
                } else {
                    size_t i = 0;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                    for (; i + 4 <= n; i += 4) {
                        vst1q_f32(af + i, vmulq_f32(vld1q_f32(af + i), neonSilu4(vld1q_f32(bf + i))));
                    }
#endif
                    for (; i < n; ++i) {
                        const float b = bf[i];
                        af[i] *= (b / (1.0f + std::exp(std::min(-b, 80.0f))));
                    }
                }
                CANNExecutionBackend::fp32ToFp16(af, mCpuYOutFp16.data(), n);
                std::memcpy(cBase + static_cast<uint32_t>(cmd[4]), mCpuYOutFp16.data(), n * sizeof(uint16_t));
                outRc = NO_ERROR;
                return true;
            }
        }

        // OP 8: Unary SiLU (mode == 0) & Sigmoid (mode == 1)
        if (op == kVmOpUnarySilu && cmd[1] > 0 && cmd[1] <= 32768 && numBanks >= 2) {
            const size_t n = static_cast<size_t>(cmd[1]);
            const uint32_t mode = static_cast<uint32_t>(cmd[4]);
            const uint8_t* xBase = nullptr;
            uint8_t* yBase = nullptr;
            {
                std::lock_guard<std::mutex> block(mBankMutex);
                xBase = resolvePtr(bankIds[0], false);
                yBase = resolvePtr(bankIds[1], false);
            }
            if (xBase && yBase) {
                mCpuXCacheValid = false;
                if (mCpuTmp0Fp16.size() < n)
                    mCpuTmp0Fp16.resize(n);
                if (mCpuYOutFp16.size() < n)
                    mCpuYOutFp16.resize(n);
                if (mCpuFloatBuf0.size() < n)
                    mCpuFloatBuf0.resize(n);
                std::memcpy(mCpuTmp0Fp16.data(), xBase + static_cast<uint32_t>(cmd[2]), n * sizeof(uint16_t));
                float* xf = mCpuFloatBuf0.data();
                CANNExecutionBackend::fp16ToFp32(mCpuTmp0Fp16.data(), xf, n);
                size_t i = 0;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                for (; i + 4 <= n; i += 4) {
                    const float32x4_t vx = vld1q_f32(xf + i);
                    vst1q_f32(xf + i, (mode == 0U) ? neonSilu4(vx) : neonSigmoid4(vx));
                }
#endif
                for (; i < n; ++i) {
                    const float x = xf[i];
                    const float sig = 1.0f / (1.0f + std::exp(std::min(-x, 80.0f)));
                    xf[i] = (mode == 0U) ? (x * sig) : sig;
                }
                CANNExecutionBackend::fp32ToFp16(xf, mCpuYOutFp16.data(), n);
                std::memcpy(yBase + static_cast<uint32_t>(cmd[3]), mCpuYOutFp16.data(), n * sizeof(uint16_t));
                outRc = NO_ERROR;
                return true;
            }
        }

        // OP 3: Decode (S == 1) RoPE (+ optional fused per-head QK-Norm!)
        if (op == kVmOpRoPE && cmd[1] == 1 && numBanks >= 7) {
            const uint32_t nQ = static_cast<uint32_t>(cmd[2]);
            const uint32_t nKV = static_cast<uint32_t>(cmd[3]);
            const uint32_t D = static_cast<uint32_t>(cmd[4]);
            const uint32_t qDim = nQ * D;
            const uint32_t kDim = nKV * D;
            const uint32_t ropeDimArg = static_cast<uint32_t>(cmd[11]);
            const bool interleaved = ((ropeDimArg >> 16U) & 1U) != 0U;
            const bool normAfter = ((ropeDimArg >> 17U) & 1U) != 0U;
            const bool unitGamma = ((ropeDimArg >> 18U) & 1U) != 0U;
            const uint32_t rawRopeDim = ropeDimArg & 0xFFFFU;
            const uint32_t ropeDim = (rawRopeDim > 0U && rawRopeDim <= D) ? rawRopeDim : D;
            const uint32_t halfR = ropeDim / 2U;
            const uint32_t qgOffPlus1 = static_cast<uint32_t>(cmd[12]);
            const uint32_t kgOff = static_cast<uint32_t>(cmd[13]);
            const float qkEps = bitsToFloatHost(cmd[14]);
            const bool fuseQkNorm = (!normAfter) && (qgOffPlus1 > 0U) && (D == 128U || D == 256U);

            if (nQ > 0U && nKV > 0U && (D == 64U || D == 128U || D == 256U) && qDim <= 16384U && kDim <= 16384U &&
                (ropeDim & 1U) == 0U) {
                const uint8_t* qBase = nullptr;
                const uint8_t* kBase = nullptr;
                const uint8_t* cosBase = nullptr;
                const uint8_t* sinBase = nullptr;
                uint8_t* qoBase = nullptr;
                uint8_t* koBase = nullptr;
                const uint8_t* wBase = nullptr;
                {
                    std::lock_guard<std::mutex> block(mBankMutex);
                    qBase = resolvePtr(bankIds[0], false);
                    kBase = resolvePtr(bankIds[1], false);
                    cosBase = resolvePtr(bankIds[2], false);
                    sinBase = resolvePtr(bankIds[3], false);
                    qoBase = resolvePtr(bankIds[4], false);
                    koBase = resolvePtr(bankIds[5], false);
                    if (fuseQkNorm) {
                        wBase = resolvePtr(bankIds[6], true);
                    }
                }
                if (qBase && kBase && cosBase && sinBase && qoBase && koBase && (!fuseQkNorm || wBase)) {
                    mCpuXCacheValid = false;
                    if (mCpuTmp0Fp16.size() < qDim + kDim + 2U * ropeDim)
                        mCpuTmp0Fp16.resize(qDim + kDim + 2U * ropeDim);
                    uint16_t* qH = mCpuTmp0Fp16.data();
                    uint16_t* kH = qH + qDim;
                    uint16_t* cosH = kH + kDim;
                    uint16_t* sinH = cosH + ropeDim;
                    std::memcpy(qH, qBase + static_cast<uint32_t>(cmd[5]), qDim * sizeof(uint16_t));
                    std::memcpy(kH, kBase + static_cast<uint32_t>(cmd[6]), kDim * sizeof(uint16_t));
                    std::memcpy(cosH, cosBase + static_cast<uint32_t>(cmd[7]), ropeDim * sizeof(uint16_t));
                    std::memcpy(sinH, sinBase + static_cast<uint32_t>(cmd[8]), ropeDim * sizeof(uint16_t));

                    if (mCpuFloatBuf0.size() < qDim + kDim + 2U * ropeDim)
                        mCpuFloatBuf0.resize(qDim + kDim + 2U * ropeDim);
                    if (mCpuFloatBuf1.size() < qDim + kDim + 2U * D)
                        mCpuFloatBuf1.resize(qDim + kDim + 2U * D);
                    float* qF = mCpuFloatBuf0.data();
                    float* kF = qF + qDim;
                    float* cosF = kF + kDim;
                    float* sinF = cosF + ropeDim;
                    float* qoF = mCpuFloatBuf1.data();
                    float* koF = qoF + qDim;
                    float* qgF = koF + kDim;
                    float* kgF = qgF + D;

                    CANNExecutionBackend::fp16ToFp32(qH, qF, qDim);
                    CANNExecutionBackend::fp16ToFp32(kH, kF, kDim);
                    CANNExecutionBackend::fp16ToFp32(cosH, cosF, ropeDim);
                    CANNExecutionBackend::fp16ToFp32(sinH, sinF, ropeDim);

                    if (fuseQkNorm) {
                        uint16_t gTmp[512];
                        std::memcpy(gTmp, wBase + (qgOffPlus1 - 1U), D * sizeof(uint16_t));
                        std::memcpy(gTmp + D, wBase + kgOff, D * sizeof(uint16_t));
                        CANNExecutionBackend::fp16ToFp32(gTmp, qgF, D);
                        CANNExecutionBackend::fp16ToFp32(gTmp + D, kgF, D);
                        auto normHeads = [&](float* hF, uint32_t nH, const float* gF) {
                            for (uint32_t h = 0; h < nH; ++h) {
                                float* p = hF + h * D;
                                float sq = 0.0f;
                                for (uint32_t i = 0; i < D; ++i)
                                    sq += p[i] * p[i];
                                const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + qkEps);
                                for (uint32_t i = 0; i < D; ++i) {
                                    p[i] = CANNExecutionBackend::halfToFloatScalar(
                                        CANNExecutionBackend::floatToHalfScalar(p[i] * inv * gF[i]));
                                }
                            }
                        };
                        normHeads(qF, nQ, qgF);
                        normHeads(kF, nKV, kgF);
                    }

                    auto applyRope = [&](const float* src, float* dst, uint32_t nH) {
                        for (uint32_t h = 0; h < nH; ++h) {
                            const float* sp = src + h * D;
                            float* dp = dst + h * D;
                            if (interleaved && D == 64U && ropeDim == 64U) {
                                for (uint32_t i = 0; i < 32U; ++i) {
                                    const float x0 = sp[2U * i + 0U];
                                    const float x1 = sp[2U * i + 1U];
                                    dp[2U * i + 0U] = x0 * cosF[2U * i + 0U] - x1 * sinF[2U * i + 0U];
                                    dp[2U * i + 1U] = x1 * cosF[2U * i + 1U] + x0 * sinF[2U * i + 1U];
                                }
                                if (normAfter && unitGamma) {
                                    float sq = 0.0f;
                                    for (uint32_t i = 0; i < 64U; ++i)
                                        sq += dp[i] * dp[i];
                                    const float inv = 1.0f / std::sqrt(sq * (1.0f / 64.0f) + qkEps);
                                    for (uint32_t i = 0; i < 64U; ++i)
                                        dp[i] *= inv;
                                }
                            } else {
                                for (uint32_t i = 0; i < halfR; ++i) {
                                    const float xE = sp[i];
                                    const float xO = sp[halfR + i];
                                    dp[i] = xE * cosF[i] - xO * sinF[i];
                                    dp[halfR + i] = xO * cosF[halfR + i] + xE * sinF[halfR + i];
                                }
                                for (uint32_t i = ropeDim; i < D; ++i) {
                                    dp[i] = sp[i];
                                }
                            }
                        }
                    };
                    applyRope(qF, qoF, nQ);
                    applyRope(kF, koF, nKV);

                    if (mCpuYOutFp16.size() < qDim + kDim)
                        mCpuYOutFp16.resize(qDim + kDim);
                    CANNExecutionBackend::fp32ToFp16(qoF, mCpuYOutFp16.data(), qDim);
                    CANNExecutionBackend::fp32ToFp16(koF, mCpuYOutFp16.data() + qDim, kDim);
                    std::memcpy(qoBase + static_cast<uint32_t>(cmd[9]), mCpuYOutFp16.data(), qDim * sizeof(uint16_t));
                    std::memcpy(koBase + static_cast<uint32_t>(cmd[10]), mCpuYOutFp16.data() + qDim,
                                kDim * sizeof(uint16_t));
                    outRc = NO_ERROR;
                    return true;
                }
            }
        }

        // OP 4: Decode (S == 1) GQA Attention with Cached HostKvMirror + Real-Time Write-Through to ION!
        if (op == kVmOpGqaFlashAttn && cmd[1] == 1 && numBanks >= 6) {
            const uint32_t pastLen = static_cast<uint32_t>(cmd[2]);
            const uint32_t maxSeq = static_cast<uint32_t>(cmd[3]);
            const uint32_t nQ = static_cast<uint32_t>(cmd[4]);
            const uint32_t nKV = static_cast<uint32_t>(cmd[5]);
            const uint32_t D = static_cast<uint32_t>(cmd[6]);
            const uint32_t qOff = static_cast<uint32_t>(cmd[7]);
            const uint32_t kOff = static_cast<uint32_t>(cmd[8]);
            const uint32_t vOff = static_cast<uint32_t>(cmd[9]);
            const uint32_t kcOff = static_cast<uint32_t>(cmd[10]);
            const uint32_t vcOff = static_cast<uint32_t>(cmd[11]);
            const uint32_t outOff = static_cast<uint32_t>(cmd[12]);
            const float attnScale = bitsToFloatHost(cmd[13]);
            const bool readOnlyKv = (cmd[14] != 0);

            if (nKV > 0U && nQ >= nKV && (nQ % nKV) == 0U && (D == 64U || D == 128U || D == 256U) && pastLen < maxSeq) {
                const uint8_t* qBase = nullptr;
                const uint8_t* kBase = nullptr;
                const uint8_t* vBase = nullptr;
                uint8_t* oBase = nullptr;
                uint8_t* kcBase = nullptr;
                uint8_t* vcBase = nullptr;
                {
                    std::lock_guard<std::mutex> block(mBankMutex);
                    qBase = resolvePtr(bankIds[0], false);
                    kBase = resolvePtr(bankIds[1], false);
                    vBase = resolvePtr(bankIds[2], false);
                    oBase = resolvePtr(bankIds[3], false);
                    kcBase = resolvePtr(bankIds[4], false);
                    vcBase = resolvePtr(bankIds[5], false);
                }
                if (qBase && kBase && vBase && oBase && kcBase && vcBase) {
                    mCpuXCacheValid = false;

                    const uint32_t qDim = nQ * D;
                    const uint32_t kvDim = nKV * D;
                    const uint32_t totalLen = pastLen + 1U;
                    const uint32_t gqaGroup = nQ / nKV;
                    const size_t cacheWords =
                        static_cast<size_t>(nKV) * static_cast<size_t>(maxSeq) * static_cast<size_t>(D);

                    CpuKvMirror& kMir = mCpuKvMirrors[makeKvMirrorKey(bankIds[4], kcOff)];
                    CpuKvMirror& vMir = mCpuKvMirrors[makeKvMirrorKey(bankIds[5], vcOff)];
                    auto syncKvCache = [&](CpuKvMirror& mir, int bid, uint32_t off, const uint8_t* ionBase) {
                        mir.bankId = bid;
                        mir.offset = off;
                        if (mir.data.size() < cacheWords) {
                            mir.data.resize(cacheWords);
                            mir.syncedFromIon = false;
                            mir.validSyncedLen = 0;
                        }
                        const uint32_t startPos = mir.syncedFromIon ? mir.validSyncedLen : 0U;
                        const uint32_t targetSyncLen = readOnlyKv ? totalLen : pastLen;
                        if (targetSyncLen > startPos) {
                            const uint32_t copyCnt = targetSyncLen - startPos;
                            const uint16_t* ion16 = reinterpret_cast<const uint16_t*>(ionBase + off);
                            for (uint32_t kh = 0; kh < nKV; ++kh) {
                                const size_t baseW =
                                    (static_cast<size_t>(kh) * static_cast<size_t>(maxSeq) + startPos) * D;
                                std::memcpy(mir.data.data() + baseW, ion16 + baseW,
                                            static_cast<size_t>(copyCnt) * static_cast<size_t>(D) * sizeof(uint16_t));
                            }
                        }
                        mir.syncedFromIon = true;
                        if (readOnlyKv) {
                            mir.validSyncedLen = std::max(mir.validSyncedLen, totalLen);
                        }
                    };
                    syncKvCache(kMir, bankIds[4], kcOff, kcBase);
                    syncKvCache(vMir, bankIds[5], vcOff, vcBase);

                    if (mCpuTmp0Fp16.size() < qDim + 2U * kvDim)
                        mCpuTmp0Fp16.resize(qDim + 2U * kvDim);
                    uint16_t* qNew = mCpuTmp0Fp16.data();
                    uint16_t* kNew = qNew + qDim;
                    uint16_t* vNew = kNew + kvDim;
                    std::memcpy(qNew, qBase + qOff, qDim * sizeof(uint16_t));
                    if (!readOnlyKv) {
                        std::memcpy(kNew, kBase + kOff, kvDim * sizeof(uint16_t));
                        std::memcpy(vNew, vBase + vOff, kvDim * sizeof(uint16_t));

                        uint16_t* kcIon16 = reinterpret_cast<uint16_t*>(kcBase + kcOff);
                        uint16_t* vcIon16 = reinterpret_cast<uint16_t*>(vcBase + vcOff);
                        for (uint32_t kh = 0; kh < nKV; ++kh) {
                            const size_t dstW = (static_cast<size_t>(kh) * static_cast<size_t>(maxSeq) + pastLen) * D;
                            std::memcpy(kMir.data.data() + dstW, kNew + kh * D, D * sizeof(uint16_t));
                            std::memcpy(vMir.data.data() + dstW, vNew + kh * D, D * sizeof(uint16_t));
                            std::memcpy(kcIon16 + dstW, kNew + kh * D, D * sizeof(uint16_t));
                            std::memcpy(vcIon16 + dstW, vNew + kh * D, D * sizeof(uint16_t));
                        }
                        kMir.validSyncedLen = std::max(kMir.validSyncedLen, totalLen);
                        vMir.validSyncedLen = std::max(vMir.validSyncedLen, totalLen);
                    }

                    if (mCpuYOutFp16.size() < qDim)
                        mCpuYOutFp16.resize(qDim);
                    const uint16_t* kCachePtr = kMir.data.data();
                    const uint16_t* vCachePtr = vMir.data.data();
                    uint16_t* oOutPtr = mCpuYOutFp16.data();

                    auto computeQHead = [&](uint32_t qh) {
                        const uint32_t kh = qh / gqaGroup;
                        const uint16_t* khBase = kCachePtr + static_cast<size_t>(kh) * static_cast<size_t>(maxSeq) * D;
                        const uint16_t* vhBase = vCachePtr + static_cast<size_t>(kh) * static_cast<size_t>(maxSeq) * D;
                        alignas(64) float qSc[256];
                        alignas(64) float oAcc[256];
                        CANNExecutionBackend::fp16ToFp32(qNew + qh * D, qSc, D);
                        for (uint32_t i = 0; i < D; ++i) {
                            qSc[i] *= attnScale;
                            oAcc[i] = 0.0f;
                        }
                        float mMax = -1e30f;
                        float lSum = 0.0f;
                        for (uint32_t t = 0; t < totalLen; ++t) {
                            const uint16_t* kt = khBase + static_cast<size_t>(t) * D;
                            const uint16_t* vt = vhBase + static_cast<size_t>(t) * D;
                            float score = 0.0f;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                            float32x4_t acc0 = vdupq_n_f32(0.0f);
                            float32x4_t acc1 = vdupq_n_f32(0.0f);
                            float32x4_t acc2 = vdupq_n_f32(0.0f);
                            float32x4_t acc3 = vdupq_n_f32(0.0f);
                            for (uint32_t i = 0; i < D; i += 16U) {
                                const uint16x8_t kh0 = vld1q_u16(kt + i + 0U);
                                const uint16x8_t kh1 = vld1q_u16(kt + i + 8U);
                                acc0 = vfmaq_f32(acc0, vld1q_f32(qSc + i + 0U),
                                                 vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(kh0))));
                                acc1 = vfmaq_f32(acc1, vld1q_f32(qSc + i + 4U),
                                                 vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(kh0))));
                                acc2 = vfmaq_f32(acc2, vld1q_f32(qSc + i + 8U),
                                                 vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(kh1))));
                                acc3 = vfmaq_f32(acc3, vld1q_f32(qSc + i + 12U),
                                                 vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(kh1))));
                            }
                            score = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
                            for (uint32_t i = 0; i < D; ++i) {
                                score += qSc[i] * CANNExecutionBackend::halfToFloatScalar(kt[i]);
                            }
#endif
                            float alpha = 1.0f;
                            float p = 1.0f;
                            if (t == 0U) {
                                mMax = score;
                                lSum = 1.0f;
                                alpha = 0.0f;
                                p = 1.0f;
                            } else if (score > mMax) {
                                alpha = std::exp(mMax - score);
                                mMax = score;
                                p = 1.0f;
                                lSum = lSum * alpha + 1.0f;
                            } else {
                                p = std::exp(score - mMax);
                                lSum += p;
                            }
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                            const float32x4_t vAlpha = vdupq_n_f32(alpha);
                            const float32x4_t vP = vdupq_n_f32(p);
                            for (uint32_t i = 0; i < D; i += 8U) {
                                const uint16x8_t vh = vld1q_u16(vt + i);
                                const float32x4_t vf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vh)));
                                const float32x4_t vf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(vh)));
                                float32x4_t o0 = vmulq_f32(vld1q_f32(oAcc + i + 0U), vAlpha);
                                float32x4_t o1 = vmulq_f32(vld1q_f32(oAcc + i + 4U), vAlpha);
                                vst1q_f32(oAcc + i + 0U, vfmaq_f32(o0, vf0, vP));
                                vst1q_f32(oAcc + i + 4U, vfmaq_f32(o1, vf1, vP));
                            }
#else
                            for (uint32_t i = 0; i < D; ++i) {
                                oAcc[i] = oAcc[i] * alpha + p * CANNExecutionBackend::halfToFloatScalar(vt[i]);
                            }
#endif
                        }
                        const float invL = (lSum > 1e-20f) ? (1.0f / lSum) : 0.0f;
                        for (uint32_t i = 0; i < D; ++i) {
                            oAcc[i] *= invL;
                        }
                        CANNExecutionBackend::fp32ToFp16(oAcc, oOutPtr + qh * D, D);
                    };

                    if (nQ >= 2U) {
                        runParallelOnBigCoresLocked(nQ, 1U, [&](uint32_t beg, uint32_t end) {
                            for (uint32_t qh = beg; qh < end; ++qh) {
                                computeQHead(qh);
                            }
                        });
                    } else {
                        for (uint32_t qh = 0; qh < nQ; ++qh) {
                            computeQHead(qh);
                        }
                    }

                    std::memcpy(oBase + outOff, oOutPtr, qDim * sizeof(uint16_t));
                    outRc = NO_ERROR;
                    return true;
                }
            }
        }

        // OP 9: Decode (S == 1) Qwen3.5 GatedDeltaNet LinearAttention with Cached HostKvMirror + ARMv8.2 FP16 NEON!
        if (op == kVmOpLinearAttn && cmd[1] == 1 && numBanks >= 7) {
            const uint32_t packedHeads = static_cast<uint32_t>(cmd[2]);
            const uint32_t packedDims = static_cast<uint32_t>(cmd[3]);
            const uint32_t Hk = (packedHeads >> 8U) & 0xFFU;
            const uint32_t Hv = packedHeads & 0xFFU;
            const uint32_t dk = (packedDims >> 16U) & 0xFFFFU;
            const uint32_t dv = packedDims & 0xFFFFU;
            const uint32_t qkvOff = static_cast<uint32_t>(cmd[4]);
            const uint32_t aOff = static_cast<uint32_t>(cmd[5]);
            const uint32_t bOff = static_cast<uint32_t>(cmd[6]);
            const uint32_t outOff = static_cast<uint32_t>(cmd[7]);
            const uint32_t paramOff = static_cast<uint32_t>(cmd[8]);
            const uint32_t convStateOff = static_cast<uint32_t>(cmd[9]);
            const uint32_t rnnStateOff = static_cast<uint32_t>(cmd[10]);
            const uint32_t flags = static_cast<uint32_t>(cmd[12]);
            const float qScale = bitsToFloatHost(cmd[13]);
            const float l2Eps = bitsToFloatHost(cmd[14]);

            if (Hk > 0U && Hv >= Hk && (Hv % Hk) == 0U && Hv <= 64U && dk == 128U && dv == 128U) {
                const uint8_t* qkvBase = nullptr;
                const uint8_t* aBase = nullptr;
                const uint8_t* bBase = nullptr;
                uint8_t* outBase = nullptr;
                const uint8_t* paramBase = nullptr;
                const uint8_t* convStBase = nullptr;
                const uint8_t* rnnStBase = nullptr;
                {
                    std::lock_guard<std::mutex> block(mBankMutex);
                    qkvBase = resolvePtr(bankIds[0], false);
                    aBase = resolvePtr(bankIds[1], false);
                    bBase = resolvePtr(bankIds[2], false);
                    outBase = resolvePtr(bankIds[3], false);
                    paramBase = resolvePtr(bankIds[4], false);
                    convStBase = resolvePtr(bankIds[5], false);
                    rnnStBase = resolvePtr(bankIds[6], false);
                }
                if (qkvBase && aBase && bBase && outBase && paramBase && convStBase && rnnStBase) {
                    mCpuXCacheValid = false;

                    const uint32_t Dconv = 2U * Hk * 128U + Hv * 128U;
                    const uint32_t outDim = Hv * 128U;
                    const uint32_t convWBytes = ((4U * Dconv * 2U) + 511U) & ~511U;
                    const size_t paramWords = static_cast<size_t>(convWBytes + 512U) / sizeof(uint16_t);
                    const size_t convStWords = 3ULL * static_cast<size_t>(Dconv);
                    const size_t rnnStWords = static_cast<size_t>(Hv) * 16384ULL;
                    const bool useL2 = (flags & 1U) != 0U;
                    const bool gateFold = (flags & 2U) != 0U;
                    const bool resetState = (flags & 4U) != 0U;

                    CpuKvMirror& pMir = mCpuKvMirrors[makeKvMirrorKey(bankIds[4], paramOff)];
                    if (!pMir.syncedFromIon || pMir.data.size() < paramWords) {
                        pMir.bankId = bankIds[4];
                        pMir.offset = paramOff;
                        pMir.data.resize(paramWords);
                        std::memcpy(pMir.data.data(), paramBase + paramOff, paramWords * sizeof(uint16_t));
                        pMir.syncedFromIon = true;
                        pMir.hostDirty = false;
                    }

                    CpuKvMirror& cMir = mCpuKvMirrors[makeKvMirrorKey(bankIds[5], convStateOff)];
                    cMir.bankId = bankIds[5];
                    cMir.offset = convStateOff;
                    if (cMir.data.size() < convStWords) {
                        cMir.data.resize(convStWords);
                        cMir.syncedFromIon = false;
                    }
                    if (resetState) {
                        std::memset(cMir.data.data(), 0, convStWords * sizeof(uint16_t));
                        cMir.syncedFromIon = true;
                    } else if (!cMir.syncedFromIon) {
                        std::memcpy(cMir.data.data(), convStBase + convStateOff, convStWords * sizeof(uint16_t));
                        cMir.syncedFromIon = true;
                    }

                    CpuKvMirror& rMir =
                        mCpuKvMirrors.emplace(makeKvMirrorKey(bankIds[6], rnnStateOff), CpuKvMirror{}).first->second;
                    rMir.bankId = bankIds[6];
                    rMir.offset = rnnStateOff;
                    if (rMir.data.size() < rnnStWords) {
                        rMir.data.resize(rnnStWords);
                        rMir.syncedFromIon = false;
                    }
                    if (resetState) {
                        std::memset(rMir.data.data(), 0, rnnStWords * sizeof(uint16_t));
                        rMir.syncedFromIon = true;
                    } else if (!rMir.syncedFromIon) {
                        std::memcpy(rMir.data.data(), rnnStBase + rnnStateOff, rnnStWords * sizeof(uint16_t));
                        rMir.syncedFromIon = true;
                    }

                    if (mCpuTmp0Fp16.size() < Dconv + 2U * Hv)
                        mCpuTmp0Fp16.resize(Dconv + 2U * Hv);
                    if (mCpuTmp1Fp16.size() < Dconv + 2U * Hk * 128U)
                        mCpuTmp1Fp16.resize(Dconv + 2U * Hk * 128U);
                    uint16_t* qkvIn = mCpuTmp0Fp16.data();
                    uint16_t* rawA = qkvIn + Dconv;
                    uint16_t* rawB = rawA + Hv;
                    std::memcpy(qkvIn, qkvBase + qkvOff, Dconv * sizeof(uint16_t));
                    std::memcpy(rawA, aBase + aOff, Hv * sizeof(uint16_t));
                    std::memcpy(rawB, bBase + bOff, Hv * sizeof(uint16_t));

                    // Stage 1: Depthwise Conv1D (K=4) + SiLU + Shift convState
                    uint16_t* convOut = mCpuTmp1Fp16.data();
                    uint16_t* qPrep = convOut + Dconv;
                    uint16_t* kPrep = qPrep + Hk * 128U;
                    const uint16_t* w0 = pMir.data.data();
                    const uint16_t* w1 = w0 + Dconv;
                    const uint16_t* w2 = w1 + Dconv;
                    const uint16_t* w3 = w2 + Dconv;
                    uint16_t* s0 = cMir.data.data();
                    uint16_t* s1 = s0 + Dconv;
                    uint16_t* s2 = s1 + Dconv;

                    if (mCpuFloatBuf0.size() < Dconv)
                        mCpuFloatBuf0.resize(Dconv);
                    float* convF = mCpuFloatBuf0.data();
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                    for (uint32_t c = 0; c < Dconv; c += 8U) {
                        auto ldLo = [](uint16x8_t v) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v))); };
                        auto ldHi = [](uint16x8_t v) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v))); };
                        const uint16x8_t vs0 = vld1q_u16(s0 + c), vw0 = vld1q_u16(w0 + c);
                        const uint16x8_t vs1 = vld1q_u16(s1 + c), vw1 = vld1q_u16(w1 + c);
                        const uint16x8_t vs2 = vld1q_u16(s2 + c), vw2 = vld1q_u16(w2 + c);
                        const uint16x8_t vs3 = vld1q_u16(qkvIn + c), vw3 = vld1q_u16(w3 + c);
                        float32x4_t a0 = vmulq_f32(ldLo(vs0), ldLo(vw0));
                        float32x4_t a1 = vmulq_f32(ldHi(vs0), ldHi(vw0));
                        a0 = vfmaq_f32(a0, ldLo(vs1), ldLo(vw1));
                        a1 = vfmaq_f32(a1, ldHi(vs1), ldHi(vw1));
                        a0 = vfmaq_f32(a0, ldLo(vs2), ldLo(vw2));
                        a1 = vfmaq_f32(a1, ldHi(vs2), ldHi(vw2));
                        a0 = vfmaq_f32(a0, ldLo(vs3), ldLo(vw3));
                        a1 = vfmaq_f32(a1, ldHi(vs3), ldHi(vw3));
                        vst1q_f32(convF + c + 0U, neonSilu4(a0));
                        vst1q_f32(convF + c + 4U, neonSilu4(a1));
                    }
#else
                    for (uint32_t c = 0; c < Dconv; ++c) {
                        convF[c] = CANNExecutionBackend::halfToFloatScalar(s0[c]) *
                                       CANNExecutionBackend::halfToFloatScalar(w0[c]) +
                                   CANNExecutionBackend::halfToFloatScalar(s1[c]) *
                                       CANNExecutionBackend::halfToFloatScalar(w1[c]) +
                                   CANNExecutionBackend::halfToFloatScalar(s2[c]) *
                                       CANNExecutionBackend::halfToFloatScalar(w2[c]) +
                                   CANNExecutionBackend::halfToFloatScalar(qkvIn[c]) *
                                       CANNExecutionBackend::halfToFloatScalar(w3[c]);
                    }
                    for (uint32_t c = 0; c < Dconv; ++c) {
                        const float x = convF[c];
                        convF[c] = x / (1.0f + std::exp(std::min(-x, 80.0f)));
                    }
#endif
                    CANNExecutionBackend::fp32ToFp16(convF, convOut, Dconv);
                    std::memmove(s0, s1, 2ULL * static_cast<size_t>(Dconv) * sizeof(uint16_t));
                    std::memcpy(s2, qkvIn, static_cast<size_t>(Dconv) * sizeof(uint16_t));
                    cMir.hostDirty = true;

                    // Stage 2: Gate-Fold & Beta
                    const auto* coefF =
                        reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(pMir.data.data()) + convWBytes);
                    const auto* biasF = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(pMir.data.data()) + convWBytes + 256U);
                    uint16_t decH16[64];
                    uint16_t betH16[64];
                    for (uint32_t h = 0; h < Hv; ++h) {
                        const float aVal = CANNExecutionBackend::halfToFloatScalar(rawA[h]);
                        float gVal = aVal;
                        if (gateFold) {
                            const float x = aVal + biasF[h];
                            const float sp = std::max(x, 0.0f) + std::log(1.0f + std::exp(-std::fabs(x)));
                            gVal = coefF[h] * sp;
                        }
                        decH16[h] = CANNExecutionBackend::floatToHalfScalar(std::exp(gVal));
                        const float bVal = CANNExecutionBackend::halfToFloatScalar(rawB[h]);
                        if (gateFold) {
                            betH16[h] = CANNExecutionBackend::floatToHalfScalar(
                                1.0f / (1.0f + std::exp(std::min(-bVal, 80.0f))));
                        } else {
                            betH16[h] = rawB[h];
                        }
                    }

                    // Stage 3a: Thread-safe Q/K L2-norm prep per key-head kh = 0..Hk-1
                    const uint32_t keyDim = Hk * 128U;
                    for (uint32_t kh = 0; kh < Hk; ++kh) {
                        float qTmp[128], kTmp[128];
                        CANNExecutionBackend::fp16ToFp32(convOut + kh * 128U, qTmp, 128);
                        CANNExecutionBackend::fp16ToFp32(convOut + keyDim + kh * 128U, kTmp, 128);
                        if (useL2) {
                            float qSq = 0.0f, kSq = 0.0f;
                            for (int i = 0; i < 128; ++i) {
                                qSq += qTmp[i] * qTmp[i];
                                kSq += kTmp[i] * kTmp[i];
                            }
                            const float qInv = qScale / std::sqrt(qSq + l2Eps);
                            const float kInv = 1.0f / std::sqrt(kSq + l2Eps);
                            for (int i = 0; i < 128; ++i) {
                                qTmp[i] *= qInv;
                                kTmp[i] *= kInv;
                            }
                            CANNExecutionBackend::fp32ToFp16(qTmp, qPrep + kh * 128U, 128);
                            CANNExecutionBackend::fp32ToFp16(kTmp, kPrep + kh * 128U, 128);
                        } else {
                            const float qScH = CANNExecutionBackend::halfToFloatScalar(
                                CANNExecutionBackend::floatToHalfScalar(qScale));
                            for (int i = 0; i < 128; ++i) {
                                qTmp[i] *= qScH;
                            }
                            CANNExecutionBackend::fp32ToFp16(qTmp, qPrep + kh * 128U, 128);
                            std::memcpy(kPrep + kh * 128U, convOut + keyDim + kh * 128U, 128 * sizeof(uint16_t));
                        }
                    }

                    // Stage 3b: Multi-threaded 32-Head GatedDeltaRule over cached S_h[128,128] FP16
                    if (mCpuYOutFp16.size() < outDim)
                        mCpuYOutFp16.resize(outDim);
                    uint16_t* outBuf = mCpuYOutFp16.data();
                    if (rMir.data.empty())
                        return false;
                    uint16_t* rnnPtr = &rMir.data.front();
                    const uint32_t gqaGrp = Hv / Hk;

                    auto updateDeltaHead = [&](uint32_t h) {
                        const uint32_t kh = h / gqaGrp;
                        uint16_t* sMat = rnnPtr + static_cast<size_t>(h) * 16384ULL;
                        const uint16_t* qVec = qPrep + kh * 128U;
                        const uint16_t* kVec = kPrep + kh * 128U;
                        const uint16_t* vVec = convOut + 2U * keyDim + h * 128U;
                        uint16_t* oVec = outBuf + h * 128U;

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        float16_t decS, betS;
                        std::memcpy(&decS, &decH16[h], sizeof(uint16_t));
                        std::memcpy(&betS, &betH16[h], sizeof(uint16_t));
                        const float16x8_t vDec = vdupq_n_f16(decS);
                        const float16x8_t vBet = vdupq_n_f16(betS);
                        float16_t* sH = reinterpret_cast<float16_t*>(sMat);
                        const auto* qH = reinterpret_cast<const float16_t*>(qVec);
                        const auto* kH = reinterpret_cast<const float16_t*>(kVec);
                        const auto* vH = reinterpret_cast<const float16_t*>(vVec);
                        auto* oH = reinterpret_cast<float16_t*>(oVec);

                        float16x8_t vp[16];
                        for (int c = 0; c < 16; ++c) {
                            vp[c] = vdupq_n_f16(static_cast<float16_t>(0.0f));
                        }
                        for (int i = 0; i < 128; ++i) {
                            const float16x8_t vk = vdupq_n_f16(kH[i]);
                            const float16_t* sr = sH + i * 128;
                            for (int c = 0; c < 16; ++c) {
                                vp[c] = vfmaq_f16(vp[c], vld1q_f16(sr + c * 8), vk);
                            }
                        }
                        alignas(64) float16_t vdelArr[128];
                        for (int c = 0; c < 16; ++c) {
                            const float16x8_t vv = vld1q_f16(vH + c * 8);
                            const float16x8_t vd = vmulq_f16(vsubq_f16(vv, vmulq_f16(vp[c], vDec)), vBet);
                            vst1q_f16(vdelArr + c * 8, vd);
                            vp[c] = vdupq_n_f16(static_cast<float16_t>(0.0f)); // reuse vp[0..15] as vo[0..15]!
                        }
                        for (int i = 0; i < 128; ++i) {
                            const float16x8_t vk = vdupq_n_f16(kH[i]);
                            const float16x8_t vq = vdupq_n_f16(qH[i]);
                            float16_t* sr = sH + i * 128;
                            for (int c = 0; c < 16; ++c) {
                                float16x8_t sCur = vmulq_f16(vld1q_f16(sr + c * 8), vDec);
                                sCur = vfmaq_f16(sCur, vk, vld1q_f16(vdelArr + c * 8));
                                vst1q_f16(sr + c * 8, sCur);
                                vp[c] = vfmaq_f16(vp[c], sCur, vq);
                            }
                        }
                        for (int c = 0; c < 16; ++c) {
                            vst1q_f16(oH + c * 8, vp[c]);
                        }
#else
                        const float decF = CANNExecutionBackend::halfToFloatScalar(decH16[h]);
                        const float betF = CANNExecutionBackend::halfToFloatScalar(betH16[h]);
                        float vpF[128] = {};
                        float voF[128] = {};
                        for (int i = 0; i < 128; ++i) {
                            const float ki = CANNExecutionBackend::halfToFloatScalar(kVec[i]);
                            const uint16_t* sr = sMat + i * 128;
                            for (int j = 0; j < 128; ++j) {
                                vpF[j] += CANNExecutionBackend::halfToFloatScalar(sr[j]) * ki;
                            }
                        }
                        float vdelF[128];
                        for (int j = 0; j < 128; ++j) {
                            vdelF[j] = (CANNExecutionBackend::halfToFloatScalar(vVec[j]) - vpF[j] * decF) * betF;
                        }
                        for (int i = 0; i < 128; ++i) {
                            const float ki = CANNExecutionBackend::halfToFloatScalar(kVec[i]);
                            const float qi = CANNExecutionBackend::halfToFloatScalar(qVec[i]);
                            uint16_t* sr = sMat + i * 128;
                            for (int j = 0; j < 128; ++j) {
                                const float sNew =
                                    CANNExecutionBackend::halfToFloatScalar(sr[j]) * decF + ki * vdelF[j];
                                sr[j] = CANNExecutionBackend::floatToHalfScalar(sNew);
                                voF[j] += CANNExecutionBackend::halfToFloatScalar(sr[j]) * qi;
                            }
                        }
                        CANNExecutionBackend::fp32ToFp16(voF, oVec, 128);
#endif
                    };

                    if (Hv >= 2U) {
                        runParallelOnBigCoresLocked(Hv, 1U, [&](uint32_t beg, uint32_t end) {
                            for (uint32_t h = beg; h < end; ++h) {
                                updateDeltaHead(h);
                            }
                        });
                    } else {
                        for (uint32_t h = 0; h < Hv; ++h) {
                            updateDeltaHead(h);
                        }
                    }

                    rMir.hostDirty = true;
                    std::memcpy(outBase + outOff, outBuf, outDim * sizeof(uint16_t));
                    outRc = NO_ERROR;
                    return true;
                }
            }
        }
    }
    return false;
}

} // namespace CANN
} // namespace MNN
