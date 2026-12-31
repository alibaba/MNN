#ifndef MNN_CANN_RUNTIME_HPP
#define MNN_CANN_RUNTIME_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/Backend.hpp"
#include "core/BufferAllocator.hpp"

struct OH_NNExecutor;
struct NN_Tensor;

namespace MNN {
struct CannBackendOptions;
namespace CANN {

// Must match CannLlmVm AscendC kernels (source/backend/cann/ascendc_ops/op_kernel/cann_{prefill,decode,moe}_vm.cpp)
static constexpr uint32_t kVmOpRmsNorm = 1U;
static constexpr uint32_t kVmOpW4A16MatMul = 2U;
static constexpr uint32_t kVmOpRoPE = 3U;
static constexpr uint32_t kVmOpGqaFlashAttn = 4U;
static constexpr uint32_t kVmOpBinaryAdd = 5U;
static constexpr uint32_t kVmOpBinaryMul = 6U;
static constexpr uint32_t kVmOpBinaryMulSilu = 7U;
static constexpr uint32_t kVmOpUnarySilu = 8U;
static constexpr uint32_t kVmOpLinearAttn = 9U;
static constexpr uint32_t kVmOpMoeTopKRoute = 10U;
static constexpr uint32_t kVmOpMoeIndexedLinear = 11U;
static constexpr uint32_t kVmOpW8A8MatMul = 12U;
static constexpr uint32_t kVmOpW4A8MatMul = 13U;

// Multi-VM executor slots (all VMs share the exact same 10 x 144 MiB unified ION bank interface!)
enum class CANNVmKind : uint32_t {
    CoreLlm = 0U,   // Dedicated Dense/Hybrid Prefill VM (<64KB: W4A16 + L1-Cached W8A8/W4A8 MMAD.s8 + WY + FlashAttn)
    MoELlm = 1U,    // Dedicated MoE Prefill VM (<64KB: Grouped MoE Cube + L1-Cached W4A8 + FlashAttn)
    DecodeLlm = 3U, // Unified Decode VM (<64KB: Nested-VLOOP GEMV + W8A8 + Vector GQA Attn + DeltaNet + MoE Decode)
    PrefillCoreLlm = 4U, // Multi-row Prefill hint: keeps row-split/tail chunks on NPU Prefill VMs (never CPU Decode)
    Default = 0xFFFFFFFFU,
};

// Unified 144 MiB ION Page Pool & 10-slot Command Buffer VM constants (< 200 MB Huawei single NN_Tensor limit!)
static constexpr size_t kVmBankBytes = 144ULL * 1024ULL * 1024ULL;  // 144 MiB per uniform ION bank
static constexpr size_t kSharedConstHeaderBytes = 512ULL * 1024ULL; // [0..512 KiB) mirrored small constants
static constexpr size_t kVmUsableBankBytes = kVmBankBytes - kSharedConstHeaderBytes; // 143.5 MiB per bank
static constexpr int kVmBankSlots = 10;        // 10 x 144 MiB = 1.44 GiB window per RunSync
static constexpr size_t kVmCmdElems = 8192ULL; // header[16] + up to 511 x 16-int32 cmds
static constexpr int kVmMaxCmdsPerBatch = 511;
static constexpr size_t kVmAlignBytes = 512ULL;

// One uniform 144 MiB memory page backing MNN BufferAllocator chunks
// (either a physical zero-copy ION NN_Tensor, or a virtual host-RAM page staged through mPagedStagingBank when total
// static weights exceed HarmonyOS's ~1.60 GiB per-app ION quota).
struct CANNIonBank {
    int bankId = -1;
    int physSlot = -1;
    int pagedOrderIdx = -1;
    NN_Tensor* tensor = nullptr;
    uint8_t* hostPtr = nullptr;
    size_t sizeBytes = 0;
    size_t highWaterBytes = kSharedConstHeaderBytes;
    bool isPagedHost = false;
};

// Inline MemChunk accessors so standalone `libMNN_CANN.so` never requires out-of-line MemChunk exports from older
// libMNN.so
inline bool cannChunkInvalid(const MemChunk& c) {
    return c.node() ? (c.node()->base == nullptr) : (c.first == nullptr);
}
inline void* cannChunkBase(const MemChunk& c) {
    return c.node() ? c.node()->base : c.first;
}
inline size_t cannChunkOffset(const MemChunk& c) {
    return (c.node() ? c.node()->offset : 0ULL) + c.second;
}

// Handle for a static/persistent sub-allocation inside CANNRuntime::mStaticAllocator
// (used for weights, KV cache, RNN states, static tensors, and mirrored shared constants).
struct CANNMemSlice {
    MemChunk chunk;
    int bankId = -1;     // >= 0 for regular ION bank; -1 for mirrored shared constant header
    uint32_t offset = 0; // byte offset inside bank
    size_t size = 0;
    uint8_t* hostPtr = nullptr;
    bool fromPagedAlloc = false;

    bool valid() const { return hostPtr != nullptr && size > 0; }
    bool isSharedConst() const { return bankId < 0 && hostPtr != nullptr && size > 0; }
};

using CANNKvSlice = CANNMemSlice;

struct NNRtVmApi;

class CANNRuntime : public Runtime {
public:
    explicit CANNRuntime(const Backend::Info& info);
    virtual ~CANNRuntime();

    bool isValid() const { return mValid; }

    virtual Backend* onCreate(const BackendConfig* config = nullptr, Backend* origin = nullptr) const override;
    virtual void onGabageCollect(int level) override;
    virtual CompilerType onGetCompilerType() const override { return Compiler_Loop; }
    virtual int onGetRuntimeStatus(RuntimeStatus statusEnum) const override {
        if (statusEnum == STATUS_SUPPORT_FP16 || statusEnum == STATUS_SUPPORT_DOT_PRODUCT ||
            statusEnum == STATUS_SUPPORT_FUSED_PROJ) {
            return 1;
        }
        return 0;
    }
    virtual float onGetMemoryInMB() override;
    float getMemoryInMB() const;

    bool hasVm(uint32_t vmKind) const;
    // Lazily register the <64KB MoE VM (CANNVmKind::MoELlm) and optionally switch default dispatch to it.
    bool ensureMoeVm(bool setAsDefault = true) const;
    // Decide whether a dense linear layer (K<=16384, K%128==0, N<=32768) should pack & execute via direct W8A8 MMAD.s8.
    bool shouldUseW8A8(const char* externalPath, int K, int N, bool isNativeInt8, bool isAsymmetricInt4 = false) const;
    // Decide whether a 4-bit dense linear layer (K<=16384, K%128==0, N<=32768; K<=3072 when fuseSwiGLU) should append
    // 4B/row W4A8 metadata to run Prefill on 9.833 TOPS L1-cached MMAD.s8 while keeping 4-bit W4A16 Decode GEMV.
    bool shouldUseW4A8(int K, int N, bool fuseSwiGLU = false) const;
    // Reusable 2 MiB ION scratch buffer for Prefill MoE expert grouping & gather/scatter.
    CANNMemSlice getMoeScratchSlice() const;

    // Unified MNN BufferAllocator interface:
    //   - Static pool (Runtime-level): weights, StorageType::STATIC/DYNAMIC_SEPERATE, KV cache, RNN states.
    //   - Dynamic parent pool (Runtime-level): backs per-Backend EagerBufferAllocator for StorageType::DYNAMIC.
    CANNMemSlice allocStatic(size_t bytes, size_t align = kVmAlignBytes) const;
    void freeStatic(CANNMemSlice& slice) const;
    CANNMemSlice allocKv(size_t bytes, size_t align = kVmAlignBytes) const;
    void freeKv(CANNMemSlice& slice) const;
    std::shared_ptr<BufferAllocator::Allocator> createDynamicParentAdapter() const;

    // Mirrored small-constant header ([0..512 KiB) of EVERY ION bank):
    // returns bankId = -1 (bank-agnostic), so RMSNorm gamma NEVER consumes a bank slot or forces a flush!
    CANNMemSlice allocSharedWeight(size_t bytes, size_t align = kVmAlignBytes) const;
    void commitSharedWeight(uint32_t offset, const void* data, size_t bytes) const;

    // Low-level uniform 144 MiB ION bank pool (used by CANNIonBankAllocator underneath EagerBufferAllocator)
    enum class IonPoolKind : uint8_t {
        Static = 0,
        Kv = 1,
        Dynamic = 2,
        PagedStatic = 3,
    };
    CANNIonBank* acquireIonBank(IonPoolKind kind = IonPoolKind::Static) const;
    void releaseIonBank(CANNIonBank* bank, IonPoolKind kind = IonPoolKind::Static) const;
    uint64_t staticIonCapHitCount() const { return mStaticIonCapHits.load(std::memory_order_relaxed); }

    // Cross-module resource cache (prevents duplicate weight packing across Prefill/Decode Modules)
    std::shared_ptr<void> getOrCreateResource(const std::string& key,
                                              const std::function<std::shared_ptr<void>()>& factory) const;

    struct PendingRange {
        int bankId;
        uint32_t begin;
        uint32_t end;
        bool isWrite;
    };

    // Unified multi-bank, multi-VM command submission:
    //   bankIds[0..numBanks-1] (up to 8, -1 = bank-agnostic) are dynamically mapped to active RunSync slots [0..9]
    //   and packed as 4-bit nibbles into cmd[15]. Automatically flushes on bank overflow, VM switch, or 255 cmds.
    ErrorCode pushCmd(const int* bankIds, int numBanks, const int32_t cmd[16],
                      uint32_t vmKind = static_cast<uint32_t>(CANNVmKind::Default),
                      const PendingRange* ranges = nullptr, int numRanges = 0) const;
    void recordPendingRange(int bankId, uint32_t offset, uint32_t bytes, bool isWrite = true) const;
    bool hasPendingOverlap(int bankId, uint32_t offset, uint32_t bytes, bool writeOnly = false) const;
    ErrorCode flush() const;
    int pendingCmdCount() const;
    void invalidateCpuDecodeCache() const;
    void invalidateCpuKvMirror(int bankId, uint32_t offset) const;
    void flushCpuKvMirrorToIon(int bankId, uint32_t offset) const;
    void resetPagedDecodeSession() const;
    void armResetStatusOnNextExecute(bool v) const { mResetStatusOnNextExecute.store(v, std::memory_order_relaxed); }
    bool consumeResetStatusOnExecute() const {
        return mResetStatusOnNextExecute.exchange(true, std::memory_order_relaxed);
    }

    // Configured max KV sequence length (defaults to 1536, overridable by MNN_CANN_MAX_SEQ)
    int maxKvSeqLen() const { return mMaxKvSeqLen; }

    // Stats / diagnostics
    void notifyResizeReady() const;
    void onSessionExecuteEnd() const;
    void logSummary(const char* tag) const;

private:
    struct VmExecutorEntry {
        OH_NNExecutor* executor = nullptr;
        size_t omcSize = 0;
        double buildMs = 0.0;
    };

    bool initVm();
    bool registerVmLocked(uint32_t vmKind, const uint8_t* omcData, size_t omcSize, const char* fileOverride) const;
    CANNIonBank* createNewIonBankLocked() const;
    CANNIonBank* createPagedHostBankLocked() const;
    CANNIonBank* acquireIonBankLocked() const;
    void releaseIonBankLocked(CANNIonBank* bank) const;
    void purgeFreeIonBanksLocked() const;
    ErrorCode flushLocked() const;
    bool tryExecPagedDecodeOnCpuLocked(const int* bankIds, int numBanks, const int32_t cmd[16], ErrorCode& outRc) const;
    void syncCpuKvMirrorsBeforeNpuCmdLocked(const int* bankIds, int numBanks, const int32_t cmd[16]) const;
    void eraseOverlappingCpuKvMirrorsLocked(int bankId, uint32_t offset, size_t bytes) const;
    void ensureBigDecodePoolLocked() const;
    void setBigPoolActiveLocked(bool active) const;
    void drainBigJob(uint64_t targetSeq) const;
    void runParallelOnBigCoresLocked(uint32_t totalItems, uint32_t gran,
                                     const std::function<void(uint32_t, uint32_t)>& fn) const;
    void shutdownBigDecodePool() const;
    void ensureStagePoolLocked() const;
    void startAsyncStage(int slot, int bankId, uint8_t* dst, const uint8_t* src, size_t len) const;
    void waitAsyncStage(int slot) const;
    void invalidateStagedBank(int bankId) const;
    void shutdownStagePool() const;

    // Thread-safe wrappers for EagerBufferAllocator dynamic parent access
    MemChunk allocFromDynamicParent(size_t size, size_t align) const;
    void freeToDynamicParent(MemChunk chunk) const;
    friend class CANNDynParentAdapter;

    Backend::Info mInfo;
    std::shared_ptr<CannBackendOptions> mOptions;
    bool mValid = false;
    bool mProfileEnabled = false;
    int mMaxKvSeqLen = 1536;

    std::unique_ptr<NNRtVmApi> mApi;
    size_t mDeviceId = 0;
    int mActiveSocIdx = 0;

    mutable std::mutex mVmMutex;
    mutable std::unordered_map<uint32_t, VmExecutorEntry> mVmExecutors;

    NN_Tensor* mCmdTensor = nullptr;
    int32_t* mCmdHost = nullptr;
    NN_Tensor* mStatusTensor = nullptr;
    uint16_t* mStatusHost = nullptr;

    // Unified 144 MiB ION Page Pool + Mirrored Shared Constants
    mutable std::mutex mBankMutex;
    mutable std::vector<std::unique_ptr<CANNIonBank>> mAllBanks;
    mutable int mNumPhysBanks = 0;
    mutable std::vector<CANNIonBank*> mStaticPhysBanks;
    mutable std::vector<CANNIonBank*> mFreeBanks;
    mutable std::vector<CANNIonBank*> mReservedKvDynBanks;
    mutable std::vector<CANNIonBank*> mReservedStagingBanks;
    mutable int mActiveKvDynBanks = 0;
    mutable std::vector<CANNIonBank*> mFreePagedBanks;
    mutable std::vector<int> mPagedBankOrder;
    mutable CANNIonBank* mStagingBanks[2] = {nullptr, nullptr};
    mutable std::atomic<int> mNumStagingSlots{0};
    mutable bool mPinnedStaticFull = false;
    mutable std::vector<uint8_t> mSharedConstShadow;
    mutable size_t mSharedConstUsed = 0;

    // Double-buffered asynchronous Host-RAM -> Write-Combine ION background staging pool (S0 / S1):
    // overlaps ~140 MiB WC staging memcpy concurrently with NPU OH_NNExecutor_RunSync in Prefill,
    // and keeps P0 (S0) + P1 (S1) zero-copy resident on NPU across Decode!
    struct StageSlotState {
        int targetBankId = -1;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        size_t len = 0;
        std::atomic<size_t> nextBlock{0};
        size_t totalBlocks = 0;
        int activeHelpers = 0;
        bool busy = false;
    };
    mutable std::mutex mStageMutex;
    mutable std::condition_variable mStageWorkCv;
    mutable std::condition_variable mStageDoneCv;
    mutable StageSlotState mStageSlots[2];
    mutable std::vector<std::thread> mStageWorkers;
    mutable bool mStageStop = false;

    // Standard MNN EagerBufferAllocators (Pinned Static, Monotonic Overflow/Paged Static Arena, KV, & Dynamic Parent)
    struct OverflowBankEntry {
        CANNIonBank* bank;
        size_t cursor;
        size_t liveRefs;
    };
    mutable std::mutex mStaticAllocMutex;
    mutable std::unique_ptr<EagerBufferAllocator> mStaticAllocator;
    mutable std::vector<OverflowBankEntry> mOverflowStaticBanks;
    mutable size_t mOverflowStaticBytes = 0;
    mutable std::mutex mKvAllocMutex;
    mutable std::unique_ptr<EagerBufferAllocator> mKvAllocator;
    mutable std::mutex mDynAllocMutex;
    mutable std::unique_ptr<EagerBufferAllocator> mDynamicParentAllocator;

    mutable std::mutex mCacheMutex;
    mutable std::unordered_map<std::string, std::shared_ptr<void>> mResourceCache;

    mutable std::mutex mExecMutex;
    mutable int mCmdCount = 0;
    mutable uint64_t mPendingPrefillMacs = 0;
    mutable uint32_t mPendingVmKind = static_cast<uint32_t>(CANNVmKind::CoreLlm);
    mutable uint32_t mLastPhaseVmKind = static_cast<uint32_t>(CANNVmKind::CoreLlm);
    mutable std::atomic<uint32_t> mDefaultVmKind{static_cast<uint32_t>(CANNVmKind::CoreLlm)};
    mutable std::mutex mMoeScratchMutex;
    mutable CANNMemSlice mMoeScratchSlice;
    mutable int mActiveBanks[kVmBankSlots] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    mutable int mActiveBankCount = 0;
    mutable int mActivePagedSlotBanks[2] = {-1, -1};
    mutable std::vector<PendingRange> mPendingRanges;

    // Zero-extra-memory Decode (M==1) in-place ARM NEON GEMV dispatcher over virtual paged host weight banks:
    // keeps Prefill (M>1) 100% on NPU Cube while eliminating ~350 ms/tok Write-Combine ION staging copies in Decode!
    mutable bool mInPagedCpuDecodeTail = false;

    // Auto-calibrated physical Prime/Mid-Core worker pool (filters Little cores & 2-way SMT hyper-thread siblings
    // without touching main RunSync caller thread affinity, eliminating 33 ms -> 80 ms EAS straggler spikes!):
    mutable bool mBigPoolInited = false;
    mutable std::vector<int> mBigCoreIds;
    mutable std::vector<std::thread> mBigWorkers;
    mutable std::mutex mBigPoolMutex;
    mutable std::condition_variable mBigPoolCv;
    mutable std::atomic<bool> mBigPoolStop{false};
    mutable std::atomic<bool> mBigPoolActive{false};
    mutable uint64_t mBigJobSeq = 0;
    mutable std::atomic<uint64_t> mBigJobState{0}; // (seq_40bit << 24) | nextItem_24bit
    mutable std::atomic<uint32_t> mBigJobTotal{0};
    mutable std::atomic<uint32_t> mBigJobGran{1};
    mutable std::atomic<uint32_t> mBigJobDone{0};
    mutable std::atomic<uint32_t> mBigActiveDrainers{0};
    mutable std::atomic<int> mBigCallerCpu{-1};
    mutable std::atomic<bool> mNpuDecodeInFlight{false};
    mutable std::atomic<uint64_t> mNpuDecodeWarmDeadlineUs{0};
    mutable const std::function<void(uint32_t, uint32_t)>* mBigJobFn = nullptr;
    mutable bool mCpuXCacheValid = false;
    mutable int mCpuXBankId = -1;
    mutable uint32_t mCpuXOff = 0;
    mutable uint32_t mCpuXK = 0;
    mutable std::vector<uint16_t> mCpuXRawFp16;
    mutable std::vector<int8_t> mCpuXLoQ;
    mutable std::vector<int8_t> mCpuXHiQ;
    mutable std::vector<float> mCpuXScale;
    mutable std::vector<float> mCpuXSum;
    mutable std::vector<uint16_t> mCpuYOutFp16;
    mutable std::vector<uint16_t> mCpuTmp0Fp16;
    mutable std::vector<uint16_t> mCpuTmp1Fp16;
    mutable std::vector<uint16_t> mCpuGammaFp16;
    mutable std::vector<float> mCpuFloatBuf0;
    mutable std::vector<float> mCpuFloatBuf1;
    struct CpuKvMirror {
        int bankId = -1;
        uint32_t offset = 0;
        uint32_t validSyncedLen = 0;
        bool syncedFromIon = false;
        bool hostDirty = false;
        std::vector<uint16_t> data;
    };
    mutable std::unordered_map<uint64_t, CpuKvMirror> mCpuKvMirrors;

    mutable std::atomic<uint64_t> mStaticIonCapHits{0};
    mutable std::atomic<uint64_t> mRunSyncCalls{0};
    mutable std::atomic<uint64_t> mExecutedCmds{0};
    mutable std::atomic<uint64_t> mRunSyncUs{0};
    mutable std::atomic<uint64_t> mSessionSteps{0};
    mutable std::atomic<bool> mResetStatusOnNextExecute{true};
    double mVmBuildMs = 0.0;
};

MNN_PUBLIC bool registerCANNRuntimeCreator(bool explicitPlugin = false);
MNN_PUBLIC void registerCANNBackend();

} // namespace CANN
} // namespace MNN

#endif // MNN_CANN_RUNTIME_HPP
